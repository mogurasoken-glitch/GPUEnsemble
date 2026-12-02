"""Command line: ``python -m gpuensemble_planner ...``

    describe MODEL.gguf              print the per-layer profile as JSON
    plan MODEL --rig RIG.json        print the placement and the speed estimate
    args MODEL --rig RIG.json        print the llama.cpp command that carries out the plan
    run MODEL.gguf --exe llama-server [--rig RIG.json] [-- extra llama.cpp args]
                                     plan, then start llama.cpp with that placement
    recommend [--rig RIG.json]       list which catalog models this PC can run, how fast,
                                     and the best one
    pull MODEL_ID [--dir DIR]        download a catalog model from Hugging Face (resumable)
    setup [--backend B] [--tag T]    download llama.cpp for this PC and check that it sees the GPUs
    up [--model ID|FILE]             all of it: pick the best model for this PC (or the one
                                     given), download it and llama.cpp if needed, place it on
                                     the GPUs and start llama-server
    up --mode conductor [--team FILE]
                                     a model of its own on each card, and a main model that
                                     asks them as agents (experimental; the team is picked
                                     from the cards and the catalog unless a file is given)
    team [--save FILE]               the team conductor mode would pick for these cards
    models                           list the catalog and which models are downloaded
    catalog --update                 bring the list of models up to date (repository, Hugging Face)
    catalog --add REPO [--quant Q]   put any GGUF model on Hugging Face on this PC's own list
    worker [--host ADDRESS]          lend this PC's GPUs to the main PC (llama.cpp RPC server);
                                     prints them as rig entries for --remote on the main PC
    worker --lan                     lend them to main PCs on the LAN that find them
                                     (up --remote auto), each approved here once
    worker --serve                   also run a whole model on this PC when the main PC asks
                                     for one that fits on these GPUs alone (up --run)
    find                             list the workers on the LAN
    state [--remote auto]            what the Windows app shows (GPUs, other PCs, models) as JSON
    monitor [--every S] [--json]     the running model's speed and each card's memory, heat and clocks

plan, args, run, recommend and up take --remote FILE (repeatable): GPUs on
other PCs, as ``worker`` prints them, added to this PC's GPUs or the rig file's.
--remote auto finds the workers started with --lan instead. A model that one
other PC holds on its cards alone is started on that PC by ``up`` when its
worker allows it (--serve), with the API passed on to this PC (``serving``).

MODEL is a .gguf file (any part of a split model), a profile .json written
by ``describe`` or by hand (see planner/examples/), or a catalog id as
``models`` lists them: the downloaded file if there is one, else the
catalog's own description of the model.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import webbrowser

from .devices import (GIB, available_ram_bytes, detect_gpus, detect_host, is_loopback, load_gpus, load_rig, other_cards,
                      ram_for_weights_now)
from .discovery import discovery_port, find_workers, is_this_pc, measure_rtt, one_address_each
from .fetch import Piece, ask_to_fetch, stage_tensors
from .gguf import GGUFError, read_model
from .hub import find_local, home_dir, models_dir, pull, source_url
from .llamabin import DEFAULT_TAG, installed, setup
from .model import ModelProfile, profile_from_gguf
from .llamacpp import READY_TIMEOUT, LineLog, llama_command, run
from .ownengine import (CHUNK, Placement, engine_command, engine_features, engine_placement, engine_runtime_folders,
                        find_engine)
from .ownengine import auto_context as engine_auto_context
from .plan import (AUTO_CONTEXT_BASE, Plan, PlanError, auto_context, make_plan, other_pc_cards, remote_load_seconds,
                   serving_pc)
from .recommend import MIN_SPEED, evaluate, format_table, load_catalog, pick
from .remote import profile_of
from . import __version__
from . import appstate, boost, cardhold, cardkick, catalogs, comfyvideo, conductor, handoff, homelan, hub, imagegen, monitor, preview, serving, tailscale, worker

# How the user starts this program, for the commands it suggests. The Windows
# zip's launcher sets it to gpuensemble.cmd.
PROG = os.environ.get("GPUENSEMBLE_PROG") or "gpuensemble-plan"


def _load_model(path: str) -> ModelProfile:
    if path.lower().endswith(".json"):
        return ModelProfile.from_json_file(path)
    return profile_from_gguf(read_model(path))


def _named_model(name: str, needs_file: bool = False) -> tuple[ModelProfile, str | None]:
    """The model a command was given, and its .gguf file if there is one.

    ``name`` is a file (.gguf or a profile .json), or a catalog id: then the
    downloaded file, else the catalog's profile, which is enough to plan with.
    """
    if os.path.isfile(name) or name.lower().endswith((".gguf", ".json")):
        return _load_model(name), None if name.lower().endswith(".json") else name
    try:
        entry = _find_entry(name, None)
    except LookupError as e:
        raise ValueError(f"there is no file {name}, and {e}") from None
    path = find_local(entry)
    if path is not None:
        model = _load_model(path)
        model.name = entry.get("name", model.name)  # the file's own name can be anything ("Abl 27b")
        return model, path
    if needs_file:
        raise ValueError(f"{name} is not downloaded yet: `{PROG} pull {name}` downloads it "
                         f"(or `{PROG} up --model {name}` downloads and starts it)")
    try:
        model = profile_of(entry)
    except (LookupError, OSError) as e:
        raise ValueError(f"{name}: its description could not be read ({e})") from None
    print(f"{entry['name']}: not downloaded; using the catalog's description of it", file=sys.stderr)
    model.name = entry.get("name", model.name)
    return model, None


def _gib(n: float) -> str:
    return f"{n / GIB:5.1f}"


def format_plan(plan: Plan) -> str:
    # Wide enough for the longest card name (one on another PC adds "on <address>").
    w = max([34] + [len(s.device) for s in plan.stages])
    lines = [
        f"model:   {plan.model}",
        f"mode:    {plan.mode}   context: {plan.context} tokens   KV cache: {plan.kv_type}"
        + (f"   prompt chunk: {plan.ubatch} tokens" if plan.ubatch != 512 else ""),
        "",
        f"{'stage':<{w}} {'layers':>11} {'weights':>8} {'KV':>6} {'head':>6} {'used/cap GiB':>14} {'ms/token':>9}",
    ]
    if plan.cpu_layers:
        lines.append(f"{'CPU (RAM)':<{w}} {f'0-{plan.cpu_layers - 1}':>11}")
    for s in plan.stages:
        layer_range = f"{s.first_layer}-{s.last_layer}" if s.n_layers else "-"
        used = f"{_gib(s.used_bytes).strip()}/{_gib(s.capacity_bytes).strip()}"
        extra = ""
        if plan.mode == "moe":
            extra = f"   experts on GPU: {s.expert_fraction_on_gpu:.0%}"
            if s.expert_path:
                extra += f", rest via {s.expert_path}"
        lines.append(
            f"{s.device:<{w}} {layer_range:>11} {_gib(s.weight_bytes):>8} {_gib(s.kv_bytes):>6} "
            f"{_gib(s.head_bytes):>6} {used:>14} {s.seconds_per_token * 1000:9.1f}{extra}"
        )
    lines += [
        "",
        f"weights in RAM: {plan.cpu_bytes / GIB:.1f} GiB",
        f"estimated generation speed: {plan.tokens_per_second:.1f} tokens/s with {plan.depth} tokens in the "
        f"context ({plan.seconds_per_token * 1000:.1f} ms per token); "
        f"{plan.tokens_per_second_empty:.1f} with an empty context, {plan.tokens_per_second_full:.1f} with a full one",
        "  (within ~10% on a rig file fitted to measurements; without one, the CPU part is a rough guess)",
    ]
    for note in plan.notes:
        lines.append(f"note: {note}")
    return "\n".join(lines)


def format_placement(p: Placement) -> str:
    """The own engine's placement, in the shape of ``format_plan``."""
    step = len(p.cards)

    def layers(share) -> str:
        if step == 1 or len(share.layers) < 3:
            return ", ".join(str(il) for il in share.layers) if step > 1 else f"{share.layers[0]}-{share.layers[-1]}"
        return f"{share.layers[0]}, {share.layers[1]} .. {share.layers[-1]}"

    w = max([34] + [len(share.device) for share in p.cards])
    lw = max([6] + [len(layers(share)) for share in p.cards])
    lines = [
        f"model:   {p.model}",
        f"engine:  GPUEnsemble's own (experimental)   context: {p.context} tokens   prompt chunk: {CHUNK} tokens",
        "",
        f"{'card':<{w}} {'layers':>{lw}} {'experts':>8} {'weights':>8} {'KV':>6} {'work':>6} {'copies':>7} {'used/cap GiB':>14}",
    ]
    for share in p.cards:
        used = f"{_gib(share.used_bytes).strip()}/{_gib(share.capacity_bytes).strip()}"
        lines.append(
            f"{share.device:<{w}} {layers(share):>{lw}} {f'{len(share.expert_layers)} of {len(share.layers)}':>8} "
            f"{_gib(share.weight_bytes):>8} {_gib(share.kv_bytes):>6} {_gib(share.work_bytes):>6} "
            f"{_gib(share.copy_bytes):>7} {used:>14}"
        )
    lines.append("")
    if p.host_expert_layers:
        lines.append(f"experts in RAM: those of {len(p.host_expert_layers)} layers ({p.host_expert_bytes / GIB:.1f} GiB); "
                     "the CPU computes them for generated tokens and short prompts, and they are streamed to the "
                     "cards for long prompts")
    lines.append("  (experts: layers whose experts are on the card; work: room for streamed experts and a prompt "
                 "chunk; copies: the other cards' attention, kept again for generated tokens)")
    lines.append("no speed estimate for this engine yet")
    for note in p.notes:
        lines.append(f"note: {note}")
    return "\n".join(lines)


def local_gpus(log=lambda s: None, install: bool = False):
    """This PC's cards of any maker (``devices.detect_gpus``) and notes on them.

    With ``install``, an AMD or Intel card gets llama.cpp's Vulkan build first, which runs every
    maker's cards (``up`` and ``worker`` do this; ``plan`` and ``recommend`` only say so).
    """
    inst = installed()
    if install and (inst is None or inst.backend != "vulkan"):
        others = [a.name for a in other_cards()]
        if others:
            log(f"{', '.join(others)}: installing llama.cpp's Vulkan build, which runs AMD and Intel cards "
                "(and NVIDIA cards beside them)")
            inst = setup(backend="vulkan", log=log)
    return detect_gpus(inst)


def _hardware(args: argparse.Namespace, wait: float = 0.0, install: bool = False):
    if args.rig:
        devices, host = load_rig(args.rig)
        if args.ram_gib is not None:
            host.ram_bytes = int(args.ram_gib * GIB)
    else:
        log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
        devices, notes = local_gpus(log, install)
        host = detect_host(args.ram_gib)
        if args.ram_gib is None:
            # Other programs may hold more than the share left to them (a 32 GB PC with a browser open
            # had 20 GiB free, not 24): plan with what is free now, as the model has to fit it now.
            share = host.ram_bytes
            free = available_ram_bytes()
            host.ram_bytes = ram_for_weights_now(share, free)
            if host.ram_bytes < share and free is not None:
                notes.append(f"other programs hold more RAM than usual ({free / GIB:.1f} GiB free now): plans keep "
                             f"{host.ram_bytes / GIB:.1f} GiB of weights in RAM instead of {share / GIB:.1f}; "
                             "closing programs lets larger models fit")
        print(f"detected: {len(devices)} GPU(s), {host.ram_bytes / GIB:.0f} GiB of RAM for weights, "
              f"{host.threads} CPU threads (a rig file gives better speed estimates)", file=sys.stderr)
        for note in notes:
            print(f"note: {note}", file=sys.stderr)
    for path in getattr(args, "remote", None) or []:
        if path == "auto" or path.startswith("auto:"):
            remote = found_remote(path, wait)
        else:
            remote = load_remote(path)
            print(f"remote: {len(remote)} GPU(s) from {path}: " +
                  ", ".join(f"{d.name} ({d.rpc})" for d in remote), file=sys.stderr)
        devices = devices + remote
    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        raise ValueError("two GPUs have the same name; rename one in the rig or --remote file")
    return devices, host


def _find(spec: str, port: int = worker.DEFAULT_PORT):
    """The workers that answer: at the addresses of auto:ADDR,..., else on the LAN and this PC's tailnet."""
    if ":" in spec:
        at = [a.strip() for a in spec.split(":", 1)[1].split(",") if a.strip()]
        return find_workers(at=at, port=discovery_port(port))
    # A broadcast does not cross Tailscale: ask each PC of the tailnet that is online.
    also = [p.address for p in tailscale.peers(tailscale.read_status())]
    workers = find_workers(port=discovery_port(port), also=also)
    return one_address_each(workers, tailscale.is_tailnet_address)


# How long `up` waits for a worker's user to type y the first time (Ctrl+C goes on without it).
APPROVAL_WAIT = 120.0


def found_remote(spec: str, wait: float = 0.0, sleep=time.sleep, workers=None):
    """GPUs of the workers that answer on the LAN or the tailnet (--remote auto) and let this PC in.

    Asked by broadcast, this PC's own worker answers too; it is left out, as
    its GPUs are used here directly. Named addresses (auto:ADDR) are used as given.
    With ``wait``, a worker that has not let this PC in yet is asked again
    for up to that many seconds, so that its user can type y there.
    """
    if workers is None:
        workers = _find(spec)
    used = []
    for w in workers:
        if spec == "auto" and is_this_pc(w):
            print(f"remote: left out the worker on this PC itself ({w.name} at {w.endpoint}); "
                  "its GPUs are used here directly", file=sys.stderr)
        else:
            used.append(w)
    if wait > 0 and any(w.asking for w in used):
        used = _wait_for_approval(used, wait, sleep)
    devices = []
    for w in used:
        if w.allowed:
            far = ""
            if not is_loopback(w.endpoint):
                # The time per token on that PC depends on it: a few ms on a LAN, far more between sites.
                w.rtt = measure_rtt(w)
                if w.rtt is not None:
                    far = f" (round trip {w.rtt * 1000:.1f} ms)"
            gpus = load_gpus(w.rig_entries())
            devices += gpus
            print(f"remote: {w.name} at {w.endpoint}{far}: " + ", ".join(d.name for d in gpus), file=sys.stderr)
        else:
            print(f"remote: {w.name} at {w.endpoint} has not let this PC in yet; type y in its worker window "
                  "and start again", file=sys.stderr)
    if not workers:
        print(f"remote: no other PC lends its GPUs on this LAN or this PC's Tailscale network (to add one, "
              f"start `{PROG} worker --lan` there, or Start GPUEnsemble worker.cmd from the Windows zip, "
              "and let Python through its firewall on private networks)", file=sys.stderr)
    return devices


def fetch_on_workers(plan: Plan, path: str, entry: dict, base: str | None, devices: list, cpu_experts: list[int],
                     mode: str = "auto", log=lambda s: None, ask=ask_to_fetch, every: float = 10.0) -> None:
    """Let the workers at other sites download their share of the weights themselves (see ``fetch``).

    ``mode`` auto asks the workers that are far (``devices.FAR_RTT``), fetch asks
    every worker that can, send asks none. A worker that cannot do it is
    sent the weights by llama.cpp as before.
    """
    if mode == "send":
        return
    by_name = {d.name: d for d in devices}
    stages = [s for s in plan.stages if s.n_layers]
    wanted: dict[str, list[Piece]] = {}
    model = urls = None
    sizes: dict[str, int] = {}
    for s in stages:
        dev = by_name[s.device]
        if not (dev.is_remote and dev.rpc_fetch and dev.rpc_cache) or is_loopback(dev.rpc):
            continue
        if mode == "auto" and not dev.is_far:
            continue
        if model is None:
            model = read_model(path)
            urls = [source_url(entry, part, base) for part in model.parts]
            if not all(urls):
                return  # not where pull put it: its source is not known
            # For the worker to see that the file on Hugging Face is this one, before it downloads from it.
            sizes = {url: os.path.getsize(part) for url, part in zip(urls, model.parts)}
        tensors = stage_tensors(model, s.first_layer, s.last_layer, cpu_experts, head=s is stages[-1])
        wanted.setdefault(dev.rpc, []).extend(Piece(urls[t.part], t.start, t.size) for t in tensors)
    for endpoint, pieces in wanted.items():
        if not pieces:
            continue
        host, _, port = endpoint.rpartition(":")
        size = sum(p.size for p in pieces) / GIB
        started = time.monotonic()
        told = [0.0]

        def progress(done: int, total: int, host: str = host) -> None:
            now = time.monotonic()
            if not total:
                return  # it has them all
            if not told[0]:
                log(f"remote: the PC at {host} downloads its share of the weights itself "
                    f"({total / GIB:.1f} GiB, from Hugging Face), so that this PC need not send them")
            elif now - told[0] >= every:
                log(f"remote:   {done / GIB:.1f} / {total / GIB:.1f} GiB")
            else:
                return
            told[0] = now

        try:
            result = ask(host.strip("[]"), discovery_port(int(port)), pieces, progress, sizes=sizes)
        except OSError as e:
            log(f"remote: the PC at {host} could not download its share of the weights itself ({e}); "
                "this PC sends them as the model loads")
            continue
        if result.get("fetched"):
            log(f"remote: the PC at {host} has them now ({result.get('bytes', 0) / GIB:.1f} GiB "
                f"in {time.monotonic() - started:.0f} s)")
        else:
            log(f"remote: the PC at {host} has its share of the weights already ({len(pieces)} tensors, "
                f"{size:.1f} GiB)")


def _wait_for_approval(workers, wait: float, sleep) -> list:
    """The workers, asked again until those whose user was just asked let this PC in, or ``wait`` seconds pass.

    A worker that asked its user on an earlier start and still does not let
    this PC in was ignored there; it is not waited for.
    """
    workers = list(workers)
    pending = [w for w in workers if w.asking]
    names = ", ".join(f"{w.name} at {w.address}" for w in pending)
    print(f"remote: {names} can lend GPUs to this PC once you type y in its worker window; "
          f"waiting up to {wait:.0f} s for that (Ctrl+C goes on without it)", file=sys.stderr, flush=True)
    deadline = time.monotonic() + wait
    try:
        while pending and time.monotonic() < deadline:
            sleep(1.0)
            for w in pending:
                for again in find_workers(at=[w.address], port=discovery_port(w.port), timeout=1.0):
                    if again.port == w.port and again.allowed:
                        workers[workers.index(w)] = again
                        print(f"remote: {again.name} at {again.endpoint} let this PC in",
                              file=sys.stderr, flush=True)
            pending = [w for w in workers if w.asking and not w.allowed]
    except KeyboardInterrupt:
        print("remote: going on without the PCs that have not let this one in", file=sys.stderr, flush=True)
    return workers


def _find_cmd(args: argparse.Namespace) -> int:
    workers = _find("auto:" + args.at if args.at else "auto", args.port)
    if not workers:
        print("no worker answered on the LAN or this PC's Tailscale network "
              "(start `worker --lan` on the other PC)", file=sys.stderr)
        return 1
    for w in workers:
        state = "lets this PC in" if w.allowed else "has not let this PC in yet: type y in its worker window"
        if is_this_pc(w):
            state += " (it runs on this PC itself, so --remote auto leaves it out)"
        print(f"{w.name} at {w.endpoint}: {state}")
        for g in w.gpus:
            print(f"  {g.get('llama_device', '?')}: {g.get('name', '?')}, {g.get('vram_gib', '?')} GiB")
    return 0


def load_remote(path: str):
    """GPUs on other PCs from a --remote file: {"gpus": [...]} as ``worker`` prints it, or the list."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("gpus") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not all(isinstance(e, dict) and e.get("rpc") for e in entries):
        raise ValueError(f"{path}: every GPU in a --remote file needs \"rpc\": \"host:port\"")
    return load_gpus(entries)


def _recommend(args: argparse.Namespace) -> int:
    try:
        devices, host = _hardware(args)
        host.expert_path = "cpu"  # the plan is carried out by llama.cpp
        entries = load_catalog(args.catalog)
        candidates = evaluate(entries, devices, host, args.ctx)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    best = pick(candidates, args.min_speed)
    print(format_table(candidates, best, args.ctx, args.min_speed))
    unread = unread_note(entries, candidates)
    if unread:
        print(unread)
    if best is not None:
        rig = f" --rig {args.rig}" if args.rig else ""
        rig += "".join(f" --remote {r}" for r in getattr(args, "remote", None) or [])
        local = find_local(best.entry)
        how = f"it runs on the other PC, which downloads {best.entry['file_gib']:.0f} GiB first if it does not " \
              "have it" if best.there else "already downloaded" if local else \
            f"downloads {best.entry['file_gib']:.0f} GiB first, and llama.cpp if needed"
        print(f"to start it ({how}):")
        print(f"  {PROG} up --model {best.entry['id']}{rig} --ctx {args.ctx}")
    return 0 if best is not None else 1


def unread_note(entries: list[dict], candidates: list) -> str:
    """A line saying how many models of the list were left out because their files have not been read yet."""
    left = len(entries) - len(candidates)
    if left <= 0:
        return ""
    return (f"{left} more model(s) in the list are not read yet and were left out; "
            f"`{PROG} catalog --update` reads them (the app does this when it starts)")


def _find_entry(model_id: str, catalog: str | None) -> dict:
    entries = load_catalog(catalog)
    for e in entries:
        if e["id"] == model_id:
            return e
    raise LookupError(f"{model_id} is not in the catalog; choose one of: " + ", ".join(e["id"] for e in entries))


def _pull(args: argparse.Namespace) -> int:
    try:
        path = pull(_find_entry(args.model_id, args.catalog), base=args.dir)
    except (LookupError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped; run the same command again to resume", file=sys.stderr)
        return 130
    print(path)
    return 0


def _setup(args: argparse.Namespace) -> int:
    try:
        inst = setup(tag=args.tag, backend=args.backend, force=args.force)
    except (LookupError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nstopped; run setup again to resume the download", file=sys.stderr)
        return 130
    for d in inst.devices:
        print(f"  {d}", file=sys.stderr)
    print(inst.server)
    return 0


def _default_exe(tool: str) -> str | None:
    inst = installed()
    if inst is None:
        return None
    return inst.tool("llama-bench" if tool == "bench" else "llama-server")


def _confirm(question: str, yes: bool) -> bool:
    if yes or not sys.stdin.isatty():
        return True
    answer = input(f"{question} [Y/n] ").strip().lower()
    return answer in ("", "y", "yes")


def _start_there(args: argparse.Namespace, entry: dict, devices, host, log, auto_ctx: bool = False) -> int | None:
    """Start a catalog model on the other PC that holds all of it; None when it is to start on this PC.

    Decided from the catalog's description of the model, before anything is
    downloaded here: this PC needs no copy of a model that the other PC runs.
    The other PC's worker downloads, plans and starts it (``serving``); this
    PC listens where the API was asked for and passes the connections on,
    through the handoff proxy that carries long chats on (``handoff``).
    With ``auto_ctx`` (no --ctx) the context is the longest the other PC's
    cards hold at about the same speed (``auto_context``), as for a model
    that starts on this PC.
    """
    if args.run == "here":
        return None
    try:
        model = profile_of(entry)
    except (LookupError, OSError, ValueError):
        return None  # planned from the file once it is downloaded
    try:
        plan = make_plan(model, devices, host, context=args.ctx, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
    except PlanError:
        return None  # said in full on the usual way
    there = serving_pc(plan, devices)
    if there is None:
        if args.run == "there":
            log(f"error: --run there: {entry['name']} is not a model that fits on one other PC that runs models "
                "itself (a worker started with --serve, or by double-click)")
            return 1
        return None
    # What the other PC decides for itself: its own llama-server, its own catalog, its own plan.
    kept = "--exe" if args.exe else "--kv" if args.kv != "auto" else "--catalog" if args.catalog else \
        "arguments for llama-server" if args.extra else ""
    if kept:
        if args.run == "there":
            log(f"error: --run there cannot pass {kept} on to the other PC")
            return 1
        log(f"note: {entry['name']} fits on the other PC alone and would be faster started there, but {kept} "
            "cannot be passed on to it; starting it on this PC")
        return None
    address, rpc_port = there
    log("")
    log(f"{entry['name']} fits on the other PC ({address}) alone: starting it there and passing its API on to this "
        f"PC, about {plan.tokens_per_second_on_other_pc:.0f} tokens/s instead of {plan.tokens_per_second:.0f} "
        f"(`--run here` starts it on this PC with that PC's cards, as before)")
    ctx = args.ctx
    if auto_ctx:
        # planned here from the catalog's description, as the other PC plans it from the file
        try:
            ctx = auto_context(model, other_pc_cards(devices, plan.other_pc_rpc), host, mode="whole",
                               cards_only=True).context
        except PlanError:
            pass
        log(f"context: {ctx} tokens, the longest the other PC's cards hold at about the same speed as "
            f"{AUTO_CONTEXT_BASE} (the model's own limit: {model.max_context or 'not known'}; --ctx N chooses)")
    # Long chats: the handoff proxy listens where the API was asked for, and the relay behind it on 127.0.0.1.
    front = None
    relay_at = (args.host, args.port)
    if not getattr(args, "no_handoff", False):
        relay_at = ("127.0.0.1", handoff.free_port())
        try:
            front = handoff.start_front((args.host, args.port), relay_at[1], ctx, home_dir(), log)
        except OSError as e:
            log(f"error: this PC cannot listen on {args.host}:{args.port} ({e}); choose another --port")
            return 1
    try:
        relay = serving.Relay(relay_at, (address, serving.api_port(rpc_port)), log)
    except OSError as e:
        if front is not None:
            front.close()
        log(f"error: this PC cannot listen on {relay_at[0]}:{relay_at[1]} ({e}); choose another --port")
        return 1

    def give_up() -> None:
        relay.close()
        if front is not None:
            front.close()

    say = lambda line: log(f"[{address}] {line}")  # noqa: E731
    try:
        try:
            session = serving.ask(address, discovery_port(rpc_port), entry["id"], ctx, say)
        except OSError as e:
            # planned here from the catalog's description: the other PC, planning from the file, may find
            # that the longer context puts a layer on its CPU, and then runs it with the usual one
            if ctx <= args.ctx or "does not fit" not in str(e):
                raise
            log(f"note: the other PC cannot hold {ctx} tokens of context on its cards alone; asking for {args.ctx}")
            ctx = args.ctx
            if getattr(front, "handoff", None) is not None:
                front.handoff.fallback_context = ctx
            session = serving.ask(address, discovery_port(rpc_port), entry["id"], ctx, say)
    except KeyboardInterrupt:
        give_up()
        log("\nstopped")
        return 130
    except OSError as e:
        give_up()
        if args.run == "there":
            log(f"error: the other PC did not start it ({e})")
            return 1
        log(f"note: the other PC did not start it ({e}); starting it on this PC with that PC's cards")
        if entry.get("mine"):
            log(f"  {entry['name']} was added on this PC only: `{PROG} catalog --add {entry['hf_repo']} --quant "
                f"{entry['hf_quant']}` on the other PC too lets it run there by itself")
        return None
    run_path = None
    try:
        relay.target = (address, session.port)
        relay.start()
        shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
        try:
            # `monitor` and the app see the model too: its stages are the other PC's cards, whose readings
            # they ask of its worker, and its speed comes through the relay.
            run_path = monitor.write_run(monitor.run_info(plan.on_other_pc, devices, entry["id"], args.host, args.port))
            monitor.mark_ready(monitor.read_metrics(shown, args.port), run_path)
        except OSError as e:
            log(f"note: monitor cannot see this model ({e})")
        if front is not None:
            log(f"note: long chats are carried on: past {handoff.Sizes.for_context(ctx).trigger_tokens} tokens "
                "the older part is summarized into a handoff memo (--no-handoff turns it off)")
        log(f"ready: http://{shown}:{args.port}/v1 (the model runs on the PC at {address}; chat at "
            f"http://{shown}:{args.port}/, Ctrl+C stops it there)")
        if args.open:
            try:
                webbrowser.open(f"http://{shown}:{args.port}/")
            except Exception as e:  # noqa: BLE001 - a convenience must not stop the model
                log(f"note: {e}")
        return session.wait(say)
    except KeyboardInterrupt:
        log("\nstopped; the other PC frees its GPUs")
        return 130
    finally:
        if run_path is not None:
            monitor.clear_run(run_path)
        give_up()
        session.close()


def _up(args: argparse.Namespace) -> int:
    """detect -> recommend -> pull -> setup -> plan on the real file -> llama-server."""
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    # No --ctx: the model is picked (and started on another PC) for AUTO_CONTEXT_BASE tokens, and then
    # gets the longest context its plan here allows at about the same speed (auto_context).
    auto_ctx = args.ctx is None
    if auto_ctx:
        args.ctx = AUTO_CONTEXT_BASE
    if getattr(args, "mode", "ensemble") == "conductor":
        return _up_conductor(args, log)
    # GPUEnsemble's own engine instead of llama-server: asked for (own), or used when it can run this
    # model on this PC and left for llama.cpp when it cannot (auto)
    engine = getattr(args, "engine", "llama.cpp")
    own, auto = engine in ("own", "auto"), engine == "auto"
    engine_exe = None
    if own:
        engine_exe = (getattr(args, "engine_exe", None) or os.environ.get("GPUENSEMBLE_ENGINE_EXE")
                      or find_engine(home_dir()))
        if auto and not engine_exe:
            own = False  # (no gpue-server on this PC: nothing to say)
    try:
        # Someone at the console can walk over to a worker and type y there the first time.
        wait = APPROVAL_WAIT if not args.yes and sys.stdin.isatty() else 0.0
        devices, host = _hardware(args, wait, install=True)
        host.expert_path = "cpu"  # the plan is carried out by llama.cpp
        if getattr(args, "threads", None):
            host.threads = args.threads
        entry, path = None, None
        if args.model and args.model.lower().endswith(".gguf"):
            path = args.model
        elif args.model:
            entry = _find_entry(args.model, args.catalog)
        else:
            entries = load_catalog(args.catalog)
            candidates = evaluate(entries, devices, host, args.ctx)
            best = pick(candidates, args.min_speed)
            log(format_table(candidates, best, args.ctx, args.min_speed))
            unread = unread_note(entries, candidates)
            if unread:
                log(unread)
            if best is None:
                return 1
            entry = best.entry
        if entry is not None:
            # the own engine always runs on this PC (it may use a card on another PC as one of its devices)
            if auto and own and "gpt-oss" not in str(entry.get("id", "")).lower():
                own = False  # (the engine runs gpt-oss only; said below when a file was named instead)
            code = None if own else _start_there(args, entry, devices, host, log, auto_ctx)
            if code is not None:
                return code
            path = find_local(entry, args.dir)
            if path is None:
                size = entry.get("file_gib", 0)
                if not _confirm(f"download {entry['name']} ({size:.1f} GiB) from Hugging Face?", args.yes):
                    log("stopped; nothing was downloaded")
                    return 1
                path = pull(entry, base=args.dir)
        exe = args.exe
        if own and not engine_exe:
            raise ValueError("--engine own needs a gpue-server built from engine/ (the Windows zip carries one in its "
                             "engine folder): give its path with --engine-exe or GPUENSEMBLE_ENGINE_EXE, or put it into "
                             + os.path.join(home_dir(), "engine"))
        log(f"model: {path}")
        model = _load_model(path)
        if auto_ctx:
            # (llama.cpp's plan, also when the own engine is to run the model: llama.cpp takes over when it cannot)
            plan = auto_context(model, devices, host, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
            args.ctx = plan.context
        else:
            if model.max_context and args.ctx > model.max_context:
                log(f"note: context {args.ctx} is longer than {model.max_context}, the longest this model was trained "
                    f"for; using {model.max_context}")
                args.ctx = model.max_context
            plan = make_plan(model, devices, host, context=args.ctx, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
        # The card with the display is set to work now and then while tokens are generated, when the CPU
        # computes part of the model (cardkick). That takes some of the card's memory: plan again without it.
        kick_mode = ("off" if own or args.no_hold_clocks or getattr(args, "no_kick_clocks", False)
                     else "on" if getattr(args, "kick_clocks", False) else "auto")
        kick_cards = cardkick.cards_for(plan, devices, kick_mode)
        if kick_cards:
            roomy = cardkick.with_room(devices, kick_cards)
            try:
                tight = make_plan(model, roomy, host, context=args.ctx, kv_type=args.kv,
                                  chunk=getattr(args, "chunk", "auto"))
            except PlanError:
                kick_cards = []  # the model fits only with that memory: it matters more than the clocks
            else:
                kick_cards = [i for i in kick_cards if i in cardkick.cards_for(tight, roomy, kick_mode, lambda: kick_cards)]
                if kick_cards:
                    devices, plan = roomy, tight
        placement = None
        if own:
            # The engine places the layers itself; llama.cpp's plan is kept only to tell which cards to hold
            # at full clocks (cardhold, boost).
            try:
                mine = devices
                runtime = engine_runtime_folders(engine_exe, lambda: installed() or setup(log=log))
                features = (engine_features(engine_exe, path_first=runtime) if any(d.is_remote for d in devices)
                            else set())
                if features is None or (any(d.is_remote for d in devices) and "rpc" not in features):
                    mine = [d for d in devices if not d.is_remote]
                    log("note: the own engine leaves the cards on other PCs unused: this gpue-server "
                        + ("did not say what it can do (--features)" if features is None
                           else "was built without GGML_RPC"))
                if auto_ctx:
                    # the own engine's longest context with the same placement as AUTO_CONTEXT_BASE tokens
                    placement = engine_auto_context(model, mine, ram_bytes=host.ram_bytes or None)
                    args.ctx = placement.context
                else:
                    placement = engine_placement(model, mine, args.ctx, ram_bytes=host.ram_bytes or None)
                command = engine_command(model, mine, args.ctx, threads=host.threads, placement=placement,
                                         gen_threads=None if getattr(args, "threads", None) else host.package_cores)
                command.notes = []  # format_placement shows them
                exe = engine_exe
                command.path_first = runtime
            except PlanError as e:
                if not auto:
                    raise
                log(f"note: llama.cpp runs this model, not GPUEnsemble's own engine: {e}")
                own, placement = False, None
                args.ctx = plan.context
        if auto_ctx:
            log(f"context: {args.ctx} tokens, the longest this PC holds at about the same speed as {AUTO_CONTEXT_BASE} "
                f"(the model's own limit: {model.max_context or 'not known'}; --ctx N chooses)")
        if not own:
            if exe is None:
                inst = installed() or setup(log=log)
                exe = inst.server
            command = llama_command(plan, model, devices, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
    except KeyboardInterrupt:
        log("\nstopped; run up again to continue where it stopped")
        return 130
    except (GGUFError, PlanError, LookupError, RuntimeError, ValueError, OSError) as e:
        log(f"error: {e}")
        return 1
    log("")
    log(format_placement(placement) if own else format_plan(plan))
    if own:
        log("note: beta: GPUEnsemble's own engine runs this model instead of llama.cpp")
    for note in command.notes:
        log(f"note: {note}")
    if not _rpc_servers_up(command, log):
        return 1
    if entry is not None and not own:
        try:
            fetch_on_workers(plan, path, entry, args.dir, devices, command.cpu_expert_layers, args.weights, log)
        except KeyboardInterrupt:
            log("\nstopped")
            return 130
        except (GGUFError, OSError, ValueError) as e:
            log(f"remote: could not ask the other PCs to download their weights ({e}); this PC sends them")
    name = entry["id"] if entry else os.path.splitext(os.path.basename(path))[0]
    # Long chats: a proxy on the user's port summarizes the older part of a chat that nears the end of the
    # context (handoff), and llama-server listens on 127.0.0.1 behind it. gpue-server cannot count tokens for it.
    front = None
    server_host, server_port = args.host, args.port
    if not own and not getattr(args, "no_handoff", False):
        server_host, server_port = "127.0.0.1", handoff.free_port()
        try:
            front = handoff.start_front((args.host, args.port), server_port, args.ctx, home_dir(), log)
        except OSError as e:
            log(f"error: this PC cannot listen on {args.host}:{args.port} ({e}); choose another --port")
            return 1
        log(f"note: long chats are carried on: past {handoff.Sizes.for_context(args.ctx).trigger_tokens} tokens "
            "the older part is summarized into a handoff memo (--no-handoff turns it off)")
    extra = ["--host", server_host, "--port", str(server_port), "-a", name]
    if own:
        pass  # gpue-server keeps one conversation on the cards and nothing in RAM; its counters are always on
    elif any(not is_loopback(server) for server in command.rpc_servers) and not {"--cache-ram", "-cram"} & set(args.extra):
        # llama-server keeps finished conversations in RAM (8 GiB by default) to come back to them without
        # reading the prompt again. For that it copies their KV cache off the cards, and from a card on
        # another PC that is a download: 2 s and 0.1 GB for a 422-token chat with 64 layers there, before
        # the next chat starts (benchmarks/phase2c-three-cards.md). Putting it back would be the same upload.
        extra += ["--cache-ram", "0"]
        log("note: finished chats are not kept in RAM (--cache-ram 0): with layers on another PC that would "
            "download their cache over the network before each new chat")
    elif _chat_cache_crowds_ram(plan, host) and not {"--cache-ram", "-cram"} & set(args.extra):
        # The same cache, on a PC whose RAM the model nearly fills: saving the finished chat pushes the model's
        # weights out of RAM, and the next prompt waits while they are read back. Measured on the 64 GB
        # development PC with 50.7 GB of gpt-oss-120b in RAM: 9-32 s more before the first token, none with
        # --cache-ram 0 (engine/prototype/RESULTS-server.md). The chat in progress is still continued from
        # the cards' own cache.
        extra += ["--cache-ram", "0"]
        log("note: finished chats are not kept in RAM (--cache-ram 0): the model leaves too little RAM free "
            "for them, and saving them would slow the start of each new chat")
    if not own and "--metrics" not in args.extra:
        extra.append("--metrics")  # tokens and seconds for `monitor` and the app
    extra += args.extra
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    if own:
        log(f"starting gpue-server with {name}; when it says ready, use the OpenAI-compatible API at "
            f"http://{shown}:{args.port}/v1 (it has no chat page; Ctrl+C stops it)")
    else:
        log(f"starting llama-server with {name}; when it says ready, chat at http://{shown}:{args.port}/ "
            f"or use the OpenAI-compatible API at http://{shown}:{args.port}/v1 (Ctrl+C stops it)")
    log("starting: " + command.shell(exe, model=path, extra=extra))
    hold = None if args.no_hold_clocks else cardhold.hold_for(plan, devices, log)
    boosted = boost.start_for(plan, devices, log) if args.boost else None
    run_path = None
    try:
        info = (monitor.run_info_own(placement, devices, name, args.host, args.port) if own
                else monitor.run_info(plan, devices, name, args.host, args.port))
        run_path = monitor.write_run(info)
    except OSError as e:
        log(f"note: monitor cannot see this model ({e})")

    was_ready = []
    kicks: list = []

    def on_ready(host: str, port: int) -> None:
        was_ready.append(True)
        server = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        if front is not None:
            host, port = args.host, args.port  # where the user's chat page and API are
        shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
        if run_path is not None:
            # The warm-up's requests are not answers: `monitor` counts the speed from here.
            monitor.mark_ready(monitor.read_metrics(server, server_port if front is not None else port), run_path)
        if hold is not None and kick_cards:
            kicks.extend(cardkick.start_for(hold.held, os.path.dirname(exe), f"http://{server}:{server_port}", log,
                                            displays=lambda: kick_cards))
        if args.open and not own:
            url = f"http://{shown}:{port}/"
            log(f"opening {url} in the browser")
            webbrowser.open(url)
    try:
        code = run(exe, command, path, extra, warmup=not args.no_warmup, on_ready=on_ready,
                   ready_timeout=READY_TIMEOUT + remote_load_seconds(plan, devices),
                   **({"public": (args.host, args.port)} if front is not None else {}))
    finally:
        if front is not None:
            front.close()
        if run_path is not None:
            monitor.clear_run(run_path)
        cardkick.stop(kicks)
        if hold is not None:
            hold.close()
        if boosted is not None and not boosted.close():
            log("warning: boost: the clocks may still be locked; they reset when Windows restarts, or with "
                "`nvidia-smi -rgc` as administrator")
    if own and auto and code not in (0, 130) and not was_ready:
        # The engine ended before it was ready (no memory, a worker that cannot be reached, a model it
        # cannot read): the model still starts, with llama.cpp.
        log(f"note: GPUEnsemble's own engine did not start (exit code {code}); starting the model with llama.cpp")
        args.engine = "llama.cpp"
        if auto_ctx:
            args.ctx = None  # llama.cpp's plan picks the context again
        return _up(args)
    return code


class _Prefixed(LineLog):
    """One member's llama-server log, each line marked with the member's name."""

    def __init__(self, prefix: str, shared: LineLog) -> None:
        super().__init__(shared.out)
        self.lock = shared.lock
        self.prefix = prefix

    def say(self, text: str) -> None:
        super().say(f"[{self.prefix}] {text}")


def _painters(args: argparse.Namespace, devices) -> list[dict]:
    """``--image MODEL[@GPU]`` and ``--video MODEL[@GPU]`` as the members pick_team adds: on the named
    card, else the picture member on this PC's smallest card (the language models need the large ones
    more) and the video member on its largest (a video model needs the room). Both on one card is
    refused."""
    out = []
    for role, flag, pick in (("image", "--image", min), ("video", "--video", max)):
        spec = getattr(args, role, None)
        if not spec:
            continue
        model, _, gpu = spec.partition("@")
        imagegen.find_model(model, role)
        if gpu:
            card = conductor.find_device(gpu, devices)
            if card.is_remote:
                raise ValueError(f"{flag}: the {'picture' if role == 'image' else 'video'} member runs on a "
                                 "card of this PC")
        else:
            taken = {o["gpu"] for o in out}
            local = [d for d in devices if not d.is_remote and (d.llama_device or d.name) not in taken]
            if not local:
                raise ValueError(f"{flag}: this PC has no free card for the "
                                 f"{'picture' if role == 'image' else 'video'} member")
            card = pick(local, key=lambda d: d.usable_bytes)
        gpu_name = card.llama_device or card.name
        if any(o["gpu"] == gpu_name for o in out):
            raise ValueError(f"{flag}: the picture and video members need a card each")
        out.append({"model": model, "gpu": gpu_name, "role": role})
    return out


def _pick_team(args: argparse.Namespace, devices, host, base_port: int, entries: list[dict] | None = None):
    """The team ``conductor.pick_team`` chooses from the catalog for these cards: with the models
    already downloaded first (decided 2026-11-26), and the better-ranked ones that would need a download
    as proposals; with ``--best``, those instead. Returns (team, picks, proposals)."""
    entries = entries if entries is not None else load_catalog(args.catalog)
    painters = _painters(args, devices)

    def chosen(have=None):
        return conductor.pick_team(entries, devices, host, args.ctx, lambda e: profile_of(e, fetch=False),
                                   lambda m, d, h, context: make_plan(m, d, h, context=context),
                                   base_port=base_port, have=have, painters=painters)
    best_team, best_picks = chosen()
    if getattr(args, "best", False):
        return best_team, best_picks, []
    downloaded: dict[str, bool] = {}

    def have(e: dict) -> bool:
        if e["id"] not in downloaded:
            downloaded[e["id"]] = find_local(e, getattr(args, "dir", None)) is not None
        return downloaded[e["id"]]
    team, picks = chosen(have)
    return team, picks, conductor.better_picks(team, picks, best_team, best_picks)


def _team(args: argparse.Namespace) -> int:
    """Which model conductor mode would run on which card, and in which role."""
    try:
        devices, host = _hardware(args)
        host.expert_path = "cpu"
        entries = load_catalog(args.catalog)
        team, picks, better = _pick_team(args, devices, host, base_port=args.port + 10, entries=entries)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(conductor.format_picks(team, picks))
    if better:
        print(conductor.format_better(better))
    unread = unread_note(entries, [e for e in entries if _has_profile(e)])
    if unread:
        print(unread)
    data = conductor.team_json(team)
    if args.save:
        with open(args.save, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.write("\n")
        print(f"saved to {args.save}; edit it and start it with `{PROG} up --mode conductor --team {args.save}`")
    else:
        print()
        print(json.dumps(data, ensure_ascii=False, indent=2))
        print(f"to start it: `{PROG} up --mode conductor` (or save it with --save FILE, edit it and give it with --team)")
    return 0


def _has_profile(entry: dict) -> bool:
    try:
        profile_of(entry, fetch=False)
        return True
    except Exception:
        return False


def _picture_commands(seats, devices, args: argparse.Namespace, log) -> dict[str, list[str]]:
    """The sd-server command of each picture and video member: its files (downloaded after a yes),
    sd-server (installed when missing) and the name sd-server gives its card. Where the weights go is
    sd-server's own --auto-fit (card, then RAM, then disk, by what is free)."""
    painters = [s for s in seats if s.member.is_media]
    if not painters:
        return {}
    inst = None
    out = {}
    for s in painters:
        model = imagegen.find_model(s.member.model, "video" if s.member.is_video else "image")
        comfy = imagegen.engine_of(model) == comfyvideo.ENGINE
        if comfy:  # refused before any download when this card or PC cannot run it
            from .llamabin import _platform, nvidia_driver

            comfyvideo.check(s.device.name, _platform(), nvidia_driver(), comfyvideo.gpus())
            comfyvideo.cuda_index(s.device.llama_device)
        files = imagegen.find_files(model, args.dir)
        if files is None:
            extra = (f" and set up a ComfyUI of its own (about {comfyvideo.ENV_GIB:.0f} GiB)"
                     if comfy and comfyvideo.installed() is None else "")
            if not _confirm(f"download {model['name']} ({imagegen.download_gib(model):.1f} GiB) from Hugging Face"
                            f"{extra}?", args.yes):
                raise ValueError(f"{model['name']} is not downloaded; nothing was downloaded")
            files = imagegen.pull(model, base=args.dir)
        elif comfy and comfyvideo.installed() is None:
            if not _confirm(f"set up a ComfyUI of its own for {model['name']} (about {comfyvideo.ENV_GIB:.0f} GiB)?",
                            args.yes):
                raise ValueError(f"{model['name']} needs its ComfyUI; nothing was installed")
        if comfy:
            comfy_inst = comfyvideo.setup(files, s.device.name, log=log)
            out[s.member.name] = comfyvideo.command(comfy_inst, s.member.port, comfyvideo.cuda_index(s.device.llama_device))
            continue
        inst = inst or imagegen.installed() or imagegen.setup(log=log)
        # two cards of the same name: the n-th of them here is taken as sd-server's n-th
        same = [d for d in devices if not d.is_remote and d.name == s.device.name]
        ordinal = same.index(s.device) if s.device in same else 0
        device = imagegen.device_for(s.device.name, ordinal, inst.devices) if inst.backend != "cpu" else None
        need = model.get("vram_gib", 0) * 2**30
        if s.device.usable_bytes < need:
            log(f"{s.member.name}: {model['name']} wants about {model['vram_gib']:.0f} GiB and {s.device.name} has "
                f"{s.device.usable_bytes / 2**30:.1f}; sd-server keeps the rest in RAM or reads it from disk (slower)")
        out[s.member.name] = imagegen.command(inst.server, files, s.member.port, device)
    return out


def _up_conductor(args: argparse.Namespace, log) -> int:
    """Conductor mode: each member of the team on a card of its own, the gateway on --port."""
    import threading
    import urllib.request

    try:
        wait = APPROVAL_WAIT if not args.yes and sys.stdin.isatty() else 0.0
        devices, host = _hardware(args, wait, install=True)
        host.expert_path = "cpu"  # carried out by llama.cpp
        if getattr(args, "threads", None):
            host.threads = args.threads
        if getattr(args, "team", None):
            team = conductor.load_team(args.team, base_port=args.port + 10)
        else:
            team, picks, better = _pick_team(args, devices, host, base_port=args.port + 10)
            log(conductor.format_picks(team, picks))
            if better:
                log(conductor.format_better(better))

        def resolve(name: str):
            if name.lower().endswith(".gguf"):
                return _load_model(name), name
            entry = _find_entry(name, args.catalog)
            path = find_local(entry, args.dir)
            if path is None:
                size = entry.get("file_gib", 0)
                if not _confirm(f"download {entry['name']} ({size:.1f} GiB) from Hugging Face?", args.yes):
                    raise ValueError(f"{name} is not downloaded; nothing was downloaded")
                path = pull(entry, base=args.dir)
            model = _load_model(path)
            model.name = entry.get("name", model.name)
            return model, path

        def projector(name: str) -> str:
            """The projector that lets a member read pictures: next to the model, downloaded after a yes."""
            if name.lower().endswith(".gguf"):
                folder = os.path.dirname(os.path.abspath(name))
                found = sorted(f for f in os.listdir(folder)
                               if f.lower().startswith("mmproj") and f.lower().endswith(".gguf"))
                if not found:
                    raise LookupError(f"no mmproj .gguf next to {name}")
                return os.path.join(folder, found[0])
            return hub.pull_mmproj(_find_entry(name, args.catalog), base=args.dir,
                                   confirm=lambda q: _confirm(q, args.yes))

        seats = conductor.seat_team(team, devices, host, args.ctx, resolve,
                                    lambda m, d, h, context: make_plan(m, d, h, context=context, kv_type=args.kv),
                                    projector)
        exe = (args.exe or (installed() or setup(log=log)).server
               if any(not s.remote and not s.member.is_media for s in seats) else None)
        pictures = _picture_commands(seats, devices, args, log)
    except KeyboardInterrupt:
        log("\nstopped")
        return 130
    except (GGUFError, PlanError, LookupError, RuntimeError, ValueError, OSError) as e:
        log(f"error: {e}")
        return 1
    log("")
    log(conductor.format_team(seats))
    shared = LineLog()
    stop = threading.Event()
    ended: list[str] = []
    threads = []
    relays: list = []
    sessions: list = []
    for seat in seats:
        m = seat.member
        if m.is_media:
            argv = pictures[m.name]
            log(f"starting {m.name}: " + " ".join(f'"{a}"' if " " in a else a for a in argv))

            def painter(argv=argv, name=m.name) -> None:
                imagegen.serve(argv, _Prefixed(name, shared), stop)
                ended.append(name)

            t = threading.Thread(target=painter, daemon=True)
            t.start()
            threads.append(t)
            continue
        if seat.remote:
            address, _, rpc_port = seat.device.rpc.rpartition(":")
            log(f"asking {address} to start {m.model} for {m.name}")

            def remote(seat=seat, address=address, rpc_port=int(rpc_port)) -> None:
                name = seat.member.name
                say = _Prefixed(f"{name}@{address}", shared).say
                try:
                    session = serving.ask(address, discovery_port(rpc_port), seat.member.model, args.ctx, say,
                                          **({"see": True} if seat.member.see else {}))
                except OSError as e:
                    say(f"error: the other PC did not start it ({e})")
                    ended.append(name)
                    return
                sessions.append(session)
                if seat.member.see and not session.see:
                    # an older GPUEnsemble there, or no projector for the model: pictures are not sent to it
                    seat.member.see = False
                    say("note: the model there does not read pictures (update GPUEnsemble on that PC)")
                try:
                    relay = serving.Relay(("127.0.0.1", seat.member.port), (address, session.port), say)
                    relays.append(relay)
                    relay.start()
                except OSError as e:
                    say(f"error: port {seat.member.port}: {e}")
                    session.close()
                    ended.append(name)
                    return
                code = session.wait(lambda line: None if stop.is_set() else say(line))
                if stop.is_set():
                    say("stopped; the other PC stops the model and frees its cards")
                else:
                    say(f"the model there stopped (exit code {code})")
                    ended.append(name)

            t = threading.Thread(target=remote, daemon=True)
            t.start()
            threads.append(t)
            continue
        command = llama_command(seat.plan, seat.model, seat.devices, tool="server", threads=host.threads,
                                ram_bytes=host.ram_bytes)
        for note in command.notes:
            log(f"note: {m.name}: {note}")
        # --jinja: the model's own chat template, which carries tool calls (the conductor's way to ask)
        extra = ["--host", "127.0.0.1", "--port", str(m.port), "-a", m.name, "--jinja", "--metrics", *args.extra]
        if seat.mmproj:
            extra[:0] = ["--mmproj", seat.mmproj]  # reads the pictures the user attaches
        log(f"starting {m.name}: " + command.shell(exe, model=seat.path, extra=extra))

        def member(seat=seat, command=command, extra=extra) -> None:
            run(exe, command, seat.path, extra, warmup=False, log=_Prefixed(seat.member.name, shared), stop=stop)
            ended.append(seat.member.name)

        t = threading.Thread(target=member, daemon=True)
        t.start()
        threads.append(t)

    up_now: set[str] = set()

    def ready() -> bool:
        for m in team.members:
            if m.name in up_now:
                continue
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{m.port}"
                                            + (imagegen.health(m.model) if m.is_media else "/health"), timeout=2) as r:
                    if r.status == 200:
                        up_now.add(m.name)
                        continue
            except OSError:
                pass
            return False
        return True

    # pictures the team makes are also kept on disk
    orchestra = conductor.Orchestra(team, media=conductor.Media(os.path.join(home_dir(), "pictures")))
    try:
        talk = None
        if not getattr(args, "no_handoff", False):
            # long chats are carried on with the conductor's own model writing the memo
            talk = handoff.Handoff(handoff.Backend("127.0.0.1", team.conductor.port),
                                   handoff.Store(handoff.memo_folder(home_dir())), args.ctx, shared.say)
        gateway = conductor.make_gateway(orchestra, args.host, args.port, ready, log=shared.say, handoff=talk)
    except OSError as e:
        stop.set()
        log(f"error: port {args.port}: {e}")
        return 1
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    run_path = monitor.write_run(conductor.run_info(seats, args.host, args.port))  # for `monitor` and the app
    said = False
    code = 0
    try:
        while not ended:
            if not said and ready():
                said = True
                monitor.mark_ready(None, run_path)
                shared.say(f"ready: http://{shown}:{args.port}/v1 (conductor mode, {len(team.agents)} agent(s); "
                           f"chat page: http://{shown}:{args.port}/chat; who does what: http://{shown}:{args.port}/conductor/status; "
                           "Ctrl+C stops all)")
            time.sleep(1.0)
        log(f"error: {', '.join(ended)} stopped; stopping the team")
        code = 1
    except KeyboardInterrupt:
        code = 130
    finally:
        stop.set()
        gateway.shutdown()
        monitor.clear_run(run_path)
        for session in sessions:
            session.close()  # the other PC stops the model and frees its cards
        for relay in relays:
            relay.close()
        for t in threads:
            t.join(timeout=30)
    return code


def _monitor(args: argparse.Namespace) -> int:
    """The running model and this PC's cards, once or every few seconds."""
    def emit(snap: dict) -> None:
        if args.json:
            # One line per reading; the app reads UTF-8 whatever the console's code page is.
            sys.stdout.buffer.write(json.dumps(snap, ensure_ascii=False).encode("utf-8") + b"\n")
        else:
            print(monitor.format_text(snap) + ("\n" if args.every else ""))
        sys.stdout.flush()

    count = args.count if args.count is not None else (0 if args.every else 1)
    try:
        monitor.watch(args.every or 0.0, count, emit)
    except KeyboardInterrupt:
        return 0
    except (BrokenPipeError, OSError):  # the app closed its end
        return 0
    return 0


def _worker(args: argparse.Namespace) -> int:
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    wanted = [w.strip() for w in args.device.split(",") if w.strip()] if args.device else None
    try:
        allow = args.allow.split(",") if args.allow else None
        host = args.host or ("0.0.0.0" if args.lan else "127.0.0.1")
        return worker.start(host, args.port, wanted, args.cache, detect=lambda: local_gpus(log, install=True)[0],
                            install=lambda: installed() or setup(log=log), exe=args.exe, log=log,
                            allow=allow, allow_any=args.allow_any, lan=args.lan,
                            tailnet=None if args.ask_tailscale else tailscale.read_status, serve=args.serve,
                            trust_lan=homelan.HomeLan() if args.trust_lan and args.lan else None)
    except KeyboardInterrupt:
        log("\nstopped")
        return 130
    except (LookupError, RuntimeError, ValueError, OSError) as e:
        log(f"error: {e}")
        return 1


# llama-server's --cache-ram default, and what Windows, the server itself and the file cache need beside it.
CHAT_CACHE_BYTES = 8 * GIB
CHAT_CACHE_HEADROOM_BYTES = 8 * GIB


def _chat_cache_crowds_ram(plan, host) -> bool:
    """Whether llama-server's cache of finished chats would not fit beside the weights this plan keeps in RAM."""
    if not plan.cpu_bytes or not host.ram_bytes:
        return False
    return host.ram_bytes - plan.cpu_bytes < CHAT_CACHE_BYTES + CHAT_CACHE_HEADROOM_BYTES


def _rpc_servers_up(command, log) -> bool:
    """Whether every --rpc server of the command answers; says what to do if not."""
    missing = worker.unreachable_servers(command.rpc_servers)
    for server in missing:
        log(f"error: no RPC server answers at {server}; start `{PROG} worker --host <its address>` on that PC "
            "(and let it through that PC's firewall), or leave its GPUs out of --remote / the rig file")
    return not missing


def _state(args: argparse.Namespace) -> int:
    """Everything the Windows app shows, as JSON on stdout (see appstate)."""
    notes: list[str] = []
    found = []
    try:
        if args.rig:
            devices, host = load_rig(args.rig)
            if args.ram_gib is not None:
                host.ram_bytes = int(args.ram_gib * GIB)
        else:
            # No GPU here is not an error: the app still shows the models and the other PCs.
            devices, gpu_notes = local_gpus()
            notes += gpu_notes
            host = detect_host(args.ram_gib)
        for spec in args.remote or []:
            if spec == "auto" or spec.startswith("auto:"):
                workers = _find(spec)
                found += workers
                devices = devices + found_remote(spec, workers=workers)
            else:
                devices = devices + load_remote(spec)
        host.expert_path = "cpu"  # the plan is carried out by llama.cpp
        entries = load_catalog(args.catalog)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    candidates = evaluate(entries, devices, host, args.ctx)
    best = pick(candidates, args.min_speed)

    def team(pcs: dict[str, str]) -> dict:
        try:
            chosen, picks, better = _pick_team(args, devices, host, base_port=8090, entries=entries)
        except ValueError as e:
            return {"members": [], "error": str(e), "better": []}
        return conductor.team_state(chosen, picks, pcs, better)

    state = appstate.build(
        devices, host, candidates, best,
        local_paths={e["id"]: find_local(e, args.dir) for e in entries},
        workers=[(w, is_this_pc(w)) for w in found],
        context=args.ctx, home=home_dir(), models_dir=args.dir or models_dir(),
        llama_cpp=installed() is not None, notes=notes, team=team if preview.CONCERTO else None)
    out = json.dumps(state, ensure_ascii=False, indent=1)
    # The app reads UTF-8 whatever the console's code page is.
    sys.stdout.buffer.write(out.encode("utf-8") + b"\n")
    sys.stdout.flush()
    return 0


def _catalog(args: argparse.Namespace) -> int:
    if args.add:
        try:
            entry, notes = catalogs.add_mine(args.add, args.quant, args.name)
        except (LookupError, ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        print(f"added {entry['id']}: {entry['name']} from {entry['hf_repo']}, {entry['file_gib']:.1f} GiB")
        for n in notes:
            print(f"note: {n}")
        print(f"  `{PROG} up --model {entry['id']}` downloads and starts it")
        return 0
    if args.remove:
        if not catalogs.remove_mine(args.remove):
            print(f"error: {args.remove} is not a model added on this PC", file=sys.stderr)
            return 1
        print(f"removed {args.remove} from this PC's list (a downloaded file is kept)")
        return 0
    if args.update:
        return catalogs.update(discover=not args.no_discover)
    checked = catalogs.checked_list()
    found = sum(1 for e in catalogs.load_all() if e.get("new"))
    print(f"checked list: {len(checked['models'])} models, updated {checked.get('updated', '?')}")
    print(f"found on Hugging Face: {found} models ({catalogs.found_path()})")
    added = catalogs.mine()
    print(f"added on this PC: {len(added)} models ({catalogs.mine_path()})")
    for e in added:
        print(f"  {e['id']}: {e['hf_repo']} {e['hf_quant']}")
    return 0


def _models(args: argparse.Namespace) -> int:
    print(f"models folder: {args.dir or models_dir()}")
    entries = load_catalog(args.catalog)
    sources = [f"{e.get('hf_repo', '-')} {e.get('hf_quant', '')}".strip() for e in entries]
    width = max(len(s) for s in sources + ["source"])
    id_width = max(len(e["id"]) for e in entries + [{"id": "id"}])
    print(f"   {'id':<{id_width}} {'size GiB':>8}  {'source':<{width}}  downloaded")
    for e, source in zip(entries, sources):
        local = find_local(e, args.dir)
        size = f"{e['file_gib']:8.1f}" if e.get("file_gib") else f"{'?':>8}"
        print(f"   {e['id']:<{id_width}} {size}  {source:<{width}}  {local or '-'}")
    return 0


def _break_is_ctrl_c() -> None:
    """Ctrl+Break (and CTRL_BREAK_EVENT from a script) stops a command the way Ctrl+C does.

    Python ends at once on Ctrl+Break by default, with no clean-up: `up` then
    left its run file behind, and whatever else a `finally` would have done.
    """
    import signal

    if hasattr(signal, "SIGBREAK"):
        try:
            signal.signal(signal.SIGBREAK, signal.default_int_handler)
        except ValueError:  # not the main thread (tests)
            pass


def _description() -> str:
    """The module's text for --help, without the commands of features the release leaves out (preview.py)."""
    if preview.CONCERTO:
        return __doc__
    out, skip = [], False
    for line in __doc__.splitlines():
        if line.startswith("    ") and not line.startswith("     "):
            skip = line.split()[0] == "team" or line.strip().startswith("up --mode conductor")
        if not skip:
            out.append(line)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    _break_is_ctrl_c()
    parser = argparse.ArgumentParser(prog=PROG, description=_description(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"GPUEnsemble {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("gpus", help="list the GPU bandwidth table the planner uses (Markdown)")

    p_desc = sub.add_parser("describe", help="print a model's per-layer profile as JSON")
    p_desc.add_argument("model")

    p_plan = sub.add_parser("plan", help="place a model on the GPUs and estimate its speed")
    p_plan.add_argument("model")
    p_plan.add_argument("--rig", help="rig description JSON (default: detect this PC's GPUs)")
    p_plan.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
    p_plan.add_argument("--mode", choices=["auto", "whole", "moe"], default="auto")
    p_plan.add_argument("--kv", choices=["auto", "f16", "q8_0", "q4_0"], default="auto",
                        help="KV cache type (default auto: q8_0 only when it is clearly faster)")
    p_plan.add_argument("--chunk", choices=["auto", "512", "1024", "2048", "4096"], default="auto",
                        help="tokens of a prompt chunk, llama.cpp -ub (default auto: 512, or longer when weights stay in RAM and it costs generation little)")
    p_plan.add_argument("--ram-gib", type=float, default=None,
                        help="RAM for weights (default: the rig file, or all but max(8 GiB, 20%%) of this PC's RAM)")
    p_plan.add_argument("--split-experts", action="store_true",
                        help="MoE models: plan for an executor that keeps part of a layer's experts on the GPU "
                             "and streams the rest over PCIe when that is faster (the rig file's expert_path). "
                             "llama.cpp cannot run that plan, so `up` and the default of `plan` do not make it")

    p_args = sub.add_parser("args", help="print the llama.cpp command for the plan")
    p_run = sub.add_parser("run", help="plan, then start llama.cpp with that placement")
    for p in (p_args, p_run):
        p.add_argument("model")
        p.add_argument("--rig", help="rig description JSON (default: detect this PC's GPUs)")
        p.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
        p.add_argument("--mode", choices=["auto", "whole", "moe"], default="auto")
        p.add_argument("--kv", choices=["auto", "f16", "q8_0", "q4_0"], default="auto")
        p.add_argument("--chunk", choices=["auto", "512", "1024", "2048", "4096"], default="auto")
        p.add_argument("--ram-gib", type=float, default=None)
        p.add_argument("--tool", choices=["server", "bench"], default="server",
                       help="llama-server/llama-cli (default) or llama-bench argument style")
    p_args.add_argument("--exe", default=None, help="program name to print (default llama-server, or llama-bench with --tool bench)")
    p_args.add_argument("--windows", action="store_true", help="print a PowerShell line")
    p_run.add_argument("--exe", default=None,
                       help="path to llama-server, llama-cli or llama-bench (default: the one `setup` installed)")
    p_run.add_argument("extra", nargs="*", help="extra arguments passed to llama.cpp (after --)")

    p_rec = sub.add_parser("recommend", help="which models this PC can run, and the best one")
    p_rec.add_argument("--rig", help="rig description JSON (default: detect this PC)")
    p_rec.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
    p_rec.add_argument("--min-speed", type=float, default=MIN_SPEED,
                       help=f"tokens/s the recommended model must reach with half the context filled (default {MIN_SPEED:g})")
    p_rec.add_argument("--ram-gib", type=float, default=None)
    p_rec.add_argument("--catalog", help="model catalog JSON (default: the built-in one)")

    p_state = sub.add_parser("state", help="what the Windows app shows: GPUs, other PCs and models, as JSON")
    p_state.add_argument("--rig", help="rig description JSON (default: detect this PC)")
    p_state.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
    p_state.add_argument("--min-speed", type=float, default=MIN_SPEED,
                         help=f"tokens/s the recommended model must reach (default {MIN_SPEED:g})")
    p_state.add_argument("--ram-gib", type=float, default=None)
    p_state.add_argument("--catalog", help="model catalog JSON (default: the built-in one)")
    p_state.add_argument("--dir", default=None, help="models folder (default: the GPUEnsemble home)")

    p_cat = sub.add_parser("catalog", help="update the list of models: the newest checked list from the "
                           "repository, new models found on Hugging Face, and the start of each one's file")
    p_cat.add_argument("--update", action="store_true", help="fetch and read (without it: show where the list is)")
    p_cat.add_argument("--no-discover", action="store_true", help="do not look for new models on Hugging Face")
    p_cat.add_argument("--add", metavar="REPO", help="put a model from Hugging Face on this PC's own list: "
                       "owner/name, or a link to the repository or to one of its .gguf files")
    p_cat.add_argument("--quant", help="the quantization to take with --add (default: the one in the file "
                       "link, else Q4_K_M)")
    p_cat.add_argument("--name", help="the name shown for a model added with --add")
    p_cat.add_argument("--remove", metavar="ID", help="take a model added with --add off the list "
                       "(its downloaded file is kept)")

    p_pull = sub.add_parser("pull", help="download a catalog model from Hugging Face")
    p_pull.add_argument("model_id", help="catalog id, as `models` or `recommend` lists it")
    p_list = sub.add_parser("models", help="list the catalog and what is downloaded")
    for p in (p_pull, p_list):
        p.add_argument("--dir", default=None,
                       help="models folder (default: GPUENSEMBLE_HOME\\models, else %%LOCALAPPDATA%%\\GPUEnsemble\\models "
                            "or ~/.cache/gpuensemble/models)")
        p.add_argument("--catalog", help="model catalog JSON (default: the built-in one)")

    p_setup = sub.add_parser("setup", help="download llama.cpp for this PC")
    p_setup.add_argument("--backend", choices=["auto", "cuda", "vulkan", "cpu"], default="auto",
                         help="default auto: CUDA 12.4 with a recent NVIDIA driver, else Vulkan, else CPU")
    p_setup.add_argument("--tag", default=DEFAULT_TAG,
                         help=f"llama.cpp release (default {DEFAULT_TAG}, the one measured; `latest` for the newest)")
    p_setup.add_argument("--force", action="store_true", help="download again even if it is installed")

    p_up = sub.add_parser("up", help="pick, download and start the best model for this PC")
    p_up.add_argument("--model", help="catalog id or a .gguf file (default: the recommended model)")
    p_up.add_argument("--rig", help="rig description JSON (default: detect this PC)")
    p_up.add_argument("--ctx", type=int, default=None,
                      help="context length in tokens (default auto: the longest this PC holds at about the speed of "
                           f"{AUTO_CONTEXT_BASE}, up to the model's own limit)")
    p_up.add_argument("--min-speed", type=float, default=MIN_SPEED,
                      help=f"tokens/s the recommended model must reach (default {MIN_SPEED:g})")
    p_up.add_argument("--kv", choices=["auto", "f16", "q8_0", "q4_0"], default="auto")
    p_up.add_argument("--chunk", choices=["auto", "512", "1024", "2048", "4096"], default="auto",
                      help="tokens of a prompt chunk, llama.cpp -ub (default auto: 512, or longer when weights stay in RAM and it costs generation little)")
    p_up.add_argument("--ram-gib", type=float, default=None)
    p_up.add_argument("--dir", default=None, help="models folder (default: the GPUEnsemble home)")
    p_up.add_argument("--catalog", help="model catalog JSON (default: the built-in one)")
    p_up.add_argument("--exe", default=None, help="llama-server to use (default: the one `setup` installs)")
    p_up.add_argument("--threads", type=int, default=None,
                      help="CPU threads for the model (-t; default: every logical processor of this PC; the own engine "
                           "then generates with the cores of one processor)")
    p_up.add_argument("--engine", choices=["llama.cpp", "own", "auto"], default="llama.cpp",
                      help="what runs the model: llama.cpp (default), or own = GPUEnsemble's own engine (experimental: "
                           "gpt-oss on this PC's NVIDIA cards, faster on long prompts, slower at generating; a card on "
                           "another PC is used too when gpue-server was built with GGML_RPC), or auto = the own "
                           "engine when a gpue-server is on this PC and can run the model, llama.cpp otherwise "
                           "and when the engine does not start")
    p_up.add_argument("--engine-exe", default=None,
                      help="with --engine own or auto: path of gpue-server (default: the GPUENSEMBLE_ENGINE_EXE "
                           "variable, then gpue-server in the engine folder of the GPUEnsemble home)")
    p_up.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 for the LAN)")
    p_up.add_argument("--port", type=int, default=8080)
    p_up.add_argument("--yes", "-y", action="store_true", help="download without asking")
    p_up.add_argument("--open", action="store_true", help="open the chat page in the browser when ready")
    p_up.add_argument("--no-handoff", action="store_true",
                      help="send long chats to the model as they are: by default, a chat that nears the end of the "
                           "context has its older part summarized into a handoff memo, and goes on")
    p_up.add_argument("--weights", choices=["auto", "send", "fetch"], default="auto",
                      help="how a PC that lends GPUs gets its share of the weights the first time: send them from "
                           "this PC, or let it fetch them from Hugging Face itself (default auto: fetch when that "
                           "PC is at another site, send on a LAN)")
    p_up.add_argument("--run", choices=["auto", "here", "there"], default="auto",
                      help="where llama-server runs when the whole model fits on one other PC: there, with its API "
                           "passed on to this PC, or here with that PC's cards over the network (default auto: "
                           "there when that PC's worker allows it and it is at least 10%% faster)")
    p_up.add_argument("--no-warmup", action="store_true",
                      help="say ready as soon as the model is loaded, without first sending a few short requests")
    p_up.add_argument("--no-hold-clocks", action="store_true",
                      help="do not hold a Vulkan device open on this PC's cards while the model runs (held when "
                           "the model is split, so that the cards keep their clocks while they wait; Windows)")
    p_up.add_argument("--kick-clocks", action="store_true",
                      help="set the card that drives the display to work for 300 ms every 3 s while tokens are "
                           "generated, in a process of its own, so that it does not fall to a low clock between its "
                           "turns, also when the whole model is on the cards (by default only when the CPU computes "
                           "part of the model: measured on the development PC 8.6 -> 11 tokens/s then, and no "
                           "change otherwise; about 170 MiB of that card's memory and 15 W; needs the held cards, "
                           "so not with --no-hold-clocks; Windows)")
    p_up.add_argument("--no-kick-clocks", action="store_true",
                      help="never set the card with the display to work between its turns")
    p_up.add_argument("--boost", action="store_true",
                      help="boost mode: lock the graphics clocks of this PC's cards that run the model (nvidia-smi "
                           "-lgc) until it stops, so that they do not slow down while they wait; asks for "
                           "administrator rights; Windows; more power")
    p_up.add_argument("extra", nargs="*", help="extra arguments passed to llama-server (after --)")
    concerto: list[argparse.ArgumentParser] = []
    if preview.CONCERTO:  # not in the public release yet (preview.py)
        p_up.add_argument("--mode", choices=["ensemble", "conductor"], default="ensemble",
                          help="ensemble (default): one model split over the cards; conductor: a model of its own on "
                               "each card, directed by a main model on the largest card (experimental; the team is "
                               "picked from the cards and the catalog unless --team gives it; `team` shows it first)")
        p_up.add_argument("--best", action="store_true",
                          help="with --mode conductor and no --team: the best-ranked models for the cards, downloading "
                               "what is missing (default: the downloaded ones first)")
        p_up.add_argument("--team", default=None, metavar="FILE",
                          help="with --mode conductor: which model runs on which card and in which role "
                               "(see planner/examples/team-e5.json)")
        p_team = sub.add_parser("team", help="conductor mode: which model would run on which card, and in which role")
        p_team.add_argument("--rig", help="rig description JSON (default: detect this PC)")
        p_team.add_argument("--ctx", type=int, default=8192, help="context length in tokens (default 8192)")
        p_team.add_argument("--ram-gib", type=float, default=None)
        p_team.add_argument("--catalog", help="model catalog JSON (default: the built-in one)")
        p_team.add_argument("--port", type=int, default=8080, help="the port up will listen on (the members get the "
                            "ones after it +10)")
        p_team.add_argument("--save", metavar="FILE", help="write the team to FILE (for up --mode conductor --team FILE)")
        p_team.add_argument("--dir", default=None, help="models folder (default: the GPUEnsemble home)")
        p_team.add_argument("--best", action="store_true",
                            help="the best-ranked models for these cards, downloaded or not (default: the downloaded ones "
                                 "first, with better ones proposed)")
        for p in (p_up, p_team):
            p.add_argument("--image", metavar="MODEL[@GPU]", default=None,
                           help="with conductor mode and no --team: add a picture member (stable-diffusion.cpp) on a "
                                "card of its own, by default this PC's smallest; models: "
                                + ", ".join(m["id"] for m in imagegen.IMAGE_MODELS))
            p.add_argument("--video", metavar="MODEL[@GPU]", default=None,
                           help="with conductor mode and no --team: add a video member (stable-diffusion.cpp; ComfyUI for minimax-h3) on a "
                                "card of its own, by default this PC's largest; models: "
                                + ", ".join(m["id"] for m in imagegen.VIDEO_MODELS if m.get("available", True)))
        concerto = [p_team]
    for p in (p_plan, p_args, p_run, p_rec, p_up, p_state, *concerto):
        p.add_argument("--remote", action="append", metavar="FILE|auto",
                       help="GPUs on another PC: a file as `worker` prints it, or auto to find workers started "
                            "with --lan on the LAN and on this PC's Tailscale network (auto:ADDRESS,... asks "
                            "those addresses only); repeatable")

    p_mon = sub.add_parser("monitor", help="the running model's speed and each card's memory, temperature, "
                           "clocks and load (which part holds the others back)")
    p_mon.add_argument("--every", type=float, default=None, metavar="SECONDS",
                       help="read again every SECONDS until stopped (default: once)")
    p_mon.add_argument("--count", type=int, default=None, help="stop after this many readings")
    p_mon.add_argument("--json", action="store_true", help="one JSON object per reading (what the app reads)")

    p_find = sub.add_parser("find", help="list the workers on the LAN and this PC's Tailscale network")
    p_find.add_argument("--at", help="ask these addresses only, e.g. 192.168.10.2")
    p_find.add_argument("--port", type=int, default=worker.DEFAULT_PORT,
                        help=f"the workers' port (default {worker.DEFAULT_PORT}; they answer on the next one)")

    p_work = sub.add_parser("worker", help="lend this PC's GPUs to GPUEnsemble on another PC (llama.cpp RPC)")
    p_work.add_argument("--host", default=None,
                        help="address to listen on: this PC's address on the network to the main PC "
                             "(default 127.0.0.1, this PC only; with --lan, every network)")
    p_work.add_argument("--lan", action="store_true",
                        help="let main PCs on the LAN find these GPUs (up --remote auto); each one is approved "
                             "here once, by typing y, and remembered")
    p_work.add_argument("--port", type=int, default=worker.DEFAULT_PORT,
                        help=f"port to listen on (default {worker.DEFAULT_PORT})")
    p_work.add_argument("--device", help="GPUs to lend, e.g. CUDA0,CUDA1 or Vulkan0 (default: every GPU)")
    p_work.add_argument("--cache", action="store_true",
                        help="keep the weights the main PC sends on this PC, so later loads of the same model are fast")
    p_work.add_argument("--serve", action="store_true",
                        help="let the main PC start a whole model on this PC when it fits on these GPUs alone: this PC "
                             "then downloads the model and runs it itself, which is faster than lending the GPUs")
    p_work.add_argument("--exe", default=None, help="ggml-rpc-server to use (default: the one `setup` installs)")
    p_work.add_argument("--allow", help="addresses or networks that may use these GPUs, e.g. 192.168.10.1 or "
                                        "192.168.10.0/24 (needed with --host other than 127.0.0.1)")
    p_work.add_argument("--ask-tailscale", action="store_true",
                        help="with --lan: ask here about PCs signed in to Tailscale with this PC's account too "
                             "(default: they are let in without asking)")
    p_work.add_argument("--trust-lan", action="store_true",
                        help="with --lan: let main PCs on the same LAN in without asking, when Windows treats that "
                             "network as private (a home network); type deny <address> to refuse one")
    p_work.add_argument("--allow-any", action="store_true",
                        help="let anyone who can reach --host connect (the RPC server has no password)")

    args = parser.parse_args(argv)
    if args.command == "gpus":
        from .gpu_table import markdown_table

        print(markdown_table())
        return 0
    if args.command == "up":
        return _up(args)
    if args.command == "setup":
        return _setup(args)
    if args.command == "recommend":
        return _recommend(args)
    if args.command == "team":
        return _team(args)
    if args.command == "state":
        return _state(args)
    if args.command == "pull":
        return _pull(args)
    if args.command == "models":
        return _models(args)
    if args.command == "catalog":
        return _catalog(args)
    if args.command == "worker":
        return _worker(args)
    if args.command == "monitor":
        return _monitor(args)
    if args.command == "find":
        return _find_cmd(args)
    try:
        model, path = _named_model(args.model, needs_file=args.command == "run")
        if args.command == "describe":
            print(model.to_json())
            return 0
        devices, host = _hardware(args)
        if args.command in ("args", "run") or not args.split_experts:
            # llama.cpp keeps a layer's experts on the GPU or in RAM as a whole and cannot stream them
            # over PCIe, so plan for what it can do: `plan` then shows what `up` runs.
            host.expert_path = "cpu"
        # llama-bench's prompt test asks for the logits of every token of a chunk; llama-server for the last one's.
        host.all_logits = getattr(args, "tool", "server") == "bench"
        plan = make_plan(model, devices, host, context=args.ctx, mode=args.mode, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
        command = llama_command(plan, model, devices, tool=args.tool, threads=host.threads, ram_bytes=host.ram_bytes) if args.command in ("args", "run") else None
    except (GGUFError, PlanError, RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if command is None:
        print(format_plan(plan))
        return 0
    if args.command == "args":
        print(format_plan(plan))
        print()
        for note in command.notes:
            print(f"note: {note}")
        exe = args.exe or ("llama-bench" if args.tool == "bench" else "llama-server")
        print(command.shell(exe, windows=args.windows))
        return 0
    if path is None:
        print("error: run needs the .gguf file, not a profile", file=sys.stderr)
        return 1
    args.exe = args.exe or _default_exe(args.tool)
    if args.exe is None:
        print(f"error: no llama.cpp found; run `{PROG} setup` or pass --exe", file=sys.stderr)
        return 1
    print(format_plan(plan), file=sys.stderr)
    if not _rpc_servers_up(command, lambda s: print(s, file=sys.stderr, flush=True)):
        return 1
    print("starting: " + command.shell(args.exe, model=path, extra=args.extra), file=sys.stderr)
    return run(args.exe, command, path, args.extra,
               ready_timeout=READY_TIMEOUT + remote_load_seconds(plan, devices))
