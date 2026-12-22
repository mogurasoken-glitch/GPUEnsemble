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
    up --mode fortissimo             the largest model the PCs hold together: the RAM that other
                                     PCs lend (worker --lend-ram) and this PC's drive count too
    up --engine auto                 run the model with GPUEnsemble's own engine (beta) where it
                                     can, llama.cpp otherwise (gpt-oss and Qwen-family models)
    up --see                         start a model that reads pictures with its picture reader, so
                                     that the chat page can attach pictures (off unless given)
    models                           list the catalog and which models are downloaded
    models --delete ID               delete a downloaded model's files
    catalog --update                 bring the list of models up to date (repository, Hugging Face)
    catalog --add REPO [--quant Q]   put any GGUF model on Hugging Face on this PC's own list
    catalog --add FILE.gguf          put a .gguf file that is on this PC already on that list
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

They also take --skip-gpu NAME (repeatable): leave that card out, by its name
as ``state`` lists it (or CUDA1 for a card of this PC). The Windows app passes
it for the cards unticked in its manual choice of GPUs.

MODEL is a .gguf file (any part of a split model), a profile .json written
by ``describe`` or by hand (see planner/examples/), or a catalog id as
``models`` lists them: the downloaded file if there is one, else the
catalog's own description of the model.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import re
import os
import sys
import time
import webbrowser

from .devices import (GIB, Device, Host, available_ram_bytes, detect_gpus, detect_host, is_loopback, leave_out, lent_ram, load_gpus, load_rig, other_cards,
                      ram_for_weights_now)
from .discovery import (cannot_link, discovery_port, find_workers, is_this_pc, measure_rtt, older_version_note,
                        one_address_each)
from .fetch import Piece, ask_to_fetch, stage_tensors
from .gguf import GGUFError, read_model
from .hub import find_local, home_dir, models_dir, pull, source_url
from .llamabin import DEFAULT_TAG, current, installed, running_tag, setup
from .model import ModelProfile, profile_from_gguf
from .llamacpp import PRE_TOKENIZER_ALIASES, READY_TIMEOUT, LineLog, llama_command, reader_args, run
from .ownengine import (Placement, engine_command, engine_features, engine_placement, engine_runtime_folders,
                        find_engine)
from .ownengine import auto_context as engine_auto_context
from .ownengine import runs as engine_runs
from .ownengine import ARCHITECTURES as ENGINE_ARCHITECTURES
from .ownengine import CHECKED_PLACED_ARCHITECTURES as ENGINE_CHECKED_PLACED
from .ownengine import DRAFT_HOST_FEATURE as ENGINE_DRAFT_HOST
from .ownengine import PRE_ALIAS_FEATURE as ENGINE_PRE_ALIAS
from .ownengine import can_copy as engine_can_copy
from .ownengine import can_draft as engine_can_draft
from .plan import (AUTO_CONTEXT_BASE, Plan, PlanError, auto_context, fortissimo_note, make_plan, other_pc_cards,
                   remote_load_seconds, serving_pc)
from .recommend import MIN_SPEED, evaluate, format_table, load_catalog, pick, pick_downloaded_first
from .remote import profile_of
from . import __version__
from . import appstate, boost, cadenza, cardhold, cardkick, catalogs, chatstore, comfyvideo, conductor, debate, diskprobe, enginepage, handoff, homelan, hub, imagegen, monitor, mtp, preview, route, runaway, serving, tailscale, teamchoice, updates, worker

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
        f"weights in RAM: {plan.cpu_bytes / GIB:.1f} GiB"
        + (f"   experts left on the drive: {plan.disk_bytes / GIB:.1f} GiB" if plan.disk_bytes else ""),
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
        f"engine:  GPUEnsemble's own (experimental)   context: {p.context} tokens   prompt chunk: {p.chunk} tokens",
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
    # Fortissimo mode (`up --mode fortissimo`, --pool-ram): the RAM that other PCs lend counts too.
    pool = {"pool_ram": True} if getattr(args, "pool_ram", False) else {}
    for path in getattr(args, "remote", None) or []:
        if path == "auto" or path.startswith("auto:"):
            remote = found_remote(path, wait, remember=not args.rig, **pool)
        else:
            remote = load_remote(path, **pool)
            print(f"remote: {sum(1 for d in remote if not d.ram)} GPU(s) from {path}: " +
                  ", ".join(f"{d.name} ({d.rpc})" for d in remote), file=sys.stderr)
        devices = devices + remote
    if pool and not any(d.ram for d in devices):
        print(f"note: no other PC lends its RAM (start `{PROG} worker --lan --lend-ram` on the PCs that should): "
              "the plan uses the GPUs and this PC's RAM (and, for a MoE model too large for them, its file on "
              "this PC's drive)", file=sys.stderr)
    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        raise ValueError("two GPUs have the same name; rename one in the rig or --remote file")
    devices, _, notes = leave_out(devices, getattr(args, "skip_gpu", None))
    for note in notes:
        print(f"note: {note}", file=sys.stderr)
    return devices, host


PCS_FILE = "pcs.json"


def saved_addresses(home: str | None = None) -> list[str]:
    """The other PCs' addresses the user added by hand (the app's 「アドレスで追加」), from <home>/pcs.json."""
    try:
        with open(os.path.join(home or home_dir(), PCS_FILE), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return []
    items = data.get("addresses") if isinstance(data, dict) else None
    return [str(a).strip() for a in items or [] if isinstance(a, str) and str(a).strip()][:32]


# The PCs that lent their GPUs to this one lately (<home>/seen-pcs.json): asked at their address on each
# look, and once more with a longer wait when they did not answer. A PC over Tailscale was found on some
# readings and not on others, and each time it was missed the list of models changed under the user
# (a viewer's report, 2026-12-17).
SEEN_FILE = "seen-pcs.json"
SEEN_DAYS = 14
SEEN_WAIT = 4.0


def seen_pcs(home: str | None = None, now: float | None = None) -> dict[str, dict]:
    """address -> {"name", "port", "t"} of the workers that answered within ``SEEN_DAYS``."""
    try:
        with open(os.path.join(home or home_dir(), SEEN_FILE), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    pcs = data.get("pcs") if isinstance(data, dict) else None
    if not isinstance(pcs, dict):
        return {}
    now = time.time() if now is None else now
    out = {}
    for address, item in pcs.items():
        if isinstance(item, dict) and isinstance(item.get("port"), int) \
                and now - float(item.get("t") or 0) < SEEN_DAYS * 86400:
            out[str(address)] = item
    return dict(list(out.items())[:32])


def remember_pcs(workers, home: str | None = None, now: float | None = None) -> None:
    """Keeps the workers that answered (not this PC's own) in ``SEEN_FILE``."""
    home = home or home_dir()
    now = time.time() if now is None else now
    pcs = seen_pcs(home, now)
    for w in workers:
        if not is_this_pc(w):
            pcs[w.address] = {"name": w.name, "port": w.port, "t": now}
    try:
        os.makedirs(home, exist_ok=True)
        tmp = os.path.join(home, SEEN_FILE + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"pcs": pcs}, f)
        os.replace(tmp, os.path.join(home, SEEN_FILE))
    except OSError:
        pass


def _find(spec: str, port: int = worker.DEFAULT_PORT, remember: bool = False):
    """The workers that answer: at the addresses of auto:ADDR,..., else on the LAN and this PC's tailnet.

    With ``remember`` (the app's readings and `up`), the PCs that answered lately (``seen_pcs``) are asked too,
    and those that do not answer at once are asked again with a longer wait before they are left out.
    """
    if ":" in spec:
        # ADDR or ADDR:PORT (a worker started with another --port, e.g. a second one on that PC)
        by_port: dict[int, list[str]] = {}
        for item in (a.strip() for a in spec.split(":", 1)[1].split(",")):
            if not item:
                continue
            addr, sep, p = item.rpartition(":")
            if sep and p.isdigit() and ":" not in addr:
                by_port.setdefault(int(p), []).append(addr)
            else:
                by_port.setdefault(port, []).append(item)
        found = []
        for p, at in by_port.items():
            found += find_workers(at=at, port=discovery_port(p))
        return found
    # A broadcast does not cross Tailscale: ask each PC of the tailnet that is online. A broadcast does not
    # reach another subnet either (a guest Wi-Fi, a second router): the addresses the user typed in the app
    # (<home>/pcs.json) are asked as well.
    seen = seen_pcs() if remember else {}
    also = [p.address for p in tailscale.peers(tailscale.read_status())] + saved_addresses() + list(seen)
    workers = find_workers(port=discovery_port(port), also=also)
    if remember:
        answered = {w.address for w in workers} | {w.name.lower() for w in workers}
        late: dict[int, list[str]] = {}
        for address, item in seen.items():
            if address not in answered and str(item.get("name", "")).lower() not in answered:
                late.setdefault(discovery_port(item["port"]), []).append(address)
        for p, at in late.items():
            again = find_workers(at=at, port=p, timeout=SEEN_WAIT)
            for w in again:
                print(f"remote: {w.name} at {w.endpoint} answered late (asked again)", file=sys.stderr)
            for address in at:
                if not any(w.address == address for w in again):
                    print(f"remote: {seen[address].get('name') or address} at {address} lent its GPUs lately "
                          f"but did not answer now (its worker may be stopped, or the PC is off)", file=sys.stderr)
            workers += again
        remember_pcs([w for w in workers if w.allowed])
    return one_address_each(workers, tailscale.is_tailnet_address)


def _drive(args: argparse.Namespace, host: Host, path: str | None, log) -> None:
    """Fortissimo mode: tell the plan how fast the drive with the model file is, so that it may leave
    experts in the file (plan: "Experts left in the model file"). ``--disk-gbs`` gives the rate (0: no
    such plans); else the drive is measured once with a short read of ``path`` (``diskprobe``)."""
    if not getattr(args, "pool_ram", False) or host.disk_bandwidth or getattr(args, "_drive_measured", False):
        return
    given = getattr(args, "disk_gbs", None)
    if given is not None:
        host.disk_bandwidth = max(0.0, given) * 1e9
        args._drive_measured = True
        return
    if not path or not os.path.isfile(path):
        return
    args._drive_measured = True
    rate = diskprobe.read_rate(diskprobe.largest_part(path))
    if rate is None:
        log("note: the drive with the model file could not be measured, so plans keep every expert on a GPU or "
            "in RAM (--disk-gbs N gives its rate)")
        return
    host.disk_bandwidth = diskprobe.mapped_rate(rate)
    log(f"drive: the model file's drive reads at {rate / 1e9:.2f} GB/s; experts left in the file would come in at "
        f"about {host.disk_bandwidth / 1e9:.2f} GB/s")


# Tokens/s the model that `up --mode fortissimo` picks by itself must reach: the mode is for the largest
# model that runs at all (the hand-made runs of 2026-12-04/05 gave 1.9 to 5.2 tokens/s).
FORTISSIMO_MIN_SPEED = 1.0

# How long `up` waits for a worker's user to type y the first time (Ctrl+C goes on without it).
APPROVAL_WAIT = 120.0


def found_remote(spec: str, wait: float = 0.0, sleep=time.sleep, workers=None, pool_ram: bool = False,
                 llama: str | None = None, remember: bool = False):
    """GPUs of the workers that answer on the LAN or the tailnet (--remote auto) and let this PC in.

    With ``pool_ram`` (Fortissimo mode), also the RAM of the workers that lend it (``devices.lent_ram``).
    A worker whose llama.cpp cannot talk to this PC's (``llama``, by default the release `up` runs here;
    ``discovery.cannot_link``) is left out with a note that says which PC to update.

    Asked by broadcast, this PC's own worker answers too; it is left out, as
    its GPUs are used here directly. Named addresses (auto:ADDR) are used as given.
    With ``wait``, a worker that has not let this PC in yet is asked again
    for up to that many seconds, so that its user can type y there.
    """
    if workers is None:
        workers = _find(spec, remember=remember)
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
    if llama is None:
        llama = running_tag(installed())
    for w in used:
        problem = cannot_link(w, llama) if w.allowed else None
        if problem:
            print(f"remote: {problem}", file=sys.stderr)
        elif w.allowed:
            far = ""
            if not is_loopback(w.endpoint):
                # The time per token on that PC depends on it: a few ms on a LAN, far more between sites.
                w.rtt = measure_rtt(w)
                if w.rtt is not None:
                    far = f" (round trip {w.rtt * 1000:.1f} ms)"
            entries = w.rig_entries()
            gpus = load_gpus(entries) + (lent_ram(entries) if pool_ram else [])
            devices += gpus
            print(f"remote: {w.name} at {w.endpoint}{far}: " + ", ".join(d.name for d in gpus), file=sys.stderr)
            for note in older_version_note([w]):
                print(f"note: {note}", file=sys.stderr)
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
        # (layers kept in another PC's RAM go there whole: ``cpu_experts`` are this PC's)
        tensors = stage_tensors(model, s.first_layer, s.last_layer, [] if dev.ram else cpu_experts,
                                head=s is stages[-1])
        # The worker answers beside its cards' server, also for the RAM it lends (Fortissimo mode):
        # both servers keep the weights in the same folder.
        wanted.setdefault(dev.rpc_fetch_at or dev.rpc, []).extend(
            Piece(urls[t.part], t.start, t.size) for t in tensors)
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


def _route(args: argparse.Namespace) -> int:
    """Run the router in front of a small and a large model on the user's own PCs until Ctrl+C."""
    local = route.Backend("small", args.local, args.local_model or None, args.local_think)
    strong = route.Backend("large", args.strong, args.strong_model or None, args.strong_think)
    for b in (local, strong):
        why = route.local_only(b.base)
        if why:
            print(f"error: {why}", file=sys.stderr)
            return 1
    router = route.Router(local, strong, threshold=args.threshold, judge=args.judge,
                          easy_models=tuple(w.strip().lower() for w in args.easy_models.split(",") if w.strip()))
    stats = route.Stats(args.log)
    try:
        front = route.Front((args.host, args.port), router, stats)
    except OSError as e:
        print(f"error: cannot listen on {args.host}:{args.port}: {e}", file=sys.stderr)
        return 1
    print(f"route: http://{args.host}:{args.port} -> small {local.base} (score <= {args.threshold}) / large {strong.base}; "
          f"judge {args.judge}; stats at {route.STATS_PATH}", file=sys.stderr, flush=True)
    try:
        front.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        front.server_close()
    return 0


def _find_cmd(args: argparse.Namespace) -> int:
    workers = _find("auto:" + args.at if args.at else "auto", args.port)
    if not workers:
        # (the addresses typed in the app are asked too: say so, or a saved address looks ignored)
        typed = [] if args.at else saved_addresses()
        asked = f", nor at the saved address{'es' if len(typed) > 1 else ''} {', '.join(typed)}" if typed else ""
        print(f"no worker answered on the LAN or this PC's Tailscale network{asked} "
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


def load_remote(path: str, pool_ram: bool = False):
    """GPUs on other PCs from a --remote file: {"gpus": [...]} as ``worker`` prints it, or the list.
    With ``pool_ram`` (Fortissimo mode), also the RAM those PCs lend (``devices.lent_ram``)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    entries = data.get("gpus") if isinstance(data, dict) else data
    if not isinstance(entries, list) or not all(isinstance(e, dict) and e.get("rpc") for e in entries):
        raise ValueError(f"{path}: every GPU in a --remote file needs \"rpc\": \"host:port\"")
    return load_gpus(entries) + (lent_ram(entries) if pool_ram else [])


def _recommend(args: argparse.Namespace) -> int:
    try:
        devices, host = _hardware(args)
        host.expert_path = "cpu"  # the plan is carried out by llama.cpp
        _drive(args, host, diskprobe.largest_gguf(models_dir()) if getattr(args, "pool_ram", False) else None,
               lambda s: print(s, file=sys.stderr, flush=True))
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
    raise LookupError(unknown_id(model_id, entries))


def unknown_id(model_id: str, entries: list[dict]) -> str:
    """The error for an id the catalog does not have: the closest ids, not all of them (the list has about 60)."""
    import difflib

    ids = [e["id"] for e in entries]
    close = difflib.get_close_matches(model_id.lower(), ids, n=3, cutoff=0.7)
    close += [i for i in ids if model_id.lower() in i and i not in close][: 5 - len(close)]
    hint = f"did you mean: {', '.join(close)}? " if close else ""
    return f"{model_id} is not in the catalog; {hint}`{PROG} models` lists every id"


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


def reserve_for_projector(plan_on, devices: list, room: int):
    """Room for a model's projector (``up --see``): (devices, plan's first card or None, problem or None).

    llama-server loads the projector on the first card of ``-dev``, the plan's first stage with layers, so
    ``room`` bytes are kept free there and the model is planned again until that card is the one with the
    room (the planner may pick another first card once the room is gone, as ``conductor.plan_with_projector``
    found). A first card on another PC is a problem ("remote"): its projector is not this PC's to load.
    ``plan_on(devices)`` plans the model and may raise PlanError (problem "fit").
    """
    start, reserved = devices, set()
    while True:
        try:
            plan = plan_on(devices)
        except PlanError:
            return start, None, "fit"
        first = next((s.device for s in plan.stages if s.n_layers), None)
        card = next((d for d in devices if d.name == first), None)
        if card is None:
            return devices, None, None  # all on the CPU: the projector is too
        if card.is_remote:
            return start, None, "remote"
        if first in reserved:
            return devices, first, None
        reserved.add(first)
        devices = [dataclasses.replace(d, reserve_bytes=d.reserve_bytes + room) if d.name == first else d
                   for d in devices]


# `up --see`: the picture reader goes on the card beside the model only where the model keeps this share of
# its speed with the reader's room taken from the card. Otherwise it runs on the CPU (llama-server's
# --no-mmproj-offload) and every layer stays where it was: reading a picture then takes longer, but each
# answer keeps its speed. Measured on a 4 GB RTX 3050 Laptop with Qwen3.5-4B (2026-12-14): the reader's room
# moved 15 of 32 layers to the CPU, 51 -> 18 tokens/s for every answer, pictures or not.
SEE_KEEPS = 0.85


def place_projector(plan_on, devices: list, room: int):
    """Where the picture reader of ``up --see`` goes: (devices, card, why not on a card).

    On a card: ``card`` is the one llama-server loads it on, and ``devices`` keep ``room`` bytes free there
    (``reserve_for_projector``). On the CPU: ``card`` is None, ``devices`` are as given, and the third value
    says why in words for a note: the model would lose too much speed beside it (``SEE_KEEPS``), the two do
    not fit together, the plan's first card is on another PC, or no layer is on a card at all.
    """
    try:
        plain = plan_on(devices)
    except PlanError:
        return devices, None, "the model does not fit on the cards as it is"  # (`up` says so next)
    kept, card, problem = reserve_for_projector(plan_on, devices, room)
    if problem == "remote":
        return devices, None, "the model's first layers are on another PC's card"
    if problem:
        return devices, None, f"the model and the reader ({room / GIB:.1f} GiB) do not fit on the cards together"
    if card is None:
        return devices, None, "no layer of the model is on a card"
    beside = plan_on(kept)
    if beside.tokens_per_second < SEE_KEEPS * plain.tokens_per_second:
        return devices, None, (f"beside the model on {card} it would slow every answer to about "
                               f"{beside.tokens_per_second:.0f} from {plain.tokens_per_second:.0f} tokens/s")
    return kept, card, None


def projector_for(entry: dict | None, path: str, args: argparse.Namespace, log) -> str | None:
    """The projector (mmproj .gguf) that lets a model read pictures: next to a model file the user named or
    added from this PC, else the catalog model's own, downloaded after a yes. None, with a note, when the
    model has none."""
    folder = os.path.dirname(os.path.abspath(path))
    near = sorted(f for f in os.listdir(folder) if hub.is_projector(f)) if os.path.isdir(folder) else []
    if entry is None or entry.get("path"):
        if near:
            return os.path.join(folder, near[0])
        log(f"note: --see: no projector (an mmproj .gguf file) next to {os.path.basename(path)}; "
            "the model starts without reading pictures")
        return None
    if not conductor.can_see(entry):
        log(f"note: --see: {entry['name']} does not read pictures; it starts as usual")
        return None
    try:
        return hub.pull_mmproj(entry, base=args.dir, confirm=lambda question: _confirm(question, args.yes))
    except (LookupError, OSError) as e:
        log(f"note: --see: {e}; the model starts without reading pictures")
        return None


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
    if there is not None and getattr(args, "see", False) and args.run != "there":
        # (the projector is loaded by this PC's llama-server; a model started by another PC's worker has none)
        log("note: --see: the model starts on this PC with the other PC's cards, not on the other PC itself, "
            "so that it can read pictures")
        return None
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
            # with the room kept free for another PC's desktop: this PC chooses the context for it
            ctx = auto_context(model, other_pc_cards(devices, plan.other_pc_rpc, keep_margin=True), host,
                               mode="whole", cards_only=True).context
        except PlanError:
            pass
        log(f"context: {ctx} tokens, the longest the other PC's cards hold at about the same speed as "
            f"{AUTO_CONTEXT_BASE} (the model's own limit: {model.max_context or 'not known'}; --ctx N chooses)")
    # Long chats: the handoff proxy listens where the API was asked for, and the relay behind it on 127.0.0.1.
    # The proxy also serves the chat page with the saved chats, so it runs with --no-handoff too.
    relay_at = ("127.0.0.1", handoff.free_port())
    try:
        front = handoff.start_front((args.host, args.port), relay_at[1], ctx, home_dir(), log,
                                    page=enginepage.page(False), root=False,
                                    carry=not getattr(args, "no_handoff", False), model=entry["name"])
    except OSError as e:
        log(f"error: this PC cannot listen on {args.host}:{args.port} ({e}); choose another --port")
        return 1
    front.resume = True  # (llama-server on the other PC)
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
            session = serving.ask(address, discovery_port(rpc_port), entry["id"], ctx, say,
                                    source=serving.source_of(entry))
        except OSError as e:
            # planned here from the catalog's description: the other PC, planning from the file, may find
            # that the longer context puts a layer on its CPU, and then runs it with the usual one
            if ctx <= args.ctx or "does not fit" not in str(e):
                raise
            log(f"note: the other PC cannot hold {ctx} tokens of context on its cards alone; asking for {args.ctx}")
            ctx = args.ctx
            if getattr(front, "handoff", None) is not None:
                front.handoff.fallback_context = ctx
            session = serving.ask(address, discovery_port(rpc_port), entry["id"], ctx, say,
                                    source=serving.source_of(entry))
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
        if entry.get("mine") and entry.get("hf_repo"):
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
        if front.handoff is not None:
            log(f"note: long chats are carried on: past {handoff.Sizes.for_context(ctx).trigger_tokens} tokens "
                "the older part is summarized into a handoff memo (--no-handoff turns it off)")
        log(f"ready: http://{shown}:{args.port}/v1 (the model runs on the PC at {address}; chat at "
            f"http://{shown}:{args.port}/chat, Ctrl+C stops it there)")
        if args.open:
            try:
                webbrowser.open(f"http://{shown}:{args.port}/chat")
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


def _mtp_head(choice: str, entry: dict | None, path: str, args, log):
    """The model's MTP head for ``--mtp auto`` (``mtp.MtpHead``), or None when it is off or the model has no
    separate head. A catalog model's head is downloaded into the model's folder (asked first, like the
    model); for a .gguf the user names, a head in the same folder is used."""
    if choice == "off":
        return None
    if entry is None:
        folder = os.path.dirname(os.path.abspath(path))
        heads = sorted(n for n in os.listdir(folder) if hub.is_mtp_head(n)) if os.path.isdir(folder) else []
        if not heads:
            return None
        head_path = os.path.join(folder, heads[0])
    else:
        try:
            head_path = hub.pull_mtp(entry, base=args.dir, say=log, confirm=lambda q: _confirm(q, args.yes))
        except LookupError as e:
            if "no MTP head" not in str(e):  # (most models have none: nothing to say)
                log(f"note: generating without the MTP head: {e}")
            return None
        except OSError as e:
            log(f"note: generating without the MTP head: it could not be downloaded ({e})")
            return None
    try:
        return mtp.read_head(head_path)
    except (GGUFError, ValueError, OSError) as e:
        log(f"note: generating without the MTP head: {e}")
        return None


def _mtp_args(head, card, log) -> list[str]:
    where = f"its attention on {card.name}, its experts in RAM" if card else "all of it on the CPU"
    log(f"note: the MTP head drafts {mtp.DRAFT_TOKENS} tokens ahead ({where}); answers stay the same, "
        "generating gets faster (--mtp off turns it off)")
    return mtp.draft_args(head.path, card)


def _mtp_extra(choice: str, entry: dict | None, path: str, plan, devices, host, args, log, model=None) -> list[str]:
    """llama-server arguments for drafting with the model's MTP head (``--mtp auto``); [] when it is off,
    the model has no separate head, or this PC has no room left for it (``_mtp_head`` finds the head)."""
    head = _mtp_head(choice, entry, path, args, log)
    if head is None:
        return []
    short = mtp.short_of_draft_states(plan, model, mtp.DRAFT_TOKENS) if model is not None else []
    if short:
        log(f"note: generating without the MTP head: drafting keeps copies of the recurrent layers' states, and "
            f"{', '.join(short)} has no room left for them")
        return []
    card = mtp.draft_card(plan, devices, head)
    if not mtp.fits_in_ram(plan, host, head, card):
        log(f"note: generating without the MTP head: it needs {mtp.ram_needed(head, card) / 1024**3:.1f} GiB "
            "of RAM that the model leaves too little of")
        return []
    return _mtp_args(head, card, log)


UP_PORT = 8080  # `up`'s port when none is given


def _choose_port(args: argparse.Namespace, log, also: tuple[int, ...] = ()) -> bool:
    """``args.port``: the one asked for as it is, else UP_PORT or, when another program has it, the next free
    port (the RTX 4090 PC, 2026-12-05: a Docker container held 8080 through WSL and the chat page reached it).
    False when none is free."""
    if getattr(args, "port", None) is not None:
        return True
    from . import gate

    port = gate.free_port_from(args.host, UP_PORT, also)
    if port is None:
        log(f"error: ports {UP_PORT}-{UP_PORT + 49} are all used by other programs; choose one with --port")
        return False
    if port != UP_PORT:
        log(f"port {UP_PORT} is used by another program on this PC; the chat page and API use port {port} instead")
    args.port = port
    return True


def _up(args: argparse.Namespace) -> int:
    """detect -> recommend -> pull -> setup -> plan on the real file -> llama-server."""
    log = lambda s: print(s, file=sys.stderr, flush=True)  # noqa: E731
    if getattr(args, "mode", "ensemble") != "conductor" and not _choose_port(args, log):
        return 1
    # No --ctx: the model is picked (and started on another PC) for AUTO_CONTEXT_BASE tokens, and then
    # gets the longest context its plan here allows at about the same speed (auto_context).
    auto_ctx = args.ctx is None
    if auto_ctx:
        args.ctx = AUTO_CONTEXT_BASE
    # Fortissimo mode: the largest model the PCs hold together, with the RAM that the other PCs lend
    # (`worker --lend-ram`) beside every card and this PC's RAM. It runs slowly (the hand-made runs gave
    # 2-5 tokens/s), so the model picked by itself only has to reach FORTISSIMO_MIN_SPEED, and the MTP
    # head is used when the model has one (what it needs is kept free before the layers are placed).
    fortissimo = getattr(args, "mode", "ensemble") == "fortissimo"
    if fortissimo:
        args.pool_ram = True
    if getattr(args, "min_speed", None) is None:
        args.min_speed = FORTISSIMO_MIN_SPEED if fortissimo else MIN_SPEED
    mtp_choice = getattr(args, "mtp", None)  # (None: the default, chosen below once the model is known)
    if getattr(args, "mode", "ensemble") == "conductor":
        return _up_conductor(args, log)
    # GPUEnsemble's own engine instead of llama-server: asked for (own), or used when it can run this
    # model on this PC and left for llama.cpp when it cannot (auto)
    engine = getattr(args, "engine", "llama.cpp")
    if fortissimo and engine != "llama.cpp":
        log("note: Fortissimo mode runs the model with llama.cpp: GPUEnsemble's own engine does not use "
            "other PCs' RAM")
        engine = args.engine = "llama.cpp"
    see = bool(getattr(args, "see", False))
    if see and fortissimo:
        log("note: --see is not used in Fortissimo mode: the model takes all the room there is")
        see = False
    if see and args.model and not args.model.lower().endswith(".gguf"):
        try:
            asked = _find_entry(args.model, args.catalog)
        except LookupError:
            asked = None  # said below
        if asked is not None and not asked.get("path") and not conductor.can_see(asked):
            log(f"note: --see: {asked['name']} does not read pictures; it starts as usual")
            see = False
    args.see = see
    if see and engine != "llama.cpp":
        # (gpue-server reads text only)
        log("note: --see: llama.cpp runs the model, as GPUEnsemble's own engine does not read pictures")
        engine = args.engine = "llama.cpp"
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
        mtp_extra: list[str] = []
        mtp_head, mtp_card = None, None
        if args.model and args.model.lower().endswith(".gguf"):
            path = args.model
        elif args.model:
            entry = _find_entry(args.model, args.catalog)
        else:
            # (Fortissimo mode: the drive models are kept on, measured on the largest one there, so that
            # the list counts the models whose experts would stay in their file)
            _drive(args, host, diskprobe.largest_gguf(args.dir or models_dir()) if fortissimo else None, log)
            entries = load_catalog(args.catalog)
            candidates = evaluate(entries, devices, host, args.ctx)
            best = pick(candidates, args.min_speed)
            if fortissimo:
                # (a model already on this PC first: recommend.pick_downloaded_first)
                ranked, best = best, pick_downloaded_first(candidates, args.min_speed,
                                                           lambda e: find_local(e, args.dir) is not None)
                if best is not None and ranked is not None and best is not ranked:
                    log(f"note: Fortissimo mode starts {best.entry['name']}, which is on this PC; "
                        f"{ranked.entry['name']} ranks higher and would be downloaded "
                        f"(`{PROG} up --mode fortissimo --model {ranked.entry['id']}` starts that one)")
            log(format_table(candidates, best, args.ctx, args.min_speed))
            unread = unread_note(entries, candidates)
            if unread:
                log(unread)
            if best is None:
                return 1
            entry = best.entry
        if entry is not None:
            # the own engine always runs on this PC (it may use a card on another PC as one of its devices)
            # ... so `--engine own` never hands the model to another PC. `auto` does when that PC is the
            # faster place for it (a model that fits on its card alone), as without the own engine.
            code = None if own and not auto else _start_there(args, entry, devices, host, log, auto_ctx)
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
        plan_model = model  # (llama.cpp's plans: with the states MTP drafting keeps, when it drafts)
        _drive(args, host, path, log)
        # --see: the model's projector, with its room kept free on the card llama-server loads it on, or on
        # the CPU where the card has no room to spare (place_projector)
        see_file, see_card, see_on_cpu = (projector_for(entry, path, args, log) if see else None), None, None
        if see_file:
            room = os.path.getsize(see_file) + conductor.PROJECTOR_WORK_BYTES
            base_ctx = min(args.ctx, model.max_context or args.ctx)
            devices, see_card, see_on_cpu = place_projector(
                lambda cards: make_plan(model, cards, host, context=base_ctx, kv_type=args.kv,
                                        chunk=getattr(args, "chunk", "auto")), devices, room)
        # MTP by default: in Fortissimo mode, and for a catalog model marked "mtp": "auto" once its head is
        # measured to help on one PC's cards too (none yet: Qwen4-35B-A3B with unsloth's head was faster on
        # llama.cpp b13037, code 145 -> 224 tokens/s, but slower on the bundled b12375, 125 -> 115; see its
        # _mtp_source). Never in Concerto mode, which serves several requests at once: there drafting cost
        # more than it gave (4 requests at once on b13037: 349-360 -> 196-307 tokens/s in all).
        catalog_mtp = entry is not None and entry.get("mtp") == "auto"
        if mtp_choice is None:
            mtp_choice = "auto" if fortissimo or catalog_mtp else "off"
        reserve_head = fortissimo or (catalog_mtp and mtp_choice != "off")
        if reserve_head and mtp_choice != "off" and host.disk_bandwidth:
            # Not when experts are read from the model file: drafting checks several tokens at once, which reads
            # more experts from the drive for every token kept, and the head takes RAM the experts would stay
            # in. Flash-Next on one PC, 2026-12-09: 3.60 -> 1.87 and 3.85 -> 2.23 tokens/s with the head (about
            # half of the drafts kept, 1.6 times the reading per token). Decided before the head is looked for,
            # so that it is not downloaded for nothing.
            try:
                drive = make_plan(model, devices, host, context=min(args.ctx, model.max_context or args.ctx),
                                  kv_type=args.kv, chunk=getattr(args, "chunk", "auto")).disk_bytes
            except PlanError:
                drive = 0  # (no plan at all: said below)
            if drive:
                log("note: generating without the MTP head: experts are read from the model file on the drive, "
                    "where drafting ahead was measured to halve the speed")
                mtp_choice = "off"
        if reserve_head and mtp_choice != "off":
            # The model takes nearly all the room there is: keep the head's share free first, on this
            # PC's roomiest card and in its RAM, and place the layers in the rest.
            mtp_head = _mtp_head(mtp_choice, entry, path, args, log)
            if mtp_head is not None:
                roomy_devices, roomy_host, mtp_card = mtp.reserve(devices, host, mtp_head)
                # (and the copies of the recurrent layers' states that drafting keeps, on the layers' cards)
                drafting_model = mtp.with_draft_states(model)
                try:
                    roomy = make_plan(drafting_model, roomy_devices, roomy_host, context=min(args.ctx, model.max_context or args.ctx),
                                      kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
                except PlanError:
                    log("note: generating without the MTP head: the model fits only with the room the head "
                        "would take")
                    mtp_head = mtp_card = None
                else:
                    if roomy.disk_bytes:
                        # (the head's room would push experts out of RAM into the file: as above)
                        log("note: generating without the MTP head: with the room it takes, experts would be read "
                            "from the model file on the drive")
                        mtp_head, mtp_card, mtp_choice = None, None, "off"
                    else:
                        devices, host, plan_model = roomy_devices, roomy_host, drafting_model
                        extra = mtp.draft_state_bytes(model)
                        if extra:
                            log(f"note: drafting ahead keeps {mtp.DRAFT_TOKENS} more copies of each recurrent layer's "
                                f"state ({extra / 1024**3:.1f} GiB in all, on the cards that hold those layers); "
                                "the plan counts them")
        if auto_ctx:
            # (llama.cpp's plan, also when the own engine is to run the model: llama.cpp takes over when it cannot)
            plan = auto_context(plan_model, devices, host, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
            args.ctx = plan.context
        else:
            if model.max_context and args.ctx > model.max_context:
                log(f"note: context {args.ctx} is longer than {model.max_context}, the longest this model was trained "
                    f"for; using {model.max_context}")
                args.ctx = model.max_context
            plan = make_plan(plan_model, devices, host, context=args.ctx, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
        # The card with the display is set to work now and then while tokens are generated, when the CPU
        # computes part of the model (cardkick). That takes some of the card's memory: plan again without it.
        kick_mode = ("off" if own or args.no_hold_clocks or getattr(args, "no_kick_clocks", False)
                     else "on" if getattr(args, "kick_clocks", False) else "auto")
        kick_cards = cardkick.cards_for(plan, devices, kick_mode)
        if kick_cards:
            roomy = cardkick.with_room(devices, kick_cards)
            try:
                tight = make_plan(plan_model, roomy, host, context=args.ctx, kv_type=args.kv,
                                  chunk=getattr(args, "chunk", "auto"))
            except PlanError:
                kick_cards = []  # the model fits only with that memory: it matters more than the clocks
            else:
                kick_cards = [i for i in kick_cards if i in cardkick.cards_for(tight, roomy, kick_mode, lambda: kick_cards)]
                if kick_cards:
                    devices, plan = roomy, tight
        placement, own_features = None, None
        if own:
            # The engine places the layers itself; llama.cpp's plan is kept only to tell which cards to hold
            # at full clocks (cardhold, boost).
            try:
                mine = devices
                runtime = engine_runtime_folders(engine_exe, lambda: current(log, installed, setup))
                if auto and not engine_runs(model.architecture) and model.architecture not in ENGINE_CHECKED_PLACED:
                    raise PlanError(f"it is not checked with {model.architecture} models yet (--engine own tries it)"
                                    if model.architecture in ENGINE_ARCHITECTURES
                                    else f"it does not read {model.architecture} models")
                features = own_features = engine_features(engine_exe, path_first=runtime)
                word = ENGINE_ARCHITECTURES.get(model.architecture)
                if word and word not in (features or set()):
                    raise PlanError(f"this gpue-server is an older build that does not read {model.architecture} models")
                if model.tokenizer_pre in PRE_TOKENIZER_ALIASES and ENGINE_PRE_ALIAS not in (features or set()):
                    raise PlanError(f"this gpue-server is an older build that does not read the "
                                    f"'{model.tokenizer_pre}' tokenizer name")
                if any(d.is_remote for d in devices) and (features is None or "rpc" not in features):
                    mine = [d for d in devices if not d.is_remote]
                    log("note: the own engine leaves the cards on other PCs unused: this gpue-server "
                        + ("did not say what it can do (--features)" if features is None
                           else "was built without GGML_RPC"))
                # The model's own block that guesses one token ahead (qwen4exp files that carry it): on the
                # card with the output when the cards have the room for it, else the model runs without it.
                # By itself where it was measured to pay: a build that keeps the block's experts in RAM, on
                # cards that do not hold all of the model's own experts. Two 8 GB cards, experiment 110:
                # 36.6 / 38.6 / 36.2 tokens/s against 31.6 / 31.5 / 32.4 without the block (prose, code,
                # prose), a 2000-token prompt read as fast. With the whole block on the card it cost two or
                # three layers of experts and prose came out as fast or slower (experiments 107 and 109);
                # with every expert on the cards it is not measured yet. Those two only when asked for
                # (--mtp auto); never with --mtp off.
                draft_host = ENGINE_DRAFT_HOST in (features or set())
                asked = getattr(args, "mtp", None)
                tries = [True, False] if engine_can_draft(model, features) and (
                    asked == "auto" or (asked is None and draft_host)) else [False]
                # Without the block, guesses copied from the text (a build that can, for the types it is measured
                # with): an answer that repeats its prompt came out 39 % faster, others 2-6 % (experiment 116).
                copies = engine_can_copy(model, features)
                for draft in tries:
                    try:
                        if auto_ctx:
                            # the own engine's longest context with the same placement as AUTO_CONTEXT_BASE tokens
                            placement = engine_auto_context(model, mine, ram_bytes=host.ram_bytes or None, draft=draft,
                                                            draft_host=draft_host, copies=copies)
                        else:
                            placement = engine_placement(model, mine, args.ctx, ram_bytes=host.ram_bytes or None,
                                                         draft=draft, draft_host=draft_host, copies=copies)
                    except PlanError:
                        if not draft:
                            raise
                        continue
                    if draft and asked is None and not placement.draft_host:
                        continue  # (the whole block on a card: only when asked for)
                    break
                if auto and (not engine_runs(model.architecture, placement)
                             or (not engine_runs(model.architecture) and len(mine) != len(devices))):
                    # (a type taken by itself in the placement it was measured in only: Qwen4-35B-A3B with
                    # part of its experts in RAM beside this PC's cards; with a card on another PC that
                    # this build would leave unused, llama.cpp bundles them all)
                    raise PlanError(f"it is checked with {model.architecture} models only where this PC's cards "
                                    "hold most of the experts and the rest stay in RAM (--engine own tries it)")
                if auto_ctx:
                    args.ctx = placement.context
                command = engine_command(model, mine, args.ctx, threads=host.threads, placement=placement,
                                         gen_threads=None if getattr(args, "threads", None) else host.package_cores)
                command.notes = []  # format_placement shows them
                exe = engine_exe
                command.path_first = runtime
            except PlanError as e:
                if not auto:
                    raise
                # (said only for a kind of model the engine takes by itself, or a file the user named: for
                # the list's other models `auto` means llama.cpp, silently)
                if entry is None or engine_runs(model.architecture):
                    log(f"note: llama.cpp runs this model, not GPUEnsemble's own engine: {e}")
                own, placement = False, None
                args.ctx = plan.context
        if auto_ctx:
            log(f"context: {args.ctx} tokens, the longest this PC holds at about the same speed as {AUTO_CONTEXT_BASE} "
                f"(the model's own limit: {model.max_context or 'not known'}; --ctx N chooses)")
        if see_file and see_card:
            # (the context chosen since, or the room kept for the clocks, may have moved the first card)
            first = next((s.device for s in plan.stages if s.n_layers), None)
            if first != see_card:
                see_card, see_on_cpu = None, (f"the final placement begins on {first or 'the CPU'}, not on the card "
                                              "where its room was kept")
        if not own:
            if exe is None:
                inst = current(log, installed, setup)
                exe = inst.server
            command = llama_command(plan, model, devices, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
            if mtp_head is not None:
                mtp_extra = _mtp_args(mtp_head, mtp_card, log)  # (its room was kept free before the plan)
            elif not reserve_head:
                mtp_extra = _mtp_extra(mtp_choice, entry, path, plan, devices, host, args, log, model)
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
    if fortissimo:
        without_disk = None
        if plan.disk_bytes and any(d.ram for d in devices):
            try:
                without_disk = make_plan(model, devices, dataclasses.replace(host, disk_bandwidth=0.0),
                                         context=plan.context, kv_type=args.kv, chunk=getattr(args, "chunk", "auto"))
            except PlanError:
                pass
        log(f"note: {fortissimo_note(plan, devices, without_disk)}")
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
    # context (handoff), and the model's server listens on 127.0.0.1 behind it. The proxy also serves
    # GPUEnsemble's chat page at /chat with the saved chats (and at / for the own engine: gpue-server has no
    # page), so it runs with --no-handoff too; a gpue-server from before it could count tokens (no "count"
    # among its features) gets the page only.
    carry = not getattr(args, "no_handoff", False)
    if own and carry and "count" not in (own_features or set()):
        carry = False
        log("note: long chats are not carried on: this gpue-server cannot count tokens for the handoff "
            "(an older build)")
    server_host, server_port = "127.0.0.1", handoff.free_port()
    gpus, pcs = _cards_running(mine if own else devices, None if own else plan)
    about = handoff.setup_note(entry["name"] if entry else name, gpus, pcs)
    try:
        front = handoff.start_front((args.host, args.port), server_port, args.ctx, home_dir(), log,
                                    page=enginepage.page(own, see=bool(see_file)), root=own, carry=carry, model=name,
                                    setup=about)
    except OSError as e:
        log(f"error: this PC cannot listen on {args.host}:{args.port} ({e}); choose another --port")
        return 1
    if path and (not own or "logit-bias" in (own_features or set())):
        # Chinese/Korean words kept out of Japanese answers (llama-server, or a gpue-server that reads
        # logit_bias: an older build ignores it)
        front.foreign = runaway.ForeignTokens(path, log)
    # an answer that ran away is cut and continued once: llama-server goes on writing an unfinished answer,
    # gpue-server is asked to go on in a short user turn
    front.resume = True
    front.resume_turn = own
    if carry:
        log(f"note: long chats are carried on: past {handoff.Sizes.for_context(args.ctx).trigger_tokens} "
            "tokens the older part is summarized into a handoff memo (--no-handoff turns it off)")
    extra = ["--host", server_host, "--port", str(server_port), "-a", name]
    if see_file:
        # reads the pictures the user attaches in the chat page
        extra += reader_args(see_file, f"{name} {path} {model.architecture}", args.extra)
        log(f"note: pictures: the model reads the pictures attached in the chat page ({os.path.basename(see_file)})")
        if see_card is None:
            extra += ["--no-mmproj-offload"]
            log(f"note: pictures: the picture reader runs on the CPU ({see_on_cpu}): reading a picture takes "
                "longer, the answers keep their speed")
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
    if not own:
        extra += mtp_extra
    extra += args.extra
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    if own:
        log(f"starting gpue-server with {name}; when it says ready, chat at http://{shown}:{args.port}/chat "
            f"or use the OpenAI-compatible API at http://{shown}:{args.port}/v1 (Ctrl+C stops it)")
    else:
        log(f"starting llama-server with {name}; when it says ready, chat at http://{shown}:{args.port}/chat "
            f"or use the OpenAI-compatible API at http://{shown}:{args.port}/v1 (Ctrl+C stops it)")
    log("starting: " + command.shell(exe, model=path, extra=extra))
    hold = None if args.no_hold_clocks else cardhold.hold_for(plan, devices, log)
    boosted = boost.start_for(plan, devices, log) if args.boost else None
    run_path = None
    try:
        info = (monitor.run_info_own(placement, devices, name, args.host, args.port,
                                     estimate_seconds=plan.seconds_per_token if plan is not None else None) if own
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
        if args.open:
            url = f"http://{shown}:{port}/chat"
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


def _cards_running(devices, plan=None) -> tuple[list[str], int]:
    """The cards that hold part of the model (those of ``plan``'s stages with layers, else all of ``devices``)
    as people name them ("NVIDIA GeForce RTX 2080 SUPER", without llama.cpp's "GPU0"), and on how many PCs,
    for the model's note on itself (``handoff.setup_note``)."""
    used = {s.device for s in plan.stages if s.n_layers} if plan is not None else None
    names, pcs = [], set()
    for d in devices:
        if d.ram or (used is not None and d.name not in used):
            continue
        names.append(re.sub(r"^GPU\d+\s+", "", d.name))
        pcs.add(d.rpc.rpartition(":")[0] if d.rpc else "")
    return names, len(pcs)


class _Prefixed(LineLog):
    """One member's llama-server log, each line marked with the member's name."""

    def __init__(self, prefix: str, shared: LineLog) -> None:
        super().__init__(shared.out)
        self.lock = shared.lock
        self.prefix = prefix

    def say(self, text: str) -> None:
        super().say(f"[{self.prefix}] {text}")


def _member_gpu(card) -> str:
    """A member's ``gpu`` for this card: another PC's address, or this PC's card."""
    return card.rpc.rpartition(":")[0] if card.is_remote else (card.llama_device or card.name)


def _painters(args: argparse.Namespace, devices) -> list[dict]:
    """``--image MODEL[@GPU]`` and ``--video MODEL[@GPU]`` as the members pick_team adds: on the named
    card (``@remote`` or another PC's address: that PC's worker runs it), else the picture member on this
    PC's smallest card (the language models need the large ones more) and the video member on the strongest
    card found, this PC's or that of another PC whose worker runs models itself (a video takes minutes on
    the best card and much longer on a small one: 2026-12-03, the RTX 4090 should make the videos, not
    an RTX 2080 SUPER). Both on one card is refused."""
    out = []
    for role, flag, pick in (("image", "--image", min), ("video", "--video", max)):
        spec = getattr(args, role, None)
        if not spec:
            continue
        model, _, gpu = spec.partition("@")
        auto = role == "video" and model.lower() == "auto"
        if role == "image" and model.lower() == "auto":
            model = imagegen.AUTO_IMAGE  # the one picture model of the list (2026-12-04)
        if not auto:
            imagegen.find_model(model, role)
        what = "picture" if role == "image" else "video"
        taken = {o["gpu"] for o in out}
        if gpu:
            card = conductor.find_device(gpu, devices)
            if card.is_remote and not card.rpc_serve:
                raise ValueError(f"{flag}: the PC at {card.rpc.rpartition(':')[0]} only lends its cards; its worker "
                                 f"must run models itself (--serve) to have the {what} member")
        elif role == "video":
            free = [d for d in devices if (d.rpc_serve if d.is_remote else True) and _member_gpu(d) not in taken]
            if not free:
                raise ValueError(f"{flag}: no free card for the {what} member")
            card = max(free, key=lambda d: (d.usable_bytes, d.bandwidth, not d.is_remote))
        else:
            local = [d for d in devices if not d.is_remote and (d.llama_device or d.name) not in taken]
            if not local:  # a PC without a free card: another PC's whose worker runs models itself
                local = [d for d in devices if d.is_remote and d.rpc_serve and _member_gpu(d) not in taken]
            if not local:
                raise ValueError(f"{flag}: no free card for the {what} member")
            card = pick(local, key=lambda d: d.usable_bytes)
        gpu_name = _member_gpu(card)
        if any(o["gpu"] == gpu_name for o in out):
            raise ValueError(f"{flag}: the picture and video members need a card each")
        if auto:
            model, why = imagegen.auto_video(card, here=not card.is_remote, base=getattr(args, "dir", None))
            print(f"--video auto: {imagegen.find_model(model, 'video')['name']} on {gpu_name} ({why})",
                  file=sys.stderr)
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
    """The sd-server (or ComfyUI) command of each picture and video member on this PC: its files
    (downloaded after a yes), the server (installed when missing) and the name it gives its card. Where
    sd-server puts the weights is its own --auto-fit (card, then RAM, then disk, by what is free). A
    member on another PC is started there (``serving.launch_media``)."""
    out = {}
    for s in seats:
        if not s.member.is_media or s.remote:
            continue
        model = imagegen.find_model(s.member.model, "video" if s.member.is_video else "image")
        out[s.member.name] = imagegen.media_command(model, s.device, devices, s.member.port, args.dir,
                                                    lambda q: _confirm(q, args.yes),
                                                    lambda text, name=s.member.name: log(f"{name}: {text}"))
    return out


def set_video_seconds(team, seconds: float, log) -> None:
    """``--video-seconds``: the user's longest clip (the app's choice of 5/10/15 s) for every video member,
    a hand-chosen team's too (2026-12-04: 「動画の上限は選べるようにしよう」)."""
    if not 0 < seconds <= conductor.LONGEST_SECONDS:
        raise ValueError(f"--video-seconds: more than 0 and at most {conductor.LONGEST_SECONDS:.0f}")
    for m in team.agents:
        if m.is_video:
            m.seconds = seconds
            model = imagegen.find_model(m.model, "video")
            log(f"{m.name}: clips of up to {imagegen.longest_seconds(model, m.seconds):.1f} s "
                f"({model['name']}'s own: {imagegen.longest_seconds(model):.1f} s)")


def _up_conductor(args: argparse.Namespace, log) -> int:
    """Conductor mode: each member of the team on a card of its own, the gateway on --port."""
    import threading
    import urllib.request

    # the members listen on the ports from --port + 10 on
    if not _choose_port(args, log, also=tuple(range(10, 20))):
        return 1

    try:
        wait = APPROVAL_WAIT if not args.yes and sys.stdin.isatty() else 0.0
        devices, host = _hardware(args, wait, install=True)
        host.expert_path = "cpu"  # carried out by llama.cpp
        if getattr(args, "threads", None):
            host.threads = args.threads
        if getattr(args, "team", None):
            team = load_team_file(args.team, load_catalog(args.catalog), base_port=args.port + 10)
        else:
            team, picks, better = _pick_team(args, devices, host, base_port=args.port + 10)
            log(conductor.format_picks(team, picks))
            if better:
                log(conductor.format_better(better))
        if getattr(args, "video_seconds", None):
            set_video_seconds(team, args.video_seconds, log)

        def _catalog_entry(model_id: str) -> dict | None:
            # where a member's model comes from, told to a worker whose own list lacks it (serving.source_of)
            try:
                return _find_entry(model_id, args.catalog)
            except LookupError:
                return None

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
                found = sorted(f for f in os.listdir(folder) if hub.is_projector(f))
                if not found:
                    raise LookupError(f"no mmproj .gguf next to {name}")
                return os.path.join(folder, found[0])
            return hub.pull_mmproj(_find_entry(name, args.catalog), base=args.dir,
                                   confirm=lambda q: _confirm(q, args.yes))

        seats = conductor.seat_team(team, devices, host, args.ctx, resolve,
                                    lambda m, d, h, context: make_plan(m, d, h, context=context, kv_type=args.kv),
                                    projector)
        exe = (args.exe or (current(log, installed, setup)).server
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
    # --engine auto/own: the members GPUEnsemble's own engine takes run on it, here and on the other PCs
    team_engine = args.engine if getattr(args, "engine", "llama.cpp") in ("own", "auto") else None
    ended: list[str] = []
    threads = []
    relays: list = []
    sessions: list = []
    for seat in seats:
        m = seat.member
        if m.is_media and not seat.remote:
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
                    kind = ("image" if seat.member.is_image else "video") if seat.member.is_media else None
                    session = serving.ask(address, discovery_port(rpc_port), seat.member.model, args.ctx, say,
                                          source=None if kind else serving.source_of(_catalog_entry(seat.member.model)),
                                          **({"see": True} if seat.member.see else {}),
                                          **({"kind": kind} if kind else {}),
                                          **({"engine": team_engine} if team_engine and not kind else {}))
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
        member_exe = exe
        if team_engine and not seat.mmproj:
            # GPUEnsemble's own engine for the members it takes (--engine auto or own), llama.cpp for the rest
            mine = serving.own_member(seat.model, seat.devices, args.ctx, host, lambda t, n=m.name: log(f"{n}: {t}"),
                                      lambda: current(log, installed, setup))
            if mine is not None:
                member_exe, command = mine
        for note in command.notes:
            log(f"note: {m.name}: {note}")
        # --jinja: the model's own chat template, which carries tool calls (the conductor's way to ask)
        extra = ["--host", "127.0.0.1", "--port", str(m.port), "-a", m.name, "--jinja", "--metrics", *args.extra]
        if seat.mmproj:
            # reads the pictures the user attaches
            extra[:0] = reader_args(seat.mmproj, f"{m.name} {m.model} {seat.path}", args.extra)
        if member_exe is not exe:
            extra = [a for a in extra if a != "--jinja"]  # gpue-server always uses the model's template (and refuses the flag)
        log(f"starting {m.name}: " + command.shell(member_exe, model=seat.path, extra=extra))

        def member(seat=seat, command=command, extra=extra, member_exe=member_exe) -> None:
            run(member_exe, command, seat.path, extra, warmup=False, log=_Prefixed(seat.member.name, shared), stop=stop)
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
        chats = chatstore.Store(chatstore.folder_of(home_dir()))
        # Cadenza: the conductor may speak first (off until the user turns it on in the chat page)
        aria = None
        if preview.CADENZA:  # not in the public release yet (preview.py)
            aria = cadenza.Cadenza(home_dir(), cadenza.llama_ask(team.conductor.port),
                                   busy=lambda: "the team is at work" if orchestra.board.active else None,
                                   chats=chats, page_url=f"http://127.0.0.1:{args.port}/chat",
                                   model=debate.model_name(team.conductor.model), mode="concerto", log=shared.say)
        gateway = conductor.make_gateway(orchestra, args.host, args.port, ready, log=shared.say, handoff=talk,
                                         chats=chats, home=home_dir(), cadenza=aria)
        if aria is not None:
            aria.start()
    except OSError as e:
        stop.set()
        log(f"error: port {args.port}: {e}")
        return 1
    threading.Thread(target=gateway.serve_forever, daemon=True).start()
    shown = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    run_path = monitor.write_run(conductor.run_info(seats, args.host, args.port))  # for `monitor` and the app
    said = False
    code = 0
    gone: set[str] = set()  # agents the team went on without
    try:
        while True:
            stopped = [n for n in list(ended) if n not in gone]
            if team.conductor.name in stopped:
                break
            for name in stopped:
                # An agent that did not start (another PC refused it, a download failed) or that ended: the
                # others go on without it, as long as the conductor runs and has an agent left.
                left = [a.name for a in team.agents if a.name != name]
                if not left:
                    break
                gone.add(name)
                orchestra.leave_out(name)
                shared.say(f"note: {name} stopped; the team goes on without it ({', '.join(left)} left)")
                seats = [s for s in seats if s.member.name != name]
                monitor.write_run(conductor.run_info(seats, args.host, args.port), run_path)
                if said:
                    monitor.mark_ready(None, run_path)
            if any(n not in gone for n in ended):
                break
            if not said and ready():
                said = True
                monitor.mark_ready(None, run_path)
                shared.say(f"ready: http://{shown}:{args.port}/v1 (conductor mode, {len(team.agents)} agent(s); "
                           f"chat page: http://{shown}:{args.port}/chat; who does what: http://{shown}:{args.port}/conductor/status; "
                           "Ctrl+C stops all)")
            time.sleep(1.0)
        log(f"error: {', '.join(n for n in ended if n not in gone)} stopped; stopping the team")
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
                            install=lambda: current(log, installed, setup), exe=args.exe, log=log,
                            allow=allow, allow_any=args.allow_any, lan=args.lan,
                            tailnet=None if args.ask_tailscale else tailscale.read_status, serve=args.serve,
                            trust_lan=homelan.HomeLan() if args.trust_lan and args.lan else None,
                            lend_ram=getattr(args, "lend_ram", False))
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
                workers = _find(spec, remember=not args.rig)
                found += workers
                devices = devices + found_remote(spec, workers=workers)
            else:
                devices = devices + load_remote(spec)
        host.expert_path = "cpu"  # the plan is carried out by llama.cpp
        entries = load_catalog(args.catalog)
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    # The app lists every card (those left out marked so) and plans with the cards to use.
    every = devices
    devices, skipped, skip_notes = leave_out(every, args.skip_gpu)
    notes += skip_notes
    candidates = evaluate(entries, devices, host, args.ctx)
    best = pick(candidates, args.min_speed)

    def team(pcs: dict[str, str]) -> dict:
        # what `team-check` needs to check a team again without finding the cards and planning the list (seconds, not 30)
        save_team_snapshot(os.path.join(home_dir(), SNAPSHOT), devices, host, pcs, args)
        if getattr(args, "team", None):
            return _hand_team(args, devices, host, entries, pcs)
        try:
            chosen, picks, better = _pick_team(args, devices, host, base_port=8090, entries=entries)
        except ValueError as e:
            return {"members": [], "error": str(e), "better": []}
        return conductor.team_state(chosen, picks, pcs, better)

    local_paths = {e["id"]: find_local(e, args.dir) for e in entries}
    # --fortissimo (the app asks when that mode is chosen): the model `up --mode fortissimo` would start
    # by itself, planned once more with the drive the models are on (experts may stay in their file).
    # The RAM that other PCs lend is not asked for here, so with lenders the start may pick a larger one.
    fortissimo_pick = None
    if getattr(args, "fortissimo", False) and preview.FORTISSIMO:
        f_host = dataclasses.replace(host)
        f_args = argparse.Namespace(pool_ram=True, disk_gbs=getattr(args, "disk_gbs", None))
        _drive(f_args, f_host, diskprobe.largest_gguf(args.dir or models_dir()), notes.append)
        f_candidates = evaluate(entries, devices, f_host, args.ctx) if f_host.disk_bandwidth else candidates
        fortissimo_pick = pick_downloaded_first(f_candidates, FORTISSIMO_MIN_SPEED,
                                                lambda e: local_paths.get(e["id"]) is not None)
    state = appstate.build(
        every, host, candidates, best, skipped=skipped, fortissimo_pick=fortissimo_pick,
        local_paths=local_paths,
        workers=[(w, is_this_pc(w)) for w in found],
        context=args.ctx, home=home_dir(), models_dir=args.dir or models_dir(),
        llama_cpp=installed() is not None, notes=notes, team=team if preview.CONCERTO else None,
        own_engine=bool(os.environ.get("GPUENSEMBLE_ENGINE_EXE") or find_engine(home_dir())))
    state["app_version"] = __version__
    state["latest"] = updates.notice()  # a newer GPUEnsemble that is out, from `catalog --update`'s check
    out = json.dumps(state, ensure_ascii=False, indent=1)
    # The app reads UTF-8 whatever the console's code page is.
    sys.stdout.buffer.write(out.encode("utf-8") + b"\n")
    sys.stdout.flush()
    return 0


def _hand_team(args: argparse.Namespace, devices, host, entries: list[dict], pcs: dict[str, str]) -> dict:
    """``state --team FILE``: the team the user chose, each member checked on its card (``teamchoice``)."""
    downloaded: dict[str, bool] = {}

    def have(e: dict) -> bool:
        if e["id"] not in downloaded:
            downloaded[e["id"]] = find_local(e, getattr(args, "dir", None)) is not None
        return downloaded[e["id"]]

    profiles: dict[str, object] = {}

    def profile(e: dict):
        # read once: each card and each member asks for the same models (the E5 reads them from its disk)
        if e["id"] not in profiles:
            try:
                profiles[e["id"]] = profile_of(e, fetch=False)
            except Exception as err:  # not read yet, or a kept copy this version cannot use
                profiles[e["id"]] = LookupError(str(err))
        found = profiles[e["id"]]
        if isinstance(found, Exception):
            raise found
        return found

    def plan(m, d, h, context):
        return make_plan(m, d, h, context=context)

    started = time.monotonic()
    cache = teamchoice.ChoiceCache(os.path.join(home_dir(), "team-choices.json"))
    try:
        team = load_team_file(args.team, entries, base_port=8090)
    except (ValueError, OSError) as e:
        choices = teamchoice.cards_choices(devices, entries, host, args.ctx, profile, plan, have, args.dir, cache=cache)
        out = teamchoice.team_error(e, choices)
    else:
        out = teamchoice.check_team(team, devices, host, args.ctx, entries, profile, plan, have, pcs, args.dir, cache=cache)
    cache.save()
    # (the app logs it: how long the team chosen by hand takes to check, card by card)
    print(f"note: --team: checked in {time.monotonic() - started:.1f} s, {len(out['choices'])} card choices", file=sys.stderr)
    return out


SNAPSHOT = "team-snapshot.json"


def save_team_snapshot(path: str, devices, host, pcs: dict[str, str], args: argparse.Namespace) -> None:
    """The cards, host and other PCs a ``state`` found, for ``team-check``: checking a team chosen by hand took the
    E5 about 1 s, but each ``state`` around it 30-37 s, nearly all of it planning every model of the list for the
    Home page and 3 s finding the other PCs (2026-12-04)."""
    data = {"version": __version__, "devices": [dataclasses.asdict(d) for d in devices], "host": dataclasses.asdict(host),
            "pcs": pcs, "ctx": args.ctx, "catalog": args.catalog, "dir": args.dir,
            "skip_gpu": sorted(args.skip_gpu or []), "remote": list(args.remote or [])}
    try:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(tmp, path)
    except OSError:
        pass


def load_team_snapshot(path: str, args: argparse.Namespace) -> dict:
    """``save_team_snapshot``'s file, with ``devices`` and ``host`` read back; ValueError when it is missing or was
    written for other cards (another ``--skip-gpu``) or by another version."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        raise ValueError(f"no snapshot to check with ({e}); run state first") from e
    if not isinstance(data, dict) or data.get("version") != __version__:
        raise ValueError("the snapshot was written by another version; run state first")
    if data.get("skip_gpu") != sorted(args.skip_gpu or []) or data.get("remote") != list(args.remote or []):
        raise ValueError("the snapshot was written for other cards; run state first")

    def make(cls, d: dict):
        names = {f.name for f in dataclasses.fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    devices = []
    for d in data.get("devices") or []:
        dev = make(Device, d)
        if dev.pc_models is not None:
            dev.pc_models = tuple(dev.pc_models)
        devices.append(dev)
    data["devices"] = devices
    data["host"] = make(Host, data.get("host") or {})
    return data


def _team_check(args: argparse.Namespace) -> int:
    """``team-check --team FILE``: the team chosen by hand checked again on the cards the last ``state`` found (the app
    asks after each change of a role or model), printed as ``{"team": ...}`` (``state``'s ``team``)."""
    started = time.monotonic()
    try:
        snap = load_team_snapshot(os.path.join(home_dir(), SNAPSHOT), args)
        entries = load_catalog(snap.get("catalog"))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    args.ctx = snap.get("ctx") or 8192
    args.dir = snap.get("dir")
    out = _hand_team(args, snap["devices"], snap["host"], entries, dict(snap.get("pcs") or {}))
    sys.stdout.buffer.write(json.dumps({"team": out}, ensure_ascii=False, indent=1).encode("utf-8") + b"\n")
    sys.stdout.flush()
    print(f"note: team-check: {time.monotonic() - started:.1f} s in all", file=sys.stderr)
    return 0


def load_team_file(path: str, entries: list[dict], base_port: int):
    """A team file; ``"defaults": "auto"`` (the app's) takes the thinking and the picture reader as ``team`` would."""
    with open(path, encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: {e}") from e
    return conductor.parse_team(teamchoice.fill_defaults(data, entries), base_port)


def _catalog(args: argparse.Namespace) -> int:
    if args.add:
        local = catalogs.is_local_path(args.add)
        before = {e.get("id") for e in catalogs.mine()}
        try:
            entry, notes = catalogs.add_local(args.add, args.name) if local else \
                catalogs.add_mine(args.add, args.quant, args.name)
        except (LookupError, ValueError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        # (the same file or repository again keeps its id: say so instead of "added" a second time)
        said = "already on this PC's list, read again:" if entry["id"] in before else "added"
        print(f"{said} {entry['id']}: {entry['name']} from {entry.get('hf_repo') or entry['path']}, "
              f"{entry['file_gib']:.1f} GiB")
        for n in notes:
            print(f"note: {n}")
        print(f"  `{PROG} up --model {entry['id']}` " + ("starts it" if local else "downloads and starts it"))
        return 0
    if args.remove:
        if not catalogs.remove_mine(args.remove):
            print(f"error: {args.remove} is not a model added on this PC", file=sys.stderr)
            return 1
        print(f"removed {args.remove} from this PC's list (a downloaded file is kept)")
        return 0
    if args.update:
        updates.check()  # (the app runs this at each start: whether a newer GPUEnsemble is out, for Home)
        return catalogs.update(discover=not args.no_discover)
    checked = catalogs.checked_list()
    found = sum(1 for e in catalogs.load_all() if e.get("new"))
    print(f"checked list: {len(checked['models'])} models, updated {checked.get('updated', '?')}")
    print(f"found on Hugging Face: {found} models ({catalogs.found_path()})")
    added = catalogs.mine()
    print(f"added on this PC: {len(added)} models ({catalogs.mine_path()})")
    for e in added:
        print(f"  {e['id']}: " + (f"{e['hf_repo']} {e['hf_quant']}" if e.get("hf_repo") else str(e.get("path"))))
    return 0


def _models(args: argparse.Namespace) -> int:
    entries = load_catalog(args.catalog)
    if getattr(args, "delete", None):
        try:
            entry = _find_entry(args.delete, args.catalog)
            removed, freed = hub.delete_local(entry, args.dir, keep=entries)
        except (LookupError, OSError) as e:
            # (Windows: a file that a running model holds open cannot be deleted)
            print(f"error: {e}", file=sys.stderr)
            return 1
        if not removed:
            print(f"{entry['name']} is not downloaded in {args.dir or models_dir()}; nothing deleted")
            return 0
        size = f"{freed / GIB:.1f} GiB" if freed >= 0.1 * GIB else f"{freed / 1024**2:.0f} MiB"
        print(f"deleted {entry['name']}: {len(removed)} file(s), {size} freed")
        return 0
    print(f"models folder: {args.dir or models_dir()}")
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
    if preview.CONCERTO and preview.FORTISSIMO:
        return __doc__
    out, skip = [], False
    for line in __doc__.splitlines():
        if line.startswith("    ") and not line.startswith("     "):
            skip = (not preview.CONCERTO and (line.split()[0] == "team" or line.strip().startswith("up --mode conductor"))) \
                or (not preview.FORTISSIMO and line.strip().startswith("up --mode fortissimo"))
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
    p_state.add_argument("--image", metavar="MODEL[@GPU]", default=None,
                         help="the team with a picture member, as `up --mode conductor --image` would run it (the app's "
                              "picture member switch passes auto)")
    p_state.add_argument("--video", metavar="MODEL[@GPU]", default=None,
                         help="the team with a video member, as `up --mode conductor --video` would run it (the app's "
                              "video member switch passes auto)")

    p_cat = sub.add_parser("catalog", help="update the list of models: the newest checked list from the "
                           "repository, new models found on Hugging Face, and the start of each one's file")
    p_cat.add_argument("--update", action="store_true", help="fetch and read (without it: show where the list is)")
    p_cat.add_argument("--no-discover", action="store_true", help="do not look for new models on Hugging Face")
    p_cat.add_argument("--add", metavar="REPO|FILE", help="put a model on this PC's own list: one from Hugging Face "
                       "(owner/name, or a link to the repository or to one of its .gguf files), or a .gguf file "
                       "that is on this PC already (it stays where it is)")
    p_cat.add_argument("--quant", help="the quantization to take with --add (default: the one in the file "
                       "link, else Q4_K_M)")
    p_cat.add_argument("--name", help="the name shown for a model added with --add")
    p_cat.add_argument("--remove", metavar="ID", help="take a model added with --add off the list "
                       "(its downloaded file is kept)")

    p_pull = sub.add_parser("pull", help="download a catalog model from Hugging Face")
    p_pull.add_argument("model_id", help="catalog id, as `models` or `recommend` lists it")
    p_list = sub.add_parser("models", help="list the catalog and what is downloaded")
    p_list.add_argument("--delete", metavar="ID", help="delete a downloaded model's files from the models folder "
                        "(also one still downloading); another quantization in the same folder is kept")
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
    p_up.add_argument("--min-speed", type=float, default=None,
                      help=f"tokens/s the recommended model must reach (default {MIN_SPEED:g}; "
                           f"{FORTISSIMO_MIN_SPEED:g} with --mode fortissimo)")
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
                      help="what runs the model: llama.cpp (default), or own = GPUEnsemble's own engine (beta: "
                           "gpt-oss and Qwen-family models on this PC's NVIDIA cards; it reads long prompts faster, "
                           "and how fast it generates depends on the model; a card on "
                           "another PC is used too when gpue-server was built with GGML_RPC), or auto = the own "
                           "engine when a gpue-server is on this PC and can run the model, llama.cpp otherwise "
                           "and when the engine does not start (the app's choice for gpt-oss models, and for "
                           "Qwen4-35B-A3B where this PC's cards hold most of its experts and the rest stay in RAM)")
    p_up.add_argument("--engine-exe", default=None,
                      help="with --engine own or auto: path of gpue-server (default: the GPUENSEMBLE_ENGINE_EXE "
                           "variable, then gpue-server in the engine folder of the GPUEnsemble home)")
    p_up.add_argument("--host", default="127.0.0.1", help="address to listen on (0.0.0.0 for the LAN)")
    p_up.add_argument("--port", type=int, default=None,
                      help=f"port of the chat page and API (default {UP_PORT}, or the next free one when another "
                           f"program has it)")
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
    p_up.add_argument("--see", action="store_true",
                      help="let the model read pictures attached in the chat page, when it can: its picture reader "
                           "(projector, mmproj) is downloaded and loaded with it. It takes its file size and about "
                           "0.3 GiB more of the first card where the model keeps its speed beside it; on a card "
                           "without that room it runs on the CPU, where the answers keep their speed and each "
                           "picture takes some 15 s to read (llama.cpp only; not in Fortissimo mode)")
    p_up.add_argument("--mtp", choices=["auto", "off"], default=None,
                      help="draft a few tokens ahead with the model's MTP head and let the model check them in one "
                           "pass (llama.cpp --spec-type draft-mtp): auto downloads the head when the model's "
                           "repository has one (asks first) and uses it when this PC has room (its experts stay in "
                           "RAM, about 3.4 GiB for Qwen3.8-Flash-Next, the rest takes about 1 GiB of a card); "
                           "the answers stay the same. Measured with Flash-Next on three PCs: 1.2-1.7x faster "
                           "generating. Default: auto with --mode fortissimo, where every token waits for other "
                           "PCs, and for the catalog's models marked for it; off otherwise (with the whole model "
                           "on one card it can be slower: Qwen4-35B-A3B on an RTX 4090, prose 126 -> 70 tokens/s). "
                           "With --engine own, the block inside the model's own file is used (qwen4exp files "
                           "that carry it; nothing is downloaded): by itself when the cards do not hold all of "
                           "the model's experts (the block's then stay in RAM too), with auto whenever the "
                           "cards have the room for it, with off never")
    p_up.add_argument("extra", nargs="*", help="extra arguments passed to llama-server (after --)")
    concerto: list[argparse.ArgumentParser] = []
    modes = ["ensemble"] + (["conductor"] if preview.CONCERTO else []) + (["fortissimo"] if preview.FORTISSIMO else [])
    if len(modes) > 1:  # (the modes not in the public release yet: preview.py)
        told = "ensemble (default): one model split over the cards"
        if preview.CONCERTO:
            told += ("; conductor: a model of its own on each card, directed by a main model on the largest card "
                     "(experimental; the team is picked from the cards and the catalog unless --team gives it; "
                     "`team` shows it first)")
        if preview.FORTISSIMO:
            told += ("; fortissimo: the largest model the PCs hold together: one model split over the cards, this "
                     "PC's RAM and the RAM of the other PCs whose workers lend it (worker --lend-ram), whose CPUs "
                     "compute the layers kept there (experimental; slow, a few tokens/s, and each start sends "
                     "those layers over the network)")
        p_up.add_argument("--mode", choices=modes, default="ensemble", help=told)
    if preview.FORTISSIMO:
        for p in (p_plan, p_args, p_run, p_rec):
            p.add_argument("--pool-ram", action="store_true",
                           help="plan as `up --mode fortissimo` does: with the RAM that other PCs lend "
                                "(worker --lend-ram), beside their GPUs, or with a MoE model's experts left in "
                                "its file on this PC's drive, whichever is faster")
        for p in (p_plan, p_args, p_run, p_rec, p_up):
            p.add_argument("--disk-gbs", type=float, default=None, metavar="N",
                           help="Fortissimo mode: GB/s at which experts left in the model file come in from its "
                                "drive (default: measured with a short read of the file; 0: never leave experts "
                                "in the file)")
    if preview.CONCERTO:  # not in the public release yet (preview.py)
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
                                "card of its own, by default this PC's smallest (another PC's when this PC has none free); "
                                "auto picks the default picture model; models: "
                                + ", ".join(m["id"] for m in imagegen.IMAGE_MODELS))
            p.add_argument("--video", metavar="MODEL[@GPU]", default=None,
                           help="with conductor mode and no --team: add a video member (stable-diffusion.cpp; ComfyUI for minimax-h3) on a "
                                "card of its own, by default the strongest card found (this PC's or another PC's whose worker runs models itself); auto picks minimax-h3 where the card "
                                "runs it (RTX 20-50, Windows, 6 GiB free), else wan2.2-ti2v-5b; models: "
                                + ", ".join(m["id"] for m in imagegen.VIDEO_MODELS if m.get("available", True)))
        p_up.add_argument("--video-seconds", type=float, default=None, metavar="SECONDS",
                          help="with conductor mode: the longest clip the video member makes when the user asks for "
                               "a length (default: the model's own cap, MiniMax H3 5 s; it was tried at 5 and 14 s, "
                               "and its sound was worse at 14 s)")
        concerto = [p_team]
        p_state.add_argument("--team", default=None, metavar="FILE",
                             help="conductor mode with this team (the app's team chosen by hand): each member checked "
                                  "on its card, and the models each card can take")
        p_check = sub.add_parser("team-check", help="the app's team chosen by hand checked again on the cards the last "
                                 "`state` found (fast: it does not look for cards or plan the whole list)")
        p_check.add_argument("--team", required=True, metavar="FILE", help="the team file (as `state --team`)")
        p_check.add_argument("--skip-gpu", action="append", metavar="NAME",
                             help="as given to the `state` it follows (another set of cards needs `state` again)")
        p_check.add_argument("--remote", action="append", metavar="FILE|auto", help="as given to the `state` it follows")
    if preview.FORTISSIMO:
        p_state.add_argument("--fortissimo", action="store_true",
                             help="also tell the model `up --mode fortissimo` would start by itself "
                                  "(fortissimo_pick; planned with this PC's drive, a second pass over the list)")
    for p in (p_plan, p_args, p_run, p_rec, p_up, p_state, *concerto):
        p.add_argument("--remote", action="append", metavar="FILE|auto",
                       help="GPUs on another PC: a file as `worker` prints it, or auto to find workers started "
                            "with --lan on the LAN and on this PC's Tailscale network (auto:ADDRESS,... asks "
                            "those addresses only; ADDRESS:PORT for a worker started with another --port); repeatable")
        p.add_argument("--skip-gpu", action="append", metavar="NAME",
                       help="leave this GPU out (its name as `state` lists it, e.g. \"GPU1 RTX 2080 SUPER\", or "
                            "CUDA1 for a card of this PC); repeatable. Without it every GPU found is used")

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
    if preview.FORTISSIMO:
        p_work.add_argument("--lend-ram", action="store_true",
                            help="lend this PC's RAM too, for a main PC started with `up --mode fortissimo`: layers "
                                 "that fit on no card are kept here and computed by this PC's CPU (a second RPC "
                                 "server, on the port three above --port, for the same PCs as the GPUs)")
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

    if preview.ROUTE:  # not in the public release yet (preview.py)
        p_route = sub.add_parser("route", help="prototype: send easy turns to a small fast model and hard ones to a large model, "
                                               "both on your own PCs (no cloud AI)")
        p_route.add_argument("--local", default="http://127.0.0.1:8080", help="the small model's llama-server (default http://127.0.0.1:8080); it also rates each turn")
        p_route.add_argument("--local-model", default=None, help="model name sent to the local side (default: as the client sent it)")
        p_route.add_argument("--strong", required=True,
                             help="the large model's llama-server on this PC, the LAN or Tailscale, e.g. http://127.0.0.1:8081 "
                                  "or http://192.168.10.2:8080 (public addresses are refused)")
        p_route.add_argument("--strong-model", default=None, help="model name sent to the large side (default: as the client sent it)")
        p_route.add_argument("--local-think", choices=("off", "low", "medium", "high"), default="off",
                             help="thinking of the small model when the request does not set it (default off: fast answers)")
        p_route.add_argument("--strong-think", choices=("off", "low", "medium", "high"), default=None,
                             help="thinking of the large model when the request does not set it (default: the model's own)")
        p_route.add_argument("--threshold", type=int, default=route.DEFAULT_THRESHOLD,
                             help=f"difficulty 1-5 up to which the local model answers (default {route.DEFAULT_THRESHOLD})")
        p_route.add_argument("--judge", choices=("model", "heuristic"), default="model",
                             help="who rates a turn: the local model (default) or a word-and-length rule")
        p_route.add_argument("--easy-models", default=",".join(route.DEFAULT_EASY_MODELS),
                             help="requests naming one of these models (comma separated) always go to the small model")
        p_route.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1)")
        p_route.add_argument("--port", type=int, default=8090, help="port to listen on (default 8090)")
        p_route.add_argument("--log", default=None, help="append each decision to this JSON Lines file")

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
    if args.command == "team-check":
        return _team_check(args)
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
    if args.command == "route":
        return _route(args)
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
        _drive(args, host, path, lambda s: print(s, file=sys.stderr, flush=True))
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
