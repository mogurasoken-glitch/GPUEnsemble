"""Turn a plan into llama.cpp arguments (phase 1a).

Until the GPUEnsemble executor exists, the plan is carried out by stock
llama.cpp. That already removes the manual part of running a big model on
mismatched cards: no guessing ``-ngl``, ``-ts`` or ``-ncmoe``.

How a plan maps onto llama.cpp
------------------------------
* llama.cpp counts the output head as one more offloaded layer and gives it
  to the last device. So the CPU prefix (layers 0..c-1) is ``-ngl
  n_layers - c + 1`` (``-ngl 999`` when c is 0), and the last ``-ts`` entry
  gets one extra. Checked on the E5 rig: the load log then matches the plan
  layer for layer.
* ``-dev`` lists the GPUs in stage order and ``-ts`` gives each its exact
  number of layers, so llama.cpp splits the offloaded layers the same way.
* In ``moe`` mode, routed experts that the plan leaves in RAM are pinned to
  the CPU with ``-ot`` (the same mechanism as ``-ncmoe``). A layer's experts
  are one tensor each, so they move as a whole layer: per stage, the last
  layers keep their experts on the GPU until the stage's budget is spent.
* ``CUDA_DEVICE_ORDER=PCI_BUS_ID`` makes CUDA number the cards the way
  nvidia-smi does, so ``CUDA0`` means the same card everywhere.
* A plan that leaves experts in the model file on the drive (``Plan.disk_bytes``, Fortissimo mode)
  needs llama.cpp's default, the memory-mapped file: experts pinned to the CPU with ``-ot`` are
  then never read into RAM as a whole. On Windows llama-server's working set gets a hard upper
  limit (``LlamaCommand.working_set_bytes``): without one, loading DeepSeek V4.1 Flash on a 32 GB
  PC left 1.0 GiB of RAM free (benchmarks/fortissimo-one-pc.md).
* Cards on other PCs are served there by ``ggml-rpc-server`` and reached with
  ``--rpc host:port,...``. llama.cpp names their devices RPC0, RPC1, ... in
  the order of ``--rpc`` and, per server, in the order of the server's ``-d``
  (checked on the E5 rig: ``RPC0: 127.0.0.1:50052``). Only the servers the
  plan uses are listed, so a PC that is switched off does not stop a plan
  that leaves it out.
"""

from __future__ import annotations

import shlex
import subprocess
from dataclasses import dataclass, field

from .childproc import limit_working_set, spawn
from .devices import GIB, Device
from .model import ModelProfile
from .plan import BATCH_FOR_LARGER_UBATCH, UBATCH, Plan, offload_min_batch, streams_cpu_weights

ALL_LAYERS = 999
# RAM left to the rest of llama-server and the system below the RAM for weights, when the working set
# of a plan with experts in the model file is limited: 15.78 GiB of the 17.78 the plan could fill, on the
# 32 GB development PC, kept 4.2 GiB or more free while it answered.
WORKING_SET_MARGIN = 2 * GIB

# Pre-tokenizer names that newer files carry and an older llama.cpp does not know yet, with the name it knows
# that splits text the same way. Written for b12375 (GPUEnsemble's llama.cpp until 0.1.6); b13263, the one it
# installs now, knows "qwen4" itself, and the alias stays for an install that could not be updated (it gave
# the same tokens there too). Qwen4-35B-A3B (2026-12-04)
# says "qwen4": llama.cpp added that name in b12969 (ggml-org/llama.cpp#33626) as the "qwen35" rule plus
# ignore_merges, and its vocabulary is the one Qwen3.8-Flash-Next carries with "qwen35". Checked on the E5 rig
# with the ggml-org Q4_K_M file's own vocabulary: b12375 with "qwen35" gave the same tokens as b12969 with
# "qwen4" for 44 of 44 texts (Japanese, Chinese, code, numbers, URLs, emoji, chat markers). Without it
# b12375 stops with "unknown pre-tokenizer type: 'qwen4'".
PRE_TOKENIZER_ALIASES = {"qwen4": "qwen35"}


@dataclass
class LlamaCommand:
    args: list[str]
    env: dict[str, str]
    cpu_expert_layers: list[int] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rpc_servers: list[str] = field(default_factory=list)  # host:port of each --rpc server
    path_first: list[str] = field(default_factory=list)  # folders put first on PATH (where Windows finds DLLs)
    # Upper limit for the server's working set (Windows), for a plan with experts left in the mapped
    # model file; 0: none.
    working_set_bytes: int = 0
    # Prompt lengths for the warm-up instead of WARMUP_PROMPTS (None: those).
    warmup_sizes: "tuple[int, ...] | None" = None

    def shell(self, exe: str, windows: bool = False, model: str | None = None,
              extra: list[str] | None = None) -> str:
        """The command as one line to paste into a shell; with ``model`` and
        ``extra``, exactly what ``run`` starts."""
        args = (["-m", model] if model else []) + self.args + list(extra or [])
        if windows:
            env = "".join(f"$env:{k}='{v}'; " for k, v in self.env.items())
            quoted = " ".join(_ps_quote(a) for a in args)
            return f"{env}& {_ps_quote(exe)} {quoted}"
        env = "".join(f"{k}={shlex.quote(v)} " for k, v in self.env.items())
        return env + " ".join(shlex.quote(a) for a in [exe, *args])


def _ps_quote(s: str) -> str:
    if s and all(c.isalnum() or c in "-_./:\\=," for c in s):
        return s
    return "'" + s.replace("'", "''") + "'"


def _expert_layers_on_cpu(model: ModelProfile, plan: Plan) -> list[int]:
    """Layers whose routed experts stay in RAM, at whole-layer granularity."""
    on_cpu: list[int] = [i for i in range(plan.cpu_layers) if model.layers[i].expert_bytes]
    if plan.mode != "moe":
        return on_cpu
    for stage in plan.stages:
        if stage.n_layers == 0:
            continue
        layers = range(stage.first_layer, stage.last_layer + 1)
        total = sum(model.layers[i].expert_bytes for i in layers)
        budget = stage.expert_fraction_on_gpu * total
        # Keep the last layers of the stage on the GPU while they fit.
        for i in reversed(layers):
            size = model.layers[i].expert_bytes
            if size and size <= budget + 1:  # +1: float rounding when everything fits
                budget -= size
            elif size:
                on_cpu.append(i)
    return sorted(on_cpu)


def _layer_regex(layers: list[int]) -> str:
    return r"blk\.(" + "|".join(str(i) for i in layers) + r")\.ffn_.*_exps\."


def rpc_device_names(plan: Plan, devices: list[Device]) -> tuple[list[str], dict[str, str]]:
    """The ``--rpc`` servers a plan needs, and the llama.cpp name of each remote card.

    Every card a listed server serves gets a name, used or not, because the
    server offers all of them; the rig lists each server's cards in the order
    of that server's ``-d``.
    """
    by_name = {d.name: d for d in devices}
    used = {by_name[s.device].rpc for s in plan.stages if s.n_layers} - {None}
    servers: list[str] = []
    for d in devices:
        if d.rpc and d.rpc in used and d.rpc not in servers:
            servers.append(d.rpc)
    names: dict[str, str] = {}
    first = 0  # the number of the server's first card
    for server in servers:
        mine = [d for d in devices if d.rpc == server]
        for k, d in enumerate(mine):
            # (a card left out by the user is not in ``devices``, but the server still offers it)
            names[d.name] = f"RPC{first + (d.rpc_slot if d.rpc_slot is not None else k)}"
        first += max([len(mine)] + [d.rpc_cards for d in mine if d.rpc_cards is not None])
    return servers, names


# The fewest tokens a picture is given by a Qwen picture reader. llama-server says so itself when it loads
# one ("Qwen-VL models require at minimum 1024 image tokens ... try adding --image-min-tokens 1024"): a small
# picture otherwise gets a few hundred tokens and its digits are misread. Measured with Qwen3.5-4B on a laptop
# (2026-12-14): "4721" in a 640x480 picture was read right in 6 of 6 answers with it and in 3 of 5 without;
# the picture goes from 438 to 1174 tokens, 2 s more to read on the card (12 s more with the reader on the
# CPU). A picture of 1280x960 has 1338 tokens either way.
QWEN_IMAGE_MIN_TOKENS = 1024


def reader_args(mmproj: str, model: str, given: list[str] | tuple = ()) -> list[str]:
    """llama-server's arguments for a model started with its picture reader (the projector, ``--mmproj``).

    ``model`` is whatever names the model (its catalog id, file, architecture): a Qwen model's reader is told
    its fewest tokens per picture (``QWEN_IMAGE_MIN_TOKENS``) unless the user's own arguments (``given``) do.
    """
    args = ["--mmproj", mmproj]
    if "qwen" in model.lower() and "--image-min-tokens" not in given:
        args += ["--image-min-tokens", str(QWEN_IMAGE_MIN_TOKENS)]
    return args


def llama_command(
    plan: Plan,
    model: ModelProfile,
    devices: list[Device],
    tool: str = "server",
    threads: int | None = None,
    ram_bytes: int | None = None,
) -> LlamaCommand:
    """Arguments for ``llama-server`` / ``llama-cli`` (tool="server") or ``llama-bench``.

    llama-bench reads a comma as "try several values", so its ``-ts`` and
    ``-dev`` use ``/`` and the context size is left to its own ``-p``/``-n``.
    """
    if tool not in ("server", "bench"):
        raise ValueError(f"tool must be server or bench, not {tool!r}")
    by_name = {d.name: d for d in devices}
    stages = [s for s in plan.stages if s.n_layers > 0]
    servers, rpc_names = rpc_device_names(plan, devices)
    names = []
    for s in stages:
        dev = by_name[s.device]
        if dev.is_remote:
            names.append(rpc_names[dev.name])
            continue
        if not dev.llama_device:
            raise ValueError(f"{dev.name} has no llama.cpp device name; set llama_device in the rig file")
        names.append(dev.llama_device)

    # +1: llama.cpp offloads the output head as a layer of the last device.
    ngl = ALL_LAYERS if plan.cpu_layers == 0 else model.n_layers - plan.cpu_layers + 1
    sep = "/" if tool == "bench" else ","
    # --rpc first: llama.cpp reads the arguments in order, and --list-devices
    # added after it then shows the remote cards too.
    args = ["--rpc", ",".join(servers)] if servers else []
    if names:
        args += ["-ngl", str(ngl), "-sm", "layer", "-dev", sep.join(names)]
    else:
        # Every layer on the CPU (no GPU here or anywhere): a GPU build would still take a card for
        # prompts (op offload), so tell it there is none.
        args += ["-ngl", "0", "-dev", "none"]
    if len(stages) > 1:
        counts = [s.n_layers for s in stages]
        counts[-1] += 1
        args += ["-ts", sep.join(str(c) for c in counts)]
    if tool == "server":
        args += ["-c", str(plan.context)]
    else:
        # llama-server turns flash attention on by itself (auto); llama-bench leaves it off unless told,
        # and then reads prompts 17% slower (Llama 3.3 70B on the E5 rig: pp512 29.2 against 34.0).
        args += ["-fa", "1"]
    if plan.kv_type != "f16":
        # A quantized V cache needs flash attention, which llama.cpp turns on by default (auto).
        args += ["-ctk", plan.kv_type, "-ctv", plan.kv_type]
    if threads and (plan.cpu_layers or (model.is_moe and plan.mode == "moe")):
        args += ["-t", str(threads)]

    if plan.ubatch > UBATCH:
        # Longer prompt chunks: the copy of the CPU's weights to the GPU is shared by more tokens.
        args += ["-b", str(BATCH_FOR_LARGER_UBATCH), "-ub", str(plan.ubatch)]

    notes: list[str] = []
    cpu_experts = _expert_layers_on_cpu(model, plan) if model.is_moe else []
    if cpu_experts:
        args += ["-ot", f"{_layer_regex(cpu_experts)}=CPU"]
    if (cpu_experts or plan.cpu_layers) and not streams_cpu_weights(plan, model, devices):
        # Compute CPU-resident experts on the CPU during prompts too, instead of
        # copying them to the first GPU for every batch (phase 1a: pp 2.6x).
        args += ["-nopo", "1"] if tool == "bench" else ["--no-op-offload"]
    if cpu_experts:
        gpu_moe = [i for s in stages for i in range(s.first_layer, s.last_layer + 1) if i not in cpu_experts]
        notes.append(f"experts of {len(cpu_experts)} layers run on the CPU; {len(gpu_moe)} layers keep them on a GPU")
    working_set = 0
    warmup_sizes = None
    if plan.disk_bytes:
        # Experts that neither the cards nor the RAM hold: the file stays memory-mapped (llama.cpp's
        # default), so only the experts a token uses come into RAM, and the system drops the ones not
        # used for longest. Read into RAM (-lm none) the model would not fit.
        notes.append(f"the model file is memory-mapped: {plan.disk_bytes / GIB:.1f} GiB of experts stay on the "
                     "drive and are read when a token uses them")
        if ram_bytes and ram_bytes > 2 * WORKING_SET_MARGIN:
            working_set = ram_bytes - WORKING_SET_MARGIN
        # (a long prompt uses nearly every expert, so the usual warm-up would read most of them from the drive)
        warmup_sizes = WARMUP_PROMPTS_SHORT
    elif tool == "server" and model.lookup_on_disk(ram_bytes) and model.total_weight_bytes > ram_bytes \
            and lazy_lookup(model):
        # A model with a per-layer lookup table that llama.cpp reads lazily (Qwen3.8-Flash-Next: 27 GiB of
        # rows of which a token reads 16): the table stays mapped and only the rows tokens ask for come in,
        # also with -lm none (llama.cpp's --lazy-mode auto maps tensors flagged for it above 4 GiB). The
        # rest is read into RAM: mapped on Windows, every page read while loading (the cards' and other
        # PCs' layers too) stays in llama-server's working set. With 15 layers on the CPU and 25 in the
        # laptop's RAM, the E5's free RAM fell from 52 to 0.3 GiB while Flash-Next Q4_K_XL loaded, the
        # CPU's layers were paged in from the drive and it generated 0.45 tok/s for an estimate of 3.9;
        # read into RAM with a similar split (ff2, 2026-12-04) 38 GiB stayed free and it made 5.2 tok/s.
        args += ["-lm", "none", "--no-host"]
        notes.append(f"the model is read into RAM instead of memory-mapped, except its {model.lookup_bytes / GIB:.1f} GiB "
                     "of lookup tables, which stay on the disk and are read a few rows at a time")
    elif tool == "server" and model.lookup_on_disk(ram_bytes) and model.total_weight_bytes > ram_bytes:
        # A model with lookup tables that llama.cpp does not read lazily, whose plan keeps the rest within
        # the RAM for weights. Mapped, the rows no token has asked for stay on the disk; read into RAM, the
        # tables alone would take more than half of a 64 GiB PC.
        notes.append(f"the model file is memory-mapped: its {model.lookup_bytes / 1024**3:.1f} GiB of lookup tables "
                     "stay on the disk and are read a few rows at a time")
    elif tool == "server" and ram_bytes and model.total_weight_bytes > ram_bytes:
        # The model is larger than the RAM set aside for weights. With mmap the
        # whole file stays mapped (GPU tensors too) and the OS keeps evicting
        # CPU expert pages: on the E5 rig gpt-oss-120b fell to 6.7 tok/s on new
        # prompts and prompt speed to 1-6 tok/s. Reading it into RAM instead
        # (and not into pinned host buffers, which ran out of memory) keeps
        # 7.8-8.0 from the first request, at the cost of a ~5 min load.
        args += ["-lm", "none", "--no-host"]
        notes.append("the model is read into RAM instead of memory-mapped; loading takes several minutes")
    alias = PRE_TOKENIZER_ALIASES.get(model.tokenizer_pre)
    if tool == "server" and alias:
        args += ["--override-kv", f"tokenizer.ggml.pre=str:{alias}"]
        notes.append(f"the file's pre-tokenizer {model.tokenizer_pre!r} is read as {alias!r}, which splits text the same "
                     "way, for the llama.cpp release GPUEnsemble uses")
    env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID"}
    if cpu_experts and plan.ubatch > UBATCH and streams_cpu_weights(plan, model, devices):
        # Short prompts stay on the CPU: copying their experts to the GPU takes longer than computing them.
        env["GGML_OP_OFFLOAD_MIN_BATCH"] = str(offload_min_batch(plan))
    return LlamaCommand(args=args, env=env, cpu_expert_layers=cpu_experts, notes=notes,
                        rpc_servers=servers, working_set_bytes=working_set, warmup_sizes=warmup_sizes)


# Architectures whose per-layer lookup table llama.cpp flags for lazy reading (TENSOR_READ_LAZY in
# src/models of b12375): with --lazy-mode auto, its default, such a table above LAZY_MIN_BYTES stays
# mapped whatever the load mode, and only the rows tokens look up are read.
LAZY_LOOKUP_ARCHITECTURES = ("qwen4exp", "deepseek41", "gemma4")
LAZY_MIN_BYTES = 4 * GIB


def lazy_lookup(model: ModelProfile) -> bool:
    """Whether llama.cpp leaves the model's lookup tables on the disk also when it reads the rest into RAM."""
    return model.architecture in LAZY_LOOKUP_ARCHITECTURES and model.lookup_bytes > LAZY_MIN_BYTES


def _server_address(args: list[str]) -> tuple[str, int]:
    """Host and port llama-server will listen on, from its arguments."""
    host, port = "127.0.0.1", 8080
    for i, a in enumerate(args[:-1]):
        if a == "--host":
            host = args[i + 1]
        elif a == "--port":
            port = int(args[i + 1])
    if host in ("0.0.0.0", "::"):
        host = "127.0.0.1"
    return host, port


READY_TIMEOUT = 900.0  # seconds a model may take to load before llama-server is given up


class Stopped(Exception):
    """The caller's ``stop`` event was set while llama-server was loading."""


def wait_ready(host: str, port: int, proc: "subprocess.Popen | None" = None,
               timeout: float = READY_TIMEOUT, poll: float = 2.0, say=None, every: float = 60.0,
               stop=None, name: str = "llama-server") -> float:
    """Wait until llama-server (or the server called ``name``) answers /health with 200. Returns the seconds waited.

    Stops early with RuntimeError if ``proc`` exits while loading. With ``say``,
    tells every ``every`` seconds that it is still loading, since llama-server
    itself prints nothing for minutes while it reads a big model or sends its
    weights to other PCs. With ``stop`` (a ``threading.Event``), raises
    ``Stopped`` once it is set.
    """
    import time
    import urllib.error
    import urllib.request

    base = f"http://{host}:{port}"
    start = time.monotonic()
    told = start
    while True:
        if stop is not None and stop.is_set():
            raise Stopped()
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{name} exited with code {proc.returncode} while loading")
        try:
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                if r.status == 200:
                    return time.monotonic() - start
        except (urllib.error.URLError, ConnectionError, OSError):
            pass
        now = time.monotonic()
        if now - start > timeout:
            raise TimeoutError(f"llama-server at {base} did not become ready in {timeout:.0f} s")
        if say is not None and now - told >= every:
            told = now
            say(f"still loading ({(now - start) / 60:.0f} min so far; Ctrl+C stops it)")
        if stop is not None:
            stop.wait(poll)
        else:
            time.sleep(poll)


def _stop(proc: "subprocess.Popen") -> None:
    """Terminate llama-server and make sure it is gone."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


# Prompt lengths (tokens) for the warm-up. llama.cpp's CUDA matrix kernels are
# instantiated per batch-size class, and a build without kernels for the card
# (CUDA 12.4 on Turing) has the driver compile each class on first use: on the
# E5 rig the first 17-token prompt took 30 s and the next 3-token one 39 s.
WARMUP_PROMPTS = (1, 4, 12, 24, 48, 96, 192, 512)
# For a plan with experts left in the model file: DeepSeek V4.1 Flash read a 488-token prompt in 39 s
# and 42 GiB from the drive (benchmarks/fortissimo-one-pc.md), so only short prompts warm it up.
WARMUP_PROMPTS_SHORT = (1, 4, 12, 24)


def warm_up(host: str, port: int, sizes: tuple[int, ...] = WARMUP_PROMPTS, timeout: float = 900.0) -> float:
    """Send short completions of several prompt lengths so that the GPU kernels
    are compiled before the first real request, then one chat message so that
    the chat template's start is in the prompt cache. Returns the seconds it took."""
    import json
    import time
    import urllib.request

    def post(path: str, body: dict) -> None:
        req = urllib.request.Request(f"http://{host}:{port}{path}", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            r.read()

    start = time.monotonic()
    for n in sizes:
        post("/completion", {"prompt": " ".join(["hello"] * n), "n_predict": 2, "cache_prompt": False})
    # Last, one chat message, kept in the prompt cache: the chat template's own start (Qwen3.8-Flash-Next's adds a
    # 42-token system prompt to every conversation) is then read already when the first question comes. On the E5
    # a short first question took 3.7-4.4 s to its first token without it, 1.5-2.3 s with it
    # (benchmarks/first-token.md).
    post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 1,
                                  "cache_prompt": True})
    return time.monotonic() - start


def interruptible(fn, *args):
    """Call ``fn(*args)`` in a thread and wait for it in short steps.

    On Windows, Ctrl+C does not interrupt a blocking socket read, so a warm-up
    request stuck behind a kernel compile kept the launcher, and through it
    llama-server, running for over 30 s after Ctrl+C on the E5 rig. Waiting
    here instead lets the KeyboardInterrupt through at once.
    """
    import threading

    result: dict = {}

    def target() -> None:
        try:
            result["value"] = fn(*args)
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            result["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    while thread.is_alive():
        thread.join(0.2)
    if "error" in result:
        raise result["error"]
    return result["value"]


class LineLog:
    """Writes whole lines to a stream from several threads.

    llama-server's log and the launcher's own messages share the terminal. The
    server's output goes through ``forward`` a line at a time, so a message
    such as "ready: ..." never lands in the middle of a server line (on the E5
    rig it did, and a script waiting for a line starting with "ready:" missed it).
    """

    def __init__(self, out=None):
        import sys
        import threading

        self.out = out if out is not None else sys.stderr
        self.lock = threading.Lock()

    def say(self, text: str) -> None:
        with self.lock:
            self.out.write(text + "\n")
            self.out.flush()

    def forward(self, stream) -> None:
        """Copy ``stream`` (bytes, e.g. a child's stdout) line by line until it ends."""
        for raw in iter(stream.readline, b""):
            line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
            self.say(line)


def run(exe: str, command: LlamaCommand, model_path: str, extra: list[str] | None = None,
        warmup: bool = False, on_ready=None, ready_timeout: float = READY_TIMEOUT,
        log: "LineLog | None" = None, stop=None, public: "tuple[str, int] | None" = None) -> int:
    """Start llama.cpp with the plan's arguments and wait for it.

    For llama-server, prints a "ready" line once the model has loaded (and
    warmed up), then calls ``on_ready(host, port)`` if given; it gives up
    after ``ready_timeout`` seconds of loading. The
    program is stopped whenever this function leaves, including on Ctrl+C
    during loading, and the OS ends it if Python itself is killed
    (see ``childproc``).

    ``public`` (host, port) is where users reach the server when something stands in front of it (the
    handoff proxy): the "ready" line names it instead of the server's own address.

    ``log`` takes the server's output and this function's messages (stderr
    unless given). ``stop`` (a ``threading.Event``) lets another thread end
    it: once set, the server is stopped and 130 returned, as on Ctrl+C.
    """
    import os
    import sys

    from .llamabin import cuda_cache_env

    import subprocess
    import threading

    env = dict(os.environ, **command.env, **cuda_cache_env())
    if command.path_first:
        env["PATH"] = os.pathsep.join([*command.path_first, env.get("PATH", "")])
    argv = [exe, "-m", model_path, *command.args, *(extra or [])]
    # gpue-server (GPUEnsemble's own engine) takes the same -m/--host/--port and answers the same /health
    server = any(name in os.path.basename(exe).lower() for name in ("llama-server", "gpue-server"))
    log = log or LineLog()
    if server:
        proc, guard = spawn(argv, env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        threading.Thread(target=log.forward, args=(proc.stdout,), daemon=True).start()
    else:
        proc, guard = spawn(argv, env)
    if not guard.active:
        log.say(f"note: if this launcher is killed, {os.path.basename(exe)} may keep running ({guard.how})")
    if command.working_set_bytes:
        # (right after the start: the limit has to be there before the weights pass through the mapped file)
        problem = limit_working_set(proc, command.working_set_bytes)
        if problem is None:
            log.say(f"note: {os.path.basename(exe)} may keep {command.working_set_bytes / GIB:.1f} GiB in RAM at "
                    "most; the rest of the model stays in the file on the drive")
        elif problem:
            log.say(f"warning: no limit on the RAM {os.path.basename(exe)} uses ({problem}): if this PC runs "
                    "out of RAM while the model loads, close other programs and start again")
    try:
        if not server:
            return _wait(proc, stop)
        host, port = _server_address(argv)
        try:
            seconds = wait_ready(host, port, proc, timeout=ready_timeout, say=log.say, stop=stop,
                                 name="gpue-server" if "gpue-server" in os.path.basename(exe).lower() else "llama-server")
            timing = f"loaded in {seconds:.0f} s"
            if warmup:
                log.say(f"loaded in {seconds:.0f} s; warming up (the first start on a PC compiles GPU kernels, "
                        "which can take a few minutes once)")
                try:
                    warm = interruptible(warm_up, host, port, command.warmup_sizes or WARMUP_PROMPTS)
                    timing += f", warmed up in {warm:.0f} s"
                except OSError as e:
                    try:
                        proc.wait(timeout=3)  # a server that broke the connection by ending is gone in moments
                    except subprocess.TimeoutExpired:
                        pass
                    if proc.poll() is not None:
                        # The server itself ended during the warm-up (gpue-server stopped on a CUDA error
                        # with Qwen3.5-9B on one card, the E5, 2026-12-04): it never became ready, so the
                        # caller may still start the model another way.
                        log.say(f"error: {os.path.basename(exe)} ended during the warm-up (exit code "
                                f"{proc.returncode}): {e}")
                        return proc.returncode or 1
                    log.say(f"warning: warm-up failed ({e}); the first requests may be slow")
            shown_host, shown_port = public or (host, port)
            if shown_host in ("0.0.0.0", "::"):
                shown_host = "127.0.0.1"
            log.say(f"ready: http://{shown_host}:{shown_port}/v1 ({timing})")
            if on_ready is not None:
                try:
                    on_ready(host, port)
                except Exception as e:  # noqa: BLE001 - a convenience must not stop the server
                    log.say(f"note: {e}")
        except TimeoutError as e:
            log.say(f"warning: {e}; leaving it running")
        except RuntimeError as e:
            log.say(f"error: {e}")
            return proc.returncode or 1
        except Stopped:
            return 130
        return _wait(proc, stop)
    except KeyboardInterrupt:
        return 130
    finally:
        _stop(proc)


def _wait(proc: "subprocess.Popen", stop=None) -> int:
    """The program's exit code, or 130 once ``stop`` is set (the caller then stops the program)."""
    if stop is None:
        import subprocess

        # In short steps: on Windows a blocking wait keeps Ctrl+C and Ctrl+Break from being seen
        # until the program has ended by itself.
        while True:
            try:
                return proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                continue
    while proc.poll() is None:
        if stop.wait(0.2):
            return 130
    return proc.returncode
