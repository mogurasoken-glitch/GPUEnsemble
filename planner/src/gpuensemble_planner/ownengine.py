"""Arguments for GPUEnsemble's own engine (``gpue-server``, see ``engine/``), as an experiment.

The engine reads long prompts faster than llama.cpp when most expert weights
stay in RAM: it places the layers on the cards in turn and streams each layer's
experts to its card while the other card computes. It runs gpt-oss models on
NVIDIA cards of this PC. The Windows zip carries a build of it (a beta, since v0.1.2), used with
``up --engine auto`` or ``own``; elsewhere ``up --engine own`` needs the path of a ``gpue-server`` built
by hand. A card on another PC
(a worker's rpc-server) takes the first layers whole, with their experts; that
needs a ``gpue-server`` built with ``-DGGML_RPC=ON``.

The placement here is the one measured on the development PC (gpt-oss-120b on
an 11 GB and an 8 GB card: experts of the last five layers on the cards, the
other 31 in RAM), written as a rule of bytes.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .devices import GIB, Device
from .llamacpp import LlamaCommand
from .model import ModelProfile
from .plan import AUTO_CONTEXT_BASE, AUTO_CONTEXT_UNKNOWN_MAX, AUTO_CONTEXTS, PlanError

CHUNK = 4096  # tokens of a prompt chunk; the measurements used this
MIN_BATCH = 600  # shorter chunks compute their RAM experts on the CPU
# What a card needs beside weights and KV cache while a 4096-token chunk runs (measured: 0.7 GiB graph
# buffer on the 8 GB card, 0.9 GiB between ready and the peak on the 11 GB card).
GRAPH_BYTES = 1 * GIB
RING_SLOTS = 1
# RAM the engine takes beside the experts it keeps there: the page-locked staging areas of each card's
# ring (three of the largest expert tensor, 1.6 GiB a card with gpt-oss-120b), the activations of a
# context and the weights that are not on a card. Measured on the development PC with two cards: free RAM
# fell by 39.3 GiB with 34.8 GiB of experts in RAM (experiment 70), and the server's working set was
# 2.4 GiB above the experts with one staging area a card instead of three (experiment 72).
HOST_BYTES = int(4.5 * GIB)
# ... and without the ring (no staging areas): the server's working set was 1.4 GiB above the experts and
# free RAM fell by 1.75 GiB more than the experts (experiment 72, R3). The measured value, not a rounder
# one: ``up`` holds the plan to the RAM free now less ``devices.FREE_RAM_MARGIN``, and the development PC
# passes that by 0.3 GiB.
HOST_BYTES_NO_RING = int(1.75 * GIB)
# What a card needs beside weights and KV cache without the ring: the graph buffer and the operations on
# experts in RAM that a prompt chunk sends to the card (--op-offload). Measured on the 8 GB cards: 1.28 GiB.
NO_RING_WORK_BYTES = int(1.3 * GIB)
# The engine's measurements ran with 16 threads on a PC with 16 cores (32 with hyper-threading). One
# run with 32 generated at 6.6-6.7 tokens/s where runs with 16 gave 6.4-8.1: not compared properly yet.
MAX_THREADS = 16
# The architectures (GGUF general.architecture) gpue-server reads, each with the word a build says among
# its --features when it reads it (None: every build): gpt-oss, Qwen3 with experts or without, and
# Qwen3.5's (Qwen3.5, 3.6 and 3.8, without experts or with; most of its layers keep a state instead of
# keys and values). CHECKED are the ones measured on real cards against llama.cpp: ``up --engine auto`` and the
# app take the own engine for these only; ``--engine own`` runs the others too. qwen35: the real Qwen3.5-9B
# gave llama.cpp's answers and 110 % of its speed on the development PC (experiment 74).
# Qwen3.8 27B with a card of another PC answered long before llama.cpp did (experiment 76). qwen3: the real
# Qwen3-8B gave llama.cpp's answers at llama.cpp's speed there, so nothing is gained by taking it yet.
ARCHITECTURES = {"gpt-oss": None, "qwen3moe": "qwen3", "qwen3": "qwen3", "qwen35": "qwen35", "qwen35moe": "qwen35"}
CHECKED_ARCHITECTURES = frozenset({"gpt-oss", "qwen35"})
# the types with recurrent layers (a state instead of keys and values)
RECURRENT_ARCHITECTURES = frozenset({"qwen35", "qwen35moe"})


def has_avx2(platform: str | None = None) -> bool:
    """Whether this PC's processor has AVX2 (the zip's engine has a build for processors without it)."""
    import sys

    platform = platform or sys.platform
    try:
        if platform == "win32":
            import ctypes

            return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(40))  # PF_AVX2_INSTRUCTIONS_AVAILABLE
        with open("/proc/cpuinfo", encoding="ascii", errors="replace") as f:
            return " avx2" in f.read()
    except (OSError, AttributeError):
        return True


def runs(architecture: str) -> bool:
    """Whether ``up --engine auto`` and the app take the own engine for a model of this type (GGUF
    general.architecture): the types checked on real cards."""
    return architecture in CHECKED_ARCHITECTURES


def fits(model: ModelProfile, devices: list[Device], context: int, ram_bytes: int | None = None) -> bool:
    """Whether the own engine has a placement for this model on these cards (``up --engine auto`` leaves
    the model to llama.cpp when it has none, for example when a model without experts does not fit on
    the cards alone)."""
    try:
        engine_placement(model, devices, context, ram_bytes=ram_bytes)
    except PlanError:
        return False
    return True


def find_engine(home: str, executable: str | None = None, avx2: bool | None = None) -> str | None:
    """The ``gpue-server`` to run: one put into the GPUEnsemble home by hand (``<home>/engine/``), else the
    one the Windows zip carries (``engine/`` beside the zip's ``python`` folder), if there is one.

    The zip's engine folder holds the shared libraries, and ``avx2/`` and ``avx/`` each a gpue-server with
    the CPU library built for those processors (the development PC's has AVX but not AVX2)."""
    import os
    import sys

    folders = [os.path.join(home, "engine")]
    python_dir = os.path.dirname(os.path.abspath(executable or sys.executable))
    if os.path.basename(python_dir).lower() == "python":  # the zip's embeddable Python
        folders.append(os.path.join(os.path.dirname(python_dir), "engine"))
    for folder in folders:
        if os.path.isdir(os.path.join(folder, "avx2")):
            avx2 = has_avx2() if avx2 is None else avx2
            folder = os.path.join(folder, "avx2" if avx2 else "avx")
        for name in ("gpue-server.exe", "gpue-server"):
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return None


def engine_runtime_folders(exe: str, llama_cpp, platform: str | None = None) -> list[str]:
    """Folders to put first on PATH for the ``gpue-server`` at ``exe`` (Windows looks for DLLs there):

    * the zip's engine folder, when ``exe`` is one of its CPU builds (``engine/avx2/``): the shared libraries
      (ggml, its CUDA library, llama) are one level up;
    * ``bin/`` beside ``exe``, when a build straight from ``engine/`` left its libraries there;
    * the folder of the llama.cpp ``up`` installs (``llama_cpp()`` gives that install, setting it up if
      needed), when no CUDA runtime is beside the engine: the zip's build is made against CUDA 12.4 like that
      llama.cpp and leaves cudart and cuBLAS out (they are hundreds of MB).

    Nothing outside Windows."""
    import glob
    import os
    import sys

    if (platform or sys.platform) != "win32":
        return []
    here = os.path.dirname(os.path.abspath(exe))
    folders = []
    up = os.path.dirname(here)
    if os.path.basename(here).lower() in ("avx2", "avx") and glob.glob(os.path.join(up, "ggml*.dll")):
        folders.append(up)
    # A build straight from engine/ keeps its libraries in bin/ beside the program. They must come before
    # llama.cpp's folder: that one has a ggml of its own, which finds no card from here (development PC,
    # experiment 67: "no device named CUDA0").
    if glob.glob(os.path.join(here, "bin", "ggml*.dll")):
        folders.append(os.path.join(here, "bin"))
    if not any(glob.glob(os.path.join(f, "cudart64_*.dll")) for f in [here, *folders]):
        folders.append(llama_cpp().folder)
    return folders


def engine_features(exe: str, run=None, path_first: list[str] | None = None) -> set[str] | None:
    """What the ``gpue-server`` at ``exe`` says it can do (``--features``): "rpc" when it reaches cards on
    other PCs. None for a build that does not know the question, or that does not start.

    ``path_first`` (``engine_runtime_folders``) goes first on its PATH, as when it is started for a model: the
    zip's build finds its DLLs only so (v0.1.2 before this fix: exit code 0xC0000135, so the cards on other
    PCs were left out and gpt-oss-120b went to llama.cpp)."""
    import os
    import subprocess

    kwargs = {}
    if path_first:
        kwargs["env"] = dict(os.environ, PATH=os.pathsep.join([*path_first, os.environ.get("PATH", "")]))
    try:
        out = (run or subprocess.run)([exe, "--features"], capture_output=True, text=True, timeout=20, **kwargs)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    for line in (out.stdout or "").splitlines():
        if line.startswith("gpue-server features:"):
            return set(line.split(":", 1)[1].split())
    return None


def _ranges(layers: list[int]) -> str:
    """[0, 1, 2, 5] -> "0-2,5"."""
    out: list[str] = []
    for i in sorted(layers):
        if out and out[-1][1] == i - 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return ",".join(str(a) if a == b else f"{a}-{b}" for a, b in out)


def _kv_bytes(model: ModelProfile, layer: int, context: int) -> int:
    lp = model.layers[layer]
    tokens = min(context, lp.kv_window) if lp.kv_window else context
    return lp.kv_bytes_per_token * tokens + lp.state_bytes  # (the state of a recurrent layer: of a fixed size)


@dataclass
class CardShare:
    """What one card holds."""
    device: str  # the card's name
    llama_device: str
    layers: list[int]
    expert_layers: list[int]  # those of ``layers`` whose experts are on the card
    weight_bytes: int  # the layers without their experts, the experts kept, the output on the last card
    kv_bytes: int
    work_bytes: int  # the slot for experts streamed from RAM and the buffer a prompt chunk needs
    copy_bytes: int  # the other cards' attention, kept a second time for generated tokens
    capacity_bytes: int

    @property
    def used_bytes(self) -> int:
        return self.weight_bytes + self.kv_bytes + self.work_bytes + self.copy_bytes


@dataclass
class Placement:
    """Where the own engine puts ``model``: the layers on the cards in turn, most experts in RAM."""
    model: str
    context: int
    cards: list[CardShare]
    host_expert_layers: list[int]  # layers whose experts stay in RAM
    host_expert_bytes: int
    gather: int | None  # index in ``cards`` of the card that computes the attention of generated tokens
    notes: list[str] = field(default_factory=list)
    n_remote: int = 0  # the first cards of ``cards`` are on other PCs and hold runs of whole layers
    ring_slots: int = RING_SLOTS  # slots a card keeps for experts streamed from RAM while a prompt runs
    alternate: bool = True  # this PC's cards take the layers in turn; else each a run of them (no experts, or states)


def engine_placement(model: ModelProfile, devices: list[Device], context: int,
                     ram_bytes: int | None = None, make_room: bool | None = None,
                     ring_slots: int | None = None) -> Placement:
    """The own engine's placement of ``model`` on the local NVIDIA cards among ``devices``.

    ``ram_bytes`` is the RAM that weights may fill (``Host.ram_bytes``); without it RAM is not checked.
    ``make_room``: when the last card has no room for the copies that let generated tokens compute their
    attention on it alone, it gives experts back to RAM until they fit. Left out, that is done when the
    RAM allows it. ``ring_slots``: the slots each card keeps for experts streamed from RAM while a prompt
    runs. Left out, the cards keep ``RING_SLOTS``, and none when the PC's RAM is too small for the experts
    that then stay in it. Raises ``PlanError`` when the engine cannot run it.
    """
    if ring_slots is None and not model.is_moe:
        ring_slots = 0  # nothing to stream: a model without experts is on the cards whole
    if ring_slots is None:
        # Without the slot a card holds one more layer of experts, so fewer stay in RAM. Measured on the
        # development PC alone (two 8 GB cards, 64 GB of RAM, experiment 72): with the slot 33 layers of
        # experts would stay in RAM, which the PC cannot hold; without it 31, and gpt-oss-120b generated at
        # 16.3 tokens/s where llama.cpp gave 11.1. A prompt chunk then computes the experts in RAM as
        # llama.cpp does, each operation sent to the card (--op-offload): 4000 tokens in 40 s against 48 s
        # with llama.cpp (124 s on the CPU), and 12 s with the ring on a PC that has the RAM for it.
        try:
            return engine_placement(model, devices, context, ram_bytes, make_room, RING_SLOTS)
        except PlanError:
            return engine_placement(model, devices, context, ram_bytes, make_room, 0)
    if make_room is None:
        # Measured on the development PC (two 8 GB cards and a 24 GB card of another PC, experiment 64):
        # 14.3-14.9 tokens/s as placed, 16.6-17.1 with one more layer of experts in RAM and the attention
        # gathered.
        try:
            return engine_placement(model, devices, context, ram_bytes, True, ring_slots)
        except PlanError:
            return engine_placement(model, devices, context, ram_bytes, False, ring_slots)
    if model.architecture not in ARCHITECTURES:
        raise PlanError(f"the own engine runs gpt-oss, Qwen3 and Qwen3.5 models only (this one is {model.architecture})")
    local = [d for d in devices if not d.is_remote and (d.llama_device or "").startswith("CUDA")]
    if not local:
        raise PlanError("the own engine needs an NVIDIA card in this PC")
    # Cards on other PCs (an experiment: gpue-server built with GGML_RPC reaches a worker's rpc-server and
    # uses its first card). Such a card cannot take experts streamed from this PC's RAM, so it holds whole
    # layers with their experts, as one run from layer 0: a prompt chunk then crosses the network once.
    # Measured on the development PC with a 24 GB card at another site: 12 layers there, generation
    # 10.9-11.2 tokens/s against 9.7, and 19.7 GiB of RAM free against 0.8.
    remote: list[Device] = []
    for d in devices:
        # (that server's first card: the engine reaches no other, so none when the user left it out)
        if d.is_remote and d.rpc_slot in (None, 0) and all(d.rpc != r.rpc for r in remote):
            remote.append(d)
    # the smallest local card first: the layers go to the cards in turn, and the last layer and the output
    # (the larger share) then land on the largest card
    local.sort(key=lambda d: d.usable_bytes)
    n = model.n_layers
    while n > 1 and not (model.layers[n - 1].dense_bytes or model.layers[n - 1].expert_bytes):
        n -= 1  # blocks at the end that only predict tokens further ahead: the engine does not load them either
    slot = max(lp.expert_bytes for lp in model.layers)

    host_experts = set(range(n))
    shares: list[CardShare] = []
    at = 0
    for dev in remote:
        room = dev.usable_bytes - GRAPH_BYTES
        mine: list[int] = []
        weights = kv = 0
        while at < n - len(local):  # every local card keeps a layer
            lp = model.layers[at]
            need = lp.dense_bytes + lp.expert_bytes + _kv_bytes(model, at, context)
            if need > room:
                break
            room -= need
            weights += lp.dense_bytes + lp.expert_bytes
            kv += _kv_bytes(model, at, context)
            host_experts.discard(at)
            mine.append(at)
            at += 1
        if not mine:
            break  # (a card too small for a layer ends the run: the layers after it would not be a run)
        shares.append(CardShare(dev.name, "rpc:" + dev.rpc, mine, list(mine), weights, kv, GRAPH_BYTES, 0,
                                dev.usable_bytes))
    n_remote = len(shares)

    on_card: list[list[int]] = [[] for _ in local]
    # A model with experts whose layers keep a state (Qwen3.5's with experts) generates on every card, since
    # the engine does not gather it, so the cards taking turns only costs it. Measured on the development
    # PC with Qwen3.6-35B-A3B (40 layers, two 8 GB cards, the same number of expert layers on each card,
    # experiment 80): in turn 24.7-24.8 tokens/s generated and 64-65 for a 512 token prompt, in two runs
    # 29.0 and 86. So: a run for each card, of as many layers as it would take in turn.
    stateful = any(lp.state_bytes for lp in model.layers)
    alternate = model.is_moe and not stateful
    if alternate:
        for k, il in enumerate(range(at, n)):
            on_card[k % len(local)].append(il)
        last = (n - at - 1) % len(local)
    elif model.is_moe:
        il = at
        for i in range(len(local)):
            count = (n - at + len(local) - 1 - i) // len(local) if i < len(local) - 1 else n - il
            on_card[i] = list(range(il, il + count))
            il += count
        local = [dev for i, dev in enumerate(local) if on_card[i]]
        on_card = [layers for layers in on_card if layers]
        last = len(local) - 1
    else:
        # A model without experts has nothing to stream, so nothing is gained by the cards taking turns,
        # and every change of card costs a generated token a copy and a wait. Measured on the development
        # PC with Qwen3.5-9B (32 layers on two 8 GB cards in turn, experiment 74): 26.3 tokens/s against
        # llama.cpp's 58.9, which puts the layers on the cards in runs. So: all on the largest card when
        # it holds them, else a run for each card, the smallest first.
        def needs(first: int) -> int:
            return (sum(model.layers[il].dense_bytes + _kv_bytes(model, il, context) for il in range(first, n))
                    + model.head_bytes + NO_RING_WORK_BYTES)
        if needs(at) <= local[-1].usable_bytes:
            local = [local[-1]]
            on_card = [list(range(at, n))]
        else:
            il = at
            for i, dev in enumerate(local):
                room = dev.usable_bytes - NO_RING_WORK_BYTES
                while il < n:  # (the last card takes what is left; whether it holds it is checked below)
                    need = model.layers[il].dense_bytes + _kv_bytes(model, il, context)
                    if i < len(local) - 1 and need > room:
                        break
                    room -= need
                    on_card[i].append(il)
                    il += 1
            local = [dev for i, dev in enumerate(local) if on_card[i]]
            on_card = [layers for layers in on_card if layers]
        last = len(local) - 1
    left: list[int] = []  # per local card: bytes free after everything below
    for i, dev in enumerate(local):
        weights = sum(model.layers[il].dense_bytes for il in on_card[i]) + (model.head_bytes if i == last else 0)
        kv = sum(_kv_bytes(model, il, context) for il in on_card[i])
        work = GRAPH_BYTES + ring_slots * slot if ring_slots else NO_RING_WORK_BYTES
        room = dev.usable_bytes - (weights + kv + work)
        if room < 0:
            raise PlanError(f"{dev.name} is too small for the own engine with this model "
                            f"({(weights + kv + work) / GIB:.1f} GiB needed before any expert, "
                            f"{dev.usable_bytes / GIB:.1f} GiB usable)")
        kept: list[int] = []
        for il in reversed(on_card[i]):  # the last layers first, as measured
            if model.layers[il].expert_bytes > room:
                break
            room -= model.layers[il].expert_bytes
            weights += model.layers[il].expert_bytes
            host_experts.discard(il)
            kept.append(il)
        left.append(room)
        shares.append(CardShare(dev.name, dev.llama_device, on_card[i], sorted(kept), weights, kv, work, 0,
                                dev.usable_bytes))
    cards = local  # (what follows is about this PC's cards; in ``shares`` they come after the remote ones)

    # Generated tokens compute their attention on the last card alone. With the layers on the cards in
    # turn, a generated token makes each card work in short bursts, and a card that drives a display
    # clocks down between them (engine/README.md: 7.3 -> 9.9 tokens/s on the development PC). The card
    # then holds a second copy of the other cards' layers whose experts are in RAM, without the experts,
    # and of their keys and values. Without the room for them the card gives experts back to RAM
    # (``make_room``) when RAM has the room; else generation keeps the placement, and a small kernel
    # keeps the last card busy instead (8.4-8.9 tokens/s there).
    # With the attention gathered, the card holds its clocks through an answer only when it starts the
    # answer with them up: after a short further question it started low and stayed low (7.9 tokens/s).
    # The same small kernel therefore runs for the first two seconds of every answer (the engine sees
    # to that itself when GPUE_AWAKE asks for a backend of its own).
    gather = None
    # (without experts no layer waits on the RAM: nothing to gather; and the engine does not gather a model
    # whose layers keep a state, Qwen3.5's)
    if len(cards) > 1 and model.is_moe and not any(lp.state_bytes for lp in model.layers):
        twins = sum(model.layers[il].dense_bytes + _kv_bytes(model, il, context)
                    for il in sorted(host_experts) if il not in on_card[last])
        # (``make_room``: the last card gives its experts back to RAM, the first layer's first, until the
        # copies fit)
        mine = shares[n_remote + last]
        while make_room and twins > left[last] and mine.expert_layers:
            il = mine.expert_layers.pop(0)
            host_experts.add(il)
            mine.weight_bytes -= model.layers[il].expert_bytes
            left[last] += model.layers[il].expert_bytes
        if twins <= left[last]:
            gather = n_remote + last
            shares[gather].copy_bytes = twins

    # The experts that stay off the cards are read into RAM whole (--ram), and the engine takes HOST_BYTES
    # beside them. Without counting those, a placement passed here and then ran with the PC's RAM nearly
    # full: 49.0 GiB of experts left 0.4-2.3 GiB of 64 free, and 50.6 GiB left 0.9 (experiment 72, stopped
    # before the PC swapped). With them, the placement leaves about as much free as the planner's own
    # margin (``devices.FREE_RAM_MARGIN``).
    in_ram = sum(model.layers[il].expert_bytes for il in host_experts)
    beside = HOST_BYTES if ring_slots else HOST_BYTES_NO_RING
    if ram_bytes is not None and in_ram + beside > ram_bytes:
        raise PlanError(f"the own engine would keep {in_ram / GIB:.1f} GiB of experts in RAM with these cards and "
                        f"needs {beside / GIB:.1f} GiB beside them, and this PC has {ram_bytes / GIB:.1f} GiB "
                        f"for weights")

    notes = []
    if gather is not None:
        notes.append(f"generated tokens compute their attention on {shares[gather].device}")
    if not ring_slots and model.is_moe:
        notes.append("RAM is too small for the usual placement: the cards hold more experts and long prompts "
                     "take longer")
    notes.append("the model is read into RAM; loading takes several minutes")
    return Placement(model.name, context, shares, sorted(host_experts), in_ram, gather, notes, n_remote, ring_slots,
                     alternate)


def auto_context(model: ModelProfile, devices: list[Device], ram_bytes: int | None = None,
                 base: int = AUTO_CONTEXT_BASE) -> Placement:
    """The own engine's placement with the longest context that keeps the placement of ``base`` tokens.

    As for llama.cpp (``plan.auto_context``), a longer context only takes memory, its keys and values:
    the context grows through ``AUTO_CONTEXTS`` (up to the model's own ``max_context``) while every card
    keeps the same layers and experts, the attention stays gathered on the same card and no more experts
    stay in RAM, so generation is as fast. On the development PC alone (two 8 GB cards, 64 GB of RAM) that
    is ``base``: one more layer of experts in RAM would not fit in its RAM (experiment 72). Raises
    ``PlanError`` when the engine cannot run the model at ``base`` either.
    """
    cap = model.max_context or AUTO_CONTEXT_UNKNOWN_MAX
    base = min(base, cap) if model.max_context else base
    first = engine_placement(model, devices, base, ram_bytes=ram_bytes)
    best = first
    for context in AUTO_CONTEXTS:
        if context <= base or context > cap:
            continue
        try:
            placement = engine_placement(model, devices, context, ram_bytes=ram_bytes)
        except PlanError:
            break
        if not _same_shape(placement, first):
            break
        best = placement
    return best


def _same_shape(a: Placement, b: Placement) -> bool:
    """Whether two placements put every layer and expert in the same place (and so run as fast)."""
    return (a.ring_slots == b.ring_slots and a.gather == b.gather and a.n_remote == b.n_remote
            and a.host_expert_layers == b.host_expert_layers
            and [(c.llama_device, c.layers, c.expert_layers) for c in a.cards]
            == [(c.llama_device, c.layers, c.expert_layers) for c in b.cards])


def engine_command(model: ModelProfile, devices: list[Device], context: int, threads: int | None = None,
                   placement: Placement | None = None, gen_threads: int | None = None) -> LlamaCommand:
    """The ``gpue-server`` arguments and environment for ``model`` on the local NVIDIA cards among ``devices``.

    Raises ``PlanError`` when the engine cannot run it. ``cpu_expert_layers``
    of the result lists the layers whose experts stay in RAM.
    """
    p = placement or engine_placement(model, devices, context)
    # --layers counts the last layers of the model and the output; with --alternate only the total
    # and one count per card matter
    counts = [len(share.layers) for share in p.cards]
    n_local = len(p.cards) - p.n_remote
    n_placed = sum(counts) - sum(counts[:p.n_remote])
    counts[p.n_remote + (n_placed - 1) % n_local if p.alternate else len(counts) - 1] += 1
    args = ["--devices", ",".join(share.llama_device for share in p.cards), "--layers", ",".join(str(c) for c in counts)] + (
            ["--alternate"] + (["--block-first", str(p.n_remote)] if p.n_remote else []) if p.alternate else []) + [
            "--ring", str(p.ring_slots), "--ram", "--flash",
            "--min-batch", str(MIN_BATCH), "--chunk", str(CHUNK), "-c", str(context)]
    if not p.ring_slots:
        args.append("--op-offload")
    if p.host_expert_layers:
        args += ["--host-experts", _ranges(p.host_expert_layers)]
    if p.gather is not None:
        args += ["--gen-device", str(p.gather)]
    if threads:
        args += ["-t", str(min(threads, MAX_THREADS))]
        # a generated token wants the cores of one processor only (measured with 8 of 16: 14.1-14.2
        # against 13.6-13.8 tokens/s); prompts keep all the threads
        if gen_threads and gen_threads < min(threads, MAX_THREADS):
            args += ["--gen-threads", str(gen_threads)]
    env = {
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "GGML_OP_OFFLOAD_MIN_BATCH": str(MIN_BATCH),
        # A small kernel that keeps one card busy while tokens are generated, so its clocks stay up: the
        # card the attention is gathered on, else the last card. With two or more cards it runs on a
        # backend of its own (the fifth field), because the engine holds the cards for a whole token: all
        # through an answer when generation keeps the placement, at the start of an answer when the
        # attention is gathered. (The gathering card is the one with the last layer, which is not always
        # the last device: with 25 layers on two local cards it is the first of them. The kernel then ran
        # on the other card, and the gathering card sat at its low clock: 8.1-8.3 tokens/s, experiment 47.)
        "GPUE_AWAKE": f"0,512,{p.gather if p.gather is not None else len(p.cards) - 1}"
                      + (",0,1" if len(p.cards) > 1 else ""),
    }
    if model.architecture in RECURRENT_ARCHITECTURES and len(p.cards) == 1:
        # With one card the kernel shares the stream the engine works on, and the copies of the recurrent
        # states (a graph CUDA records) are made without holding the card: gpue-server with Qwen3.5-9B on one
        # card ended in the warm-up on "operation not permitted when stream is capturing". Without the kernel
        # it ran at 60.0 tokens/s, the E5, 2026-12-04 (the engine fix, holding the card for the copies, waits for a new build).
        del env["GPUE_AWAKE"]
    if p.ring_slots:
        # While tokens are generated, each local card computes the experts of the layer its ring slot
        # still holds from the prompt (measured with a third card on another PC: 12.3-12.7 -> 13.2-13.5
        # tokens/s).
        env["GPUE_PARK"] = "1"
    if p.gather is not None:
        # With the attention gathered, the card still dropped its clocks some seconds into an answer;
        # the kernel works again for 300 ms every 3 s (measured with a third card on another PC: 13.1-13.4
        # against 11.9-12.4 tokens/s, and no drop to the low clock).
        env["GPUE_KICK_EVERY_MS"] = "3000"
        env["GPUE_KICK_AGAIN_MS"] = "300"
    if p.host_expert_layers:
        # On a PC with two or more processors, each processor computes the experts kept in RAM from its
        # own memory (measured on two 8-core processors with a card of another PC added: 12.0-13.2 ->
        # 15.2-15.5 tokens/s, experiment 63). The engine does nothing with it on a PC with one.
        env["GPUE_SPLIT"] = "auto"
    return LlamaCommand(args=args, env=env, cpu_expert_layers=list(p.host_expert_layers), notes=list(p.notes))
