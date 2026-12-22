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
# Qwen4-35B-A3B runs without the ring, its long prompts in chunks of STATE_CHUNK tokens, and the cards keep
# more experts for it. Measured on the development PC with its Q4_K_M (two 8 GB cards, experiments 91-93):
# with the ring and 21-22 layers of experts in RAM it generated 26.5-27.0 tokens/s and read 2111 tokens in
# 11.6 s; without the ring and 16 layers in RAM 29.5-30.8 tokens/s and 9.4 s in chunks of 1024 (llama.cpp:
# 27.4-30.0 tokens/s and 15.1 s). A card then needs 0.2 GiB beside weights and KV cache, and 0.4 MiB more
# for each token of a chunk (0.13 GiB at 256, 0.19 at 512, 0.41 at 1024 tokens; with 4096 the 0.5 GiB left
# were not enough). Every chunk of MIN_BATCH tokens or more sends the experts in RAM to the cards once, so
# shorter chunks read slower (640: 14.0 s), and so does a model with more experts in RAM: Qwen3.8-Flash-Next
# (35 GiB in RAM) read the same prompt in 94.8 s against 31.2 s with the ring for 8.1 against 7.7 tokens/s,
# and Qwen3.6-35B-A3B (qwen35moe) in 14.4 s against 7.2 s for 32 against 30 tokens/s. So only models that
# leave at most STATE_MAX_HOST_BYTES of experts in RAM take this placement.
# Qwen3.6-35B-A3B takes it too since experiment 138 (the development PC, two 8 GB cards, through ``up``, the
# same hour, the engine on llama.cpp b13259): with the ring and 22 layers of experts in RAM 32.8 / 32.3 /
# 33.3 tokens/s (39.2 / 39.1 / 39.5 without the kernel that keeps a card awake, see ``engine_command``) and
# a 3369-token prompt read at 402 tokens/s; without the ring or the kernel, 17 layers in RAM and chunks of 1024 42.4 /
# 42.1 / 43.0 and 224 tokens/s, with twice the context (16384 tokens); llama.cpp b13263 37.2 / 37.3 / 37.4
# and 128 tokens/s. A prompt of one chunk (874 tokens) was read as fast either way (142-144 tokens/s,
# llama.cpp 64).
STATE_ARCHITECTURES = frozenset({"qwen4exp", "qwen35moe"})
STATE_MAX_HOST_BYTES = 12 * GIB
STATE_CHUNK = 1024
# The room a card keeps for such a chunk beside the card's reserve (``Device.reserve_bytes``, 1 GiB). It was
# 0.25 GiB + 0.45 MiB a token (0.70 GiB) at first, which left 17 layers of experts in RAM on the development
# PC and 0.95 GiB of each card unused at the most (29.0-29.5 tokens/s; experiment 95). With 15 layers in RAM
# the same PC generated 29.6-31.7 tokens/s and read 2111 tokens in 9.1 s and 4206 in 16.1 s, the cards at
# most at 7587 and 7658 of 8192 MiB (0.24 GiB of that other programs'); with 13 a long prompt no longer fit
# (experiment 98). The cards grow by 0.40-0.43 GiB while reading in chunks of 1024, and start 0.3 GiB above
# the weights and KV cache: the reserve takes most of that, and this number is the one that gives the 15
# layers measured (0.45 GiB still gave 17, experiment 99).
STATE_WORK_BYTES = int(0.28 * GIB)
# That room was measured with prompts of up to 4206 tokens. A chunk's graph grows with what the chunk looks
# back at: the table of which earlier position each of its tokens may read (32-bit as it is built, 16-bit
# as the attention reads it) and one layer's keys and values. On the CPU with a model of Qwen4's width,
# chunks of 1024: 106.1 MiB of graph at 2048 positions, 126.2 at 6144, 164.1 at 12288, which is 5-6.3 bytes
# for each token of the chunk and position; a generated token's graph 1 KiB a position there, the keys and
# values of a layer. With the flat number a 11880-token prompt did not fit at 16384 tokens of context on
# the development PC (HTTP 500; the engine has read such a prompt in smaller chunks since, experiment 114).
STATE_WORK_TOKENS = 4096
STATE_CELL_BYTES = 6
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
# qwen4exp (Qwen3.8-Flash-Next, Qwen4): the real Flash-Next file computes llama.cpp's numbers bit for bit on
# the CPU and answers right on two 8 GB cards, at 3.6-4.3 tokens/s with every expert in RAM where llama.cpp
# gave 9.1 (experiments 83-86), so it is not taken by itself.
ARCHITECTURES = {"gpt-oss": None, "qwen3moe": "qwen3", "qwen3": "qwen3", "qwen35": "qwen35", "qwen35moe": "qwen35",
                 "qwen4exp": "qwen4exp"}
CHECKED_ARCHITECTURES = frozenset({"gpt-oss", "qwen35"})
# Types taken by themselves in one shape of placement only, the one measured: where this PC's
# cards hold most of the experts and the rest stay in RAM (``measured_shape``). Qwen4-35B-A3B on two 8 GB
# cards through ``up``, the same hour (experiments 110-112): the engine 34.8-36.0 tokens/s and, with a file
# that carries the block that guesses one token ahead, 35-41, where llama.cpp gave 31.3-33.2; a 2000-token
# prompt in 8-9 s against 15 s (experiment 89). Not Qwen3.8-Flash-Next (see above), a card on another PC,
# or cards that hold every expert, which are not measured. qwen35moe: Qwen3.6-35B-A3B in the same shape
# (experiment 138, see ``STATE_ARCHITECTURES``): 42.4 / 42.1 / 43.0 tokens/s against llama.cpp's 37.2 / 37.3 /
# 37.4, an answer that repeats most of its prompt 45.7 against 36.8.
CHECKED_PLACED_ARCHITECTURES = frozenset({"qwen4exp", "qwen35moe"})
# the types with recurrent layers (a state instead of keys and values)
RECURRENT_ARCHITECTURES = frozenset({"qwen35", "qwen35moe", "qwen4exp"})
# The word a build says among its --features when it reads a model whose tokenizer name llama.cpp b12375
# does not know (``llamacpp.PRE_TOKENIZER_ALIASES``: Qwen4-35B-A3B's "qwen4") as the rule it does know.
PRE_ALIAS_FEATURE = "pre-alias"
# The word a build says when it generates with a model's own block that guesses one token ahead (--mtp):
# the block proposes the token after the next, the model checks both in one pass, and the text stays the
# same token for token. The block (one layer with its experts) goes on the card that holds the output.
DRAFT_FEATURE = "mtp"
# The word a build says when the block's experts can stay in RAM (--mtp-host-experts), as those of a layer
# do. On cards that do not hold all of the model's experts, the block's then take no room from them: in
# Qwen4-35B-A3B the block's experts are as large as two layers' (0.83 GiB of the block's 0.9).
DRAFT_HOST_FEATURE = "mtp-host"
DRAFT_ARCHITECTURES = frozenset({"qwen4exp"})
# What the block needs on its card beside its weights: its keys and values and the graphs it keeps.
DRAFT_WORK_BYTES = int(0.1 * GIB)
# ... as counted for AUTO_CONTEXT_BASE tokens of context. Past that the block's keys and values grow as a
# layer's do, and so does the graph in which the block catches up with a prompt, DRAFT_STEP positions at a
# time (the engine's ``draft_step_``; 1024 at first, and at 16384 tokens of context a 2111-token prompt then
# ended in HTTP 500 on the development PC, experiment 114).
DRAFT_STEP = 256


# The words a build says when it guesses from the text itself: when the last COPY_TOKENS tokens stand
# earlier in the text, the token that followed them there is read together with the next one
# (--copy-draft), and a second guess behind it when both are likely enough (--two-guesses, a share of
# COPY_TWO_MIN). The model checks every guess, and on the CPU the text is the same token for token; on
# cards a step of two or three tokens rounds differently from single ones, so an answer may be worded
# differently from some point on, as with the block that guesses ahead. Measured on the development PC
# with Qwen4-35B-A3B Q4_K_M (two 8 GB cards, experiment 116): questions answered in new words 37.8 / 37.2 /
# 36.6 tokens/s against 35.6 / 35.7 / 36.0 without, an answer that repeats most of its prompt 49.6 against
# 35.6. Not together with the block that guesses ahead: second guesses cost it 7-12 % there.
COPY_FEATURES = frozenset({"copy-draft", "two-guesses"})
# ... and only for the types it is measured with, on this PC's cards alone (with a card of another PC it is
# not measured). The other types on the development PC (two 8 GB cards, experiment 125, tokens/s without
# and with): an answer that repeats most of its prompt gpt-oss-20b 66.0 -> 95.4, Qwen3.5-9B 61.0 -> 74.5,
# Qwen3.6-35B-A3B 32.7 -> 38.9; three questions answered in new words 67.2 / 67.0 / 67.0 -> 71.2 / 67.1 /
# 66.6, 61.9 / 61.8 / 61.9 -> 63.2 / 62.9 / 64.0 and 32.6 / 33.1 / 32.9 -> 32.8 / 31.4 / 33.5. Reading the
# prompt took the same time, and the cards held 40-100 MiB more.
COPY_ARCHITECTURES = frozenset({"qwen4exp", "gpt-oss", "qwen35", "qwen35moe"})
# A step that reads guesses computes the experts in RAM once for every token it reads, while the cards' share
# of the step grows little: a wrong guess costs more the more layers keep their experts in RAM. Measured
# with up to 21 of 40 layers of experts in RAM (Qwen3.6-35B-A3B above, where the experts took 9 of a
# token's 31 ms; Qwen4-35B-A3B 15-17 of 40). gpt-oss-120b on two 8 GB cards keeps 31 of 36 there, about half
# of a token's time, where a guess has to be right 6 times in 10 to pay (the share from which guesses are
# read at all), and it is not measured: with more than this share of the layers no guesses are copied.
COPY_MAX_HOST_SHARE = 0.75
COPY_TOKENS = 3
COPY_TWO_MIN = 0.9


def can_copy(model: ModelProfile, features: set[str] | None) -> bool:
    """Whether a build with ``features`` guesses from the text for ``model`` (without the block that guesses ahead)."""
    return model.architecture in COPY_ARCHITECTURES and COPY_FEATURES <= (features or set())


def can_draft(model: ModelProfile, features: set[str] | None) -> bool:
    """Whether ``model`` carries the block and a build with ``features`` generates with it."""
    return (model.draft_bytes > 0 and model.architecture in DRAFT_ARCHITECTURES
            and DRAFT_FEATURE in (features or set()))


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


def runs(architecture: str, placement: "Placement | None" = None) -> bool:
    """Whether ``up --engine auto`` and the app take the own engine for a model of this type (GGUF
    general.architecture): the types checked on real cards, and with ``placement`` (the engine's placement
    of the model on this PC) also the types checked in that shape of placement only."""
    if architecture in CHECKED_ARCHITECTURES:
        return True
    return architecture in CHECKED_PLACED_ARCHITECTURES and placement is not None and measured_shape(placement)


def measured_shape(p: "Placement") -> bool:
    """Whether ``p`` is the placement Qwen4-35B-A3B and Qwen3.6-35B-A3B were measured in against llama.cpp: this PC's cards
    alone, no ring, long prompts in short chunks, and some of the experts (not all, at most
    ``STATE_MAX_HOST_BYTES``) in RAM."""
    return (not p.ring_slots and p.chunk == STATE_CHUNK and not p.n_remote and bool(p.host_expert_layers)
            and p.host_expert_bytes <= STATE_MAX_HOST_BYTES)


def takes(model: ModelProfile, devices: list[Device], context: int, ram_bytes: int | None = None) -> bool:
    """Whether ``up --engine auto`` and the app take the own engine for ``model`` on these cards: a type
    it runs by itself (``runs``) that it has a placement for (``fits``)."""
    try:
        placement = engine_placement(model, devices, context, ram_bytes=ram_bytes)
    except PlanError:
        return False
    return runs(model.architecture, placement)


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


def _chunk_work_bytes(model: ModelProfile, context: int) -> int:
    """What a card keeps free for a prompt chunk of ``STATE_CHUNK`` tokens with ``context`` positions to look back at."""
    row = max((lp.kv_bytes_per_token for lp in model.layers), default=0)
    return STATE_WORK_BYTES + max(0, context - STATE_WORK_TOKENS) * (STATE_CHUNK * STATE_CELL_BYTES + row)


def _draft_work_bytes(model: ModelProfile, context: int) -> int:
    """What the block that guesses one token ahead needs on its card beside its weights."""
    row = max((lp.kv_bytes_per_token for lp in model.layers), default=0)  # (the block's own are not in the profile)
    return DRAFT_WORK_BYTES + max(0, context - AUTO_CONTEXT_BASE) * (DRAFT_STEP * STATE_CELL_BYTES + 2 * row)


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
    chunk: int = 4096  # tokens of a long prompt read at once (``CHUNK``; ``STATE_CHUNK`` for experts with states)
    draft: bool = False  # the last card also holds the block that guesses one token ahead (``--mtp``)
    draft_host: bool = False  # ... without the block's experts, which stay in RAM (``--mtp-host-experts``)
    copies: bool = False  # guesses copied from the text (``--copy-draft``, ``--two-guesses``); never with ``draft``
    awake: bool = True  # a small kernel keeps one card busy while tokens are generated (``GPUE_AWAKE``)


def engine_placement(model: ModelProfile, devices: list[Device], context: int,
                     ram_bytes: int | None = None, make_room: bool | None = None,
                     ring_slots: int | None = None, short_chunks: bool = False, draft: bool = False,
                     draft_host: bool = False, copies: bool = False) -> Placement:
    """The own engine's placement of ``model`` on the local NVIDIA cards among ``devices``.

    ``ram_bytes`` is the RAM that weights may fill (``Host.ram_bytes``); without it RAM is not checked.
    ``make_room``: when the last card has no room for the copies that let generated tokens compute their
    attention on it alone, it gives experts back to RAM until they fit. Left out, that is done when the
    RAM allows it. ``ring_slots``: the slots each card keeps for experts streamed from RAM while a prompt
    runs. Left out, the cards keep ``RING_SLOTS``, and none when the PC's RAM is too small for the experts
    that then stay in it. ``draft``: the last card also holds the model's block that guesses one token
    ahead (``--mtp``), experts included. ``draft_host`` (a build that can, ``DRAFT_HOST_FEATURE``): the
    block's experts stay in RAM unless the cards hold all of the model's experts and the block's beside
    them. ``copies`` (a build that can, ``can_copy``; not with ``draft``): guesses are copied from the text,
    and every state of a recurrent layer keeps one more copy on its card for the second guess; not when a
    card of another PC takes part or more than ``COPY_MAX_HOST_SHARE`` of the layers keep their experts in
    RAM (not measured there). Raises ``PlanError`` when the engine cannot run it.
    """
    copies = copies and not draft
    if ring_slots is None and make_room is None and not short_chunks and not draft:
        whole = _whole_on_cards(model, devices, context, copies)
        if whole is not None:
            return whole
    if ring_slots is None and not model.is_moe:
        ring_slots = 0  # nothing to stream: a model without experts is on the cards whole
    if ring_slots is None and model.is_moe and model.architecture in STATE_ARCHITECTURES:
        try:
            short = engine_placement(model, devices, context, ram_bytes, make_room, 0, True, draft, draft_host, copies)
            if short.host_expert_bytes <= STATE_MAX_HOST_BYTES:
                return short
        except PlanError:
            pass
    if ring_slots is None:
        # Without the slot a card holds one more layer of experts, so fewer stay in RAM. Measured on the
        # development PC alone (two 8 GB cards, 64 GB of RAM, experiment 72): with the slot 33 layers of
        # experts would stay in RAM, which the PC cannot hold; without it 31, and gpt-oss-120b generated at
        # 16.3 tokens/s where llama.cpp gave 11.1. A prompt chunk then computes the experts in RAM as
        # llama.cpp does, each operation sent to the card (--op-offload): 4000 tokens in 40 s against 48 s
        # with llama.cpp (124 s on the CPU), and 12 s with the ring on a PC that has the RAM for it.
        try:
            return engine_placement(model, devices, context, ram_bytes, make_room, RING_SLOTS, draft=draft,
                                    draft_host=draft_host, copies=copies)
        except PlanError:
            return engine_placement(model, devices, context, ram_bytes, make_room, 0, draft=draft, draft_host=draft_host,
                                    copies=copies)
    if make_room is None:
        # Measured on the development PC (two 8 GB cards and a 24 GB card of another PC, experiment 64):
        # 14.3-14.9 tokens/s as placed, 16.6-17.1 with one more layer of experts in RAM and the attention
        # gathered.
        try:
            return engine_placement(model, devices, context, ram_bytes, True, ring_slots, short_chunks, draft, draft_host, copies)
        except PlanError:
            return engine_placement(model, devices, context, ram_bytes, False, ring_slots, short_chunks, draft, draft_host, copies)
    if model.architecture not in ARCHITECTURES:
        raise PlanError(f"the own engine runs gpt-oss, Qwen3, Qwen3.5 and Qwen4 models only (this one is {model.architecture})")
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
    copies = copies and not n_remote  # (measured with this PC's cards only)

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
        if copies:
            kv += sum(model.layers[il].state_bytes for il in on_card[i])  # (the copy a second guess steps back to)
        work = (GRAPH_BYTES + ring_slots * slot if ring_slots else
                _chunk_work_bytes(model, context) if short_chunks else NO_RING_WORK_BYTES)
        if draft and i == last:
            # (with ``draft_host`` the block's experts are counted below, once the model's own have their place)
            weights += model.draft_bytes - (model.draft_expert_bytes if draft_host else 0)
            work += _draft_work_bytes(model, context)
        room = dev.usable_bytes - (weights + kv + work)
        if room < 0:
            raise PlanError(f"{dev.name} is too small for the own engine with this model "
                            f"({(weights + kv + work) / GIB:.1f} GiB needed before any expert, "
                            f"{dev.usable_bytes / GIB:.1f} GiB usable)")
        kept: list[int] = []
        # The layers with the smallest experts first, and of equal ones the last. Where the layers differ in
        # size, more of them fit a card, and every layer of experts on a card is one the processor does not
        # compute for a generated token; the smaller layers are also the slower ones there (fewer bits a
        # weight). Measured on the development PC (two 8 GB cards, through ``up``, experiment 149), the last
        # layers first against the smallest first: Qwen3.8-Flash-Next (0.62-1.11 GiB a layer, the later the
        # larger) 43 layers in RAM and 11.2 tokens/s against 41 layers and 11.7 (llama.cpp b13263 11.5 the
        # same night); Qwen4-35B-A3B (0.35 and 0.41 GiB) 13 layers and 39.2 against 12 layers and 41.1, the
        # experts in RAM 12.7 ms a token against 9.0. A 4251-token prompt read in the same time (51 s).
        for il in sorted(reversed(on_card[i]), key=lambda il: model.layers[il].expert_bytes):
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

    # The block's experts: in RAM when some of the model's own are there, since a layer's experts on the
    # card save a generated token more than the block's do (the block is read once a guess, and a step
    # reads two tokens through every layer). On the card when it holds them beside all of the model's.
    block_in_ram = draft and draft_host and model.draft_expert_bytes > 0
    if block_in_ram and not host_experts and left[last] >= model.draft_expert_bytes:
        block_in_ram = False
        left[last] -= model.draft_expert_bytes
        shares[n_remote + last].weight_bytes += model.draft_expert_bytes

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
    in_ram = sum(model.layers[il].expert_bytes for il in host_experts) + (model.draft_expert_bytes if block_in_ram else 0)
    beside = HOST_BYTES if ring_slots else HOST_BYTES_NO_RING
    if ram_bytes is not None and in_ram + beside > ram_bytes:
        raise PlanError(f"the own engine would keep {in_ram / GIB:.1f} GiB of experts in RAM with these cards and "
                        f"needs {beside / GIB:.1f} GiB beside them, and this PC has {ram_bytes / GIB:.1f} GiB "
                        f"for weights")

    notes = []
    if gather is not None:
        notes.append(f"generated tokens compute their attention on {shares[gather].device}")
    if not ring_slots and model.is_moe and not short_chunks:
        notes.append("RAM is too small for the usual placement: the cards hold more experts and long prompts "
                     "take longer")
    if draft:
        notes.append(f"{shares[-1].device} also holds the block that guesses one token ahead"
                     + (" (its experts stay in RAM)" if block_in_ram else ""))
    if copies and len(host_experts) > COPY_MAX_HOST_SHARE * n:
        # (not measured with this many layers of experts in RAM: the placement without the copies)
        return engine_placement(model, devices, context, ram_bytes, make_room, ring_slots, short_chunks, draft,
                                draft_host, False)
    if copies:
        notes.append("where an answer repeats earlier text, the tokens that followed there are guessed and checked together")
    notes.append("the model is read into RAM; loading takes several minutes")
    return Placement(model.name, context, shares, sorted(host_experts), in_ram, gather, notes, n_remote, ring_slots,
                     alternate, STATE_CHUNK if short_chunks else CHUNK, draft, block_in_ram, copies)


def _whole_on_cards(model: ModelProfile, devices: list[Device], context: int, copies: bool) -> Placement | None:
    """A model with experts that two or more of this PC's cards hold whole: a run of layers for each card.

    The usual placement of such a model puts the layers on the cards in turn and keeps a slot for experts
    streamed from RAM, which pays when most experts stay in RAM. When every expert has room on the cards
    there is nothing to stream, and the turns only cost a generated token a change of card for every
    layer. gpt-oss-20b on the development PC (two 8 GB cards, experiments 125-128): in turn, with one
    layer's experts in RAM, 67-71 tokens/s where llama.cpp, with a run on each card, gave 83-86. So: all on
    the largest card when it holds them, else a run for each card, the smallest first. None when the
    cards do not hold the model whole, for a model whose layers keep a state (those are in runs already)
    and with a card of another PC (not measured).

    Measured with a run on each card (experiments 130-134, the same PC): 85-88 tokens/s (llama.cpp 86), 117
    where the answer repeats earlier text, and a 3200-token prompt read at 2600 tokens/s instead of 1100.
    The cards then work all through a token, so nothing keeps them awake (``Placement.awake``): the
    kernel that does that elsewhere worked all through the answer on a stream of its own, gave nothing
    (85-88 without it, the cards at the same clocks) and cost a fifth of the speed in every start that
    Windows put on the processor the kernel's card is not on (68-72 and 78-80 in place of 87 and 117).
    """
    if not model.is_moe or any(lp.state_bytes for lp in model.layers) or model.architecture not in ARCHITECTURES:
        return None
    if any(d.is_remote for d in devices):
        return None
    local = sorted((d for d in devices if (d.llama_device or "").startswith("CUDA")), key=lambda d: d.usable_bytes)
    if len(local) < 2:
        return None
    n = model.n_layers

    def need(il: int) -> int:
        lp = model.layers[il]
        return lp.dense_bytes + lp.expert_bytes + _kv_bytes(model, il, context)

    if sum(need(il) for il in range(n)) + model.head_bytes + GRAPH_BYTES <= local[-1].usable_bytes:
        local = [local[-1]]
    on_card: list[list[int]] = [[] for _ in local]
    il = 0
    for i, dev in enumerate(local):
        room = dev.usable_bytes - GRAPH_BYTES - (model.head_bytes if i == len(local) - 1 else 0)
        while il < n and need(il) <= room:
            room -= need(il)
            on_card[i].append(il)
            il += 1
    if il < n or not on_card[-1]:
        return None  # (the last card holds the output: it keeps a layer)
    shares = []
    for i, dev in enumerate(local):
        if not on_card[i]:
            continue
        last = i == len(local) - 1
        weights = sum(model.layers[j].dense_bytes + model.layers[j].expert_bytes for j in on_card[i])
        shares.append(CardShare(dev.name, dev.llama_device, on_card[i], list(on_card[i]),
                                weights + (model.head_bytes if last else 0),
                                sum(_kv_bytes(model, j, context) for j in on_card[i]), GRAPH_BYTES, 0, dev.usable_bytes))
    notes = ["every expert is on a card: each card holds a run of layers"]
    if copies:
        notes.append("where an answer repeats earlier text, the tokens that followed there are guessed and checked together")
    notes.append("the model is read into RAM; loading takes several minutes")
    return Placement(model.name, context, shares, [], 0, None, notes, 0, 0, False, CHUNK, False, False, copies,
                     awake=len(shares) < 2)


def auto_context(model: ModelProfile, devices: list[Device], ram_bytes: int | None = None,
                 base: int = AUTO_CONTEXT_BASE, draft: bool = False, draft_host: bool = False,
                 copies: bool = False) -> Placement:
    """The own engine's placement with the longest context that keeps the placement of ``base`` tokens.

    As for llama.cpp (``plan.auto_context``), a longer context only takes memory, its keys and values:
    the context grows through ``AUTO_CONTEXTS`` (up to the model's own ``max_context``) while every card
    keeps the same layers and experts, the attention stays gathered on the same card and no more experts
    stay in RAM, so generation is as fast. On the development PC alone (two 8 GB cards, 64 GB of RAM) that
    is ``base``: one more layer of experts in RAM would not fit in its RAM (experiment 72).

    The placement that reads long prompts in short chunks (Qwen4-35B-A3B, ``measured_shape``) may leave
    ``AUTO_CONTEXT_HOST_LAYERS`` more layers of experts in RAM than at ``base``, as llama.cpp's plan may be
    3 % slower (``plan.AUTO_CONTEXT_SLOWER``). Measured on the development PC through ``up`` (two 8 GB
    cards, experiment 114): 8192 tokens with 15 such layers 36.8 / 37.2 / 36.1 tokens/s, 16384 with 16
    35.6 / 35.5 / 35.5, where llama.cpp, which takes 16384 there by itself, gave 30.0 / 30.5 / 30.8.
    That layer is for the first step only (``AUTO_CONTEXT_LAYER_STEP`` times ``base``): Qwen3.6-35B-A3B, whose
    placement is the same at 8192 and 16384 tokens (17 layers), would take 32768 with 18 since the cards
    keep the layers with the smallest experts, and generated 39.1 / 38.6 / 39.1 tokens/s there against
    41.2 / 40.9 / 40.4 at 16384 the same hour, 5 % less (experiments 153 and 154; ``--ctx 32768`` chooses it).
    Raises ``PlanError`` when the engine cannot run the model at ``base`` either.
    """
    cap = model.max_context or AUTO_CONTEXT_UNKNOWN_MAX
    base = min(base, cap) if model.max_context else base
    first = engine_placement(model, devices, base, ram_bytes=ram_bytes, draft=draft, draft_host=draft_host, copies=copies)
    if first.ring_slots and first.host_expert_layers and any(lp.state_bytes for lp in model.layers):
        # The ring placement of a model whose layers keep a state stays at ``base``: a longer context takes
        # more of a card than its keys and values, and the room counted for a prompt chunk (``GRAPH_BYTES``)
        # is what gpt-oss needs. Measured on the development PC with Qwen3.8-Flash-Next (two 8 GB cards,
        # experiment 141): at 32768 tokens, which the cards' numbers allowed (0.4 GiB of keys and values
        # instead of 0.1), the cards stood 0.8 and 0.7 GiB higher before a prompt, and a 4251-token prompt
        # ended in HTTP 500 (1251 MiB for a chunk's graph not to be had on the first card; a chunk that
        # streams its experts from the ring is not read in smaller chunks instead). At 8192 it was read in
        # 51.5 s, the cards at 7953 and 7517 MiB at the most: 16384 would not have fit either.
        return first
    best = first
    for context in AUTO_CONTEXTS:
        if context <= base or context > cap:
            continue
        try:
            placement = engine_placement(model, devices, context, ram_bytes=ram_bytes, draft=draft, draft_host=draft_host,
                                         copies=copies)
        except PlanError:
            break
        if not (_same_shape(placement, first)
                or (context <= AUTO_CONTEXT_LAYER_STEP * base and _a_layer_more(placement, first))):
            break
        best = placement
    return best


AUTO_CONTEXT_HOST_LAYERS = 1
AUTO_CONTEXT_LAYER_STEP = 2  # ... up to this many times the base context


def _a_layer_more(a: Placement, first: Placement) -> bool:
    """Whether ``a`` is the short-chunk placement ``first`` with at most ``AUTO_CONTEXT_HOST_LAYERS`` more
    layers of experts in RAM, everything else in the same place."""
    return (not first.ring_slots and first.chunk == STATE_CHUNK and bool(first.host_expert_layers)
            and a.ring_slots == first.ring_slots and a.chunk == first.chunk and a.gather == first.gather
            and a.n_remote == first.n_remote and a.draft == first.draft and a.draft_host == first.draft_host
            and [(c.llama_device, c.layers) for c in a.cards] == [(c.llama_device, c.layers) for c in first.cards]
            and set(a.host_expert_layers) >= set(first.host_expert_layers)
            and len(a.host_expert_layers) <= len(first.host_expert_layers) + AUTO_CONTEXT_HOST_LAYERS)


def _same_shape(a: Placement, b: Placement) -> bool:
    """Whether two placements put every layer and expert in the same place (and so run as fast)."""
    return (a.ring_slots == b.ring_slots and a.chunk == b.chunk and a.gather == b.gather and a.n_remote == b.n_remote
            and a.host_expert_layers == b.host_expert_layers and a.draft_host == b.draft_host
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
            "--min-batch", str(MIN_BATCH), "--chunk", str(p.chunk), "-c", str(context)]
    if not p.ring_slots:
        args.append("--op-offload")
    if p.host_expert_layers:
        args += ["--host-experts", _ranges(p.host_expert_layers)]
    if p.gather is not None:
        args += ["--gen-device", str(p.gather)]
    if p.draft:
        args.append("--mtp")
        if p.draft_host:
            args.append("--mtp-host-experts")
    elif p.copies:
        args += ["--copy-draft", str(COPY_TOKENS), "--two-guesses", str(COPY_TWO_MIN)]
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
    if p.host_expert_layers and any(lp.state_bytes for lp in model.layers) and (p.chunk == STATE_CHUNK or not p.n_remote):
        # Not for a model with experts in RAM whose layers keep a state (generation is not gathered on one
        # card for it, so the kernel would work all through an answer): the kernel works while the
        # processors compute the experts in RAM, and those then take longer than the clocks are worth.
        # Measured on the development PC (two 8 GB cards, through ``up``, which holds the cards' clocks itself):
        # Qwen4-35B-A3B in short chunks (experiments 105-107): with the kernel 30.7-31.8 tokens/s (experts
        # 8.1 ms a token; 13.8 ms and 27-28 tokens/s before the engine rested it while they are computed),
        # without it 32.6-32.8 (6.4 ms), although the second card then ran at about 1200 MHz instead of 2000.
        # Qwen3.6-35B-A3B with the ring (experiment 138): 32.8 / 32.3 / 33.3 tokens/s with the kernel, experts
        # 9.9 ms of a token's 29.6; 39.2 / 39.1 / 39.5 without, 7.1 of 24.7 ms.
        # Qwen3.8-Flash-Next with the ring, 43 layers of experts in RAM (experiment 141): 10.2 / 10.2 / 10.2
        # with the kernel (experts 55.1 ms of a token's 96.9), 11.1 / 11.0 / 11.1 without (51.8 of 91.7 ms;
        # llama.cpp b13263: 11.0), both cards at 1650 MHz either way; a start with the kernel on the other
        # processor gave 6.0-6.4 (156-168 ms a token).
        # The text was the same to the last character without the kernel each time. Not measured with a card
        # of another PC in the ring placement: that keeps the kernel.
        del env["GPUE_AWAKE"]
    if "GPUE_AWAKE" in env and model.architecture in RECURRENT_ARCHITECTURES and len(p.cards) == 1:
        # With one card the kernel shares the stream the engine works on, and the copies of the recurrent
        # states (a graph CUDA records) are made without holding the card: gpue-server with Qwen3.5-9B on one
        # card ended in the warm-up on "operation not permitted when stream is capturing". Without the kernel
        # it ran at 60.0 tokens/s, the E5, 2026-12-04 (the engine fix, holding the card for the copies, waits for a new build).
        del env["GPUE_AWAKE"]
    if not p.awake:
        # every card works all through a token: see ``_whole_on_cards``
        env.pop("GPUE_AWAKE", None)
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


def member_command(model: ModelProfile, devices: list[Device], context: int, exe: str, runtime: list[str],
                   features: set[str] | None, threads: int | None = None, gen_threads: int | None = None,
                   ram_bytes: int | None = None) -> LlamaCommand:
    """The ``gpue-server`` command for one Concerto member on this PC's cards among ``devices`` (``--engine
    auto`` for a team, 2026-12-17: 「独自エンジンを使おう」), the way ``up --engine auto`` decides for one
    model: a type the engine takes by itself, read by this build, with a placement on these cards alone.
    Raises ``PlanError`` with the reason when llama.cpp is to run the member instead. ``exe`` is the
    gpue-server, ``runtime`` its ``engine_runtime_folders`` and ``features`` its ``engine_features``."""
    mine = [d for d in devices if not d.is_remote]
    if not mine:
        raise PlanError("the own engine runs a member on this PC's cards only")
    if model.architecture not in CHECKED_ARCHITECTURES and model.architecture not in CHECKED_PLACED_ARCHITECTURES:
        raise PlanError(f"it is not checked with {model.architecture} models yet" if model.architecture in ARCHITECTURES
                        else f"it does not read {model.architecture} models")
    word = ARCHITECTURES.get(model.architecture)
    if word and word not in (features or set()):
        raise PlanError(f"this gpue-server is an older build that does not read {model.architecture} models")
    from .llamacpp import PRE_TOKENIZER_ALIASES
    if model.tokenizer_pre in PRE_TOKENIZER_ALIASES and PRE_ALIAS_FEATURE not in (features or set()):
        raise PlanError(f"this gpue-server is an older build that does not read the '{model.tokenizer_pre}' "
                        "tokenizer name")
    placement = engine_placement(model, mine, context, ram_bytes=ram_bytes, copies=can_copy(model, features))
    if not runs(model.architecture, placement):
        raise PlanError(f"it is checked with {model.architecture} models only where this PC's cards hold most of "
                        "the experts and the rest stay in RAM")
    command = engine_command(model, mine, context, threads=threads, placement=placement, gen_threads=gen_threads)
    command.notes = []
    command.path_first = list(runtime)
    return command
