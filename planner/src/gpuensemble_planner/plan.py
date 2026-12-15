"""Place a model's layers on several GPUs (layer split / pipeline parallel).

Model of the hardware
---------------------
Generating one token runs the stages one after another, and each stage is
limited by how fast it can read its own weights. So the time per token is

    sum over layers of  bytes read for that layer / bandwidth where it lives

The bytes read are the layer's weights plus its KV cache up to the current
position, so a token late in a long context is slower than an early one.
On the CPU, attention over the cache is far slower than reading the same
bytes of weights (phase 1a on the E5 rig: f16 cache at ~1.5 GB/s), so it has
its own rate per cache type (``host.cpu_kv_bandwidth``). Plans are optimised
for the middle of the context (``depth``, default half of it), and the speed
with an empty and a full context is reported too.

Every GPU holds one contiguous range of layers. Layers that do not fit on any
GPU stay on the CPU as a prefix (layers 0..c-1), the way llama.cpp offloads
the last ``-ngl`` layers. The last GPU in the order also holds the output head.

Two modes
---------
``whole``  every layer (its experts too) goes to a GPU or to the CPU as a whole.
           This is what llama.cpp's ``-ts`` split does.
``moe``    only the dense part of each layer and its KV cache must be on the
           GPU; routed experts fill whatever VRAM is left on that GPU and the
           rest stays in RAM (Strata's idea, phase 1b). Experts left in RAM
           are either computed by the CPU (``host.expert_bandwidth``, like
           llama.cpp ``-ncmoe``) or streamed to the GPU over that card's own
           PCIe link (``Device.pcie_bandwidth``); ``host.expert_path`` picks
           one or lets each stage take the faster. Experts are assumed to be
           used uniformly, so the estimate is pessimistic: a real cache keeps
           the busiest experts on the GPU. When llama.cpp runs the plan
           (``expert_path`` "cpu"), experts move a whole layer at a time, as
           ``-ot`` does, and each layer whose experts stay in RAM costs a
           hand-over to the CPU and back (``host.moe_cpu_layer_overhead``).
           The CPU runs experts more slowly per byte the more of them sit in
           RAM (``host.expert_slowdown_per_gib``). That amount is only known
           once the split is made, so the plan is made again at the rate for
           its own amount until it settles.

Cards on other PCs
------------------
A card on another PC (``Device.rpc``) is reached through llama.cpp's RPC
backend: its stage costs the same as on a local card plus a fixed time per
token for the round trip over the network (``Device.rpc_overhead``). Between
stages only the hidden state of each token crosses the network. The stage that
holds the output head also sends back the logits of every token, 4 bytes for
each vocabulary entry (``devices.logits_seconds``): 5 to 7 ms at 1 Gb/s, so
the head is better kept on a local card when the split leaves the choice.
Experts of a remote stage left in this PC's RAM would cost a round trip per
layer, and they cannot be streamed over this PC's PCIe bus.

Experts left in the model file
------------------------------
With ``host.disk_bandwidth`` set (Fortissimo mode on a PC whose model file is on a fast drive), a
``moe`` plan may leave more experts off the cards than the RAM holds. llama.cpp maps the model
file, so those experts are never read into RAM as a whole: a token brings in the experts it uses,
and the RAM that is free keeps the ones used last. Such a plan pays, for every token, the read of
the experts that were not in RAM any more (``disk_expert_seconds``). It is a plan of its own beside
the ones that fit: it is taken when nothing else holds the model, or instead of a plan that keeps
layers in other PCs' RAM when it is the faster of the two (``DRIVE_TIE``).

Search
------
For each order of the GPUs, a dynamic program over (stage, layer) finds the
split with the least time that fits. Up to 7 GPUs every order is tried.
In ``moe`` mode the RAM limit for experts left off the GPUs is checked after
the split, so a split that is fastest but overfills RAM is dropped rather
than traded for a slower one that fits.
"""

from __future__ import annotations

import dataclasses
import itertools
from dataclasses import dataclass, field

from .devices import DEFAULT_NETWORK_BANDWIDTH, GIB, REMOTE_FREE_MARGIN, Device, Host, is_loopback, logits_seconds
from .model import ModelProfile

MAX_PERMUTED_DEVICES = 7
# Plans within this much of the fastest generation speed count as equal, and
# the one with the faster prompt processing wins.
PROMPT_TIE = 0.03
# KV cache size relative to f16 (llama.cpp -ctk/-ctv). q8_0 stores 32 values
# in 34 bytes and is close to lossless; q4_0 stores them in 18 bytes.
KV_SCALE = {"f16": 1.0, "q8_0": 34 / 64, "q4_0": 18 / 64}
# A quantized KV cache must win by at least this much to be chosen automatically.
KV_GAIN = 0.02
# A model that is wholly on one other PC gets a note when starting it on that PC
# itself would be at least this much faster.
OTHER_PC_GAIN = 0.1
# llama.cpp's prompt compute buffer grows with the context: the attention mask
# (512-token batch x 2 bytes per context token) and, for a quantized cache, one
# layer's K and V converted to f16. On the E5 rig the SUPER ran out of memory at
# ctx 32768 allocating a 316 MiB buffer that the fixed 1 GiB reserve did not cover.
MASK_BYTES_PER_TOKEN = 512 * 2
# Sequences llama-server keeps apart (its slots: 4 unless -np says otherwise). The KV cache is
# shared by them, but a recurrent layer keeps one state of its own for each.
SEQUENCES = 4
# llama.cpp keeps, for a layer with a sliding window of n tokens, room for n tokens of each sequence
# and one batch (llama_kv_cache_iswa), not the whole context.
UBATCH = 512
# Larger prompt chunks (llama.cpp -ub) to try, largest first, when part of the model stays in RAM.
# A prompt chunk copies the CPU's weights to the first GPU once (op offload), whatever its size, so a
# chunk four times as long shares that copy among four times the tokens. On the E5 rig
# (engine/PLAN.md, 2026-11-18): Qwen3.8-27B with 8 CPU layers read a 4096-token prompt at 250
# tokens/s with 512-token chunks and at 497 with 2048; gpt-oss-120b at 49 (experts computed on the
# CPU) and at 117. Generation was the same when the placement was.
LARGER_UBATCHES = (4096, 2048, 1024)
# Generation may get this much slower, by the estimate, for the VRAM the longer chunks take.
# Llama 3.3 70B on the E5 rig with chunks of 1024 (two more layers on the CPU, estimate -3.6%):
# a 4096-token prompt at 52 tokens/s instead of 35.5, generation at 1.28 instead of 1.35. For an
# answer of a few hundred tokens that is no gain, so such a plan keeps 512 unless asked.
CHUNK_GEN_COST = 0.03
# llama.cpp's batch size (-b) to go with a larger chunk.
BATCH_FOR_LARGER_UBATCH = 4096
# For a MoE model with longer chunks: prompts shorter than this many tokens are computed on the CPU
# instead of copying their experts to the GPU (llama.cpp reads GGML_OP_OFFLOAD_MIN_BATCH; its
# default is 32). gpt-oss-120b on the E5 rig, chunks of 1024: a 256-token prompt at 41 tokens/s
# instead of 20, a 4096-token one at 62 instead of 70 (49.5 with chunks of 512 on the CPU).
MOE_OFFLOAD_MIN_BATCH = 600
# Where the copy starts to pay, a prompt's CPU time equals the copy's, so the edge falls with the
# CPU's rate for the model's experts (Plan.expert_rate): Qwen3.8-Flash-Next IQ3_XXS on the E5 rig
# (rate 0.38, edge 230) read 256-token prompts at 33.6 tokens/s copied against 19.9 on the CPU, and
# 64-token ones at 15.5 on the CPU against 12.2 copied (benchmarks/cpu-expert-types.md).
MOE_OFFLOAD_MIN_BATCH_FLOOR = 32


def offload_min_batch(plan: "Plan") -> int:
    """Prompts shorter than this many tokens compute the experts in RAM on the CPU (GGML_OP_OFFLOAD_MIN_BATCH)."""
    return max(MOE_OFFLOAD_MIN_BATCH_FLOOR, round(MOE_OFFLOAD_MIN_BATCH * min(1.0, plan.expert_rate)))
# The chunk a MoE model with experts in RAM gets when none is asked for (if it fits the context and the VRAM).
MOE_AUTO_UBATCH = 4096
# ... and only while the estimate of generation drops by at most this much. gpt-oss-120b on the E5 rig:
# estimate -8%, measured -4%. Qwen3.8-Flash-Next IQ3_XXS there: estimate -11% (7.9 against 8.8 tokens/s),
# measured +26% (8.48 against 6.72), and long prompts 2.9 times as fast (benchmarks/cpu-expert-types.md).
# Qwen3-30B-A3B there would lose about 15% by the estimate (not measured), so it keeps 512.
MOE_CHUNK_GEN_COST = 0.13
# VRAM a GPU's compute buffer takes for each token of a chunk beyond the 512 that the fixed reserve
# covers. Measured on the E5 rig per token: 0.14 MiB (gpt-oss-120b) and 0.34 MiB (Qwen3.8-27B) on a
# card without the head, and on the card with the head the logits (4 bytes for each vocabulary
# entry) plus up to 0.4 MiB. With 0.7 for the first, gpt-oss-120b at 2048 left 1.8 GB of the 2080
# SUPER unused and generation fell from 11.8 to 8.1 tokens/s.
#
# The logits are only needed when every token of the chunk gets an output: llama-bench's prompt test
# does that, llama-server asks for the last token's alone. Under llama-server the compute buffer of
# gpt-oss-120b on the E5 rig was the same on both cards (4096-token chunks: 1182 MiB on the card with
# the head, 1208 MiB on the other; 865 MiB at 2048), so a plan for the server does not set the logits
# aside (``all_logits=False``): with them, chunks of 2048 left 1 GB of the 2080 Ti unused
# (engine/prototype/RESULTS-server-stock.md).
CHUNK_BYTES_PER_TOKEN = 0.4 * 2**20
CHUNK_BYTES_PER_TOKEN_WITH_HEAD = 0.45 * 2**20
# A MoE model's chunk copies each expert tensor kept in RAM to the card in turn, so the buffer is at
# least the largest of them plus a part for each token. gpt-oss-120b (538 MiB a tensor) on the E5 rig:
# 730 MiB at 1024 tokens, 865 at 2048, 1182 at 4096, that is the tensor plus 0.16 MiB a token (0.2
# here, for every token of the chunk). The rate above covers that only from about 3600 tokens on,
# so plans with chunks of 4096 are as they were: with chunks of 1024 the plan set 205 MiB
# aside, filled the card with the display to its cap (other programs held RAM that morning, so more
# experts went to the cards) and llama.cpp could not allocate its buffers there (2026-12-15, the same
# with b12375 and b13263: "failed to allocate compute pp buffers" / cublasCreate failed).
CHUNK_BYTES_PER_TOKEN_WITH_EXPERTS = 0.2 * 2**20
# Logits per token when the vocabulary size is not known.
DEFAULT_LOGITS_BYTES = 0.8 * 2**20


# Experts read from the model file (a plan with ``Plan.disk_bytes``). A token uses ``active`` of the
# experts kept off the cards; used uniformly, the share of them that is not in RAM would be read from
# the drive each time. Real text uses some experts far more often than others, so fewer reads miss:
# DeepSeek V4.1 Flash IQ1_S on a 32 GB PC with an RTX 4090 (95.8 GiB of experts in the file, about
# 18 GiB of RAM for them; benchmarks/fortissimo-one-pc.md) read DISK_REUSE of the uniform amount.
DISK_REUSE = 0.15
# That holds while the RAM keeps the experts used most. With less RAM for them than DISK_HOT_SHARE of
# the experts, those fall out too, and with very little nearly every expert a token uses is read
# again. The same model in larger files on the same PC: UD-IQ2_XXS (136 GiB of experts off the card,
# 18.8 GiB of RAM for them: 14%) read 0.3 to 0.5 GiB a token, about 0.2 of what the token used, and
# gave 2.3 to 2.8 tokens/s; UD-Q8_K_XL (265 GiB, 16 GiB: 6%) read 3.4 GiB, 0.8 of it, and gave 0.4.
# The share read goes from DISK_REUSE of the uniform amount up along the line through those two
# (DISK_COLD at no RAM; never above the uniform amount).
DISK_HOT_SHARE = 0.165
DISK_COLD = 1.26
# Between a plan that reads experts from this PC's drive and one that keeps layers in other PCs' RAM,
# the drive is taken unless the other PCs' RAM is faster by more than this, by the estimate. The model
# then starts in under a minute instead of after sending the other PCs their layers (17 minutes for
# 86 GiB over 1 Gb/s), and needs no other PC; and where both were measured (the same file), the drive
# gave 3.9 tokens/s against 1.9, more than the estimates say (2.4 against 2.1: this PC's CPU is priced
# at the development PC's old Xeon unless a rig file says otherwise).
DRIVE_TIE = 1.2


def disk_expert_seconds(expert_bytes: float, cache_bytes: float, active: float, host: Host) -> float:
    """Time per token to read, from the drive, the experts a token uses that are not in RAM:
    ``expert_bytes`` of experts live in the mapped model file and ``cache_bytes`` of RAM keep the ones
    used last."""
    if expert_bytes <= cache_bytes or host.disk_bandwidth <= 0:
        return 0.0
    cached = max(0.0, cache_bytes) / expert_bytes
    missed = 1.0 - cached
    read = max(missed * DISK_REUSE, min(missed, (1.0 - cached / DISK_HOT_SHARE) * DISK_COLD))
    return active * expert_bytes * read / host.disk_bandwidth


def window_tokens(window: int, context: int, ubatch: int = UBATCH) -> int:
    """Tokens of KV cache a layer holds: the whole context, or less for a sliding window."""
    return context if window <= 0 else min(context, window * SEQUENCES + ubatch)


class PlanError(RuntimeError):
    pass


@dataclass
class Stage:
    device: str
    first_layer: int
    last_layer: int  # inclusive; -1 when the stage holds no layers
    weight_bytes: int  # weights resident on this device
    kv_bytes: int
    head_bytes: int
    capacity_bytes: int
    seconds_per_token: float
    expert_fraction_on_gpu: float = 1.0  # moe mode only
    expert_path: str = ""  # moe mode: "cpu" or "stream" for the experts left in RAM
    ram: bool = False  # not a card: RAM that another PC lends, computed by its CPU (Fortissimo mode)

    @property
    def n_layers(self) -> int:
        return 0 if self.last_layer < self.first_layer else self.last_layer - self.first_layer + 1

    @property
    def used_bytes(self) -> int:
        return self.weight_bytes + self.kv_bytes + self.head_bytes


@dataclass
class Plan:
    model: str
    mode: str
    context: int
    stages: list[Stage]
    cpu_layers: int
    cpu_bytes: int  # weights kept in RAM: embedding table, CPU prefix, uncached experts
    seconds_per_token: float
    notes: list[str] = field(default_factory=list)
    kv_type: str = "f16"
    depth: int = 0  # tokens already in the cache that seconds_per_token is for
    seconds_empty: float = 0.0  # first token after an empty context
    seconds_full: float = 0.0  # last token of a full context
    expert_ram_bytes: int = 0  # routed expert weights kept in RAM (CPU layers and uncached experts)
    ubatch: int = UBATCH  # tokens of a prompt chunk (llama.cpp -ub); see LARGER_UBATCHES
    # How fast the CPU runs this model's experts per byte, as a share of host.expert_bandwidth
    # (ModelProfile.expert_rate_factor): below 1 for the low-bit i-quant types on the E5 rig.
    expert_rate: float = 1.0
    # Experts that neither the cards nor the RAM hold: they stay in the mapped model file and are read
    # from the drive when a token uses them (part of expert_ram_bytes; see ``disk_expert_seconds``),
    # and the time per token those reads take (part of seconds_per_token).
    disk_bytes: int = 0
    disk_seconds: float = 0.0
    # Set when one other PC holds the whole model on its cards alone: that PC's address, its RPC
    # server ("host:port"), the plan that PC would make for itself, and that plan's time per token
    # (same context as seconds_per_token). See ``other_pc_note``.
    other_pc: str = ""
    other_pc_rpc: str = ""
    on_other_pc: "Plan | None" = None
    seconds_on_other_pc: float = 0.0

    @property
    def tokens_per_second(self) -> float:
        return _rate(self.seconds_per_token)

    @property
    def tokens_per_second_on_other_pc(self) -> float:
        return _rate(self.seconds_on_other_pc)

    @property
    def tokens_per_second_empty(self) -> float:
        return _rate(self.seconds_empty)

    @property
    def tokens_per_second_full(self) -> float:
        return _rate(self.seconds_full)


def _rate(seconds: float) -> float:
    return 1.0 / seconds if seconds > 0 else float("inf")


class _Prefix:
    """Prefix sums over the layers so any stage [s, e) is priced in O(1)."""

    def __init__(self, model: ModelProfile, context: int, kv_scale: float = 1.0, ubatch: int = UBATCH,
                 all_logits: bool = False) -> None:
        self.dense = [0]
        self.experts = [0]
        self.kv = [0]
        self.kv_token = [0.0]  # layers that look back at the whole context
        self.windows: dict[int, list[float]] = {}  # the same for each sliding window size
        # Compute buffer that every GPU needs on top of its fixed reserve.
        widest = max((layer.kv_bytes_per_token for layer in model.layers), default=0)
        self.compute = context * (widest + MASK_BYTES_PER_TOKEN)
        # What a chunk longer than 512 tokens adds to it: on every GPU, and on the one with the head.
        extra = max(0, ubatch - UBATCH)
        # ... and at least the largest expert tensor a chunk copies to the card (see the constant)
        copied = int(model.largest_expert_tensor + ubatch * CHUNK_BYTES_PER_TOKEN_WITH_EXPERTS) if extra and model.is_moe else 0
        self.chunk = max(int(extra * CHUNK_BYTES_PER_TOKEN), copied)
        logits = (model.logits_bytes or DEFAULT_LOGITS_BYTES) if all_logits else 0
        self.chunk_with_head = max(int(extra * (CHUNK_BYTES_PER_TOKEN_WITH_HEAD + logits)), copied + int(extra * logits))
        for w in {layer.kv_window for layer in model.layers if layer.kv_window > 0}:
            self.windows[w] = [0.0]
        for layer in model.layers:
            self.dense.append(self.dense[-1] + layer.dense_bytes)
            self.experts.append(self.experts[-1] + layer.expert_bytes)
            # The cache grows with the context (up to its window); a recurrent layer's state does not,
            # and is not quantized.
            self.kv.append(self.kv[-1] + int(layer.kv_bytes_per_token * window_tokens(layer.kv_window, context, ubatch) * kv_scale)
                           + layer.state_bytes * SEQUENCES)
            whole = 0.0 if layer.kv_window > 0 else layer.kv_bytes_per_token * kv_scale
            self.kv_token.append(self.kv_token[-1] + whole)
            for w, sums in self.windows.items():
                sums.append(sums[-1] + (layer.kv_bytes_per_token * kv_scale if layer.kv_window == w else 0.0))

    def span(self, s: int, e: int) -> tuple[int, int, int]:
        return (self.dense[e] - self.dense[s], self.experts[e] - self.experts[s], self.kv[e] - self.kv[s])

    def kv_read(self, s: int, e: int, depth: float) -> float:
        """KV cache bytes that layers [s, e) read for a token with ``depth`` tokens before it."""
        read = (self.kv_token[e] - self.kv_token[s]) * depth
        for w, sums in self.windows.items():
            read += (sums[e] - sums[s]) * min(depth, w)
        return read


def _ram_expert_seconds(active_bytes: float, dev: Device, host: Host) -> tuple[float, str]:
    """Time to run ``active_bytes`` of experts that live in RAM, and the path used."""
    if active_bytes <= 0:
        return 0.0, ""
    cpu = active_bytes / host.expert_bandwidth
    # A card on another PC is not on this PC's PCIe bus: nothing streams to it.
    link = None if dev.is_remote else dev.pcie_bandwidth
    if host.expert_path == "cpu" or link is None:
        if host.expert_path == "stream":
            raise PlanError(f"expert_path is stream but {dev.name} has no pcie_gbs" +
                            (" here (it is on another PC)" if dev.is_remote else ""))
        return cpu, "cpu"
    stream = active_bytes / link
    if host.expert_path == "stream" or stream < cpu:
        return stream, "stream"
    return cpu, "cpu"


def _capacity(dev: Device, host: Host, pre: _Prefix, is_last: bool) -> int:
    """Bytes of weights, KV cache and head that ``dev`` can take."""
    chunk = pre.chunk_with_head if is_last else pre.chunk
    # Not below zero: a card too small for the buffers still counts as a stage without layers.
    return max(0, dev.usable_bytes - pre.compute - chunk) - (host.last_stage_reserve if is_last else 0)


# A stage not priced yet, in the tables of ``_plan_order`` (None there is a stage that does not fit).
_UNPRICED = object()


def _stage_cost(
    model: ModelProfile,
    pre: _Prefix,
    dev: Device,
    host: Host,
    s: int,
    e: int,
    is_last: bool,
    mode: str,
    depth: int = 0,
    moe: bool | None = None,
    active: float | None = None,
) -> tuple[float, int, int, float, str] | None:
    """Price layers [s, e) on ``dev`` for a token with ``depth`` tokens before it.

    Returns (seconds per token, bytes on the GPU, expert bytes left in RAM,
    fraction of experts on the GPU, path for RAM experts), or None when the
    stage does not fit. ``moe`` and ``active`` are ``model.is_moe`` and
    ``model.active_expert_ratio``, which a caller pricing many stages passes once
    (each reads every layer).
    """
    dense, experts, kv = pre.span(s, e)
    head = model.head_bytes if is_last else 0
    cap = _capacity(dev, host, pre, is_last)
    if moe is None:
        moe = model.is_moe
    fixed = (e - s) * (host.moe_layer_overhead if moe else host.layer_overhead)
    fixed += pre.kv_read(s, e, depth) / dev.bandwidth  # attention reads the cache
    if e > s:
        fixed += dev.rpc_overhead  # round trips to the PC the card is in
    if is_last:
        fixed += logits_seconds(dev, model.logits_bytes)  # the head's answer comes back over the network
    if active is None:
        active = model.active_expert_ratio
    if mode == "whole" or dev.ram:
        # (RAM that another PC lends holds whole layers in every mode: that PC's CPU computes them,
        # experts and all, and nothing of them stays on this PC)
        used = dense + experts + kv + head
        if used > cap:
            return None
        # A CPU runs the low-bit expert types more slowly per byte (host.expert_rate), another PC's
        # as much as this one's; a card runs every type at its own rate.
        expert_rate = host.expert_rate if dev.ram else 1.0
        seconds = (dense + head + experts * active / expert_rate) / dev.bandwidth + fixed
        return seconds, dense + experts, 0, 1.0, ""
    # moe: dense part, KV and head must fit; experts fill the rest.
    base = dense + kv + head
    if base > cap:
        return None
    if host.expert_path == "cpu":
        on_gpu, ram_layers = _whole_layer_experts(pre, s, e, cap - base)
    else:
        on_gpu = min(experts, cap - base)
        moe_layers = sum(1 for i in range(s, e) if pre.experts[i + 1] > pre.experts[i])
        ram_layers = (experts - on_gpu) / experts * moe_layers if experts else 0.0
    in_ram = experts - on_gpu
    ram_seconds, path = _ram_expert_seconds(active * in_ram, dev, host)
    if path == "cpu":
        fixed += ram_layers * host.moe_cpu_layer_overhead
        # Experts left in this PC's RAM for a card on another PC: each such
        # layer sends its activations here and back, a round trip of its own.
        fixed += ram_layers * dev.rpc_overhead
    seconds = (dense + head + active * on_gpu) / dev.bandwidth + ram_seconds + fixed
    fraction = on_gpu / experts if experts else 1.0
    return seconds, dense + on_gpu, in_ram, fraction, path


def _whole_layer_experts(pre: _Prefix, s: int, e: int, budget: float) -> tuple[int, int]:
    """Expert bytes that fit on the GPU when they move a layer at a time, and the
    number of layers whose experts stay in RAM.

    llama.cpp pins experts to the CPU per layer (``-ot``), so the last layers of
    the stage keep theirs on the GPU while they fit; ``llamacpp`` makes the same
    choice when it writes the command.
    """
    total = pre.experts[e] - pre.experts[s]
    if total <= budget + 1:
        return total, 0  # every layer's experts fit (none, for a stage without experts)
    on_gpu, ram_layers = 0, 0
    for i in range(e - 1, s - 1, -1):
        size = pre.experts[i + 1] - pre.experts[i]
        if size and size <= budget + 1:
            budget -= size
            on_gpu += size
        elif size:
            ram_layers += 1
    return on_gpu, ram_layers


def _plan_order(
    model: ModelProfile,
    order: list[Device],
    host: Host,
    context: int,
    mode: str,
    kv_type: str = "f16",
    depth: int = 0,
    ubatch: int = UBATCH,
    pre: "_Prefix | None" = None,
    costs: dict | None = None,
    disk: bool = False,
) -> Plan | None:
    """The fastest split of the layers over the CPU and the cards in ``order``.

    ``disk`` (``moe`` mode, llama.cpp): experts that do not fit in RAM either may stay in the mapped
    model file (``Plan.disk_bytes``). Everything else that is off the cards still has to fit in RAM.

    ``pre`` is the model's ``_Prefix`` for this context, cache type and chunk size, and ``costs`` a
    dict kept across the orders of one ``_make_plan`` (the same model, host, mode and depth): the price
    of a stage on a card does not depend on the order, only on whether the card holds the head, so
    each is computed once for all the orders (with four cards, 24 orders priced the same stages).
    """
    n = model.n_layers
    k = len(order)
    if pre is None:
        pre = _Prefix(model, context, KV_SCALE[kv_type], ubatch, all_logits=host.all_logits)
    if costs is None:
        costs = {}
    moe = model.is_moe
    active = model.active_expert_ratio
    cpu_kv = host.kv_bandwidth(kv_type)

    def priced_on(dev: Device, is_last: bool) -> list[list]:
        """The stage prices of ``dev``: table[e][s] for layers [s, e), _UNPRICED until asked for."""
        key = (id(dev), is_last)
        table = costs.get(key)
        if table is None:
            table = costs[key] = [[_UNPRICED] * (e + 1) for e in range(n + 1)]
        return table

    def cpu_seconds(c: int, d: int = depth) -> float:
        dense, experts, _ = pre.span(0, c)
        # Experts on the CPU run at the expert rate, like experts left in RAM.
        weights = dense / host.cpu_bandwidth + experts * active / host.expert_bandwidth
        return weights + pre.kv_read(0, c, d) / cpu_kv

    def cpu_ram(c: int) -> int:
        dense, experts, _ = pre.span(0, c)
        return dense + experts

    # The embedding tables in RAM: without the rows of a lookup table left in the mapped file.
    embed = model.embed_ram_bytes(context, host.ram_bytes)

    inf = float("inf")
    # best[j][i]: least time with layers [0, i) on the CPU and the first j devices.
    best = [[inf] * (n + 1) for _ in range(k + 1)]
    back = [[-1] * (n + 1) for _ in range(k + 1)]
    for c in range(n + 1):
        # (with ``disk``, the experts of the CPU's layers may stay in the file: checked after the split)
        if (pre.dense[c] if disk else cpu_ram(c)) + embed <= host.ram_bytes:
            best[0][c] = cpu_seconds(c) + (host.cpu_overhead if c else 0.0)
    if k == 0:
        if disk:
            return None  # (no card at all: reading experts from the drive is not measured there)
        # No GPU at all (a PC without one, and no other PC's cards): every layer and the head on the CPU.
        head = model.head_bytes
        if best[0][n] == inf or cpu_ram(n) + embed + head > host.ram_bytes:
            return None
        total = cpu_seconds(n) + head / host.cpu_bandwidth
        return Plan(
            model=model.name, mode=mode, context=context, stages=[], cpu_layers=n,
            cpu_bytes=cpu_ram(n) + embed + head, seconds_per_token=total, kv_type=kv_type,
            depth=depth, seconds_empty=cpu_seconds(n, 0) + head / host.cpu_bandwidth,
            seconds_full=cpu_seconds(n, context) + head / host.cpu_bandwidth,
            expert_ram_bytes=pre.span(0, n)[1],
        )
    for j, dev in enumerate(order, start=1):
        is_last = j == k
        # Orders that start with the same cards fill the same first rows (itertools.permutations
        # gives them one after another): take those rows from the first order that filled them.
        row_key = ("rows", tuple(id(d) for d in order[:j]), is_last)
        if row_key in costs:
            best[j], back[j] = costs[row_key]
            continue
        table = priced_on(dev, is_last)
        for i in range(n + 1):
            row = table[i]
            for s in range(i, -1, -1):
                # llama.cpp gives the head to the last card it is told to use, and is not told of a
                # card without layers. So the last card of the order holds the head with a layer of
                # its own, or when no card holds a layer; never alone behind another card's layers,
                # which would count the head's VRAM here and none of it on the card that will hold
                # it (nor the logits coming back, if that card is on another PC). The same split
                # with the empty card earlier is another order, priced as it will run.
                head_only = is_last and s == n
                before = best[0][n] if head_only else best[j - 1][s]
                if before == inf:
                    continue
                priced = row[s]
                if priced is _UNPRICED:
                    priced = row[s] = _stage_cost(model, pre, dev, host, s, i, is_last, mode, depth, moe, active)
                if priced is None:
                    # A smaller s only makes the stage longer, so it will not fit either.
                    break
                t = before + priced[0]
                if t < best[j][i]:
                    best[j][i] = t
                    back[j][i] = s
        costs[row_key] = (best[j], back[j])
    if best[k][n] == inf:
        return None

    bounds = [n]
    i = n
    for j in range(k, 0, -1):
        i = n if back[k][n] == n else back[j][i]  # the head alone on the last card: every layer is on the CPU
        bounds.append(i)
    bounds.reverse()  # bounds[0] = CPU layers, bounds[j] = end of device j
    cpu_layers = bounds[0]

    stages: list[Stage] = []
    ram_bytes = embed + cpu_ram(cpu_layers)
    expert_ram = pre.span(0, cpu_layers)[1]
    total = cpu_seconds(cpu_layers)
    cpu_used = cpu_layers > 0
    for j, dev in enumerate(order, start=1):
        s, e = bounds[j - 1], bounds[j]
        is_last = j == k
        seconds, weights, in_ram, fraction, path = _stage_cost(model, pre, dev, host, s, e, is_last, mode, depth)  # type: ignore[misc]
        ram_bytes += in_ram
        expert_ram += in_ram
        total += seconds
        stages.append(
            Stage(
                device=dev.name,
                first_layer=s,
                last_layer=e - 1,
                weight_bytes=weights,
                kv_bytes=pre.span(s, e)[2],
                head_bytes=model.head_bytes if is_last else 0,
                capacity_bytes=_capacity(dev, host, pre, is_last),
                seconds_per_token=seconds,
                expert_fraction_on_gpu=fraction,
                expert_path=path,
                ram=dev.ram,
            )
        )

    if cpu_used:
        total += host.cpu_overhead

    # Experts left in RAM are only known after the split, so RAM is checked here.
    disk_bytes, disk_seconds = 0, 0.0
    if ram_bytes > host.ram_bytes:
        held = ram_bytes - expert_ram  # what has to be in RAM whole: the tables and the CPU layers' dense part
        if not disk or held > host.ram_bytes:
            return None
        # The experts beyond the RAM stay in the mapped file; the RAM left keeps the ones used last.
        cache = host.ram_bytes - held
        disk_bytes = expert_ram - cache
        disk_seconds = disk_expert_seconds(expert_ram, cache, active, host)
        ram_bytes = host.ram_bytes
        total += disk_seconds

    def total_at(d: int) -> float:
        t = cpu_seconds(cpu_layers, d) + (host.cpu_overhead if cpu_used else 0.0) + disk_seconds
        for j, dev in enumerate(order, start=1):
            t += _stage_cost(model, pre, dev, host, bounds[j - 1], bounds[j], j == k, mode, d)[0]  # type: ignore[index]
        return t

    return Plan(
        model=model.name,
        mode=mode,
        context=context,
        stages=stages,
        cpu_layers=cpu_layers,
        cpu_bytes=ram_bytes,
        seconds_per_token=total,
        kv_type=kv_type,
        depth=depth,
        seconds_empty=total_at(0),
        seconds_full=total_at(context),
        expert_ram_bytes=expert_ram,
        ubatch=ubatch,
        disk_bytes=disk_bytes,
        disk_seconds=disk_seconds,
    )


def streams_cpu_weights(plan: Plan, model: ModelProfile, devices: list[Device] | None = None) -> bool:
    """Whether prompt processing copies the CPU's weights to a GPU.

    llama.cpp's op offload sends the weights of CPU layers to the first GPU
    for every prompt batch, over that GPU's PCIe link. For MoE experts kept on
    the CPU this is slower than computing them there on the E5 rig (phase 1a:
    pp 16 vs 42 tokens/s) with chunks of 512 tokens, so the launcher turns it
    off for MoE models unless the plan uses larger chunks (``Plan.ubatch``). It is
    off too when the first card is on another PC (as on a main PC without a
    GPU), where the weights would cross the network for every batch, and when
    there is no card at all.
    """
    if model.is_moe:
        # With chunks of 512 tokens the CPU is faster for experts; with larger ones the copy wins
        # (LARGER_UBATCHES), also for experts left in RAM by layers that are on a GPU.
        if plan.ubatch <= UBATCH or not (plan.cpu_layers or plan.expert_ram_bytes):
            return False
    elif plan.cpu_layers == 0:
        return False
    first = next((s for s in plan.stages if s.n_layers), None)
    if first is None:
        return False
    if devices is not None:
        dev = next((d for d in devices if d.name == first.device), None)
        if dev is not None and dev.is_remote:
            return False
    return True


def _first_link(plan: Plan, devices: list[Device]) -> float:
    by_name = {d.name: d for d in devices}
    for s in plan.stages:
        if s.n_layers:
            dev = by_name[s.device]
            # A card on another PC would get the CPU's weights over the network.
            return 0.0 if dev.is_remote else dev.pcie_bandwidth or 0.0
    return 0.0


def _load_time(seconds: float) -> str:
    return f"{seconds:.0f} s" if seconds < 90 else f"{seconds / 60:.0f} min"


# How fast a slow link between sites carries weights: about 80 Mb/s. Over Tailscale between two
# homes, 21.6 GiB went at about 46 MB/s; a relayed or busier link can be several times slower.
SLOW_NETWORK_BANDWIDTH = 10e6


def remote_load_seconds(plan: Plan, devices: list[Device]) -> float:
    """Time to allow, on top of the usual load, for sending weights to cards on other PCs.

    Counted as if the link were slow and the other PC kept nothing, so that a
    first load over the internet is not given up while its weights still move.
    """
    by_name = {d.name: d for d in devices}
    sent = sum(s.weight_bytes for s in plan.stages
               if s.n_layers and by_name[s.device].is_remote and not is_loopback(by_name[s.device].rpc or ""))
    return sent / SLOW_NETWORK_BANDWIDTH


def remote_notes(plan: Plan, devices: list[Device]) -> list[str]:
    """What a plan with cards on other PCs sends over the network."""
    by_name = {d.name: d for d in devices}
    notes = []
    for s in plan.stages:
        dev = by_name[s.device]
        if not (dev.is_remote and s.n_layers):
            continue
        if dev.is_far and dev.rpc_cache and dev.rpc_fetch and not is_loopback(dev.rpc or ""):
            # `up` asks such a PC to download its share itself (cli.fetch_on_workers).
            notes.append(f"layers {s.first_layer}-{s.last_layer} run on {dev.name} on another PC ({dev.rpc}); "
                         f"the first time this model loads, that PC needs its {s.weight_bytes / GIB:.1f} GiB of "
                         "weights: it downloads them itself if it can, and this PC sends them if not; "
                         "that PC keeps them, so later loads send only their hashes")
            continue
        where = "through the RPC server on this PC" if is_loopback(dev.rpc or "") else "on another PC"
        when = "the first time this model loads" if dev.rpc_cache else "every time the model loads"
        if dev.ram:
            # (Fortissimo mode: the name already says whose RAM it is)
            note = (f"layers {s.first_layer}-{s.last_layer} are kept in the {dev.name} and computed by that PC's CPU "
                    f"({dev.rpc}); {s.weight_bytes / GIB:.1f} GiB of weights go over the network {when}")
        else:
            note = (f"layers {s.first_layer}-{s.last_layer} run on {dev.name} {where} ({dev.rpc}); "
                    f"{s.weight_bytes / GIB:.1f} GiB of weights go over the network {when}")
        if dev.network_bandwidth:
            rate = dev.network_bandwidth
            note += f" (about {_load_time(s.weight_bytes / rate)} at {rate / 1e9:.2g} GB/s)"
        elif dev.is_far:
            note += " (at the speed of this PC's upload to that site)"
        elif not is_loopback(dev.rpc or ""):
            note += f" (about {_load_time(s.weight_bytes / DEFAULT_NETWORK_BANDWIDTH)} over 1 Gb/s Ethernet)"
        if dev.rpc_cache:
            note += "; that PC keeps them, so later loads send only their hashes"
        notes.append(note)
    return notes


def lent_ram_note(plan: Plan, devices: list[Device]) -> str:
    """What a Fortissimo plan keeps in other PCs' RAM, and how long sending the model's share to the
    other PCs takes before it answers (cards and RAM alike; a PC that keeps the weights is not counted)."""
    by_name = {d.name: d for d in devices}
    used = [(s, by_name[s.device]) for s in plan.stages if s.n_layers and by_name[s.device].is_remote]
    in_ram = [(s, d) for s, d in used if d.ram]
    if not in_ram:
        return ("Fortissimo mode: this model fits on the GPUs and in this PC's RAM, so no other PC's RAM is used; "
                "it runs as it would without the mode")
    seconds = sum(s.weight_bytes / (d.network_bandwidth or DEFAULT_NETWORK_BANDWIDTH) for s, d in used
                  if not d.rpc_cache and not is_loopback(d.rpc or ""))
    whose = f"the RAM of {len(in_ram)} other PCs and computed by their CPUs" if len(in_ram) > 1 else \
        "the RAM of another PC and computed by its CPU"
    kept = f"Fortissimo mode: {sum(s.weight_bytes for s, _ in in_ram) / GIB:.1f} GiB of the model are kept in {whose}"
    slow = "generating is slow: every token waits for each of them"
    if not seconds:
        # Their workers keep what they are sent (worker --cache --lend-ram): only the first load sends it.
        first = sum(s.weight_bytes / (d.network_bandwidth or DEFAULT_NETWORK_BANDWIDTH) for s, d in used
                    if not is_loopback(d.rpc or ""))
        return (f"{kept}; the first start sends the other PCs their layers, about {_load_time(first)} over "
                "1 Gb/s Ethernet (longer between sites), and they keep them on their disks, so later starts "
                f"send only hashes; {slow}")
    return (f"{kept}; every start sends the other PCs their layers first, about {_load_time(seconds)} over "
            f"1 Gb/s Ethernet (longer between sites), and {slow}")


def fortissimo_note(plan: Plan, devices: list[Device], without_disk: "Plan | None" = None) -> str:
    """What a Fortissimo plan does with the part of the model that this PC's cards and RAM do not hold.

    ``without_disk`` is the plan made without leaving experts in the model file (None: there is none),
    for a plan that does: it tells what the other PCs' RAM would have given.
    """
    if not plan.disk_bytes:
        return lent_ram_note(plan, devices)
    text = (f"Fortissimo mode: {plan.disk_bytes / GIB:.1f} GiB of the model's experts stay in its file on this "
            "PC's drive and are read as tokens use them")
    if any(d.ram for d in devices):
        if without_disk is not None:
            text += (f"; by the estimate that is faster than keeping layers in other PCs' RAM "
                     f"({plan.tokens_per_second:.1f} against {without_disk.tokens_per_second:.1f} tokens/s), so "
                     "their RAM is not used")
        else:
            text += "; with the other PCs' RAM instead, the model does not fit"
    return text


def waiting_note(plan: Plan, devices: list[Device]) -> str | None:
    """A warning for a plan whose layers are split between this PC's cards and another PC's.

    While the other PC computes its layers, this PC's cards have nothing to
    do, every token. Measured between two sites (benchmarks/phase2c-three-cards.md,
    RTX 2080 Ti and 2080 SUPER, Windows, default power settings): about 3 s into
    a request the driver takes that for light load and lowers their clocks, and
    their share of each token takes about twice as long. The estimate does not
    include that.
    """
    by_name = {d.name: d for d in devices}
    used = [by_name[s.device] for s in plan.stages if s.n_layers]
    far = any(d.is_remote and not is_loopback(d.rpc or "") for d in used)
    if far and any(not d.is_remote for d in used):
        return ("this PC's GPUs wait while the other PC computes its layers; if their driver lowers their clocks "
                "meanwhile (seen on Windows with the default power settings), generation runs 20-30% below this "
                "estimate")
    return None


def plan_on_other_pc(model: ModelProfile, devices: list[Device], host: Host, context: int,
                     kv_type: str = "auto", depth: int | None = None) -> tuple[str, Plan] | None:
    """The fastest plan on the cards of one other PC alone, as that PC would make it for itself.

    Returns the PC's RPC server ("host:port") and the plan, or None when no
    other PC holds the whole model on its cards. A PC whose worker tells its RAM
    (``Device.pc_ram_bytes``) may also keep MoE experts in that RAM and run them on
    its CPU, as llama.cpp does there (``serving``); its CPU is not known here, so
    this PC's CPU rates stand in for it. Layers on that PC's CPU never count.
    """
    best: tuple[str, Plan] | None = None
    for rpc in dict.fromkeys(d.rpc for d in devices if d.rpc and not d.ram and not is_loopback(d.rpc)):
        own = other_pc_cards(devices, rpc)
        ram = own[0].pc_ram_bytes if own else None
        there_host = host if ram is None else dataclasses.replace(
            host, ram_bytes=ram, threads=own[0].pc_threads or host.threads, package_cores=None, expert_path="cpu")
        try:
            there = _plan_here(model, own, there_host, context, "whole" if ram is None else "auto", kv_type, depth)
        except PlanError:
            continue
        if there.cpu_layers or (there.expert_ram_bytes and ram is None):
            continue
        if best is None or there.seconds_per_token < best[1].seconds_per_token:
            best = (rpc, there)
    return best


def other_pc_cards(devices: list[Device], rpc: str, keep_margin: bool = False) -> list[Device]:
    """The cards of the other PC behind ``rpc`` as that PC sees them: its own, with no network between.

    The extra room kept free on a card of another PC (``REMOTE_FREE_MARGIN``) is for this PC's RPC
    plan, which cannot see that PC's desktop; started there, the model is planned by that PC on its
    own cards with the usual margin. A laptop's 4 GB card that ran all 40 layers of Qwen3.6-35B-A3B
    itself was otherwise planned with 8 layers on its CPU and left out of the team (2026-12-03).
    ``keep_margin`` keeps it, for a choice this PC makes for that PC, such as the context it asks for.
    """
    drop = 0 if keep_margin or is_loopback(rpc) else REMOTE_FREE_MARGIN
    return [dataclasses.replace(d, rpc=None, rpc_overhead=0.0, network_bandwidth=None, rpc_cache=False,
                                rpc_fetch=False, rpc_rtt=None, reserve_bytes=max(0, d.reserve_bytes - drop))
            for d in devices if d.rpc == rpc and not d.ram]


def faster_on_other_pc(plan: Plan) -> bool:
    """Whether the model would run faster by ``OTHER_PC_GAIN`` started on the other PC that holds all of it."""
    return plan.on_other_pc is not None and plan.seconds_per_token >= plan.seconds_on_other_pc * (1 + OTHER_PC_GAIN)


def other_pc_note(plan: Plan, model: ModelProfile, devices: list[Device], host: Host,
                  kv_type: str = "auto") -> str | None:
    """A hint for a model that one other PC holds on its cards alone.

    Started on this PC, every stage on that PC's cards waits for the network
    with each token, and so does the head's answer coming back
    (``Device.rpc_overhead``, ``devices.logits_seconds``). Started on that PC
    itself, the model runs without them. The plan records what that PC would
    do alone (``Plan.on_other_pc``, ``Plan.seconds_on_other_pc``); the note is
    given when that is at least ``OTHER_PC_GAIN`` faster than this plan.

    Measured between two sites (benchmarks/phase2c-three-cards.md): Qwen3-32B on
    an RTX 4090 ran at 25.2-25.95 tokens/s started on the main PC and at 41.4-41.5
    started on the 4090's PC, 14.4-15.6 ms per token apart; the two costs above
    come to 14.7 ms there.
    """
    found = plan_on_other_pc(model, devices, host, plan.context, kv_type, plan.depth)
    if found is None:
        return None
    plan.other_pc_rpc, plan.on_other_pc = found
    plan.other_pc = plan.other_pc_rpc.rsplit(":", 1)[0]
    plan.seconds_on_other_pc = plan.on_other_pc.seconds_per_token
    if not faster_on_other_pc(plan):
        return None
    return (f"the other PC ({plan.other_pc}) holds this model on its cards alone: started on that PC itself, it would "
            f"run at about {plan.tokens_per_second_on_other_pc:.0f} tokens/s instead of {plan.tokens_per_second:.0f} "
            "(started here, each token waits for the network)")


def serving_pc(plan: Plan, devices: list[Device]) -> tuple[str, int] | None:
    """Where ``up`` starts a plan's model instead of on this PC: the address and RPC port of the
    other PC that holds all of it on its cards, runs models itself when asked (``worker --serve``),
    and is faster that way by ``OTHER_PC_GAIN``. None when the model is to start on this PC."""
    if not faster_on_other_pc(plan):
        return None
    if not all(d.rpc_serve for d in devices if d.rpc == plan.other_pc_rpc):
        return None
    host, _, port = plan.other_pc_rpc.rpartition(":")
    return host, int(port)


def _kv_saving_moves_a_layer(plan: Plan, model: ModelProfile) -> bool:
    """Whether a q8_0 cache frees at least one average layer's weights on the GPUs."""
    saved = sum(s.kv_bytes for s in plan.stages) * (1 - KV_SCALE["q8_0"])
    layer = sum(l.dense_bytes + l.expert_bytes for l in model.layers) / max(1, model.n_layers)
    return saved >= layer


def _orders(devices: list[Device]) -> list[list[Device]]:
    if len(devices) <= MAX_PERMUTED_DEVICES:
        return [list(p) for p in itertools.permutations(devices)]
    # Too many to try them all: slowest first, fastest last (it holds the head).
    return [sorted(devices, key=lambda d: (d.bandwidth, d.vram_bytes))]


# `up` with no --ctx: the longest of these contexts that costs no speed (``auto_context``).
AUTO_CONTEXT_BASE = 8192
AUTO_CONTEXTS = (16384, 32768, 65536, 131072, 262144)
AUTO_CONTEXT_UNKNOWN_MAX = 32768  # the cap for a model whose file does not say how long it was trained for
AUTO_CONTEXT_SLOWER = 1.03  # "no speed": at most 3 % slower per token at the same depth


def auto_context(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    kv_type: str = "auto",
    chunk: int | str = "auto",
    base: int = AUTO_CONTEXT_BASE,
    mode: str = "auto",
    cards_only: bool = False,
) -> Plan:
    """The plan with the longest context that is about as fast as ``base`` tokens of context.

    ``cards_only`` (with ``mode`` "whole": a model that another PC runs on its cards alone, which that
    PC refuses once a layer would be on its CPU): the context also stops growing where it would.

    A longer context only takes memory: its KV cache. That memory is taken from the cards first, and
    once they are full the plan moves layers (or a MoE model's experts) to the CPU, which slows every
    token. So the context grows (``AUTO_CONTEXTS``, up to the model's own ``max_context``) while the
    time per token at the same depth stays within ``AUTO_CONTEXT_SLOWER`` of ``base``'s, with the same
    KV cache type and prompt chunks. The plan returned is estimated at the depth of ``base``'s plan,
    so its speed reads like the one at ``base``. On the development PC's two 2080 SUPER, estimated:
    gpt-oss-120b 32768 (3 % slower), gpt-oss-20b 32768, Qwen3-32B 8192 (16384 would put two more
    layers on the CPU: 8 % slower).
    """
    cap = model.max_context or AUTO_CONTEXT_UNKNOWN_MAX
    base = min(base, cap) if model.max_context else base
    first = make_plan(model, devices, host, context=base, mode=mode, kv_type=kv_type, chunk=chunk)
    best = first
    for context in AUTO_CONTEXTS:
        if context <= base or context > cap:
            continue
        try:
            plan = make_plan(model, devices, host, context=context, mode=mode, kv_type=kv_type, depth=first.depth,
                             chunk=chunk)
        except PlanError:
            break
        if cards_only and (plan.cpu_layers or plan.expert_ram_bytes):
            break
        # the same cache type (a smaller one would trade answers for length) and prompt chunks,
        # and generation as fast within AUTO_CONTEXT_SLOWER
        if (plan.kv_type != first.kv_type or plan.mode != first.mode or plan.ubatch < first.ubatch
                or plan.seconds_per_token > first.seconds_per_token * AUTO_CONTEXT_SLOWER):
            break
        best = plan
    return best


def make_plan(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    context: int = 8192,
    mode: str = "auto",
    kv_type: str = "auto",
    depth: int | None = None,
    chunk: int | str = "auto",
) -> Plan:
    """Find the fastest placement that fits (see ``_plan_here``), and say so when one other PC
    would run the model faster on its cards alone (``other_pc_note``)."""
    plan = _plan_here(model, devices, host, context, mode, kv_type, depth, chunk)
    note = other_pc_note(plan, model, devices, host, kv_type)
    if note:
        plan.notes.append(note)
    return plan


def _plan_here(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    context: int = 8192,
    mode: str = "auto",
    kv_type: str = "auto",
    depth: int | None = None,
    chunk: int | str = "auto",
) -> Plan:
    """Find the fastest placement that fits.

    The time per token is minimised for a token with ``depth`` tokens of
    context before it, by default half the context.

    ``mode="auto"`` uses ``whole`` for dense models and for MoE models that fit
    whole, and ``moe`` otherwise. ``kv_type="auto"`` keeps the KV cache in f16
    unless a q8_0 cache lets more layers onto the GPUs and is clearly faster
    (on the E5 rig, Qwen3-32B at 8192 tokens of context).

    ``chunk="auto"`` reads prompts in chunks of 512 tokens, or in longer ones
    (``LARGER_UBATCHES``) when a dense model has layers on the CPU and the VRAM
    the longer chunks take costs generation at most ``CHUNK_GEN_COST``. A MoE
    model with experts in RAM gets chunks of ``MOE_AUTO_UBATCH`` when they fit.
    A number asks for that size.
    """
    if kv_type == "auto":
        plain = None
        try:
            plain = _plan_here(model, devices, host, context, mode, "f16", depth, chunk)
        except PlanError:
            pass
        if plain is not None and plain.cpu_layers == 0 and not (plain.mode == "moe" and model.is_moe):
            return plain
        if plain is not None and not _kv_saving_moves_a_layer(plain, model):
            # A smaller cache would only squeeze in a layer at the very edge of
            # the VRAM estimate (Qwen3-32B at ctx 640), so keep f16.
            return plain
        try:
            small = _plan_here(model, devices, host, context, mode, "q8_0", depth, chunk)
        except PlanError:
            if plain is None:
                raise
            return plain
        if plain is None or small.seconds_per_token < plain.seconds_per_token * (1 - KV_GAIN):
            small.notes.append("KV cache in q8_0 (half the VRAM of f16, close to lossless) to keep more layers on the GPUs")
            return small
        return plain
    plan = _plan_chunk(model, devices, host, context, mode, kv_type, depth, UBATCH)
    if not wants_larger_chunks(plan, devices):
        if chunk not in ("auto", UBATCH, str(UBATCH)):
            plan.notes.append(f"prompt chunks stay at {UBATCH} tokens: longer ones only help when weights stay in "
                              "RAM and every card is in this PC")
        return plan
    # Part of the model stays in RAM: longer prompt chunks read prompts faster but take VRAM, so
    # use the longest that costs generation little.
    asked = chunk != "auto"
    # Experts in RAM: only the longest chunk is tried by itself. gpt-oss-120b on the E5 rig
    # (engine/prototype/RESULTS-server-stock.md, result 5): with chunks of 4096 an 8000-token prompt
    # answers after 41 s instead of 166 s, a 190-token follow-up after 5.2 s instead of 4.4 s
    # (``llamacpp`` keeps short prompts on the CPU), generation at 10.5 tokens/s instead of 11.0.
    # With chunks of 2048 the placement generated at 9.5, so the sizes in between come only after the
    # longest: when its compute buffers leave more experts than RAM can hold. On the E5 with two 2080
    # SUPERs and 51.7 GiB of RAM free, falling back to 512 there read a 4000-token prompt in 88 s
    # instead of 30 s (2026-11-27); chunks of 2048 fit with 1.2 GiB more in RAM.
    moe_auto = model.is_moe and not asked
    sizes = [int(chunk)] if asked else [MOE_AUTO_UBATCH, *(u for u in LARGER_UBATCHES if u < MOE_AUTO_UBATCH)] \
        if moe_auto else list(LARGER_UBATCHES)
    for ubatch in sizes:
        if ubatch <= UBATCH or ubatch * 2 > context:
            if moe_auto:
                break  # the context leaves no room for the longest chunk: keep 512
            continue  # a chunk is at most the context; leave room for the answer
        try:
            larger = _plan_chunk(model, devices, host, context, mode, kv_type, depth, ubatch)
        except PlanError:
            continue  # does not fit: a shorter chunk takes less VRAM
        if not streams_cpu_weights(larger, model, devices):
            continue
        cost = MOE_CHUNK_GEN_COST if moe_auto else CHUNK_GEN_COST
        if asked or larger.seconds_per_token <= plan.seconds_per_token * (1 + cost):
            larger.notes.append(
                f"prompts are read in chunks of {ubatch} tokens instead of {UBATCH}: each chunk copies the "
                "weights kept in RAM to the first GPU once, so long prompts are read faster (short ones a "
                "little slower); the longer chunks take some VRAM")
            return larger
        if moe_auto:
            break  # the longest chunk fits but costs too much: shorter ones only stand in when it does not fit
    return plan


def wants_larger_chunks(plan: Plan, devices: list[Device]) -> bool:
    """Whether a plan could read prompts faster in longer chunks (``LARGER_UBATCHES``).

    Only when weights stay in RAM (CPU layers, or experts of layers on a GPU)
    and every card is in this PC: with a card on another PC it has not been
    measured.
    """
    if not (plan.cpu_layers or plan.expert_ram_bytes):
        return False
    if plan.disk_bytes:
        # A longer chunk copies the experts kept off the cards to the first GPU once: with part of
        # them only in the file, every chunk would read that part from the drive again.
        return False
    by_name = {d.name: d for d in devices}
    used = [by_name[s.device] for s in plan.stages if s.n_layers]
    return bool(used) and not any(d.is_remote for d in used)


def _plan_chunk(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    context: int,
    mode: str,
    kv_type: str,
    depth: int | None,
    ubatch: int,
) -> Plan:
    """The fastest placement that fits for one KV cache type and one prompt chunk size."""
    rate = model.expert_rate_factor(host.expert_type_rates)
    if rate != 1.0:
        # The CPU computes this model's expert types more slowly per byte (Host.expert_type_rates).
        host = dataclasses.replace(host, expert_bandwidth=host.expert_bandwidth * rate, expert_type_rates={},
                                   expert_rate=rate)
    plan = _plan_chunk_at(model, devices, host, context, mode, kv_type, depth, ubatch)
    plan.expert_rate = rate
    return plan


def _plan_chunk_at(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    context: int,
    mode: str,
    kv_type: str,
    depth: int | None,
    ubatch: int,
) -> Plan:
    plan = _make_plan(model, devices, host, context, mode, kv_type, depth, ubatch)
    if not host.expert_slowdown_per_gib:
        return plan
    # The CPU's rate for experts depends on how many of them the plan leaves in
    # RAM, so plan again at the rate for that amount until it stops changing.
    # (experts left in the file on the drive are not in RAM: only the ones that are count)
    tried: set[int] = set()
    while _experts_in_ram(plan) and _experts_in_ram(plan) not in tried and len(tried) < 4:
        tried.add(_experts_in_ram(plan))
        plan = _make_plan(model, devices, slowed_host(host, _experts_in_ram(plan)), context, mode, kv_type, depth, ubatch)
    return plan


def _experts_in_ram(plan: Plan) -> int:
    return plan.expert_ram_bytes - plan.disk_bytes


def slowed_host(host: Host, expert_ram_bytes: int) -> Host:
    """``host`` with the CPU's expert rate for ``expert_ram_bytes`` of experts in RAM."""
    rate = host.expert_bandwidth / (1 + host.expert_slowdown_per_gib * expert_ram_bytes / GIB)
    return dataclasses.replace(host, expert_bandwidth=rate, expert_slowdown_per_gib=0.0)


def _make_plan(
    model: ModelProfile,
    devices: list[Device],
    host: Host,
    context: int,
    mode: str,
    kv_type: str,
    depth: int | None,
    ubatch: int = UBATCH,
) -> Plan:
    """The fastest placement that fits, for one KV cache type and the host as given."""
    if kv_type not in KV_SCALE:
        raise PlanError(f"unknown KV cache type {kv_type!r}; use auto, {', '.join(KV_SCALE)}")
    if mode not in ("auto", "whole", "moe"):
        raise PlanError(f"unknown mode {mode!r}")
    modes = [mode] if mode != "auto" else (["whole", "moe"] if model.is_moe else ["whole"])
    if depth is None:
        depth = context // 2
    depth = max(0, min(depth, context))

    plans: list[Plan] = []
    drives: list[Plan] = []  # plans that leave experts in the model file on the drive
    pre = _Prefix(model, context, KV_SCALE[kv_type], ubatch, all_logits=host.all_logits)
    for m in modes:
        costs: dict = {}  # the stage prices of each card, shared by the orders (see _plan_order)
        for order in _orders(devices):
            plan = _plan_order(model, order, host, context, m, kv_type, depth, ubatch, pre, costs)
            if plan is not None:
                plans.append(plan)
    if host.disk_bandwidth > 0 and model.is_moe and mode in ("auto", "moe") and host.expert_path == "cpu":
        # Experts that neither the cards nor this PC's RAM hold, read from the model file on the drive
        # (see the module's text): planned on the cards alone, without the RAM that other PCs lend,
        # and compared with the plans above by its speed.
        cards = [d for d in devices if not d.ram]
        costs = {}
        for order in _orders(cards):
            plan = _plan_order(model, order, host, context, "moe", kv_type, depth, ubatch, pre, costs, disk=True)
            if plan is not None and plan.disk_bytes:
                drives.append(plan)
    best: Plan | None = None
    if plans:
        # Prefer plans with no layers on a CPU (this PC's, or another PC's that lends its RAM), then the
        # fastest one.
        best = min(plans, key=lambda p: (p.cpu_layers > 0 or any(s.n_layers and s.ram for s in p.stages),
                                         p.seconds_per_token))
    if drives:
        # ... and a plan that reads experts from the drive only when the model does not fit on the cards
        # and in this PC's RAM without it: instead of other PCs' RAM when it is the faster (see
        # DRIVE_TIE), or when nothing else holds the model.
        drive = min(drives, key=lambda p: p.seconds_per_token)
        lent = best is not None and any(s.n_layers and s.ram for s in best.stages)
        if best is None or (lent and drive.seconds_per_token <= best.seconds_per_token * DRIVE_TIE):
            best = drive
    if best is not None:
        if streams_cpu_weights(best, model, devices):
            # Prompt batches stream the CPU's weights over the first GPU's link,
            # so among plans about as fast, take the one with the fastest link first
            # (phase 1a: Qwen3-32B pp 199 -> 278 tokens/s, tg 7.62 -> 7.54).
            # (among plans of the same kind: a plan that reads experts from the drive is compared with the
            # other drive plans. With `plans` alone the list was empty when only drive plans held the model,
            # and `state --fortissimo` and `up --mode fortissimo` ended with an error, 2026-12-09.)
            close = [
                p for p in (drives if best.disk_bytes else plans)
                if (p.cpu_layers > 0 or p.expert_ram_bytes) and p.seconds_per_token <= best.seconds_per_token * (1 + PROMPT_TIE)
            ]
            fastest_link = max(close, key=lambda p: (_first_link(p, devices), -p.seconds_per_token), default=best)
            if _first_link(fastest_link, devices) > _first_link(best, devices):
                fastest_link.notes.append(
                    "the GPU with the fastest PCIe link goes first: prompt batches copy the CPU's "
                    "weights over it (slightly slower generation, much faster prompts)"
                )
                best = fastest_link
    if best is None:
        # A card with too little free VRAM for any part of the model (another program holds most of it,
        # or the output head alone is larger) makes every order fail, though the model may fit without
        # that card: the laptop with an RTX 3050 4GB and 51 GiB of free RAM (Qwen4-35B-A3B Q4_K_M,
        # 30.6 GiB, 2026-12-08). Plan again without the card with the least room, one card at a time.
        cards = [d for d in devices if not d.ram]
        if cards:
            left_out = min(cards, key=lambda d: (d.usable_bytes, d.bandwidth))
            try:
                plan = _make_plan(model, [d for d in devices if d is not left_out], host, context, mode,
                                  kv_type, depth, ubatch)
            except PlanError:
                pass
            else:
                plan.notes.append(
                    f"{left_out.name} is not used: its {left_out.usable_bytes / GIB:.1f} GiB of free VRAM "
                    "holds no part of this model (close programs that use the card to have it join)")
                return plan
        total = sum(d.usable_bytes for d in devices) + host.ram_bytes
        raise PlanError(
            f"{model.name} does not fit: it needs about {model.total_weight_bytes / 1024**3:.1f} GiB of weights "
            f"plus KV cache, and the GPUs and RAM offer {total / 1024**3:.1f} GiB"
        )
    if not devices:
        best.notes.append("no GPU: the whole model runs on this PC's CPU")
    elif best.cpu_layers:
        best.notes.append(
            f"{best.cpu_layers} layers stay on the CPU; they will dominate the time per token"
        )
    if best.disk_bytes:
        best.notes.append(
            f"{best.disk_bytes / GIB:.1f} GiB of experts fit neither on the GPUs nor in this PC's RAM: they stay in "
            "the model file and are read from the drive when a token uses them (the file is memory-mapped), "
            f"about {best.disk_seconds * 1000:.0f} ms of each token")
    elif best.mode == "moe":
        best.notes.append(
            "expert caching assumes uniform expert use, so the speed estimate is pessimistic"
        )
    best.notes.extend(remote_notes(best, devices))
    note = waiting_note(best, devices)
    if note:
        best.notes.append(note)
    best.notes.extend(model.notes)
    return best
