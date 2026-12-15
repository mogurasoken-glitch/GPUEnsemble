"""GPU and host descriptions for the planner."""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field, replace
from typing import Callable

GIB = 1024**3

from . import gpu_table, llamabin
from .gpu_table import GPU_EFFICIENCY  # noqa: F401  (kept importable from here)

@dataclass
class Device:
    name: str
    vram_bytes: int  # memory the engine may use, after other programs and the display
    bandwidth: float  # bytes per second the card reads its own VRAM at
    reserve_bytes: int = 1 * GIB  # compute buffers, CUDA context, fragmentation
    pcie_bandwidth: float | None = None  # host->device bytes/s over this card's own PCIe link
    llama_device: str | None = None  # llama.cpp device name on its own PC, e.g. "CUDA0" or "Vulkan1"
    # A card on another PC: "host:port" of the ggml-rpc-server that serves it.
    # llama.cpp then names it RPC0, RPC1, ... (see llamacpp.rpc_device_names).
    rpc: str | None = None
    # Time each token spends waiting for that server, once per stage (inputs set and the graph
    # started without waiting, then one read of the result): 0.8 ms over loopback on the E5 rig.
    rpc_overhead: float = 0.0
    # Bytes/s the weights are uploaded to that server at when the model loads.
    network_bandwidth: float | None = None
    # The server keeps the weights it receives (worker --cache): later loads send only their hashes.
    rpc_cache: bool = False
    # That PC can download its share of the weights itself when asked (see ``fetch``).
    rpc_fetch: bool = False
    # Where to ask that PC to download (``fetch``), when not at ``rpc``: the lent RAM's server listens on
    # a port of its own, but the worker answers such requests beside its cards' server (Fortissimo mode).
    rpc_fetch_at: str | None = None
    # That PC runs a whole model itself when asked, if the model fits on its cards alone (see ``serving``).
    rpc_serve: bool = False
    # Seconds for a question and its answer to that PC, when measured.
    rpc_rtt: float | None = None
    # RAM that PC may fill with MoE experts of a model it runs itself, and its CPU threads, as its
    # worker tells them (None: an older worker, which runs only models that fit on its cards).
    pc_ram_bytes: int | None = None
    pc_threads: int | None = None
    # Catalog ids of the models that PC has downloaded, as its worker tells them (None: not told).
    pc_models: tuple[str, ...] | None = None
    # This card's place among the cards that server serves, and how many it serves (``load_gpus``):
    # llama.cpp names a server's cards by them, also when the user leaves some out (``leave_out``).
    rpc_slot: int | None = None
    rpc_cards: int | None = None
    # Not a card: the RAM another PC lends, computed by that PC's CPU (Fortissimo mode; see ``lent_ram``).
    # ``vram_bytes`` is then the RAM lent and ``bandwidth`` the rate that CPU runs weights at.
    ram: bool = False

    @property
    def usable_bytes(self) -> int:
        return max(0, self.vram_bytes - self.reserve_bytes)

    @property
    def is_remote(self) -> bool:
        return self.rpc is not None

    @property
    def is_far(self) -> bool:
        """At another site: a question and its answer were measured to take ``FAR_RTT`` or longer."""
        return self.rpc_rtt is not None and self.rpc_rtt >= FAR_RTT


@dataclass
class Host:
    ram_bytes: int  # RAM the engine may use for weights kept off the GPUs
    cpu_bandwidth: float  # bytes/s for layers computed on the CPU
    expert_bandwidth: float  # bytes/s for MoE experts computed on the CPU, with few of them in RAM
    # How experts that do not fit in VRAM are run: "cpu" computes them where
    # they are (llama.cpp -ncmoe); "stream" copies the active ones to the GPU
    # over PCIe each token; "auto" picks the faster per stage.
    expert_path: str = "auto"
    # The program asks for the logits of every token of a prompt chunk (llama-bench's prompt test),
    # not only the last one's (llama-server): the card with the head then needs room for them.
    all_logits: bool = False
    # Fixed cost per token when the first layers run on the CPU (graph split,
    # sync, thread wake-up). Fitted on the E5 rig with Qwen3-32B: 10 ms.
    cpu_overhead: float = 0.0
    # Fixed GPU time per layer (kernel launches, routing). MoE layers cost
    # more: gpt-oss-20b runs at about half its bandwidth bound without it.
    layer_overhead: float = 0.0
    # Extra VRAM the last GPU needs for the output head's compute buffer.
    last_stage_reserve: int = 0
    # CPU threads for llama.cpp (-t). None leaves llama.cpp's default, which on
    # the E5 rig is 16 of 32 and halves the speed of CPU experts.
    threads: int | None = None
    # Cores of one processor package (None: unknown); the own engine generates with that many threads.
    package_cores: int | None = None
    moe_layer_overhead: float = 0.0
    # Extra time per MoE layer whose experts run on the CPU while the rest of
    # the layer runs on a GPU: the hand-over to the CPU and back, every token.
    # Measured with the weights read into RAM, it is too small to see on the
    # E5 rig (0), so the rig file leaves it out.
    moe_cpu_layer_overhead: float = 0.0
    # How much slower the CPU runs experts per GiB of experts kept in RAM:
    # the rate is expert_bandwidth / (1 + this * GiB). On the E5 rig the same
    # expert work per layer took about 3.1 ms with 4.7 GiB of experts in RAM,
    # 4.1 ms with 9.5 GiB and 5.1 ms with 43 GiB (gpt-oss-20b and -120b, read
    # into RAM, 32 threads); fitted: 0.016.
    expert_slowdown_per_gib: float = 0.0
    # Bytes/s at which the CPU runs attention over the KV cache of its layers,
    # per cache type. Much lower than cpu_bandwidth on CPUs without F16C/AVX2.
    # A missing type falls back to cpu_bandwidth.
    cpu_kv_bandwidth: dict[str, float] = field(default_factory=dict)
    # How fast the CPU runs experts of a weight type per byte, as a share of expert_bandwidth (which
    # is for MXFP4 and the usual 4-bit types). A type not listed runs at 1. See SLOW_EXPERT_TYPES.
    expert_type_rates: dict[str, float] = field(default_factory=dict)
    # Bytes/s at which the drive with the model file reads experts that are in neither a card nor the
    # RAM (``diskprobe.read_rate``). 0: not known or not wanted, and every expert has to fit in RAM.
    # Set by Fortissimo mode; see plan's "Experts left in the model file".
    disk_bandwidth: float = 0.0
    # Set by the plan for the model it places: the share of expert_bandwidth already taken for the
    # model's expert types (``ModelProfile.expert_rate_factor``), so that another PC's CPU, which
    # computes the layers kept in the RAM it lends, is slowed by the same share.
    expert_rate: float = 1.0

    def kv_bandwidth(self, kv_type: str) -> float:
        return self.cpu_kv_bandwidth.get(kv_type, self.cpu_bandwidth)


# The E5 rig's CPU (AVX, no AVX2) runs the low-bit i-quant types and Q2_0 at about a third of its
# rate for MXFP4 per byte: their codebook lookups cost more than reading the bytes. Measured on
# 2026-11-25 (benchmarks/cpu-expert-types.md): llama.cpp's CPU matrix x vector at 25 GB/s for
# IQ3_XXS and 18 for IQ2_S against 63 for IQ4_NL; and Qwen3.8-Flash-Next IQ3_XXS (experts of seven
# types, 80% of them in the types below) generating at 8.98 tokens/s where the MXFP4 rate gave 16.4.
# 0.33 is the share that fits that measurement; it lies between the two types measured alone.
SLOW_EXPERT_TYPES = {t: 0.33 for t in ("IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "Q2_0")}


def effective_bandwidth(name: str, vram_gb: float | None = None) -> float | None:
    """Bytes/s the planner counts on for a card (see gpu_table), or None if the table does not know it."""
    spec = gpu_table.find(name, vram_gb)
    return spec.effective_gbs * 1e9 if spec else None


# What detection adds to the name of a card that is not in the table.
GUESSED = " (bandwidth guessed)"


def known_bandwidth(name: str, vram_gb: float | None = None) -> float | None:
    """Published peak bandwidth of a card in bytes/s, or None if the table does not know it."""
    spec = gpu_table.find(name, vram_gb)
    return spec.gbs * 1e9 if spec else None


# Per-token cost of a stage on another PC, when the rig file does not give one.
# Measured over loopback on the E5 rig (llama-bench tg128, the 2080 SUPER behind
# ggml-rpc-server on 127.0.0.1): +0.76 ms for Qwen3-14B, +0.80 ms for gpt-oss-20b.
# A real network adds its round-trip time (see RPC_ROUND_TRIPS); over a LAN
# 2 ms is a guess until one is measured.
RPC_LOOPBACK_OVERHEAD = 0.8e-3
RPC_LAN_OVERHEAD = 2e-3
# Added when the worker lets the main PC in through its gate (worker --allow):
# every round trip then passes a Python hop. E5 rig, gpt-oss-20b over loopback:
# llama-bench tg 81.1-84.5 through the gate against 89.5-90.5 direct, +1.1 ms per token.
RPC_GATE_OVERHEAD = 1.1e-3
# A worker whose answers take this long is at another site, reached over the internet. Sending it
# the weights is then the upload of the main PC's line, which is the slow direction of most home lines.
FAR_RTT = 0.003
# 1 Gb/s Ethernet, when the rig file gives no network_gbs: for the load-time estimate, and for the
# logits that come back from an output head on another PC (see ``logits_seconds``).
DEFAULT_NETWORK_BANDWIDTH = 0.117e9
# Network round trips per token for each stage on another PC. llama.cpp (b12375) sets the inputs
# and starts the graph without waiting, and then waits once, for the result it reads back. Traced
# between two sites over Tailscale (round trip 7.6 ms, Qwen3-32B, benchmarks/phase2c-three-cards.md):
# the read of 32 layers' result took 20.1 ms, which is the round trip plus 8.7 GiB at the card's
# 756 GB/s. Over a LAN the 2 ms above is the floor.
RPC_ROUND_TRIPS = 1


def rpc_overhead_from_rtt(rtt: float, gate: bool = False) -> float:
    """Time per token for a stage on another PC whose measured round trip is ``rtt`` seconds."""
    overhead = max(RPC_LAN_OVERHEAD, RPC_LOOPBACK_OVERHEAD + RPC_ROUND_TRIPS * rtt)
    return overhead + (RPC_GATE_OVERHEAD if gate else 0.0)


def is_loopback(endpoint: str) -> bool:
    host = endpoint.rsplit(":", 1)[0].strip("[]").lower()
    return host == "localhost" or host == "::1" or host.startswith("127.")


def logits_seconds(dev: Device, nbytes: int) -> float:
    """Time per token to bring ``nbytes`` of logits back from the output head on ``dev``.

    The card that holds the head gives back a 32-bit float for each vocabulary
    entry with every token: 0.6 MB for Qwen3, 0.8 MB for gpt-oss. From a card on
    another PC they cross the network. Traced between two sites: the same 32
    layers read back in 26.3 ms with the head and in 20.1 ms without, of which
    0.8 ms is the head's own work, so 0.6 MB took about 5 ms (about 115 MB/s,
    the rate assumed here for any network that the rig file gives no speed for).
    """
    if not dev.is_remote or is_loopback(dev.rpc):
        return 0.0
    return nbytes / (dev.network_bandwidth or DEFAULT_NETWORK_BANDWIDTH)


def check_endpoint(endpoint: str) -> str:
    """``endpoint`` if it is host:port, else ValueError."""
    host, sep, port = endpoint.rpartition(":")
    if not sep or not host or not port.isdigit() or not 0 < int(port) < 65536:
        raise ValueError(f"RPC server {endpoint!r} must be host:port, e.g. 192.168.1.20:50052")
    return endpoint


# A card on another PC is planned with this much more room left free than a card in this PC.
# That PC's desktop and other programs use the card too, and Windows then moves what does not
# fit into shared system memory without an error: the model loads and runs at half the speed.
# Measured with an RTX 4090 at another site and Qwen3.8-27B Q8_0: 54 layers there, 0.8 GiB free
# by llama.cpp's own count, 20.4 tok/s; 56 layers, nothing free by that count, 10.5 tok/s
# (benchmarks/phase2c-three-cards.md). With this margin the plan is the first of the two.
REMOTE_FREE_MARGIN = 1 * GIB


def remote_device(d: dict, reserve: float, index: int) -> Device:
    """A card on another PC, from a rig file's GPU entry with ``rpc``."""
    endpoint = check_endpoint(str(d["rpc"]))
    default = RPC_LOOPBACK_OVERHEAD if is_loopback(endpoint) else RPC_LAN_OVERHEAD
    if d.get("gate"):
        default += RPC_GATE_OVERHEAD
    overhead = d.get("rpc_overhead_ms")
    net = d.get("network_gbs")
    dev = _rig_device(d, reserve, d.get("llama_device", f"CUDA{index}"))
    if not is_loopback(endpoint):
        dev.reserve_bytes += REMOTE_FREE_MARGIN
    dev.rpc = endpoint
    dev.rpc_overhead = float(overhead) / 1000 if overhead is not None else default
    dev.network_bandwidth = float(net) * 1e9 if net else None
    dev.rpc_cache = bool(d.get("cache"))
    dev.rpc_fetch = bool(d.get("fetch"))
    dev.rpc_serve = bool(d.get("serve"))
    if dev.rpc_serve and d.get("pc_ram_gib") is not None:
        dev.pc_ram_bytes = int(float(d["pc_ram_gib"]) * GIB)
        dev.pc_threads = int(d["pc_threads"]) if d.get("pc_threads") else None
    if dev.rpc_serve and isinstance(d.get("pc_models"), list):
        dev.pc_models = tuple(str(m) for m in d["pc_models"])
    rtt = d.get("rtt_ms")
    dev.rpc_rtt = float(rtt) / 1000 if rtt is not None else None
    return dev


# Bytes/s at which another PC's CPU runs the layers kept in its RAM, when its worker does not tell.
# A rough figure from the hand-made runs of 2026-12-04/05 (benchmarks/fortissimo-limit-models.md):
# the time per token, less the waits for the other PCs and the main PC's own share, over the layers
# kept in RAM and the weights a token reads in each (the dense part and the experts it routes to).
# Qwen3.8-Flash-Next came to about 5.6 ms for 112 MiB a layer on a 6-core laptop, Qwen3.5-397B to
# about 7.5 ms for 146 MiB on that laptop and a 2 x 8-core PC: about 20 GiB/s both times. No CPU was
# timed by itself, and dense models were not run. One number for every CPU: it decides little, as a
# plan fills the cards first and puts in RAM what is left.
LENT_RAM_BANDWIDTH = 20 * GIB
# Where a worker's second RPC server, the one for its CPU and RAM, listens: its port plus this
# (the next two are the discovery port and the gate for llama-server's API).
LENT_RAM_PORT_OFFSET = 3


def lent_ram_port(rpc_port: int) -> int:
    return rpc_port + LENT_RAM_PORT_OFFSET


def lent_ram(entries: list[dict]) -> list[Device]:
    """The RAM that other PCs lend, as devices, from the rig entries of their cards (Fortissimo mode).

    A worker started with ``--lend-ram`` tells it in the entry of its first card:
    ``"lend_ram": {"port": N, "ram_gib": G, "threads": T}`` (and ``"cache": true``, ``"fetch": true`` when
    that server keeps what it is sent, like the cards' with ``--cache``). That keeps it out of the
    list of cards, so a main PC that does not pool RAM (or runs an older version)
    never plans with it. The RAM is served by an RPC server of its own on that PC,
    whose only device is the CPU.
    """
    devices = []
    for d in entries:
        lend = d.get("lend_ram")
        if not isinstance(lend, dict) or not d.get("rpc") or not lend.get("ram_gib"):
            continue
        host = check_endpoint(str(d["rpc"])).rsplit(":", 1)[0]
        port = int(lend.get("port") or lent_ram_port(int(str(d["rpc"]).rsplit(":", 1)[1])))
        endpoint = check_endpoint(f"{host}:{port}")
        if any(dev.rpc == endpoint for dev in devices):
            continue
        default = RPC_LOOPBACK_OVERHEAD if is_loopback(endpoint) else RPC_LAN_OVERHEAD
        if d.get("gate"):
            default += RPC_GATE_OVERHEAD
        overhead = d.get("rpc_overhead_ms")
        rate = lend.get("bandwidth_gbs")
        rtt = d.get("rtt_ms")
        devices.append(Device(
            name=f"RAM on {host}",
            vram_bytes=int(float(lend["ram_gib"]) * GIB),
            bandwidth=float(rate) * 1e9 if rate else float(LENT_RAM_BANDWIDTH),
            # The worker already keeps ``FREE_RAM_MARGIN`` of what is free out of what it lends.
            reserve_bytes=0,
            llama_device="CPU",
            rpc=endpoint,
            rpc_overhead=float(overhead) / 1000 if overhead is not None else default,
            network_bandwidth=float(d["network_gbs"]) * 1e9 if d.get("network_gbs") else None,
            rpc_rtt=float(rtt) / 1000 if rtt is not None else None,
            pc_threads=int(lend["threads"]) if lend.get("threads") else None,
            rpc_slot=0,
            rpc_cards=1,
            ram=True,
            # A worker whose RAM server keeps what it is sent tells so (``"cache": true``); the next load of
            # the same model then sends only hashes, and it may download that share itself the first time.
            rpc_cache=bool(lend.get("cache")),
            rpc_fetch=bool(lend.get("cache") and lend.get("fetch")),
            rpc_fetch_at=check_endpoint(str(d["rpc"])),
        ))
    return devices


def _rig_device(d: dict, reserve: float, llama_device: str) -> Device:
    bw = d.get("bandwidth_gbs")
    name = d["name"]
    vram = float(d["vram_gib"])
    bandwidth = bw * 1e9 if bw else effective_bandwidth(name, vram)
    if GUESSED in name and effective_bandwidth(name, vram):
        # A worker running an older version guessed for a card that this version knows.
        bandwidth = effective_bandwidth(name, vram)
        name = name.replace(GUESSED, "")
    if bandwidth is None:
        raise ValueError(f"unknown bandwidth for {d['name']}; add bandwidth_gbs to the rig file")
    return Device(
        name=name,
        vram_bytes=int(vram * GIB),
        bandwidth=bandwidth,
        reserve_bytes=int(d.get("reserve_gib", reserve) * GIB),
        pcie_bandwidth=float(d["pcie_gbs"]) * 1e9 if d.get("pcie_gbs") else None,
        llama_device=llama_device,
    )


def load_gpus(entries: list[dict], reserve: float = 1.0) -> list[Device]:
    """Devices from a rig file's ``gpus`` list.

    Without ``llama_device``, local cards are CUDA0, CUDA1, ... in the order
    listed, and the cards of each RPC server likewise on that server.
    """
    devices = []
    counts: dict[str | None, int] = {}
    for d in entries:
        key = d.get("rpc")
        index = counts.get(key, 0)
        counts[key] = index + 1
        if key is None:
            devices.append(_rig_device(d, reserve, d.get("llama_device", f"CUDA{index}")))
        else:
            dev = remote_device(d, reserve, index)
            dev.rpc_slot = index
            devices.append(dev)
    for dev in devices:
        if dev.rpc is not None:
            dev.rpc_cards = counts[dev.rpc]
    names = [d.name for d in devices]
    if len(set(names)) != len(names):
        raise ValueError("every GPU in the rig needs its own name")
    return devices


def leave_out(devices: list[Device], names: list[str] | None) -> tuple[list[Device], list[Device], list[str]]:
    """The cards to use when the user leaves out ``names`` (``--skip-gpu``; the app's manual choice).

    A name is a card's name as ``state`` lists it, or for a card of this PC also its llama.cpp
    name (CUDA1), in any case. Returns the cards kept, the cards left out and notes.
    Another PC with a card left out no longer runs whole models itself (``rpc_serve``): its worker
    would start them on all the cards it lends.
    """
    wanted = [n.strip() for n in names or [] if n and n.strip()]
    if not wanted:
        return list(devices), [], []

    def matches(d: Device, n: str) -> bool:
        n = n.casefold()
        return d.name.casefold() == n or (not d.is_remote and (d.llama_device or "").casefold() == n)

    out = [d for d in devices if any(matches(d, n) for n in wanted)]
    notes = [f"--skip-gpu {n}: no GPU of that name now; going on without it"
             for n in wanted if not any(matches(d, n) for d in devices)]
    lent = {d.rpc for d in out if d.is_remote}
    kept = []
    for d in devices:
        if d in out:
            continue
        if d.rpc in lent and d.rpc_serve:
            d = replace(d, rpc_serve=False)
        kept.append(d)
    if out:
        notes.append("left out by choice: " + ", ".join(d.name for d in out))
    return kept, out, notes


def load_rig(path: str) -> tuple[list[Device], Host]:
    """Load a rig description (see planner/examples/*.json)."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    reserve = float(data.get("reserve_gib_per_gpu", 1.0))
    devices = load_gpus(data["gpus"], reserve)
    h = data.get("host", {})
    host = Host(
        ram_bytes=int(h.get("ram_for_weights_gib", 0) * GIB),
        cpu_bandwidth=float(h.get("cpu_bandwidth_gbs", 20)) * 1e9,
        expert_bandwidth=float(h.get("expert_bandwidth_gbs", h.get("cpu_bandwidth_gbs", 20))) * 1e9,
        expert_path=h.get("expert_path", "auto"),
        cpu_overhead=float(h.get("cpu_overhead_ms", 0)) / 1000,
        layer_overhead=float(h.get("layer_overhead_ms", 0)) / 1000,
        moe_layer_overhead=float(h.get("moe_layer_overhead_ms", 0)) / 1000,
        moe_cpu_layer_overhead=float(h.get("moe_cpu_layer_overhead_ms", 0)) / 1000,
        expert_slowdown_per_gib=float(h.get("expert_slowdown_per_gib", 0)),
        last_stage_reserve=int(float(h.get("last_stage_reserve_gib", 0)) * GIB),
        threads=int(h["threads"]) if h.get("threads") else None,
        package_cores=int(h["package_cores"]) if h.get("package_cores") else None,
        cpu_kv_bandwidth={t: float(v) * 1e9 for t, v in h.get("cpu_kv_gbs", {}).items()},
        expert_type_rates={t: float(v) for t, v in h.get("expert_type_rates", {}).items()},
    )
    if host.expert_path not in ("auto", "cpu", "stream"):
        raise ValueError(f"host.expert_path must be auto, cpu or stream, not {host.expert_path!r}")
    return devices, host


# Usable share of a PCIe link's raw rate (encoding and protocol overhead).
# Gen2 x8 on the E5 rig is 4 GB/s raw; the rig file uses 3.2.
PCIE_EFFICIENCY = 0.8
# Raw GB/s per lane for PCIe generations 1-6.
PCIE_LANE_GBS = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938, 6: 7.877}


def pcie_bandwidth(gen: int, width: int) -> float:
    """Bytes/s a card can copy from the host over a PCIe link."""
    return PCIE_LANE_GBS[gen] * width * PCIE_EFFICIENCY * 1e9


def _int_or_none(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:  # "[N/A]", "[Not Supported]"
        return None


# How much VRAM a detected card leaves the plan. An idle card is planned like
# the rig file (total minus the 1 GiB reserve); a card that also drives the
# display has less free memory, and gets its free memory minus 0.55 GiB. On the
# E5 rig this gives about the rig file's room: 7.0 GiB on the SUPER, ~9.82 on the Ti
# (the rig file has 9.85; a detected card should not get more than was measured).
DETECTED_FREE_MARGIN = int(0.55 * GIB)
QUERY_FIELDS = "index,name,memory.total,memory.free,pcie.link.gen.max,pcie.link.width.current"


def parse_nvidia_smi(out: str) -> list[Device]:
    """Devices from ``nvidia-smi --query-gpu=<QUERY_FIELDS> --format=csv,noheader,nounits``."""
    devices = []
    for line in out.strip().splitlines():
        parts = [part.strip() for part in line.split(",")]
        index, name, total_mib, free_mib = parts[:4]
        bw = effective_bandwidth(name, float(total_mib) / 1024)
        label = f"GPU{index} {name}" if bw else f"GPU{index} {name}{GUESSED}"
        reserve = Device.__dataclass_fields__["reserve_bytes"].default
        usable = min(int(float(total_mib) * 1024**2) - reserve, int(float(free_mib) * 1024**2) - DETECTED_FREE_MARGIN)
        # An idle card drops to a lower PCIe generation to save power, so take
        # the highest the card and slot can run; the width does not change.
        gen = _int_or_none(parts[4]) if len(parts) > 4 else None
        width = _int_or_none(parts[5]) if len(parts) > 5 else None
        link = pcie_bandwidth(gen, width) if gen in PCIE_LANE_GBS and width else None
        # nvidia-smi numbers cards in PCI bus order; the launcher sets
        # CUDA_DEVICE_ORDER=PCI_BUS_ID so CUDA uses the same numbers.
        devices.append(Device(label, max(0, usable) + reserve, bw or 300e9 * GPU_EFFICIENCY,
                              reserve_bytes=reserve, pcie_bandwidth=link, llama_device=f"CUDA{index}"))
    return devices


def detect_nvidia() -> list[Device]:
    """Ask nvidia-smi for the cards, their free memory and their PCIe links.

    Bandwidth comes from gpu_table (75% of the published figure, or a measured one); unknown cards
    are treated as 300 GB/s and get a warning in their name so the plan is not
    silently wrong.
    """
    exe = shutil.which("nvidia-smi")
    if exe is None:
        raise RuntimeError("nvidia-smi was not found; describe the GPUs in a rig file instead")
    out = subprocess.run(
        [exe, f"--query-gpu={QUERY_FIELDS}",
         "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return parse_nvidia_smi(out)


# --- Cards of any maker, through llama.cpp's Vulkan build -----------------------------------------
#
# nvidia-smi knows only NVIDIA cards. AMD Radeon and Intel Arc cards are run by llama.cpp's Vulkan
# build, which also says what it sees: ``llama-server --list-devices`` prints one line per card,
# "  Vulkan0: AMD Radeon RX 7900 XTX (24560 MiB, 23012 MiB free)", in the order its -dev numbers
# them. That is what ``detect_gpus`` reads once ``setup`` has installed the Vulkan build.

_LISTED = re.compile(r"^\s*((?:Vulkan|CUDA|ROCm|SYCL)\d+): (.*) \((\d+) MiB, (\d+) MiB free\)\s*$", re.M)

# Graphics built into the processor share the PC's RAM: not a card to pool, and on a PC that has
# them only llama.cpp's Vulkan build would offer them (when it finds no other card). Software
# renderers are left out too.
_INTEGRATED = re.compile(
    r"llvmpipe|swiftshader|microsoft basic render"
    r"|radeon(?:\(tm\))? graphics|radeon(?:\(tm\))? vega \d+|radeon(?:\(tm\))? \d{3,4}[ms]\b"
    r"|intel.*(?:uhd|iris|hd graphics)|^intel(?:\(r\))? graphics|intel(?:\(r\))? arc(?:\(tm\))? graphics"
)


def is_integrated(name: str) -> bool:
    """Whether ``name`` is graphics built into the processor (or a software renderer)."""
    return bool(_INTEGRATED.search(name.lower()))


def parse_list_devices(text: str) -> tuple[list[Device], list[str]]:
    """Cards from ``llama-server --list-devices``, and notes on the ones left out.

    Each card is planned like a detected NVIDIA card: its free memory minus a margin, at most its
    total minus the reserve; the bandwidth comes from gpu_table.
    """
    devices, notes = [], []
    reserve = Device.__dataclass_fields__["reserve_bytes"].default
    for m in _LISTED.finditer(text):
        llama_name, name, total_mib, free_mib = m.group(1), m.group(2).strip(), int(m.group(3)), int(m.group(4))
        if is_integrated(name):
            notes.append(f"{llama_name} ({name}) is built into the processor and shares the RAM; it is not used")
            continue
        bw = effective_bandwidth(name, total_mib / 1024)
        label = f"{llama_name} {name}" if bw else f"{llama_name} {name}{GUESSED}"
        usable = min(total_mib * 1024**2 - reserve, free_mib * 1024**2 - DETECTED_FREE_MARGIN)
        devices.append(Device(label, max(0, usable) + reserve, bw or 300e9 * GPU_EFFICIENCY,
                              reserve_bytes=reserve, llama_device=llama_name))
    return devices, notes


# PCI vendor ids of the display adapters (Windows: PNPDeviceID "PCI\VEN_1002&DEV_744C...").
VENDORS = {"10de": "nvidia", "1002": "amd", "8086": "intel"}


@dataclass
class Adapter:
    """A display adapter as the operating system lists it, whatever its driver."""
    name: str
    vendor: str  # nvidia, amd, intel or other

    @property
    def pools(self) -> bool:
        """An AMD or Intel card that llama.cpp's Vulkan build can pool (not graphics built into the CPU)."""
        return self.vendor in ("amd", "intel") and not is_integrated(self.name)


def parse_video_controllers(text: str) -> list[Adapter]:
    """Adapters from PowerShell's ``Get-CimInstance Win32_VideoController | Select Name,PNPDeviceID | ConvertTo-Json``."""
    try:
        data = json.loads(text) if text.strip() else []
    except ValueError:
        return []
    if isinstance(data, dict):  # one adapter: PowerShell gives the object, not a list
        data = [data]
    out = []
    for item in data:
        if not isinstance(item, dict) or not item.get("Name"):
            continue
        m = re.search(r"VEN_([0-9A-Fa-f]{4})", str(item.get("PNPDeviceID") or ""))
        out.append(Adapter(str(item["Name"]), VENDORS.get(m.group(1).lower(), "other") if m else "other"))
    return out


def _linux_adapters(root: str = "/sys/class/drm") -> list[Adapter]:
    """AMD cards with their own memory on Linux (amdgpu tells it in mem_info_vram_total)."""
    out = []
    for card in sorted(glob.glob(os.path.join(root, "card[0-9]*"))):
        if "-" in os.path.basename(card):  # card0-DP-1: a connector, not a card
            continue
        try:
            with open(os.path.join(card, "device", "vendor"), encoding="ascii") as f:
                vendor = VENDORS.get(f.read().strip().lower().removeprefix("0x"), "other")
        except OSError:
            continue
        if vendor != "amd":
            continue
        try:
            with open(os.path.join(card, "device", "mem_info_vram_total"), encoding="ascii") as f:
                vram = int(f.read().strip())
        except (OSError, ValueError):
            continue
        # A processor's graphics get a small carve-out of the RAM; a card has gigabytes of its own.
        if vram >= 3 * GIB:
            out.append(Adapter(f"AMD GPU ({os.path.basename(card)})", "amd"))
    return out


_adapters_cache: list[Adapter] | None = None


def adapters(run: Callable = subprocess.run, platform: str | None = None) -> list[Adapter]:
    """This PC's display adapters (read once per process: cards do not come and go while it runs)."""
    global _adapters_cache
    if _adapters_cache is not None:
        return _adapters_cache
    platform = platform or sys.platform
    found: list[Adapter] = []
    if platform == "win32":
        try:
            # UTF-8 both ways: Japanese Windows names its basic display adapter in Japanese, and decoding
            # PowerShell's output with the console code page (cp932) failed there, which hid every card.
            out = run(["powershell", "-NoProfile", "-NonInteractive", "-Command",
                       "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
                       "Get-CimInstance Win32_VideoController | Select-Object Name,PNPDeviceID | ConvertTo-Json"],
                      capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
            found = parse_video_controllers(out.stdout or "") if out.returncode == 0 else []
        except (OSError, subprocess.SubprocessError):
            found = []
    elif platform.startswith("linux"):
        found = _linux_adapters()
    _adapters_cache = found
    return found


def other_cards(found: list[Adapter] | None = None) -> list[Adapter]:
    """AMD and Intel cards of this PC that llama.cpp's Vulkan build would pool."""
    return [a for a in (adapters() if found is None else found) if a.pools]


def detect_gpus(install=None, run: Callable = subprocess.run, nvidia: Callable | None = None,
                others: Callable[[], list[Adapter]] | None = None) -> tuple[list[Device], list[str]]:
    """This PC's cards, of any maker, and notes for the user; no card at all is not an error.

    * With llama.cpp's Vulkan build installed (``install``), the cards it lists, with its
      device names (Vulkan0, ...): every maker, in the numbering -dev uses.
    * Else NVIDIA cards from nvidia-smi (CUDA0, ...), plus a note for any AMD or Intel card,
      which needs the Vulkan build (``up`` installs it; ``setup --backend vulkan`` does by hand).
    * A PC without a GPU gives no cards: its layers run on its CPU, or on other PCs' cards.
    """
    nvidia = nvidia or detect_nvidia
    others = others or other_cards
    notes: list[str] = []
    if install is not None and install.backend == "vulkan":
        code, _, text = llamabin.check(install, run)
        if code == 0:
            devices, left_out = parse_list_devices(text)
            return devices, left_out
        notes.append(f"llama.cpp's Vulkan build did not list the cards (exit code {code}); "
                     "asking nvidia-smi instead")
    try:
        devices = nvidia()
    except (RuntimeError, OSError, subprocess.SubprocessError):
        devices = []
    extra = others()
    if extra:
        names = ", ".join(a.name for a in extra)
        notes.append(f"{names}: run through llama.cpp's Vulkan build, which `up` installs when it starts a model "
                     "(`setup --backend vulkan` does it now); until then the plan leaves them out")
    if not devices and not extra:
        notes.append("no GPU found on this PC: the layers it keeps run on its CPU, and the cards of other PCs "
                     "(--remote auto) take the rest")
    return devices, notes


def physical_ram_bytes() -> int | None:
    """Total RAM of this computer, or None if it cannot be read."""
    return _ram_bytes(available=False)


def available_ram_bytes() -> int | None:
    """RAM other programs leave free right now (Windows' available memory, Linux's MemAvailable), or None."""
    return _ram_bytes(available=True)


def _ram_bytes(available: bool) -> int | None:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return int(status.ullAvailPhys if available else status.ullTotalPhys)
        return None
    if available:
        try:
            with open("/proc/meminfo", encoding="ascii") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) * 1024
        except (OSError, ValueError, IndexError):
            pass
        return None
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return None


def cpu_topology(cpuinfo: str = "/proc/cpuinfo") -> tuple[int, int] | None:
    """(processor packages, cores in all of them) of this computer, or None if it cannot be read."""
    if sys.platform == "win32":
        import ctypes
        import struct

        def count(relation: int) -> int:
            call = ctypes.windll.kernel32.GetLogicalProcessorInformationEx
            size = ctypes.c_ulong(0)
            call(relation, None, ctypes.byref(size))
            if size.value == 0:
                return 0
            buf = ctypes.create_string_buffer(size.value)
            if not call(relation, buf, ctypes.byref(size)):
                return 0
            n = at = 0
            while at + 8 <= size.value:  # each record: its relation, its size, then what it describes
                step = struct.unpack_from("<II", buf, at)[1]
                if step <= 0:
                    break
                n += 1
                at += step
            return n

        try:
            cores, packages = count(0), count(3)  # RelationProcessorCore, RelationProcessorPackage
        except (OSError, AttributeError, struct.error):
            return None
        return (packages, cores) if cores > 0 and packages > 0 else None
    try:
        with open(cpuinfo, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    cores: set[tuple[str, str]] = set()
    package = core = None
    for line in text.splitlines() + [""]:
        key, _, value = (part.strip() for part in line.partition(":"))
        if key == "physical id":
            package = value
        elif key == "core id":
            core = value
        elif not line.strip():
            if package is not None and core is not None:
                cores.add((package, core))
            package = core = None
    if not cores:
        return None
    return len({p for p, _ in cores}), len(cores)


def package_cores(logical: int | None, topology: tuple[int, int] | None) -> int | None:
    """The cores of one processor package (never more than the logical processors), or None when unknown.

    GPUEnsemble's own engine generates with that many threads: on the development PC (two packages of
    8 cores, 32 logical processors) 8 threads generated 14.1-14.2 tokens/s where 16 gave 13.6-13.8 and
    32 gave 12.8. llama.cpp keeps every logical processor: it generated a little faster with fewer too,
    but read a 4000-token prompt in 91 s with 8 threads and 64 s with 16 where 32 took 50 s
    (engine/README.md, experiments 42 to 45).
    """
    if not topology:
        return None
    packages, cores = topology
    n = max(1, cores // max(1, packages))
    return min(n, logical) if logical else n


def ram_for_weights(total: int) -> int:
    """RAM the plan may fill with weights: all but max(8 GiB, 20%) for the OS and other programs.

    64 GiB gives 51.2 (the E5 rig file uses 52, which was measured to work).
    Below 16 GiB the system keeps half instead of 8 GiB, so a small PC can
    still hold the embedding table and a few layers (8 GiB gives 4).
    """
    return max(0, total - max(min(8 * GIB, total // 2), total // 5))


# RAM kept free beyond what the plan puts in RAM, when the plan is held to the RAM free right now:
# besides the weights, llama.cpp takes buffers and the mapped file's pages of its own. On the 4090 PC
# (32 GB, 2026-11-26) a plan with 17.7 GiB in RAM grew llama-bench to 18.9 GiB while loading
# Qwen3.8-Flash-Next IQ2_XS, and 20.1 GiB free fell to 1.3 (benchmarks/ram-free-now.md).
FREE_RAM_MARGIN = 3 * GIB


def ram_for_weights_now(ram: int, available: int | None) -> int:
    """``ram`` (the share of the PC's RAM for weights), or less when other programs leave less free now."""
    if available is None:
        return ram
    return max(0, min(ram, available - FREE_RAM_MARGIN))


def detect_host(ram_gib: float | None = None) -> Host:
    """A host description from this computer, for when there is no rig file.

    RAM and thread count are read from the system. The CPU speeds and fixed
    costs are the E5 rig's measured values (an AVX-only Xeon from 2012), so
    on a newer CPU the estimate errs on the slow side; a rig file fitted to
    measurements is more accurate.

    The CPU rates are for the cards held at full clocks while they wait for the
    CPU, as ``up`` does (``cardhold``). Fitted before that, with the cards
    clocking down, they were 19.6 and 17 GB/s and every placement with work on
    the CPU came out 20-45% slower than it ran (benchmarks/cpu-rates-held.md).
    """
    if ram_gib is not None:
        ram = int(ram_gib * GIB)
    else:
        total = physical_ram_bytes()
        ram = ram_for_weights(total) if total else 16 * GIB
    return Host(
        ram_bytes=ram,
        cpu_bandwidth=25e9,
        expert_bandwidth=23.5e9,
        cpu_overhead=0.010,
        layer_overhead=0.03e-3,
        moe_layer_overhead=0.22e-3,
        expert_slowdown_per_gib=0.016,
        last_stage_reserve=int(0.03 * GIB),
        threads=os.cpu_count(),
        package_cores=package_cores(os.cpu_count(), cpu_topology()),
        cpu_kv_bandwidth={"f16": 3.0e9, "q8_0": 1.9e9},
        expert_type_rates=dict(SLOW_EXPERT_TYPES),
    )
