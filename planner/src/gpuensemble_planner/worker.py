"""Lend this PC's GPUs to GPUEnsemble on another PC, through llama.cpp's RPC server.

On the PC with the extra GPUs::

    gpuensemble worker --host 192.168.10.2

starts ``ggml-rpc-server`` from the llama.cpp that ``setup`` installs, with
every NVIDIA card of this PC (or the ones given with ``--device``), and prints
the cards as rig-file entries. Save those as a file on the main PC and pass it
there with ``--remote FILE`` (or add them to its rig file's ``gpus``): the
planner then places layers on them too, and ``up`` connects to this PC.

The RPC server has no password. Anyone who can reach its address can use the
GPUs and read or change their memory, so it listens on 127.0.0.1 unless told
otherwise. On any other address ``--allow`` names the PCs that may connect:
the server then stays on 127.0.0.1 and a gate (``gate.py``) takes its place on
the network and lets in only those addresses.
"""

from __future__ import annotations

import json
import os
import random
import shutil
import socket
import sys
import threading
import time
from typing import Callable

import functools

from . import firewall, fnv, homelan, hub, serving, tailscale
from .childproc import spawn
from .devices import (GIB, Device, available_ram_bytes, check_endpoint, cpu_topology, is_loopback, lent_ram_port,
                      physical_ram_bytes, ram_for_weights, ram_for_weights_now)
from .discovery import (Approvals, Responder, discovery_port, load_approved, load_denied, local_ipv4, save_approved,
                        save_denied)
from .fetch import FetchServer
from .gate import Gate, parse_allowed
from .gate import is_allowed as gate_allows
from .llamabin import Install, cuda_cache_env
from .monitor import cuda_index, read_gpus

DEFAULT_PORT = 50052
# llama.cpp renamed rpc-server to ggml-rpc-server; b12375 ships the new name.
SERVER_NAMES = ("ggml-rpc-server", "rpc-server")


def find_rpc_server(inst: Install) -> str | None:
    """Path of the RPC server in a llama.cpp install, or None if the build has none."""
    for name in SERVER_NAMES:
        path = inst.tool(name)
        if os.path.exists(path):
            return path
    return None


def unreachable_servers(servers: list[str], timeout: float = 3.0,
                        connect: Callable = socket.create_connection) -> list[str]:
    """The RPC servers that do not accept a connection.

    llama-server reports a server it cannot reach as "invalid device: RPC0"
    followed by its usage text, which reads like a wrong command; checking
    first gives a clear message instead.
    """
    missing = []
    for server in servers:
        host, _, port = server.rpartition(":")
        try:
            connect((host.strip("[]"), int(port)), timeout=timeout).close()
        except (OSError, ValueError):
            missing.append(server)
    return missing


def guess_address() -> str | None:
    """This PC's address on the network its default route uses (no packet is sent)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))  # TEST-NET-1: never answered, only routed
            return s.getsockname()[0]
    except OSError:
        return None


def pick_devices(detected: list[Device], wanted: list[str] | None) -> list[Device]:
    """The cards to serve, in the order the server will offer them."""
    if not wanted:
        return list(detected)
    by_name = {d.llama_device: d for d in detected}
    missing = [w for w in wanted if w not in by_name]
    if missing:
        have = ", ".join(str(d.llama_device) for d in detected) or "none"
        raise ValueError(f"no GPU {', '.join(missing)} on this PC (it has {have})")
    return [by_name[w] for w in wanted]


# Downloaded models a worker tells main PCs about: a query's answer is one UDP packet (discovery.MAX_PACKET).
MAX_TOLD_MODELS = 60


def downloaded_models(catalog: str | None = None, find: Callable = hub.find_local) -> list[str]:
    """Catalog ids of the models downloaded completely on this PC (``serving`` runs them without a download)."""
    from .recommend import load_catalog
    try:
        entries = load_catalog(catalog)
    except (OSError, ValueError):
        return []
    found = []
    for e in entries:
        try:
            if find(e) is not None:
                found.append(e["id"])
        except (OSError, ValueError, KeyError):
            continue
    return found


def rig_entries(devices: list[Device], endpoint: str, gate: bool = False, cache: bool = False,
                fetch: bool = False, serve: bool = False, pc_ram_bytes: int | None = None,
                pc_threads: int | None = None, pc_models: list[str] | None = None,
                lend_ram: dict | None = None) -> list[dict]:
    """The cards as the main PC's rig file lists them, in the server's ``-d`` order.

    ``gate`` tells the planner that the connection passes the gate, which adds
    to the time per token (``devices.RPC_GATE_OVERHEAD``); ``cache`` that the
    server keeps the weights it receives, so only the first load sends them;
    ``fetch`` that this PC downloads its share of them itself when asked;
    ``serve`` that it runs a whole model itself when asked (``serving``); with it,
    ``pc_ram_bytes`` and ``pc_threads`` tell how much RAM this PC may fill with the
    MoE experts of such a model, and its CPU threads (a laptop with a 4 GB card and
    64 GB of RAM runs a 20B MoE that way, decided 2026-12-02), and ``pc_models`` the
    catalog ids of the models already downloaded here, so that a main PC's team picks
    them before ones this PC would download (decided 2026-12-02). The list goes in the
    first entry only (the answer to a query is one UDP packet), at most ``MAX_TOLD_MODELS``.

    ``lend_ram`` (``--lend-ram``, Fortissimo mode) tells in the first entry that this PC also lends
    its RAM, computed by its CPU: the port of the RPC server for it, the RAM free for weights now
    and that server's threads. It is no entry of its own, so a main PC that does not ask for other
    PCs' RAM, or runs an older version, plans with the cards alone as before (``devices.lent_ram``).
    """
    where = endpoint.rsplit(":", 1)[0]
    entries = []
    for d in devices:
        entry = {
            "name": f"{d.name} on {where}",
            "vram_gib": round(d.vram_bytes / GIB, 2),
            "reserve_gib": round(d.reserve_bytes / GIB, 2),
            "bandwidth_gbs": round(d.bandwidth / 1e9),
            "rpc": endpoint,
            "llama_device": d.llama_device,
        }
        if gate:
            entry["gate"] = True
        if cache:
            entry["cache"] = True
        if fetch:
            entry["fetch"] = True
        if serve:
            entry["serve"] = True
            if pc_ram_bytes is not None:
                entry["pc_ram_gib"] = round(pc_ram_bytes / GIB, 2)
                if pc_threads:
                    entry["pc_threads"] = int(pc_threads)
            if pc_models is not None and not entries:
                entry["pc_models"] = list(pc_models)[:MAX_TOLD_MODELS]
        if lend_ram and not entries:
            entry["lend_ram"] = dict(lend_ram)
        entries.append(entry)
    return entries


# What this PC's own RPC server holds while it waits for a main PC (its CUDA context): about 1 GiB
# on an RTX 4090 under Windows. nvidia-smi does not tell there which program holds how much, so
# free memory up to this much below what it was at the start is taken for the server's own.
OWN_SERVER_ALLOWANCE = int(1.5 * GIB)
# A main PC asks several times within a second (to find the worker, then to time the round trip):
# one reading of the cards serves them all.
MEMORY_TTL = 2.0
# How long an answer waits for nvidia-smi before it goes out with the last reading.
MEMORY_WAIT = 0.8


def current_devices(at_start: list[Device], now: list[Device]) -> list[Device]:
    """The cards with the room they have now, for a main PC that asks after the worker started.

    Another program on this PC may have taken a card's memory since then (or
    given it back): a plan made with the room of hours ago would not fit, and
    on Windows the driver then spills into shared memory, which is far slower.
    A card keeps its room of the start while its free memory is within
    ``OWN_SERVER_ALLOWANCE`` below it; with more room than at the start, or
    clearly less, it gets what is free now.
    """
    by_name = {d.llama_device: d for d in now}
    out = []
    for d in at_start:
        n = by_name.get(d.llama_device)
        if n is None or 0 <= d.vram_bytes - n.vram_bytes <= OWN_SERVER_ALLOWANCE:
            out.append(d)
        else:
            out.append(n)
    return out


class LiveEntries:
    """The rig entries a main PC is given, with each card's memory read when it asks.

    ``detect`` runs in a thread of its own, at most once per ``ttl`` seconds; an
    answer waits ``wait`` seconds for it and else goes out with the last reading,
    so a slow nvidia-smi cannot keep a main PC from finding the worker.
    """

    def __init__(self, at_start: list[Device], detect: Callable[[], list[Device]],
                 entries: Callable[[list[Device]], list[dict]], log: Callable[[str], None] = lambda s: None,
                 ttl: float | None = None, wait: float | None = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.at_start = at_start
        self.detect = detect
        self.entries = entries
        self.log = log
        self.ttl = MEMORY_TTL if ttl is None else ttl
        self.wait = MEMORY_WAIT if wait is None else wait
        self.clock = clock
        self.devices = list(at_start)
        self.read_at = clock()  # the start's reading is fresh
        self.lock = threading.Lock()
        self.reading: threading.Thread | None = None

    def _read(self) -> None:
        try:
            devices = current_devices(self.at_start, self.detect())
        except Exception:  # noqa: BLE001 - nvidia-smi failed or a card is gone: keep the last reading
            devices = None
        with self.lock:
            if devices is not None:
                for old, new in zip(self.devices, devices):
                    if new.vram_bytes != old.vram_bytes:
                        if new.vram_bytes < old.vram_bytes:
                            why = "another program uses its memory, or a model is loaded on it"
                        else:
                            why = "its memory is free again"
                        self.log(f"note: main PCs are now told {new.vram_bytes / GIB:.1f} GiB for {new.name} "
                                 f"({old.vram_bytes / GIB:.1f} before): {why}")
                self.devices = devices
            self.read_at = self.clock()
            self.reading = None

    def __call__(self) -> list[dict]:
        with self.lock:
            thread = self.reading
            if thread is None and self.clock() - self.read_at >= self.ttl:
                thread = self.reading = threading.Thread(target=self._read, daemon=True)
                thread.start()
        if thread is not None:
            thread.join(self.wait)
        with self.lock:
            return self.entries(self.devices)


# A main PC's monitor asks how the lent cards are doing every two seconds: one nvidia-smi reading serves a second.
CARDS_TTL = 1.0


class LiveCards:
    """nvidia-smi's readings of the lent cards (``monitor.parse_gpus``'s keys), for a main PC's monitor.

    Read in a thread of their own at most once per ``ttl`` seconds; an answer
    waits ``wait`` seconds for a new reading and else goes out with the last
    one, so a slow nvidia-smi does not hold up the answers to other questions.
    """

    def __init__(self, devices: list[Device], read: Callable[[], list[dict]], ttl: float = CARDS_TTL,
                 wait: float | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self.indices = [i for i in (cuda_index(d.llama_device) for d in devices) if i is not None]
        self.read = read
        self.ttl = ttl
        self.wait = MEMORY_WAIT if wait is None else wait
        self.clock = clock
        self.cards: list[dict] = []
        self.read_at: float | None = None
        self.lock = threading.Lock()
        self.reading: threading.Thread | None = None

    def _read(self) -> None:
        try:
            cards = [g for g in self.read() if g.get("index") in self.indices]
        except Exception:  # noqa: BLE001 - nvidia-smi failed: keep the last reading
            cards = None
        with self.lock:
            if cards is not None:
                self.cards = cards
            self.read_at = self.clock()
            self.reading = None

    def __call__(self) -> list[dict]:
        with self.lock:
            thread = self.reading
            if thread is None and (self.read_at is None or self.clock() - self.read_at >= self.ttl):
                thread = self.reading = threading.Thread(target=self._read, daemon=True)
                thread.start()
        if thread is not None:
            thread.join(self.wait)
        with self.lock:
            return [dict(g) for g in self.cards]


def server_command(exe: str, host: str, port: int, devices: list[Device], cache: bool) -> list[str]:
    argv = [exe, "-H", host, "-p", str(port), "-d", ",".join(str(d.llama_device) for d in devices)]
    if cache:
        # Keeps the uploaded weights on this PC, so the next load of the same
        # model sends only their hashes.
        argv.append("-c")
    return argv


def lent_ram_threads() -> int:
    """Threads for the RPC server that computes the layers kept in this PC's RAM: one per core.

    The hand-made runs of 2026-12-04/05 used that (6 on a 6-core laptop with 12 logical processors);
    a second thread on a core adds little to this arithmetic.
    """
    topology = cpu_topology()
    logical = os.cpu_count() or 1
    return max(1, min(topology[1], logical) if topology else logical // 2)


def lent_ram_command(exe: str, host: str, port: int, threads: int, cache: bool = False) -> list[str]:
    """The RPC server whose only device is this PC's CPU: what it is sent stays in this PC's RAM.

    With ``cache`` it also keeps a copy of those weights on this PC's disk, in the same folder as the
    cards' server (``rpc_cache_dir``): the next load of the same model sends only their hashes, and
    the server reads the weights from the disk. In the hand-made Fortissimo runs, sending the layers
    for the RAM was most of the 17-21 minutes a load took (50-58 MB/s, 2026-12-04).
    """
    argv = [exe, "-H", host, "-p", str(port), "-d", "CPU", "-t", str(threads)]
    if cache:
        argv.append("-c")
    return argv


def cached_bytes(folder: str | None = None) -> int:
    """Bytes of the weights the RPC servers keep in their cache folder (0: none, or it cannot be read)."""
    total = 0
    try:
        with os.scandir(folder or rpc_cache_dir()) as entries:
            for e in entries:
                try:
                    if e.is_file(follow_symlinks=False):
                        total += e.stat(follow_symlinks=False).st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


# Disk space a worker leaves free beside the copies of the lent RAM's weights: the cards' share, a
# download in progress and Windows need room too.
LENT_RAM_DISK_MARGIN = 10 * GIB


def cache_disk_free(folder: str | None = None) -> int | None:
    """Bytes free on the disk that holds the RPC servers' cache folder (None: it cannot be read)."""
    folder = folder or rpc_cache_dir()
    while folder and not os.path.isdir(folder):
        parent = os.path.dirname(folder)
        if parent == folder:
            break
        folder = parent
    try:
        return shutil.disk_usage(folder).free
    except OSError:
        return None


class Beside:
    """A second RPC server that runs beside the worker's own until ``close``; it never outlives this process."""

    def __init__(self, argv: list[str], log: Callable[[str], None]) -> None:
        self.log = log
        self.closed = False
        self.ended = False  # it ended by itself: nothing is lent through it any more
        self.proc, guard = spawn(argv, server_env("-c" in argv[1:]))
        if not guard.active:
            log(f"note: if this program is killed, {os.path.basename(argv[0])} may keep running ({guard.how})")
        threading.Thread(target=self._watch, daemon=True).start()

    def _watch(self) -> None:
        code = self.proc.wait()
        if not self.closed:
            self.ended = True
            self.log(f"note: the RPC server for this PC's RAM ended by itself (exit code {code}); main PCs can "
                     "use this PC's GPUs only, until the worker is started again")

    def close(self) -> None:
        self.closed = True
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except Exception:  # noqa: BLE001 - make sure it is gone
                self.proc.kill()
                self.proc.wait()


def rpc_cache_dir() -> str:
    """Where the RPC server keeps the weights it receives: llama.cpp adds ``rpc`` to its cache folder."""
    return os.path.join(os.environ.get("LLAMA_CACHE") or os.path.join(hub.home_dir(), "rpc-cache"), "rpc")


def server_env(cache: bool) -> dict[str, str]:
    """Environment for the RPC server.

    With ``-c`` llama.cpp keeps the weights under its cache folder (LLAMA_CACHE,
    else one in the user's profile); point it into the GPUEnsemble home, so
    that everything stays in one folder that is easy to find and delete.
    """
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", **cuda_cache_env())
    if cache and not env.get("LLAMA_CACHE"):
        env["LLAMA_CACHE"] = os.path.join(hub.home_dir(), "rpc-cache")
    return env


def serve(argv: list[str], log: Callable[[str], None]) -> int:
    """Run the RPC server until it exits or Ctrl+C; it never outlives this process."""
    env = server_env("-c" in argv[1:])
    proc, guard = spawn(argv, env)
    if not guard.active:
        log(f"note: if this program is killed, {os.path.basename(argv[0])} may keep running ({guard.how})")
    try:
        # Wait in short steps: on Windows Ctrl+C does not interrupt an endless wait.
        while proc.poll() is None:
            time.sleep(0.2)
        return proc.returncode
    except KeyboardInterrupt:
        return 130
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:  # noqa: BLE001 - make sure it is gone
                proc.kill()
                proc.wait()


def free_port() -> int:
    """A TCP port on 127.0.0.1 that nothing listens on right now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def free_ports(count: int = 3, tries: int = 200) -> int:
    """The first of ``count`` ports in a row that TCP and UDP can use on 127.0.0.1 right now.

    A worker listens on its port and the next two (``discovery_port``,
    ``serving.api_port``). On Windows a free port can sit inside a range
    the system keeps for itself (Hyper-V, WSL), where binding fails with
    WinError 10013, so each port is tried.

    The ports come from below the range the system hands out by itself
    (from 49152 on Windows, from 32768 on Linux). A port from that range,
    as ``free_port`` gives, can go to any program's next connection between
    this check and the caller's use of it; on a PC busy with downloads that
    happened to the port itself or to the two after it.
    """
    for _ in range(tries):
        first = random.randrange(20000, 32000)
        try:
            for port in range(first, first + count):
                for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
                    with socket.socket(socket.AF_INET, kind) as s:
                        s.bind(("127.0.0.1", port))
        except OSError:
            continue
        return first
    raise OSError(f"no {count} free ports in a row on 127.0.0.1")


def start(host: str, port: int, wanted: list[str] | None, cache: bool,
          detect: Callable[[], list[Device]], install: Callable[[], Install],
          exe: str | None = None, log: Callable[[str], None] | None = None,
          out=None, run: Callable[[list[str], Callable[[str], None]], int] = serve,
          allow: list[str] | None = None, allow_any: bool = False, lan: bool = False,
          stdin=None, approved_path: str | None = None,
          reachability: Callable[..., list[str]] = firewall.reachability_notes,
          tailnet: Callable[[], dict | None] | None = None, fetch: bool | None = None,
          serve: bool = False, launch: Callable[..., int] = serving.launch,
          trust_lan: homelan.HomeLan | None = None,
          read_cards: Callable[[], list[dict]] | None = None, lend_ram: bool = False,
          beside: Callable[[list[str], Callable[[str], None]], object] = Beside,
          disk_free: Callable[[], int | None] = cache_disk_free,
          cached: Callable[[], int] | None = None) -> int:
    """Everything ``gpuensemble worker`` does; the callables are for tests.

    ``lan`` listens on every network behind the gate, answers main PCs that
    look for workers (``discovery``), and lets this PC's user approve them;
    approved addresses are remembered in ``approved_path`` (worker.json in
    the GPUEnsemble home). On a network address, ``reachability(host=host)``
    is read in the background and its notes (Windows' network profile and
    firewall rules for the network that has ``host``) are shown.

    With ``lan`` and ``tailnet`` (``tailscale.read_status``), a main PC that
    asks through Tailscale and is signed in with this PC's account is let in
    without asking, for this run: nobody may be at a worker at another site.

    With ``serve``, a main PC that is let in may also ask this PC to run a
    whole model on the lent cards itself (``serving``); ``launch`` does that.

    With ``lan`` and ``trust_lan`` (``homelan.HomeLan``), a main PC on the same
    LAN as this PC, on a network Windows treats as private, is let in without
    asking, for this run (``homelan``). Typing ``deny <address>`` refuses a PC
    from then on, also one let in without asking; the refusal is remembered.

    With ``lend_ram`` (Fortissimo mode), this PC also lends its RAM: a second RPC
    server whose only device is the CPU listens on ``devices.lent_ram_port(port)``,
    behind a gate of its own that lets in the same PCs. A main PC started in that
    mode puts whole layers there that fit on no card, and this PC's CPU computes
    them. ``beside`` starts that server (``Beside``). With ``cache`` too, that server keeps
    what it is sent on this PC's disk, so that later loads of the same model send only hashes,
    and this PC may download that share itself (``fetch``), like the cards' share; not when
    ``disk_free`` and the weights already ``cached`` leave no room for all the RAM it lends
    (``LENT_RAM_DISK_MARGIN``).
    """
    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    read_cards = read_cards or read_gpus
    out = out if out is not None else sys.stdout
    nets = None
    denied: set[str] = set()
    if allow or lan:
        nets = parse_allowed(allow or [], allow_empty=lan)
        if lan:
            denied = set(load_denied(approved_path))
            remembered = load_approved(approved_path)
            nets += [n for n in parse_allowed(remembered, allow_empty=True) if n not in nets]
    if not is_loopback(host) and nets is None and not allow_any:
        raise ValueError(f"listening on {host} needs --allow with the main PC's address (e.g. --allow 192.168.10.1), "
                         "or --lan to approve main PCs as they ask: the RPC server has no password, so the worker "
                         "lets in only the PCs named there")
    if host in ("0.0.0.0", "::"):
        shown = guess_address() or "THIS_PC_ADDRESS"
        if not lan:
            log(f"listening on every network of this PC; the main PC reaches it at {shown} "
                "if that is the right network (check, and prefer --host with that address)")
    else:
        shown = host
    endpoint = check_endpoint(f"{shown}:{port}")
    devices = pick_devices(detect(), wanted)
    if not devices:
        raise ValueError("no GPU found on this PC: a PC without one can be the main PC, and use other PCs' cards")
    llama_tag = ""  # (not known for a program given with --exe)
    if exe is None:
        inst = install()
        exe = find_rpc_server(inst)
        if exe is None:
            raise OSError("this llama.cpp has no RPC server (ggml-rpc-server); run setup with a newer --tag")
        llama_tag = str(getattr(inst, "tag", "") or "")

    # Its share of the weights goes into the cache, and is worth downloading only where hashing it is fast.
    fetch = cache and (fnv.fast() if fetch is None else fetch)

    def entries_of(cards: list[Device]) -> list[dict]:
        # One description of this worker, for the entries printed at the start and for every main PC that asks.
        # The RAM told is what other programs leave free now, as `serving.launch` reckons it when the main PC
        # asks for a model: told the share of the whole RAM, a main PC gave the laptop (64 GB) a code member
        # of 45.2 GiB, which it then refused with 45.5 GiB of cards and RAM free (2026-12-04).
        free = ram_for_weights_now(share, available_ram_bytes()) if share is not None else None
        lent = None
        if lend_threads and free is not None and not any(getattr(s, "ended", False) for s in ram_servers):
            # (RAM the lent layers already fill is no longer free: a main PC that asks while another one's
            # model is loaded here is told what is left)
            lent = {"port": lent_ram_port(port), "ram_gib": round(free / GIB, 2), "threads": lend_threads}
            if ram_cache:
                lent["cache"] = True
                if fetch:
                    lent["fetch"] = True
        return rig_entries(cards, endpoint, gate=nets is not None, cache=cache, fetch=fetch, serve=serve,
                           pc_ram_bytes=free if serve else None, pc_threads=os.cpu_count(),
                           pc_models=downloaded_models() if serve else None, lend_ram=lent)

    total = physical_ram_bytes() if serve or lend_ram else None
    share = ram_for_weights(total) if total else None
    lend_threads = lent_ram_threads() if lend_ram and share else 0
    ram_servers: list = []  # the RPC server for this PC's RAM, once it runs
    if lend_ram and not lend_threads:
        log("note: --lend-ram: this PC's RAM could not be read; only its GPUs are lent")
    ram_cache = False
    if lend_threads and cache:
        room = disk_free()
        need = share + LENT_RAM_DISK_MARGIN
        # What the cache holds already counts as room: the model a main PC loaded here before is in it, and
        # loading it again writes nothing new (on the laptop, the 40 GiB of Flash-Next's share kept from the
        # first load left 32 GiB free, and the next start would otherwise have sent it all again).
        kept = (cached or cached_bytes)() if room is not None else 0
        ram_cache = room is not None and room + kept >= need
        if ram_cache:
            log(f"the weights a main PC keeps in this PC's RAM are kept on its disk too ({rpc_cache_dir()}, "
                f"up to {share / GIB:.0f} GiB a model): later loads of the same model send only their hashes")
        else:
            free_text = "cannot be read" if room is None else \
                f"has {room / GIB:.0f} GiB free (and {kept / GIB:.0f} GiB in the cache)"
            log(f"note: --lend-ram: the disk of {rpc_cache_dir()} {free_text}, less than the {need / GIB:.0f} GiB "
                "a copy of the lent RAM's weights may take; they are not kept, and every load sends them again")
    entries = entries_of(devices)
    if lan:
        log(f"main PCs on the LAN find these GPUs with `{os.environ.get('GPUENSEMBLE_PROG') or 'gpuensemble'} "
            "up --remote auto`; the first time, approve the main PC here")
        if tailnet is not None and tailnet() is not None:
            log("through Tailscale, PCs signed in with this PC's account find them too and are let in "
                "without asking (--ask-tailscale asks about them as well)")
        if trust_lan is not None:
            log("main PCs on the same LAN are let in without asking when Windows treats that network as private "
                "(home); type deny <address> here to refuse one")
    else:
        log("give the main PC these GPUs (save them as a file and pass it with --remote FILE):")
        out.write(json.dumps({"gpus": entries}, indent=2) + "\n")
        out.flush()

    def allowed(peer: str) -> bool:
        if nets is not None:
            return gate_allows(peer, nets)
        return allow_any or is_loopback(host)

    # This PC's own network addresses: its app's search for PCs reaches its own worker too.
    own_addresses = set(local_ipv4()) if lan else set()
    lan_trusted: set[str] = set()  # let in by --trust-lan for this run: taken out when the network stops being home

    def open_to(address: str) -> None:
        net = parse_allowed([address])[0]
        if net not in nets:
            nets.append(net)

    def shut_out(address: str) -> None:
        net = parse_allowed([address])[0]
        while net in nets:
            nets.remove(net)

    def admit(address: str) -> None:
        open_to(address)
        denied.discard(address)
        save_approved(load_approved(approved_path) + [address], approved_path)

    def refuse(address: str) -> None:
        shut_out(address)
        lan_trusted.discard(address)
        denied.add(address)
        save_denied(address, approved_path)

    def network_changed() -> None:
        for address in sorted(lan_trusted):
            if trust_lan is not None and trust_lan.find(address) is None:
                lan_trusted.discard(address)
                shut_out(address)
                log(f"PC at {address} is no longer on a private network of this PC; it is not let in any more")

    approvals = None
    if nets is not None:
        # Read what is typed in this window (a pipe works too, for scripts).
        if stdin is not None or sys.stdin is not None:
            approvals = Approvals(admit, log, refuse)
            threading.Thread(target=approvals.read, args=(stdin or sys.stdin,), daemon=True).start()

    def on_request(address: str, name: str) -> bool:
        if address in own_addresses:
            # This PC's own app looking for PCs to use: it uses these GPUs directly, not through here.
            return False
        if address in denied:
            log(f"PC {name!r} at {address} was refused here before and is not let in "
                f"(type allow {address} to let it in)")
            return False
        if lan and trust_lan is not None:
            home = trust_lan.find(address, wait=5.0)
            if home is not None:
                open_to(address)
                lan_trusted.add(address)
                log(f"PC {name!r} at {address} is on this PC's home network '{home.name}' ({home.alias}), "
                    f"which Windows treats as private; it may use these GPUs (type deny {address} to refuse it)")
                return False
        if lan and tailnet is not None and tailscale.is_tailnet_address(address):
            mine = tailscale.own_pc(address, tailnet())
            if mine is not None:
                # Not remembered: Tailscale is asked again on the next start.
                net = parse_allowed([address])[0]
                if net not in nets:
                    nets.append(net)
                log(f"PC {name!r} at {address} is signed in to Tailscale with this PC's account "
                    f"({mine.name}); it may use these GPUs")
                return False
        if approvals is not None:
            approvals.request(address, name)
            return True
        log(f"PC {name!r} at {address} asks to use these GPUs; restart the worker with --allow {address} "
            "(or run it in a console window to approve it there)")
        return False

    closers = []
    try:
        if nets is None:
            if not is_loopback(host):
                log(f"warning: the RPC server has no password; anyone who can reach {endpoint} can use these GPUs "
                    "and read or change their memory. Use it only on a network you trust, and allow only the "
                    "main PC through the firewall (Windows may ask about ggml-rpc-server: allow private networks only).")
            argv = server_command(exe, host, port, devices, cache)
        else:
            inner = free_port()
            argv = server_command(exe, "127.0.0.1", inner, devices, cache)
            closers.append(Gate((host, port), ("127.0.0.1", inner), nets, log, announce=True).start())
            if lan and trust_lan is not None:
                trust_lan.on_change = network_changed
                closers.append(trust_lan.start())
            let_in = ", ".join(str(n) for n in nets) or "no one yet"
            log(f"gate on {host}:{port} lets in {let_in}; the RPC server listens on 127.0.0.1:{inner}")
        if lend_threads:
            # This PC's RAM, for a main PC in Fortissimo mode: a server of its own, so that the cards keep
            # their numbers for every main PC (devices.lent_ram).
            ram_port = lent_ram_port(port)
            ram_gate = None
            try:
                if nets is None:
                    ram_argv = lent_ram_command(exe, host, ram_port, lend_threads, ram_cache)
                else:
                    ram_inner = free_port()
                    ram_argv = lent_ram_command(exe, "127.0.0.1", ram_inner, lend_threads, ram_cache)
                    ram_gate = Gate((host, ram_port), ("127.0.0.1", ram_inner), nets, log,
                                    what="the RPC server for this PC's RAM").start()
                log("starting: " + " ".join(ram_argv))
                ram_server = beside(ram_argv, log)
            except OSError as e:
                if ram_gate is not None:
                    ram_gate.close()
                lend_threads = 0
                log(f"note: --lend-ram: the RPC server for this PC's RAM could not start on port {ram_port} ({e}); "
                    "only its GPUs are lent")
            else:
                ram_servers.append(ram_server)
                closers.extend(c for c in (ram_gate, ram_server) if c is not None)
                log(f"this PC's RAM is lent too, on port {ram_port}: a main PC started in Fortissimo mode keeps "
                    f"layers in it that fit on no card, and this PC's CPU computes them ({lend_threads} threads)")
        try:
            # Asked later, the cards may have less room than now: read them again for each main PC.
            live = LiveEntries(devices, lambda: pick_devices(detect(), wanted), entries_of, log)
            # A main PC's monitor also asks how the lent cards are doing (temperature, clocks, load).
            cards = LiveCards(devices, read_cards)
            closers.append(Responder((host, discovery_port(port)), socket.gethostname(), port, live,
                                     nets is not None, allowed, on_request, log, cards=cards,
                                     llama=llama_tag).start())
        except OSError as e:
            log(f"note: main PCs cannot find this worker by themselves ({e}); give them --remote instead")
        others = {}
        if serve:
            # A model that fits on these cards alone runs here from end to end when the main PC asks.
            running = serving.Serving((host, serving.api_port(port)),
                                      functools.partial(launch, devices=lambda: pick_devices(detect(), wanted)), log)
            closers.append(running)
            others["serve"] = running.handle
        if fetch or serve:
            # The main PC asks here, on the discovery port's number, for this PC to download its share itself
            # or to run the model.
            try:
                closers.append(FetchServer((host, discovery_port(port)), rpc_cache_dir(), allowed, log,
                                           others=others, fetches=bool(fetch)).start())
            except OSError as e:
                log(f"note: this PC cannot be asked to download weights or to run a model itself ({e}); "
                    "the main PC sends the weights and runs the model")
        if not is_loopback(host):
            log("(Windows may ask whether Python may accept connections: allow private networks only)")

            def check() -> None:
                for note in reachability(host=host):
                    log(f"note: {note}")
            # Reading the firewall rules takes a few seconds; the server need not wait for it.
            threading.Thread(target=check, daemon=True).start()
        log("starting: " + " ".join(argv))
        log("Ctrl+C stops it")
        return run(argv, log)
    finally:
        for c in reversed(closers):
            c.close()
