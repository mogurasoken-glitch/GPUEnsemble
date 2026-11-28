"""Set the card with the display to work for a moment every few seconds while tokens are generated.

``cardhold`` keeps a waiting card's clocks up by holding a Vulkan device open on it. That holds a card
without a display; the card that drives the display still falls to a low clock between its short turns
(its own note in ``cardhold`` says so). Measured on the development PC with gpt-oss-120b on its two
cards (engine/README.md, experiment 51): tokens were generated at 8.2-8.7 per second while that card sat
at the low clock and at 9.4-11.0 while it did not, and a small load on it for 300 ms every 3 s, from a
process beside an unchanged llama-server, took the low clock away: 9.3 -> 10.9 tokens/s on short
questions, 10.1 -> 10.9 in a long chat. Every second instead was slower than every 3 s.
From ``up --kick-clocks`` (experiment 52): 8.6 -> 10.9-11.3 on short questions, 9.4-9.7 -> 11.2 in a long chat.

This module is that small load. It runs as a process of its own (``python -m
gpuensemble_planner.cardkick``, or ``command``'s form), so that nothing it does can stop ``up``: it loads the ggml libraries
of the installed llama.cpp, opens the card there and multiplies a 512 x 512 matrix by itself for
``work_ms``, every ``every_ms``. It costs about 170 MiB of the card's memory (a CUDA context of its
own) and about 8 W while tokens are generated. With ``--busy-url`` it works only while that
llama-server says a slot is processing, and rests otherwise.

``up`` starts it by itself when part of the model is computed by the CPU (``cards_for``): only then does
a card wait long enough to fall. With the whole model on the cards they work all the time, and the load
changes nothing (experiment 53: Qwen3.8 27B on the same two cards, 24.7 tokens/s with and without it).
The plan is then made with ``MEMORY_BYTES`` less on that card (``with_room``).
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from dataclasses import replace
from typing import Callable

from .devices import Device
from .plan import Plan

WORK_MS = 300
EVERY_MS = 3000
SIZE = 512
# What the process takes of the card: a CUDA context of its own and the kernel. Measured 153-172 MiB
# (experiments 51-53).
MEMORY_BYTES = 176 * 2**20
_GGML_TYPE_F32 = 0
_P = ctypes.c_void_p
_SZ = ctypes.c_size_t


def parse_display(out: str) -> list[int]:
    """nvidia-smi indices of the cards with a display, from
    ``nvidia-smi --query-gpu=index,display_mode,display_active --format=csv,noheader``.

    A card counts when either says Enabled: ``display_active`` turns to Disabled while the monitor
    sleeps, and the card falls to the low clock then just the same (experiment 52)."""
    cards: list[int] = []
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2 and parts[0].isdigit() and any(x.lower() == "enabled" for x in parts[1:]):
            cards.append(int(parts[0]))
    return cards


def display_cards() -> list[int]:
    """nvidia-smi indices of this PC's cards that drive a display (none when nvidia-smi cannot say)."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return []
    try:
        out = subprocess.run([exe, "--query-gpu=index,display_mode,display_active", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_display(out)


def cards_for(plan: Plan, devices: list[Device], mode: str = "auto",
              displays: Callable[[], list[int]] | None = None, platform: str | None = None) -> list[int]:
    """nvidia-smi indices of the cards ``up`` kicks while it runs ``plan``.

    They are the held cards (``cardhold.cards_to_hold``) that drive a display. ``mode`` "auto" kicks them
    only when the CPU computes part of the model (layers or experts in RAM), "on" whenever one is held,
    "off" never. Windows only, like the hold.
    """
    if mode == "off" or (platform or sys.platform) != "win32":
        return []
    if mode != "on" and not (plan.cpu_layers or plan.expert_ram_bytes):
        return []
    from .cardhold import cards_to_hold
    held = cards_to_hold(plan, devices)
    if not held:
        return []
    return sorted(set(held) & set((displays or display_cards)()))


def with_room(devices: list[Device], cards: list[int]) -> list[Device]:
    """``devices`` with ``MEMORY_BYTES`` kept free on each of this PC's ``cards`` (nvidia-smi indices)."""
    names = {f"CUDA{i}" for i in cards}
    return [replace(d, reserve_bytes=d.reserve_bytes + MEMORY_BYTES)
            if not d.is_remote and d.llama_device in names else d for d in devices]


def slots_busy(body: str) -> bool | None:
    """Whether a llama-server ``/slots`` answer shows a slot at work; None when it does not say."""
    try:
        slots = json.loads(body)
    except ValueError:
        return None
    if not isinstance(slots, list):
        return None
    seen = False
    for slot in slots:
        if isinstance(slot, dict) and "is_processing" in slot:
            seen = True
            if slot["is_processing"]:
                return True
    return False if seen else None


def server_busy(url: str, opener: Callable[[str], str] | None = None) -> bool | None:
    """Whether the llama-server at ``url`` is generating now; None when it cannot be asked."""
    def get(u: str) -> str:
        with urllib.request.urlopen(u, timeout=2) as r:
            return r.read().decode("utf-8", "replace")

    try:
        return slots_busy((opener or get)(url.rstrip("/") + "/slots"))
    except (OSError, ValueError):
        return None


class _InitParams(ctypes.Structure):  # ggml_init_params
    _fields_ = [("mem_size", _SZ), ("mem_buffer", _P), ("no_alloc", ctypes.c_bool)]


def _libraries(bin_dir: str) -> list[ctypes.CDLL]:
    """The ggml libraries of the llama.cpp in ``bin_dir``."""
    if sys.platform == "win32":
        os.add_dll_directory(bin_dir)
        names = ["ggml-base.dll", "ggml.dll"]
    else:
        names = ["libggml-base.so", "libggml.so"]
    return [ctypes.CDLL(os.path.join(bin_dir, n)) for n in names]


def _function(libs: list[ctypes.CDLL], name: str, restype, *argtypes):
    for lib in libs:
        try:
            fn = getattr(lib, name)
        except AttributeError:
            continue
        fn.restype, fn.argtypes = restype, list(argtypes)
        return fn
    raise OSError(f"this llama.cpp's ggml has no {name}")


def kick(bin_dir: str, device: str, work_ms: int = WORK_MS, every_ms: int = EVERY_MS, size: int = SIZE,
         busy: Callable[[], bool | None] | None = None, stop: Callable[[], bool] | None = None,
         log: Callable[[str], None] | None = None) -> tuple[int, int]:
    """Work on ``device`` (ggml's name for it, "CUDA0") for ``work_ms`` every ``every_ms`` until ``stop()``.

    ``busy()`` False rests a round (None, "cannot say", works). Returns (rounds worked, products computed).
    Raises OSError when the libraries, the device or its memory cannot be had.
    """
    libs = _libraries(bin_dir)
    f = lambda name, restype, *argtypes: _function(libs, name, restype, *argtypes)  # noqa: E731
    # ggml looks for its backends (ggml-cuda) beside the program and in the working folder only; the
    # program here is python, so it is told the folder
    try:
        f("ggml_backend_load_all_from_path", None, ctypes.c_char_p)(os.fsencode(bin_dir))
    except OSError:
        f("ggml_backend_load_all", None)()
    dev = f("ggml_backend_dev_by_name", _P, ctypes.c_char_p)(device.encode())
    if not dev:
        raise OSError(f"ggml shows no device {device}")
    backend = f("ggml_backend_dev_init", _P, _P, ctypes.c_char_p)(dev, None)
    if not backend:
        raise OSError(f"{device} cannot be opened")
    ctx = galloc = None
    try:
        overhead = f("ggml_tensor_overhead", _SZ)() * 8 + f("ggml_graph_overhead", _SZ)()
        ctx = f("ggml_init", _P, _InitParams)(_InitParams(overhead, None, True))
        if not ctx:
            raise OSError("ggml_init failed")
        a = f("ggml_new_tensor_2d", _P, _P, ctypes.c_int, ctypes.c_int64, ctypes.c_int64)(ctx, _GGML_TYPE_F32, size, size)
        f("ggml_set_input", None, _P)(a)
        b = f("ggml_mul_mat", _P, _P, _P, _P)(ctx, a, a)
        f("ggml_set_output", None, _P)(b)
        graph = f("ggml_new_graph", _P, _P)(ctx)
        f("ggml_build_forward_expand", None, _P, _P)(graph, b)
        galloc = f("ggml_gallocr_new", _P, _P)(f("ggml_backend_get_default_buffer_type", _P, _P)(backend))
        if not f("ggml_gallocr_alloc_graph", ctypes.c_bool, _P, _P)(galloc, graph):
            raise OSError(f"no memory for the kernel on {device}")
        zeros = (ctypes.c_float * (size * size))()
        f("ggml_backend_tensor_set", None, _P, _P, _SZ, _SZ)(a, zeros, 0, f("ggml_nbytes", _SZ, _P)(a))
        compute = f("ggml_backend_graph_compute", ctypes.c_int, _P, _P)
        synchronize = f("ggml_backend_synchronize", None, _P)
        if log:
            log(f"{device} works {work_ms} ms every {every_ms} ms" + (" while tokens are generated" if busy else ""))
        rounds = products = 0
        while not (stop and stop()):
            work = busy is None or busy() is not False  # asked first: the question itself can take seconds
            start = time.monotonic()
            if work:
                while (time.monotonic() - start) * 1000 < work_ms and not (stop and stop()):
                    if compute(backend, graph) != 0:
                        raise OSError(f"the kernel failed on {device}")
                    synchronize(backend)
                    products += 1
                rounds += 1
            while (time.monotonic() - start) * 1000 < every_ms and not (stop and stop()):
                time.sleep(0.02)
        return rounds, products
    finally:
        if galloc:
            f("ggml_gallocr_free", None, _P)(galloc)
        if ctx:
            f("ggml_free", None, _P)(ctx)
        f("ggml_backend_free", None, _P)(backend)


def command(python: str, bin_dir: str, device: str, busy_url: str | None = None,
            work_ms: int = WORK_MS, every_ms: int = EVERY_MS) -> list[str]:
    """The command line of the process that kicks ``device``."""
    # Not ``-m``: an embedded Python (a ._pth file beside it) ignores PYTHONPATH, so a child started
    # with ``-m`` cannot find this package when ``up`` itself found it through a path set at start.
    # The child is told where the package lies instead.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    boot = (f"import sys, runpy; sys.path.insert(0, {root!r}); "
            "runpy.run_module('gpuensemble_planner.cardkick', run_name='__main__', alter_sys=True)")
    args = [python, "-c", boot, "--bin", bin_dir, "--device", device,
            "--work-ms", str(work_ms), "--every-ms", str(every_ms)]
    if busy_url:
        args += ["--busy-url", busy_url]
    return args


def start_for(held: list[int], bin_dir: str, url: str, log: Callable[[str], None],
              spawn: Callable | None = None, displays: Callable[[], list[int]] | None = None) -> list:
    """Start a kicking process for each held card (nvidia-smi indices) that drives a display.

    ``url`` is the llama-server whose slots say when tokens are generated. Returns the processes
    (``stop`` ends them); none when no held card has a display or the process cannot be started.
    """
    if spawn is None:
        from .childproc import spawn
    procs = []
    for index in sorted(set(held) & set((displays or display_cards)())):
        device = f"CUDA{index}"
        try:
            proc, _guard = spawn(command(sys.executable, bin_dir, device, busy_url=url),
                                 env=dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID"))
        except OSError as e:
            log(f"note: {device} (the card with the display) may lower its clocks between its turns (could not "
                f"start the process that keeps it awake: {e})")
            continue
        procs.append(proc)
        log(f"note: {device} drives the display: it works for {WORK_MS} ms every {EVERY_MS / 1000:g} s while tokens "
            "are generated, so that its clocks stay up (about 170 MiB of its memory, counted in the plan; "
            "`--no-kick-clocks` leaves it to the driver)")
    return procs


def stop(procs: list) -> None:
    for proc in procs:
        try:
            proc.terminate()
            proc.wait(timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="gpuensemble_planner.cardkick", description=__doc__.split("\n\n")[0])
    p.add_argument("--bin", required=True, help="folder of the installed llama.cpp (its ggml libraries)")
    p.add_argument("--device", required=True, help="ggml's name of the card, e.g. CUDA0")
    p.add_argument("--work-ms", type=int, default=WORK_MS)
    p.add_argument("--every-ms", type=int, default=EVERY_MS)
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--busy-url", help="work only while this llama-server says a slot is processing")
    p.add_argument("--seconds", type=float, default=0, help="stop after this long (0: until stopped)")
    args = p.parse_args(argv)
    if args.work_ms < 1 or args.every_ms < args.work_ms or args.size < 16:
        p.error("need --work-ms >= 1, --every-ms >= --work-ms, --size >= 16")
    began = time.monotonic()
    busy = (lambda: server_busy(args.busy_url)) if args.busy_url else None
    stop = (lambda: time.monotonic() - began >= args.seconds) if args.seconds > 0 else None
    say = lambda text: print(f"cardkick: {text}", file=sys.stderr, flush=True)  # noqa: E731
    try:
        # the backend's own libraries (CUDA's) lie in that folder too, and Windows looks in the working folder
        os.chdir(args.bin)
        rounds, products = kick(args.bin, args.device, args.work_ms, args.every_ms, args.size, busy, stop, say)
    except KeyboardInterrupt:
        return 0
    except OSError as e:
        say(str(e))
        return 1
    say(f"{rounds} rounds, {products} products in {time.monotonic() - began:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
