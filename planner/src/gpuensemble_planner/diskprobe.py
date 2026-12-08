"""How fast the drive with a model file reads it, for plans that leave experts in the file.

Fortissimo mode may keep a MoE model's experts that fit neither on the cards nor in RAM in the
memory-mapped model file (``plan``: "Experts left in the model file"). Every token then reads some
of them from the drive, so the plan needs the drive's rate: a hard disk gives a hundredth of what
an NVMe SSD does, and such a plan is only worth making on a fast drive.

``read_rate`` measures it with a short read of the file itself: ``BLOCKS`` blocks of ``BLOCK``
bytes at places spread over the file, from ``THREADS`` threads at once (llama.cpp's threads fault
their experts in side by side), past the system's file cache (Windows FILE_FLAG_NO_BUFFERING, Linux
O_DIRECT), so that a file read a moment ago does not look like a fast drive. It reads 96 MiB: under
a second on an SSD, a few seconds on a hard disk (``TIME_LIMIT`` stops it there).

Pages of a mapped file come in more slowly than such reads: the system brings them in a few at a
time, between the CPU's work. ``mapped_rate`` is the share that DeepSeek V4.1 Flash showed on the
development PC (benchmarks/fortissimo-one-pc.md).

A model in several files is probed in its largest one (``largest_part``): the first part of a split
model may hold only the header, a few MiB, and a read that short says little about the drive.
"""

from __future__ import annotations

import os
import sys
import threading
import time

BLOCK = 1 << 20
BLOCKS = 96
THREADS = 8
TIME_LIMIT = 6.0  # seconds; a drive this slow is of no use to such a plan anyway
# Mapped pages of experts came in at this share of the probe's rate (see the module's text). On the
# development PC the probe gave 2.6 GB/s, and the time per generated token grew by 0.78 s per GiB that
# the token read from the drive (five answers of DeepSeek V4.1 Flash, 0.06 to 0.24 GiB a token): 1.37 GB/s.
MAPPED_SHARE = 0.5


def mapped_rate(probe_rate: float | None) -> float:
    """Bytes/s at which experts in a mapped model file come in from a drive with this ``read_rate``."""
    return (probe_rate or 0.0) * MAPPED_SHARE


def _offsets(size: int, blocks: int = BLOCKS, block: int = BLOCK) -> list[int]:
    """Block-aligned places spread evenly over a file of ``size`` bytes (fewer for a small file)."""
    whole = size // block
    if whole <= 0:
        return []
    n = min(blocks, whole)
    return [(i * whole // n) * block for i in range(n)]


def _reader(path: str):
    """A function ``read(offset) -> bytes read`` that reads one block past the file cache, and one
    that closes it; None when this system offers no such read for the file."""
    if sys.platform == "win32":
        return _windows_reader(path)
    return _posix_reader(path)


def _posix_reader(path: str):
    import mmap

    flag = getattr(os, "O_DIRECT", None)
    if flag is None:
        return None
    try:
        fd = os.open(path, os.O_RDONLY | flag)
    except OSError:
        return None
    local = threading.local()

    def read(offset: int) -> int:
        buf = getattr(local, "buf", None)
        if buf is None:
            buf = local.buf = mmap.mmap(-1, BLOCK)  # page-aligned, as O_DIRECT asks
        return os.preadv(fd, [buf], offset)

    return read, lambda: os.close(fd)


def _windows_reader(path: str):
    import ctypes
    from ctypes import wintypes

    GENERIC_READ = 0x80000000
    SHARE_ALL = 0x7
    OPEN_EXISTING = 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    FILE_FLAG_RANDOM_ACCESS = 0x10000000
    MEM_COMMIT_RESERVE = 0x3000
    PAGE_READWRITE = 0x04
    INVALID = wintypes.HANDLE(-1).value

    class OVERLAPPED(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p),
                    ("Offset", wintypes.DWORD), ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateFileW.restype = wintypes.HANDLE
    k.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                              wintypes.DWORD, wintypes.HANDLE]
    k.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD),
                           ctypes.POINTER(OVERLAPPED)]
    k.VirtualAlloc.restype = ctypes.c_void_p
    k.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k.CloseHandle.argtypes = [wintypes.HANDLE]

    handle = k.CreateFileW(path, GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING,
                           FILE_FLAG_NO_BUFFERING | FILE_FLAG_RANDOM_ACCESS, None)
    if not handle or handle == INVALID:
        return None
    local = threading.local()

    def read(offset: int) -> int:
        buf = getattr(local, "buf", None)
        if buf is None:
            # (page-aligned, as an unbuffered read asks; freed with the process: 8 MiB in all)
            buf = local.buf = k.VirtualAlloc(None, BLOCK, MEM_COMMIT_RESERVE, PAGE_READWRITE)
            if not buf:
                raise OSError("VirtualAlloc failed")
        at = OVERLAPPED(None, None, offset & 0xFFFFFFFF, offset >> 32, None)
        got = wintypes.DWORD(0)
        if not k.ReadFile(handle, buf, BLOCK, ctypes.byref(got), ctypes.byref(at)):
            raise OSError(f"ReadFile failed ({ctypes.get_last_error()})")
        return got.value

    return read, lambda: k.CloseHandle(handle)


def read_rate(path: str, reader=_reader, clock=time.monotonic) -> float | None:
    """Bytes/s the drive gives for reads spread over the file at ``path``, or None when it cannot be
    measured (no such file, a file smaller than a block, or no read past the file cache here)."""
    try:
        offsets = _offsets(os.path.getsize(path))
    except OSError:
        return None
    if not offsets:
        return None
    opened = reader(path)
    if opened is None:
        return None
    read, close = opened
    lock = threading.Lock()
    todo = iter(offsets)
    done = [0]
    start = clock()

    def work() -> None:
        while True:
            with lock:
                offset = next(todo, None)
                if offset is None or clock() - start > TIME_LIMIT:
                    return
            try:
                got = read(offset)
            except OSError:
                return
            with lock:
                done[0] += got

    try:
        threads = [threading.Thread(target=work, daemon=True) for _ in range(min(THREADS, len(offsets)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        seconds = clock() - start
    finally:
        close()
    if done[0] <= 0 or seconds <= 0:
        return None
    return done[0] / seconds


def largest_part(path: str) -> str:
    """The largest file of the model at ``path`` (``path`` itself for a model in one file)."""
    from .gguf import GGUFError, split_parts

    try:
        parts = split_parts(path)
    except GGUFError:  # (a part is missing: the model's own reading says so)
        return path
    best, size = path, -1
    for part in parts:
        try:
            n = os.path.getsize(part)
        except OSError:
            continue
        if n > size:
            best, size = part, n
    return best


def largest_gguf(folder: str, limit: int = 2000) -> str | None:
    """The largest .gguf file under ``folder`` (at most ``limit`` files are looked at), for probing the
    drive models are kept on before a model is chosen."""
    best, size, seen = None, 0, 0
    for root, _dirs, files in os.walk(folder):
        for name in files:
            seen += 1
            if seen > limit:
                return best
            if not name.lower().endswith(".gguf"):
                continue
            path = os.path.join(root, name)
            try:
                n = os.path.getsize(path)
            except OSError:
                continue
            if n > size:
                best, size = path, n
    return best
