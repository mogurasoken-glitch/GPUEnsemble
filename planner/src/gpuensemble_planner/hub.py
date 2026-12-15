"""Download catalog models from Hugging Face (``gpuensemble-plan pull``).

A catalog entry names a repository (``hf_repo``) and a quantization tag
(``hf_quant``, e.g. ``Q4_K_M`` or ``mxfp4``). The repository's file list
comes from the Hugging Face API, so file names and split parts
(``-00001-of-00003.gguf``) do not have to be written into the catalog.
Downloads resume after an interruption (also by themselves, a few times) and
are checked against the size and SHA-256 that Hugging Face publishes.
"""

from __future__ import annotations

import errno
import hashlib
import http.client
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Callable

HF = "https://huggingface.co"
CHUNK = 8 * 1024 * 1024
RETRIES = 5
_SPLIT = re.compile(r"-\d{5}-of-(\d{5})\.gguf$", re.IGNORECASE)
# Small models that ride along with a big one for faster guessing (multi-token prediction, draft models).
_SIDE_FILE = re.compile(r"(^|[-_.])(mtp|dflash|draft)([-_.]|$)", re.IGNORECASE)


@dataclass
class RemoteFile:
    path: str  # path inside the repository, "/"-separated
    size: int
    sha256: str | None = None


def home_dir() -> str:
    """Where GPUEnsemble keeps models and programs (GPUENSEMBLE_HOME overrides)."""
    if os.environ.get("GPUENSEMBLE_HOME"):
        return os.environ["GPUENSEMBLE_HOME"]
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return os.path.join(os.environ["LOCALAPPDATA"], "GPUEnsemble")
    return os.path.join(os.path.expanduser("~"), ".cache", "gpuensemble")


def models_dir() -> str:
    """Where models are downloaded: GPUENSEMBLE_MODELS (the Windows app's chosen folder), else ``home/models``."""
    if os.environ.get("GPUENSEMBLE_MODELS"):
        return os.environ["GPUENSEMBLE_MODELS"]
    return os.path.join(home_dir(), "models")


def _request(url: str, token: str | None = None, headers: dict[str, str] | None = None) -> urllib.request.Request:
    req = urllib.request.Request(url, headers={"User-Agent": "gpuensemble", **(headers or {})})
    if token:
        # Not sent on to the storage host that Hugging Face redirects downloads to.
        req.add_unredirected_header("Authorization", f"Bearer {token}")
    return req


def list_repo(repo: str, token: str | None = None, opener: Callable = urllib.request.urlopen) -> list[RemoteFile]:
    """Every file in a model repository's main branch, with size and SHA-256."""
    url: str | None = f"{HF}/api/models/{repo}/tree/main?recursive=true"
    files: list[RemoteFile] = []
    while url:
        try:
            with opener(_request(url, token), timeout=60) as r:
                entries = json.load(r)
                link = r.headers.get("Link", "") if getattr(r, "headers", None) else ""
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                raise LookupError(f"{repo}: not found on Hugging Face, or it needs a login "
                                  f"(set HF_TOKEN) (HTTP {e.code})") from e
            raise
        for e in entries:
            if e.get("type") != "file":
                continue
            lfs = e.get("lfs") or {}
            files.append(RemoteFile(e["path"], int(lfs.get("size", e.get("size", 0))), lfs.get("oid")))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return files


def _set_key(path: str) -> str:
    """A file's path with any split suffix removed, so the parts of one model share a key."""
    return _SPLIT.sub(".gguf", path)


def select_gguf(files: list[RemoteFile], quant: str) -> list[RemoteFile]:
    """The GGUF file(s) of one quantization, all split parts in order.

    The tag must appear as a whole word in the file's path (``Q4_K_M`` does
    not match ``IQ4_K_M``; a folder named ``Q4_K_M/`` counts). Among several
    matches the file nearest the top and then the shortest name wins, so
    ``Qwen3-14B-Q4_K_M.gguf`` beats ``Qwen3-14B-UD-Q4_K_M.gguf``. Projector
    files (``mmproj``) and the small models some repositories add for faster
    guessing (``mtp-``, ``dflash-``, ``draft``) are skipped.
    """
    tag = re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9])", re.IGNORECASE)
    sets: dict[str, list[RemoteFile]] = {}
    for f in files:
        name = f.path.rsplit("/", 1)[-1].lower()
        if not name.endswith(".gguf") or "mmproj" in name or _SIDE_FILE.search(name):
            continue
        if not tag.search(f.path[: -len(".gguf")]):
            continue
        sets.setdefault(_set_key(f.path), []).append(f)
    if not sets:
        raise LookupError(f"no {quant} .gguf file found")
    key = min(sets, key=lambda k: (k.count("/"), len(k), k))
    parts = sorted(sets[key], key=lambda f: f.path)
    m = _SPLIT.search(parts[0].path)
    if m and len(parts) != int(m.group(1)):
        raise LookupError(f"{key}: found {len(parts)} of {int(m.group(1))} parts")
    return parts


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _progress(done: int, total: int, started: float, name: str, say: Callable[[str], None] = _say) -> None:
    elapsed = max(time.monotonic() - started, 1e-6)
    rate = done / elapsed
    eta = (total - done) / rate if rate > 0 else 0
    say(f"  {name}: {done / 1024**3:6.2f} / {total / 1024**3:.2f} GiB  "
        f"{rate / 1e6:6.1f} MB/s  about {eta / 60:.0f} min left")


def _hash_file(path: str, h) -> None:
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    _hash_file(path, h)
    return h.hexdigest()


def _fetch(url: str, part: str, size: int, token: str | None, opener: Callable, state: list,
           report_every: float, name: str, say: Callable[[str], None] = _say) -> None:
    """Append the rest of ``url`` to ``part``. ``state[0]`` is a SHA-256 of what ``part``
    holds; it is kept in step with the file even when this fails half way."""
    have = os.path.getsize(part) if os.path.exists(part) else 0
    headers = {"Range": f"bytes={have}-"} if have else {}
    with opener(_request(url, token, headers), timeout=60) as r:
        if have and getattr(r, "status", 200) != 206:
            have = 0  # the server ignored the range: start over
            state[0] = hashlib.sha256()
        h = state[0]
        started = last = time.monotonic()
        start_have = have
        with open(part, "ab" if have else "wb") as f:
            while chunk := r.read(CHUNK):
                f.write(chunk)
                h.update(chunk)
                have += len(chunk)
                now = time.monotonic()
                if now - last >= report_every:
                    _progress(have - start_have, size - start_have, started, name, say)
                    last = now


def _retryable(e: Exception) -> bool:
    if isinstance(e, urllib.error.HTTPError):
        return e.code >= 500 or e.code == 429
    if getattr(e, "errno", None) == errno.ENOSPC:
        return False
    return isinstance(e, (urllib.error.URLError, OSError, http.client.HTTPException))


# ---------------------------------------------------------------- one download of a file at a time

# A models folder may be a shared folder that several PCs use (decided 2026-12-08: the user can point
# every PC's models folder at one share so that a model is downloaded once). Two PCs that want the same
# model at once would then both write ``dest.part``. So the PC that downloads a file holds
# ``dest.lock`` (made with O_EXCL, which a Windows share also makes atomic) and touches it every
# LOCK_BEAT seconds; another PC waits for the file. A lock that nobody touches for LOCK_STALE
# seconds, as this PC's own clock counts them (the PCs' clocks may differ), was left by a PC that
# stopped or crashed, and is taken over.
LOCK_BEAT = 20.0
LOCK_STALE = 120.0
LOCK_POLL = 5.0
LOCK_SAY_EVERY = 60.0


def lock_path(dest: str) -> str:
    return dest + ".lock"


def _take_lock(lock: str) -> bool:
    """Make ``lock``; False when another process (on this PC or another) holds it."""
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump({"pc": _pc_name(), "pid": os.getpid(), "since": time.time()}, f)
    return True


def _pc_name() -> str:
    import socket

    try:
        return socket.gethostname()
    except OSError:
        return "?"


def _holder(lock: str) -> dict:
    """What the lock says of its holder ({"pc", "pid"}); {} when it cannot be read."""
    try:
        with open(lock, encoding="utf-8") as f:
            who = json.load(f)
    except (OSError, ValueError):
        return {}
    return who if isinstance(who, dict) else {}


def _left_here(who: dict, alive: Callable[[int], bool]) -> bool:
    """Whether the lock was made by a process of this PC that has ended (it can be taken over at once)."""
    pid = who.get("pid")
    return (who.get("pc") == _pc_name() and isinstance(pid, int) and not isinstance(pid, bool)
            and pid != os.getpid() and not alive(pid))


def _pid_alive(pid: int) -> bool:
    from .childproc import pid_alive

    return pid_alive(pid)


def _stamp(path: str) -> tuple[float, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return st.st_mtime, st.st_size


def _break_stale(lock: str) -> None:
    """Move a stale lock aside; of PCs that find it stale at once, only one rename succeeds."""
    aside = f"{lock}.stale-{os.getpid()}-{time.monotonic_ns()}"
    try:
        os.rename(lock, aside)
    except OSError:
        return
    try:
        os.remove(aside)
    except OSError:
        pass


class _Beat:
    """Touches the lock every LOCK_BEAT seconds while this PC downloads."""

    def __init__(self, lock: str, every: float) -> None:
        import threading

        self.lock = lock
        self.every = every
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self.done.wait(self.every):
            try:
                os.utime(self.lock)
            except OSError:
                pass

    def __enter__(self) -> "_Beat":
        self.thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self.done.set()
        self.thread.join(timeout=5)
        try:
            os.remove(self.lock)
        except OSError:
            pass


def _done(dest: str, size: int) -> bool:
    return os.path.exists(dest) and os.path.getsize(dest) == size


def download(url: str, dest: str, size: int, sha256: str | None = None, token: str | None = None,
             opener: Callable = urllib.request.urlopen, report_every: float = 10.0,
             retries: int = RETRIES, sleep: Callable[[float], None] = time.sleep,
             say: Callable[[str], None] = _say, clock: Callable[[], float] = time.monotonic,
             beat: float = LOCK_BEAT, stale: float = LOCK_STALE, poll: float = LOCK_POLL,
             alive: Callable[[int], bool] = _pid_alive) -> str:
    """Download ``url`` to ``dest`` (see ``_download``) unless another PC or process downloads it now.

    While another one holds ``dest.lock`` this waits for the file to arrive, and returns it then;
    a lock that stays untouched for ``stale`` seconds, or that an ended process of this PC left
    (``alive(pid)`` False), is taken over. ``say`` is called while
    waiting, so a ``say`` that raises ends the wait too.
    """
    if _done(dest, size):
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    lock = lock_path(dest)
    name = os.path.basename(dest)
    seen = None
    since = told = None
    while not _take_lock(lock):
        now = clock()
        stamp = (_stamp(lock), _stamp(dest + ".part"))
        if stamp != seen:
            seen, since = stamp, now
        if _done(dest, size):
            return dest
        who = _holder(lock)
        holder = str(who.get("pc") or "another PC")
        if stamp[0] is not None and _left_here(who, alive):
            say(f"  {name}: an earlier download on this PC stopped half way; continuing it")
            _break_stale(lock)
            continue
        if stamp[0] is not None and now - since >= stale:
            say(f"  {name}: {holder} stopped downloading it {stale:.0f} s ago; this PC takes over")
            _break_stale(lock)
            continue
        if told is None or now - told >= LOCK_SAY_EVERY:
            told = now
            have = _have(dest)
            say(f"  {name}: {holder} is downloading it into this folder "
                f"({have / 1024**3:.1f} of {size / 1024**3:.1f} GiB); waiting for it")
        sleep(poll)
    with _Beat(lock, beat):
        if _done(dest, size):  # it arrived while the lock changed hands
            return dest
        return _download(url, dest, size, sha256, token, opener, report_every, retries, sleep, say)


def _download(url: str, dest: str, size: int, sha256: str | None = None, token: str | None = None,
              opener: Callable = urllib.request.urlopen, report_every: float = 10.0,
              retries: int = RETRIES, sleep: Callable[[float], None] = time.sleep,
              say: Callable[[str], None] = _say) -> str:
    """Download ``url`` to ``dest`` through ``dest.part``, resuming what an earlier attempt left.

    The SHA-256 is computed while the file arrives (on a resume, the part
    already on disk is read once first). A connection that drops is retried
    ``retries`` times in a row without progress before giving up. Progress
    goes to ``say`` (stderr unless given); an exception it raises that is not
    an OSError ends the download, and what has arrived stays for a resume.
    """
    if os.path.exists(dest) and os.path.getsize(dest) == size:
        return dest
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    part = dest + ".part"
    name = os.path.basename(dest)
    if os.path.exists(part) and os.path.getsize(part) > size:
        os.remove(part)
    state = [hashlib.sha256()]
    if os.path.exists(part):
        say(f"  {name}: resuming after {os.path.getsize(part) / 1024**3:.2f} GiB")
        if sha256:
            _hash_file(part, state[0])
    failures = 0
    while (have := os.path.getsize(part) if os.path.exists(part) else 0) < size or not os.path.exists(part):
        try:
            _fetch(url, part, size, token, opener, state, report_every, name, say)
        except Exception as e:  # noqa: BLE001 - sorted by _retryable
            if not _retryable(e):
                raise
            now_have = os.path.getsize(part) if os.path.exists(part) else 0
            failures = 0 if now_have > have else failures + 1
            if failures > retries:
                raise OSError(f"{name}: download failed ({e}); run pull again to resume") from e
            say(f"  {name}: connection lost ({e}); retrying")
            sleep(min(2 ** failures, 30))
            continue
        if os.path.getsize(part) == have:
            failures += 1  # the server sent nothing new
            if failures > retries:
                break
    got_size = os.path.getsize(part)
    if got_size != size:
        if got_size > size:
            os.remove(part)
        raise OSError(f"{name}: got {got_size} bytes, expected {size}; run pull again")
    got = state[0].hexdigest()
    if sha256 and got != sha256:
        os.remove(part)
        raise OSError(f"{name}: SHA-256 mismatch ({got} != {sha256}); "
                      "the download was removed, run pull again")
    if sha256:
        say(f"  {name}: SHA-256 matches")
    os.replace(part, dest)
    return dest


def local_path(entry: dict, base: str | None = None) -> str:
    """Folder a catalog model is stored in."""
    return os.path.join(base or models_dir(), entry["hf_repo"].replace("/", "__"))


def source_url(entry: dict, path: str, base: str | None = None) -> str | None:
    """Where a file of a pulled catalog model is on Hugging Face; None if it is not in that model's folder."""
    if "hf_repo" not in entry:
        return None
    try:
        rel = os.path.relpath(os.path.abspath(path), os.path.abspath(local_path(entry, base)))
    except ValueError:
        return None  # Windows: on another drive
    if rel.startswith("..") or os.path.isabs(rel):
        return None
    return f"{HF}/{entry['hf_repo']}/resolve/main/{urllib.parse.quote(rel.replace(os.sep, '/'))}"


def _local_files(folder: str) -> list[RemoteFile]:
    out = []
    for root, _, names in os.walk(folder):
        for n in names:
            full = os.path.join(root, n)
            out.append(RemoteFile(os.path.relpath(full, folder).replace(os.sep, "/"), os.path.getsize(full)))
    return out


def find_local(entry: dict, base: str | None = None) -> str | None:
    """The first .gguf part of a model that was pulled completely, if any (or the file of a model the user
    added from this PC's disk, ``catalogs.add_local``, while it is still there)."""
    if entry.get("path"):
        return entry["path"] if os.path.isfile(entry["path"]) else None
    if "hf_repo" not in entry or "hf_quant" not in entry:
        return None
    folder = local_path(entry, base)
    if not os.path.isdir(folder):
        return None
    try:
        parts = select_gguf(_local_files(folder), entry["hf_quant"])
    except LookupError:
        return None
    return os.path.join(folder, *parts[0].path.split("/"))


def _download_of(path: str) -> str | None:
    """The .gguf a local file belongs to (itself, or what a ``.part`` / ``.lock`` is for), else None."""
    for suffix in (".part", ".lock"):
        if path.lower().endswith(suffix):
            path = path[: -len(suffix)]
            break
    return path if path.lower().endswith(".gguf") else None


def _is_side(path: str) -> bool:
    """A projector or a guessing head (``mmproj``, ``mtp-``, ``dflash-``, ``draft``): not a model by itself."""
    name = path.rsplit("/", 1)[-1].lower()
    return "mmproj" in name or bool(_SIDE_FILE.search(name))


def _download_files(files: list[RemoteFile], quant: str) -> list[RemoteFile]:
    """The local files of one quantization's download, whole or still downloading (``.part``, ``.lock``).

    Chosen as ``select_gguf`` chooses what to download: the tag as a whole word in the path, and among
    several names that fit (``M-Q4_K_M`` and ``M-UD-Q4_K_M``) the one nearest the top with the shortest
    name. Only that one set: another variant in the same folder is not this entry's download.
    """
    tag = re.compile(rf"(?<![A-Za-z0-9]){re.escape(quant)}(?![A-Za-z0-9])", re.IGNORECASE)
    sets: dict[str, list[RemoteFile]] = {}
    for f in files:
        gguf = _download_of(f.path)
        if gguf and not _is_side(gguf) and tag.search(gguf[: -len(".gguf")]):
            sets.setdefault(_set_key(gguf), []).append(f)
    if not sets:
        return []
    return sets[min(sets, key=lambda k: (k.count("/"), len(k), k))]


def delete_local(entry: dict, base: str | None = None, keep: list[dict] | None = None) -> tuple[list[str], int]:
    """Delete a downloaded catalog model from the models folder: (paths removed, bytes freed).

    The app had no way to free the disk once a model was downloaded (a 59 GiB model stayed until the user
    found its folder by hand, 2026-12-14). Removed: the .gguf files of the entry's quantization, whole or
    still downloading (``.part``, ``.lock``), and only the one set that the entry downloads
    (``_download_files``): a variant of another name in the same folder stays. The folder's projector and
    guessing heads (``mmproj``, ``mtp``) go too once no model file is left in it, then the folders left
    empty. Files of the ``keep`` entries (other catalog entries stored in the same repository folder,
    another quantization) are never touched: where two tags fit one file (``Q2_K`` also fits
    ``...-UD-Q2_K_XL.gguf``), the file is the download of the longer tag. Nothing that is not a .gguf
    download is touched. A file is removed, never a folder that still holds anything: a folder that is a
    link (a junction to another drive) is not followed out of.
    """
    if "hf_repo" not in entry or "hf_quant" not in entry:
        raise LookupError(f"{entry.get('name', entry.get('id'))} is not a model that GPUEnsemble downloads")
    folder = local_path(entry, base)
    if not os.path.isdir(folder):
        return [], 0
    files = _local_files(folder)
    theirs: set[str] = set()
    for other in keep or []:
        quant = other.get("hf_quant")
        if other.get("hf_repo") == entry["hf_repo"] and quant and len(quant) > len(entry["hf_quant"]):
            theirs.update(f.path for f in _download_files(files, quant))
    mine = _download_files([f for f in files if f.path not in theirs], entry["hf_quant"])

    removed, freed = [], 0

    def remove(f: RemoteFile) -> None:
        nonlocal freed
        full = os.path.join(folder, *f.path.split("/"))
        os.remove(full)
        removed.append(full)
        freed += f.size

    for f in mine:
        remove(f)
    gone = {f.path for f in mine}
    left = [f for f in files if f.path not in gone]
    if mine and not any(_download_of(f.path) and not _is_side(_download_of(f.path)) for f in left):
        for f in left:
            if _download_of(f.path):
                remove(f)
    for root, _, _ in os.walk(folder, topdown=False):
        try:
            if not os.listdir(root):
                os.rmdir(root)  # only an empty folder (a junction left empty: the link goes, its target stays)
        except OSError:
            pass
    return removed, freed


def pull(entry: dict, base: str | None = None, token: str | None = None,
         opener: Callable = urllib.request.urlopen, say: Callable[[str], None] = _say, **download_options) -> str:
    """Download a catalog model (every split part) and return the path of its first part."""
    if entry.get("path") and not os.path.isfile(entry["path"]):
        raise LookupError(f"{entry.get('name', entry.get('id'))}: its file {entry['path']} is no longer there "
                          "(it was added from this PC's disk; add it again from where it is now)")
    if "hf_repo" not in entry or "hf_quant" not in entry:
        raise LookupError(f"{entry.get('name', entry.get('id'))} has no download source in the catalog")
    found = find_local(entry, base)
    if found:
        say(f"{entry['name']}: already downloaded")
        return found
    token = token or os.environ.get("HF_TOKEN") or None
    parts = select_gguf(list_repo(entry["hf_repo"], token, opener), entry["hf_quant"])
    folder = local_path(entry, base)
    os.makedirs(folder, exist_ok=True)
    dests = [os.path.join(folder, *p.path.split("/")) for p in parts]
    total = sum(p.size for p in parts)
    missing = sum(p.size - _have(d) for p, d in zip(parts, dests))
    free = shutil.disk_usage(folder).free
    if missing > free:
        raise OSError(f"{entry['name']} needs {missing / 1024**3:.1f} GiB more but {folder} has "
                      f"{free / 1024**3:.1f} GiB free (set GPUENSEMBLE_HOME or --dir to use another drive)")
    say(f"{entry['name']}: {len(parts)} file(s), {total / 1024**3:.1f} GiB from {HF}/{entry['hf_repo']}")
    for p, d in zip(parts, dests):
        url = f"{HF}/{entry['hf_repo']}/resolve/main/{urllib.parse.quote(p.path)}"
        download(url, d, p.size, p.sha256, token, opener, say=say, **download_options)
    return dests[0]


# ---------------------------------------------------------------- the projector that lets a model see

# Projector precisions in the order they are taken: F16 is what llama.cpp's own repositories ship and
# what most cards run fastest; BF16 next, then the small Q8_0 and the big F32.
_MMPROJ_ORDER = ("f16", "bf16", "q8_0", "f32")


_PROJECTOR = re.compile(r"(?<![a-z0-9])mmproj(?![a-z0-9])")


def is_projector(name: str) -> bool:
    """Whether a file name is a projector's: ``mmproj`` as a word anywhere in it, as in
    ``mmproj-Model-BF16.gguf`` or ``gemma-4-E4B-it-mmproj-BF16.gguf`` (llmfan46, 2026-12-04)."""
    name = name.lower()
    return name.endswith(".gguf") and bool(_PROJECTOR.search(name))


def select_mmproj(files: list[RemoteFile]) -> RemoteFile:
    """A model repository's projector (``mmproj*.gguf``): the file that turns a picture into tokens the
    model reads, given to llama-server as ``--mmproj``. The top folder first, then F16, BF16, Q8_0, F32."""
    found = [f for f in files if is_projector(f.path.rsplit("/", 1)[-1])]
    if not found:
        raise LookupError("no projector (mmproj .gguf) in this repository: the model cannot see pictures")

    def rank(f: RemoteFile) -> tuple:
        name = f.path.rsplit("/", 1)[-1].lower()[: -len(".gguf")]
        kind = next((i for i, k in enumerate(_MMPROJ_ORDER)
                     if re.search(rf"(?<![a-z0-9]){k}(?![a-z0-9])", name)), len(_MMPROJ_ORDER))
        return (f.path.count("/"), kind, len(f.path), f.path)
    return min(found, key=rank)


def find_mmproj(entry: dict, base: str | None = None) -> str | None:
    """The projector of a pulled catalog model on this PC, if it was downloaded."""
    if "hf_repo" not in entry:
        return None
    folder = local_path(entry, base)
    if not os.path.isdir(folder):
        return None
    try:
        f = select_mmproj(_local_files(folder))
    except LookupError:
        return None
    return os.path.join(folder, *f.path.split("/"))


def pull_mmproj(entry: dict, base: str | None = None, token: str | None = None,
                opener: Callable = urllib.request.urlopen, say: Callable[[str], None] = _say,
                confirm: Callable[[str], bool] = lambda question: True) -> str:
    """Download a catalog model's projector into the model's folder (``confirm`` is asked first, with
    its size); LookupError when the repository has none or the download is declined."""
    found = find_mmproj(entry, base)
    if found:
        return found
    if "hf_repo" not in entry:
        raise LookupError(f"{entry.get('name', entry.get('id'))} has no download source in the catalog")
    token = token or os.environ.get("HF_TOKEN") or None
    f = select_mmproj(list_repo(entry["hf_repo"], token, opener))
    if not confirm(f"download the picture reader of {entry.get('name', entry['id'])} "
                   f"({f.size / 1024**3:.2f} GiB) from Hugging Face?"):
        raise LookupError("the picture reader was not downloaded")
    dest = os.path.join(local_path(entry, base), *f.path.split("/"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{HF}/{entry['hf_repo']}/resolve/main/{urllib.parse.quote(f.path)}"
    return download(url, dest, f.size, f.sha256, token, opener, say=say)


def _have(dest: str) -> int:
    """Bytes of ``dest`` already on disk, finished or partial."""
    for path in (dest, dest + ".part"):
        if os.path.exists(path):
            return os.path.getsize(path)
    return 0


# ---------------------------------------------------------------- the head that guesses the next tokens (MTP)

# MTP head precisions in the order they are taken: Q8_0 drafts as well as BF16 at half the size; Q4_K_M
# guesses right a little less often (unsloth's MTP README, 2026-12-04: about 2 points less).
_MTP_ORDER = ("q8_0", "q4_k_m", "bf16")
_MTP = re.compile(r"(?<![a-z0-9])mtp(?![a-z0-9])")


def is_mtp_head(name: str) -> bool:
    """Whether a file name is a separate MTP head (``mtp-Qwen3.8-Flash-Next-Q8_0.gguf``) that llama.cpp
    loads with ``-md``. A "shared" head borrows the model's token table and output from the model file,
    which llama.cpp b12375 cannot do (measured on the E5 2026-11-27: "token_embd not found"), so those
    are left out."""
    name = name.lower()
    return name.endswith(".gguf") and bool(_MTP.search(name)) and "shared" not in name and "dflash" not in name


def select_mtp(files: list[RemoteFile]) -> RemoteFile:
    """A model repository's MTP head: the top folder first, then Q8_0, Q4_K_M, BF16, then the smallest."""
    found = [f for f in files if is_mtp_head(f.path.rsplit("/", 1)[-1])]
    if not found:
        raise LookupError("no MTP head (mtp-*.gguf) in this repository")

    def rank(f: RemoteFile) -> tuple:
        name = f.path.rsplit("/", 1)[-1].lower()[: -len(".gguf")]
        kind = next((i for i, k in enumerate(_MTP_ORDER)
                     if re.search(rf"(?<![a-z0-9]){k}(?![a-z0-9])", name)), len(_MTP_ORDER))
        return (f.path.count("/"), kind, f.size, f.path)
    return min(found, key=rank)


def find_mtp(entry: dict, base: str | None = None) -> str | None:
    """The MTP head of a pulled catalog model on this PC, if it was downloaded."""
    if "hf_repo" not in entry or entry.get("mtp") is False:
        return None
    folder = local_path(entry, base)
    if not os.path.isdir(folder):
        return None
    try:
        f = select_mtp(_local_files(folder))
    except LookupError:
        return None
    return os.path.join(folder, *f.path.split("/"))


def mtp_repo(entry: dict) -> str:
    """The Hugging Face repository that has a catalog model's MTP head: ``"mtp_repo"`` when the catalog
    names one (ggml-org's Qwen4-35B-A3B files have no head; unsloth's repository has one that drafts for
    them), else the model's own repository."""
    return entry.get("mtp_repo") or entry["hf_repo"]


def pull_mtp(entry: dict, base: str | None = None, token: str | None = None,
             opener: Callable = urllib.request.urlopen, say: Callable[[str], None] = _say,
             confirm: Callable[[str], bool] = lambda question: True) -> str:
    """Download a catalog model's MTP head into the model's folder (``confirm`` is asked first, with its
    size); LookupError when the repository has none, the catalog says ``"mtp": false``, or the download
    is declined."""
    found = find_mtp(entry, base)
    if found:
        return found
    if "hf_repo" not in entry:
        raise LookupError(f"{entry.get('name', entry.get('id'))} has no download source in the catalog")
    if entry.get("mtp") is False:
        raise LookupError(f"{entry.get('name', entry['id'])}: the catalog says its MTP head is not used")
    token = token or os.environ.get("HF_TOKEN") or None
    repo = mtp_repo(entry)
    f = select_mtp(list_repo(repo, token, opener))
    if not confirm(f"download the MTP head of {entry.get('name', entry['id'])} "
                   f"({f.size / 1024**3:.2f} GiB) from Hugging Face? It guesses a few tokens ahead and makes "
                   "generating faster"):
        raise LookupError("the MTP head was not downloaded")
    dest = os.path.join(local_path(entry, base), *f.path.split("/"))
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    url = f"{HF}/{repo}/resolve/main/{urllib.parse.quote(f.path)}"
    return download(url, dest, f.size, f.sha256, token, opener, say=say)
