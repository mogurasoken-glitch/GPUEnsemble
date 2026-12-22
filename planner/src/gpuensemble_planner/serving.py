"""Run a whole model on the PC whose cards hold all of it, and use it from the main PC.

A model that fits on another PC's cards alone is planned onto them, and the
main PC then adds nothing but the network: with llama.cpp's RPC every token
waits for a round trip and for the logits to come back. Measured between two
sites (benchmarks/phase2c-three-cards.md), Qwen3-32B on an RTX 4090 ran at
25.2-25.95 tokens/s started on the main PC and at 41.4-41.5 started on the
4090's PC.

So ``up`` on the main PC asks such a PC to start the model itself. A worker
started with ``--serve`` takes the request on the port that also takes the
requests to download weights (the worker's port + 1, TCP), from an address
it lets in::

    {"gpuensemble": "serve", "v": 1, "model": "qwen3-32b", "ctx": 8192}

It downloads the model if it does not have it, plans it on its own cards,
starts llama-server on 127.0.0.1, and puts a gate in front of it (the
worker's port + 2) that lets in only the PC that asked. It answers in lines
of JSON: ``{"log": "..."}`` for each line of its progress and of
llama-server's output, ``{"ready": true, "port": N}`` once the model answers,
and ``{"stopped": code}`` or ``{"error": "..."}`` at the end.
A request may add ``"see": true``: the model then also reads pictures (llama-server with its
projector, ``--mmproj``, downloaded from the model's repository like the model), and
the ready line says ``"see": true`` when it does. An older worker ignores the key and
says nothing, so the main PC knows the model there does not read pictures.
A request may instead add ``"kind": "image"`` or ``"kind": "video"`` with a model id of the
picture or video list (``imagegen``): the worker then runs that model's server (sd-server, or
ComfyUI for MiniMax H3) on its largest card, behind the same gate, so a conductor-mode team
on the main PC can have its picture or video member here (``launch_media``). An older worker
does not know the key and answers that the id is not in its catalog. A request for a language model
may add ``"source": {"hf_repo": "maker/repo-GGUF", "hf_quant": "Q4_K_M", "name": "..."}``: where the
model came from on the main PC's list (``source_of``). A worker whose own list does not have the id
(a model the user added on the main PC only, or a newer checked list there) then downloads it from that
Hugging Face repository like a model of its own list, instead of refusing; it never uses the source for
an id its own list has. An older worker ignores the key. The connection
stays open while the model runs: when the main PC closes it (``up`` stopped)
or goes away, the worker stops llama-server and frees the cards.

The main PC listens where the user expects the API (127.0.0.1:8080) and
passes every connection on to that gate, so a chat program sees no
difference. The text of the answer crosses the network once, as it is
written; nothing waits for the network per token.

What a main PC can ask for is narrow on purpose: a model by its id in the
worker's own catalog, which the worker downloads from the place its catalog
names, and a context size. It cannot name a file, an address to download
from, or arguments for llama-server.
"""

from __future__ import annotations

import json
import os
import re
import select
import socket
import threading
import time
from dataclasses import replace
from typing import Callable

from . import hub
from .devices import Device, available_ram_bytes, detect_host, ram_for_weights_now
from .gate import Gate, keep_alive, parse_allowed, reached_itself
from .gguf import read_model
from .llamabin import current
from .llamacpp import LineLog, llama_command, reader_args, run
from .model import profile_from_gguf
from .plan import make_plan
from .catalogs import mine_path
from .recommend import load_catalog

MAGIC = "gpuensemble"
VERSION = 1
API_PORT_OFFSET = 2
MIN_CTX, MAX_CTX = 256, 1 << 20
STALL = 300.0  # seconds without a word from the other PC before the main PC stops waiting for it to start
_ID = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_REPO = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_QUANT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$")
SOURCE_NAME_MAX = 120


def api_port(rpc_port: int) -> int:
    """Where a worker's gate for llama-server's API listens."""
    return rpc_port + API_PORT_OFFSET


class Stopped(Exception):
    """The PC that asked went away or said stop."""


MEDIA_KINDS = ("image", "video")


def request_kind(request: dict) -> str | None:
    """"image" or "video" for a picture or video member, None for a language model; ValueError otherwise."""
    kind = request.get("kind")
    if kind is None or kind in MEDIA_KINDS:
        return kind
    raise ValueError("the request names a kind of model this PC does not run")


def source_of(entry: dict | None) -> dict | None:
    """What a main PC tells a worker about where a catalog model comes from (the request's ``"source"``):
    its Hugging Face repository and quantization, and its name. None for a model without one (added
    from this PC's disk: the other PC cannot reach that file)."""
    if not entry or entry.get("path"):
        return None
    repo, quant = entry.get("hf_repo"), entry.get("hf_quant")
    if not isinstance(repo, str) or not isinstance(quant, str) or not _REPO.match(repo) or not _QUANT.match(quant):
        return None
    name = entry.get("name")
    return {"hf_repo": repo, "hf_quant": quant, **({"name": name} if isinstance(name, str) and name else {})}


def request_source(request: dict) -> dict | None:
    """The request's ``"source"`` when it is well formed (a Hugging Face repository and quantization, and
    a plain name), else None: a worker then only uses its own list, as before."""
    source = request.get("source")
    if not isinstance(source, dict):
        return None
    repo, quant = source.get("hf_repo"), source.get("hf_quant")
    if not isinstance(repo, str) or not isinstance(quant, str) or not _REPO.match(repo) or not _QUANT.match(quant):
        return None
    name = source.get("name")
    name = "".join(c for c in name if c.isprintable())[:SOURCE_NAME_MAX].strip() if isinstance(name, str) else ""
    return {"hf_repo": repo, "hf_quant": quant, "name": name or f"{repo.rsplit('/', 1)[-1]} {quant}"}


def parse_request(request: dict) -> tuple[str, int]:
    """The model id and context a request asks for; ValueError says what is wrong with it."""
    if request.get(MAGIC) != "serve" or request.get("v") != VERSION:
        raise ValueError("not a serve request of this version")
    model, ctx = request.get("model"), request.get("ctx")
    if not isinstance(model, str) or not _ID.match(model):
        raise ValueError("the request needs a model id from the catalog")
    if not isinstance(ctx, int) or isinstance(ctx, bool) or not MIN_CTX <= ctx <= MAX_CTX:
        raise ValueError(f"the request needs a context size from {MIN_CTX} to {MAX_CTX}")
    return model, ctx


# --- the worker's side -------------------------------------------------------

def launch(model_id: str, ctx: int, port: int, log: LineLog, stop: threading.Event,
           on_ready: Callable[[str, int], None], devices: Callable[[], list[Device]],
           catalog: str | None = None, base: str | None = None,
           host_of: Callable = detect_host, install: Callable = lambda log: current(log),
           find: Callable = hub.find_local, pull: Callable = hub.pull,
           load: Callable = lambda path: profile_from_gguf(read_model(path)), start: Callable = run,
           see: bool = False, projector: Callable = hub.pull_mmproj, kind: str | None = None,
           media: Callable | None = None, engine: str = "llama.cpp",
           own: Callable | None = None, source: dict | None = None) -> int:
    """Download, plan and run ``model_id`` on this PC's ``devices()`` with llama-server on 127.0.0.1:``port``.

    Returns llama-server's exit code (130 once ``stop`` is set). Raises
    LookupError for a model this PC's catalog does not have and RuntimeError
    when it does not fit on the cards (MoE experts may stay in RAM); the main PC then starts the
    model itself, with these cards over RPC as before.

    With ``see`` the model also reads pictures: its projector is found or downloaded
    (``projector``), the first card keeps room for it, and ``on_ready`` is called with
    ``see=True``. Without a projector the model runs as before and says so in the log.

    With ``kind`` ("image" or "video") ``model_id`` is a picture or video model, run by ``media``
    (``launch_media`` by default) instead.

    With ``source`` (``request_source``: where the model comes from on the main PC's list) a model
    this PC's catalog does not have is downloaded from that repository instead of refused.

    With ``engine`` "auto" or "own" (a main PC that runs its team with ``--engine auto``) GPUEnsemble's own
    engine runs the model when it takes it on these cards (``own_member``, or ``own``: ``own(model, cards,
    ctx, host, log)`` returns ``(exe, command)`` or None); llama.cpp otherwise, and always for a model
    that reads pictures.
    """
    if kind is not None:
        return (media or launch_media)(model_id, kind, port, log, stop, on_ready, devices, base=base)
    entry = next((e for e in load_catalog(catalog) if e.get("id") == model_id), None)
    if entry is None and source is not None:
        entry = {"id": model_id, **source}
        log.say(f"{model_id} is not in this PC's catalog; taking it from {source['hf_repo']} "
                f"({source['hf_quant']}), as the PC that asked names it")
    if entry is None:
        # where it looked: on 2026-12-21 the entry had been written into another program's private copy of
        # the folder (a Windows app package redirects what its processes write under AppData)
        where = catalog or mine_path()
        raise LookupError(f"{model_id} is not in this PC's catalog (its GPUEnsemble may be an older version, "
                          f"or the model was added somewhere else than {where})")

    def say(text: str) -> None:
        if stop.is_set():
            raise Stopped()  # ends a download; what has arrived stays for the next time
        log.say(text)

    path = find(entry, base)
    if path is None:
        path = pull(entry, base=base, say=say)
    mmproj = None
    if see:
        try:
            mmproj = projector(entry, base=base, say=say)
        except (LookupError, OSError) as e:
            say(f"{entry['name']} runs without reading pictures ({e})")
    inst = install(log.say)
    cards = devices()
    host = host_of(None)
    host.expert_path = "cpu"  # the plan is carried out by llama.cpp
    host.ram_bytes = ram_for_weights_now(host.ram_bytes, available_ram_bytes())
    model = load(path)
    if mmproj and cards:
        from .conductor import PROJECTOR_WORK_BYTES, plan_with_projector
        room = os.path.getsize(mmproj) + PROJECTOR_WORK_BYTES
        # the room on the card llama.cpp loads the projector on: the plan's first
        plan, cards = plan_with_projector(lambda g: make_plan(model, g, host, context=ctx), cards, room)
    else:
        plan = make_plan(model, cards, host, context=ctx)
    # MoE experts may stay in this PC's RAM and run on its CPU (a laptop with a 4 GB card and 64 GB
    # of RAM, decided 2026-12-02); whole layers on the CPU are too slow for a member.
    if plan.cpu_layers:
        raise RuntimeError(f"{entry['name']} does not fit on this PC right now "
                           f"({plan.cpu_layers} layers would run on its CPU)")
    command = llama_command(plan, model, cards, tool="server", threads=host.threads, ram_bytes=host.ram_bytes)
    used = [s for s in plan.stages if s.n_layers]
    in_ram = f" with {plan.expert_ram_bytes / 2**30:.1f} GiB of experts in RAM" if plan.expert_ram_bytes else ""
    say(f"{entry['name']} on {len(used)} GPU(s) of this PC{in_ram}, context {ctx}: "
        f"estimated {plan.tokens_per_second:.1f} tokens/s with half the context filled")
    # --metrics: the main PC's monitor reads the speed of the answers through the gate, as it does here.
    # --jinja: the model's own chat template, which carries tool calls and splits off the reasoning
    # (a conductor-mode member on this PC is asked through tools).
    extra = ["--host", "127.0.0.1", "--port", str(port), "-a", model_id, "--metrics", "--jinja"]
    ready = on_ready
    if mmproj:
        # reads the pictures the main PC passes on
        extra[:0] = reader_args(mmproj, f"{model_id} {os.path.basename(str(mmproj))}")

        def ready(host, port):
            on_ready(host, port, see=True)
    exe = inst.server
    if engine in ("own", "auto") and not mmproj:
        mine = (own or own_member)(model, cards, ctx, host, log.say, lambda: inst)
        if mine is not None:
            exe, command = mine
            extra = [a for a in extra if a != "--jinja"]  # gpue-server always uses the model's template (and refuses the flag)
    say("starting: " + command.shell(exe, model=path, extra=extra))
    return start(exe, command, path, extra, warmup=True, on_ready=ready, log=log, stop=stop)


def own_member(model, cards: list[Device], ctx: int, host, say: Callable[[str], None], llama_cpp,
               home: str | None = None):
    """``(gpue-server, its command)`` for a member on this PC's ``cards``, or None (said why) when llama.cpp
    is to run it: no gpue-server on this PC, or one that does not take this model here."""
    from . import ownengine
    exe = os.environ.get("GPUENSEMBLE_ENGINE_EXE") or ownengine.find_engine(home or hub.home_dir())
    if not exe:
        say("note: no own engine (gpue-server) on this PC: llama.cpp runs the model")
        return None
    try:
        runtime = ownengine.engine_runtime_folders(exe, llama_cpp)
        features = ownengine.engine_features(exe, path_first=runtime)
        command = ownengine.member_command(model, cards, ctx, exe, runtime, features, threads=host.threads,
                                           gen_threads=getattr(host, "package_cores", None),
                                           ram_bytes=host.ram_bytes or None)
    except ownengine.PlanError as e:
        say(f"note: llama.cpp runs the model, not GPUEnsemble's own engine: {e}")
        return None
    say("note: beta: GPUEnsemble's own engine runs the model instead of llama.cpp")
    return exe, command


def _answers(url: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=2) as r:
            return r.status == 200
    except OSError:
        return False


def launch_media(model_id: str, kind: str, port: int, log: LineLog, stop: threading.Event,
                 on_ready: Callable[..., None], devices: Callable[[], list[Device]], base: str | None = None,
                 prepare: Callable | None = None, serve: Callable | None = None,
                 answers: Callable[[str], bool] = _answers, poll: float = 1.0) -> int:
    """Run the picture or video model ``model_id`` (``kind`` "image" or "video") on this PC's largest
    card, its server on 127.0.0.1:``port``; ``on_ready`` once it answers. Returns the server's exit code
    (130 once ``stop`` is set). LookupError for a model not in this PC's list, RuntimeError when this PC
    has no card. The files are downloaded and the server installed when missing, as for a language
    model: the main PC's user asked for this member and this PC's owner started the worker with --serve."""
    from . import imagegen

    model = imagegen.find_model(model_id, kind)
    cards = [d for d in devices() if not d.is_remote and d.llama_device]
    if not cards:
        raise RuntimeError(f"this PC has no GPU for {model['name']}")
    card = max(cards, key=lambda d: d.usable_bytes)

    def say(text: str) -> None:
        if stop.is_set():
            raise Stopped()
        log.say(text)

    what = "pictures" if kind == "image" else "videos"
    say(f"{model['name']} makes {what} on {card.name} ({card.llama_device}) of this PC, "
        f"{card.usable_bytes / 2**30:.1f} GiB free")

    def yes(question: str) -> bool:
        say(f"{question} yes (asked by the main PC)")
        return True
    argv = (prepare or imagegen.media_command)(model, card, cards, port, base, yes, say)
    say("starting: " + " ".join(f'"{a}"' if " " in a else a for a in argv))
    result: dict[str, int] = {}

    def running() -> None:
        result["code"] = (serve or imagegen.serve)(argv, log, stop)
    thread = threading.Thread(target=running, daemon=True)
    thread.start()
    health = f"http://127.0.0.1:{port}{imagegen.health(model_id)}"
    while thread.is_alive() and not stop.is_set():
        if answers(health):
            on_ready("127.0.0.1", port)
            break
        thread.join(poll)
    thread.join()
    return 130 if stop.is_set() and "code" not in result else result.get("code", 1)


class _Forward(LineLog):
    """A log whose lines also go to the PC that asked."""

    def __init__(self, tell: Callable[[dict], None], out=None) -> None:
        super().__init__(out)
        self.tell = tell

    def say(self, text: str) -> None:
        super().say(text)
        self.tell({"log": text})


class Serving:
    """A worker's answer to main PCs that ask it to run a whole model (``worker --serve``).

    ``listen`` is where the gate for llama-server's API goes. ``launch`` runs
    the model: ``launch(model_id, ctx, port, log, stop, on_ready)``, see the
    function of that name. One model runs at a time.
    """

    def __init__(self, listen: tuple[str, int], launch: Callable[..., int],
                 log: Callable[[str], None] = lambda s: None, out=None, free_port: Callable[[], int] | None = None) -> None:
        self.listen = listen
        self.launch = launch
        self.log = log
        self.out = out
        self.free_port = free_port or _free_port
        self.busy = threading.Lock()
        self.wait_busy = 3.0  # seconds a request waits for the run before it to end
        self.running = ""  # "MODEL for the PC at ADDRESS", while one runs
        self.stop = threading.Event()  # the worker is closing

    def handle(self, request: dict, client: socket.socket, peer: str, say: Callable[[dict], None]) -> None:
        """One request, from its first line until the model has stopped."""
        try:
            model_id, ctx = parse_request(request)
        except ValueError as e:
            say({"error": str(e)})
            return
        try:
            kind = request_kind(request)
        except ValueError as e:
            say({"error": str(e)})
            return
        see = request.get("see") is True and kind is None
        engine = request.get("engine") if request.get("engine") in ("own", "auto") and kind is None else None
        source = request_source(request) if kind is None else None
        # A run that was just closed takes a moment to take its gate away; a request in that moment
        # waits for it rather than being refused (seen when one main PC restarts the same member).
        if not self.busy.acquire(timeout=self.wait_busy):
            say({"error": f"this PC is already running {self.running}"})
            return
        try:
            self.running = f"{model_id} for the PC at {peer}"
            self._run_for(model_id, ctx, client, peer, say, see, kind, engine, source)
        finally:
            self.running = ""
            self.busy.release()

    def _run_for(self, model_id: str, ctx: int, client: socket.socket, peer: str,
                 say: Callable[[dict], None], see: bool = False, kind: str | None = None,
                 engine: str | None = None, source: dict | None = None) -> None:
        stop = threading.Event()
        telling = threading.Lock()  # llama-server's output and this thread both write to the main PC

        def tell(message: dict) -> None:
            with telling:
                try:
                    say(message)
                except OSError:
                    stop.set()  # the main PC went away

        def watch() -> None:
            # The main PC says nothing more. Its side closing, or the system finding it gone, ends the run.
            # Asked in short steps, never waiting inside recv(): on Windows a socket that is closed while
            # another thread waits in recv() is reset, and the main PC loses the last lines sent to it.
            try:
                while not stop.is_set():
                    readable, _, _ = select.select([client], [], [], 0.2)
                    if readable and not client.recv(4096):
                        break
            except (OSError, ValueError):
                pass
            stop.set()

        def closing() -> None:
            while not stop.wait(0.5):
                if self.stop.is_set():
                    stop.set()

        try:
            keep_alive(client)
        except OSError:
            pass  # a main PC that vanishes is then noticed only when something is written to it
        inner = self.free_port()
        try:
            gate = Gate(self.listen, ("127.0.0.1", inner), parse_allowed([peer]), self.log,
                        what="sd-server" if kind else "llama-server").start()
        except OSError as e:
            tell({"error": f"this PC cannot listen on port {self.listen[1]} for the model's API ({e})"})
            return
        self.log(f"the PC at {peer} asks this PC to run {model_id} itself "
                 + (f"(its {kind} member); " if kind else f"(context {ctx}); ")
                 + f"its API will be on port {self.listen[1]}, for that PC only")
        watchers = [threading.Thread(target=target, daemon=True) for target in (watch, closing)]
        for thread in watchers:
            thread.start()
        started = time.monotonic()
        try:
            def ready(host, port, see=False):
                tell({"ready": True, "port": self.listen[1], "model": model_id, **({"see": True} if see else {})})
            code = self.launch(model_id, ctx, inner, _Forward(tell, self.out), stop, ready,
                               **({"see": True} if see else {}), **({"kind": kind} if kind else {}),
                               **({"engine": engine} if engine else {}), **({"source": source} if source else {}))
            last = {"stopped": code}
        except Stopped:
            last = {"stopped": 130}
        except Exception as e:  # noqa: BLE001 - told to the main PC, which then starts the model itself
            self.log(f"could not run {model_id} for the PC at {peer} ({e})")
            last = {"error": str(e)}
        finally:
            gate.close()
            stop.set()
            for thread in watchers:
                thread.join(timeout=5)  # nothing reads the connection any more when it is closed
        if "stopped" in last:
            self.log(f"stopped {model_id} for the PC at {peer} after {(time.monotonic() - started) / 60:.0f} min "
                     f"(exit code {last['stopped']}); the GPUs are free again")
        tell(last)

    def close(self) -> None:
        """Stop the model that runs, if one does, and wait a moment for llama-server to end."""
        self.stop.set()
        if self.busy.acquire(timeout=20):
            self.busy.release()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --- the main PC's side ------------------------------------------------------

class Session:
    """A model that another PC runs for this one; closing it stops the model there."""

    def __init__(self, sock: socket.socket, address: str, port: int, buffer: bytes = b"") -> None:
        self.sock = sock
        self.address = address
        self.port = port  # of that PC's gate for the API
        self._buffer = buffer
        self.see = False  # the model there reads pictures (asked for, and its ready line said so)

    def messages(self, timeout: float = 1.0):
        """The other PC's next messages, waiting up to ``timeout`` s for one; None once it has closed."""
        while b"\n" not in self._buffer:
            self.sock.settimeout(timeout)
            try:
                data = self.sock.recv(65536)
            except socket.timeout:
                return []
            if not data:
                return None
            self._buffer += data
        *lines, self._buffer = self._buffer.split(b"\n")
        out = []
        for line in lines:
            try:
                message = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                raise OSError("it answered something else")
            if not isinstance(message, dict):
                raise OSError("it answered something else")
            out.append(message)
        return out

    def wait(self, on_log: Callable[[str], None]) -> int:
        """Pass on the other PC's log until the model stops there; its exit code (1 if the PC went away)."""
        while True:
            try:
                messages = self.messages()
            except OSError as e:
                on_log(f"the connection broke ({e})")
                return 1
            if messages is None:
                on_log("it closed the connection")
                return 1
            for message in messages:
                if "log" in message:
                    on_log(str(message["log"]))
                elif message.get("error"):
                    on_log(f"error: {message['error']}")
                    return 1
                elif "stopped" in message:
                    code = message["stopped"]
                    return code if isinstance(code, int) and not isinstance(code, bool) else 1

    def close(self) -> None:
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()


def ask(address: str, port: int, model_id: str, ctx: int, on_log: Callable[[str], None],
        stall: float = STALL, connect: Callable = socket.create_connection, see: bool = False,
        kind: str | None = None, engine: str | None = None, source: dict | None = None) -> Session:
    """Ask the worker at ``address`` (its request port) to run the model, and wait until it answers requests.

    OSError says why it will not or cannot; the caller then starts the model
    itself. A worker that says nothing for ``stall`` seconds is given up.
    Ctrl+C while waiting closes the connection, which stops the worker's work.
    ``source`` (``source_of`` the catalog entry) lets a worker whose list lacks the model download it.
    """
    request = {MAGIC: "serve", "v": VERSION, "model": model_id, "ctx": ctx, **({"see": True} if see else {}),
               **({"kind": kind} if kind else {}), **({"engine": engine} if engine in ("own", "auto") else {}),
               **({"source": source} if source and not kind else {})}
    sock = connect((address, port), timeout=10)
    session = Session(sock, address, 0)
    try:
        if reached_itself(sock):
            raise OSError("nothing listens there")
        try:
            keep_alive(sock)
        except OSError:
            pass
        sock.sendall(json.dumps(request).encode("utf-8") + b"\n")
        heard = time.monotonic()
        while True:
            messages = session.messages()
            if messages is None:
                raise OSError("it closed the connection")
            if messages:
                heard = time.monotonic()
            elif time.monotonic() - heard > stall:
                raise OSError(f"it said nothing for {stall:.0f} s")
            for message in messages:
                if "log" in message:
                    on_log(str(message["log"]))
                elif message.get("error"):
                    raise OSError(str(message["error"]))
                elif "stopped" in message:
                    raise OSError(f"llama-server stopped there (exit code {message['stopped']})")
                elif message.get("ready"):
                    port_there = message.get("port")
                    if not isinstance(port_there, int) or isinstance(port_there, bool) or not 0 < port_there < 65536:
                        raise OSError("it answered something else")
                    session.port = port_there
                    session.see = see and message.get("see") is True
                    return session
    except BaseException:
        session.close()
        raise


class Relay(Gate):
    """Listens where the user expects the API and passes every connection on to the other PC's gate."""

    def __init__(self, listen: tuple[str, int], target: tuple[str, int], log: Callable[[str], None]) -> None:
        # Who may reach it is decided by where it listens (127.0.0.1 unless the user chose otherwise),
        # as for llama-server itself.
        super().__init__(listen, target, parse_allowed(["0.0.0.0/0", "::/0"]), log, what="the model on the other PC")

