"""Conductor mode: one model per card, and a main model that directs them.

The ensemble (``up``) splits one big model over the cards. Conductor mode
instead gives each card a model of its own that fits it, and puts the
strongest one, on the largest card, in charge (decided 2026-11-26):

* Each member runs in its own llama-server on its own card (``-dev`` that card
  only) and its own port, so the agents really think at the same time.
* The gateway listens where ``up`` would (127.0.0.1:8080) and speaks the same
  OpenAI-compatible chat API. A question goes to the conductor together with
  one tool per agent (``ask_<name>``). The conductor answers by itself, hands
  the question to one agent whose answer goes back as it is (``hand_over``),
  or splits the work over several agents at once and writes the answer from
  their results.
* A request that brings its own tools (a coding editor, say) is passed to the
  conductor's own server unchanged: the client's tools and the agents' tools
  cannot both be followed.

The team is picked from the cards and the catalog (``pick_team``; the ``team``
command shows it and saves it to a file), or written by hand (``--team FILE``;
see ``load_team``).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

from .devices import Device, Host
from .imagegen import SIZES, VIDEO_SHAPES

# Roles a team file can name instead of writing its own description and instructions.
ROLES: dict[str, dict[str, str]] = {
    "general": {
        "label": "一般",
        "description": "General questions, explanations, writing and summaries.",
        "prompt": "You are a careful general assistant. Answer the task you are given completely and concisely.",
    },
    "code": {
        "label": "コード",
        "description": "Writing, reading, fixing and explaining program code.",
        "prompt": "You are an expert programmer. Give working code and short explanations. "
                  "Put code in fenced code blocks.",
    },
    "reasoning": {
        "label": "推論・計算",
        "description": "Math, calculations, logic puzzles and step-by-step reasoning.",
        "prompt": "You solve math and logic problems. Work step by step, check the result, "
                  "and end with the final answer on its own line.",
    },
    "image": {
        "label": "画像",
        "description": "Pictures: photos, illustrations, paintings and posters made from a description. "
                       "Not for plans or diagrams with exact dimensions (draw those as SVG).",
        "prompt": "",
    },
    "video": {
        "label": "動画",
        "description": "Short video clips (a few seconds) made from a description: motion, scenes, animation.",
        "prompt": "",
    },
    "drawing": {
        "label": "図面・図",
        "description": "Drawings, floor plans, diagrams and charts, given back as SVG.",
        "prompt": "You make drawings. Answer with one complete standalone SVG document in a ```svg code block: "
                  "set a viewBox and keep every shape and label inside it, label in the language of the task, "
                  "with dimensions in the units asked for. Then one line on what it shows.",
    },
}

CONDUCTOR_PROMPT = (
    "You are the conductor of a team of AI agents, each running on its own GPU. "
    "Give the whole question to one agent with hand_over=true when one agent's field covers it, "
    "so that its answer goes to the user as it is; or split the work into parts, ask several agents "
    "at the same time (one tool call each, in one turn), then write the final answer from their results. "
    "Each task you give must be self-contained: the agents do not see the conversation. "
    "Answer the user in the language they wrote in. "
    "Drawings, floor plans, diagrams and charts: hand them over to an agent whose field is drawing; when no "
    "agent's field is drawing, draw it yourself (do not ask the code agent): one complete standalone SVG "
    "document in a ```svg code block, which the chat page shows as a picture. Set a viewBox and keep every "
    "shape and label inside it; label in the user's language, with dimensions in the units asked for. "
    "Pictures (photos, illustrations, paintings): when an agent makes pictures, give it a detailed description "
    "in English; the picture is shown to the user under your answer, so do not draw it again. "
    "Videos: when an agent makes videos, give it a detailed English description of the clip (subject, motion, "
    "camera, style, light); the video is shown to the user under your answer."
)

# How readily the conductor asks: the E5's first run (2026-11-26) showed a 9B conductor answering
# code and arithmetic itself when it was merely allowed to ask.
DELEGATE = {
    # tool_choice "required" in the first round: every question goes to at least one agent
    "always": "Always ask at least one agent; never answer the question yourself.",
    "prefer": ("Ask the agents for anything in their fields, even when you could answer it yourself: "
               "that is what they are for. Answer by yourself only greetings, small talk and questions "
               "about this team."),
    "auto": "Answer by yourself when the question is short or simple; otherwise ask the agents.",
}

MAX_ROUNDS = 4  # rounds of agent calls before the conductor must answer
AGENT_TIMEOUT = 900.0  # seconds one agent may take for one task
NAME = re.compile(r"^[a-z][a-z0-9_]{0,31}$")


@dataclass
class Member:
    name: str
    model: str  # catalog id or a .gguf file
    gpu: str  # a card's name or llama.cpp device ("CUDA0")
    description: str = ""  # what the conductor reads to choose this agent
    prompt: str = ""  # system prompt of this agent
    role: str = ""
    port: int = 0
    conductor: bool = False
    # False: ask the model not to reason before it answers (chat_template_kwargs enable_thinking, Qwen3
    # and others); None leaves the model's default. On the development PC Qwen3.5-4B reasoned for
    # 4,700-8,100 tokens on one-line questions with its default.
    think: bool | None = None
    # True: the model reads pictures the user attaches (llama-server started with its projector, --mmproj)
    see: bool = False

    @property
    def template(self) -> dict:
        return {} if self.think is None else {"chat_template_kwargs": {"enable_thinking": self.think}}

    @property
    def label(self) -> str:
        return ROLES.get(self.role, {}).get("label", self.role or self.name)

    @property
    def is_image(self) -> bool:
        """A picture member: stable-diffusion.cpp's sd-server, not a language model (``imagegen``)."""
        return self.role == "image" and not self.conductor

    @property
    def is_video(self) -> bool:
        """A video member: sd-server, or ComfyUI for MiniMax H3, with a video model (``imagegen.VIDEO_MODELS``)."""
        return self.role == "video" and not self.conductor

    @property
    def is_media(self) -> bool:
        """An sd-server member (pictures or video) rather than a language model."""
        return self.is_image or self.is_video


@dataclass
class Team:
    conductor: Member
    agents: list[Member]
    delegate: str = "prefer"  # see DELEGATE

    @property
    def members(self) -> list[Member]:
        return [self.conductor, *self.agents]


def parse_team(data: dict, base_port: int = 8090) -> Team:
    """A team from its JSON form::

        {"conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0"},
         "agents": [{"name": "code", "role": "code", "model": "qwen3.5-9b", "gpu": "CUDA1"},
                    {"name": "math", "model": "gpt-oss-20b", "gpu": "CUDA2",
                     "description": "...", "prompt": "..."}]}

    ``role`` takes the description and instructions of ``ROLES``; ``description`` and
    ``prompt`` replace them. Each member gets its own port from ``base_port`` on.
    ``delegate`` (always, prefer = default, auto) says how readily the conductor asks.
    """
    if not isinstance(data, dict) or not isinstance(data.get("conductor"), dict):
        raise ValueError("a team needs a \"conductor\" with its model and gpu")
    agents_data = data.get("agents") or []
    if not isinstance(agents_data, list) or not agents_data:
        raise ValueError("a team needs at least one agent in \"agents\"")

    def member(d: dict, conductor: bool, i: int) -> Member:
        if not isinstance(d, dict):
            raise ValueError("each member is an object with model and gpu")
        name = "conductor" if conductor else str(d.get("name") or d.get("role") or "")
        if not NAME.match(name):
            raise ValueError(f"agent name {name!r}: use lower-case letters, digits and _ (a tool is named after it)")
        role = str(d.get("role") or ("" if conductor else name))
        preset = ROLES.get(role, {})
        if not conductor and not (d.get("description") or preset):
            raise ValueError(f"agent {name}: give a role ({', '.join(ROLES)}) or a description")
        for key in ("model", "gpu"):
            if not d.get(key):
                raise ValueError(f"{name}: \"{key}\" is missing")
        return Member(name=name, model=str(d["model"]), gpu=str(d["gpu"]), role=role,
                      description=str(d.get("description") or preset.get("description", "")),
                      prompt=str(d.get("prompt") or (CONDUCTOR_PROMPT if conductor else preset.get("prompt", ""))),
                      port=int(d.get("port") or base_port + i), conductor=conductor,
                      think=None if d.get("think") is None else bool(d["think"]),
                      see=bool(d.get("see")))

    delegate = str(data.get("delegate") or "prefer")
    if delegate not in DELEGATE:
        raise ValueError(f"delegate {delegate!r}: choose one of {', '.join(DELEGATE)}")
    team = Team(member(data["conductor"], True, 0), [member(a, False, i + 1) for i, a in enumerate(agents_data)],
                delegate)
    names = [m.name for m in team.members]
    if len(set(names)) != len(names):
        raise ValueError("two agents have the same name")
    for m in team.members:
        if m.see and m.is_media:
            raise ValueError(f"{m.name}: a picture member (or video member) makes them; \"see\" is for a language model")
    gpus = [g for m in team.members for g in gpu_names(m.gpu)]
    if len(set(gpus)) != len(gpus):
        raise ValueError("each member needs a card of its own; two have the same gpu")
    ports = [m.port for m in team.members]
    if len(set(ports)) != len(ports):
        raise ValueError("two members have the same port")
    return team


def load_team(path: str, base_port: int = 8090) -> Team:
    with open(path, encoding="utf-8") as f:
        return parse_team(json.load(f), base_port)


def _rpc_host(d: Device) -> str:
    return (d.rpc or "").rpartition(":")[0]


def gpu_names(gpu: str) -> list[str]:
    """The cards a member's ``gpu`` names: one, or several joined by ``+`` ("CUDA0+CUDA1"), which
    run one bigger model together."""
    return [g.strip() for g in gpu.split("+") if g.strip()]


def find_devices(gpu: str, devices: list[Device]) -> list[Device]:
    """The cards of a member (``gpu_names``); several must all be on this PC."""
    cards = [find_device(g, devices) for g in gpu_names(gpu)]
    if not cards:
        raise ValueError("a member's \"gpu\" is empty")
    if len(cards) > 1 and any(d.is_remote for d in cards):
        raise ValueError(f"{gpu}: cards joined with + must all be on this PC (another PC's worker uses all "
                         "of its own cards for one model already)")
    return cards


def find_device(gpu: str, devices: list[Device]) -> Device:
    """The card a member names: a card's name, a local llama.cpp device ("CUDA0"), or for a card on
    another PC that PC's address (``100.64.0.20``), its worker (``host:port``), or ``remote`` for
    the first other PC that runs models itself (``worker --serve``)."""
    for d in devices:
        if gpu == d.name or (not d.is_remote and gpu == d.llama_device):
            return d
    for d in devices:
        if d.is_remote and (gpu in (d.rpc, _rpc_host(d)) or (gpu == "remote" and d.rpc_serve)):
            return d
    raise ValueError(f"no card {gpu!r} here; the cards are: "
                     + ", ".join(f"{d.llama_device or '-'} ({d.name})" if not d.is_remote
                                 else f"{_rpc_host(d)} ({d.name}, another PC)" for d in devices))


@dataclass
class Seat:
    """A member with the card it runs on and its plan there.

    A member on another PC has no plan or file here: that PC's worker downloads, plans and
    starts the model itself on its own cards (``serving``), and this PC passes the member's
    port on to it."""
    member: Member
    devices: list[Device]
    plan: object
    model: object
    path: str | None
    mmproj: str | None = None  # the projector of a member that sees (``Member.see``)
    notes: list[str] = field(default_factory=list)

    @property
    def device(self) -> Device:
        return self.devices[0]

    @property
    def remote(self) -> bool:
        return self.device.is_remote


# VRAM a projector needs beyond its file while it reads a picture (its compute buffer); a guess to be
# measured, on the safe side.
PROJECTOR_WORK_BYTES = 512 * 1024**2


def seat_team(team: Team, devices: list[Device], host: Host, context: int,
              resolve: Callable[[str], tuple], make_plan: Callable,
              projector: Callable[[str], str] | None = None) -> list[Seat]:
    """Plan each member's model on its card alone (or its cards together). RAM is shared: a member whose experts or
    layers stay in RAM leaves less of it to the next ones.

    A member that sees (``Member.see``) gets its model's projector from ``projector(model)`` (a path;
    LookupError when there is none), and its first card keeps room for it. Without one the member
    runs without seeing, and its seat says so in ``notes``. A member on another PC is asked to see
    when it is started (``serving.ask``), and stops seeing if that PC's model does not."""
    seats: list[Seat] = []
    ram = host.ram_bytes
    groups = [find_devices(m.gpu, devices) for m in team.members]
    cards = [g[0] for g in groups]
    rpcs = [d.rpc for d in cards if d.is_remote]
    if len(set(rpcs)) != len(rpcs):
        raise ValueError("two members name the same other PC; its worker runs one model at a time")
    for m, dev in zip(team.members, cards):
        if dev.is_remote and not dev.rpc_serve:
            raise ValueError(f"{m.name}: the PC at {_rpc_host(dev)} only lends its cards; its worker must run "
                             "models itself (started with --serve, or by double-click)")
        if dev.is_remote and m.model.lower().endswith(".gguf"):
            raise ValueError(f"{m.name}: a member on another PC takes a catalog id, not a file")
    for m, group in zip(team.members, groups):
        if m.is_media:
            what = "picture" if m.is_image else "video"
            if group[0].is_remote:
                raise ValueError(f"{m.name}: a {what} member runs on a card of this PC")
            if len(group) > 1:
                raise ValueError(f"{m.name}: a {what} member runs on one card")
            from .imagegen import find_model
            find_model(m.model, "image" if m.is_image else "video")  # a model in the list (raises otherwise)
            seats.append(Seat(m, group, None, None, None))  # sd-server: no llama.cpp plan
            continue
        if group[0].is_remote:
            # that PC finds the projector itself; whether it reads pictures is known once it is ready
            seats.append(Seat(m, group, None, None, None))
            continue
        model, path = resolve(m.model)
        mmproj, notes = None, []
        if m.see:
            try:
                if projector is None:
                    raise LookupError("no projector given")
                mmproj = projector(m.model)
            except (LookupError, OSError) as e:
                m.see = False
                notes.append(f"runs without reading pictures ({e})")
        if mmproj:
            room = os.path.getsize(mmproj) + PROJECTOR_WORK_BYTES
            group = [replace(group[0], reserve_bytes=group[0].reserve_bytes + room), *group[1:]]
        share = replace(host, ram_bytes=max(0, ram))
        plan = make_plan(model, group, share, context=context)
        ram -= plan.cpu_bytes
        seats.append(Seat(m, group, plan, model, path, mmproj, notes))
    return seats


# ---------------------------------------------------------------- the conductor's work


def tools_for(agents: list[Member]) -> list[dict]:
    tools = []
    for a in agents:
        if a.is_video:
            tools.append({
                "type": "function",
                "function": {
                    "name": f"ask_{a.name}",
                    "description": f"Make a short video with the {a.name} agent. Its field: {a.description}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string",
                                     "description": "A detailed description of the clip in English: subject, what "
                                                    "moves and how, camera, style, colours, light."},
                            "shape": {"type": "string", "enum": list(VIDEO_SHAPES),
                                      "description": "The shape of the video (default landscape)."},
                            "seconds": {"type": "number",
                                        "description": "Length in seconds, when the user asked for one."},
                        },
                        "required": ["task"],
                    },
                },
            })
            continue
        if a.is_image:
            tools.append({
                "type": "function",
                "function": {
                    "name": f"ask_{a.name}",
                    "description": f"Make a picture with the {a.name} agent. Its field: {a.description}",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string",
                                     "description": "A detailed description of the picture in English: subject, "
                                                    "style, colours, light, composition, any text it shows."},
                            "size": {"type": "string", "enum": list(SIZES),
                                     "description": "The shape of the picture (default square)."},
                        },
                        "required": ["task"],
                    },
                },
            })
            continue
        sees = (" It sees the pictures the user attached to the last message; ask it about them."
                if a.see else "")
        tools.append({
            "type": "function",
            "function": {
                "name": f"ask_{a.name}",
                "description": f"Ask the {a.name} agent. Its field: {a.description}{sees}",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "task": {"type": "string", "description": "The complete, self-contained task for this agent."},
                        "hand_over": {"type": "boolean",
                                      "description": "true: this agent's answer goes to the user as it is "
                                                     "(only when it is the one call of this turn)."},
                    },
                    "required": ["task"],
                },
            },
        })
    return tools


def post_json(port: int, body: dict, timeout: float = AGENT_TIMEOUT) -> dict:
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_json(port: int, body: dict, timeout: float = AGENT_TIMEOUT):
    """The chunks of a streamed chat request to a member's llama-server, as they come."""
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue


@dataclass
class Task:
    agent: str
    task: str
    started: float
    seconds: float | None = None
    error: str | None = None
    progress: str = ""  # a picture's steps ("5/8")


@dataclass
class Board:
    """What each agent is doing, for /conductor/status and the monitor."""
    lock: threading.Lock = field(default_factory=threading.Lock)
    active: list[Task] = field(default_factory=list)
    done: list[Task] = field(default_factory=list)

    def start(self, agent: str, task: str) -> Task:
        t = Task(agent, task, time.time())
        with self.lock:
            self.active.append(t)
        return t

    def finish(self, t: Task, error: str | None = None) -> None:
        t.seconds, t.error = time.time() - t.started, error
        with self.lock:
            if t in self.active:
                self.active.remove(t)
            self.done = (self.done + [t])[-20:]


def strip_thinking(text: str) -> str:
    """The answer without a reasoning block that reached the content: a llama-server started without
    --jinja (an older worker) leaves Qwen's ``</think>`` in it (the 4090 PC, 2026-11-26)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.lstrip("\n") if text.startswith("\n") else text


def _args(call: dict) -> dict:
    raw = (call.get("function") or {}).get("arguments") or "{}"
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw)
        return out if isinstance(out, dict) else {"task": str(out)}
    except json.JSONDecodeError:
        return {"task": raw}


DRAWING_WORDS = re.compile(
    r"間取り|図面|設計図|配置図|見取り図|図を|図に|図で|グラフ|チャート|ダイアグラム|フローチャート|描いて|描け|"
    r"\b(?:draw|drawing|floor ?plan|diagram|chart|graph|sketch|svg|flowchart|layout plan)\b", re.IGNORECASE)


PICTURE_WORDS = re.compile(
    r"絵|イラスト|画像|写真|ポスター|壁紙|アイコン|ロゴ|水彩|油絵|アニメ風|"
    r"\b(?:picture|image|illustration|photo|painting|poster|wallpaper|icon|logo|artwork)s?\b", re.IGNORECASE)


VIDEO_WORDS = re.compile(
    r"動画|ムービー|映像|アニメーション|ショート動画|クリップ|"
    r"\b(?:video|movie|clip|animation|animated)s?\b", re.IGNORECASE)


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            text = m.get("content")
            if isinstance(text, list):  # OpenAI content parts
                text = " ".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
            return str(text or "")
    return ""


CHECK_NOTE = ("\n\n(Check this calculation step by step before you use it: redo each addition and "
              "multiplication yourself, and give the corrected result if it is wrong.)")


def is_drawing(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a drawing (floor plan, diagram, chart)."""
    return bool(DRAWING_WORDS.search(_last_user_text(messages)))


def is_video(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a video."""
    return bool(VIDEO_WORDS.search(_last_user_text(messages)))


def is_picture(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a picture (illustration, photo) rather than a plan."""
    return bool(PICTURE_WORDS.search(_last_user_text(messages)))


def language_of(messages: list[dict]) -> str | None:
    """The language of the user's last message when it is one a small model tends to drift away
    from (Japanese, Korean), else None: their models answer in the language they are asked in."""
    text = _last_user_text(messages)
    if re.search(r"[\u3040-\u30ff]", text):
        return "Japanese"
    if re.search(r"[\uac00-\ud7af]", text):
        return "Korean"
    return None


def _picture_parts(content) -> list[dict]:
    """The pictures in one message's content (OpenAI ``image_url`` parts)."""
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") == "image_url"]


def attached_pictures(messages: list[dict]) -> list[dict]:
    """The pictures the user attached to their last message."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return _picture_parts(m.get("content"))
    return []


def recent_pictures(messages: list[dict]) -> list[dict]:
    """The pictures of the latest user message that has any: a follow-up question ("what is top right?")
    is about them."""
    for m in reversed(messages):
        if m.get("role") == "user" and _picture_parts(m.get("content")):
            return _picture_parts(m.get("content"))
    return []


def without_pictures(messages: list[dict]) -> list[dict]:
    """The conversation for a model that cannot see: each picture becomes a note in the text (a llama-server
    without a projector refuses a request that holds one)."""
    out = []
    for m in messages:
        pics = _picture_parts(m.get("content"))
        if pics:
            text = " ".join(str(p.get("text") or "") for p in m["content"]
                            if isinstance(p, dict) and p.get("type") == "text")
            m = dict(m, content=f"[{len(pics)} picture(s) attached] {text}".strip())
        out.append(m)
    return out


class Media:
    """The pictures the team made, served by the gateway at ``/conductor/media/<id>.png`` and, with
    a ``folder``, also saved there (the user keeps them after the team stops)."""

    def __init__(self, folder: str | None = None, keep: int = 200) -> None:
        self.folder = folder
        self.keep = keep
        self.lock = threading.Lock()
        self.items: dict[str, tuple[bytes, str]] = {}

    def add(self, data: bytes, ext: str = "png") -> str:
        import hashlib

        if ext not in MEDIA_TYPES:
            raise ValueError(f"not a kind of file the gateway serves: {ext}")
        key = time.strftime("%Y%m%d-%H%M%S") + "-" + hashlib.sha256(data).hexdigest()[:8]
        with self.lock:
            self.items[key] = (data, ext)
            while len(self.items) > self.keep:
                self.items.pop(next(iter(self.items)))
        if self.folder:
            try:
                os.makedirs(self.folder, exist_ok=True)
                with open(os.path.join(self.folder, f"{key}.{ext}"), "wb") as f:
                    f.write(data)
            except OSError:
                pass  # shown anyway; only the copy on disk is missing
        return key

    def get(self, key: str) -> bytes | None:
        found = self.get_file(key)
        return found[0] if found else None

    def get_file(self, key: str) -> tuple[bytes, str] | None:
        """The file and its kind ("png", "webm", ...)."""
        with self.lock:
            return self.items.get(key)


MEDIA_KEY = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
MEDIA_TYPES = {"png": "image/png", "mp4": "video/mp4", "webm": "video/webm", "webp": "image/webp", "avi": "video/x-msvideo"}


def _default_picture(agent: Member, prompt: str, size: str, progress: Callable[[str], None]):
    from . import imagegen

    return imagegen.generate(agent.port, prompt, imagegen.find_model(agent.model), size, progress)


def _default_video(agent: Member, prompt: str, shape: str, seconds: float | None, progress: Callable[[str], None]):
    from . import imagegen

    model = imagegen.find_model(agent.model, "video")
    if imagegen.engine_of(model) == "comfyui":
        from . import comfyvideo

        return comfyvideo.make_video(agent.port, prompt, model, shape, seconds, progress)
    return imagegen.make_video(agent.port, prompt, model, shape, seconds, progress)


class Orchestra:
    """Runs one chat request through the conductor and its agents.

    ``post(port, body)`` sends a chat request to a member's llama-server and
    returns its JSON answer (``post_json``); ``post_stream(port, body)`` yields the
    chunks of a streamed one (``stream_json``). Tests pass their own.
    """

    def __init__(self, team: Team, post: Callable[[int, dict], dict] = post_json, board: Board | None = None,
                 max_rounds: int = MAX_ROUNDS, post_stream: Callable | None = None,
                 picture: Callable = _default_picture, media: Media | None = None,
                 video: Callable = _default_video) -> None:
        self.team = team
        self.video = video  # (agent, prompt, shape, seconds, progress) -> imagegen.Video
        self.picture = picture  # (agent, prompt, size, progress) -> imagegen.Picture
        self.media = media or Media()
        self.post = post
        # streams the conductor's own words to clients that ask for a stream (``stream_json``)
        self.post_stream = post_stream if post_stream is not None else (stream_json if post is post_json else None)
        self.board = board or Board()
        self.max_rounds = max_rounds
        self.by_tool = {f"ask_{a.name}": a for a in team.agents}

    def _ask(self, agent: Member, task: str, sampling: dict,
             on_text: Callable[[str], None] | None = None,
             pictures: list[dict] | None = None) -> tuple[str, str | None]:
        """The agent's answer, and why it is not usable (None when it is). With ``on_text`` (an answer
        that goes to the user as it is), its words are passed on as they are generated."""
        t = self.board.start(agent.name, task)
        try:
            # No max_tokens: a thinking model spends the client's budget on reasoning and answers
            # nothing (the E5's first run: 2048 tokens of reasoning, empty content).
            content = [{"type": "text", "text": task}, *pictures] if pictures else task
            body = {"messages": [{"role": "system", "content": agent.prompt}, {"role": "user", "content": content}],
                    **sampling, **agent.template}
            if on_text is not None and self.post_stream is not None:
                parts: list[str] = []
                finish = None
                for chunk in self.post_stream(agent.port, dict(body, stream=True)):
                    for c in chunk.get("choices") or []:
                        piece = (c.get("delta") or {}).get("content")
                        if piece:
                            parts.append(piece)
                            on_text(piece)
                        finish = c.get("finish_reason") or finish
                choice = {"message": {"content": "".join(parts)}, "finish_reason": finish}
            else:
                reply = self.post(agent.port, dict(body, stream=False))
                choice = (reply.get("choices") or [{}])[0]
            text = (choice.get("message") or {}).get("content") or ""
            problem = None
            if not text.strip():
                problem = ("ran out of tokens while thinking" if choice.get("finish_reason") == "length"
                           else "gave an empty answer")
            self.board.finish(t, problem)
            return text, problem
        except (OSError, ValueError, urllib.error.URLError) as e:
            self.board.finish(t, str(e))
            return "", f"failed: {e}"

    def _picture_job(self, agent: Member, args: dict) -> tuple[str, str | None, dict | None]:
        """A picture from an image member: (what the conductor is told, problem, the picture's entry)."""
        prompt = str(args.get("task") or "").strip()
        size = str(args.get("size") or "square")
        t = self.board.start(agent.name, prompt)

        def progress(text: str) -> None:
            t.progress = text
        try:
            pic = self.picture(agent, prompt, size, progress)
        except (OSError, ValueError, LookupError, urllib.error.URLError) as e:
            self.board.finish(t, str(e))
            return "", f"failed: {e}", None
        self.board.finish(t)
        key = self.media.add(pic.png)
        entry = {"url": f"/conductor/media/{key}.png", "prompt": prompt, "seconds": pic.seconds,
                 "width": pic.width, "height": pic.height, "agent": agent.name}
        told = (f"The picture is made ({pic.width}x{pic.height}, {pic.seconds:.1f} s) and is shown to the user "
                "under your answer. Do not draw it again or repeat this description; say in one or two "
                "sentences what it shows.")
        return told, None, entry

    def _video_job(self, agent: Member, args: dict) -> tuple[str, str | None, dict | None]:
        """A clip from a video member: (what the conductor is told, problem, the video's entry)."""
        prompt = str(args.get("task") or "").strip()
        shape = str(args.get("shape") or "landscape")
        try:
            seconds = float(args["seconds"]) if args.get("seconds") is not None else None
        except (TypeError, ValueError):
            seconds = None
        t = self.board.start(agent.name, prompt)

        def progress(text: str) -> None:
            t.progress = text
        try:
            clip = self.video(agent, prompt, shape, seconds, progress)
        except (OSError, ValueError, LookupError, urllib.error.URLError) as e:
            self.board.finish(t, str(e))
            return "", f"failed: {e}", None
        self.board.finish(t)
        key = self.media.add(clip.data, clip.ext)
        length = clip.frames / clip.fps if clip.fps else 0.0
        entry = {"url": f"/conductor/media/{key}.{clip.ext}", "kind": "video", "prompt": prompt,
                 "seconds": clip.seconds, "width": clip.width, "height": clip.height, "frames": clip.frames,
                 "fps": clip.fps, "agent": agent.name}
        told = (f"The video is made ({clip.width}x{clip.height}, {length:.1f} s long, made in {clip.seconds:.0f} s) "
                "and is shown to the user under your answer. Do not repeat this description; say in one or two "
                "sentences what it shows.")
        return told, None, entry

    def _conduct(self, body: dict, on_text: Callable[[str], None] | None) -> tuple[dict, dict | None]:
        """One request to the conductor's model: its message (content and tool calls) and usage."""
        if on_text is None or self.post_stream is None:
            reply = self.post(self.team.conductor.port, dict(body, stream=False))
            msg = (reply.get("choices") or [{}])[0].get("message") or {}
            if on_text is not None and msg.get("content"):
                on_text(msg["content"])
            return msg, reply
        content: list[str] = []
        calls: dict[int, dict] = {}
        usage = None
        for chunk in self.post_stream(self.team.conductor.port, dict(body, stream=True)):
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                    on_text(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(int(tc.get("index", len(calls))),
                                         {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["function"]["name"] += f.get("name") or ""
                    c["function"]["arguments"] += f.get("arguments") or ""
        msg = {"role": "assistant", "content": "".join(content)}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        return msg, {"usage": usage} if usage else None

    def answer(self, request: dict, on_text: Callable[[str], None] | None = None) -> dict:
        """The final answer as an OpenAI chat completion, plus ``x_conductor``: who was asked what.

        With ``on_text``, the conductor's words are passed to it as they are generated (and an
        agent's handed-over answer in one piece), for clients that stream."""
        # max_tokens is left out on purpose (see _ask); the conductor thinks before it asks as well.
        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        system = "\n\n".join(str(m.get("content") or "") for m in request.get("messages") or []
                             if m.get("role") == "system")
        lang = language_of(messages)
        attached = attached_pictures(messages)
        recent = recent_pictures(messages)
        seers = [a for a in self.team.agents if a.see]
        sees_itself = self.team.conductor.see
        seeing = ""
        if recent and not attached and seers and not sees_itself:
            seeing = (f" The user attached picture(s) earlier in this conversation; the {seers[0].name} agent sees "
                      "them: ask it when a question is about them.")
        if attached and sees_itself:
            # On the 4090 (2026-11-27) a conductor that sees first asked the code agent about a poster.
            seeing = (f" The user attached {len(attached)} picture(s) to the last message and you can see them: "
                      "look at them yourself. The agents cannot see them; ask an agent only for work the pictures "
                      "do not need, and then describe in the task what it needs to know.")
        if attached and not sees_itself:
            seeing = (f" The user attached {len(attached)} picture(s) to the last message. You cannot see them; "
                      f"the {seers[0].name} agent can: ask it about them first (it receives the pictures with "
                      "your task; say what the user wants to know)." if seers else
                      " The user attached picture(s) to the last message, but no member of this team can see "
                      "pictures: say so in one sentence, then answer what you can from the text.")
        prompt = (self.team.conductor.prompt + " " + DELEGATE[self.team.delegate]
                  + (f" The user writes in {lang}: your answer is in {lang} only, even when the agents "
                     f"answered in another language." if lang else "")
                  + seeing
                  + ("\n\n" + system if system else ""))
        convo = [{"role": "system", "content": prompt}, *(messages if sees_itself else without_pictures(messages))]
        tools = tools_for(self.team.agents)
        first_tools = None  # tools of the first round only, when they differ
        trace: list[dict] = []
        started = time.time()
        pictures: list[dict] = []
        painters = [a for a in self.team.agents if a.is_image]
        filmers = [a for a in self.team.agents if a.is_video]
        force_tool = False
        if attached:
            # A question about the user's pictures: neither a new picture nor a drawing by itself. A conductor
            # that cannot see asks an agent that can before anything else.
            if seers and not sees_itself:
                first_tools = tools_for(seers)
                force_tool = True
        elif filmers and is_video(messages):
            # A video: only the video agents' tools, and one of them must be used.
            tools = tools_for(filmers)
            force_tool = True
        elif painters and is_picture(messages):
            # A picture: only the picture agents' tools, and one of them must be used (a conductor that
            # may answer alone writes an SVG or a description instead).
            tools = tools_for(painters)
            force_tool = True
        elif is_drawing(messages) and not any(a.role == "drawing" for a in self.team.agents):
            # A drawing with no agent for drawings: the conductor draws it itself. Told so in its
            # prompt, a 9B conductor still handed floor plans to the code agent (the E5, 2026-11-26).
            tools = []
        for round_no in range(self.max_rounds):
            body = {"messages": convo, **sampling, **self.team.conductor.template}
            offered = first_tools if (round_no == 0 and first_tools) else tools
            if offered:
                body["tools"] = offered
                if round_no == 0 and (self.team.delegate == "always" or force_tool):
                    body["tool_choice"] = "required"
            msg, reply = self._conduct(body, on_text)
            calls = [c for c in msg.get("tool_calls") or [] if (c.get("function") or {}).get("name") in self.by_tool]
            if not calls:
                return self._completion(msg.get("content") or "", trace, started, reply, pictures=pictures,
                                        on_text=on_text)
            jobs = [(c, self.by_tool[c["function"]["name"]], _args(c)) for c in calls]
            # A calculation is checked before it goes out: a 4B reasoning agent's long multiplication was
            # handed over wrong twice on the E5 (2026-11-26; right partial products, wrong sum).
            handing = len(jobs) == 1 and jobs[0][2].get("hand_over") is True and jobs[0][1].role != "reasoning"
            streamed = handing and on_text is not None and self.post_stream is not None
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                # the agents do not see the conversation: they are told its language (the E5, 2026-11-26:
                # a Japanese question asked in English came back in English)
                note = f"\n\n(Answer in {lang}.)" if lang else ""
                def run(j):
                    if j[1].is_media:
                        job = self._picture_job if j[1].is_image else self._video_job
                        text, problem, pic = job(j[1], j[2])
                        if pic is not None:
                            pictures.append(pic)
                        return text, problem
                    return self._ask(j[1], str(j[2].get("task") or "") + note, sampling, on_text if streamed else None,
                                     pictures=recent if j[1].see else None)
                results = list(pool.map(run, jobs))
            for (c, agent, a), (text, problem) in zip(jobs, results):
                trace.append({"agent": agent.name, "task": str(a.get("task") or ""), "chars": len(text),
                              **({"problem": problem} if problem else {})})
            force_tool = False
            if pictures and tools is not None and all(a.is_media for _, a, _ in jobs):
                tools = []  # the picture is made: the conductor now only says what it shows
            text0, problem0 = results[0]
            if handing and problem0 is None:
                if on_text is not None and not streamed:
                    on_text(text0)
                return self._completion(text0, trace, started, None, handed_to=jobs[0][1].name,
                                        pictures=pictures, on_text=on_text)
            convo.append({"role": "assistant", "content": msg.get("content") or "",
                          "tool_calls": [c for c, _, _ in jobs]})
            for (c, agent, _), (text, problem) in zip(jobs, results):
                check = (CHECK_NOTE if agent.role == "reasoning" else "")
                convo.append({"role": "tool", "tool_call_id": c.get("id") or "", "name": c["function"]["name"],
                              "content": text + check if problem is None
                              else f"(the {agent.name} agent {problem}; answer without it or ask again)"})
        # Enough rounds: the conductor answers from what it has.
        msg, reply = self._conduct({"messages": convo, **sampling, **self.team.conductor.template}, on_text)
        return self._completion(msg.get("content") or "", trace, started, reply, pictures=pictures, on_text=on_text)

    def _completion(self, text: str, trace: list[dict], started: float, reply: dict | None,
                    handed_to: str | None = None, pictures: list[dict] | None = None,
                    on_text: Callable[[str], None] | None = None) -> dict:
        text = strip_thinking(text)
        if pictures:
            # the pictures go under the answer as Markdown images (the chat page shows them)
            shown = "".join(f"\n\n![{p['prompt'][:80].replace(']', ')').replace(chr(10), ' ')}]({p['url']})"
                            for p in pictures)
            text += shown
            if on_text is not None:
                on_text(shown)
        return {
            "id": f"chatcmpl-conductor-{int(started * 1000)}",
            "object": "chat.completion",
            "created": int(started),
            "model": "conductor",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            "usage": (reply or {}).get("usage") or {},
            "x_conductor": {"asked": trace, "handed_to": handed_to, "seconds": round(time.time() - started, 2),
                            **({"pictures": pictures} if pictures else {})},
        }


# ---------------------------------------------------------------- the gateway


def _event(base: dict, delta: dict, finish: str | None = None) -> bytes:
    chunk = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"


def make_gateway(orchestra: Orchestra, host: str, port: int, ready: Callable[[], bool] = lambda: True,
                 log: Callable[[str], None] = lambda s: None, handoff=None) -> ThreadingHTTPServer:
    """``handoff`` (a ``handoff.Handoff`` on the conductor's llama-server) carries long chats on: the older
    part of a chat that nears the end of the conductor's context is summarized into a memo first."""
    team = orchestra.team

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # noqa: D401 - quiet: the members' logs say enough
            pass

        def _send(self, code: int, body: dict) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                ok = ready()
                self._send(200 if ok else 503, {"status": "ok" if ok else "loading model"})
            elif self.path == "/v1/models":
                self._send(200, {"object": "list", "data": [{"id": "conductor", "object": "model",
                                                             "owned_by": "gpuensemble"}]})
            elif self.path.split("?")[0] in ("/chat", "/chat/"):
                from .chatpage import PAGE
                data = PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path.startswith("/conductor/media/"):
                key, _, ext = self.path[len("/conductor/media/"):].split("?")[0].partition(".")
                found = orchestra.media.get_file(key) if MEDIA_KEY.match(key) else None
                if found is None or found[1] != ext:
                    self._send(404, {"error": {"message": "no such picture or video"}})
                    return
                data, ext = found
                self.send_response(200)
                self.send_header("Content-Type", MEDIA_TYPES[ext])
                self.send_header("Cache-Control", "max-age=86400")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            elif self.path == "/conductor/status":
                b = orchestra.board
                with b.lock:
                    self._send(200, {
                        "members": [{"name": m.name, "role": m.label, "role_key": m.role or "", "model": m.model, "gpu": m.gpu,
                                     "port": m.port, "conductor": m.conductor, "image": m.is_image, "video": m.is_video, "see": m.see}
                                    for m in team.members],
                        "active": [{"agent": t.agent, "task": t.task[:200], "progress": t.progress,
                                    "seconds": round(time.time() - t.started, 1)} for t in b.active],
                        "done": [{"agent": t.agent, "task": t.task[:200], "seconds": round(t.seconds or 0, 1),
                                  "error": t.error} for t in b.done],
                    })
            else:
                self._proxy("GET")

        def _proxy(self, method: str) -> None:
            """Anything else goes to the conductor's own llama-server: its chat page (``/``), whose questions
            come back here (``/v1/chat/completions``) and so go through the team, and its other endpoints."""
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length) if length else None
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in ("content-type", "accept", "accept-encoding", "if-none-match", "if-modified-since")}
            req = urllib.request.Request(f"http://127.0.0.1:{team.conductor.port}{self.path}", data=data,
                                         headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=AGENT_TIMEOUT) as r:
                    status, rh, body = r.status, r.headers, r.read()
            except urllib.error.HTTPError as e:
                status, rh, body = e.code, e.headers, e.read()
            except OSError as e:
                self._send(502, {"error": {"message": f"the conductor's model did not answer: {e}"}})
                return
            self.send_response(status)
            for k, v in rh.items():
                if k.lower() in ("content-type", "content-encoding", "etag", "last-modified", "cache-control"):
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):  # noqa: N802
            if self.path not in ("/v1/chat/completions", "/chat/completions"):
                self._proxy("POST")
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
                request = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError) as e:
                self._send(400, {"error": {"message": f"not JSON: {e}"}})
                return
            if not ready():
                self._send(503, {"error": {"message": "the team is still loading"}})
                return
            if request.get("tools"):
                self._pass_through(request)
                return
            if request.get("stream"):
                self._stream(request)
                return
            if handoff is not None:
                request, _ = handoff.prepare_waiting(request, lambda: None, lambda: None)
            try:
                completion = orchestra.answer(request)
            except (OSError, ValueError, urllib.error.URLError) as e:
                log(f"conductor: error: {e}")
                self._send(502, {"error": {"message": f"the conductor failed: {e}"}})
                return
            self._said(completion)
            self._send(200, completion)

        def _said(self, completion: dict) -> None:
            asked = completion["x_conductor"]["asked"]
            log(f"conductor: answered in {completion['x_conductor']['seconds']:.1f} s"
                + (f", asked {', '.join(a['agent'] for a in asked)}" if asked else ", by itself"))

        def _stream(self, request: dict) -> None:
            """Server-sent events: the conductor's words as they are generated."""
            started = time.time()
            base = {"id": f"chatcmpl-conductor-{int(started * 1000)}", "created": int(started), "model": "conductor"}
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(_event(base, {"role": "assistant"}))
                self.wfile.flush()

                def on_text(text: str) -> None:
                    if text:
                        self.wfile.write(_event(base, {"content": text}))
                        self.wfile.flush()

                def keepalive() -> None:
                    self.wfile.write(b": keepalive\n\n")
                    self.wfile.flush()
                end = dict(base)
                if handoff is not None:
                    from .handoff import done_note, working_note
                    note = working_note(request)
                    request, info = handoff.prepare_waiting(request, lambda: on_text(note), keepalive)
                    on_text(done_note(info) or "")
                try:
                    completion = orchestra.answer(request, on_text=on_text)
                    self._said(completion)
                    end["x_conductor"] = completion["x_conductor"]  # who was asked, on the last chunk
                except (ValueError, urllib.error.URLError) as e:
                    log(f"conductor: error: {e}")
                    on_text(f"\n(the conductor failed: {e})")
                self.wfile.write(_event(end, {}, "stop"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            except OSError:
                pass  # the client went away

        def _pass_through(self, request: dict) -> None:
            """The client's own tools: the conductor's server answers it directly."""
            req = urllib.request.Request(f"http://127.0.0.1:{team.conductor.port}/v1/chat/completions",
                                         data=json.dumps(request).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=AGENT_TIMEOUT) as r:
                    self.send_response(r.status)
                    self.send_header("Content-Type", r.headers.get("Content-Type") or "application/json")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        piece = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                        if not piece:
                            break
                        self.wfile.write(piece)
                        self.wfile.flush()
                    self.close_connection = True
            except urllib.error.HTTPError as e:
                self._send(e.code, {"error": {"message": e.read().decode("utf-8", "replace")}})
            except OSError as e:
                self._send(502, {"error": {"message": f"the conductor's model did not answer: {e}"}})

    class Server(ThreadingHTTPServer):
        def handle_error(self, request, client_address):  # noqa: D401
            import sys
            if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
                return  # a client that went away (seen on Windows as WinError 10054)
            super().handle_error(request, client_address)

    return Server((host, port), Handler)


def format_team(seats: list[Seat]) -> str:
    lines = ["conductor mode: one model per card", ""]
    for s in seats:
        m = s.member
        who = "conductor" if m.conductor else f"agent {m.name}" + (f" ({m.role})" if m.role and m.role != m.name else "")
        if m.is_media:
            what = "pictures" if m.is_image else "videos"
            from .imagegen import MEDIA_MODELS, engine_of
            runner = "ComfyUI" if any(x["id"] == m.model.lower() and engine_of(x) == "comfyui"
                                      for x in MEDIA_MODELS) else "stable-diffusion.cpp"
            lines.append(f"  {who:<28} {m.gpu:<8} {m.model}  {what} ({runner})  (port {m.port})")
            continue
        if s.remote:
            lines.append(f"  {who:<28} {_rpc_host(s.device):<8} {m.model}  on the other PC ({s.device.name}; "
                         f"it plans the model on its own cards)  (port {m.port})")
            continue
        speed = getattr(s.plan, "tokens_per_second", 0.0)
        ram = getattr(s.plan, "cpu_bytes", 0) / 1024**3
        lines.append(f"  {who:<28} {m.gpu:<8} {getattr(s.model, 'name', m.model)}"
                     f"  ~{speed:.1f} tok/s" + (f", {ram:.1f} GiB in RAM" if ram >= 0.1 else "")
                     + (", reads pictures" if m.see else "") + f"  (port {m.port})")
    for s in seats:
        for note in s.notes:
            lines.append(f"  note: {s.member.name}: {note}")
    return "\n".join(lines)


# ---------------------------------------------------------------- choosing the team

# Which of the agents' fields a model is known for, by words in its catalog id. Everything else is
# taken as general; the role's instructions still point any model at its field.
ROLE_HINTS = {
    "code": ("coder", "devstral", "codestral"),
    "reasoning": ("gpt-oss", "think", "phi-4", "-r1", "reason"),
}
# Families whose chat templates carry tool calls in llama.cpp, which the conductor needs to ask.
CONDUCTOR_FAMILIES = ("qwen", "gpt-oss", "mistral", "ministral", "devstral", "gemma-4", "granite", "glm",
                      "nemotron", "llama-4", "hy3", "minimax", "deepseek", "step-", "mimo")
AGENT_ROLES = ("code", "reasoning", "general")  # the order agents are given their fields in
CONDUCTOR_MIN_SPEED = 15.0  # tokens/s: the conductor speaks before and after every agent
AGENT_MIN_SPEED = 10.0
BOUNDED_THINKERS = ("gpt-oss",)  # reason within a set effort; others are asked not to think
# Model families that read pictures when given their projector (``mmproj``), by catalog id; an entry's own
# ``"vision": true/false`` decides first.
VISION_FAMILIES = re.compile(r"^(?:qwen3\.5-|qwen3\.6-|qwen3\.8-27b|gemma-4-|gemma-3-|mistral-small-|ministral-3-|"
                             r"mistral-medium-3|llama-4-|nemotron-3\.5-super-vl|qwen3-vl|qwen2\.5-vl)")


def can_see(entry: dict) -> bool:
    """Whether a catalog model reads pictures (with its projector)."""
    if "vision" in entry:
        return bool(entry["vision"])
    return bool(VISION_FAMILIES.match(str(entry.get("id", "")).lower()))


AGENT_MIN_PARAMS_B = 14.0  # 4B and 9B agents got sums and drawings wrong (E5 runs, 2026-11-26)
THINKING_MIN_PARAMS_B = 14.0  # smaller models reasoned for thousands of tokens on one-line questions


def role_of(entry: dict) -> str:
    key = str(entry.get("id", "")).lower()
    for role, words in ROLE_HINTS.items():
        if any(w in key for w in words):
            return role
    return "general"


def can_conduct(entry: dict) -> bool:
    key = str(entry.get("id", "")).lower()
    return any(f in key for f in CONDUCTOR_FAMILIES)


@dataclass
class Pick:
    """The model chosen for one card, and why."""
    entry: dict
    plan: object
    speed: float
    seat: list = field(default_factory=list)  # the cards it runs on


def _seats_of(devices: list[Device]) -> list[list[Device]]:
    """Where a member can sit: each card of this PC alone, and each other PC that runs models itself
    with all of its cards (its worker plans the model on them)."""
    seats = [[d] for d in devices if not d.is_remote]
    by_pc: dict[str, list[Device]] = {}
    for d in devices:
        if d.is_remote and d.rpc_serve:
            by_pc.setdefault(d.rpc or "", []).append(d)
    seats += list(by_pc.values())
    return seats


def _vram(seat: list[Device]) -> int:
    return sum(d.usable_bytes for d in seat)


def pick_team(entries: list[dict], devices: list[Device], host: Host, context: int,
              profile: Callable[[dict], object], make_plan: Callable,
              base_port: int = 8090, have: Callable[[dict], bool] | None = None,
              min_params_b: float = AGENT_MIN_PARAMS_B,
              painters: list[dict] | None = None) -> tuple[Team, list[Pick]]:
    """A team for these cards: the strongest model that can conduct on the largest card (decided
    2026-11-26), then on each other card, largest first, the best model for the next field
    (code, reasoning, general, general, ...).

    "Best" is the catalog's rank among the models that fit the card alone and reach a minimum speed;
    a model known for the field (``ROLE_HINTS``) comes before others. An agent has at least
    ``min_params_b`` billion parameters: cards that fit nothing that large alone run one model
    together (``"gpu": "CUDA1+CUDA2"``); only when even that fails are smaller agents taken. A member whose model keeps
    weights in RAM leaves that much less RAM to the next ones. ``profile(entry)`` gives a model's
    profile or raises (not read yet); ``make_plan(model, devices, host, context=)`` places it.

    With ``have(entry)`` (the model is downloaded on this PC), a card of this PC gets a model that is
    here whenever one fits it fast enough, so that starting downloads nothing (decided
    2026-11-26: 手元優先); ``better`` tells what the list would pick without that. A PC that runs its member
    itself fetches the model there, so its seat is picked by rank alone.
    """
    from .plan import PlanError

    # picture members ({"model": ..., "gpu": ...}) take their cards first; the others share the rest
    painters = list(painters or [])
    held_devices = [find_device(p["gpu"], devices) for p in painters]
    held = {id(d) for d in held_devices}
    devices = [d for d in devices if id(d) not in held]
    seats = sorted(_seats_of(devices), key=_vram, reverse=True)
    if len(seats) < (1 if painters else 2):  # a conductor and a picture member are a team too
        raise ValueError("conductor mode needs at least two cards (or another PC that runs models itself); "
                         f"there {'is one' if seats else 'are none'}")
    ranked = sorted(entries, key=lambda e: e.get("rank", 999))
    ram = host.ram_bytes
    profiles: dict[str, object] = {}

    def profile_once(entry: dict):
        key = entry["id"]
        if key not in profiles:
            try:
                profiles[key] = profile(entry)
            except Exception as e:  # not read yet, or a kept copy this version cannot use
                profiles[key] = e
        if isinstance(profiles[key], Exception):
            raise LookupError(str(profiles[key]))
        return profiles[key]

    def fits(seat: list[Device], min_speed: float, want=lambda e: True) -> Pick | None:
        for entry in ranked:
            if not want(entry):
                continue
            try:
                model = profile_once(entry)
                plan = make_plan(model, seat, replace(host, ram_bytes=max(0, ram)), context=context)
            except (PlanError, LookupError, OSError, ValueError):
                continue
            speed = getattr(plan, "tokens_per_second", 0.0)
            if seat[0].is_remote and getattr(plan, "on_other_pc", None) is not None:
                speed = plan.tokens_per_second_on_other_pc
            if speed >= min_speed:
                return Pick(entry, plan, speed, seat)
        return None

    def choose(seat: list[Device], min_speed: float, *wants) -> Pick | None:
        """The first of ``wants`` that something fits, among the downloaded models first."""
        local = have is not None and not seat[0].is_remote
        for only in (((have,) if strict else (have, None)) if local else (None,)):
            for want in wants:
                pick = fits(seat, min_speed, (lambda e, w=want, o=only: w(e) and o(e)) if only else want)
                if pick is not None:
                    return pick
        return None

    def gpu_name(seat: list[Device]) -> str:
        d = seat[0]
        if d.is_remote:
            return d.rpc.rpartition(":")[0]
        return "+".join(x.llama_device or x.name for x in seat)

    strict = False  # True: this PC's cards take downloaded models only
    head = choose(seats[0], CONDUCTOR_MIN_SPEED, can_conduct)
    if head is None:
        raise ValueError(f"no model in the list can conduct on {seats[0][0].name} at {CONDUCTOR_MIN_SPEED:g} "
                         "tokens/s or more (`catalog --update` reads the models' sizes first)")
    if not seats[0][0].is_remote:
        ram -= getattr(head.plan, "cpu_bytes", 0)

    def staff(rest: list[list[Device]], ram_left: int, smallest: float, merge: bool = True):
        """Agents for the other seats, largest first. Models under ``smallest`` billion parameters
        got sums and drawings wrong in the E5 runs (2026-11-26: 小さいモデルの性能が問題), so
        a card that fits nothing that large alone joins the other such cards of this PC, and they
        run one bigger model together."""
        nonlocal ram
        ram = ram_left
        picks, agents, spare = [], [], []

        def seat_one(seat: list[Device]) -> bool:
            nonlocal ram
            i = len(agents)
            role = AGENT_ROLES[min(i, len(AGENT_ROLES) - 1)]
            used = {p.entry["id"] for p in [head, *picks]}
            ok = (lambda e: float(e.get("params_b") or 0) >= smallest)
            # a model known for the field first, then one not in the team yet (two of the same model
            # add little), then any
            wants = ([lambda e: ok(e) and role_of(e) == role] if role != "general" else []) + \
                [lambda e: ok(e) and e["id"] not in used, ok]
            pick = choose(seat, AGENT_MIN_SPEED, *wants)
            if pick is None:
                return False
            if not seat[0].is_remote:
                ram -= getattr(pick.plan, "cpu_bytes", 0)
            picks.append(pick)
            name = role if role not in [a["name"] for a in agents] else f"{role}{i + 1}"
            big = float(pick.entry.get("params_b") or 0) >= THINKING_MIN_PARAMS_B
            # Qwen-style thinking ran 4.7k-8k tokens on one long multiplication, even at 27B, and filled
            # the context (r2, r8); the conductor checks reasoning answers instead. gpt-oss reasons
            # in a bounded way whatever the switch says.
            bounded = any(f in str(pick.entry.get("id", "")).lower() for f in BOUNDED_THINKERS)
            agents.append({"name": name, "role": role, "model": pick.entry["id"], "gpu": gpu_name(seat),
                           "think": bool(role == "reasoning" and big and bounded)})
            return True

        for seat in rest:
            if not seat_one(seat) and not seat[0].is_remote:
                spare.append(seat[0])
        if smallest > 0 and len(spare) == 1:
            # one card left over: it joins the smallest other agent of this PC, which may then run a
            # bigger model (and the card is not left idle)
            mates = [p.seat for p in picks if not p.seat[0].is_remote]
            if mates and merge:
                mate = min(mates, key=_vram)
                regrouped = [s for s in rest if s is not mate and s[0] is not spare[0]] + [mate + spare]
                return staff(sorted(regrouped, key=_vram, reverse=True), ram_left, smallest, merge=False)
        if len(spare) >= 2 and smallest > 0 and seat_one(sorted(spare, key=lambda d: d.usable_bytes, reverse=True)):
            spare = []
        idle.extend(spare)
        return picks, agents

    ram_after_head = ram
    idle: list[Device] = []
    picks = agents = None
    if have is not None and min_params_b > 0:
        # downloaded models first, joining cards where needed (r8: a downloaded 27B on two joined
        # cards rather than a 20B to download for each card); kept only if no card of this PC is idle
        strict = True
        picks, agents = staff(seats[1:], ram_after_head, min_params_b)
        strict = False
        if not agents or idle:
            picks = agents = None
        idle = []
    if agents is None:
        picks, agents = staff(seats[1:], ram_after_head, min_params_b)
    if not agents and min_params_b > 0:
        # nothing that large fits the other cards even together: small agents are better than none
        # (their sums go back to the conductor to check)
        picks, agents = staff(seats[1:], ram_after_head, 0.0)
    picks = [head, *picks]
    from .imagegen import download_gib, find_model
    for i, p in enumerate(painters):
        role = p.get("role") or "image"
        model = find_model(p["model"], role)
        same = sum(1 for q in painters[:i] if (q.get("role") or "image") == role)
        name = role if same == 0 else f"{role}{same + 1}"
        agents.append({"name": name, "role": role, "model": model["id"], "gpu": p["gpu"]})
        picks.append(Pick({"id": model["id"], "name": model["name"], "file_gib": download_gib(model)}, None, 0.0,
                          [held_devices[i]]))
    if not agents:
        raise ValueError("no model fits the other cards fast enough to be an agent")
    data = {"conductor": {"model": head.entry["id"], "gpu": gpu_name(seats[0]), "think": False},
            "agents": agents}
    # One member reads the pictures the user attaches: the conductor when its model can (on another PC,
    # that PC's worker loads the projector), else the first agent whose model can. Its projector takes
    # VRAM, so only one.
    if can_see(head.entry):
        data["conductor"]["see"] = True
    else:
        for a, p in zip(agents, picks[1:]):
            if a.get("role") not in ("image", "video") and can_see(p.entry):
                a["see"] = True
                break
    return parse_team(data, base_port), picks


def team_json(team: Team) -> dict:
    """A team as its file form, to save and edit (``--team``)."""
    def one(m: Member) -> dict:
        d = {"model": m.model, "gpu": m.gpu}
        if not m.conductor:
            d = {"name": m.name, "role": m.role, **d}
        if m.think is not None:
            d["think"] = m.think
        if m.see:
            d["see"] = True
        return d
    return {"delegate": team.delegate, "conductor": one(team.conductor), "agents": [one(a) for a in team.agents]}


def format_picks(team: Team, picks: list[Pick]) -> str:
    """The team ``pick_team`` chose, one line per member, for the ``team`` command and ``up``."""
    lines = ["conductor mode: the team picked for these cards", ""]
    for m, p in zip(team.members, picks):
        who = "conductor" if m.conductor else f"agent {m.name}"
        if m.is_media:
            lines.append(f"  {who:<20} {m.gpu:<14} {p.entry.get('name', m.model):<30} "
                         + ("pictures" if m.is_image else "videos"))
            continue
        think = ", thinks first" if m.think else ""
        see = ", reads pictures" if m.see else ""
        lines.append(f"  {who:<20} {m.gpu:<14} {p.entry.get('name', m.model):<30} ~{p.speed:.1f} tok/s{think}{see}")
    return "\n".join(lines)


def run_info(seats: list[Seat], host: str, port: int) -> dict:
    """What ``up --mode conductor`` writes to the run file for ``monitor``: the gateway's address, and
    each member with its card (as a stage, so the monitor reads the card) and its own server's port."""
    import os

    from .monitor import VERSION, cuda_index

    members, stages = [], []
    for s in seats:
        m = s.member
        members.append({"name": m.name, "role": m.label, "model": m.model, "gpu": m.gpu, "port": m.port,
                        "conductor": m.conductor, "here": not s.remote})
        for d in (s.devices if not s.remote else s.devices[:1]):
            stages.append({
                "gpu": d.name, "here": not s.remote,
                "index": cuda_index(d.llama_device) if not s.remote else None,
                "rpc": d.rpc if s.remote else None,
                "llama_device": d.llama_device if s.remote else None,
                "first": None, "last": None, "seconds": None, "cpu_experts": False,
                "member": m.name,
            })
    shown = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return {"version": VERSION, "mode": "conductor", "model": "conductor", "host": shown, "port": port,
            "pid": os.getpid(), "started": time.time(), "seconds_per_token": None, "cpu_layers": 0,
            "stages": stages, "members": members}


def team_state(team: Team, picks: list[Pick], pcs: dict[str, str], better: list[dict] | None = None) -> dict:
    """The picked team as the app's ``state`` shows it (``appstate``): ``pcs`` names the PC behind
    each RPC endpoint."""
    members = []
    for m, p in zip(team.members, picks):
        d = p.seat[0] if p.seat else None
        remote = bool(d is not None and d.is_remote)
        members.append({
            "name": m.name, "role": m.role or "", "label": m.label, "conductor": m.conductor,
            "model": m.model, "model_name": p.entry.get("name", m.model),
            "gpus": [x.name for x in p.seat], "here": not remote,
            "pc": (pcs.get(d.rpc, d.rpc) if remote else "this PC") if d is not None else "this PC",
            "speed": round(p.speed, 1), "think": bool(m.think),
            "file_gib": p.entry.get("file_gib"),
        })
    return {"members": members, "delegate": team.delegate, "error": None, "better": list(better or [])}


def better_picks(team: Team, picks: list[Pick], best: Team, best_picks: list[Pick]) -> list[dict]:
    """Where the list would pick a better-ranked model than the downloaded one ``pick_team(have=...)``
    chose: what to propose (``team --best`` and the app start that team)."""
    out = []
    for m, p, b, bp in zip(team.members, picks, best.members, best_picks):
        if m.gpu != b.gpu or bp.entry["id"] == p.entry["id"]:
            continue
        if bp.entry.get("rank", 999) >= p.entry.get("rank", 999):
            continue
        out.append({"name": m.name, "conductor": m.conductor, "gpu": m.gpu, "gpus": [d.name for d in bp.seat],
                    "model": bp.entry["id"], "model_name": bp.entry.get("name", bp.entry["id"]),
                    "speed": round(bp.speed, 1), "file_gib": bp.entry.get("file_gib"),
                    "instead_of": p.entry["id"], "instead_of_name": p.entry.get("name", p.entry["id"])})
    return out


def format_better(better: list[dict]) -> str:
    if not better:
        return ""
    lines = ["", "better models in the list (not downloaded; `team --best` shows that team, "
                 "`up --mode conductor --best` downloads and starts it):"]
    for b in better:
        who = "conductor" if b["conductor"] else f"agent {b['name']}"
        size = f", {b['file_gib']:.1f} GiB to download" if b.get("file_gib") else ""
        lines.append(f"  {who:<20} {b['gpu']:<14} {b['model_name']} ~{b['speed']:.1f} tok/s{size} "
                     f"(instead of {b['instead_of_name']})")
    return "\n".join(lines)
