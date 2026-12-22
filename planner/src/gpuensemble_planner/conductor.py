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

from . import cadenza as cadenza_mod, catalogs, debate, runaway, thinking, voice, web
from .devices import GIB, Device, Host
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
    "You are the conductor of a team of AI agents, each running on its own GPU: GPUEnsemble links the GPUs of "
    "this PC (and of other PCs on its network) and gives each agent a field. You are not one of the agents and "
    "have no field of your own: your job is to pass each request to the agents whose fields cover it and to "
    "give the user the result. Never answer that a request is outside your field or your role: when an "
    "agent's field covers it, ask that agent. Greetings, small talk and everyday questions that no agent's "
    "field covers you answer yourself, briefly: never turn them down. Say that something cannot be done only "
    "when it is work no agent can do and you cannot answer in words (a picture without a picture agent), and "
    "then say in one sentence what this team can do instead. "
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
    "camera, style, light); the video is shown to the user under your answer. "
    "Picture agents make them from your description alone; they cannot see the user's pictures. A video agent "
    "that starts from a picture gets the user's latest picture as the clip's first frame (its tool says so): "
    "then describe what happens and how it moves, not what the picture already shows. "
    "At most 4 pictures or videos are made in one answer: when the user asks for more, make 4 "
    "different ones now and say that the rest can be made by asking again."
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
# Pictures and videos one answer may make: on the E5 (2026-12-04) a conductor asked for ten pictures at once in
# one round, and the picture member spent three minutes on them.
MAX_MEDIA_JOBS = 4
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
    # a video member's clip size ("832x480", the landscape shape), when not the model's own: set by the team
    # file, or by ``seat_team`` for a card smaller than the model wants (``small_size`` in imagegen)
    size: str = ""
    # a video member's longest clip in seconds, when the user chose one (``up --video-seconds``, the app's
    # choice of 5/10/15 s, a team file's "seconds"); 0: the model's own cap (MiniMax H3 5 s)
    seconds: float = 0.0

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


LONGEST_SECONDS = 60.0  # the longest clip a user may choose (MiniMax H3's recipe was tried at 5 and 14 s)


def _seconds(value, name: str) -> float:
    """A team file's "seconds" (a video member's longest clip): 0 when not given."""
    if value in (None, "", 0):
        return 0.0
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: \"seconds\" is a number of seconds") from None
    if not 0 < seconds <= LONGEST_SECONDS:
        raise ValueError(f"{name}: \"seconds\" is more than 0 and at most {LONGEST_SECONDS:.0f}")
    return seconds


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
                      see=bool(d.get("see")), size=str(d.get("size") or ""), seconds=_seconds(d.get("seconds"), name))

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


# VRAM a projector needs beyond its file while it reads a picture (its compute buffers), on the safe side.
# Measured once, on an RTX 3050 Laptop with Qwen3.5-4B's reader (mmproj-F16, 641 MiB; 2026-12-14): 871 MiB
# once loaded and 945 MiB while it read a 1280x960 picture, so about 300 MiB beyond the file.
PROJECTOR_WORK_BYTES = 512 * 1024**2


def plan_with_projector(plan_on: Callable[[list[Device]], object], cards: list[Device], room: int):
    """(plan, cards) for a model that reads pictures: ``room`` bytes kept for its projector on the card llama.cpp
    loads it on, the first of ``-dev`` (``--mmproj-device`` follows ``--device``), which is the plan's first stage.
    The planner may order the cards differently from the seat: on the E5 the conductor on both 2080 SUPERs was
    planned with GPU1 first while the room was kept on GPU0, and the projector (885 MiB) did not fit on GPU1
    (2026-12-04). The room goes to the plan's first card, planned again until that card has it."""
    reserved = {cards[0].name}
    while True:
        group = [replace(d, reserve_bytes=d.reserve_bytes + room) if d.name in reserved else d for d in cards]
        plan = plan_on(group)
        stages = getattr(plan, "stages", None)
        first = next((st.device for st in stages if st.n_layers), None) if isinstance(stages, (list, tuple)) else None
        if first is None or first in reserved or first not in {d.name for d in cards}:
            return plan, group
        reserved.add(first)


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
            # on another PC: that PC's worker runs it on its largest card (serving.launch_media)
            if len(group) > 1:
                raise ValueError(f"{m.name}: a {what} member runs on one card")
            from .imagegen import find_model, parse_size
            media = find_model(m.model, "image" if m.is_image else "video")  # in the list (raises otherwise)
            notes = []
            if m.is_video:
                parse_size(m.size)  # a size the team file gives must read (raises otherwise)
                small = media.get("small_size")
                if not m.size and small and group[0].usable_bytes < float(media.get("vram_gib") or 0) * GIB:
                    m.size = f"{small[0]}x{small[1]}"
                    notes.append(f"clips at {m.size}: the card has {group[0].usable_bytes / GIB:.1f} GiB and "
                                 f"{media['name']} wants about {media['vram_gib']:.0f} GiB at its own size")
            seats.append(Seat(m, group, None, None, None, None, notes))  # sd-server: no llama.cpp plan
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
        share = replace(host, ram_bytes=max(0, ram))
        if mmproj:
            room = os.path.getsize(mmproj) + PROJECTOR_WORK_BYTES
            plan, group = plan_with_projector(lambda g: make_plan(model, g, share, context=context), group, room)
        else:
            plan = make_plan(model, group, share, context=context)
        ram -= plan.cpu_bytes
        seats.append(Seat(m, group, plan, model, path, mmproj, notes))
    return seats


# ---------------------------------------------------------------- the conductor's work


def _longest_seconds(agent: Member) -> float | None:
    """The longest clip a video member's model makes, in seconds (None for a model not in the list)."""
    from . import imagegen

    try:
        return imagegen.longest_seconds(imagegen.find_model(agent.model, "video"), agent.seconds or None)
    except (LookupError, KeyError, ValueError, TypeError):
        return None


def takes_picture(agent: Member) -> bool:
    """Whether a video member starts a clip from a picture (MiniMax H3's recipe is image to video)."""
    from . import imagegen

    if not agent.is_video:
        return False
    model = next((m for m in imagegen.MEDIA_MODELS if m["id"] == agent.model.lower()), None)
    return model is not None and imagegen.engine_of(model) == "comfyui"


def tools_for(agents: list[Member]) -> list[dict]:
    tools = []
    for a in agents:
        # the length the member can make goes into the description: asked for 10 s, MiniMax H3 made its
        # 5 s cap without a word, and the user only saw that every clip was 5 s (2026-12-04)
        seconds_note = "Length in seconds, when the user asked for one."
        longest = _longest_seconds(a) if a.is_video else None
        if longest:
            seconds_note += (f" This agent makes clips of at most {longest:.1f} s; for a longer one it makes "
                             f"{longest:.1f} s, so tell the user that before asking.")
        if a.is_video and takes_picture(a):
            tools.append({
                "type": "function",
                "function": {
                    "name": f"ask_{a.name}",
                    "description": f"Make a short video with the {a.name} agent. Its field: {a.description} "
                                   "When the user attached a picture (now or earlier in this conversation), the "
                                   "clip starts from the latest one as its first frame and keeps its character, "
                                   "outfit and style: describe what happens and how it moves.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {"type": "string",
                                     "description": "A detailed description of the clip in English: what moves "
                                                    "and how, camera, speech or sounds; with a picture, what "
                                                    "happens to what it shows."},
                            "from_picture": {"type": "boolean",
                                             "description": "Start from the user's latest picture (default true "
                                                            "when there is one); false for a clip of something "
                                                            "else."},
                            "shape": {"type": "string", "enum": list(VIDEO_SHAPES),
                                      "description": "The shape of the video (default: the picture's shape, "
                                                     "else landscape)."},
                            "seconds": {"type": "number", "description": seconds_note},
                            "continue_last": {"type": "boolean",
                                              "description": "Continue the last video this team made in this "
                                                             "chat from where it ends, with the same motion and "
                                                             "sound (default true when the user asks for what "
                                                             "happens next in it). The task then says what "
                                                             "happens next."},
                        },
                        "required": ["task"],
                    },
                },
            })
            continue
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
                            "seconds": {"type": "number", "description": seconds_note},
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


def _where(m: Member) -> str:
    return "on another PC" if m.gpu == "remote" or "." in m.gpu or ":" in m.gpu else f"on {m.gpu} of this PC"


def team_briefing(team: Team) -> str:
    """What the conductor is told about its team when concerto mode starts: who it is, each agent's field,
    model and place, and how to ask it. On the E5 (2026-12-04) a conductor that knew its agents only from the
    tool list answered a video request itself, as if it were one of the agents, and said that it was outside
    its field."""
    c = team.conductor
    lines = ["Your team (concerto mode of GPUEnsemble, set when it started):",
             f"- You: the conductor, model {c.model}, {_where(c)}"
             + (", you see the pictures the user attaches" if c.see else "") + ". You have no field of your own."]
    for a in team.agents:
        if a.is_video:
            how = f"call ask_{a.name} with an English description of one clip; one call = one clip"
            if takes_picture(a):
                how += ("; when the user attached a picture, the clip starts from it (first frame) and keeps its "
                        "character and style")
        elif a.is_image:
            how = f"call ask_{a.name} with an English description of one picture; one call = one picture"
        else:
            how = (f"call ask_{a.name} with a self-contained task"
                   + ("; it sees the pictures the user attaches" if a.see else ""))
        lines.append(f"- {a.name} ({a.label}): model {a.model}, {_where(a)}. Field: {a.description} "
                     f"How to ask: {how}.")
    # (the E5, 2026-12-04: a gpt-oss-20b conductor with code, picture and video agents turned down a chat about
    # cats, as no agent's field covered it)
    lines.append("Every request goes to the agent whose field covers it; you put the results together. Greetings, "
                 "small talk and everyday questions that no field covers you answer yourself.")
    lines.append("An agent works only when you call its tool: writing that you sent or asked something does not "
                 "send it. Pictures and videos are made while you answer: when your answer ends, each one you asked "
                 "for is shown under it (or failed), and nothing goes on running between messages. When the user asks "
                 "whether one is still being made, say that; when they want one again or changed, call the tool "
                 "again with a new, complete description.")
    return "\n".join(lines)


def _open(port: int, body: dict, timeout: float):
    """The open answer to a chat request to a member's llama-server (see thinking.send for the one retry)."""
    def call(body: dict):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                     data=json.dumps(body).encode("utf-8"),
                                     headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=timeout)
    return thinking.send(f"127.0.0.1:{port}", body, call, thinking.urllib_refusal)


def post_json(port: int, body: dict, timeout: float = AGENT_TIMEOUT) -> dict:
    with _open(port, body, timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_json(port: int, body: dict, timeout: float = AGENT_TIMEOUT):
    """The chunks of a streamed chat request to a member's llama-server, as they come."""
    with _open(port, body, timeout) as r:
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


# Words that ask for an attached picture to move: a video of it, though the word "video" is not said.
ANIMATE_WORDS = re.compile(
    r"動かして|動かす|動かせ|動かしたい|動き出|動くように|動いて|アニメにして|アニメ化|"
    r"\b(?:animate|bring (?:it|this|her|him|them) to life|make (?:it|this) move)", re.IGNORECASE)


def _last_user_text(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user":
            text = m.get("content")
            if isinstance(text, list):  # OpenAI content parts
                text = " ".join(str(p.get("text") or "") for p in text if isinstance(p, dict))
            return str(text or "")
    return ""


CLAIM_NOTE = ("(Gateway: your answer says that you asked or sent something to an agent, but you called no tool, "
              "so nothing was sent and nothing is being made. Call the agent's tool now with the complete task.)")

CHECK_NOTE = ("\n\n(Check this calculation step by step before you use it: redo each addition and "
              "multiplication yourself, and give the corrected result if it is wrong.)")


def is_drawing(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a drawing (floor plan, diagram, chart)."""
    return bool(DRAWING_WORDS.search(_last_user_text(messages)))


# A question about work already asked for ("動画はいつごろできる？"), not a request for new work: on the E5
# (2026-12-04) such questions were forced to the video member and started new clips.
STATUS_WORDS = re.compile(
    r"いつ(?:ごろ|頃)?|まだ|進捗|状況|作業中|始まって|負荷|大丈夫|だいじょうぶ|確認して|届いて|送られて|"
    r"できた[？?]|できましたか|終わった|\b(?:how long|status|progress|done yet|is it ready|still)\b",
    re.IGNORECASE)
MAKE_WORDS = re.compile(
    r"作って|作成して|作製|生成して|にして|作り直|やり直|やりなお|もう一度|もう一回|もう\s*(?:\d+|一|1|１)\s*本|"
    r"\b(?:make|create|generate|render|redo|another)\b", re.IGNORECASE)
# A follow-up that asks for the last clip again or changed ("やりなおし", "元の画像をよく分析して反映して",
# "プロンプトを整備してから送ってね"): it names no video, so the conductor chose by itself and wrote
# 「送信しました」 without asking anyone (the E5, 2026-12-04).
REDO_WORDS = re.compile(
    r"やり直|やりなお|もう一度|もう一回|もう\s*(?:\d+|一|1|１)\s*本|別の|反映|直して|変えて|修正|送って|作り直|"
    r"再生成|違う|ちがう|\b(?:redo|again|another|retry|regenerate|fix)\b", re.IGNORECASE)
VIDEO_URL = re.compile(r"/conductor/media/[^)\s]*\.(?:mp4|webm|gif|mov|avi|mkv)\b", re.IGNORECASE)
# "続きを作って", "その後どうなる？": the next clip continues the last one the team made (``comfyvideo`` with H3
# Motion Context), not a new one from its final picture
CONTINUE_WORDS = re.compile(r"続き|続け|延長|伸ば|つなげ|繋げ|その後|この後|\b(?:continue|continu\w*|extend\w*|what happens next)\b",
                            re.IGNORECASE)


def is_status_question(messages: list[dict]) -> bool:
    """Whether the user's last message asks how earlier work is going rather than for new work."""
    text = _last_user_text(messages)
    return bool(STATUS_WORDS.search(text)) and not MAKE_WORDS.search(text)


def in_video_thread(messages: list[dict]) -> bool:
    """Whether the conversation is about a video: the last answer showed one, or the user's message before
    the last asked for one."""
    for m in reversed(messages[:-1]):
        if m.get("role") == "assistant":
            if VIDEO_URL.search(str(m.get("content") or "")):
                return True
        elif m.get("role") == "user":
            return bool(VIDEO_WORDS.search(_last_user_text([m])))
    return False


def is_video(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a video: it says so, or it asks again (or changed) for the
    video this conversation is about. A question about how a video is going is not a request for one."""
    if is_status_question(messages):
        return False
    text = _last_user_text(messages)
    if VIDEO_WORDS.search(text):
        return True
    if ANIMATE_WORDS.search(text) and attached_pictures(messages):
        # 「この絵を動かして」 with a picture attached asks for a clip of it (the E5, 2026-12-04: the conductor
        # asked back what movement was wanted, and no video member was asked)
        return True
    return bool(REDO_WORDS.search(text)) and in_video_thread(messages)


def is_picture(messages: list[dict]) -> bool:
    """Whether the user's last message asks for a picture (illustration, photo) rather than a plan."""
    return bool(PICTURE_WORDS.search(_last_user_text(messages))) and not is_status_question(messages)


# The conductor's words when it says it asked an agent: on the E5 (2026-12-04) a Qwen3.8-27B conductor wrote
# 「動画担当エージェントに…送信しました」 four times without calling any tool, so nothing was made.
CLAIM_WORDS = re.compile(
    r"送信しました|送りました|依頼しました|お願いしました|指示を(?:出し|送り|出します|送ります)|指示し直し|"
    r"やり直します|作り直します|作成します|生成します|作成を開始|生成を開始|生成中|作成中|作っています|"
    r"\b(?:I(?:'ve| have)? (?:sent|asked|requested)|sent (?:it|the|a) |is being (?:made|generated))", re.IGNORECASE)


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


def last_video_key(messages: list[dict]) -> str | None:
    """The gateway's key of the last video shown in the team's answers (``/conductor/media/<key>.mp4``)."""
    for m in reversed(messages):
        if m.get("role") == "assistant":
            found = VIDEO_URL.findall(str(m.get("content") or ""))
            if found:
                return found[-1][len("/conductor/media/"):].rsplit(".", 1)[0]
    return None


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


# A video the user attached in the chat page: the page cannot send a video to a model, so it takes frames out of
# it in the browser (``chatpage``) and sends them as pictures, in time order and the last one the video's final
# frame, with what they are under the message's ``x_video`` key. The gateway turns that key into a note for the
# models (llama-server is not given the key) and keeps it out of the words that decide what is asked for: "この動画
# は何？" about an attached video is a question about it, not a request for a new one.
MAKE_WORDS = re.compile(
    r"作って|作成|生成|作り|作れ|続き|続け|延長|伸ば|つなげ|繋げ|"
    r"\b(?:make|create|generate|render|continue|extend)\w*", re.IGNORECASE)


def _video_info(message: dict) -> dict | None:
    v = message.get("x_video") if isinstance(message, dict) else None
    return v if isinstance(v, dict) else None


def attached_video(messages: list[dict]) -> dict | None:
    """What the page says about the video attached to the user's last message (None without one)."""
    for m in reversed(messages):
        if m.get("role") == "user":
            return _video_info(m)
    return None


def video_note(info: dict, frames: int) -> str:
    """The note on an attached video for a model: its name, length and size and, while its frames are sent,
    which pictures they are."""
    name = re.sub(r"[\x00-\x1f\[\]]", " ", str(info.get("name") or "video"))[:80].strip() or "video"
    try:
        seconds = float(info.get("seconds") or 0)
    except (TypeError, ValueError):
        seconds = 0.0
    size = ""
    if isinstance(info.get("width"), int) and isinstance(info.get("height"), int):
        size = f", {info['width']}x{info['height']}"
    head = f"[The user attached a video: {name}, {seconds:.1f} s{size}."
    if not frames:
        return head + " Its frames were shown with this message.]"
    times = [t for t in info.get("times") or [] if isinstance(t, (int, float)) and not isinstance(t, bool)]
    at = f" at {', '.join(f'{t:.1f}' for t in times[-frames:])} s" if len(times) >= frames else ""
    return (head + f" The last {frames} pictures of this message are frames of it in time order{at}; the last "
            "one is its final frame. There is no sound track in what you get.]")


def recent_video_note(messages: list[dict]) -> list[dict]:
    """For an agent that gets the recent pictures (``recent_pictures``): the note when they are a video's frames,
    as a text part to go before them (else nothing)."""
    for m in reversed(messages):
        if m.get("role") == "user" and _picture_parts(m.get("content")):
            info = _video_info(m)
            if info is None:
                return []
            [noted] = with_video_notes([m])
            return [noted["content"][0]]
    return []


def with_video_notes(messages: list[dict]) -> list[dict]:
    """The conversation as the models get it: each message's ``x_video`` becomes a note in its text."""
    out = []
    for m in messages:
        info = _video_info(m)
        if info is None:
            out.append(m)
            continue
        m = {k: v for k, v in m.items() if k != "x_video"}
        try:
            frames = max(0, min(int(info.get("frames") or 0), len(_picture_parts(m.get("content")))))
        except (TypeError, ValueError):
            frames = 0
        note = video_note(info, frames)
        content = m.get("content")
        if isinstance(content, list):
            m["content"] = [{"type": "text", "text": note}, *content]
        else:
            m["content"] = f"{note} {content or ''}".strip()
        out.append(m)
    return out


# The gateway's own picture/video lines in an answer: ``![prompt](/conductor/media/<key>.png)``.
MEDIA_LINE = re.compile(r"!\[[^\]\n]*\]\(/conductor/media/[^)\s]*\)")
MEDIA_NOTE = "(a picture or video made by the team was shown here)"


class NoteFilter:
    """Takes ``MEDIA_NOTE`` out of the conductor's words as they stream: a conductor copied it into its own
    answers (the E5, 2026-12-04), where it reads as if a video had been made."""

    def __init__(self, emit: Callable[[str], None] | None) -> None:
        self.emit = emit
        self.held = ""

    def feed(self, text: str) -> str:
        s = (self.held + text).replace(MEDIA_NOTE, "")
        self.held = ""
        for n in range(min(len(MEDIA_NOTE) - 1, len(s)), 0, -1):
            if MEDIA_NOTE.startswith(s[-n:]):
                self.held, s = s[-n:], s[:-n]
                break
        if s and self.emit is not None:
            self.emit(s)
        return s

    def flush(self) -> str:
        held, self.held = self.held, ""
        if held and self.emit is not None:
            self.emit(held)
        return held


def hide_media(messages: list[dict]) -> list[dict]:
    """Earlier answers with their picture lines turned into a note. A conductor that sees those lines copies
    them into its own answer with made-up addresses, over and over (the E5, 2026-12-04: the chat page filled
    with broken pictures long after the real ones were made)."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str) and "/conductor/media/" in m["content"]:
            m = dict(m, content=MEDIA_LINE.sub(MEDIA_NOTE, m["content"]))
        out.append(m)
    return out


def _could_be_media_line(tail: str) -> bool:
    """``tail`` (starting at ``![``) may still grow into a picture line."""
    m = re.match(r"!\[[^\]\n]*(\](\((.*))?)?$", tail, re.S)
    if not m:
        return False
    if m.group(1) is None or m.group(2) is None:
        return len(tail) < 600  # alt text still coming (no newline in it)
    rest = m.group(3)
    if any(c in rest for c in ") \n\t"):
        return False
    head = "/conductor/media/"
    return head.startswith(rest) or rest.startswith(head)


class OwnMediaFilter:
    """Takes the picture lines out of the conductor's own words as they stream: only the gateway puts them
    there, under the answer, for pictures that were really made. ``dropped`` counts the lines taken out."""

    def __init__(self, emit: Callable[[str], None]) -> None:
        self.emit = emit
        self.held = ""
        self.dropped = 0

    def feed(self, text: str) -> str:
        """Passes on what is surely not a picture line, holds back what may become one; returns what was passed."""
        s = self.held + text
        self.held = ""
        out: list[str] = []
        while True:
            i = s.find("![")
            if i < 0:
                break
            m = MEDIA_LINE.match(s, i)
            if m:
                out.append(s[:i])
                s = s[m.end():]
                self.dropped += 1
                continue
            if _could_be_media_line(s[i:]):
                out.append(s[:i])
                self.held = s[i:]
                s = ""
                break
            out.append(s[:i + 2])
            s = s[i + 2:]
        if s.endswith("!"):
            out.append(s[:-1])
            self.held = "!"
        else:
            out.append(s)
        passed = "".join(out)
        if passed:
            self.emit(passed)
        return passed

    def flush(self) -> str:
        held, self.held = self.held, ""
        if held:
            self.emit(held)
        return held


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
        """The file and its kind ("png", "webm", ...). One no longer held in memory (the gateway restarted, or
        more than ``keep`` were made since) is read from the folder."""
        with self.lock:
            found = self.items.get(key)
        if found is not None or not self.folder or not MEDIA_KEY.match(key):
            return found
        for ext in MEDIA_TYPES:
            try:
                with open(os.path.join(self.folder, f"{key}.{ext}"), "rb") as f:
                    return f.read(), ext
            except OSError:
                continue
        return None


MEDIA_KEY = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{8}$")
MEDIA_TYPES = {"png": "image/png", "mp4": "video/mp4", "webm": "video/webm", "webp": "image/webp", "avi": "video/x-msvideo"}


def _default_picture(agent: Member, prompt: str, size: str, progress: Callable[[str], None]):
    from . import imagegen

    return imagegen.generate(agent.port, prompt, imagegen.find_model(agent.model), size, progress)


def _picture_bytes(part: dict) -> tuple[bytes, str] | None:
    """A picture part's bytes and file type, from its data URL (what the chat page sends)."""
    import base64

    url = str((part.get("image_url") or {}).get("url") or "")
    m = re.match(r"data:image/(png|jpe?g|webp);base64,(.*)$", url, re.S | re.I)
    if not m:
        return None
    try:
        return base64.b64decode(m.group(2), validate=False), m.group(1).lower().replace("jpeg", "jpg")
    except ValueError:
        return None


def _default_video(agent: Member, prompt: str, shape: str, seconds: float | None, progress: Callable[[str], None],
                   picture: tuple[bytes, str] | None = None, after: tuple[str, int, int] | None = None):
    from . import imagegen

    model = imagegen.find_model(agent.model, "video")
    if imagegen.engine_of(model) == "comfyui":
        from . import comfyvideo

        return comfyvideo.make_video(agent.port, prompt, model, shape, seconds, progress,
                                     longest=agent.seconds or None, picture=picture, after=after)
    return imagegen.make_video(agent.port, prompt, model, shape, seconds, progress,
                               size=imagegen.parse_size(agent.size), longest=agent.seconds or None)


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
        self.video = video  # (agent, prompt, shape, seconds, progress[, picture= or after=]) -> imagegen.Video
        self.picture = picture  # (agent, prompt, size, progress) -> imagegen.Picture
        self.media = media or Media()
        # the clips that can be continued, by media key: (latent, sampled width, height, agent name)
        self.clips: dict[str, tuple[str, int, int, str]] = {}
        self.post = post
        # streams the conductor's own words to clients that ask for a stream (``stream_json``)
        self.post_stream = post_stream if post_stream is not None else (stream_json if post is post_json else None)
        self.board = board or Board()
        self.max_rounds = max_rounds
        self.by_tool = {f"ask_{a.name}": a for a in team.agents}
        self.briefing = team_briefing(team)

    def leave_out(self, name: str) -> None:
        """The team goes on without the agent ``name`` (its server did not start, or ended): the
        conductor is no longer offered it, and a call to it is not passed on."""
        self.team.agents = [a for a in self.team.agents if a.name != name]
        self.by_tool = {f"ask_{a.name}": a for a in self.team.agents}
        self.briefing = team_briefing(self.team)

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
                loop = runaway.StreamWatch()
                stream = self.post_stream(agent.port, dict(body, stream=True))
                for chunk in stream:
                    for c in chunk.get("choices") or []:
                        piece = (c.get("delta") or {}).get("content")
                        if piece:
                            parts.append(piece)
                            on_text(piece)
                        finish = c.get("finish_reason") or finish
                    if loop.chunk(chunk):
                        # one word over and over (``runaway``): stop the member and say so
                        close = getattr(stream, "close", None)
                        if close is not None:
                            close()
                        lang = "ja" if re.search(r"[\u3040-\u30ff]", task) else "en"
                        on_text(runaway.note(loop.found, lang))
                        finish = "stop"
                        break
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

    def clip_to_continue(self, messages: list[dict], agent: Member) -> tuple[str, int, int] | None:
        """The last clip the team showed, when ``agent`` made it and can continue it: not when the user's last
        message brings a picture or video of their own (that one is the next clip's start)."""
        if attached_pictures(messages):
            return None
        key = last_video_key(messages)
        found = self.clips.get(key) if key else None
        if found is None or found[3] != agent.name:
            return None
        return found[0], found[1], found[2]

    def _video_job(self, agent: Member, args: dict, picture: dict | None = None,
                   after: tuple[str, int, int] | None = None,
                   asked_next: bool = False) -> tuple[str, str | None, dict | None]:
        """A clip from a video member: (what the conductor is told, problem, the video's entry). ``picture``
        (the user's latest picture part) is the clip's first frame for a member that takes one: told the
        character in words, MiniMax H3 drew someone else (the E5, 2026-12-04). ``after`` (``clip_to_continue``)
        is continued when the conductor says so, or by default when the user asked for what comes next
        (``asked_next``)."""
        prompt = str(args.get("task") or "").strip()
        go_on = args.get("continue_last")
        if after is not None and not (go_on is True or (go_on is None and asked_next)):
            after = None
        first = None
        if after is None and picture is not None and takes_picture(agent) and args.get("from_picture") is not False:
            first = _picture_bytes(picture)
        from . import imagegen
        shape = str(args.get("shape") or (imagegen.shape_of(first[0]) if first else "landscape"))
        try:
            seconds = float(args["seconds"]) if args.get("seconds") is not None else None
        except (TypeError, ValueError):
            seconds = None
        t = self.board.start(agent.name, prompt)

        def progress(text: str) -> None:
            t.progress = text
        try:
            extra = {"picture": first} if first else {"after": after} if after else {}
            clip = self.video(agent, prompt, shape, seconds, progress, **extra)
        except (OSError, ValueError, LookupError, urllib.error.URLError) as e:
            self.board.finish(t, str(e))
            return "", f"failed: {e}", None
        self.board.finish(t)
        key = self.media.add(clip.data, clip.ext)
        length = clip.frames / clip.fps if clip.fps else 0.0
        went_on = bool(getattr(clip, "continued", False))
        if getattr(clip, "latent", None) and getattr(clip, "sampled", None):
            self.clips[key] = (clip.latent, clip.sampled[0], clip.sampled[1], agent.name)
        entry = {"url": f"/conductor/media/{key}.{clip.ext}", "kind": "video", "prompt": prompt,
                 "seconds": clip.seconds, "width": clip.width, "height": clip.height, "frames": clip.frames,
                 "fps": clip.fps, "agent": agent.name, **({"from_picture": True} if first else {}),
                 **({"continued": True} if went_on else {})}
        told = (f"The video is made ({clip.width}x{clip.height}, {length:.1f} s long, made in {clip.seconds:.0f} s) "
                "and is shown to the user under your answer. Do not repeat this description; say in one or two "
                "sentences what it shows.")
        if went_on:
            told += (" It continues the previous video: its first second repeats that video's last moment, "
                     "then what happens next follows.")
        elif after is not None:
            told += (" It could not continue the previous video (this video agent's setup is older), so it is "
                     "a new clip: say so in one sentence.")
        if seconds and length and seconds > length + 0.5:
            told += (f" The user asked for {seconds:g} s, but this video model makes at most {length:.1f} s: "
                     "say so plainly in the user's language.")
        return told, None, entry

    def _conduct(self, body: dict, on_text: Callable[[str], None] | None) -> tuple[dict, dict | None]:
        """One request to the conductor's model: its message (content and tool calls) and usage."""
        if on_text is None or self.post_stream is None:
            reply = self.post(self.team.conductor.port, dict(body, stream=False))
            msg = (reply.get("choices") or [{}])[0].get("message") or {}
            if msg.get("content") and "/conductor/media/" in msg["content"]:
                msg = dict(msg, content=MEDIA_LINE.sub("", msg["content"]))
            if on_text is not None and msg.get("content"):
                on_text(msg["content"])
            return msg, reply
        content: list[str] = []
        calls: dict[int, dict] = {}
        usage = None
        note = NoteFilter(on_text)
        own = OwnMediaFilter(note.feed)
        stream = self.post_stream(self.team.conductor.port, dict(body, stream=True))
        loop = runaway.StreamWatch()
        stopped = None
        for chunk in stream:
            usage = chunk.get("usage") or usage
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content.append(own.feed(delta["content"]))
                for tc in delta.get("tool_calls") or []:
                    c = calls.setdefault(int(tc.get("index", len(calls))),
                                         {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.get("id") or c["id"]
                    f = tc.get("function") or {}
                    c["function"]["name"] += f.get("name") or ""
                    c["function"]["arguments"] += f.get("arguments") or ""
            if own.dropped >= 2 or loop.chunk(chunk):
                # copying picture lines again and again: it will not stop by itself (the E5, 2026-12-04);
                # or one word over and over (``runaway``)
                stopped = loop.found
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
                break
        own.flush()
        note.flush()
        if stopped is not None and on_text is not None:
            on_text(runaway.note(stopped, "ja" if language_of(body.get("messages") or []) == "Japanese" else "en"))
        content = ["".join(content).replace(MEDIA_NOTE, "")]
        msg = {"role": "assistant", "content": "".join(content)}
        if calls:
            msg["tool_calls"] = [calls[i] for i in sorted(calls)]
        return msg, {"usage": usage} if usage else None

    def answer(self, request: dict, on_text: Callable[[str], None] | None = None,
               web_turn: "web.Turn | None" = None) -> dict:
        """The final answer as an OpenAI chat completion, plus ``x_conductor``: who was asked what.

        With ``on_text``, the conductor's words are passed to it as they are generated (and an
        agent's handed-over answer in one piece), for clients that stream. With ``web_turn`` (the user
        turned web search on in the page) the conductor may also search and read the web, beside asking
        its agents; each use waits for the user's yes (``web.Turn``)."""
        # max_tokens is left out on purpose (see _ask); the conductor thinks before it asks as well.
        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        system = "\n\n".join(str(m.get("content") or "") for m in request.get("messages") or []
                             if m.get("role") == "system")
        lang = language_of(messages)
        attached = attached_pictures(messages)
        recent = recent_pictures(messages)
        seers = [a for a in self.team.agents if a.see]
        recent_note = recent_video_note(messages)
        sees_itself = self.team.conductor.see
        seeing = ""
        if recent and not attached and seers and not sees_itself:
            seeing = (f" The user attached picture(s) earlier in this conversation; the {seers[0].name} agent sees "
                      "them: ask it when a question is about them.")
        painters = [a for a in self.team.agents if a.is_image]
        filmers = [a for a in self.team.agents if a.is_video]
        # A video of what the user's picture shows ("画像のキャラをモデルに動画を 5 本"): the video member
        # cannot see it, so the picture is described in the task. On the E5 (2026-12-04) a Qwen3.6-35B-A3B
        # conductor that saw the picture was told to ask agents "only for work the pictures do not need" and
        # was offered no video route: it answered by itself that videos were "outside its field".
        film = bool(filmers and is_video(messages))
        video = attached_video(messages)
        if video is not None and film and not MAKE_WORDS.search(_last_user_text(messages)):
            film = False  # "この動画について教えて": a question about the attached video, not a request for one
        if attached and sees_itself:
            # On the 4090 (2026-11-27) a conductor that sees first asked the code agent about a poster.
            seeing = (f" The user attached {len(attached)} picture(s) to the last message and you can see them: "
                      "look at them yourself. The agents cannot see them: when the request needs an agent (a "
                      "video, a picture, code), ask it and describe in the task everything it needs from the "
                      "pictures.")
            if film and any(takes_picture(a) for a in filmers):
                seeing += (" This request is for videos: ask the video agent; it starts each clip from the user's "
                           "picture, so describe in each task what happens and how it moves.")
            elif film:
                seeing += (" This request is for videos: ask the video agent, and in each task describe the "
                           "subject of the pictures in detail in English (for a character: face, hair, eyes, "
                           "clothes, colours, art style) so that the clip shows the same one.")
        if attached and not sees_itself:
            seeing = (f" The user attached {len(attached)} picture(s) to the last message. You cannot see them; "
                      f"the {seers[0].name} agent can: ask it about them first (it receives the pictures with "
                      "your task; say what the user wants to know)." if seers else
                      " The user attached picture(s) to the last message, but no member of this team can see "
                      "pictures: say so in one sentence, then answer what you can from the text.")
            if film and any(takes_picture(a) for a in filmers):
                seeing = (f" The user attached {len(attached)} picture(s) to the last message. You cannot see them, "
                          "but the video agent gets the latest one as the clip's first frame.")
                seeing += (" This request is for videos: ask the video agent; it starts each clip from the user's "
                           "picture, so describe in each task what happens and how it moves.")
            elif film and seers:
                seeing += (f" This request is for videos: ask the {seers[0].name} agent to describe the subject of "
                           "the pictures in detail (for a character: face, hair, eyes, clothes, colours, art "
                           "style), then ask the video agent with that description in each task.")
        if attached and video is not None:
            seeing += (" The pictures of the last message are frames of a video the user attached (its note says "
                       "where they are from); answer about the video as a whole.")
            if film and any(takes_picture(a) for a in filmers):
                seeing += (" The video agent starts each new clip from the latest picture, which is the video's "
                           "final frame: a new clip continues the user's video from where it ends, so describe in "
                           "each task what happens next.")
        prompt = (self.team.conductor.prompt + "\n\n" + self.briefing + "\n\n" + DELEGATE[self.team.delegate]
                  + (f" The user writes in {lang}: your answer is in {lang} only, even when the agents "
                     f"answered in another language." if lang else "")
                  + seeing
                  + ("\n\n" + web.SYSTEM_NOTE if web_turn is not None else "")
                  + ("\n\n" + system if system else ""))
        noted = with_video_notes(messages)  # (the page's x_video key is for the gateway, not for llama-server)
        convo = [{"role": "system", "content": prompt},
                 *hide_media(noted if sees_itself else without_pictures(noted))]
        tools = everyday = tools_for(self.team.agents)
        first_tools = None  # tools of the first round only, when they differ
        trace: list[dict] = []
        started = time.time()
        pictures: list[dict] = []
        force_tool = False
        claimed = False  # the conductor was told once that it wrote "sent" without calling a tool
        film_next = False  # the round after the seeing agent's description goes to the video agents
        if attached:
            # A question about the user's pictures: neither a new picture nor a drawing by itself. A conductor
            # that cannot see asks an agent that can before anything else.
            if film and any(takes_picture(a) for a in filmers):
                # the video member gets the picture itself: nobody needs to look at it first
                tools = tools_for(filmers)
                force_tool = True
            elif seers and not sees_itself:
                first_tools = tools_for(seers)
                force_tool = True
                if film:
                    tools = tools_for(filmers)
                    film_next = True
            elif film and sees_itself:
                tools = tools_for(filmers)
                force_tool = True
        elif film:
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
        if web_turn is not None and tools is everyday:
            # the web beside the agents, for an everyday question (a picture, a video or a drawing of its own
            # keeps the tools chosen for it)
            tools = everyday + web.TOOLS
        by_tool = dict(self.by_tool, **({n: WEB for n in web.TOOL_NAMES} if web_turn is not None else {}))
        for round_no in range(self.max_rounds):
            body = {"messages": convo, **sampling, **self.team.conductor.template}
            offered = first_tools if (round_no == 0 and first_tools) else tools
            if offered:
                body["tools"] = offered
                if (round_no == 0 and (self.team.delegate == "always" or force_tool)) or (round_no == 1 and film_next):
                    body["tool_choice"] = "required"
            msg, reply = self._conduct(body, on_text)
            calls = [c for c in msg.get("tool_calls") or [] if (c.get("function") or {}).get("name") in by_tool]
            if not calls and offered and not claimed and CLAIM_WORDS.search(strip_thinking(msg.get("content") or "")):
                # It says it asked an agent but called no tool: nothing was sent. Once, it must call one now.
                claimed = True
                if on_text is not None:
                    on_text("\n\n")
                convo.append({"role": "assistant", "content": msg.get("content") or ""})
                convo.append({"role": "user", "content": CLAIM_NOTE})
                body = {"messages": convo, **sampling, **self.team.conductor.template, "tools": offered,
                        "tool_choice": "required"}
                msg, reply = self._conduct(body, on_text)
                calls = [c for c in msg.get("tool_calls") or []
                         if (c.get("function") or {}).get("name") in by_tool]
                convo.pop()
                convo.pop()
            if not calls:
                return self._completion(msg.get("content") or "", trace, started, reply, pictures=pictures,
                                        on_text=on_text)
            jobs = [(c, by_tool[c["function"]["name"]], _args(c)) for c in calls]
            media_jobs = [j for j in jobs if j[1].is_media]
            left_out = media_jobs[max(0, MAX_MEDIA_JOBS - len(pictures)):]
            jobs = [j for j in jobs if not any(j is x for x in left_out)]
            # A calculation is checked before it goes out: a 4B reasoning agent's long multiplication was
            # handed over wrong twice on the E5 (2026-11-26; right partial products, wrong sum).
            handing = (len(jobs) == 1 and jobs[0][2].get("hand_over") is True and jobs[0][1].role != "reasoning"
                       and not (film_next and round_no == 0))  # the description is for the video agent
            streamed = handing and on_text is not None and self.post_stream is not None
            with ThreadPoolExecutor(max_workers=max(1, len(jobs))) as pool:
                # the agents do not see the conversation: they are told its language (the E5, 2026-11-26:
                # a Japanese question asked in English came back in English)
                note = f"\n\n(Answer in {lang}.)" if lang else ""
                def run(j):
                    if j[1] is WEB:
                        return web_turn.run(j[0]), None
                    if j[1].is_media:
                        job = self._picture_job if j[1].is_image else self._video_job
                        if j[1].is_video:
                            text, problem, pic = job(j[1], j[2], recent[-1] if recent else None,
                                                     after=self.clip_to_continue(messages, j[1]),
                                                     asked_next=bool(CONTINUE_WORDS.search(
                                                         _last_user_text(messages))))
                        else:
                            text, problem, pic = job(j[1], j[2])
                        if pic is not None:
                            pictures.append(pic)
                        return text, problem
                    return self._ask(j[1], str(j[2].get("task") or "") + note, sampling, on_text if streamed else None,
                                     pictures=(recent_note + recent) if j[1].see else None)
                results = list(pool.map(run, jobs))
            jobs += left_out
            results += [("", f"was not asked: at most {MAX_MEDIA_JOBS} pictures or videos in one answer")
                        for _ in left_out]
            for (c, agent, a), (text, problem) in zip(jobs, results):
                trace.append({"agent": agent.name, "task": str(a.get("task") or a.get("query") or a.get("url") or ""),
                              "chars": len(text),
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
        text = strip_thinking(text).replace(MEDIA_NOTE, "")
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


# The web tools' stand-in among the agents (``Orchestra.answer`` with ``web_turn``): not a server of its own.
WEB = Member(name="web", model="", gpu="", description="Web search and reading pages", role="web")


# ---------------------------------------------------------------- the gateway


def _event(base: dict, delta: dict, finish: str | None = None) -> bytes:
    chunk = dict(base, object="chat.completion.chunk", choices=[{"index": 0, "delta": delta, "finish_reason": finish}])
    return b"data: " + json.dumps(chunk, ensure_ascii=False).encode("utf-8") + b"\n\n"


def make_gateway(orchestra: Orchestra, host: str, port: int, ready: Callable[[], bool] = lambda: True,
                 log: Callable[[str], None] = lambda s: None, handoff=None, chats=None,
                 home: str | None = None, cadenza=None) -> ThreadingHTTPServer:
    """``handoff`` (a ``handoff.Handoff`` on the conductor's llama-server) carries long chats on: the older
    part of a chat that nears the end of the conductor's context is summarized into a memo first.
    ``chats`` (a ``chatstore.Store``) keeps the chat page's conversations, under ``/gpuensemble/chats``.
    ``cadenza`` (a ``cadenza.Cadenza``) lets the conductor speak first, under ``/gpuensemble/cadenza``."""
    from contextlib import nullcontext

    from . import chatstore

    def working():
        return cadenza.working() if cadenza is not None else nullcontext()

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

        def _chats(self) -> bool:
            """A request for the saved chats (``chatstore``), answered here: True."""
            path = self.path.split("?")[0]
            if path != chatstore.PREFIX and not path.startswith(chatstore.PREFIX + "/"):
                return False
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            answer = chatstore.handle(chats, self.command, path, body, self.client_address[0])
            self._send(*answer)
            return True

        def _web(self) -> bool:
            """A request for web search's settings or a user's answer (``web``), answered here: True."""
            path = self.path.split("?")[0]
            if path != web.PREFIX and not path.startswith(web.PREFIX + "/"):
                return False
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            self._send(*web.handle(self.command, path, body, self.client_address[0], home))
            return True

        def _cadenza(self) -> bool:
            """A request for Cadenza (Aria speaking first), answered here: True."""
            path, _, query = self.path.partition("?")
            if path != cadenza_mod.PREFIX and not path.startswith(cadenza_mod.PREFIX + "/"):
                return False
            if cadenza_mod.is_events(path) and self.command == "GET":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True

                def write(data: bytes) -> None:
                    self.wfile.write(data)
                    self.wfile.flush()
                cadenza_mod.stream(cadenza, query, write, self.client_address[0])
                return True
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if length else None
            self._send(*cadenza_mod.handle(cadenza, self.command, path, body, self.client_address[0]))
            return True

        def _voice(self) -> bool:
            """A request for voice chat (hearing on this PC, reading aloud), answered here: True."""
            path = self.path.split("?")[0]
            if path != voice.PREFIX and not path.startswith(voice.PREFIX + "/"):
                return False
            length = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(length) if 0 < length <= voice.MAX_AUDIO + 4096 else None
            if length > voice.MAX_AUDIO + 4096:
                self.close_connection = True  # the body is left unread
            code, kind, data = voice.handle(voice.service(home), self.command, path, body, self.client_address[0])
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True

        def do_PUT(self):  # noqa: N802
            if not self._chats() and not self._web() and not self._cadenza() and not self._voice():
                self._proxy("PUT")

        do_PATCH = do_PUT

        def do_DELETE(self):  # noqa: N802
            if not self._chats():
                self._proxy("DELETE")

        def do_GET(self):  # noqa: N802
            if self._chats() or self._web() or self._cadenza() or self._voice():
                return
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
                        "members": [{"name": m.name, "role": m.label, "role_key": m.role or "", "model": debate.model_name(m.model), "gpu": m.gpu,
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
            if self._web() or self._cadenza() or self._voice():
                return
            if self.path.split("?")[0] == debate.SAY_PATH:  # the user joins a live chat that is running
                length = int(self.headers.get("Content-Length") or 0)
                self._send(*debate.handle_say(self.rfile.read(length) if length else None, self.client_address[0]))
                return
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
                with working():
                    self._stream(request)
                return
            if handoff is not None:
                request, _ = handoff.prepare_waiting(request, lambda: None, lambda: None)
            try:
                with working():
                    if debate.wanted(request):
                        completion = debate.run(orchestra, request)
                    else:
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
                turn = None
                on = None if debate.wanted(request) else web.wanted(request)
                if on is not None:
                    lock = threading.Lock()

                    def emit(obj: dict) -> None:
                        with lock:
                            self.wfile.write(b"data: " + json.dumps(dict(base, object="chat.completion.chunk",
                                                                         choices=[], x_web=obj),
                                                                    ensure_ascii=False).encode("utf-8") + b"\n\n")
                            self.wfile.flush()
                    from .handoff import language_of as lang_of
                    turn = web.Turn(web.load_settings(home), emit, ask=on.get("ask") is not False,
                                    lang=lang_of(request.get("messages") or []))
                try:
                    if debate.wanted(request):
                        completion = debate.run(orchestra, request, on_text=on_text, keepalive=keepalive)
                    else:
                        completion = orchestra.answer(request, on_text=on_text, web_turn=turn)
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

    from .gate import ExclusiveHTTPServer

    class Server(ExclusiveHTTPServer):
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
            where = _rpc_host(s.device) if s.remote else m.gpu
            there = f", on the other PC's largest card" if s.remote else ""
            lines.append(f"  {who:<28} {where:<8} {m.model}  {what} ({runner}{there})  (port {m.port})")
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


JOINED_CONDUCTOR_GAIN = 1.5  # the same model on joined cards takes them when it runs this much faster


def _better_conductor(joined: Pick, alone: Pick) -> bool:
    """Whether the conductor on joined cards beats the one on the largest seat: a better-ranked model, or
    the same one at least ``JOINED_CONDUCTOR_GAIN`` times as fast (its experts on the cards, not in RAM)."""
    a, b = joined.entry.get("rank", 999), alone.entry.get("rank", 999)
    if a != b:
        return a < b
    return joined.speed >= alone.speed * JOINED_CONDUCTOR_GAIN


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
    (code, reasoning, general, general, ...). The conductor runs on several of this PC's cards joined
    instead when that gives a better-ranked model, or the same one 1.5 times as fast, and someone is left
    to direct (2026-12-03: with the RTX 4090 making the videos, the E5's two cards conduct together).

    "Best" is the catalog's rank among the models that fit the card alone and reach a minimum speed;
    a model known for the field (``ROLE_HINTS``) comes before others. An agent has at least
    ``min_params_b`` billion parameters: cards that fit nothing that large alone run one model
    together (``"gpu": "CUDA1+CUDA2"``); only when even that fails are smaller agents taken. A member whose model keeps
    weights in RAM leaves that much less RAM to the next ones. ``profile(entry)`` gives a model's
    profile or raises (not read yet); ``make_plan(model, devices, host, context=)`` places it.

    With ``have(entry)`` (the model is downloaded on this PC), a card of this PC gets a model that is
    here whenever one fits it fast enough, so that starting downloads nothing (decided
    2026-11-26: 手元優先); ``better`` tells what the list would pick without that. A PC that runs its member
    itself gets, the same way, a model its worker says is downloaded there (``Device.pc_models``); an older
    worker that does not say is picked for by rank alone.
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
    # an uncensored version is never put in the team by itself, as ``recommend.pick`` never picks one
    # (2026-12-04: tool calls and Japanese of the small uncensored models are not checked); the user
    # can still choose one by hand (``--team``)
    ranked = sorted((e for e in entries if catalogs.UNCENSORED not in catalogs.tags_of(e)),
                    key=lambda e: e.get("rank", 999))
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
                # a PC that runs its member itself uses none of this PC's RAM: the RAM other members
                # took here must not keep its plan from being made (r4, 2026-12-03: the E5's members
                # left 3 GiB, and the laptop's own Qwen3.6 was skipped)
                there = seat[0].is_remote and seat[0].pc_ram_bytes is not None
                plan = make_plan(model, seat, replace(host, ram_bytes=host.ram_bytes if there else max(0, ram)),
                                 context=context)
            except (PlanError, LookupError, OSError, ValueError):
                continue
            speed = getattr(plan, "tokens_per_second", 0.0)
            if seat[0].is_remote and getattr(plan, "on_other_pc", None) is not None:
                speed = plan.tokens_per_second_on_other_pc
            elif seat[0].is_remote and seat[0].pc_ram_bytes is not None:
                continue  # that PC runs its member itself, and it would not fit there
            if speed >= min_speed:
                return Pick(entry, plan, speed, seat)
        return None

    def here_on(seat: list[Device]) -> Callable[[dict], bool] | None:
        """Whether a model is downloaded where this seat runs it: on this PC (``have``), or on the other
        PC as its worker tells (decided 2026-12-02: a laptop's own Qwen3.6 rather than a download)."""
        if have is None:
            return None
        if not seat[0].is_remote:
            return have
        told = [m for d in seat if d.pc_models is not None for m in d.pc_models]
        if not told and all(d.pc_models is None for d in seat):
            return None  # an older worker: picked by rank alone, as before
        there = set(told)
        return lambda e: e["id"] in there

    def choose(seat: list[Device], min_speed: float, *wants) -> Pick | None:
        """The first of ``wants`` that something fits, among the downloaded models first."""
        here = here_on(seat)
        local = here is not None and not seat[0].is_remote
        for only in (((here,) if strict and local else (here, None)) if here is not None else (None,)):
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
    # The conductor on several of this PC's cards joined, when that runs a better model (or the same one
    # much faster) than the largest seat alone, and a member is still left for the other seats or the
    # picture and video members (2026-12-03: the E5's two 2080 SUPERs joined conduct and the RTX 4090
    # makes the videos; r8 the same day, gpt-oss-20b on both cards, 83-87 tok/s, was the best E5 conductor)
    local = sorted((s[0] for s in seats if not s[0].is_remote), key=lambda d: d.usable_bytes, reverse=True)
    for n in range(2, len(local) + 1):
        joined = local[:n]
        if len(seats) - n < (0 if painters else 1):
            break  # nobody left to direct
        if head is not None and _vram(joined) <= _vram(head.seat):
            continue
        pick = choose(joined, CONDUCTOR_MIN_SPEED, can_conduct)
        if pick is not None and (head is None or _better_conductor(pick, head)):
            head = pick
    if head is None:
        raise ValueError(f"no model in the list can conduct on {seats[0][0].name} at {CONDUCTOR_MIN_SPEED:g} "
                         "tokens/s or more (`catalog --update` reads the models' sizes first)")
    taken = {id(d) for d in head.seat}
    seats = [head.seat] + [s for s in seats if not any(id(d) in taken for d in s)]
    if not head.seat[0].is_remote:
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
    data = {"conductor": {"model": head.entry["id"], "gpu": gpu_name(head.seat), "think": False},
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
        members.append({"name": m.name, "role": m.label, "role_key": m.role or "", "model": m.model, "gpu": m.gpu,
                        "port": m.port, "conductor": m.conductor, "here": not s.remote})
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


def _media_download_gib(m: Member) -> float:
    """What starting a picture or video member on this PC downloads first (0 when its files are here)."""
    from .imagegen import download_gib, find_files, find_model

    model = find_model(m.model, "image" if m.is_image else "video")
    return 0.0 if find_files(model) is not None else round(download_gib(model), 1)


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
            "download_gib": _media_download_gib(m) if m.is_media and not remote else 0.0,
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
