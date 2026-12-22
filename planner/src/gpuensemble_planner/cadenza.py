"""Cadenza (カデンツァ): the model starts talking by itself, as an agent named Aria (アリア).

The idea: a model that does not only answer but thinks and speaks first, "like a local version of Meta's
Muse". Choices made in its design: off by default (the user picks 控えめ / 普通 / 多め), it keeps going while the chat page is closed and tells
the user with a Windows notification, the first things it looks at are on this PC only, and the agent is
called Aria while the feature is called Cadenza.

How it works (stage 1):

* A trigger comes: a time of day the user set ("08:00"), or the conversation has been quiet for some minutes.
* Rules that keep it quiet are checked first: the level's hourly cap, quiet hours (00:00-07:00 by default), an
  answer being generated, the team's members at work (pictures, video, a debate), another program using the
  cards (nvidia-smi), the user typing, and after two messages that got no reply the wait doubles, after three
  it stops in that conversation.
* The model judges whether speaking now is worth it: it answers with JSON only, ``{"speak": true/false,
  "topic": ..., "remember": ...}``. A topic too close to one Aria raised lately is dropped by the code too. At a
  time the user set she always says something (a greeting at least): the user asked for it.
* Then the model writes the message. A chat page that shows that conversation gets it at once through
  ``GET /gpuensemble/cadenza/events`` (server-sent events) and saves it like an answer. It is added to the saved
  conversation (``chatstore``) here as well, so a page closed at that moment does not lose it; with no page
  showing it, a Windows notification says so. Clicking it opens the chat.
* Aria's memory is a Markdown file the user can read and change (``home/cadenza/memory.md``); a judgment may
  add one line to it. Each judgment is written to ``home/cadenza/log.jsonl``.

Stage 2 adds:

* News (新着): search words the user registers. Every ``news_every`` minutes each word is searched (the chat
  pages' web search settings, GPUEnsemble's own search reads news and Hacker News); results not seen before are a
  trigger. The first search of a word only notes what is there. The model judges them like the other triggers
  and, when it speaks about one, the page is read first (no asking: the user allowed searches and page reads for
  Cadenza, 2026-12-11).
* Goals (目標): errands Aria follows (``home/cadenza/goals.json``). The user adds, ticks and removes them in the
  page; a judgment may add one the user said they want done. Open goals are shown to the model each time.
* The activity log (記録): ``log.jsonl`` shown in the page, newest first.

The HTTP side (``handle``, ``stream``) is served by the concerto gateway and the handoff proxy (``Front``),
under ``/gpuensemble/cadenza``, for a page opened on this PC only.
"""
from __future__ import annotations

import datetime
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Callable

from . import thinking

PREFIX = "/gpuensemble/cadenza"
EVENTS = PREFIX + "/events"
LOCAL = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
AGENT = {"ja": "アリア", "en": "Aria"}

# level: (minutes of quiet before Aria thinks of speaking, messages per hour at most)
LEVELS: dict[str, tuple[int, int] | None] = {"off": None, "low": (30, 2), "normal": (10, 4), "high": (5, 10)}
TICK = 20.0  # seconds between looks
TIME_WINDOW = 30 * 60  # a time trigger still fires this long after its time (the PC was busy, the cards were)
UNANSWERED_SLOW = 2  # after this many messages with no reply, the quiet time doubles
UNANSWERED_STOP = 3  # ... and after this many Aria does not speak in that conversation again until the user does
CONTEXT_MESSAGES = 12  # of the conversation shown to the model
CONTEXT_CHARS = 1200  # of each of them
# put where a long message was cut for the model: without it Aria said 「前の返信が途中で切れてしまいました」 about a
# complete 1,600-character answer (the 4090 PC, 2026-12-15)
CUT = " …(長いので以下省略。実際のメッセージは最後まで届いています / cut here for length; the message itself was complete)"
MEMORY_SAME = 0.5  # a memory line this close to one kept already is a rewording (0.7 let three through, 2026-12-15)
MEMORY_CHARS = 4000  # of the memory file shown to the model
RECENT_TOPICS = 10  # topics kept to keep Aria from repeating herself
SAME_TOPIC = 0.7  # share of the shorter topic's character bigrams at which a topic counts as said already
JUDGE_TOKENS = 300
TIMED_TOPIC = {"ja": "%s のあいさつと、いまの話題やその日の一言まとめ", "en": "a greeting for %s and a word on the topic or the day"}
SPEAK_TOKENS = 700
NO_THINKING = thinking.OFF
OURS = re.compile(r"^(?:llama|rpc-server|sd-server|gpue|gpuensemble|ggml|comfy)", re.IGNORECASE)  # (not ollama)
HHMM = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
MAX_WORDS = 8  # news search words
NEWS_EVERY = (15, 1440)  # minutes between searches of one word: least, most
NEWS_KEEP = 24 * 3600  # a found item waits this long for a moment Aria may speak, then it is dropped
NEWS_ITEMS = 5  # new items shown to the model at once
SEEN_KEEP = 200  # addresses remembered per word
PAGE_CHARS = 3000  # of a news page read before Aria speaks about it
MAX_GOALS = 30
LOG_SHOWN = 50  # log entries the page shows


@dataclass
class Settings:
    level: str = "off"
    times: list[str] = field(default_factory=list)  # "08:00": a time of day Aria may speak (a greeting, a summary)
    quiet_from: str = "00:00"
    quiet_to: str = "07:00"
    news: list[str] = field(default_factory=list)  # search words whose new results are a trigger
    news_every: int = 60  # minutes between searches of one word

    def public(self) -> dict:
        return asdict(self)


def folder_of(home: str) -> str:
    return os.path.join(home, "cadenza")


def settings_path(home: str) -> str:
    return os.path.join(folder_of(home), "settings.json")


def load_settings(home: str | None) -> Settings:
    if not home:
        return Settings()
    try:
        with open(settings_path(home), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return Settings()
    try:
        return update_settings(Settings(), data if isinstance(data, dict) else {})
    except ValueError:
        return Settings()


def save_settings(home: str, s: Settings) -> None:
    os.makedirs(folder_of(home), exist_ok=True)
    tmp = settings_path(home) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s.public(), f, ensure_ascii=False, indent=1)
    os.replace(tmp, settings_path(home))


def update_settings(s: Settings, data: dict) -> Settings:
    """``s`` with the fields of ``data`` that are given; ValueError for a value that is not allowed."""
    level = data.get("level", s.level)
    if level not in LEVELS:
        raise ValueError(f"level is one of {', '.join(LEVELS)}")
    times = data.get("times", s.times)
    if isinstance(times, str):
        times = [t for t in re.split(r"[\s,、]+", times) if t]
    if not isinstance(times, list) or len(times) > 12:
        raise ValueError("times: at most 12 times of day like 08:00")
    norm = []
    for t in times:
        m = HHMM.match(str(t).strip())
        if not m:
            raise ValueError(f"not a time of day (08:00): {t}")
        norm.append(f"{int(m.group(1)):02d}:{m.group(2)}")
    quiet = []
    for key in ("quiet_from", "quiet_to"):
        v = str(data.get(key, getattr(s, key))).strip()
        m = HHMM.match(v)
        if not m:
            raise ValueError(f"{key}: not a time of day (07:00): {v}")
        quiet.append(f"{int(m.group(1)):02d}:{m.group(2)}")
    news = data.get("news", s.news)
    if isinstance(news, str):
        news = news.splitlines() if "\n" in news else re.split(r"[,、]", news)
    if not isinstance(news, list):
        raise ValueError("news: a list of search words")
    words = list(dict.fromkeys(" ".join(str(w).split())[:80] for w in news if str(w).strip()))
    if len(words) > MAX_WORDS:
        raise ValueError(f"news: at most {MAX_WORDS} search words")
    try:
        every = int(data.get("news_every", s.news_every))
    except (TypeError, ValueError):
        raise ValueError("news_every: minutes") from None
    if not NEWS_EVERY[0] <= every <= NEWS_EVERY[1]:
        raise ValueError(f"news_every: {NEWS_EVERY[0]} to {NEWS_EVERY[1]} minutes")
    return Settings(level=level, times=sorted(set(norm)), quiet_from=quiet[0], quiet_to=quiet[1], news=words,
                    news_every=every)


def minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def in_quiet(s: Settings, now: datetime.datetime) -> bool:
    a, b, t = minutes(s.quiet_from), minutes(s.quiet_to), now.hour * 60 + now.minute
    if a == b:
        return False
    return a <= t < b if a < b else (t >= a or t < b)


def bigrams(text: str) -> set[str]:
    t = re.sub(r"\s+", "", text.lower())
    return {t[i:i + 2] for i in range(len(t) - 1)} or ({t} if t else set())


def similar(a: str, b: str) -> float:
    x, y = bigrams(a), bigrams(b)
    if not x or not y:
        return 0.0
    return len(x & y) / min(len(x), len(y))  # a topic inside a longer one counts as the same


JAPANESE = re.compile(r"[぀-ヿ一-鿿]")


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return ""


def language_of(messages: list[dict]) -> str:
    for m in reversed(messages):
        if m.get("role") == "user" and JAPANESE.search(text_of(m.get("content"))):
            return "ja"
    return "ja" if not any(m.get("role") == "user" for m in messages) and _japanese_pc() else "en"


def _japanese_pc() -> bool:
    import locale
    try:
        lang = locale.getlocale()[0] or ""
    except ValueError:
        lang = ""
    return lang.lower().startswith(("ja", "japanese"))


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    return text.strip()


def parse_judgment(text: str) -> dict:
    """The model's JSON answer ({"speak", "topic", "remember"}); a reply that is not JSON means do not speak."""
    text = strip_thinking(text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    nothing = {"speak": False, "topic": "", "remember": "", "goal": "", "item": 0}
    if not m:
        return nothing
    try:
        data = json.loads(m.group(0))
    except ValueError:
        return nothing
    if not isinstance(data, dict):
        return nothing
    speak = data.get("speak")
    speak = speak is True or str(speak).lower() in ("true", "yes", "1")
    try:
        item = int(data.get("item") or 0)
    except (TypeError, ValueError):
        item = 0
    return {"speak": speak, "topic": str(data.get("topic") or "")[:300],
            "remember": str(data.get("remember") or "")[:300], "goal": str(data.get("goal") or "")[:200],
            "item": item}


def cut(text: str) -> str:
    return text if len(text) <= CONTEXT_CHARS else text[:CONTEXT_CHARS] + CUT


def template_words(line: str) -> bool:
    """Whether a judgment's field holds the prompt's own words copied back, not something new."""
    return (line.lower() in ("none", "null", "なし", "-", "empty") or "なければ空" in line or "or empty" in line
            or "(なければ" in line)


def web_search(home: str | None) -> Callable[[str], list[dict]]:
    """``search(words)`` for news: the chat pages' web search settings; GPUEnsemble's own search reads its news
    sources (GDELT, Hacker News) only. ``[{"title", "url", "snippet"}]``."""
    def search(words: str) -> list[dict]:
        from . import web
        s = web.load_settings(home)
        found = web.search(words, s, sources=["news", "hackernews"] if s.provider == "gpuensemble" else None)
        return [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in found if r.url]
    return search


def web_page(url: str) -> str:
    from . import web
    return web.read_page(url, limit=PAGE_CHARS)[1]


def llama_ask(port: int, host: str = "127.0.0.1", timeout: float = 600) -> Callable[[list[dict], int], str]:
    """A ``ask(messages, max_tokens)`` for a llama-server (or gpue-server) on ``port``: the answer's text."""
    def ask(messages: list[dict], max_tokens: int) -> str:
        body = dict(NO_THINKING, messages=messages, max_tokens=max_tokens, stream=False, temperature=0.7,
                    presence_penalty=0.5)

        def call(body: dict) -> dict:
            req = urllib.request.Request(f"http://{host}:{port}/v1/chat/completions",
                                         data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        data = thinking.send(f"{host}:{port}", body, call, thinking.urllib_refusal)
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        return str(msg.get("content") or "")
    return ask


_gpu_seen: tuple[float, list[str]] = (0.0, [])


BUSY_UTIL = 50  # % of a card's time in use at which something counts as working on it


def compute_only(pids_text: str) -> list[str]:
    """Names of the processes of type C (compute only) in ``nvidia-smi -q -d PIDS``, other than GPUEnsemble's.

    On Windows (WDDM) every program that draws on the screen (explorer.exe, the browser, the taskbar) is listed
    as C+G, also by ``--query-compute-apps``: those are not work on the card. Measured on the E5 (2026-12-11):
    with them counted Aria never spoke."""
    names: list[str] = []
    kind = ""
    for line in pids_text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "Type":
            kind = value
        elif key == "Name":
            name = os.path.basename(value.replace("\\", "/"))
            # python can be ComfyUI for the team's video member: that one shows on the team's board instead
            if kind == "C" and name and not OURS.search(name) and not name.lower().startswith("python") \
                    and name not in names:
                names.append(name)
            kind = ""
    return names


def busy_cards(util_text: str) -> list[str]:
    """``GPU n at X%`` for each card at least ``BUSY_UTIL`` % in use, from ``--query-gpu=index,utilization.gpu``
    (a game shows only this way on Windows: it is C+G like the desktop)."""
    out = []
    for line in util_text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= BUSY_UTIL:
            out.append(f"GPU {parts[0]} at {parts[1]}%")
    return out


def other_gpu_users(now: float | None = None) -> list[str]:
    """What else works on the NVIDIA cards now (another AI tool, a game), as names. nvidia-smi is asked at most
    every 30 s; no nvidia-smi or no answer means none."""
    global _gpu_seen
    now = time.time() if now is None else now
    if now - _gpu_seen[0] < 30:
        return _gpu_seen[1]
    names: list[str] = []
    try:
        def smi(*args: str) -> str:
            return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=10,
                                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        names = compute_only(smi("-q", "-d", "PIDS"))
        names += busy_cards(smi("--query-gpu=index,utilization.gpu", "--format=csv,noheader,nounits"))
    except (OSError, subprocess.SubprocessError):
        names = []
    _gpu_seen = (now, names)
    return names


def windows_notify(title: str, text: str, url: str) -> None:
    """A Windows toast that opens ``url`` when clicked; nothing on other systems or when it fails."""
    if sys.platform != "win32":
        return
    from xml.sax.saxutils import escape
    toast = (f'<toast activationType="protocol" launch="{escape(url, {chr(34): "&quot;"})}"><visual>'
             f'<binding template="ToastGeneric"><text>{escape(title)}</text><text>{escape(text[:200])}</text>'
             f'</binding></visual></toast>')
    script = (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null;"
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null;"
        "$x = New-Object Windows.Data.Xml.Dom.XmlDocument; $x.LoadXml($env:GPUE_TOAST);"
        "$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\\WindowsPowerShell\\v1.0\\powershell.exe';"
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show("
        "[Windows.UI.Notifications.ToastNotification]::new($x))")
    try:
        subprocess.Popen(["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
                         env=dict(os.environ, GPUE_TOAST=toast), stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except OSError:
        pass


@dataclass
class Context:
    """What the open chat page last said: the conversation it shows and whether the user is typing."""
    chat: str | None = None
    messages: list[dict] = field(default_factory=list)
    typing: bool = False
    seen: float = 0.0  # when the page last said so
    active: float = 0.0  # when the conversation last changed (a message added)
    unanswered: int = 0  # Aria's messages since the user last wrote
    judged: float = 0.0  # when a quiet-time judgment last ran for this state


class Cadenza:
    """Aria's loop. ``ask(messages, max_tokens)`` asks the model, ``busy()`` names other work on the cards (or
    None), ``chats`` keeps conversations (``chatstore.Store``), ``notify(title, text, url)`` tells the user."""

    def __init__(self, home: str | None, ask: Callable[[list[dict], int], str],
                 busy: Callable[[], str | None] = lambda: None, chats=None,
                 notify: Callable[[str, str, str], None] = windows_notify, page_url: str = "",
                 model: str = "", mode: str = "", log: Callable[[str], None] = lambda s: None,
                 clock: Callable[[], float] = time.time, gpu_users: Callable[[], list[str]] = other_gpu_users,
                 local_time: Callable[[float], datetime.datetime] = datetime.datetime.fromtimestamp,
                 search: Callable[[str], list[dict]] | None = None,
                 read_page: Callable[[str], str] = web_page) -> None:
        self.home = home
        self.search = search or web_search(home)
        self.read_page = read_page
        self.ask = ask
        self.busy = busy
        self.chats = chats
        self.notify = notify
        self.page_url = page_url
        self.model = model
        self.mode = mode
        self.log = log
        self.clock = clock
        self.gpu_users = gpu_users
        self.local_time = local_time
        self.lock = threading.RLock()
        self.context = Context()
        self.pages: list[tuple[queue.Queue, dict]] = []  # an open page's queue and what it shows ({"chat"})
        self.spoken: list[tuple[float, str]] = []  # (when, topic) of Aria's messages
        self.fired: set[str] = set()  # "2026-12-11 08:00": time triggers done
        self.generating = 0
        self.last: dict = {}  # the last judgment, for the page's settings
        self.remembered_for: tuple | None = None  # the user's messages when a memory line was last added
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # -- settings and files -------------------------------------------------------------------------
    @property
    def settings(self) -> Settings:
        return load_settings(self.home)

    def memory_path(self) -> str | None:
        return os.path.join(folder_of(self.home), "memory.md") if self.home else None

    def memory(self) -> str:
        p = self.memory_path()
        if not p:
            return ""
        try:
            with open(p, encoding="utf-8") as f:
                return f.read()
        except OSError:
            return ""

    def set_memory(self, text: str) -> None:
        p = self.memory_path()
        if not p:
            raise ValueError("no home folder")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            f.write(text[:200_000])
        os.replace(p + ".tmp", p)

    def remember(self, line: str, now: float) -> bool:
        """Adds one line to the memory file; False when it is empty, the template's words or known already."""
        line = " ".join(line.split())
        if not line or not self.memory_path():
            return False
        if template_words(line):
            return False  # the template's words copied back
        old = self.memory()
        known = [ln.split(": ", 1)[-1] for ln in old.splitlines() if ln.strip()]
        if line in old or any(similar(line, k) >= MEMORY_SAME for k in known):
            return False
        day = self.local_time(now).strftime("%Y-%m-%d")
        self.set_memory((old.rstrip("\n") + "\n" if old.strip() else "") + f"- {day}: {line}\n")
        return True

    # -- goals --------------------------------------------------------------------------------------
    def goals_path(self) -> str | None:
        return os.path.join(folder_of(self.home), "goals.json") if self.home else None

    def goals(self) -> list[dict]:
        p = self.goals_path()
        try:
            with open(p, encoding="utf-8") as f:  # type: ignore[arg-type]
                data = json.load(f)
        except (OSError, ValueError, TypeError):
            return []
        return clean_goals(data if isinstance(data, list) else [])

    def set_goals(self, goals) -> list[dict]:
        p = self.goals_path()
        if not p:
            raise ValueError("no home folder")
        if not isinstance(goals, list):
            raise ValueError("goals: a list")
        goals = clean_goals(goals)
        if len(goals) > MAX_GOALS:
            raise ValueError(f"at most {MAX_GOALS} goals")
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(goals, f, ensure_ascii=False, indent=1)
        os.replace(p + ".tmp", p)
        return goals

    def add_goal(self, text: str, now: float) -> bool:
        """A goal a judgment found in the conversation; False when it is there already (or not a goal)."""
        text = " ".join(text.split())
        if not text or template_words(text) or not self.goals_path():
            return False
        goals = self.goals()
        if any(similar(text, g["text"]) >= SAME_TOPIC for g in goals) or len(goals) >= MAX_GOALS:
            return False
        goals.append({"id": os.urandom(4).hex(), "text": text, "done": False,
                      "added": self.local_time(now).strftime("%Y-%m-%d"), "by": "aria"})
        self.set_goals(goals)
        return True

    # -- news -----------------------------------------------------------------------------------------
    def news_path(self) -> str | None:
        return os.path.join(folder_of(self.home), "news.json") if self.home else None

    def news_state(self) -> dict:
        state = {"seen": {}, "checked": {}, "pending": []}
        p = self.news_path()
        if not p:
            return json.loads(json.dumps(getattr(self, "_news_mem", state)))
        if p:
            try:
                with open(p, encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    for k in state:
                        if isinstance(data.get(k), type(state[k])):
                            state[k] = data[k]
            except (OSError, ValueError):
                pass
        return state

    def save_news(self, state: dict) -> None:
        p = self.news_path()
        if not p:
            self._news_mem = state
            return
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p + ".tmp", "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(p + ".tmp", p)

    def check_news(self, now: float) -> dict | None:
        """Searches the registered word that waited longest, when its time has come: ``{"word", "new"}`` or None.
        A word's first search only notes what is there, so that old results are not news."""
        s = self.settings
        if LEVELS.get(s.level) is None or not s.news or in_quiet(s, self.local_time(now)):
            return None
        state = self.news_state()
        due = [w for w in s.news if now - float(state["checked"].get(w) or 0) >= s.news_every * 60]
        if not due:
            return None
        word = min(due, key=lambda w: float(state["checked"].get(w) or 0))
        state["checked"] = {w: t for w, t in state["checked"].items() if w in s.news}
        state["checked"][word] = now
        try:
            found = self.search(word)
        except Exception as e:  # noqa: BLE001 - a search that fails is tried again next time
            self.save_news(state)
            self.write_log({"at": self.local_time(now).isoformat(timespec="seconds"), "trigger": "news",
                            "word": word, "spoke": False, "why": f"search failed: {e}"})
            return None
        first = word not in state["seen"]
        seen = list(state["seen"].get(word) or [])
        waiting = {i.get("url") for i in state["pending"]}
        new = [r for r in found if r.get("url") and r["url"] not in seen and r["url"] not in waiting]
        state["seen"] = {w: v for w, v in state["seen"].items() if w in s.news}
        state["seen"][word] = (seen + [r["url"] for r in found if r.get("url") and r["url"] not in seen])[-SEEN_KEEP:]
        if not first:
            for r in new:
                state["pending"].append({"word": word, "title": str(r.get("title") or "")[:200],
                                         "url": r["url"], "snippet": str(r.get("snippet") or "")[:300],
                                         "found": now})
        self.save_news(state)
        return {"word": word, "new": 0 if first else len(new)}

    def write_log(self, entry: dict) -> None:
        self.last = entry
        if not self.home:
            return
        try:
            os.makedirs(folder_of(self.home), exist_ok=True)
            with open(os.path.join(folder_of(self.home), "log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except OSError:
            pass

    # -- what the page and the server tell it -------------------------------------------------------
    def report(self, data: dict) -> None:
        """The open page's state: ``{"chat", "messages", "typing"}``."""
        now = self.clock()
        chat = data.get("chat") or None
        msgs = [{"role": m.get("role"), "content": cut(text_of(m.get("content"))),
                 **({"cadenza": True} if m.get("cadenza") else {})}
                for m in (data.get("messages") or [])[-CONTEXT_MESSAGES:]
                if isinstance(m, dict) and m.get("role") in ("user", "assistant")]
        with self.lock:
            c = self.context
            changed = chat != c.chat or [m["content"] for m in msgs] != [m["content"] for m in c.messages]
            if changed:
                c.active = now
                # Aria's own messages after the user's last one
                n = 0
                for m in reversed(msgs):
                    if m["role"] == "user":
                        break
                    n += 1 if m.get("cadenza") else 0
                c.unanswered = n
            c.chat, c.messages, c.typing, c.seen = chat, msgs, bool(data.get("typing")), now

    @contextmanager
    def working(self):
        """Around an answer being generated: Aria stays quiet meanwhile."""
        with self.lock:
            self.generating += 1
        try:
            yield
        finally:
            with self.lock:
                self.generating -= 1

    def subscribe(self, shows: dict) -> queue.Queue:
        q: queue.Queue = queue.Queue()
        with self.lock:
            self.pages.append((q, shows))
        return q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self.lock:
            self.pages = [p for p in self.pages if p[0] is not q]

    def page_open(self) -> bool:
        with self.lock:
            return bool(self.pages) and self.clock() - self.context.seen < 120

    # -- deciding -----------------------------------------------------------------------------------
    def due(self, now: float) -> dict | None:
        """The trigger that came, as ``{"kind": "time"|"news"|"quiet", ...}``, or None."""
        s = self.settings
        level = LEVELS.get(s.level)
        if level is None:
            return None
        local = self.local_time(now)
        for t in s.times:
            at = local.replace(hour=int(t[:2]), minute=int(t[3:]), second=0, microsecond=0)
            key = f"{local:%Y-%m-%d} {t}"
            if key not in self.fired and 0 <= (local - at).total_seconds() <= TIME_WINDOW:
                return {"kind": "time", "at": t, "key": key}
        state = self.news_state()
        fresh = [i for i in state["pending"] if now - float(i.get("found") or 0) < NEWS_KEEP]
        if len(fresh) != len(state["pending"]):
            state["pending"] = fresh
            self.save_news(state)
        if fresh:
            return {"kind": "news", "items": fresh[:NEWS_ITEMS]}
        with self.lock:
            c = self.context
            if not c.messages or c.unanswered >= UNANSWERED_STOP:
                return None
            wait = level[0] * 60 * (2 if c.unanswered >= UNANSWERED_SLOW else 1)
            since = max(c.active, c.judged)
            if now - since >= wait:
                return {"kind": "quiet", "minutes": round((now - c.active) / 60)}
        return None

    def quiet_reason(self, now: float) -> str | None:
        """Why Aria keeps quiet now, or None."""
        s = self.settings
        level = LEVELS.get(s.level)
        if level is None:
            return "off"
        if in_quiet(s, self.local_time(now)):
            return "quiet hours"
        with self.lock:
            if self.generating:
                return "an answer is being generated"
            if self.context.typing and now - self.context.seen < 120:
                return "the user is typing"
            if sum(1 for t, _ in self.spoken if now - t < 3600) >= level[1]:
                return "hourly cap"
        other = self.busy()
        if other:
            return other
        users = self.gpu_users()
        if users:
            return "the cards are in use by " + ", ".join(users[:3])
        return None

    def prompts(self, trigger: dict, lang: str, now: float) -> tuple[list[dict], list[dict]]:
        """The judging request and the speaking request (without the topic, added after judging)."""
        name = AGENT[lang]
        local = self.local_time(now)
        with self.lock:
            convo = list(self.context.messages)
            recent = [t for _, t in self.spoken[-RECENT_TOPICS:]]
        memory = self.memory()[-MEMORY_CHARS:]
        goals = [g for g in self.goals() if not g["done"]]
        items = trigger.get("items") or []
        listed = "\n".join(f"{n}. [{i['word']}] {i['title']}" + (f" — {i['snippet']}" if i.get("snippet") else "")
                           + f" ({i['url']})" for n, i in enumerate(items, 1))
        if lang == "ja":
            what = (f"設定された時刻 {trigger['at']} になりました。" if trigger["kind"] == "time"
                    else f"登録された検索ワードの新着が {len(items)} 件見つかりました:\n{listed}\n"
                         "ユーザーの興味や続けている用事に合うものがあれば知らせます。合わないもの、古い話、"
                         "宣伝だけのものなら false です。話すときは、その記事の番号を item に書きます。"
                    if trigger["kind"] == "news" else f"会話が {trigger['minutes']} 分止まっています。")
            persona = (f"あなたは「{name}」。この PC で動くユーザー専属の AI エージェントです。頼まれるのを待つだけでなく、"
                       "役に立つときや会話を楽しくできるときは自分から話しかけます。短く、自然な日本語で話し、英単語は混ぜません (製品名や型番はそのまま)。")
            judge = (f"{what}\n"
                     "今ユーザーに自分から話しかける価値があるかを判断してください。前の話の続きで言い残したこと、"
                     "役に立つ提案、あいさつやその日のまとめなど、話す価値があるときだけ speak を true にします。"
                     "最近自分から話した話題と同じなら false です。続きで役に立つ一言が思いつくなら、遠慮せず true にしてかまいません (話しすぎは回数の上限と、返事がないときの間隔で抑えています)。\n"
                     "まず、直近の会話からユーザーについて新しく分かったこと (持っている PC やカード、好み、予定、"
                     "続けている用事) を remember に 1 行で書きます。「覚えていること」にもうある内容は書きません。"
                     "例: 「2080 SUPER を 2 枚持っていて、もう 1 枚足すか考えている」「動画は 4090 PC で作っている」。"
                     "本当に何もなければ空にします。\n"
                     "ユーザーがこれからやりたい、やらなければと言った用事が「目標」にまだなければ goal に 1 行で書きます"
                     " (例: 「3 枚目のカードを買うか決める」)。なければ空にします。\n"
                     'JSON だけで答えてください: {"remember": "ユーザーについて新しく分かったこと (なければ空)", '
                     '"goal": "新しい用事 (なければ空)", "speak": true か false, "topic": "話す内容を一言"'
                     + (', "item": 記事の番号' if items else "") + "}")
        else:
            what = (f"It is {trigger['at']}, a time the user set." if trigger["kind"] == "time"
                    else f"New results came for the user's registered search words:\n{listed}\n"
                         "Tell the user about one if it fits their interests or ongoing errands; false for ones that do "
                         "not, old news or mere advertising. When you speak about one, put its number in item."
                    if trigger["kind"] == "news"
                    else f"The conversation has been quiet for {trigger['minutes']} minutes.")
            persona = (f"You are {name}, the user's own AI agent running on this PC. You do not only wait to be "
                       "asked: when it helps or makes the conversation better, you speak first. Keep it short and natural.")
            judge = (f"{what}\n"
                     "Decide whether speaking to the user now is worth it: something left unsaid in the last topic, a "
                     "useful suggestion, a greeting or a summary of the day. Set speak to true only then; false if it "
                     "repeats a topic you raised lately. When a useful follow-up comes to mind, do not hold back: speaking too often is already limited by an hourly cap and by waiting longer when the user does not answer.\n"
                     "First, put in remember one line on anything new the conversation tells about the user (their PCs "
                     "and cards, likes, plans, ongoing errands) that is not in what you remember already, e.g. \"has two "
                     "2080 SUPER cards and thinks of adding a third\". Leave it empty only when there is nothing new.\n"
                     "When the user said they want or need to do something that is not among the goals yet, put it in "
                     "goal in one line (e.g. \"decide whether to buy a third card\"); else leave it empty.\n"
                     'Answer with JSON only: {"remember": "what is new about the user (or empty)", '
                     '"goal": "a new errand (or empty)", "speak": true or false, "topic": "what to say, in a few words"'
                     + (', "item": the number of the result' if items else "") + "}")
        notes = ""
        if memory.strip():
            notes += ("\n\n# 覚えていること\n" if lang == "ja" else "\n\n# What you remember\n") + memory
        if goals:
            notes += (("\n\n# 目標 (追いかけている用事)\n" if lang == "ja" else "\n\n# Goals (errands you follow)\n")
                      + "\n".join(f"- {g['text']}" for g in goals))
        if recent:
            notes += (("\n\n# 最近自分から話した話題\n" if lang == "ja" else "\n\n# Topics you raised lately\n")
                      + "\n".join(f"- {t}" for t in recent))
        transcript = "\n".join(f"{'User' if m['role'] == 'user' else name}: {m['content']}" for m in convo)
        if transcript:
            notes += ("\n\n# 直近の会話\n" if lang == "ja" else "\n\n# The conversation so far\n") + transcript
        # The date goes to the speaking request too: without it Aria took the date of a memory line for today's
        # (the E5, 2026-12-14: 「今日で12月11日金曜日」 on the 14th).
        days = "月火水木金土日" if lang == "ja" else ""
        today = (f"\n\n今は {local:%Y-%m-%d} ({days[local.weekday()]}) {local:%H:%M} です。「覚えていること」の日付は書いた日で、今日ではありません。"
                 if lang == "ja" else
                 f"\n\nIt is now {local:%A %Y-%m-%d %H:%M}. Dates in what you remember are when they were written, not today.")
        # Both requests begin with the same system message (persona, notes, then the time last) and the judging
        # instructions come as the user's turn: llama-server then picks the slot that already holds that prefix
        # and does not read it again. On the E5 (2026-12-14, Qwen4-35B-A3B) each request re-read 1,400-3,000
        # tokens: judging took 13-18 s, a message 20-26 s.
        system = persona + notes + today
        judging = [{"role": "system", "content": system},
                   {"role": "user", "content": judge + ("\n判断して JSON で答えてください。" if lang == "ja"
                                                         else "\nDecide and answer in JSON.")}]
        speaking = [{"role": "system", "content": system}] + [
            {"role": m["role"], "content": m["content"]} for m in convo]
        return judging, speaking

    def step(self, now: float | None = None) -> dict | None:
        """One look: the log entry of what was decided, or None when no trigger came."""
        now = self.clock() if now is None else now
        trigger = self.due(now)
        if trigger is None:
            return None
        entry: dict = {"at": self.local_time(now).isoformat(timespec="seconds"), "trigger": trigger["kind"]}
        reason = self.quiet_reason(now)
        if reason:
            if trigger["kind"] == "quiet":
                with self.lock:
                    self.context.judged = now  # look again after the same quiet time, not every tick
            entry.update(spoke=False, why=reason)
            last = self.last
            if last.get("trigger") == entry["trigger"] and last.get("why") == reason and not last.get("spoke"):
                self.last = entry  # a time trigger is looked at every 20 s for 30 minutes: one line for it in the log
            else:
                self.write_log(entry)
            return entry
        if trigger["kind"] == "time":
            self.fired.add(trigger["key"])
        items = trigger.get("items") or []
        if items:
            entry.update(items=[i["title"] for i in items], word=items[0]["word"])
            state = self.news_state()
            used = {i["url"] for i in items}
            state["pending"] = [i for i in state["pending"] if i.get("url") not in used]
            self.save_news(state)  # judged once, whatever comes of it
        with self.lock:
            self.context.judged = now
            chat = self.context.chat if trigger["kind"] == "quiet" else self.context.chat
            lang = language_of(self.context.messages)
        judging, speaking = self.prompts(trigger, lang, now)
        try:
            verdict = parse_judgment(self.ask(judging, JUDGE_TOKENS))
        except (OSError, ValueError, urllib.error.URLError) as e:
            entry.update(spoke=False, why=f"the model did not answer: {e}")
            self.write_log(entry)
            return entry
        if verdict["remember"]:
            # One line per thing the user said: every later look at the same conversation wrote the same fact
            # again in other words (4 near-copies in one quiet spell on the 4090 PC, 2026-12-15).
            with self.lock:
                said = tuple(m["content"] for m in self.context.messages if m["role"] == "user")
            if said != self.remembered_for and self.remember(verdict["remember"], now):
                self.remembered_for = said
        entry.update(topic=verdict["topic"], remember=verdict["remember"])
        if verdict["goal"] and self.add_goal(verdict["goal"], now):
            entry.update(goal=verdict["goal"])
        timed = trigger["kind"] == "time"
        if timed and not verdict["speak"]:
            # A time the user set is a promise: the E5 (2026-12-11, Qwen3.5-9B) judged "no" 2 times in 3 there,
            # so at a set time Aria always says something, a greeting or a word on the day at least.
            verdict["speak"] = True
            verdict["topic"] = verdict["topic"] or (TIMED_TOPIC[lang] % trigger["at"])
            entry.update(topic=verdict["topic"], forced=True)
        if not verdict["speak"]:
            entry.update(spoke=False, why="the model chose not to speak")
            self.write_log(entry)
            return entry
        with self.lock:
            said = [t for _, t in self.spoken[-RECENT_TOPICS:]]
        if not timed and verdict["topic"] and any(similar(verdict["topic"], t) >= SAME_TOPIC for t in said):
            entry.update(spoke=False, why="said already")
            self.write_log(entry)
            return entry
        speaking[0]["content"] += (f"\n\n# 今から話すこと\n{verdict['topic']}\n" if lang == "ja"
                                   else f"\n\n# What you are about to say\n{verdict['topic']}\n")
        if items:
            speaking[0]["content"] += self.news_part(items, verdict["item"], lang, entry)
        speaking.append({"role": "user", "content":
                         ("(ユーザーはまだ何も言っていません。あなたから自分の言葉で話しかけてください。前置きは不要です。"
                          "英単語は混ぜず、日本語だけで書いてください (製品名・型番・アドレスはそのまま)。)"
                          if lang == "ja" else
                          "(The user has said nothing yet. Speak to them first, in your own words, without preamble.)")})
        if self.generating or (self.context.typing and self.clock() - self.context.seen < 120):
            entry.update(spoke=False, why="the user came back first")
            self.write_log(entry)
            return entry
        try:
            text = strip_thinking(self.ask(speaking, SPEAK_TOKENS))
        except (OSError, ValueError, urllib.error.URLError) as e:
            entry.update(spoke=False, why=f"the model did not answer: {e}")
            self.write_log(entry)
            return entry
        if not text:
            entry.update(spoke=False, why="empty message")
            self.write_log(entry)
            return entry
        where = self.deliver(chat, text, trigger["kind"], verdict["topic"], lang, now)
        entry.update(spoke=True, chat=where["chat"], shown=where["shown"], text=text[:300])
        self.write_log(entry)
        return entry

    def news_part(self, items: list[dict], pick: int, lang: str, entry: dict) -> str:
        """What the speaking request is told about the news: the result Aria picked, its page read first."""
        chosen = items[pick - 1] if 1 <= pick <= len(items) else None
        if chosen is None:
            listed = "\n".join(f"- {i['title']} ({i['url']})" for i in items)
            return (f"\n# 新着\n{listed}\n話す記事の題名とアドレスを添えてください。\n" if lang == "ja"
                    else f"\n# New results\n{listed}\nName the result you talk about and give its address.\n")
        entry.update(url=chosen["url"])
        try:
            page = self.read_page(chosen["url"])[:PAGE_CHARS]
        except Exception as e:  # noqa: BLE001 - the title and the snippet still say something
            page = ""
            entry.update(page=f"not read: {e}")
        head = f"{chosen['title']}\n{chosen['url']}\n{chosen.get('snippet') or ''}"
        if lang == "ja":
            return (f"\n# 知らせる新着 (検索ワード「{chosen['word']}」)\n{head}\n"
                    + (f"\n## ページの中身 (抜粋)\n{page}\n" if page else "")
                    + "\n中身を短くまとめ、ユーザーにとってどこが大事かを一言添え、最後にアドレスを書いてください。"
                      "ページに書いていないことは足しません。\n")
        return (f"\n# The news to tell (search words \"{chosen['word']}\")\n{head}\n"
                + (f"\n## The page (excerpt)\n{page}\n" if page else "")
                + "\nSum it up briefly, say in a word why it matters to the user, and end with the address. "
                  "Add nothing the page does not say.\n")

    def deliver(self, chat: str | None, text: str, kind: str, topic: str, lang: str, now: float) -> dict:
        """Gives the message to an open page that shows ``chat``; else adds it to the saved chat (a new one when
        there is none) and notifies. ``{"chat", "shown"}``."""
        message = {"role": "assistant", "content": text, "model": self.model,
                   "cadenza": {"agent": AGENT[lang], "trigger": kind, "topic": topic}}
        with self.lock:
            self.spoken.append((now, topic or text[:60]))
            self.spoken = self.spoken[-50:]
            targets = [q for q, shows in self.pages if shows.get("chat") == chat] if self.page_open() else []
            self.context.unanswered += 1
        if targets:
            for q in targets:
                q.put({"chat": chat, "message": message})
        # Saved here too, also when a page shows it: a page closed right after the message reached it lost it on
        # the E5 (2026-12-11). The page saves the same conversation again with the message in it.
        if self.chats is not None and (chat or not targets):
            record = self.chats.get(chat) if chat else None
            if record is None:
                chat = new_chat_id(self.local_time(now))
                record = {"title": AGENT[lang], "model": self.model, "mode": self.mode, "messages": []}
            record["messages"] = list(record.get("messages") or []) + [message]
            try:
                self.chats.put(chat, {k: record.get(k) for k in ("title", "model", "mode", "messages")})
            except (OSError, ValueError) as e:
                self.log(f"cadenza: the message could not be saved: {e}")
            with self.lock:
                if self.context.chat is None:
                    self.context.chat = chat
        if targets:
            return {"chat": chat, "shown": True}
        url = self.page_url + (f"#c={chat}" if chat else "")
        try:
            self.notify(AGENT[lang], text, url)
        except Exception as e:  # noqa: BLE001 - a notification never stops Aria
            self.log(f"cadenza: notification failed: {e}")
        return {"chat": chat, "shown": False}

    # -- the loop -----------------------------------------------------------------------------------
    def start(self) -> "Cadenza":
        self._thread = threading.Thread(target=self._run, name="cadenza", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.wait(TICK):
            try:
                self.check_news(self.clock())
            except Exception as e:  # noqa: BLE001
                self.log(f"cadenza news: {e!r}")
            try:
                self.step()
            except Exception as e:  # noqa: BLE001 - Aria never takes the chat down
                self.log(f"cadenza: {e!r}")

    def status(self) -> dict:
        with self.lock:
            return {"settings": self.settings.public(), "levels": list(LEVELS), "page_open": bool(self.pages),
                    "unanswered": self.context.unanswered, "last": self.last,
                    "news_waiting": len(self.news_state()["pending"]), "limits": {
                        "news_words": MAX_WORDS, "news_every": list(NEWS_EVERY), "goals": MAX_GOALS},
                    "agent": AGENT, "memory_file": self.memory_path() or ""}


def clean_goals(goals: list) -> list[dict]:
    """Goals as kept: ``{"id", "text", "done", "added", "by"}``, empty texts left out."""
    out = []
    for g in goals:
        if isinstance(g, str):
            g = {"text": g}
        if not isinstance(g, dict):
            continue
        text = " ".join(str(g.get("text") or "").split())[:200]
        if not text:
            continue
        gid = re.sub(r"[^0-9a-zA-Z]", "", str(g.get("id") or ""))[:16] or os.urandom(4).hex()
        out.append({"id": gid, "text": text, "done": bool(g.get("done")),
                    "added": str(g.get("added") or "")[:10], "by": "aria" if g.get("by") == "aria" else "user"})
    return out


def read_log(home: str | None, n: int = LOG_SHOWN) -> list[dict]:
    """The last ``n`` entries of Aria's log, newest first."""
    if not home:
        return []
    try:
        with open(os.path.join(folder_of(home), "log.jsonl"), "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 400_000))
            lines = f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []
    out = []
    for line in reversed(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            continue
        if isinstance(entry, dict):
            out.append(entry)
        if len(out) >= n:
            break
    return out


def new_chat_id(when: datetime.datetime) -> str:
    return f"{when:%Y%m%d-%H%M%S}-{os.urandom(4).hex()}"


def handle(cadenza: Cadenza | None, method: str, path: str, body: bytes | None,
           client: str) -> tuple[int, dict] | None:
    """The answer to a request under ``PREFIX`` (but ``EVENTS``, see ``stream``) as (status, JSON), or None for
    another path. ``GET`` the settings and state, ``PUT`` settings, ``POST /context`` the page's state,
    ``GET``/``PUT /memory`` Aria's memory (``{"text"}``), ``GET``/``PUT /goals`` (``{"goals": [...]}``), ``GET
    /log`` the newest log entries (``{"entries"}``)."""
    if path != PREFIX and not path.startswith(PREFIX + "/"):
        return None
    if cadenza is None:
        return 404, {"error": {"message": "Cadenza is not on here"}}
    if client not in LOCAL:
        return 403, {"error": {"message": "Cadenza is used only from this PC"}}
    rest = path[len(PREFIX):].strip("/")
    try:
        data = json.loads((body or b"{}").decode("utf-8")) if method in ("PUT", "POST") else {}
    except (ValueError, UnicodeDecodeError) as e:
        return 400, {"error": {"message": f"not JSON: {e}"}}
    if not isinstance(data, dict):
        return 400, {"error": {"message": "a JSON object is wanted"}}
    try:
        if rest == "" and method == "GET":
            return 200, cadenza.status()
        if rest == "" and method == "PUT":
            if not cadenza.home:
                return 500, {"error": {"message": "no home folder"}}
            s = update_settings(cadenza.settings, data)
            save_settings(cadenza.home, s)
            return 200, cadenza.status()
        if rest == "context" and method == "POST":
            cadenza.report(data)
            return 200, {"ok": True}
        if rest == "memory" and method == "GET":
            return 200, {"text": cadenza.memory(), "file": cadenza.memory_path() or ""}
        if rest == "memory" and method == "PUT":
            cadenza.set_memory(str(data.get("text") or ""))
            return 200, {"text": cadenza.memory()}
        if rest == "goals" and method == "GET":
            return 200, {"goals": cadenza.goals()}
        if rest == "goals" and method == "PUT":
            return 200, {"goals": cadenza.set_goals(data.get("goals"))}
        if rest.split("?")[0] == "log" and method == "GET":
            return 200, {"entries": read_log(cadenza.home)}
    except ValueError as e:
        return 400, {"error": {"message": str(e)}}
    except OSError as e:
        return 500, {"error": {"message": str(e)}}
    return 404, {"error": {"message": "no such Cadenza request"}}


def is_events(path: str) -> bool:
    return path.split("?")[0] == EVENTS


def stream(cadenza: Cadenza | None, query: str, write: Callable[[bytes], None], client: str,
           keepalive: float = 15.0) -> None:
    """Server-sent events for an open page (``?chat=<id>``): each message Aria says in that chat, as ``data:
    {"chat", "message"}``. Returns when the page goes away (``write`` raises OSError)."""
    if cadenza is None or client not in LOCAL:
        return
    import urllib.parse
    chat = (urllib.parse.parse_qs(query).get("chat") or [""])[0] or None
    q = cadenza.subscribe({"chat": chat})
    try:
        write(b": cadenza\n\n")
        while True:
            try:
                event = q.get(timeout=keepalive)
            except queue.Empty:
                write(b": keepalive\n\n")
                continue
            write(b"data: " + json.dumps(event, ensure_ascii=False).encode("utf-8") + b"\n\n")
    except OSError:
        pass
    finally:
        cadenza.unsubscribe(q)


# -- the chat pages' part ---------------------------------------------------------------------------------
STYLE = r"""
.cadbtn { font-size: 12px; padding: 4px 10px; }
.cadbtn.on { color: var(--ink); border-color: var(--gold); background: var(--soft); }
#cadSettings { position: fixed; top: 56px; right: 16px; z-index: 20; width: min(420px, calc(100vw - 32px));
  max-height: calc(100vh - 80px); overflow-y: auto; background: var(--chrome); border: 1px solid var(--line);
  border-radius: 10px; padding: 12px; font-size: 13px; }
#cadSettings[hidden] { display: none; }
#cadSettings label { display: block; margin: 8px 0 4px; color: var(--muted); }
#cadSettings select, #cadSettings input, #cadSettings textarea { width: 100%; box-sizing: border-box;
  background: var(--surface); color: var(--ink); border: 1px solid var(--line); border-radius: 6px; padding: 6px; font: inherit; }
#cadSettings textarea { min-height: 120px; resize: vertical; }
#cadSettings .two { display: flex; gap: 8px; }
#cadSettings .row { display: flex; gap: 8px; justify-content: flex-end; align-items: center; margin-top: 10px; }
#cadSettings .note { color: var(--muted); font-size: 12px; margin-top: 8px; }
.cadtag { font-size: 12px; color: var(--gold); margin-bottom: 4px; }
#cadSettings .tabs { display: flex; gap: 6px; margin: 8px 0 4px; }
#cadSettings .tabs button { font-size: 12px; padding: 3px 10px; }
#cadSettings .tabs button.on { border-color: var(--gold); color: var(--ink); background: var(--soft); }
#cadSettings .goal { display: flex; gap: 6px; align-items: center; padding: 4px 0; border-bottom: 1px solid var(--line); }
#cadSettings .goal input[type=checkbox] { width: auto; }
#cadSettings .goal span { flex: 1; }
#cadSettings .goal.done span { color: var(--muted); text-decoration: line-through; }
#cadSettings .goal button { font-size: 11px; padding: 1px 6px; }
#cadSettings .entry { padding: 5px 0; border-bottom: 1px solid var(--line); font-size: 12px; }
#cadSettings .entry .when { color: var(--muted); }
#cadSettings .entry.spoke .what { color: var(--gold); }
#cadSettings .entry .detail { color: var(--muted); white-space: pre-wrap; }
"""

SCRIPT = r"""
const Cadenza = (() => {
  const API = "/gpuensemble/cadenza";
  const JA = (navigator.language || "ja").toLowerCase().startsWith("ja");
  const T = JA ? {
    name: "カデンツァ", agent: "アリア", levels: {off: "オフ", low: "控えめ", normal: "普通", high: "多め"},
    title: "カデンツァ: アリアが自分から話しかけます。押すたびに オフ → 控えめ → 普通 → 多め。",
    gear: "カデンツァの設定", times: "話しかけてよい時刻（例 08:00, 21:00）", quiet: "話さない時間帯",
    tabs: ["設定", "目標", "記録"], news: "新着を調べる検索ワード（1 行に 1 つ、8 つまで）", every: "調べる間隔（分）",
    goalAdd: "追加", goalPlaceholder: "アリアに追いかけてほしい用事", goalNone: "目標はまだありません。",
    goalNote: "アリアは目標を見て、続きを聞いたり役に立つ話をしたりします。会話でやりたいと言った用事は、アリアが自分で足すこともあります（🤖）。",
    remove: "消す", logNone: "まだ記録はありません。",
    kinds: {time: "時刻", quiet: "沈黙", news: "新着"}, newsWaiting: n => `知らせ待ちの新着 ${n} 件`,
    why: {"the model chose not to speak": "話す価値がないと判断", "said already": "最近話した話題と同じ",
          "the user came back first": "先にユーザーが戻った", "empty message": "空のメッセージ", "off": "オフ",
          "quiet hours": "話さない時間帯", "an answer is being generated": "答えを作っている途中",
          "the user is typing": "入力中", "hourly cap": "1 時間の上限", "the team is at work": "チームが作業中"},
    memory: "アリアが覚えていること（自由に直せます）", save: "保存", close: "閉じる", saved: "保存しました",
    last: "最後の判断: ", spoke: "話しました", silent: "話しませんでした",
    note: "会話が止まったとき、決めた時刻、検索ワードの新着があったときに、アリアが話す価値があるかを自分で判断して話しかけます。"
          + "このページを閉じていても、話したことは会話に保存され、Windows の通知で知らせます。"
          + "カードがほかの仕事中や入力中は話しません。",
    tag: (a, k) => `💡 ${a}` + (k === "time" ? "（時刻）" : k === "news" ? "（新着）" : "（自分から）"),
  } : {
    name: "Cadenza", agent: "Aria", levels: {off: "off", low: "low", normal: "normal", high: "high"},
    title: "Cadenza: Aria speaks to you on her own. Each press: off, low, normal, high.",
    gear: "Cadenza settings", times: "Times she may speak (e.g. 08:00, 21:00)", quiet: "Quiet hours",
    tabs: ["Settings", "Goals", "Log"], news: "Search words to watch for news (one per line, up to 8)",
    every: "Search every (minutes)", goalAdd: "Add", goalPlaceholder: "An errand for Aria to follow",
    goalNone: "No goals yet.",
    goalNote: "Aria looks at the goals and follows up or brings what helps. Errands you mention in the chat she may add herself (🤖).",
    remove: "Remove", logNone: "Nothing logged yet.",
    kinds: {time: "time", quiet: "quiet", news: "news"}, newsWaiting: n => `${n} news waiting`, why: {},
    memory: "What Aria remembers (edit freely)", save: "Save", close: "Close", saved: "Saved",
    last: "Last decision: ", spoke: "spoke", silent: "kept quiet",
    note: "When the chat goes quiet, at the times you set or when your search words bring news, Aria decides whether it is worth speaking and does. "
          + "With this page closed, what she says is saved to the chat and a Windows notification tells you. "
          + "She keeps quiet while the cards are busy or you are typing.",
    tag: (a, k) => `💡 ${a}` + (k === "time" ? " (scheduled)" : k === "news" ? " (news)" : " (on her own)"),
  };
  const ORDER = ["off", "low", "normal", "high"];
  const esc = s => String(s).replace(/[&<>"']/g, c => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"}[c]));
  let hooks = null, settings = null, source = null, sourceChat = undefined, btn = null, usable = true;

  async function call(path, method, body) {
    const r = await fetch(API + path, Object.assign({method: method || "GET", cache: "no-store"},
      body ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {}));
    const j = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error((j.error || {}).message || String(r.status));
    return j;
  }
  function draw() {
    if (!btn || !settings) return;
    const level = settings.level || "off";
    btn.textContent = `${T.name}: ${T.levels[level] || level}`;
    btn.classList.toggle("on", level !== "off");
  }
  function report() {
    if (!usable || !hooks) return;
    const s = hooks.state();
    const input = document.getElementById("input");
    call("/context", "POST", {chat: s.chat, typing: !!(input && input.value.trim()) || s.busy,
      messages: (s.messages || []).slice(-12).map(m => ({role: m.role, content: m.content, cadenza: !!m.cadenza}))})
      .catch(() => {});
  }
  function listen() {
    if (!usable || !hooks) return;
    const chat = hooks.state().chat || "";
    if (source && sourceChat === chat) return;
    if (source) source.close();
    sourceChat = chat;
    source = new EventSource(`${API}/events?chat=${encodeURIComponent(chat)}`);
    source.onmessage = e => {
      let ev = null;
      try { ev = JSON.parse(e.data); } catch (err) { return; }
      if (ev && ev.message && (ev.chat || "") === (hooks.state().chat || "")) { hooks.receive(ev.message); report(); }
    };
  }
  // the label above one of Aria's messages
  function mark(bot, m) {
    if (!m || !m.cadenza) return;
    const tag = document.createElement("div");
    tag.className = "cadtag";
    tag.textContent = T.tag(m.cadenza.agent || T.agent, m.cadenza.trigger);
    bot.prepend(tag);
  }
  async function loadPanel(panel) {
    try {
      const [s, mem] = await Promise.all([call(""), call("/memory")]);
      settings = s.settings; draw();
      panel.querySelector("[name=times]").value = (settings.times || []).join(", ");
      panel.querySelector("[name=qf]").value = settings.quiet_from;
      panel.querySelector("[name=qt]").value = settings.quiet_to;
      panel.querySelector("[name=news]").value = (settings.news || []).join("\n");
      panel.querySelector("[name=every]").value = settings.news_every || 60;
      panel.querySelector("[name=memory]").value = mem.text || "";
      const l = s.last || {};
      panel.querySelector(".last").textContent = (l.at ? `${T.last}${l.at} · ${l.spoke ? T.spoke : T.silent}`
        + (l.topic ? ` · ${l.topic}` : "") + (l.why ? ` · ${l.why}` : "") : "")
        + (s.news_waiting ? ` · ${T.newsWaiting(s.news_waiting)}` : "");
    } catch (e) { panel.querySelector(".state").textContent = String(e.message || e); }
  }
  let goals = [];
  function drawGoals(panel) {
    const box = panel.querySelector(".goals");
    box.innerHTML = goals.length ? "" : `<div class="note">${T.goalNone}</div>`;
    goals.forEach((g, i) => {
      const row = document.createElement("div");
      row.className = "goal" + (g.done ? " done" : "");
      row.innerHTML = `<input type="checkbox"${g.done ? " checked" : ""}><span>${g.by === "aria" ? "🤖 " : ""}${esc(g.text)}</span>`
        + `<button type="button" class="ghost">${T.remove}</button>`;
      row.querySelector("input").onchange = e => { goals[i].done = e.target.checked; saveGoals(panel); };
      row.querySelector("button").onclick = () => { goals.splice(i, 1); saveGoals(panel); };
      box.appendChild(row);
    });
  }
  async function loadGoals(panel) {
    try { goals = (await call("/goals")).goals || []; drawGoals(panel); }
    catch (e) { panel.querySelector(".gstate").textContent = String(e.message || e); }
  }
  async function saveGoals(panel) {
    try { goals = (await call("/goals", "PUT", {goals})).goals || []; drawGoals(panel); }
    catch (e) { panel.querySelector(".gstate").textContent = String(e.message || e); }
  }
  async function loadLog(panel) {
    const box = panel.querySelector(".log");
    try {
      const entries = (await call("/log")).entries || [];
      box.innerHTML = entries.length ? "" : `<div class="note">${T.logNone}</div>`;
      for (const l of entries) {
        const row = document.createElement("div");
        row.className = "entry" + (l.spoke ? " spoke" : "");
        const kind = T.kinds[l.trigger] || l.trigger || "";
        const detail = [l.word ? `🔎 ${l.word}` : "", (l.items || []).length ? (l.items || []).join(" / ") : "",
          l.url || "", l.goal ? `+ ${l.goal}` : "", l.remember ? `📝 ${l.remember}` : "",
          l.spoke ? (l.text || "") : (T.why[l.why] || l.why || "")]
          .filter(Boolean).join("\n");
        row.innerHTML = `<span class="when">${esc(String(l.at || "").replace("T", " "))} · ${esc(kind)}</span> `
          + `<span class="what">${l.spoke ? T.spoke : T.silent}${l.topic ? " · " + esc(l.topic) : ""}</span>`
          + (detail ? `<div class="detail">${esc(detail)}</div>` : "");
        box.appendChild(row);
      }
    } catch (e) { box.textContent = String(e.message || e); }
  }
  function showTab(panel, n) {
    panel.querySelectorAll(".tabs button").forEach((b, i) => b.classList.toggle("on", i === n));
    panel.querySelectorAll(".tab").forEach((t, i) => { t.hidden = i !== n; });
    if (n === 0) loadPanel(panel);
    if (n === 1) loadGoals(panel);
    if (n === 2) loadLog(panel);
  }
  function init(h) {
    hooks = h;
    const head = document.querySelector("header .headrow") || document.querySelector("header");
    const before = document.getElementById("clear");
    btn = document.createElement("button");
    btn.type = "button";
    btn.className = "ghost cadbtn";
    btn.title = T.title;
    const gear = document.createElement("button");
    gear.type = "button";
    gear.className = "ghost webgear";
    gear.textContent = "♪";
    gear.title = T.gear;
    const panel = document.createElement("div");
    panel.id = "cadSettings";
    panel.hidden = true;
    panel.innerHTML = `<b>${T.gear}</b><div class="tabs">`
      + T.tabs.map(t => `<button type="button" class="ghost">${t}</button>`).join("") + `</div>`
      + `<div class="tab"><label>${T.times}</label><input name="times">`
      + `<label>${T.quiet}</label><div class="two"><input name="qf" type="time"><input name="qt" type="time"></div>`
      + `<label>${T.news}</label><textarea name="news" style="min-height:60px"></textarea>`
      + `<label>${T.every}</label><input name="every" type="number" min="15" max="1440" step="5">`
      + `<label>${T.memory}</label><textarea name="memory"></textarea><div class="note last"></div>`
      + `<div class="row"><span class="state note"></span><button type="button" name="save">${T.save}</button></div>`
      + `<div class="note">${T.note}</div></div>`
      + `<div class="tab" hidden><div class="goals"></div><div class="two" style="margin-top:8px">`
      + `<input name="goal" placeholder="${T.goalPlaceholder}"><button type="button" name="addgoal" style="width:auto">${T.goalAdd}</button></div>`
      + `<div class="note gstate"></div><div class="note">${T.goalNote}</div></div>`
      + `<div class="tab" hidden><div class="log"></div></div>`
      + `<div class="row"><button type="button" class="ghost" name="close">${T.close}</button></div>`;
    document.body.appendChild(panel);
    panel.querySelectorAll(".tabs button").forEach((b, i) => { b.onclick = () => showTab(panel, i); });
    gear.onclick = () => { panel.hidden = !panel.hidden; if (!panel.hidden) showTab(panel, 0); };
    panel.querySelector("[name=close]").onclick = () => { panel.hidden = true; };
    const goalInput = panel.querySelector("[name=goal]");
    const addGoal = () => {
      const text = goalInput.value.trim();
      if (!text) return;
      goals.push({text, done: false, by: "user", added: new Date().toISOString().slice(0, 10)});
      goalInput.value = "";
      saveGoals(panel);
    };
    panel.querySelector("[name=addgoal]").onclick = addGoal;
    goalInput.addEventListener("keydown", e => { if (e.key === "Enter" && !e.isComposing) addGoal(); });
    panel.querySelector("[name=save]").onclick = async () => {
      const state = panel.querySelector(".state");
      try {
        const s = await call("", "PUT", {times: panel.querySelector("[name=times]").value,
          quiet_from: panel.querySelector("[name=qf]").value, quiet_to: panel.querySelector("[name=qt]").value,
          news: panel.querySelector("[name=news]").value.split("\n"),
          news_every: Number(panel.querySelector("[name=every]").value || 60)});
        settings = s.settings; draw();
        await call("/memory", "PUT", {text: panel.querySelector("[name=memory]").value});
        state.textContent = T.saved;
      } catch (e) { state.textContent = String(e.message || e); }
    };
    btn.onclick = async () => {
      const next = ORDER[(ORDER.indexOf((settings || {}).level || "off") + 1) % ORDER.length];
      try { settings = (await call("", "PUT", {level: next})).settings; draw(); } catch (e) { btn.title = String(e.message || e); }
    };
    head.insertBefore(gear, before && before.parentNode === head ? before : null);
    head.insertBefore(btn, gear);
    call("").then(s => { settings = s.settings; draw(); listen(); report(); })
      .catch(() => { usable = false; btn.hidden = true; gear.hidden = true; });
    setInterval(() => { listen(); report(); }, 3000);
    const input = document.getElementById("input");
    if (input) input.addEventListener("input", () => { if (input.value.length <= 1) report(); });
  }
  return {init, mark, report};
})();
"""


def into(page: str) -> str:
    """``page`` (one of the chat pages) with Cadenza's part: its style and its script before the page's own."""
    page = page.replace("</style>", STYLE + "</style>", 1)
    page = page.replace("<script>\n", "<script>\n" + SCRIPT + "\n", 1)
    return page
