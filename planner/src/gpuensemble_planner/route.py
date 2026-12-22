"""Each chat turn to this PC's model or to a stronger one, by how hard the turn is (prototype).

The idea comes from Fireworks Nexus (checked 2026-12-21): a router in front of a coding agent scores every new
turn, sends routine turns to a cheap model and only the hard ones to an expensive one. Nexus does the scoring on
Fireworks' servers, its cheap side is Fireworks' cloud and its strong side Claude or GPT. Here everything stays
on the user's own PCs (2026-12-21: no cloud AI): the small side is a fast model GPUEnsemble runs on this
PC, the judge is that same model, and the strong side is a larger model on this or another GPUEnsemble PC
(the E5's gpt-oss-120b, a 4090 PC over Tailscale). ``local_only`` refuses a strong side on a public address,
and no API key or auth header is passed to either side.

``Router`` decides; ``Front`` is the HTTP proxy that clients talk to instead of the API. It takes both dialects:

* ``POST /v1/chat/completions`` (OpenAI style: GPUEnsemble's chat page, most tools), and
* ``POST /v1/messages`` (Anthropic style: Claude Code with ``ANTHROPIC_BASE_URL``). llama-server answers this one
  itself since llama.cpp PR 17570, so the request goes to either side unchanged.

How a turn is judged:

1. A turn whose newest user message carries only tool results continues the task the agent is on: it goes where
   that conversation's last real turn went (the same side keeps its prompt cache warm, as Nexus does).
2. A request naming one of ``easy_models`` goes local.
3. Otherwise the local model rates the newest user text from 1 (trivial) to 5 (expert) with thinking off, in a
   few tokens; if that fails, a word-and-length heuristic gives the score. ``score <= threshold`` goes local.

If the local model cannot be reached, the turn goes to the strong side. Every decision is appended to a JSON
Lines log and counted at ``GET /gpuensemble/route/stats``.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import threading
import time
import urllib.parse
from collections import OrderedDict
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Callable

from . import gate, thinking

OPENAI_PATHS = ("/v1/chat/completions", "/chat/completions")
ANTHROPIC_PATHS = ("/v1/messages",)
STATS_PATH = "/gpuensemble/route/stats"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "transfer-encoding", "upgrade", "content-length", "host"}
PASS_HEADERS = ("anthropic-version", "anthropic-beta", "accept")
DEFAULT_THRESHOLD = 2
DEFAULT_EASY_MODELS: tuple[str, ...] = ()
JUDGE_CHARS = 4000  # the judge sees the head and tail of a long turn, not all of it
STICKY_KEEP = 2000  # conversations remembered for tool-result turns

JUDGE_SYSTEM = (
    "You decide who answers a request. A small model (about 4-20B parameters, fast) answers easy ones; "
    "a large model answers hard ones. Rate the request's difficulty:\n"
    "1 = greeting, chit-chat, a well-known fact, a simple translation or rewrite\n"
    "2 = simple question or small edit: one step of reasoning, short code a beginner writes\n"
    "3 = several steps: a word problem, explaining code, a medium function, careful writing\n"
    "4 = hard: multi-step math or logic, tricky code or debugging, design across several parts\n"
    "5 = expert: competition math, proofs, large or subtle programs, deep domain knowledge\n"
    "Do not answer the request. Reply with one digit only."
)

HARD_WORDS = re.compile(
    r"prove|proof|証明|最適|optimi[sz]|algorithm|アルゴリズム|計算量|complexity|設計|architecture|refactor|リファクタ"
    r"|debug|デバッグ|バグ|race condition|deadlock|並行|concurren|integral|積分|微分|derivative|確率|probability"
    r"|何通り|combinator|組み合わせ|最小値|最大値|minimum|maximum|theorem|定理|recursion|再帰|dynamic programming"
    r"|動的計画|regex|正規表現|why does|なぜ.{0,20}(のか|ですか)|step by step|段階的",
    re.IGNORECASE)
EASY_WORDS = re.compile(
    r"^(hi|hello|hey|thanks|thank you|ok)\b|こんにちは|こんばんは|おはよう|ありがとう|^はい|^了解|翻訳して|translate",
    re.IGNORECASE)
CODE = re.compile(r"```|\bdef |\bclass |\bfunction\b|#include|=>|\breturn\b|;\s*$", re.MULTILINE)


def heuristic_score(text: str) -> int:
    """1-5 from the text alone: length, code, and words that mark hard or easy requests."""
    text = text.strip()
    if not text:
        return 1
    score = 2
    if EASY_WORDS.search(text) and len(text) < 80:
        score = 1
    if len(text) > 600:
        score += 1
    if len(text) > 3000:
        score += 1
    if CODE.search(text):
        score += 1
    if len(HARD_WORDS.findall(text)) >= 1:
        score += 1
    return max(1, min(5, score))


def text_of(content) -> str:
    """The plain text of a message's content in either dialect (a string, or a list of parts / blocks)."""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    out = []
    for part in content:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") in ("text", "input_text"):
            out.append(str(part.get("text") or ""))
    return "\n".join(out)


def only_tool_results(content) -> bool:
    """An Anthropic user message that carries nothing but tool results (the agent loop going on)."""
    return (isinstance(content, list) and bool(content)
            and all(isinstance(b, dict) and b.get("type") == "tool_result" for b in content))


@dataclass
class Turn:
    text: str  # the newest user text ("" for a tool-result turn)
    follow_up: bool  # the newest message is a tool result: the agent is still on the same task
    key: str  # the conversation, from its system prompt and first user message


def turn_of(body: dict, anthropic: bool) -> Turn:
    messages = body.get("messages") if isinstance(body.get("messages"), list) else []
    system = text_of(body.get("system")) if anthropic else ""
    first = ""
    for m in messages:
        if not isinstance(m, dict):
            continue
        if m.get("role") == "system" and not system:
            system = text_of(m.get("content"))
        if m.get("role") == "user" and not first:
            first = text_of(m.get("content"))
    key = hashlib.sha1((system[:2000] + "\x00" + first[:2000]).encode("utf-8", "replace")).hexdigest()[:16]
    last = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") != "system"), None)
    if last is None:
        return Turn("", False, key)
    if last.get("role") == "tool" or (last.get("role") == "user" and only_tool_results(last.get("content"))):
        return Turn("", True, key)
    if last.get("role") != "user":
        return Turn("", False, key)
    return Turn(text_of(last.get("content")), False, key)


def clip(text: str, limit: int = JUDGE_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n[...]\n" + text[-half:]


def parse_score(reply: str) -> int | None:
    m = re.search(r"[1-5]", reply or "")
    return int(m.group(0)) if m else None


@dataclass
class Backend:
    """One side: the base URL of a llama-server (``http://127.0.0.1:8080``) and the model name to send."""

    name: str
    base: str
    model: str | None = None
    think: str | None = None  # "off", "low", "medium", "high": set on requests that do not choose for themselves

    def apply(self, body: dict) -> dict:
        """``body`` with this side's model name and thinking setting."""
        if self.model:
            body["model"] = self.model
        if self.think and "chat_template_kwargs" not in body:
            body["chat_template_kwargs"] = ({"enable_thinking": False} if self.think == "off"
                                            else {"reasoning_effort": self.think})
        return body

    def split(self) -> tuple[str, str, int, str]:
        u = urllib.parse.urlsplit(self.base if "://" in self.base else "http://" + self.base)
        port = u.port or (443 if u.scheme == "https" else 80)
        return u.scheme, u.hostname or "127.0.0.1", port, u.path.rstrip("/")

    def connection(self, timeout: float) -> http.client.HTTPConnection:
        scheme, host, port, _ = self.split()
        cls = http.client.HTTPSConnection if scheme == "https" else http.client.HTTPConnection
        return cls(host, port, timeout=timeout)

    def path(self, path: str) -> str:
        prefix = self.split()[3]
        if prefix.endswith("/v1") and path.startswith("/v1/"):
            path = path[3:]
        return prefix + path


def ask_judge(local: Backend, text: str, timeout: float = 60) -> int | None:
    """The local model's 1-5 rating of ``text``, or None when it cannot be had."""
    body = {"messages": [{"role": "system", "content": JUDGE_SYSTEM},
                         {"role": "user", "content": "Request:\n<<<\n" + clip(text) + "\n>>>\nDigit:"}],
            "max_tokens": 4, "temperature": 0, "stream": False, **thinking.OFF}
    if local.model:
        body["model"] = local.model

    def call(b: dict) -> dict:
        conn = local.connection(timeout)
        try:
            conn.request("POST", local.path("/v1/chat/completions"), json.dumps(b).encode("utf-8"),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            if r.status != 200:
                raise _Refused(r.status, raw.decode("utf-8", "replace"))
            return json.loads(raw.decode("utf-8"))
        finally:
            conn.close()

    try:
        out = thinking.send(local.base, body, call, lambda e: isinstance(e, _Refused) and thinking.refused(e.status, e.text))
        msg = out["choices"][0]["message"]
        return parse_score(str(msg.get("content") or "")) or parse_score(str(msg.get("reasoning_content") or ""))
    except Exception:  # noqa: BLE001 - the heuristic takes over
        return None


class _Refused(RuntimeError):
    def __init__(self, status: int, text: str) -> None:
        super().__init__(f"HTTP {status}: {text[:200]}")
        self.status, self.text = status, text


@dataclass
class Decision:
    side: str  # "small" or "large"
    score: int | None
    reason: str  # judge, heuristic, follow-up, easy-model, empty, forced


@dataclass
class Router:
    local: Backend
    strong: Backend
    threshold: int = DEFAULT_THRESHOLD
    easy_models: tuple[str, ...] = DEFAULT_EASY_MODELS
    judge: str = "model"  # "model" (the local model rates, heuristic if it fails) or "heuristic"
    ask: Callable[[Backend, str], int | None] = ask_judge
    sticky: "OrderedDict[str, str]" = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def remember(self, key: str, side: str) -> None:
        with self.lock:
            self.sticky[key] = side
            self.sticky.move_to_end(key)
            while len(self.sticky) > STICKY_KEEP:
                self.sticky.popitem(last=False)

    def decide(self, body: dict, anthropic: bool) -> Decision:
        turn = turn_of(body, anthropic)
        model = str(body.get("model") or "").lower()
        if turn.follow_up:
            with self.lock:
                side = self.sticky.get(turn.key)
            if side:
                return Decision(side, None, "follow-up")
        if model and any(w in model for w in self.easy_models):
            return Decision("small", None, "easy-model")
        if not turn.text.strip():
            return Decision("small", 1, "empty")
        score, reason = None, "heuristic"
        if self.judge == "model":
            score = self.ask(self.local, turn.text)
            reason = "judge"
        if score is None:
            score, reason = heuristic_score(turn.text), "heuristic"
        side = "small" if score <= self.threshold else "large"
        self.remember(turn.key, side)
        return Decision(side, score, reason)


class Stats:
    def __init__(self, log_path: str | None) -> None:
        self.log_path = log_path
        self.counts: dict[str, int] = {}
        self.lock = threading.Lock()

    def add(self, d: Decision, path: str, chars: int, fallback: bool, seconds: float) -> None:
        rec = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "path": path, "side": d.side, "score": d.score,
               "reason": d.reason, "chars": chars, "fallback": fallback, "judge_s": round(seconds, 3)}
        with self.lock:
            for k in (d.side, "reason:" + d.reason) + (("fallback",) if fallback else ()):
                self.counts[k] = self.counts.get(k, 0) + 1
            if self.log_path:
                try:
                    with open(self.log_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                except OSError:
                    pass

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.counts)


class Front(gate.ExclusiveHTTPServer):
    daemon_threads = True

    def __init__(self, listen: tuple[str, int], router: Router, stats: Stats, timeout: float = 1800) -> None:
        super().__init__(listen, _Handler)
        self.router, self.stats, self.timeout_s = router, stats, timeout

    def start(self) -> "Front":
        threading.Thread(target=self.serve_forever, daemon=True).start()
        return self


class _Handler(BaseHTTPRequestHandler):
    server: Front
    protocol_version = "HTTP/1.0"  # the answer ends when the connection closes: streams pass through as they come

    def log_message(self, fmt, *args):  # noqa: D401
        pass

    def _json(self, code: int, body: dict) -> None:
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] == STATS_PATH:
            r = self.server.router
            self._json(200, {"counts": self.server.stats.snapshot(), "threshold": r.threshold, "judge": r.judge,
                             "small": r.local.base, "large": r.strong.base})
            return
        self._forward(self.server.router.local, None)

    def do_POST(self) -> None:  # noqa: N802
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n > 0 else b""
        path = self.path.split("?")[0]
        anthropic = path in ANTHROPIC_PATHS
        if not anthropic and path not in OPENAI_PATHS:
            self._forward(self.server.router.local, raw)
            return
        try:
            body = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"error": {"message": "the request body is not JSON"}})
            return
        router = self.server.router
        t0 = time.monotonic()
        d = router.decide(body, anthropic)
        judged = time.monotonic() - t0
        side = router.local if d.side == "small" else router.strong
        fallback = False
        if side is router.local and not self._reachable(router.local):
            side, fallback = router.strong, True
        self.server.stats.add(d, path, len(raw), fallback, judged)
        self._forward(side, json.dumps(side.apply(body)).encode("utf-8"), route=f"{'large' if fallback else d.side};"
                      f"score={d.score};reason={d.reason}")

    @staticmethod
    def _reachable(b: Backend) -> bool:
        try:
            conn = b.connection(2)
            conn.connect()
            conn.close()
            return True
        except OSError:
            return False

    def _headers_for(self, body: bytes | None) -> dict:
        """Content type and the API dialect's own headers; never a key or an auth header (no cloud side here)."""
        h = {"Content-Type": self.headers.get("Content-Type") or "application/json"}
        for name in PASS_HEADERS:
            if self.headers.get(name):
                h[name] = self.headers[name]
        if body is not None:
            h["Content-Length"] = str(len(body))
        return h

    def _forward(self, side: Backend, body: bytes | None, route: str | None = None) -> None:
        method = "POST" if body is not None else "GET"
        try:
            conn = side.connection(self.server.timeout_s)
            conn.request(method, side.path(self.path), body, self._headers_for(body))
            r = conn.getresponse()
        except OSError as e:
            self._json(502, {"error": {"message": f"{side.name} ({side.base}) cannot be reached: {e}"}})
            return
        try:
            self.send_response(r.status, r.reason)
            for k, v in r.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            if route:
                self.send_header("X-GPUEnsemble-Route", route)
            self.send_header("Connection", "close")
            self.end_headers()
            while True:
                chunk = r.read1(65536) if hasattr(r, "read1") else r.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            conn.close()


PRIVATE_NAMES = (".local", ".lan", ".home", ".internal", ".ts.net")


def local_only(url: str, resolve: Callable[[str], list[str]] | None = None) -> str | None:
    """None when ``url`` is on this PC or the user's own network (LAN, Tailscale), else why it is refused."""
    import ipaddress
    import socket
    u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
    host = (u.hostname or "").lower()
    if not host:
        return f"{url}: no host"
    if u.scheme not in ("http", ""):
        return f"{url}: only http to a GPUEnsemble PC (a llama-server), not {u.scheme}"
    if host == "localhost" or "." not in host or host.endswith(PRIVATE_NAMES):
        return None
    if resolve is None:
        def resolve(h: str) -> list[str]:
            return sorted({i[4][0] for i in socket.getaddrinfo(h, None)})
    try:
        addrs = resolve(host)
    except OSError as e:
        return f"{url}: {host} cannot be resolved ({e})"
    tailscale = ipaddress.ip_network("100.64.0.0/10")
    for a in addrs:
        ip = ipaddress.ip_address(a.split("%")[0])
        if not (ip.is_private or ip.is_loopback or ip.is_link_local or (ip.version == 4 and ip in tailscale)):
            return f"{url}: {a} is a public address; the strong side must be one of your own PCs"
    return None
