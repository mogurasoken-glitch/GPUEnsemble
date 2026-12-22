"""Long chats: the older part is summarized into a handoff memo, and the chat goes on.

A model has a context of a fixed size (``up --ctx``), and a chat page sends the
whole conversation with every question. Past that size llama-server refuses the
request, and the chat cannot go on. So when the prompt grows past
``trigger_tokens`` (three quarters of the context), the older part of the
conversation is summarized by the model itself into a handoff memo, and the
request continues as a fresh context: the system prompt with the memo, and the
most recent turns as they were. The memo is kept on disk, under a hash of the
messages it summarizes, so the next question of the same chat reuses it instead
of summarizing again; when the chat grows past the trigger again, the memo and
the turns after it are summarized into a new one.

Ported from a proxy written for a 27B model with a 131072-token context on the
development's 4090 PC. The sizes here follow the context of the model being
run, because GPUEnsemble runs contexts from a few thousand tokens up.

``Front`` is an HTTP proxy that takes the API's place on the user's port and
passes everything on to llama-server unchanged, except ``POST
/v1/chat/completions``, which goes through ``Handoff.prepare`` first. While a
summary is written (it can take minutes on a large model), a streamed answer
starts with a note saying so, and keep-alive comments hold the connection.
The conductor's gateway (``conductor.make_gateway``) uses ``Handoff`` directly.
The proxy also serves GPUEnsemble's chat page at ``/chat`` (``enginepage``) and
the saved chats behind it (``chatstore``), and it runs even with the handoff
off (``--no-handoff``), so that the page is there.

Counting tokens asks llama-server (``/apply-template`` and ``/tokenize``), so
the count is the model's own. Whatever goes wrong here, the request goes on
unchanged: the handoff layer never stops a chat by itself.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import re
import select
import socket
import threading
import time
import urllib.parse
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable

from . import cadenza as cadenza_mod, chatstore, gate, preview, runaway, thinking, voice, web

CHAT_PATHS = ("/v1/chat/completions", "/chat/completions")
PAGE_PATHS = ("/", "/index.html")  # the page here only when the server behind has none (``root``)
CHAT_PAGE_PATHS = ("/chat", "/chat/")
HEALTH_PATH = "/gpuensemble/handoff/health"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailer",
       "transfer-encoding", "upgrade"}
KEEP_MEMOS = 300  # memo files kept on disk; the oldest go first
JAPANESE = re.compile(r"[぀-ヿ]")  # hiragana or katakana


@dataclass
class Sizes:
    """Token budgets, all derived from the context of one request (``for_context``)."""

    context: int
    trigger_tokens: int  # a prompt larger than this is handed off
    keep_recent_tokens: int  # recent turns carried over as they are (approx.)
    summary_max_tokens: int  # the memo's length
    summary_chunk_tokens: int  # history fed to one summary request
    tool_result_chars: int = 6000  # long tool outputs are cut (head + tail) for the summary

    @classmethod
    def for_context(cls, context: int) -> "Sizes":
        context = max(2048, int(context))
        summary = max(512, min(4096, context // 8))
        return cls(context=context,
                   trigger_tokens=context * 3 // 4,
                   keep_recent_tokens=context // 4,
                   summary_max_tokens=summary,
                   # instructions + the previous memo + this chunk + the new memo fit in the context
                   summary_chunk_tokens=max(512, min(70000, context - 2 * summary - 1024)))

    @property
    def min_body_bytes(self) -> int:
        # A token is at least one byte of JSON: a smaller request cannot be near the trigger.
        return self.trigger_tokens


SUMMARY_SYSTEM = {
    "ja": ("あなたは長い会話を次の会話へ引き継ぐための「引き継ぎメモ」を書く係です。"
           "メモだけを読んだ別のアシスタントが、何事もなかったように会話を続けられることが目的です。"),
    "en": ("You write a handoff memo that carries a long conversation over into the next one. "
           "Another assistant that reads only the memo must be able to go on as if nothing had happened."),
}
SUMMARY_INSTRUCTIONS = {
    "ja": """以下の会話記録（と、あれば前回までの引き継ぎメモ）を統合して、新しい引き継ぎメモを日本語で書いてください。

必ず含めるもの:
1. 会話の目的・ユーザーが最終的にやりたいこと
2. ユーザーの好み・口調・指示・禁止事項（明示されたものは原文に近い形で）
3. 確定した事実、決定事項、結論
4. 作業の現在の状態（どこまで終わり、何が未完了か、次に何をする予定だったか）
5. 後で必要になる固有名詞・数値・パス・コマンド・コード片・設定値（正確に、省略せず）
6. 登場人物や設定（創作・ロールプレイの場合）と直近の展開

書き方:
- 見出し付きの箇条書き。挨拶や前置きは不要。
- 古い話題でも今後参照されそうな情報は残し、雑談や重複は削る。
- 最大でおよそ{limit}トークン以内。""",
    "en": """Merge the conversation record below (and the previous handoff memo, if there is one) into a new handoff memo, in the language of the conversation.

It must contain:
1. The purpose of the conversation: what the user wants in the end
2. The user's preferences, tone, instructions and prohibitions (stated ones close to their own words)
3. Facts, decisions and conclusions settled so far
4. Where the work stands (what is done, what is not, what was to be done next)
5. Names, numbers, paths, commands, code and settings needed later (exactly, without shortening)
6. Characters and setting (for fiction or role play) and the latest events

How to write it:
- Bullet points under headings. No greeting or preamble.
- Keep older topics that may be referred to again; drop small talk and repetition.
- At most about {limit} tokens.""",
}
SUMMARY_PARTS = {
    "ja": ("\n\n===== 前回までの引き継ぎメモ =====\n", "\n\n===== 会話記録 ({i}/{n}) =====\n",
           "\n\n===== ここまで =====\n上記をすべて統合した新しい引き継ぎメモを書いてください。"),
    "en": ("\n\n===== Previous handoff memo =====\n", "\n\n===== Conversation record ({i}/{n}) =====\n",
           "\n\n===== End =====\nWrite the new handoff memo that merges all of the above."),
}
DIGEST_SYSTEM = {
    "ja": "あなたは長すぎる入力を、モデルが一度に読める長さにまとめる係です。",
    "en": "You shorten an input that is too long for the model to read at once.",
}
DIGEST_INSTRUCTIONS = {
    "ja": """以下はユーザーが送った（またはツールが返した）一つのメッセージですが、長すぎてそのままでは読めません。あとでこのメッセージに答えられるよう、内容を日本語でまとめ直してください（元の文書が別の言語なら、固有名詞や引用はその言語のまま）。

必ず守ること:
1. ユーザーの依頼・質問・指示の文は、原文のまま残す
2. 事実・数値・固有名詞・日付・パス・コード片・表の値は、正確に省略せず残す
3. 文書の構成（章や見出し）が分かるように、見出し付きの箇条書きで書く
4. 前置きや感想は書かない
5. 最大でおよそ{limit}トークン以内""",
    "en": """Below is one message the user sent (or a tool returned), too long for the model to read as it is. Rewrite it shorter, so that the message can still be answered, in the language of the message.

Rules:
1. Keep the user's requests, questions and instructions in their own words
2. Keep facts, numbers, names, dates, paths, code and table values exactly
3. Keep the structure (chapters, headings) as bullet points under headings
4. No preamble or comments
5. At most about {limit} tokens""",
}
DIGEST_PARTS = {
    "ja": ("\n\n===== ここまでのまとめ =====\n", "\n\n===== メッセージ ({i}/{n}) =====\n",
           "\n\n===== ここまで =====\n上記をすべて統合したまとめを書いてください。"),
    "en": ("\n\n===== Summary so far =====\n", "\n\n===== Message ({i}/{n}) =====\n",
           "\n\n===== End =====\nWrite the summary that merges all of the above."),
}
DIGEST_HEADER = {
    "ja": "（このメッセージは長すぎて一度に読めないため、約{n}トークンの原文を自動でまとめ直したものです）\n\n",
    "en": "(This message was too long to read at once: about {n} tokens of it were rewritten shorter automatically.)\n\n",
}
MEMO_HEADER = {
    "ja": ("# これまでの会話の引き継ぎメモ（自動要約）\n"
           "会話が長くなったため、以前のやり取りは下記のメモに要約されています。"
           "メモの内容は既に共有済みの前提として、自然に会話を続けてください。\n\n"),
    "en": ("# Handoff memo of the conversation so far (automatic summary)\n"
           "The conversation grew long, so the earlier exchanges are summarized in the memo below. "
           "Take its contents as already shared, and go on with the conversation naturally.\n\n"),
}
NAMES = {
    "ja": {"user": "ユーザー", "assistant": "アシスタント", "tool": "ツール結果", "call": "ツール呼び出し",
           "attached": "添付", "cut": "（{n}文字省略）", "middle": "（中略）"},
    "en": {"user": "User", "assistant": "Assistant", "tool": "Tool result", "call": "Tool call",
           "attached": "attached", "cut": "({n} characters left out)", "middle": "(middle left out)"},
}
NOTE_WORKING = {
    "ja": "> ⏳ 会話が長くなったため、これまでの内容を要約して新しい文脈へ引き継いでいます…\n\n",
    "en": "> ⏳ The conversation has grown long: summarizing it to carry it over into a fresh context…\n\n",
}
NOTE_DIGEST = {
    "ja": "> 📄 長すぎるメッセージ（約{n}トークン）を、読める長さにまとめ直して渡しました（現在 約{after}トークン）。細部が落ちていることがあります。\n\n",
    "en": "> 📄 A message too long to read (about {n} tokens) was rewritten shorter for the model (now about {after} tokens). Some details may be lost.\n\n",
}
NOTE_DONE = {
    "ja": "> 📝 文脈が約{before}トークンに達したため、それ以前の会話を要約して新しい文脈に引き継ぎました（現在 約{after}トークン）。\n\n",
    "en": "> 📝 The context reached about {before} tokens, so the earlier conversation was summarized and carried over into a fresh context (now about {after} tokens).\n\n",
}


def text_of(content, lang: str = "en") -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict):
                if "text" in part:
                    out.append(str(part["text"]))
                else:
                    out.append(f"[{NAMES[lang]['attached']}: {part.get('type', 'file')}]")
            else:
                out.append(str(part))
        return "\n".join(out)
    return str(content)


def language_of(messages: list[dict]) -> str:
    """"ja" when the user writes Japanese, else "en"."""
    for m in reversed(messages):
        if m.get("role") == "user" and JAPANESE.search(text_of(m.get("content"))):
            return "ja"
    return "en"


def short(n: int) -> str:
    return f"{n / 1000:.0f}K" if n >= 10000 else f"{n / 1000:.1f}K" if n >= 1000 else str(n)


def msg_key(m: dict) -> str:
    """A message's identity for the hash chain. Reasoning is left out on purpose: a chat page may
    drop or keep it between requests."""
    calls = []
    for c in m.get("tool_calls") or []:
        f = c.get("function") or c
        calls.append([f.get("name"), f.get("arguments")])
    return json.dumps([m.get("role"), text_of(m.get("content")), calls, m.get("tool_call_id")],
                      ensure_ascii=False, sort_keys=True)


def hash_chain(messages: list[dict]) -> list[str]:
    """chain[i] = hash of messages[0:i]."""
    chain = ["root"]
    h = hashlib.sha256(b"gpuensemble-handoff-v1")
    for m in messages:
        h.update(msg_key(m).encode("utf-8"))
        h.update(b"\x00")
        chain.append(h.copy().hexdigest())
    return chain


def cut_middle(body: str, limit: int, note: str) -> str:
    if len(body) <= limit:
        return body
    half = limit // 2
    return body[:half] + "\n…" + note + "…\n" + body[-half:]


def render_for_summary(messages: list[dict], sizes: Sizes, lang: str) -> str:
    names = NAMES[lang]
    lines = []
    limit = sizes.tool_result_chars
    for m in messages:
        role = m.get("role")
        body = text_of(m.get("content"), lang)
        if role == "tool":
            body = cut_middle(body, limit, names["cut"].format(n=len(body) - limit))
        for c in m.get("tool_calls") or []:
            f = c.get("function") or c
            args = f.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            body += f"\n[{names['call']} {f.get('name')}: {args[:2000]}]"
        lines.append(f"【{names.get(role, role)}】\n{body.strip()}")
    return "\n\n".join(lines)


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        text = text.split("</think>", 1)[1]
    return text.strip()


class Store:
    """Memos on disk, one JSON file per hash."""

    def __init__(self, folder: str, keep: int = KEEP_MEMOS) -> None:
        self.dir = Path(folder)
        self.keep = keep
        self.lock = threading.Lock()

    def get(self, key: str) -> dict | None:
        try:
            return json.loads((self.dir / (key + ".json")).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, key: str, record: dict) -> None:
        with self.lock:
            self.dir.mkdir(parents=True, exist_ok=True)
            p = self.dir / (key + ".json")
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            os.replace(tmp, p)
            files = sorted(self.dir.glob("*.json"), key=lambda f: f.stat().st_mtime)
            for old in files[:max(0, len(files) - self.keep)]:
                try:
                    old.unlink()
                except OSError:
                    pass


class BackendError(RuntimeError):
    def __init__(self, path: str, status: int, raw: bytes) -> None:
        super().__init__(f"{path}: HTTP {status}: {raw[:300]!r}")
        self.status, self.text = status, raw.decode("utf-8", "replace")


class Backend:
    """llama-server's own endpoints, for counting tokens and writing the memo."""

    def __init__(self, host: str, port: int) -> None:
        self.host, self.port = host, port
        self._context: int | None = None

    def post(self, path: str, payload: dict, timeout: float = 1800) -> dict:
        return thinking.send(f"{self.host}:{self.port}", payload, lambda body: self._post(path, body, timeout),
                             lambda e: isinstance(e, BackendError) and thinking.refused(e.status, e.text))

    def _post(self, path: str, payload: dict, timeout: float) -> dict:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.request("POST", path, json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         {"Content-Type": "application/json"})
            r = conn.getresponse()
            raw = r.read()
            if r.status >= 400:
                raise BackendError(path, r.status, raw)
            return json.loads(raw)
        finally:
            conn.close()

    def context(self, fallback: int) -> int:
        """The context of one request: llama-server's ``/props`` says it (per slot), else ``fallback``."""
        if self._context is None:
            try:
                conn = http.client.HTTPConnection(self.host, self.port, timeout=10)
                try:
                    conn.request("GET", "/props")
                    r = conn.getresponse()
                    props = json.loads(r.read()) if r.status == 200 else {}
                finally:
                    conn.close()
                n = int((props.get("default_generation_settings") or {}).get("n_ctx") or 0)
            except (OSError, ValueError, http.client.HTTPException):
                return fallback
            self._context = n if n > 0 else fallback
        return self._context

    def count(self, messages: list[dict], tools=None) -> int:
        body: dict = {"messages": messages}
        if tools:
            body["tools"] = tools
        prompt = self.post("/apply-template", body, timeout=120)["prompt"]
        return len(self.post("/tokenize", {"content": prompt}, timeout=120)["tokens"])

    def tokens(self, text: str) -> int:
        return len(self.post("/tokenize", {"content": text}, timeout=300)["tokens"])

    def write(self, system: str, user: str, max_tokens: int, temperature: float = 0.3) -> str:
        out = self.post("/v1/chat/completions", {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
            # no long thinking before the memo: Qwen's switch, and gpt-oss's effort
            **thinking.OFF,
        })
        choice = out["choices"][0]
        text = strip_thinking(choice["message"].get("content") or "")
        if choice.get("finish_reason") == "length" and "\n" in text:
            text = text.rsplit("\n", 1)[0].rstrip()  # cut off: leave out the line it stopped in
        return text


class Handoff:
    def __init__(self, backend: Backend, store: Store, context: int,
                 log: Callable[[str], None] = lambda s: None) -> None:
        self.backend, self.store, self.fallback_context, self.log = backend, store, context, log
        self.lock = threading.Lock()

    def sizes(self) -> Sizes:
        return Sizes.for_context(min(self.fallback_context, self.backend.context(self.fallback_context))
                                 if self.fallback_context else self.backend.context(8192))

    @staticmethod
    def split_system(messages: list[dict]) -> tuple[dict | None, list[dict]]:
        if messages and messages[0].get("role") == "system":
            return messages[0], messages[1:]
        return None, messages

    @staticmethod
    def build(system: dict | None, memo: str, recent: list[dict], lang: str) -> list[dict]:
        note = MEMO_HEADER[lang] + memo
        if system is not None:
            sys_msg = dict(system)
            base = text_of(system.get("content")).strip()
            sys_msg["content"] = (base + "\n\n" + note) if base else note
        else:
            sys_msg = {"role": "system", "content": note}
        return [sys_msg] + recent

    def write_clean(self, system: str, user: str, max_tokens: int) -> str:
        """A memo (``Backend.write``) that did not run into repeating itself: one that did is written again
        once, warmer, and what is left of a repetition then is cut (``runaway.collapse``). The memo goes into
        every later request's system prompt, where a repetition would be copied into the answers."""
        text = self.backend.write(system, user, max_tokens)
        clean, cut = runaway.collapse(text)
        if not cut:
            return text
        self.log(f"handoff: the memo repeated itself ({cut} run(s)); writing it again")
        again = self.backend.write(system, user, max_tokens, temperature=0.8)
        clean2, cut2 = runaway.collapse(again)
        return again if not cut2 else (clean2 if len(clean2) > len(clean) else clean)

    def summarize(self, previous: str | None, messages: list[dict], sizes: Sizes, lang: str) -> str:
        """A rolling memo over ``messages``, in chunks that each fit the context."""
        rendered = render_for_summary(messages, sizes, lang)
        ratio = self.backend.tokens(rendered) / max(1, len(rendered))
        chunk_chars = int(sizes.summary_chunk_tokens / max(ratio, 1e-6))
        chunks, cur, cur_len = [], [], 0
        for m in messages:
            r = render_for_summary([m], sizes, lang)
            if cur and cur_len + len(r) > chunk_chars:
                chunks.append(cur)
                cur, cur_len = [], 0
            cur.append(m)
            cur_len += len(r)
        if cur:
            chunks.append(cur)
        before, record, end = SUMMARY_PARTS[lang]
        memo = previous
        for i, chunk in enumerate(chunks):
            body = cut_middle(render_for_summary(chunk, sizes, lang), chunk_chars, NAMES[lang]["middle"])
            # asked for 3/4 of the room it gets: a model that overshoots still ends its memo (on the E5, a 4B
            # model asked for 512 tokens and given 512 stopped in the middle of the last heading)
            user = SUMMARY_INSTRUCTIONS[lang].format(limit=sizes.summary_max_tokens * 3 // 4)
            if memo:
                user += before + memo
            user += record.format(i=i + 1, n=len(chunks)) + body + end
            text = self.write_clean(SUMMARY_SYSTEM[lang], user, sizes.summary_max_tokens)
            if not text:
                raise RuntimeError("the model wrote an empty memo")
            memo = text
        return memo or ""

    def digest(self, text: str, sizes: Sizes, lang: str) -> str:
        """``text`` (one message) rewritten within about ``sizes.summary_max_tokens`` tokens, in chunks that
        each fit the context. Kept in the store by the text's hash: the same message is not read twice."""
        key = "doc-" + hashlib.sha256(text.encode("utf-8")).hexdigest()
        rec = self.store.get(key)
        if rec:
            return rec["summary"]
        ratio = self.backend.tokens(text) / max(1, len(text))
        chunk_chars = max(1000, int(sizes.summary_chunk_tokens / max(ratio, 1e-6)))
        chunks = [text[i:i + chunk_chars] for i in range(0, len(text), chunk_chars)]
        before, record, end = DIGEST_PARTS[lang]
        out = None
        for i, chunk in enumerate(chunks):
            user = DIGEST_INSTRUCTIONS[lang].format(limit=sizes.summary_max_tokens * 3 // 4)
            if out:
                user += before + out
            user += record.format(i=i + 1, n=len(chunks)) + chunk + end
            out = self.write_clean(DIGEST_SYSTEM[lang], user, sizes.summary_max_tokens)
            if not out:
                raise RuntimeError("the model wrote an empty summary of a long message")
        self.store.put(key, {"summary": out, "created": time.strftime("%Y-%m-%d %H:%M:%S")})
        return out or ""

    def condense(self, messages: list[dict], tools, sizes: Sizes, lang: str, n: int) -> tuple[list[dict], int, int]:
        """Rewrites the longest messages (not the system prompt) shorter until the prompt is within the trigger:
        (messages, how many were rewritten, prompt tokens after). ``n`` is the prompt's tokens now."""
        messages = [dict(m) for m in messages]
        count = 0
        sizes_of = sorted(((len(text_of(m.get("content"))), k) for k, m in enumerate(messages)
                           if m.get("role") in ("user", "tool")), reverse=True)
        for _, k in sizes_of:
            if n <= sizes.trigger_tokens:
                break
            content = messages[k].get("content")
            text = text_of(content)
            tokens = self.backend.tokens(text)
            if tokens <= sizes.summary_max_tokens * 2:
                break  # the rest are short: rewriting them would not help
            short_text = DIGEST_HEADER[lang].format(n=short(tokens)) + self.digest(text, sizes, lang)
            if isinstance(content, list):  # pictures stay; the text parts become one
                messages[k]["content"] = ([{"type": "text", "text": short_text}]
                                          + [p for p in content if not (isinstance(p, dict) and "text" in p)])
            else:
                messages[k]["content"] = short_text
            count += 1
            n = self.backend.count(messages, tools)
        return messages, count, n

    def prepare(self, payload: dict) -> tuple[dict, dict | None]:
        """The request to send instead, and what was done (None when nothing changed)."""
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            return payload, None
        sizes = self.sizes()
        tools = payload.get("tools")
        system, convo = self.split_system(messages)
        lang = language_of(convo)
        chain = hash_chain(convo)

        def is_tool(m: dict) -> bool:
            return m.get("role") == "tool" or (
                m.get("role") == "user" and text_of(m.get("content")).lstrip().startswith("<tool_response>"))

        def last_user_before(i: int) -> int | None:
            for j in range(i - 1, -1, -1):
                if convo[j].get("role") == "user" and not is_tool(convo[j]):
                    return j
            return None

        def recent_from(c: int, anchor: int | None) -> list[dict]:
            # a cut inside a tool loop keeps the user's request that started it
            return ([convo[anchor]] if anchor is not None else []) + convo[c:]

        # the newest memo of a beginning of this conversation
        start, memo, anchor = 0, None, None
        for c in range(len(convo) - 1, 0, -1):
            rec = self.store.get(chain[c])
            if rec:
                start, memo, anchor = c, rec["summary"], rec.get("anchor")
                break

        current = self.build(system, memo, recent_from(start, anchor), lang) if memo else messages
        n = self.backend.count(current, tools)
        if n <= sizes.trigger_tokens:
            if not memo:
                return payload, None
            return dict(payload, messages=current), {"handoff": "reused", "summarized_messages": start,
                                                     "prompt_tokens": n}

        with self.lock:
            sizes_of = [len(msg_key(m)) for m in convo]
            per_char = n / (sum(sizes_of[start:]) or 1)
            budget = sizes.keep_recent_tokens
            # where to cut: before a user's message, or (in a long tool loop with no new user message)
            # before an assistant turn that follows a finished tool result
            user_cuts = [i for i in range(start + 1, len(convo))
                         if convo[i].get("role") == "user" and not is_tool(convo[i])]
            mid_cuts = [i for i in range(start + 1, len(convo))
                        if convo[i].get("role") == "assistant" and is_tool(convo[i - 1])
                        and last_user_before(i) is not None]

            def fits(i: int, anc: int | None) -> bool:
                extra = sizes_of[anc] if anc is not None else 0
                return (sum(sizes_of[i:]) + extra) * per_char <= budget

            cut, cut_anchor = None, None
            for i in user_cuts:
                if fits(i, None):
                    cut = i
                    break
            if cut is None:
                for i in mid_cuts:
                    if fits(i, last_user_before(i)):
                        cut, cut_anchor = i, last_user_before(i)
                        break
            if cut is None:
                cands = [(i, None) for i in user_cuts] + [(i, last_user_before(i)) for i in mid_cuts]
                if cands:
                    cut, cut_anchor = max(cands)
            if cut is None:
                # nothing older to hand off (one long message): rewrite the long messages shorter
                t0 = time.time()
                final, count, m = self.condense(current, tools, sizes, lang, n)
                if not count:
                    return dict(payload, messages=current), {"handoff": "impossible", "reason": "no place to cut",
                                                             "prompt_tokens": n}
                info = {"handoff": "digest", "prompt_tokens_before": n, "prompt_tokens_after": m,
                        "digested_messages": count, "seconds": round(time.time() - t0, 1), "lang": lang}
                if m > sizes.context - 256:
                    info["warning"] = "still too large after the handoff"
                return dict(payload, messages=final), info
            rec = self.store.get(chain[cut])
            t0 = time.time()
            if rec:
                new_memo = rec["summary"]
            else:
                new_memo = self.summarize(memo, convo[start:cut], sizes, lang)
                self.store.put(chain[cut], {"summary": new_memo, "messages": cut, "anchor": cut_anchor,
                                            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                            "prompt_tokens_before": n})
            recent = recent_from(cut, cut_anchor)
            final = self.build(system, new_memo, recent, lang)
            m = self.backend.count(final, tools)
            if m > sizes.trigger_tokens:
                # last resort: shorten the older tool results carried over (the last two stay whole)
                lim = sizes.tool_result_chars
                recent = [dict(x) for x in recent]
                for k in [k for k, x in enumerate(recent) if is_tool(x)][:-2]:
                    body = text_of(recent[k].get("content"))
                    recent[k]["content"] = cut_middle(body, lim, NAMES[lang]["cut"].format(n=len(body) - lim))
                final = self.build(system, new_memo, recent, lang)
                m = self.backend.count(final, tools)
            digested = 0
            if m > sizes.trigger_tokens:
                # a message carried over is too long by itself (a pasted document): rewrite it shorter
                final, digested, m = self.condense(final, tools, sizes, lang, m)
            info = {"handoff": "new", "prompt_tokens_before": n, "prompt_tokens_after": m,
                    "summarized_messages": cut, "kept_messages": len(recent), "mid_loop": cut_anchor is not None,
                    "seconds": round(time.time() - t0, 1), "lang": lang,
                    **({"digested_messages": digested} if digested else {})}
            if m > sizes.context - 256:
                info["warning"] = "still too large after the handoff"
            return dict(payload, messages=final), info

    def prepare_waiting(self, payload: dict, on_wait: Callable[[], None], on_tick: Callable[[], None],
                        first_wait: float = 3.0, tick: float = 10.0) -> tuple[dict, dict | None]:
        """``prepare``, calling ``on_wait`` once if it takes longer than ``first_wait`` seconds (a memo is
        being written) and ``on_tick`` every ``tick`` seconds after that. Never raises: on an error the
        request goes on unchanged, and the error is logged."""
        done = threading.Event()
        box: dict = {}

        def work() -> None:
            try:
                box["r"] = self.prepare(payload)
            except Exception as e:  # noqa: BLE001 - the handoff layer must never stop a chat
                box["e"] = e
            done.set()

        threading.Thread(target=work, daemon=True).start()
        if not done.wait(first_wait):
            on_wait()
            while not done.wait(tick):
                on_tick()
        if "e" in box:
            self.log(f"handoff: error, the request goes on unchanged: {box['e']!r}")
            return payload, {"handoff": "error"}
        result = box["r"]
        if result[1]:
            self.log("handoff: " + json.dumps(result[1], ensure_ascii=False))
        return result


def sse(obj: dict) -> bytes:
    return b"data: " + json.dumps(obj, ensure_ascii=False).encode("utf-8") + b"\n\n"


def note_chunk(text: str, model: str | None) -> bytes:
    return sse({"id": "gpuensemble-handoff", "object": "chat.completion.chunk", "created": int(time.time()),
                "model": model or "gpuensemble",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": text}, "finish_reason": None}]})


def stopped_end(found: tuple[str, int], lang: str, model: str | None) -> bytes:
    """The end of a streamed answer stopped for repeating itself (``runaway``): the note, a last chunk that
    says it stopped, and [DONE]."""
    last = sse({"id": "gpuensemble-runaway", "object": "chat.completion.chunk", "created": int(time.time()),
                "model": model or "gpuensemble", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return note_chunk(runaway.note(found, lang), model) + last + b"data: [DONE]\n\n"


def done_note(info: dict | None) -> str | None:
    """The line shown in the chat after a new memo or a long message rewritten shorter, or None."""
    if not info or info.get("handoff") not in ("new", "digest"):
        return None
    lang = info.get("lang") or "en"
    after = short(info["prompt_tokens_after"])
    if info["handoff"] == "digest":
        return NOTE_DIGEST[lang].format(n=short(info["prompt_tokens_before"]), after=after)
    return NOTE_DONE[lang].format(before=short(info["prompt_tokens_before"]), after=after)


def working_note(payload: dict) -> str:
    return NOTE_WORKING[language_of(payload.get("messages") or [])]


SETUP_FIELD = "gpuensemble_setup"  # the chat page's request: tell the model what it is and where it runs


def setup_note(model: str, gpus: list[str], pcs: int) -> str:
    """What the chat page's model is told about itself, in one system line. Viewers asked it which model it was
    and whether it ran on GPUEnsemble, and it did not know (2026-12-01 on gpt-oss-120b, 2026-12-14 on
    Qwen4-35B-A3B); the concerto conductor is told its team (``conductor.team_briefing``)."""
    if not model:
        return ""
    where = ""
    if gpus:
        where = (f" Here it links {len(gpus)} GPU{'s' if len(gpus) > 1 else ''} ({', '.join(gpus)})"
                 + (f" on {pcs} PCs" if pcs > 1 else "") + " to run you.")
    return (f"You are {model}, a language model running locally on the user's own PC with GPUEnsemble, an "
            f"open-source app that links the GPUs of one or more PCs to run one model together.{where} When asked "
            "what you are or what you run on, say so; otherwise there is no need to mention it.")


def with_setup(payload: dict, note: str) -> dict:
    """The request without the page's switch, and with ``note`` as its system message when it has none (a
    client that sends its own system message keeps it as it is)."""
    out = {k: v for k, v in payload.items() if k != SETUP_FIELD}
    messages = out.get("messages")
    if note and payload.get(SETUP_FIELD) and isinstance(messages, list) and not any(
            isinstance(m, dict) and m.get("role") == "system" for m in messages):
        out["messages"] = [{"role": "system", "content": note}, *messages]
    return out


class Front(gate.ExclusiveHTTPServer):
    """The HTTP proxy in front of llama-server (see the module's notes)."""

    daemon_threads = True

    def __init__(self, listen: tuple[str, int], backend: tuple[str, int], handoff: Handoff | None,
                 log: Callable[[str], None] = lambda s: None, notify: bool = True, page: str | None = None,
                 root: bool = True, chats=None, home: str | None = None, cadenza=None,
                 foreign: "runaway.ForeignTokens | None" = None, resume: bool = False, setup: str = "") -> None:
        self.backend = backend
        self.setup = setup  # the model's note on itself for the chat page's requests (``setup_note``)
        # an answer that ran away is cut and continued once: llama-server goes on writing an unfinished last
        # assistant message (``runaway.continuation``); with ``resume_turn`` (gpue-server, which cannot) the
        # model is asked in a short user turn to go on (``runaway.continuation_turn``)
        self.resume = resume
        self.resume_turn = False
        # the model's Chinese/Korean tokens, kept out of Japanese answers (``runaway``); None: nothing is banned
        self.foreign = foreign
        self.cadenza = cadenza  # cadenza.Cadenza: the model may speak first (/gpuensemble/cadenza)
        self.home = home  # where the web search settings are kept (``web``)
        self.page = page  # GPUEnsemble's chat page, at /chat
        self.root = root  # ... and at / (the server behind has no page of its own: gpue-server)
        self.chats = chats  # chatstore.Store: the saved chats the page lists
        self.handoff = handoff
        self.log = log
        self.notify = notify
        super().__init__(listen, _Handler)
        self._thread: threading.Thread | None = None

    def start(self) -> "Front":
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)
        self._thread.start()
        return self

    def close(self) -> None:
        if self.cadenza is not None:
            self.cadenza.stop()
        if self._thread is not None:
            self.shutdown()
        self.server_close()

    def handle_error(self, request, client_address):  # noqa: D401
        import sys
        if isinstance(sys.exc_info()[1], (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return  # a client that went away (WinError 10054 on Windows)
        super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server: Front

    def log_message(self, fmt, *args):  # noqa: D401 - llama-server's own log says enough
        pass

    def _json(self, code: int, body: dict) -> None:
        raw = json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> bytes | None:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            raw = b""
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip() or b"0", 16)
                if size == 0:
                    self.rfile.readline()
                    return raw
                raw += self.rfile.read(size)
                self.rfile.readline()
        n = int(self.headers.get("Content-Length", "0") or 0)
        return self.rfile.read(n) if n else None

    def handle_any(self) -> None:
        front = self.server
        host, port = front.backend
        path = urllib.parse.urlsplit(self.path).path
        if path == HEALTH_PATH and self.command == "GET":
            h = front.handoff
            self._json(200, {"status": "ok", "backend": f"{host}:{port}", "handoff": h is not None,
                             **({"trigger_tokens": h.sizes().trigger_tokens} if h else {})})
            return
        if path == cadenza_mod.PREFIX or path.startswith(cadenza_mod.PREFIX + "/"):
            if cadenza_mod.is_events(path) and self.command == "GET":
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                def write(data: bytes) -> None:
                    self.wfile.write(data)
                    self.wfile.flush()
                cadenza_mod.stream(front.cadenza, urllib.parse.urlsplit(self.path).query, write,
                                   self.client_address[0])
                self.close_connection = True
                return
            answer = cadenza_mod.handle(front.cadenza, self.command, path, self._body(), self.client_address[0])
            if answer is not None:
                self._json(*answer)
                return
        if path == voice.PREFIX or path.startswith(voice.PREFIX + "/"):
            code, kind, data = voice.handle(voice.service(front.home), self.command, path, self._body(),
                                            self.client_address[0])
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if path == chatstore.PREFIX or path.startswith(chatstore.PREFIX + "/"):
            answer = chatstore.handle(front.chats, self.command, path, self._body(), self.client_address[0])
            if answer is not None:
                self._json(*answer)
                return
        if path == web.PREFIX or path.startswith(web.PREFIX + "/"):
            answer = web.handle(self.command, path, self._body(), self.client_address[0], front.home)
            if answer is not None:
                self._json(*answer)
                return
        if front.page is not None and self.command in ("GET", "HEAD") and (
                path in CHAT_PAGE_PATHS or (front.root and path in PAGE_PATHS)):
            page = front.page.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(page)))
            self.end_headers()
            if self.command == "GET":
                self.wfile.write(page)
            return
        raw = self._body()
        chat = self.command == "POST" and path in CHAT_PATHS and bool(raw)
        if chat and SETUP_FIELD.encode() in raw:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and SETUP_FIELD in payload:
                raw = json.dumps(with_setup(payload, front.setup), ensure_ascii=False).encode("utf-8")
        started = stream = False
        info = None
        model = None
        if chat:
            # an earlier answer that ran away, kept in the history, would be read (and summarized into a memo)
            # as it is, and the model tends to repeat it once more: its runs are cut first (``runaway``)
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and isinstance(payload.get("messages"), list):
                messages, cut = runaway.collapse_history(payload["messages"])
                if cut:
                    front.log(f"runaway: cut {cut} repeated run(s) out of the answers in the history")
                    raw = json.dumps(dict(payload, messages=messages), ensure_ascii=False).encode("utf-8")
        if chat and front.handoff is not None:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and len(raw) >= front.handoff.sizes().min_body_bytes:
                stream = bool(payload.get("stream"))
                model = payload.get("model")
                note = working_note(payload)

                def on_wait() -> None:
                    nonlocal started
                    if not stream:
                        return
                    # writing the memo can take minutes: open the stream now and keep it alive
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    started = True
                    if front.notify:
                        self.wfile.write(note_chunk(note, model))
                    self.wfile.flush()

                def on_tick() -> None:
                    if started:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()

                try:
                    new, info = front.handoff.prepare_waiting(payload, on_wait, on_tick)
                except OSError:
                    return  # the browser went away while the memo was written
                if new is not payload:
                    raw = json.dumps(new, ensure_ascii=False).encode("utf-8")

        # Answers that run away (``runaway``): a streamed answer is watched for one word repeated over and
        # over, and a Japanese chat gets the model's Chinese/Korean tokens banned.
        loop = None
        lang = "en"
        if chat:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict):
                stream = bool(payload.get("stream"))
                model = payload.get("model")
                lang = language_of(payload.get("messages") or [])
                if stream:
                    loop = runaway.StreamWatch()
                if front.foreign is not None:
                    new = front.foreign.apply(payload, text_of)
                    if new is not payload:
                        raw = json.dumps(new, ensure_ascii=False).encode("utf-8")

        if chat and web.FIELD.encode() in raw:
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = None
            if isinstance(payload, dict) and web.FIELD in payload:
                on = web.wanted(payload)
                if on is not None and payload.get("stream"):
                    self._web(payload, on, started, done_note(info) if front.notify else None, loop, lang)
                    return
                raw = json.dumps(web.without_field(payload), ensure_ascii=False).encode("utf-8")

        conn = http.client.HTTPConnection(host, port, timeout=3600)
        try:
            headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP | {"host", "content-length"}}
            headers["Host"] = f"{host}:{port}"
            if chat:
                headers["Accept-Encoding"] = "identity"
            if raw is not None:
                headers["Content-Length"] = str(len(raw))
            conn.request(self.command, self.path, raw, headers)
            up_sock = conn.sock
            resp = conn.getresponse()
            if started:
                if resp.status >= 400:
                    body = resp.read().decode("utf-8", "replace")
                    try:
                        err = json.loads(body).get("error", body)
                    except ValueError:
                        err = body
                    self.wfile.write(sse({"error": err}))
                    return
            else:
                self.send_response(resp.status)
                for k, v in resp.getheaders():
                    if k.lower() not in HOP | {"content-length"} or (k.lower() == "content-length" and not chat):
                        self.send_header(k, v)
                if info:
                    self.send_header("X-GPUEnsemble-Handoff", str(info.get("handoff", "")))
                self.end_headers()
                started = True
            said = done_note(info)
            if said and front.notify and stream and resp.status < 400:
                self.wfile.write(note_chunk(said, model))
                self.wfile.flush()
            finished = threading.Event()

            def watch() -> None:
                # a browser that stops the answer closes its connection: stop llama-server's work too
                while not finished.wait(0.2):
                    try:
                        r, _, _ = select.select([self.connection], [], [], 0)
                        if r and not self.connection.recv(1, socket.MSG_PEEK):
                            if up_sock:
                                up_sock.shutdown(socket.SHUT_RDWR)
                            return
                    except OSError:
                        return

            if chat:
                threading.Thread(target=watch, daemon=True).start()
            reader = runaway.SSEReader() if loop is not None and resp.status < 400 else None
            resumed = False
            try:
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        break
                    if reader is None:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        continue
                    whole, chunks = reader.feed(chunk)
                    if whole:
                        self.wfile.write(whole)
                        self.wfile.flush()
                    for c in chunks:
                        loop.chunk(c)
                    if not loop.found:
                        continue
                    # one word over and over: stop the model
                    found = loop.found
                    if up_sock:
                        try:
                            up_sock.shutdown(socket.SHUT_RDWR)
                        except OSError:
                            pass
                    conn.close()
                    unit, times = found
                    said = loop.text
                    kept = runaway.before_run(said, unit) if loop.where == "content" else ""
                    if front.resume and not resumed and kept.strip():
                        # ... cut the repetition, and let the model read its answer so far and go on (once)
                        resumed = True
                        front.log(f"runaway: cut an answer repeating {unit!r} x{times}, continuing it")
                        self.wfile.write(sse({"object": "chat.completion.chunk", "choices": [],
                                              "x_runaway": {"cut": len(said) - len(kept),
                                                            "note": runaway.resume_note(found, lang)}}))
                        self.wfile.flush()
                        body = (runaway.continuation_turn(json.loads(raw), kept, lang) if front.resume_turn
                                else runaway.continuation(json.loads(raw), kept))
                        conn = http.client.HTTPConnection(host, port, timeout=3600)
                        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
                        conn.request("POST", self.path, data, dict(headers, **{"Content-Length": str(len(data))}))
                        up_sock = conn.sock
                        resp = conn.getresponse()
                        if resp.status < 400:
                            reader = runaway.SSEReader()
                            loop = runaway.StreamWatch(before=kept)
                            continue
                        front.log(f"runaway: the continuation was refused ({resp.status})")
                    else:
                        front.log(f"runaway: stopped an answer repeating {unit!r} x{times}")
                    # ... or end the answer here, with a note
                    self.wfile.write(stopped_end(found, lang, model))
                    self.wfile.flush()
                    reader = None
                    break
                if reader is not None:
                    rest = reader.rest()
                    if rest:
                        self.wfile.write(rest)
                        self.wfile.flush()
            finally:
                finished.set()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as e:  # noqa: BLE001
            front.log(f"handoff: {path}: {e!r}")
            if not started:
                try:
                    self._json(502, {"error": {"message": f"the model did not answer: {e}"}})
                except OSError:
                    pass
        finally:
            conn.close()
            self.close_connection = True

    def _web(self, payload: dict, on: dict, started: bool, said: str | None = None,
             loop: "runaway.StreamWatch | None" = None, lang: str = "en") -> None:
        """A streamed answer with the web tools (``web.run_ensemble``): the model's chunks go on to the page,
        the user is asked in the same stream before anything goes out."""
        front = self.server
        host, port = front.backend
        if not started:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
        lock = threading.Lock()

        def send(chunk: dict) -> None:
            with lock:
                self.wfile.write(sse(chunk))
                self.wfile.flush()
            if loop is not None and loop.chunk(chunk):
                raise runaway.Stopped(loop.found)

        def emit(obj: dict) -> None:
            with lock:
                self.wfile.write(sse({"object": "chat.completion.chunk", "choices": [], "x_web": obj}))
                self.wfile.flush()

        if said:
            self.wfile.write(note_chunk(said, payload.get("model")))
        turn = web.Turn(web.load_settings(front.home), emit, ask=on.get("ask") is not False,
                        lang=language_of(payload.get("messages") or []))
        try:
            try:
                web.run_ensemble(payload, lambda body: stream_chunks(host, port, body), send, turn)
            except runaway.Stopped as e:
                front.log(f"runaway: stopped an answer repeating {e.found[0]!r} x{e.found[1]}")
                with lock:
                    self.wfile.write(stopped_end(e.found, lang, payload.get("model")))
                    self.wfile.flush()
                self.close_connection = True
                return
            with lock:
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except (OSError, ValueError) as e:
            front.log(f"web: {e!r}")
            try:
                send({"error": {"message": f"the model did not answer: {e}"}})
            except OSError:
                pass
        self.close_connection = True

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = do_HEAD = handle_any

    def do_POST(self) -> None:  # noqa: N802
        """A chat request keeps Cadenza quiet while it is answered."""
        aria = self.server.cadenza
        if aria is None or urllib.parse.urlsplit(self.path).path not in CHAT_PATHS:
            self.handle_any()
            return
        with aria.working():
            self.handle_any()


def stream_chunks(host: str, port: int, body: dict):
    """The chunks (dicts) of one streamed chat request to the model's server."""
    conn = http.client.HTTPConnection(host, port, timeout=3600)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode("utf-8"),
                     {"Content-Type": "application/json", "Accept-Encoding": "identity"})
        resp = conn.getresponse()
        if resp.status >= 400:
            text = resp.read().decode("utf-8", "replace")
            try:
                err = json.loads(text).get("error", text)
            except (ValueError, AttributeError):
                err = text
            raise OSError(err.get("message") if isinstance(err, dict) else str(err)[:300])
        buf = b""
        while True:
            piece = resp.read1(65536)
            if not piece:
                break
            buf += piece
            while b"\n\n" in buf:
                event, buf = buf.split(b"\n\n", 1)
                for line in event.split(b"\n"):
                    line = line.strip()
                    if not line.startswith(b"data:"):
                        continue
                    data = line[5:].strip()
                    if data == b"[DONE]":
                        return
                    try:
                        chunk = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(chunk, dict) and chunk.get("error"):
                        e = chunk["error"]
                        raise OSError(e.get("message") if isinstance(e, dict) else str(e))
                    yield chunk
    finally:
        conn.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def memo_folder(home: str) -> str:
    return os.path.join(home, "handoff")


def start_front(listen: tuple[str, int], backend_port: int, context: int, home: str,
                log: Callable[[str], None] = lambda s: None, page: str | None = None, carry: bool = True,
                root: bool = True, cadenza_on: bool = True, model: str = "", setup: str = "") -> Front:
    """The proxy on ``listen``, in front of the model's server on 127.0.0.1:``backend_port``.

    ``page`` is GPUEnsemble's chat page, answered at ``/chat`` and, with ``root`` (gpue-server, which has
    no page of its own), at ``/`` too; the chats it saves go to ``home/chats``. ``carry`` False leaves the
    handoff out (a gpue-server that cannot count tokens, ``--no-handoff``), and it only passes on."""
    handoff = None
    if carry:
        handoff = Handoff(Backend("127.0.0.1", backend_port), Store(memo_folder(home)), context, log)
    chats = chatstore.Store(chatstore.folder_of(home))
    aria = None
    if cadenza_on and preview.CADENZA and page is not None:  # preview.py
        # Cadenza: the model may speak first (off until the user turns it on in the chat page)
        aria = cadenza_mod.Cadenza(home, cadenza_mod.llama_ask(backend_port), chats=chats,
                                   page_url=f"http://127.0.0.1:{listen[1]}/chat", model=model, mode="ensemble",
                                   log=log)
    front = Front(listen, ("127.0.0.1", backend_port), handoff, log, page=page, root=root,
                  chats=chats, home=home, cadenza=aria, setup=setup).start()
    if aria is not None:
        aria.start()
    return front
