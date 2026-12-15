"""Answers that run away: the same word over and over, and words of another language in a Japanese chat.

Two things seen with Qwen4-35B-A3B Q4_K_M (a viewer's report, 2026-12-13; also the development's own
dialogue runs):

1. **A single word repeated until the user presses 「止める」.** ``Watch`` reads the answer as it is streamed
   and says when its end is one piece of text repeated many times in a row. The chat proxy (``handoff.Front``)
   and the conductor (``conductor.Orchestra``) then stop the model's work and end the answer with a note.
   What counts is set so that ordinary answers are left alone: the piece must hold a letter (rules
   ``-----``, ``0, 0, 0`` and tables are not words), a short piece must fill ``SHORT_SPAN`` characters and
   come ``SHORT_TIMES`` times in a row, a long one (a sentence or a line) ``LONG_TIMES`` times, and inside a
   code block (```), where repeated lines are normal, three times as many.

2. **Chinese (or Korean) words in a Japanese answer.** ``ForeignTokens`` reads the model's vocabulary from
   its GGUF file and finds the tokens that hold a character Japanese never uses: a CJK ideograph outside JIS
   (one cp932 cannot write: 这, 们, 说, 吗, 么 ...; 个 and 嘛 are in JIS and stay) or Hangul. For a chat in Japanese whose
   user did not write such characters or ask for Chinese or Korean, those tokens get a strong negative
   ``logit_bias``, so the model picks the Japanese word instead. Japanese kanji, kana, English and code are
   untouched. llama-server takes ``logit_bias`` as ``[[token id, bias], ...]``, and so does gpue-server (the
   own engine) from the build whose ``--features`` says ``logit-bias``; for an older one the proxy leaves it
   out.
"""

from __future__ import annotations

import json
import re
import threading
import zlib
from typing import Callable

SHORT_UNIT = 40  # pieces up to this many characters are "short" (a word, a few words)
LONG_UNIT = 300  # the longest piece looked for (a sentence, a line)
SHORT_TIMES = 12  # a short piece must come at least this many times in a row ...
SHORT_SPAN = 160  # ... and fill at least this many characters
LONG_TIMES = 6  # a long piece: this many times in a row
IN_CODE = 3  # inside a code block the counts are this many times larger
KEEP = 4 * LONG_UNIT * LONG_TIMES  # characters of the answer's end that are kept to look at

# near repeats (a continuation only): the same few words with small changes (にゃー, にゃ〜ん, んゃあ ...), which
# the exact check above misses, compress far better than any ordinary text: zlib keeps ~0.75 of Japanese or
# English prose, ~0.45 of code and ~0.38 of a Markdown table, ~0.12 of such a drift (measured 2026-12-14)
BLUR_SPAN = 800  # characters looked at
BLUR_EVERY = 200  # new characters between two looks
BLUR_RATIO = 0.2  # compressed / UTF-8 size below this = runaway

BIAS = -100.0  # logit_bias of the foreign tokens: never picked in practice, still a number (not -inf)

NOTE = {
    "ja": "\n\n> ⏹ 同じ言葉の繰り返しが止まらなくなったため、自動で止めました（「{unit}」が {times} 回続きました）。"
          "もう一度送るか、質問を少し変えてみてください。\n",
    "en": "\n\n> ⏹ The answer kept repeating the same words, so it was stopped automatically (\"{unit}\" "
          "{times} times in a row). Send it again, or ask a little differently.\n",
}
# a near repeat has no count (times 0)
NOTE_BLUR = {
    "ja": "\n\n> ⏹ 似た言葉の繰り返しが止まらなくなったため、自動で止めました（「{unit}」など）。"
          "もう一度送るか、質問を少し変えてみてください。\n",
    "en": "\n\n> ⏹ The answer kept repeating nearly the same words, so it was stopped automatically "
          "(\"{unit}\" and the like). Send it again, or ask a little differently.\n",
}

ASKS_FOREIGN = re.compile(r"中国語|中国话|中文|漢語|汉语|簡体|簡體|繁体|繁體|台湾華語|韓国語|朝鮮語|ハングル|한국어|"
                          r"chinese|mandarin|cantonese|korean|hanzi|pinyin|ピンイン", re.IGNORECASE)
KANA = re.compile(r"[぀-ヿ]")


def has_letter(text: str) -> bool:
    return any(ch.isalpha() for ch in text)


def repeated_end(text: str, in_code: bool = False) -> tuple[str, int] | None:
    """(piece, times) when ``text`` ends with one piece repeated enough times in a row (see the notes), else
    None. The shortest such piece is given."""
    scale = IN_CODE if in_code else 1
    n = len(text)
    for size in range(1, min(LONG_UNIT, n // 2) + 1):
        need = (max(SHORT_TIMES, -(-SHORT_SPAN // size)) if size <= SHORT_UNIT else LONG_TIMES) * scale
        if size * need > n:
            if size > SHORT_UNIT:
                break  # (longer pieces need even more text)
            continue
        unit = text[n - size:]
        if not unit.strip() or not has_letter(unit):
            continue
        times = 1
        end = n - size
        while times < need and text[end - size:end] == unit:
            times += 1
            end -= size
        if times >= need:
            return unit, times
    return None


def blurred_end(text: str) -> tuple[str, int] | None:
    """(a sample of the end, 0) when the last ``BLUR_SPAN`` characters are a near repeat (see BLUR_RATIO)."""
    window = text[-BLUR_SPAN:]
    if len(window) < BLUR_SPAN or not has_letter(window):
        return None
    data = window.encode("utf-8")
    if len(zlib.compress(data, 9)) >= BLUR_RATIO * len(data):
        return None
    return window[-20:].strip() or window[-20:], 0


class Watch:
    """Reads an answer piece by piece (``feed``) and says when it has run away into repeating itself.
    With ``blur`` (a continuation, after one repetition was cut) near repeats are stopped too."""

    def __init__(self, blur: bool = False) -> None:
        self.tail = ""
        self.fences = 0  # ``` seen so far: odd = inside a code block
        self.found: tuple[str, int] | None = None
        self.blur = blur
        self.since = 0  # characters since the last near-repeat look

    def feed(self, text: str) -> tuple[str, int] | None:
        if not text or self.found:
            return self.found
        joined = self.tail + text
        # ``` split across two pieces is counted once: only the fences that end in the new text
        start = max(0, len(self.tail) - 2)
        self.fences += joined.count("```", start) - self.tail.count("```", start)
        self.tail = joined[-KEEP:]
        in_code = self.fences % 2 == 1
        self.found = repeated_end(self.tail, in_code=in_code)
        if self.blur and not self.found:
            self.since += len(text)
            if self.since >= BLUR_EVERY:
                self.since = 0
                if not in_code:
                    self.found = blurred_end(self.tail)
        return self.found


class StreamWatch:
    """A ``Watch`` for the content and one for the reasoning of a streamed chat answer (OpenAI chunks).
    ``text`` keeps the content so far (to continue it after the repeated part is cut), ``where`` says which
    of the two ran away ("content" or "reasoning")."""

    def __init__(self, before: str = "") -> None:
        # a continuation (``before`` given) also stops near repeats: DRY there tends to turn a cut repetition
        # into small variants instead of ending it (laptop check, 2026-12-14)
        self.content = Watch(blur=bool(before))
        self.reasoning = Watch(blur=bool(before))
        self.found: tuple[str, int] | None = None
        self.where = ""
        self.parts: list[str] = []
        if before:
            # the answer so far, when a continuation is watched: a repetition that goes on across is seen
            self.content.feed(before)
            self.parts.append(before)

    @property
    def text(self) -> str:
        return "".join(self.parts)

    def chunk(self, chunk: dict) -> tuple[str, int] | None:
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            for key, watch in (("content", self.content), ("reasoning_content", self.reasoning)):
                piece = delta.get(key)
                if isinstance(piece, str) and piece:
                    if key == "content":
                        self.parts.append(piece)
                    if watch.feed(piece) and not self.found:
                        self.found = watch.found
                        self.where = "content" if key == "content" else "reasoning"
        return self.found


class SSEReader:
    """Splits raw server-sent-event bytes into the JSON chunks they carry (for watching; the bytes
    themselves go on to the client unchanged)."""

    def __init__(self) -> None:
        self.buf = b""

    def feed(self, data: bytes) -> tuple[bytes, list[dict]]:
        """(the whole events in ``data`` and what came before it, the chunks they carry); the end of an event
        not complete yet waits for the next call (``rest``)."""
        self.buf += data
        cut = self.buf.rfind(b"\n\n")
        if cut < 0:
            return b"", []
        done, self.buf = self.buf[:cut + 2], self.buf[cut + 2:]
        out = []
        for line in done.replace(b"\r\n", b"\n").split(b"\n"):
            line = line.strip()
            if not line.startswith(b"data:"):
                continue
            body = line[5:].strip()
            if not body or body == b"[DONE]":
                continue
            try:
                chunk = json.loads(body)
            except ValueError:
                continue
            if isinstance(chunk, dict):
                out.append(chunk)
        return done, out

    def rest(self) -> bytes:
        rest, self.buf = self.buf, b""
        return rest


class Stopped(Exception):
    """Raised from a chunk callback to end a streamed answer that ran away (``found``)."""

    def __init__(self, found: tuple[str, int]) -> None:
        super().__init__(found[0])
        self.found = found


# The same counts, for a run anywhere in a text (an answer kept in the history, a memo): the shortest piece
# at each place, then how many times it comes; checked against the counts in ``collapse``.
_SHORT_RUN = re.compile(r"(.{1,%d}?)\1{%d,}" % (SHORT_UNIT, SHORT_TIMES - 1), re.DOTALL)
_LONG_RUN = re.compile(r"(.{%d,%d}?)\1{%d,}" % (SHORT_UNIT + 1, LONG_UNIT, LONG_TIMES - 1), re.DOTALL)


def _need(size: int) -> int:
    return max(SHORT_TIMES, -(-SHORT_SPAN // size)) if size <= SHORT_UNIT else LONG_TIMES


def collapse(text: str) -> tuple[str, int]:
    """``text`` with each run that ``Watch`` would stop (the same counts, code blocks included) cut down to
    one piece, and how many runs were cut. A model that reads its own runaway answer again (in the history,
    or in a memo made of it) tends to repeat it once more, so these are cut before the model reads them."""
    if not isinstance(text, str) or len(text) < SHORT_TIMES * 2:
        return text, 0
    cuts: list[tuple[int, int, str]] = []
    for pattern in (_SHORT_RUN, _LONG_RUN):
        for m in pattern.finditer(text):
            unit = m.group(1)
            if not unit.strip() or not has_letter(unit):
                continue
            times = len(m.group(0)) // len(unit)
            need = _need(len(unit)) * (IN_CODE if text.count("```", 0, m.start()) % 2 == 1 else 1)
            if times >= need:
                cuts.append((m.start(), m.end(), unit))
    if not cuts:
        return text, 0
    out, at, n = [], 0, 0
    # the longest run from a place first, of it the shortest piece (a long piece can be a short one twice)
    for start, end, unit in sorted(cuts, key=lambda c: (c[0], -c[1], len(c[2]))):
        if start < at:
            continue  # (inside a run already cut)
        out.append(text[at:start] + unit)
        at = end
        n += 1
    out.append(text[at:])
    return "".join(out), n


def collapse_history(messages: list[dict]) -> tuple[list[dict], int]:
    """The messages with the runs in the assistant's answers cut (``collapse``), and how many were cut;
    the same list when there are none."""
    out, total = [], 0
    for m in messages:
        if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str):
            text, n = collapse(m["content"])
            if n:
                m = dict(m, content=text)
                total += n
        out.append(m)
    return (out, total) if total else (messages, 0)


RESUME = {
    "ja": "> ⏹ 同じ言葉の繰り返し（「{unit}」が {times} 回）を消して、続きを書き直しています…\n\n",
    "en": "> ⏹ Cut a repetition (\"{unit}\" {times} times) and writing the rest again…\n\n",
}
# the continuation's sampling (llama-server): DRY penalizes repeating what was written already
RESUME_SAMPLING = {"dry_multiplier": 0.8, "dry_base": 1.75, "dry_allowed_length": 2}


def shown(unit: str) -> str:
    text = " ".join(unit.split())
    return text[:40] + "…" if len(text) > 40 else text


def before_run(text: str, unit: str) -> str:
    """``text`` without the copies of ``unit`` (and the spaces between them) at its end."""
    while unit and text.endswith(unit):
        text = text[:-len(unit)]
    if unit.strip():
        core = unit.strip()
        while text.rstrip().endswith(core):
            text = text.rstrip()[:-len(core)]
    return text


def resume_note(found: tuple[str, int], lang: str) -> str:  # (exact repeats only: near ones are not continued)
    return RESUME.get(lang, RESUME["en"]).format(unit=shown(found[0]), times=found[1])


def continuation(body: dict, kept: str) -> dict:
    """The request that continues an answer cut before its repetition: the answer so far as the last,
    unfinished assistant message (llama-server goes on writing it), with DRY on."""
    messages = list(body.get("messages") or []) + [{"role": "assistant", "content": kept}]
    out = dict(body, messages=messages)
    for k, v in RESUME_SAMPLING.items():
        out.setdefault(k, v)
    return out


GO_ON = {
    "ja": "（いまの答えは同じ言葉の繰り返しになったので、そこで止めました。繰り返さずに、止まったところから続きを書いてください。"
          "前の部分は書き直さないでください。）",
    "en": "(Your answer above started repeating itself and was stopped there. Go on from where it stopped, without "
          "repeating, and do not write the earlier part again.)",
}


def continuation_turn(body: dict, kept: str, lang: str) -> dict:
    """The request that continues a cut answer on a server that cannot go on writing an unfinished assistant
    message (gpue-server, GPUEnsemble's own engine): the answer so far as a finished assistant message, then a
    short user turn asking to go on from there. The page shows the new answer after the part kept."""
    ask = GO_ON.get(lang, GO_ON["en"])
    messages = list(body.get("messages") or []) + [{"role": "assistant", "content": kept},
                                                   {"role": "user", "content": ask}]
    return dict(body, messages=messages)


def note(found: tuple[str, int], lang: str) -> str:
    unit, times = found
    notes = NOTE_BLUR if times == 0 else NOTE
    return notes.get(lang, notes["en"]).format(unit=shown(unit), times=times)


# ---- Chinese / Korean in a Japanese chat ----

def is_foreign_char(ch: str) -> bool:
    """A character a Japanese text does not use: Hangul, or a CJK ideograph that cp932 cannot write."""
    o = ord(ch)
    if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
        return True
    if 0x3400 <= o <= 0x4DBF or 0x4E00 <= o <= 0x9FFF or 0xF900 <= o <= 0xFAFF or 0x20000 <= o <= 0x3134F:
        try:
            ch.encode("cp932")
        except UnicodeEncodeError:
            return True
    return False


def has_foreign(text: str) -> bool:
    return any(is_foreign_char(ch) for ch in text)


def _byte_decoder() -> dict[str, int]:
    """GPT-2's byte-level BPE: the character each byte is written as in the vocabulary, back to the byte."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_texts(tokens: list[str], kind: str) -> list[str | None]:
    """The text of each vocabulary entry, or None where it is not whole UTF-8 (a piece of a character,
    shared by many characters, which must never be banned)."""
    out: list[str | None] = []
    if kind == "gpt2":
        dec = _byte_decoder()
        for t in tokens:
            try:
                out.append(bytes(dec[c] for c in t).decode("utf-8"))
            except (KeyError, UnicodeDecodeError):
                out.append(None)
    elif kind == "llama":  # SentencePiece: ▁ for a space, <0xXX> for a byte
        for t in tokens:
            out.append(None if t.startswith("<0x") and t.endswith(">") else t.replace("▁", " "))
    else:
        out = [None] * len(tokens)
    return out


def foreign_ids(tokens: list[str], kind: str) -> list[int]:
    """The ids of the vocabulary entries that hold a foreign character (``is_foreign_char``)."""
    return [i for i, text in enumerate(token_texts(tokens, kind)) if text and has_foreign(text)]


def wants_ban(messages: list[dict], text_of: Callable) -> bool:
    """A chat in Japanese whose user neither wrote Chinese/Korean characters nor asked for those languages."""
    users = [text_of(m.get("content")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
    if not users or not any(KANA.search(u) for u in users[-3:]):
        return False
    everything = "\n".join(text_of(m.get("content")) for m in messages if isinstance(m, dict)
                           and m.get("role") in ("user", "system"))
    return not has_foreign(everything) and not ASKS_FOREIGN.search(everything)


class ForeignTokens:
    """The foreign token ids of one model, read from its GGUF file in the background (the vocabulary of a
    large model is read in about a second; until then, and if it cannot be read, nothing is banned)."""

    def __init__(self, path: str | None, log: Callable[[str], None] = lambda s: None) -> None:
        self.ids: list[int] = []
        self.ready = threading.Event()
        self.log = log
        if not path:
            self.ready.set()
            return
        threading.Thread(target=self._read, args=(path,), daemon=True).start()

    @classmethod
    def of(cls, ids: list[int]) -> "ForeignTokens":
        f = cls(None)
        f.ids = list(ids)
        return f

    def _read(self, path: str) -> None:
        try:
            from .gguf import read_gguf
            meta = read_gguf(path).metadata
            tokens = meta.get("tokenizer.ggml.tokens") or []
            self.ids = foreign_ids(tokens, str(meta.get("tokenizer.ggml.model", "")))
            if self.ids:
                self.log(f"note: Chinese/Korean words are kept out of Japanese answers ({len(self.ids)} tokens)")
        except Exception:  # noqa: BLE001 - never stops the chat (nothing is banned then)
            pass
        finally:
            self.ready.set()

    def apply(self, payload: dict, text_of: Callable) -> dict:
        """``payload`` with the ban added when the chat wants it (a new dict), else ``payload`` itself."""
        if not self.ids or not self.ready.is_set() or "logit_bias" in payload:
            return payload
        if not wants_ban(payload.get("messages") or [], text_of):
            return payload
        return dict(payload, logit_bias=[[i, BIAS] for i in self.ids])
