"""Debate (討論), a way of answering in concerto mode: the team's language models argue a question out.

The idea: concerto mode already has a different model on each card, so they can debate.
The conductor chairs it:

1. The conductor states the point at issue and gives each panelist a stance (for, against, checker).
2. Each panelist answers on its own, without seeing the others (in parallel, one card each).
3. One round of rebuttal: each reads the others' openings and answers them once.
4. The conductor sums up and gives its conclusion.

The chat page turns it on with its 討論 switch: the request carries ``gpuensemble_debate: {"on": true}``
(``wanted``) and the gateway answers it with ``Debate.run`` in place of ``Orchestra.answer``. Each statement
is streamed to the page as Markdown under a line that names the speaker, its stance and its model.

Small models tend to agree with each other at once; a fixed stance per panelist keeps the two sides apart. The
point is several views and a check of each, not a smarter answer than one large model's.
"""
from __future__ import annotations

import dataclasses
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

from . import thinking

if TYPE_CHECKING:
    from .conductor import Member, Orchestra

FIELD = "gpuensemble_debate"  # the request's switch: {"on": true}
MAX_PANEL = 4  # panelists in one debate: four cards' answers already make a long page
CONTEXT_CHARS = 1500  # of each earlier message given to the panelists
CONTEXT_MESSAGES = 6  # earlier messages given to the panelists
# Every speaker answers without reasoning first: on the E5 (2026-12-09, Qwen3.5-9B + 4B, context 8192) they
# thought for 1,300-8,000 tokens per statement, a debate took 4.5 minutes, and four calls in three debates ran
# out of context (two empty rebuttals, one opening cut off mid-sentence). enable_thinking is Qwen's switch,
# reasoning_effort gpt-oss's; a template ignores the one it does not know.
NO_THINKING = thinking.OFF  # (conductor.post_json drops reasoning_effort for a template that refuses both)
# Without reasoning a statement was 240-350 tokens and a summary 669-1,111 on the E5; a cap keeps a speaker that
# loops (the 4B wrote 「あるいは、そうでない、」 1,588 times, 2026-12-09) from filling the context, and what is
# passed on to the next round is cut to STATEMENT_CHARS so the later prompts still fit in 8192.
SPEAKER_TOKENS = 900
SUMMARY_TOKENS = 1600
STATEMENT_CHARS = 1500
# A light push away from repeating (Qwen suggests presence_penalty up to 1.5 when it does not think).
PENALTY = {"presence_penalty": 1.0}
LOOP = re.compile(r"(.{4,40}?)\1{5,}", re.DOTALL)


def cut_loop(text: str) -> tuple[str, bool]:
    """The text up to where it starts repeating one phrase over and over, and whether it did."""
    m = LOOP.search(text)
    if not m:
        return text, False
    return text[:m.start() + len(m.group(1))].rstrip(), True

# stance key: (Japanese name, English name, what the panelist is told to do)
STANCES: dict[str, tuple[str, str, str]] = {
    "pro": ("賛成役", "For", "Argue FOR the claim: give the strongest case and the best answer that supports it."),
    "con": ("反対役", "Against", "Argue AGAINST the claim: find its weak points, risks and counter-examples, and give "
                                 "the best alternative answer."),
    "check": ("検証役", "Checker", "Be the CHECKER: test the facts, numbers and reasoning behind the claim, say what "
                                   "holds, what is wrong and what is uncertain, without taking a side in advance."),
    "other": ("別視点役", "Other view", "Bring a DIFFERENT angle that the others will likely miss (another field, "
                                       "another kind of user, the long term), and answer from it."),
}
ORDER = ["pro", "con", "check", "other"]  # the stances given when the conductor gives none
MARK = {"pro": "🟢", "con": "🔴", "check": "🔵", "other": "🟣"}


def wanted(request: dict) -> bool:
    d = request.get(FIELD)
    return isinstance(d, dict) and d.get("on") is True


def style_of(request: dict) -> str:
    """"debate" (討論), "chat" (雑談: the models talk at once, with overlaps, backchannels and cut-ins: ``Live``),
    "turns" (the first 雑談, one after another: ``Chatter``) or "plan" (企画会議: ``Planning``)."""
    d = request.get(FIELD)
    style = d.get("style") if isinstance(d, dict) else None
    return style if style in ("chat", "turns", "plan") else "debate"


def model_name(model: str) -> str:
    """A model as people read it: a .gguf given by its path shows as the file's name (the E5, 2026-12-09: the
    chat page showed C:\\llm\\GPUEnsemble\\data\\models\\Qwen__Qwen3-8B-GGUF\\Qwen3-8B-Q4_K_M.gguf)."""
    base = re.split(r"[\\/]", model)[-1]
    return base[:-5] if base.lower().endswith(".gguf") else base


def run(orchestra: "Orchestra", request: dict, on_text: Callable[[str], None] | None = None) -> dict:
    """The gateway's entry: a debate or a chat, as the request's switch says."""
    style = style_of(request)
    request = without_field(request)
    if style == "chat":
        return Live(orchestra).run(request, on_text)
    if style == "turns":
        return Chatter(orchestra).run(request, on_text)
    if style == "plan":
        return Planning(orchestra).run(request, on_text)
    return Debate(orchestra).run(request, on_text)


def without_field(request: dict) -> dict:
    return {k: v for k, v in request.items() if k != FIELD}


@dataclass
class Seat:
    """One panelist: a team member (the conductor too, when there are not two language agents) and its stance."""
    key: str  # unique in the debate: the member's name, or name_2 when one member takes two seats
    member: "Member"
    stance: str = ""


def panel(members: list["Member"], conductor: "Member") -> list[Seat]:
    """The panelists: the team's language agents (not picture or video members); the conductor joins when there
    are fewer than two, and with no agent at all it takes two seats (two stances, one model)."""
    talkers = [m for m in members if not m.is_media][:MAX_PANEL]
    if len(talkers) < 2:
        talkers = talkers + [conductor]
    if len(talkers) < 2:
        talkers = talkers + [conductor]
    seats, seen = [], {}
    for m in talkers:
        seen[m.name] = seen.get(m.name, 0) + 1
        seats.append(Seat(m.name if seen[m.name] == 1 else f"{m.name}_{seen[m.name]}", m))
    return seats


def default_stances(seats: list[Seat]) -> dict[str, str]:
    return {s.key: ORDER[i % len(ORDER)] for i, s in enumerate(seats)}


def parse_plan(text: str, seats: list[Seat], question: str) -> tuple[str, dict[str, str], bool]:
    """The conductor's plan (``{"claim": ..., "stances": {name: stance}}``) as (claim, stances, from_conductor).
    What is missing or wrong falls back to the question itself and the stances in ``ORDER``; a plan with no one
    for and no one against is not used (it would be a chorus)."""
    from .conductor import strip_thinking
    text = strip_thinking(text or "")
    found = None
    for m in re.finditer(r"\{.*\}", text, re.DOTALL):
        try:
            found = json.loads(m.group(0))
            break
        except json.JSONDecodeError:
            continue
    if not isinstance(found, dict):
        return question, default_stances(seats), False
    claim = str(found.get("claim") or "").strip() or question
    given = found.get("stances") if isinstance(found.get("stances"), dict) else {}
    given = {str(k).strip(): str(v).strip().lower() for k, v in given.items()}
    stances = {s.key: given.get(s.key, "") for s in seats}
    ok = all(v in STANCES for v in stances.values())
    if len(seats) >= 2 and not ({"pro", "con"} <= set(stances.values()) or {"pro", "check"} <= set(stances.values())):
        ok = False
    if not ok:
        return claim, default_stances(seats), False
    return claim, stances, True


def _text_of(content) -> str:
    if isinstance(content, list):
        return " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return str(content or "")


def earlier(messages: list[dict]) -> str:
    """The chat before the question, short, for the panelists (no pictures)."""
    before = [m for m in messages[:-1] if m.get("role") in ("user", "assistant")][-CONTEXT_MESSAGES:]
    lines = []
    for m in before:
        t = _text_of(m.get("content")).strip()
        if t:
            lines.append(f"{m['role']}: {t[:CONTEXT_CHARS]}")
    return "\n".join(lines)


class Debate:
    """One debate over the team of ``orchestra`` (its members' servers, its board and its ``post``)."""

    def __init__(self, orchestra: "Orchestra") -> None:
        self.o = orchestra

    def _speak(self, member: "Member", system: str, task: str, sampling: dict,
               on_text: Callable[[str], None] | None = None, tokens: int = SPEAKER_TOKENS) -> tuple[str, str | None]:
        from .conductor import strip_thinking
        quiet = dataclasses.replace(member, prompt=system, think=None)  # NO_THINKING decides
        body = {**PENALTY, **sampling, **NO_THINKING, "max_tokens": tokens}
        text, problem = self.o._ask(quiet, task, body, on_text=on_text)
        text, looped = cut_loop(strip_thinking(text).strip())
        if looped:
            text += " …"
        return text, problem

    def run(self, request: dict, on_text: Callable[[str], None] | None = None) -> dict:
        from .conductor import language_of, _last_user_text
        started = time.time()
        emit = on_text or (lambda s: None)
        out: list[str] = []
        lock = threading.Lock()

        def say(s: str) -> None:
            with lock:
                out.append(s)
                emit(s)

        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        question = _last_user_text(messages).strip()
        lang = language_of(messages)
        ja = lang == "Japanese"
        speak_in = f" Write in {lang}." if lang else " Write in the language of the user's question."
        context = earlier(messages)
        context_block = f"Earlier in this chat:\n{context}\n\n" if context else ""
        team = self.o.team
        c = team.conductor
        seats = panel(team.agents, c)
        trace: list[dict] = []

        def who(s: Seat) -> str:
            name = ("指揮者" if ja else "Conductor") if s.member.conductor else (s.member.label if ja else s.member.name)
            jn, en, _ = STANCES[s.stance]
            return f"**{MARK[s.stance]} {jn if ja else en} · {name}** ({model_name(s.member.model)})"

        # 1. the chair's plan: the claim and who argues what
        names = ", ".join(s.key for s in seats)
        plan_task = (f"{context_block}The user's question:\n{question}\n\n"
                     f"Panelists: {names}.\n"
                     "Restate the question as one short claim that can be argued for and against (in the user's "
                     "language" + (", Japanese" if ja else "") + "): one statement, not a question, and only one point, such as \"Python is better than "
                     "JavaScript as a first language\" for \"Python or JavaScript first?\". Then give each panelist one stance: pro (argues for), con (argues against), check "
                     "(checks facts and reasoning) or other (a different angle). Give pro and con to two of them "
                     "first. Reply with JSON only, like "
                     '{"claim": "...", "stances": {"' + seats[0].key + '": "pro", "' + seats[1].key + '": "con"}}.')
        plan_system = ("You chair a debate between AI models in GPUEnsemble's concerto mode. "
                       "Do not answer the question yourself now; only set up the debate.")
        trace.append({"agent": c.name, "task": "debate: plan"})
        plan_text, _ = self._speak(c, plan_system, plan_task, sampling)
        claim, stances, chose = parse_plan(plan_text, seats, question)
        if ja and not re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", claim):
            # the 4090's run (2026-12-09): a Japanese question got an English claim, and the speakers echoed it
            claim = question
        for s in seats:
            s.stance = stances[s.key]
        say(("### 🎙 司会: 指揮者 (" if ja else "### 🎙 Chair: conductor (") + c.model + ")\n"
            + (f"論点: {claim}\n" if ja else f"Point at issue: {claim}\n")
            + "".join(f"- {who(s)}\n" for s in seats)
            + ("" if chose else ("(立場は決まった順に割り振りました)\n" if ja else "(stances given in the usual order)\n")))

        # The claim itself goes into each speaker's instructions, with the words its opening starts with: on the E5
        # (2026-12-09) a 4B "for" speaker given 「AI に仕事を任せることで、人間の能力は低下する」 opened with 「この命題に
        # 対し、私は強く反対します」, so both sides argued the same thing.
        def position(s: Seat) -> str:
            return {"pro": f"You argue that this claim is TRUE: \"{claim}\".",
                    "con": f"You argue that this claim is FALSE: \"{claim}\".",
                    }.get(s.stance, f"The claim is: \"{claim}\".")

        def opener(s: Seat) -> str:
            if s.stance not in ("pro", "con"):
                return ""
            if ja:
                words = f"「{claim}」に{'賛成' if s.stance == 'pro' else '反対'}です。"
            else:
                words = f"I {'agree' if s.stance == 'pro' else 'disagree'} that {claim}."
            return f" Begin your answer with these exact words: {words}"

        def stance_system(s: Seat) -> str:
            them = "、".join(STANCES[o.stance][0] for o in seats if o.key != s.key) if ja else ""
            return (f"You are a panelist in a debate between AI models (GPUEnsemble concerto mode). {position(s)} "
                    f"{STANCES[s.stance][2]} Keep this side even if you would otherwise agree; you may admit a "
                    "point that is plainly right. Be concrete and short: at most about 250 words, no greeting, "
                    "no headings."
                    + (f" Call the other panelists only by their roles ({them}), with no honorifics such as 様, and "
                       "write Japanese only (no Chinese characters or words that Japanese does not use)." if ja else "")
                    + speak_in)

        def round_of(title: str, task_of: Callable[[Seat], str], phase: str) -> dict[str, str]:
            say(f"\n## {title}\n")
            said: dict[str, str] = {}

            def one(s: Seat) -> None:
                trace.append({"agent": s.member.name, "task": f"debate: {phase} ({s.stance})"})
                text, problem = self._speak(s.member, stance_system(s), task_of(s), sampling)
                if problem is None and text:
                    said[s.key] = text if len(text) <= STATEMENT_CHARS else text[:STATEMENT_CHARS] + " …"
                    say(f"\n{who(s)}\n\n{text}\n")
                else:
                    say(f"\n{who(s)}\n\n" + (f"(答えられませんでした: {problem})" if ja else f"(no answer: {problem})")
                        + "\n")
            # each panelist on its own card at once; the statements are shown as they come
            with ThreadPoolExecutor(max_workers=len(seats)) as pool:
                list(pool.map(one, seats))
            return said

        # 2. openings, each on its own
        openings = round_of("1. それぞれの答え" if ja else "1. Openings",
                            lambda s: (f"{context_block}The user's question:\n{question}\n\nClaim under debate: {claim}\n\n"
                                       "Give your opening statement from your side. The others have not spoken "
                                       "yet: do not quote or answer them." + opener(s)), "opening")

        def others(s: Seat, said: dict[str, str]) -> str:
            return "\n\n".join(f"[{o.key}, {STANCES[o.stance][1]}]\n{said[o.key]}" for o in seats
                               if o.key != s.key and o.key in said)

        # 3. one round of rebuttal (only when there is someone to answer)
        rebuttals: dict[str, str] = {}
        if len(openings) >= 2:
            rebuttals = round_of("2. 反論" if ja else "2. Rebuttals",
                                 lambda s: (f"The user's question:\n{question}\n\nClaim under debate: {claim}\n\n"
                                            f"Your opening statement:\n{openings.get(s.key, '(none)')}\n\n"
                                            f"The other panelists' opening statements:\n{others(s, openings)}\n\n"
                                            "Give one rebuttal: say where the others are wrong or weak (name them), "
                                            "answer the strongest point against you, and say what you now concede."),
                                 "rebuttal")

        # 4. the chair sums up and concludes
        def side(s: Seat) -> str:
            jn, en, _ = STANCES[s.stance]
            says = {"pro": "argued the claim is TRUE", "con": "argued the claim is FALSE"}.get(s.stance, "")
            return (jn if ja else en) + (f", {says}" if says else "")
        # the sides by stance only, not by name or model: on the E5 (2026-12-09) a chair that had argued one side
        # itself judged that side the winner, "85 % sure"
        record = "\n\n".join(
            f"[{side(s)}]\nOpening: {openings.get(s.key, '(none)')}\nRebuttal: {rebuttals.get(s.key, '(none)')}"
            for s in seats)
        names_note = (" Call the sides by the names in brackets (" + ", ".join(STANCES[s.stance][0] for s in seats)
                      + "), word for word." if ja else "")
        own = [s for s in seats if s.member.conductor]
        fair = (" You also argued one side yourself; judge it as strictly as the others and do not let that side "
                "win only because it is yours." if own else "")
        sum_system = ("You chair a debate between AI models (GPUEnsemble concerto mode) and now close it. Judge the "
                      "arguments on their merits, not on who spoke last or who argued louder; say plainly where a "
                      "panelist was wrong." + fair + names_note + speak_in)
        sum_task = (f"{context_block}The user's question:\n{question}\n\nClaim under debate: {claim}\n\n"
                    f"The debate:\n{record}\n\n"
                    "Each statement above is under the name of the side that said it; keep who said what exactly as "
                    "written there. Write: (1) the main points of each side in a few lines, (2) where they agreed and what was "
                    "refuted, (3) your conclusion: the answer to the user's question, and how sure you are. "
                    "Use short Markdown lists, no table.")
        say("\n## " + ("3. 指揮者のまとめと結論" if ja else "3. The chair's summary and conclusion") + "\n\n")
        trace.append({"agent": c.name, "task": "debate: summary"})
        streamed = []

        def chunk(t: str) -> None:
            streamed.append(t)
            emit(t)
        text, problem = self._speak(c, sum_system, sum_task, sampling, on_text=chunk if on_text else None,
                                    tokens=SUMMARY_TOKENS)
        if problem is not None and not text:
            text = f"(答えられませんでした: {problem})" if ja else f"(no answer: {problem})"
        with lock:
            out.append(text)
            if not streamed:
                emit(text)

        return {
            "id": f"chatcmpl-debate-{int(started * 1000)}",
            "object": "chat.completion",
            "created": int(started),
            "model": "conductor",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out)}, "finish_reason": "stop"}],
            "usage": {},
            "x_conductor": {"asked": trace, "handed_to": None, "seconds": round(time.time() - started, 2),
                            "debate": {"claim": claim, "chosen_by_conductor": chose,
                                       "panel": [{"name": s.member.name, "model": model_name(s.member.model), "stance": s.stance}
                                                 for s in seats]}},
        }


CHAT_ROUNDS = 3  # turns of each model in one chat
MAX_CHAT_ROUNDS = 5
CHAT_TOKENS = 260  # one turn: a few sentences


class Chatter(Debate):
    """雑談: the team's language models, the conductor too, talk about the user's topic in turns,
    like friends in a group chat. Each turn reads the chat so far and answers the one before it; the last turn
    closes it. No sides and no judge. Each turn is streamed as it is written."""

    def run(self, request: dict, on_text: Callable[[str], None] | None = None) -> dict:
        from .conductor import _last_user_text, _where, language_of
        started = time.time()
        emit = on_text or (lambda s: None)
        out: list[str] = []

        def say(t: str) -> None:
            out.append(t)
            emit(t)

        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        topic = _last_user_text(messages).strip()
        lang = language_of(messages)
        ja = lang == "Japanese"
        speak_in = f" Write in {lang} only." if lang else " Write in the language of the user's message."
        try:
            rounds = max(1, min(MAX_CHAT_ROUNDS, int(request.get("rounds") or CHAT_ROUNDS)))
        except (TypeError, ValueError):
            rounds = CHAT_ROUNDS
        context = earlier(messages)
        team = self.o.team
        talkers = [team.conductor] + [m for m in team.agents if not m.is_media][:MAX_PANEL]
        if len(talkers) < 2:
            talkers = talkers * 2  # one model alone: it talks with itself
        names = {id(m): model_name(m.model) for m in talkers}
        # the same model twice (a lone conductor): tell the two apart
        seen: dict[str, int] = {}
        voices = []
        for m in talkers:
            n = names[id(m)]
            seen[n] = seen.get(n, 0) + 1
            voices.append((m, n if seen[n] == 1 else f"{n} ({seen[n]})"))
        everyone = ", ".join(f"{n} ({_where(m)})" for m, n in voices)
        log: list[tuple[str, str]] = []
        trace: list[dict] = []
        total = rounds * len(voices)
        turn = 0
        for r in range(rounds):
            for m, name in voices:
                turn += 1
                last = turn == total
                system = (f"You are {name}, an AI language model {_where(m)}, in a casual group chat between the AI "
                          f"models of one GPUEnsemble setup (concerto mode): {everyone}. The user gave the topic and "
                          "is listening. Talk like friends: one to three short sentences, answer what the one before "
                          "you said, and add something of your own (an opinion, a question, an example, a joke). Be "
                          "yourself and do not just agree. You are an AI model, not a person: talk from your life as a model on "
                          "this PC unless the topic asks you to imagine something else. No lists, no headings, no "
                          "greeting after your first turn, do not repeat what was said (your own earlier words "
                          "too), and do not write the other models' lines."
                          + (" Casual Japanese is fine; use no honorifics such as 様." if ja else "") + speak_in)
                so_far = "\n".join(f"{n}: {t}" for n, t in log) or "(nobody has spoken yet)"
                task = ((f"Earlier in this chat with the user:\n{context}\n\n" if context else "")
                        + f"Topic from the user:\n{topic}\n\nThe chat so far:\n{so_far}\n\n"
                        + ("This is the last turn: answer the one before you as in any turn, then close the chat in one short "
                           "sentence (not only a goodbye)."
                           if last else f"Your turn, {name}."))
                say(f"\n**💬 {name}**" + (" · 指揮者" if ja and m.conductor else "") + "\n\n")
                trace.append({"agent": m.name, "task": f"chat: turn {turn}"})
                streamed: list[str] = []

                def piece(t: str) -> None:
                    streamed.append(t)
                    emit(t)
                text, problem = self._speak(m, system, task, sampling, on_text=piece if on_text else None,
                                            tokens=CHAT_TOKENS)
                if problem is not None and not text:
                    text = f"(答えられませんでした: {problem})" if ja else f"(no answer: {problem})"
                elif text:
                    log.append((name, text[:STATEMENT_CHARS]))
                out.append(text + "\n")
                if not streamed:
                    emit(text)
                emit("\n")
        return {
            "id": f"chatcmpl-chat-{int(started * 1000)}",
            "object": "chat.completion",
            "created": int(started),
            "model": "conductor",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out).strip()},
                         "finish_reason": "stop"}],
            "usage": {},
            "x_conductor": {"asked": trace, "handed_to": None, "seconds": round(time.time() - started, 2),
                            "chat": {"rounds": rounds,
                                     "panel": [{"name": m.name, "model": n} for m, n in voices]}},
        }


LIVE_LINES = 12  # lines in one live chat
MAX_LIVE_LINES = 24
LINE_TOKENS = 120  # one line: one or two sentences
REACT_TOKENS = 48  # 24 cut a cut-in mid-name on the E5 (2026-12-10)
JITTER = 1.2  # seconds: each one starts thinking after a random wait up to this...
LAST_SPEAKER_WAIT = 1.5  # ...and the one who just spoke waits this much more
PER_LINE_WAIT = 0.6  # ...and this per line it has said more than the quietest one (the 4090 would win every race)
# ...and everyone waits this much more while one has not spoken for a whole round: on the E5 (2026-12-10) the
# laptop's gpt-oss-20b (15 tok/s) won no line in 36 and only ever said へー.
STARVE_WAIT = 3.5
BACKCHANNELS_PER_LINE = 2
BOUNDARY = "、。！？!?,，"
OVERLAP_CHARS = 4  # the words another one had said when the floor went: shown as an overlap from this many on
# overlaps were too many and too staged (feedback from a trial run: 「わざとらしすぎ」「毎回譲らなくていい」「被ったらそのまま黙る
# パターンとか」): most are not shown at all, at most one in OVERLAP_GAP lines, and the one cut off mostly just stops
OVERLAP_SHOW = 0.5  # share of real overlaps shown
OVERLAP_GAP = 4  # lines between two shown overlaps
YIELD_SHARE = 0.25  # share of shown overlaps where the one cut off says 「あ、どうぞ」 (else it just stops)
SENTENCE_END = re.compile(r"[。！？!?\n]|[.](?:\s|$)")
YIELDS_JA = ["あっ、どうぞ", "あ、ごめん", "どうぞ", "あ、先いいよ"]
YIELDS_EN = ["oh, go ahead", "sorry, you first", "oops, go on"]
# short, and not an answer to an order (the 8B said わかった, the 9B a whole phrase, the E5, 2026-12-10)
BACKCHANNEL = re.compile(r"^(?!わかった|了解|承知|OK|ok)[^\s]{1,7}$")
BACKCHANNELS_JA = ["へー", "なるほど", "えっ", "わかる", "たしかに", "マジで", "うんうん", "ほう", "それな", "いやいや", "あー"]
BACKCHANNELS_EN = ["wow", "right", "huh", "true", "oh?", "no way", "yeah", "hmm"]


class Live(Debate):
    """雑談 with overlaps, backchannels and cut-ins (asked for after trying the turn-based one: 「ターン制になるのもちょっと良くない」, 「同時に話し
    始めちゃってあってなる感じ」, 「相槌と割り込みいいかも、被りもいいね」).

    Each line is a race: every model starts its next line at once (after a short random wait, longer for the one
    who just spoke and for the ones who spoke most, so the fastest card does not win every time). The first to
    finish a sentence has the floor; the others stop, and whoever had already said a few words is shown cut off
    and gives way (「あっ、どうぞ」), and is first in line next time. While the one with the floor goes on, the
    others hear its first sentence and may answer with a backchannel (へー, なるほど), shown in its line as it
    arrives, or cut in: then the line stops and the one who cut in talks next."""

    def __init__(self, orchestra: "Orchestra", rng: "random.Random | None" = None, clock=time.monotonic,
                 sleep=time.sleep) -> None:
        import random
        super().__init__(orchestra)
        self.rng = rng or random.Random()
        self.clock, self.sleep = clock, sleep

    def _body(self, system: str, task: str, sampling: dict, member: "Member", tokens: int) -> dict:
        return {"messages": [{"role": "system", "content": system}, {"role": "user", "content": task}],
                **PENALTY, **sampling, **NO_THINKING, "max_tokens": tokens}

    def _pieces(self, member: "Member", body: dict):
        """The words of one request as they come: streamed when the servers stream, else the whole answer."""
        if self.o.post_stream is not None:
            stream = self.o.post_stream(member.port, dict(body, stream=True))
            try:
                for chunk in stream:
                    for c in chunk.get("choices") or []:
                        piece = (c.get("delta") or {}).get("content")
                        if piece:
                            yield piece
            finally:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
        else:
            reply = self.o.post(member.port, dict(body, stream=False))
            text = ((reply.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            if text:
                yield text

    def run(self, request: dict, on_text: Callable[[str], None] | None = None) -> dict:
        from .conductor import _last_user_text, _where, language_of, strip_thinking
        started = time.time()
        out: list[str] = []
        lock = threading.RLock()

        def say(t: str) -> None:
            with lock:
                out.append(t)
                if on_text:
                    on_text(t)

        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        topic = _last_user_text(messages).strip()
        lang = language_of(messages)
        ja = lang == "Japanese"
        speak_in = f" Write in {lang} only." if lang else " Write in the language of the user's message."
        try:
            lines = max(2, min(MAX_LIVE_LINES, int(request.get("lines") or LIVE_LINES)))
        except (TypeError, ValueError):
            lines = LIVE_LINES
        context = earlier(messages)
        team = self.o.team
        talkers = [team.conductor] + [m for m in team.agents if not m.is_media][:MAX_PANEL]
        if len(talkers) < 2:
            talkers = talkers * 2
        seen: dict[str, int] = {}
        voices: list[tuple["Member", str]] = []
        for m in talkers:
            n = model_name(m.model)
            seen[n] = seen.get(n, 0) + 1
            voices.append((m, n if seen[n] == 1 else f"{n} ({seen[n]})"))
        everyone = ", ".join(f"{n} ({_where(m)})" for m, n in voices)
        log: list[tuple[str, str]] = []
        trace: list[dict] = []
        said = {n: 0 for _, n in voices}
        cut_off: list[str] = []  # gave way last time: first in line now
        yields = YIELDS_JA if ja else YIELDS_EN
        counts = {"overlaps": 0, "backchannels": 0, "cut_ins": 0}
        last_line: dict[str, int] = {}  # each one's last line, by its index in log
        last_overlap = [-OVERLAP_GAP]  # line number of the last overlap shown
        last_word: dict[str, str] = {}  # each one's last backchannel (the 8B said only へー, the E5, 2026-12-10)
        conductor_name = next(n for m, n in voices if m is team.conductor)

        def system_for(name: str, m: "Member") -> str:
            return (f"You are {name}, an AI language model {_where(m)}, in a lively group chat between the AI models "
                    f"of one GPUEnsemble setup (concerto mode): {everyone}. The user gave the topic and is listening. "
                    "Talk like friends in a room: one or two short sentences, answer what was just said or add your "
                    "own take (an opinion, a question, an example, a joke). Be yourself and do not just agree. You "
                    "are an AI model, not a person, unless the topic asks you to imagine. No lists, no headings, no "
                    "greetings, do not repeat what was said (yours too), and write only your own words, without your "
                    "name in front. Call yourself " + ("俺 or 私" if ja else "I") + ", never by your model name, and do not "
                    "introduce yourself or say which model or card you are unless someone asks. Call the others by "
                    "their names without さん or 様." + (" Casual Japanese is fine; no honorifics." if ja else "")
                    + speak_in)

        def so_far() -> str:
            return "\n".join(f"{n}: {t}" for n, t in log[-16:]) or "(nobody has spoken yet)"

        def task_for(name: str, last: bool) -> str:
            note = ""
            if name in cut_off:
                note = "You started to talk at the same time as someone else and let them go first; say your point now. "
            return ((f"Earlier in this chat with the user:\n{context}\n\n" if context else "")
                    + f"Topic from the user:\n{topic}\n\nThe chat so far:\n{so_far()}\n\n" + note
                    + ("This is the last line of the chat: answer what was just said and close it in a few words."
                       if last else "Your next line:"))

        def clean(t: str) -> str:
            t = strip_thinking(t).strip()
            for _, n in voices:  # "qwen3-8b: ..." copied from the chat log
                if t.startswith(n + ":") or t.startswith(n + "："):
                    t = t[len(n) + 1:].strip()
            return cut_loop(t)[0]

        def other_voice(name: str, t: str) -> int:
            """Where a line starts to speak as another model (「gpt-oss-20b: 俺は…」 from the conductor, the E5,
            2026-12-10), or -1."""
            names = "|".join(re.escape(n) for _, n in voices if n != name)
            found = re.search(r"(?:^|\n)[ \t*]*(?:" + names + r")\**\s*[:：]", t) if names else None
            return found.start() if found else -1

        def head(name: str, m: "Member", mark: str = "💬") -> str:
            return f"\n**{mark} {name}**" + (" · 指揮者" if ja and m.conductor else "") + "\n"

        def race(candidates: list[tuple["Member", str]], last: bool):
            """Everyone starts the next line; returns (winner, its first part, its live stream state, partials)."""
            least = min(said[n] for _, n in candidates)
            starved = [n for _, n in candidates if len(log) - last_line.get(n, -1) > len(voices)]
            state: dict[str, dict] = {}
            won = threading.Event()
            winner: list[str] = []

            def one(m: "Member", name: str) -> None:
                wait = self.rng.uniform(0, JITTER) + PER_LINE_WAIT * (said[name] - least)
                if log and log[-1][0] == name:
                    wait += LAST_SPEAKER_WAIT
                if starved and name not in starved:
                    wait += STARVE_WAIT
                if name in cut_off or name in starved:
                    wait = 0.0
                st = state[name]
                end = self.clock() + wait
                while not won.is_set() and self.clock() < end:
                    self.sleep(min(0.05, max(0.0, end - self.clock())))
                if won.is_set():
                    return
                t = self.o.board.start(m.name, f"chat: line {len(log) + 1}")
                problem = None
                try:
                    for piece in self._pieces(m, self._body(system_for(name, m), task_for(name, last), sampling, m,
                                                            LINE_TOKENS)):
                        with lock:
                            if won.is_set() and winner[0] != name:
                                break  # someone else has the floor
                            st["text"] += piece
                            if not won.is_set() and SENTENCE_END.search(clean(st["text"])[1:] or " "):
                                winner.append(name)
                                won.set()
                            if winner and winner[0] == name and st.get("live"):
                                if st.get("stopped"):
                                    break
                                if other_voice(name, st["text"]) >= 0:
                                    st["stopped"] = True  # it started to write another model's line
                                    break
                                st["emit"](piece)
                    with lock:
                        if not won.is_set() and clean(st["text"]):
                            winner.append(name)
                            won.set()
                except (OSError, ValueError) as e:
                    problem = str(e)
                finally:
                    st["done"].set()
                    self.o.board.finish(t, problem)

            for m, name in candidates:
                state[name] = {"text": "", "done": threading.Event(), "live": False}
            threads = [threading.Thread(target=one, args=(m, n), daemon=True) for m, n in candidates]
            for th in threads:
                th.start()
            while not won.is_set() and not all(state[n]["done"].is_set() for _, n in candidates):
                won.wait(0.05)
            if not winner:
                return None, state, threads
            return winner[0], state, threads

        line_no = 0
        while line_no < lines:
            last = line_no == lines - 1
            # the conductor closes the chat (ends were abrupt when anyone could take the last line), and does not
            # take the line before it too (it spoke twice in a row at the end, the E5, 2026-12-10)
            if last:
                candidates = [v for v in voices if v[0] is team.conductor][:1]
            elif line_no == lines - 2:
                candidates = [v for v in voices if v[1] != conductor_name] or voices
            else:
                candidates = voices
            first, state, threads = race(candidates, last)
            if first is None:
                say("\n(" + ("だれも話しませんでした" if ja else "nobody spoke") + ")\n")
                break
            m = next(mm for mm, n in voices if n == first)
            with lock:
                partials = {n: clean(st0["text"]) for n, st0 in state.items() if n != first}
            overlapped = sorted((n for n, t in partials.items() if len(t) >= OVERLAP_CHARS),
                                key=lambda n: -len(partials[n]))[:1]
            cut_off = []
            if (overlapped and line_no - last_overlap[0] >= OVERLAP_GAP
                    and self.rng.random() < OVERLAP_SHOW):
                n = overlapped[0]
                counts["overlaps"] += 1
                last_overlap[0] = line_no
                said_bit = f"（**{n}**「{partials[n][:20]}—」"
                if self.rng.random() < YIELD_SHARE:
                    say("\n" + said_bit + f"「{self.rng.choice(yields)}」）\n")
                    cut_off = [n]  # it gave way: first in line next time
                else:
                    say("\n" + said_bit + "）\n")  # it just stops
            trace.append({"agent": m.name, "task": f"chat: line {line_no + 1}"})
            say(head(first, m))
            st = state[first]
            buf: list[str] = []

            pending: list[str] = []  # backchannels waiting for a break in the line (not mid-word)
            heard_words: set[str] = set()

            def emit_live(piece: str, buf=buf) -> None:
                if piece:
                    buf.append(piece)
                    if on_text:
                        on_text(piece)

            def speak_piece(piece: str) -> None:
                at = max(piece.rfind(c) for c in BOUNDARY)
                if pending and at >= 0:
                    emit_live(piece[:at + 1])
                    emit_live("".join(pending))
                    pending.clear()
                    emit_live(piece[at + 1:])
                else:
                    emit_live(piece)
            with lock:
                shown = st["text"]
                at = other_voice(first, shown)
                if at >= 0:
                    shown = st["text"] = shown[:at]
                    st["stopped"] = True
                emit_live(shown)
                st["emit"], st["live"] = speak_piece, True
            # the others hear its first sentence and may react while it goes on
            heard = clean(shown)
            cut_in: list[tuple["Member", str, str]] = []
            # a cut-in is the next line: never the last one (the conductor closes) nor, for the conductor, the
            # one before it
            may_cut = line_no + 1 < lines - 1
            if not last:
                def react(mm: "Member", name: str) -> None:
                    words = list(BACKCHANNELS_JA if ja else BACKCHANNELS_EN)
                    if last_word.get(name) in words:
                        words.remove(last_word[name])
                    self.rng.shuffle(words)
                    cut = (", or \"CUT: \" and one short sentence that answers " + first + " if you badly want to cut "
                           "in" if may_cut and not (mm is team.conductor and line_no + 1 == lines - 2) else "")
                    task = ((f"Topic from the user:\n{topic}\n\nThe chat so far:\n{so_far()}\n\n"
                             f"{first} is talking now and has just said: \"{heard}\"\n\n")
                            + "React in one of these ways, and write nothing else: a very short backchannel of one "
                              "to three words that fits what was said (such as " + " / ".join(words[:5])
                            + (f"; not {last_word[name]} again" if name in last_word else "") + ")" + cut
                            + ", or PASS to stay quiet. Usually PASS or a backchannel"
                            + ("; cut in only rarely." if cut else "."))
                    try:
                        text = "".join(self._pieces(mm, self._body(system_for(name, mm), task, sampling, mm,
                                                                    REACT_TOKENS)))
                    except (OSError, ValueError):
                        return
                    text = clean(text)
                    with lock:
                        if re.match(r"^(CUT|割り込み)\s*[:：]", text, re.IGNORECASE):
                            line = re.sub(r"^(CUT|割り込み)\s*[:：]\s*", "", text, flags=re.IGNORECASE)
                            ends = [i for i, ch in enumerate(line) if ch in "。！？!?"]
                            line = line[:ends[-1] + 1] if ends else ""  # cut off by the token cap: not said
                            if line and not cut_in and cut:
                                # still talking: it is cut off; already done: the one who cut in just goes next
                                cut_in.append((mm, name, line))
                                if not st["done"].is_set():
                                    st["stopped"] = True
                        elif text and not re.match(r"^PASS\b", text, re.IGNORECASE) and BACKCHANNEL.match(
                                text.rstrip("。！!…") or "x") and st["live"]:
                            word = text.rstrip("。！!…")
                            if (len(heard_words) < BACKCHANNELS_PER_LINE and word not in heard_words
                                    and word != last_word.get(name)):
                                heard_words.add(word)
                                last_word[name] = word
                                counts["backchannels"] += 1
                                mark = f"（{name}: {text}）"
                                if "".join(buf)[-1:] in BOUNDARY or st["done"].is_set():
                                    emit_live(mark)
                                else:
                                    pending.append(mark)
                reactors = [threading.Thread(target=react, args=(mm, n), daemon=True)
                            for mm, n in voices if n != first]
                for th in reactors:
                    th.start()
            else:
                reactors = []
            st["done"].wait(AGENT_WAIT)
            for th in reactors:
                th.join(REACT_WAIT)
            for th in threads:
                th.join(0.1)
            with lock:
                st["live"] = False
                if not st.get("stopped"):  # cut off mid-word: a waiting backchannel would land there, so it is dropped
                    emit_live("".join(pending))
                counts["backchannels"] -= len(pending) if st.get("stopped") else 0
                pending.clear()
                text = clean("".join(buf))
                if cut_in and st.get("stopped"):
                    text = text.rstrip() + "—"
                    emit_live("—")
                out.append("".join(buf))
            said[first] += 1
            last_line[first] = len(log)
            if log and text.startswith(log[-1][1]):  # the 8B repeated a cut-in word for word (the E5, 2026-12-10)
                text = text[len(log[-1][1]):].strip()
            if text:
                log.append((first, re.sub(r"（[^（）]{1,40}: [^（）]{1,16}）", "", text)[:STATEMENT_CHARS]))
            say("\n")
            line_no += 1
            if cut_in and line_no < lines:
                mm, name, line = cut_in[0]
                counts["cut_ins"] += 1
                trace.append({"agent": mm.name, "task": f"chat: cut in, line {line_no + 1}"})
                say(head(name, mm, "⚡") + line + "\n")
                last_line[name] = len(log)
                log.append((name, line))
                said[name] += 1
                line_no += 1
        return {
            "id": f"chatcmpl-chat-{int(started * 1000)}",
            "object": "chat.completion",
            "created": int(started),
            "model": "conductor",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out).strip()},
                         "finish_reason": "stop"}],
            "usage": {},
            "x_conductor": {"asked": trace, "handed_to": None, "seconds": round(time.time() - started, 2),
                            "chat": {"style": "live", "lines": line_no, **counts,
                                     "panel": [{"name": m.name, "model": n} for m, n in voices]}},
        }


AGENT_WAIT = 120.0  # seconds a line may take
REACT_WAIT = 20.0  # seconds a reaction may take after the line ended


PITCH_IDEAS = 2  # ideas each model brings to a planning meeting
PITCH_TOKENS = 500
REVIEW_TOKENS = 300
PLAN_TOKENS = 1800


class Planning(Debate):
    """企画会議 (e.g. the next video of a channel): every language model,
    the conductor too, brings its own ideas for the user's brief, each alone and at the same time; then each one
    (not the conductor) reads all the ideas, picks the best one that is not its own and says how to make it
    better; then the conductor, as the producer, picks the winner and writes it up as a plan, with two runners-up."""

    def run(self, request: dict, on_text: Callable[[str], None] | None = None) -> dict:
        from .conductor import _last_user_text, _where, language_of
        started = time.time()
        emit = on_text or (lambda s: None)
        out: list[str] = []
        lock = threading.Lock()

        def say(t: str) -> None:
            with lock:
                out.append(t)
                emit(t)

        sampling = {k: request[k] for k in ("temperature", "top_p", "seed") if k in request}
        messages = [m for m in request.get("messages") or [] if m.get("role") != "system"]
        brief = _last_user_text(messages).strip()
        lang = language_of(messages)
        ja = lang == "Japanese"
        speak_in = f" Write in {lang} only." if lang else " Write in the language of the user's message."
        context = earlier(messages)
        context_block = f"Earlier in this chat with the user:\n{context}\n\n" if context else ""
        team = self.o.team
        c = team.conductor
        talkers = [c] + [m for m in team.agents if not m.is_media][:MAX_PANEL]
        seen: dict[str, int] = {}
        voices: list[tuple["Member", str]] = []
        for m in talkers:
            n = model_name(m.model)
            seen[n] = seen.get(n, 0) + 1
            voices.append((m, n if seen[n] == 1 else f"{n} ({seen[n]})"))
        everyone = ", ".join(f"{n} ({_where(m)})" for m, n in voices)
        trace: list[dict] = []
        # each one's ideas get fixed ids (A1, A2, B1 …) and the code, not the model, says who pitched what: the 9B
        # credited ideas to the wrong model (the E5, 2026-12-10)
        letter = {n: "ABCDEFGH"[i] for i, (_, n) in enumerate(voices)}
        owner = {v: k for k, v in letter.items()}
        ID = re.compile(r"(?<![A-Za-z0-9])([A-H])([1-9])(?![0-9])")

        def credit(t: str) -> str:
            """Every idea id in ``t`` followed by who pitched it, once per id."""
            done: set[str] = set()

            def one(mt: "re.Match") -> str:
                i = mt.group(0)
                if mt.group(1) not in owner or i in done:
                    return i
                done.add(i)
                return f"{i} ({owner[mt.group(1)]})"
            return ID.sub(one, t)

        def numbered(name: str, t: str) -> str:
            """The pitch with its numbers turned into ids: 「1. …」 -> 「B1. …」."""
            return re.sub(r"(?m)^(\s*(?:[*#]+\s*)?)(?:\*\*)?([1-9])[.)．、]", lambda mt: f"{mt.group(1)}{letter[name]}{mt.group(2)}.",
                          t)

        def head(name: str, m: "Member", mark: str) -> str:
            return (f"\n**{mark} {letter[name]} · {name}**" + ((" · 指揮者" if ja else " · conductor") if m.conductor
                                                               else "") + "\n\n")

        def system_for(name: str, m: "Member", job: str) -> str:
            return (f"You are {name}, an AI language model {_where(m)}, in a planning meeting between the AI models "
                    f"of one GPUEnsemble setup (concerto mode): {everyone}. The user gave the brief. {job} Be concrete "
                    "and original, think of what the audience would really click on and enjoy, and use only what "
                    "the brief says about the user (do not make up facts about them). No greetings, do not "
                    "introduce yourself." + (" Plain Japanese; no honorifics such as 様." if ja else "") + speak_in)

        def parallel(jobs: list[tuple["Member", str, str, str, int]]) -> dict[str, str]:
            """Each (member, name, system, task, tokens) alone and at once; each answer is shown as it is ready."""
            done: dict[str, str] = {}

            def one(m: "Member", name: str, system: str, task: str, tokens: int, mark: str) -> None:
                text, problem = self._speak(m, system, task, sampling, tokens=tokens)
                note = ""
                if not text:
                    text = (f"(答えられませんでした: {problem})" if ja else f"(no answer: {problem})")
                else:
                    if mark == "💡":
                        text = numbered(name, text)
                    else:
                        text = credit(text)
                        picked = ID.search(text)
                        if picked and picked.group(1) == letter[name]:  # the 27B picked its own idea (2026-12-10)
                            note = ("\n（自分の案を選んだので、推しには数えません）" if ja
                                    else "\n(it picked its own idea, so it is not counted)")
                    if not note:
                        done[name] = text[:STATEMENT_CHARS]
                say(head(name, m, mark) + text + note + "\n")
            threads = [threading.Thread(target=one, args=job, daemon=True) for job in jobs]
            for th in threads:
                th.start()
            for th in threads:
                th.join(AGENT_WAIT * 2)
            return done

        # 1. pitches
        say(("### 1. 企画案" if ja else "### 1. Pitches") + "\n")
        pitch_task = (context_block + f"The brief from the user:\n{brief}\n\n"
                      f"Pitch {PITCH_IDEAS} ideas of your own, numbered 1. and 2., each as: a working title, then in one "
                      "or two short lines what happens in it and why people would watch it. Nothing else.")
        jobs = []
        for m, name in voices:
            trace.append({"agent": m.name, "task": "plan: pitch"})
            jobs.append((m, name, system_for(name, m, "Now everyone pitches ideas alone; you have not seen the "
                                                    "others' ideas."), pitch_task, PITCH_TOKENS, "💡"))
        pitches = parallel(jobs)
        board = "\n\n".join(f"[ideas {letter[n]}1, {letter[n]}2 by {n}]\n{t}" for n, t in pitches.items()) or "(no ideas)"

        # 2. reviews: the others (not the producer) pick a favourite that is not their own
        reviews: dict[str, str] = {}
        reviewers = [(m, n) for m, n in voices if not m.conductor and n in pitches]
        if len(pitches) >= 2 and reviewers:
            say("\n" + ("### 2. 推し案と改善" if ja else "### 2. Picks") + "\n")
            jobs = []
            for m, name in reviewers:
                task = (f"The brief from the user:\n{brief}\n\nAll ideas, by who pitched them:\n{board}\n\n"
                        f"Your own ideas are {letter[name]}1 and {letter[name]}2: do not pick them. Pick the one other "
                        "idea you like best and start with its id and title, like \"B2: <title>\"; say why in one "
                        "line and give one concrete way to make it better. Then name one weak point of any idea, "
                        "with its id, in one line. Nothing else.")
                trace.append({"agent": m.name, "task": "plan: review"})
                jobs.append((m, name, system_for(name, m, "Now everyone reviews the ideas honestly."), task,
                             REVIEW_TOKENS, "🗳"))
            reviews = parallel(jobs)

        # 3. the producer decides and writes the plan
        say("\n" + ("### 3. 指揮者の決定と企画書" if ja else "### 3. The conductor's decision and plan") + "\n")
        name_c = next(n for m, n in voices if m is c)
        picks = "\n\n".join(f"[{n}]\n{t}" for n, t in reviews.items()) or "(no picks)"
        # the votes, counted by the code: the 9B broke a 1-1 tie for its own idea twice (the E5, 2026-12-10)
        votes: dict[str, int] = {}
        for t in reviews.values():
            mt = ID.search(t)
            if mt:
                votes[mt.group(0)] = votes.get(mt.group(0), 0) + 1
        tally = ", ".join(f"{i}: {v}" for i, v in sorted(votes.items(), key=lambda kv: -kv[1])) or "none"
        task = (context_block + f"The brief from the user:\n{brief}\n\nAll ideas:\n{board}\n\n"
                f"The others' picks:\n{picks}\n\nPicks counted: {tally}.\n\n"
                f"You are the producer. Your own ideas are {letter[name_c]}1 and {letter[name_c]}2. Choose one idea "
                "to make: the one with the most picks, unless it clearly cannot be done with what the brief says; "
                "on a tie, choose an idea that is not yours, and never choose one of yours that has fewer picks "
                "than another. Say in one line why you chose it. Refer to ideas only by their ids (A1, B2 …), never by who pitched "
                "them. Write it up for the user with these parts, each short: " + ("採用案 (its id; you may add "
                "one other idea by id), タイトル案 (2), サムネの文言, 冒頭 15 秒, 構成 (4-6 parts with minutes that "
                "add up to the length the brief asks), 準備するもの, 見どころ / 撮れ高, 注意点, and last 次点 (two "
                "ideas not used in the chosen plan, one line each: id, title, what is good about it)" if ja else
                "chosen idea (its id), 2 title options, thumbnail text, first 15 seconds, outline (4-6 parts with "
                "minutes that add up to the length the brief asks), what to prepare, highlights, risks, and last "
                "runners-up (two ideas not used in the plan, one line each: id, title, what is good about it)") + ". Use headings and short lists.")
        trace.append({"agent": c.name, "task": "plan: decide"})
        say(head(name_c, c, "🎬"))
        # not streamed: the ids get their pitchers' names first
        text, problem = self._speak(c, system_for(name_c, c, "You chair the meeting as the producer."), task,
                                    sampling, tokens=PLAN_TOKENS)
        text = credit(text) if text else (f"(まとめられませんでした: {problem})" if ja else f"(no plan: {problem})")
        say(text + "\n")
        return {
            "id": f"chatcmpl-plan-{int(started * 1000)}",
            "object": "chat.completion",
            "created": int(started),
            "model": "conductor",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(out).strip()},
                         "finish_reason": "stop"}],
            "usage": {},
            "x_conductor": {"asked": trace, "handed_to": None, "seconds": round(time.time() - started, 2),
                            "plan": {"pitches": len(pitches), "reviews": len(reviews),
                                     "panel": [{"name": m.name, "model": n} for m, n in voices]}},
        }
