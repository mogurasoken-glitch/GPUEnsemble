import json
import pathlib
import random
import os
import tempfile
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from gpuensemble_planner import conductor, handoff, preview, runaway
from gpuensemble_planner.handoff import Front


def gpt2(text: str) -> str:
    """``text`` as GPT-2's byte-level BPE writes it in a vocabulary."""
    enc = {b: c for c, b in runaway._byte_decoder().items()}
    return "".join(enc[b] for b in text.encode("utf-8"))


def feed_all(pieces) -> tuple[str, int] | None:
    w = runaway.Watch()
    for p in pieces:
        if w.feed(p):
            break
    return w.found


class BlurTest(unittest.TestCase):
    def watch(self, text, blur=True):
        w = runaway.Watch(blur=blur)
        for i in range(0, len(text), 7):
            if w.feed(text[i:i + 7]):
                break
        return w.found

    def test_variants_of_a_word_are_found_only_in_a_continuation(self):
        pick = random.Random(1)
        text = "そうですね。" + "".join(pick.choice(DRIFT) for _ in range(600))
        self.assertIsNone(runaway.repeated_end(text))
        self.assertIsNone(self.watch(text, blur=False))
        found = self.watch(text)
        self.assertIsNotNone(found)
        self.assertEqual(found[1], 0)
        self.assertIn("似た言葉", runaway.note(found, "ja"))

    def test_ordinary_text_is_left_alone(self):
        prose = pathlib.Path(runaway.__file__).read_text(encoding="utf-8")[:6000]
        nums = ", ".join(f"item{i}" for i in range(800))
        table = "".join(f"| {i} | GPU {i % 7} | {i * 3.1:.1f} tok/s |\n" for i in range(200))
        code = "```\n" + "".join(f"x{i} = load(rows[{i}])\n" for i in range(300)) + "```\n"
        for text in (prose, nums, table, code):
            self.assertIsNone(self.watch(text), text[:40])


class RepeatTest(unittest.TestCase):
    def test_one_word_over_and_over_is_found(self):
        found = feed_all(["答えは"] + [" Furthermore"] * 40)
        self.assertIsNotNone(found)
        self.assertEqual(found[0].strip(), "Furthermore")
        self.assertGreaterEqual(found[1], runaway.SHORT_TIMES)
        # found soon enough: not long after the minimum
        w = runaway.Watch()
        for i in range(100):
            if w.feed(" the"):
                break
        self.assertLess(i, 60)

    def test_a_sentence_over_and_over_is_found(self):
        line = "この方法では、古いカードでも十分に動かすことができますし、新しいカードを買う必要もありません。\n"
        self.assertIsNone(feed_all([line] * (runaway.LONG_TIMES - 1)))
        self.assertIsNotNone(feed_all([line] * runaway.LONG_TIMES))

    def test_ordinary_answers_are_left_alone(self):
        prose = ("GPUEnsemble は複数の GPU の VRAM をまとめて一つの大きなモデルを動かします。" * 1
                 + "The planner splits the layers by memory bandwidth, then starts llama-server. ") * 3
        self.assertIsNone(feed_all(list(prose)))
        for text in ("-" * 400, "=" * 400, "0, " * 200, "| --- " * 100, "😂" * 300, "...." * 100,
                     "ha" * 10, "とても" * 5, "very " * 10):
            self.assertIsNone(runaway.repeated_end(text), text[:20])

    def test_code_blocks_get_more_room(self):
        body = "    x = x + 1\n" * 30
        code = "Here is the loop:\n```python\n" + body
        self.assertIsNone(feed_all([code]))
        self.assertIsNotNone(runaway.repeated_end(body))  # (outside a code block it would stop)
        # after the block closes, the normal counts come back
        self.assertIsNotNone(feed_all([code + "```\n"] + [" again"] * 40))
        # a fence split across two pieces is still one fence
        self.assertIsNone(feed_all(["text\n``", "`python\n", body]))

    def test_stream_watch_reads_content_and_reasoning(self):
        w = runaway.StreamWatch()
        for _ in range(60):
            w.chunk({"choices": [{"delta": {"reasoning_content": " wait"}}]})
        self.assertEqual(w.found[0], " wait")
        w = runaway.StreamWatch()
        w.chunk({"choices": [{"delta": {"content": "short answer"}}]})
        self.assertIsNone(w.found)

    def test_note(self):
        self.assertIn("「Furthermore」が 40 回", runaway.note((" Furthermore ", 40), "ja"))
        self.assertIn('"x" 13 times', runaway.note(("x", 13), "en"))

    def test_sse_reader_keeps_partial_events(self):
        r = runaway.SSEReader()
        whole, chunks = r.feed(b'data: {"a": 1}\n\ndata: {"b"')
        self.assertEqual(whole, b'data: {"a": 1}\n\n')
        self.assertEqual(chunks, [{"a": 1}])
        whole, chunks = r.feed(b': 2}\n\ndata: [DONE]\n\n')
        self.assertEqual(chunks, [{"b": 2}])
        self.assertEqual(r.rest(), b"")


class ForeignTest(unittest.TestCase):
    def test_characters(self):
        for ch in "这们说吗语为过让问题么說한국":
            self.assertTrue(runaway.is_foreign_char(ch), ch)
        for ch in "日本語説明個話嘛个あア、。A1髙﨑":
            self.assertFalse(runaway.is_foreign_char(ch), ch)

    def test_vocabulary_gpt2(self):
        vocab = [gpt2(t) for t in ["hello", " 日本", "这个", " 我们", "說", "한국어", "語"]]
        vocab.append(gpt2("说")[:2])  # a piece of a character: shared, never banned
        self.assertEqual(runaway.foreign_ids(vocab, "gpt2"), [2, 3, 4, 5])  # 說: traditional, not in JIS

    def test_vocabulary_sentencepiece(self):
        vocab = ["<0xE8>", "▁日本", "▁这", "hello", "们"]
        self.assertEqual(runaway.foreign_ids(vocab, "llama"), [2, 4])
        self.assertEqual(runaway.foreign_ids(vocab, "bert"), [])

    def test_which_chats_get_the_ban(self):
        t = handoff.text_of

        def ask(text, system="be kind"):
            return [{"role": "system", "content": system}, {"role": "user", "content": text}]
        self.assertTrue(runaway.wants_ban(ask("古いGPUはアリですか？"), t))
        self.assertFalse(runaway.wants_ban(ask("Are old GPUs fine?"), t))
        self.assertFalse(runaway.wants_ban(ask("「谢谢」はどういう意味ですか"), t))  # the user wrote Chinese
        self.assertFalse(runaway.wants_ban(ask("これを中国語に訳して"), t))
        self.assertFalse(runaway.wants_ban(ask("韓国語で挨拶を教えて"), t))
        self.assertFalse(runaway.wants_ban(ask("こんにちは", system="Answer in Chinese."), t))

    def test_apply(self):
        f = runaway.ForeignTokens.of([5, 9])
        body = {"messages": [{"role": "user", "content": "こんにちは"}]}
        self.assertEqual(f.apply(body, handoff.text_of)["logit_bias"], [[5, -100.0], [9, -100.0]])
        self.assertNotIn("logit_bias", body)
        own = dict(body, logit_bias={"1": -5})  # the client's own bias is left as it is
        self.assertIs(f.apply(own, handoff.text_of), own)
        en = {"messages": [{"role": "user", "content": "hello"}]}
        self.assertIs(f.apply(en, handoff.text_of), en)
        self.assertIs(runaway.ForeignTokens(None).apply(body, handoff.text_of), body)

    def test_read_from_a_gguf_file(self):
        import struct
        tokens = [gpt2(t) for t in ["a", "这", "日本"]]

        def s(x: str) -> bytes:
            b = x.encode()
            return struct.pack("<Q", len(b)) + b
        kv = [(s("general.architecture") + struct.pack("<I", 8) + s("qwen4")),
              (s("tokenizer.ggml.model") + struct.pack("<I", 8) + s("gpt2")),
              (s("tokenizer.ggml.tokens") + struct.pack("<II", 9, 8) + struct.pack("<Q", len(tokens))
               + b"".join(s(t) for t in tokens))]
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "m.gguf")
            with open(path, "wb") as fh:
                fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kv)) + b"".join(kv))
            f = runaway.ForeignTokens(path)
            self.assertTrue(f.ready.wait(5))
            self.assertEqual(f.ids, [1])
            bad = runaway.ForeignTokens(os.path.join(d, "missing.gguf"))
            self.assertTrue(bad.ready.wait(5))
            self.assertEqual(bad.ids, [])


DRIFT = ["にゃー", "にゃ〜ん", "んゃあ", "にゃーん", "にゃ", "！", "、", "にゃっ"]


class LoopingLlama:
    """A llama-server whose streamed answer repeats one word until the connection closes."""

    def __init__(self, word: str = " Furthermore", times: int = 5000, again: bool = False,
                 lead: str = "古い GPU でも十分に動きます。", drift: bool = False) -> None:
        self.bodies: list[dict] = []
        self.again = again or drift  # the continuation runs away too
        self.drift = drift  # ... into small variants of the word (as with DRY), not exact copies
        self.sent = 0
        self.closed = threading.Event()
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def log_message(self, *a):
                pass

            def do_POST(self):
                fake.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                body = fake.bodies[-1]
                # a continuation: the answer so far as the last message, or followed by the turn asking to go on
                continuing = len(body["messages"]) > 1 and "assistant" in (body["messages"][-1]["role"], body["messages"][-2]["role"])
                try:
                    self.wfile.write(b'data: {"choices":[{"index":0,"delta":{"role":"assistant"}}]}\n\n')
                    first = "続きを書きます。" if continuing else lead
                    if first:
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": first}}]},
                                                                ensure_ascii=False).encode() + b"\n\n")
                    pick = random.Random(7)
                    for _ in range(0 if continuing and not fake.again else times):
                        piece = pick.choice(DRIFT) if continuing and fake.drift else word
                        chunk = {"choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}]}
                        data = b"data: " + json.dumps(chunk).encode() + b"\n\n"
                        # split events across writes, as a real server's packets may be
                        self.wfile.write(data[:7])
                        self.wfile.flush()
                        self.wfile.write(data[7:])
                        self.wfile.flush()
                        fake.sent += 1
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    fake.closed.set()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class FrontTest(unittest.TestCase):
    def start(self, llama, foreign=None):
        self.addCleanup(llama.close)
        front = Front(("127.0.0.1", 0), ("127.0.0.1", llama.port), None, foreign=foreign).start()
        self.addCleanup(front.close)
        return f"http://127.0.0.1:{front.server_address[1]}"

    def post(self, url, body):
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode()

    def test_a_runaway_answer_is_stopped_with_a_note(self):
        llama = LoopingLlama()
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "古いGPUはアリ？"}], "stream": True})
        self.assertIn("自動で止めました", text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        events = [e for e in text.split("\n\n") if e.strip()]
        for e in events:  # every event whole: the page can read each one
            self.assertTrue(e.startswith("data: "), e[:40])
            if e != "data: [DONE]":
                json.loads(e[6:])
        self.assertTrue(llama.closed.wait(5))  # the model's work was stopped
        self.assertLess(llama.sent, 1000)

    def test_an_ordinary_stream_passes_unchanged(self):
        llama = LoopingLlama(word="ok ", times=5)
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertNotIn("stopped automatically", text)
        self.assertEqual(text.count('"ok "'), 5)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_japanese_chats_get_the_foreign_tokens_banned(self):
        llama = LoopingLlama(word="はい", times=1)
        url = self.start(llama, foreign=runaway.ForeignTokens.of([7, 8]))
        self.post(url, {"messages": [{"role": "user", "content": "こんにちは"}], "stream": True})
        self.post(url, {"messages": [{"role": "user", "content": "hello"}], "stream": True})
        self.assertEqual(llama.bodies[0]["logit_bias"], [[7, -100.0], [8, -100.0]])
        self.assertNotIn("logit_bias", llama.bodies[1])


class ResumeTest(unittest.TestCase):
    def start(self, llama):
        self.addCleanup(llama.close)
        front = Front(("127.0.0.1", 0), ("127.0.0.1", llama.port), None, resume=True).start()
        self.addCleanup(front.close)
        return f"http://127.0.0.1:{front.server_address[1]}"

    def post(self, url, body):
        req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.read().decode()

    def answer_of(self, text):
        """The answer as the chat page builds it: content pieces, with the end cut by x_runaway."""
        answer, notes = [], []
        for e in text.split("\n\n"):
            if not e.startswith("data: ") or e == "data: [DONE]":
                continue
            c = json.loads(e[6:])
            if c.get("x_runaway"):
                cut = c["x_runaway"]["cut"]
                answer = answer[:len(answer) - cut]
                notes.append(c["x_runaway"]["note"])
                continue
            for ch in c.get("choices") or []:
                answer.extend((ch.get("delta") or {}).get("content") or "")
        return "".join(answer), notes

    def test_the_repetition_is_cut_and_the_answer_goes_on(self):
        llama = LoopingLlama()
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "古いGPUはアリ？"}], "stream": True})
        answer, notes = self.answer_of(text)
        self.assertEqual(answer, "古い GPU でも十分に動きます。続きを書きます。")
        self.assertEqual(len(notes), 1)
        self.assertIn("続きを書き直しています", notes[0])
        self.assertNotIn("自動で止めました", text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        # the continuation: the answer so far as the unfinished last message, with DRY on
        cont = llama.bodies[1]
        self.assertEqual(cont["messages"][-1], {"role": "assistant", "content": "古い GPU でも十分に動きます。"})
        self.assertEqual(cont["dry_multiplier"], 0.8)
        self.assertTrue(llama.closed.wait(5))  # the first, runaway request was stopped

    def test_own_engine_is_asked_to_go_on_in_a_user_turn(self):
        # gpue-server cannot go on writing an unfinished assistant message: the answer so far is a finished
        # message, and a short user turn asks for the rest
        llama = LoopingLlama()
        self.addCleanup(llama.close)
        front = Front(("127.0.0.1", 0), ("127.0.0.1", llama.port), None, resume=True)
        front.resume_turn = True
        front.start()
        self.addCleanup(front.close)
        text = self.post(f"http://127.0.0.1:{front.server_address[1]}",
                         {"messages": [{"role": "user", "content": "古いGPUはアリ？"}], "stream": True})
        answer, notes = self.answer_of(text)
        self.assertEqual(answer, "古い GPU でも十分に動きます。続きを書きます。")
        self.assertEqual(len(notes), 1)
        cont = llama.bodies[1]
        self.assertEqual(cont["messages"][-2], {"role": "assistant", "content": "古い GPU でも十分に動きます。"})
        self.assertEqual(cont["messages"][-1], {"role": "user", "content": runaway.GO_ON["ja"]})
        self.assertNotIn("dry_multiplier", cont)

    def test_a_continuation_that_runs_away_again_is_stopped(self):
        llama = LoopingLlama(again=True)
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "古いGPUはアリ？"}], "stream": True})
        self.assertIn("自動で止めました", text)
        self.assertEqual(len(llama.bodies), 2)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))

    def test_a_continuation_that_drifts_into_variants_is_stopped(self):
        llama = LoopingLlama(drift=True)
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "古いGPUはアリ？"}], "stream": True})
        self.assertIn("似た言葉の繰り返し", text)
        self.assertEqual(len(llama.bodies), 2)
        self.assertTrue(llama.closed.wait(5))
        self.assertLess(llama.sent, 2000)

    def test_nothing_to_continue_from_is_only_stopped(self):
        llama = LoopingLlama(lead="")
        url = self.start(llama)
        text = self.post(url, {"messages": [{"role": "user", "content": "hi"}], "stream": True})
        self.assertIn("stopped automatically", text)
        self.assertEqual(len(llama.bodies), 1)

    def test_runs_in_the_history_are_cut_before_the_model_reads_them(self):
        llama = LoopingLlama(word="ok", times=1)
        url = self.start(llama)
        looped = "答えは" + " Furthermore" * 50 + "。"
        self.post(url, {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": looped},
                                     {"role": "user", "content": "q2"}], "stream": True})
        self.assertEqual(llama.bodies[0]["messages"][1]["content"], "答えは Furthermore。")
        self.assertEqual(llama.bodies[0]["messages"][0]["content"], "q")


class CollapseTest(unittest.TestCase):
    def test_runs_are_cut_to_one_piece(self):
        self.assertEqual(runaway.collapse("a" + " the" * 60 + " end"), ("a the end", 1))
        line = "この方法では、古いカードでも十分に動かすことができますし、新しいカードを買う必要もありません。\n"
        self.assertEqual(runaway.collapse("前置き\n" + line * 8)[0], "前置き\n" + line)

    def test_ordinary_text_and_code_stay(self):
        for text in ("-" * 400, "0, " * 200, "普通の文章です。" * 3, "```\n" + "    x = x + 1\n" * 30 + "```", "とても" * 5):
            self.assertEqual(runaway.collapse(text), (text, 0), text[:20])

    def test_history(self):
        msgs = [{"role": "user", "content": " the" * 60}, {"role": "assistant", "content": "x" + " the" * 60}]
        out, n = runaway.collapse_history(msgs)
        self.assertEqual((out[0]["content"], out[1]["content"], n), (" the" * 60, "x the", 1))  # the user's own text stays
        same = [{"role": "assistant", "content": "fine"}]
        self.assertIs(runaway.collapse_history(same)[0], same)


class MemoTest(unittest.TestCase):
    def test_a_memo_that_repeats_itself_is_written_again(self):
        class Backend:
            def __init__(self, texts):
                self.texts, self.temps = list(texts), []

            def write(self, system, user, max_tokens, temperature=0.3):
                self.temps.append(temperature)
                return self.texts.pop(0)
        good = "- 目的: 古い GPU で動かす"
        b = Backend(["- 目的:" + " GPU" * 80, good])
        h = handoff.Handoff(b, handoff.Store(tempfile.mkdtemp()), 8192)
        self.assertEqual(h.write_clean("s", "u", 100), good)
        self.assertEqual(b.temps, [0.3, 0.8])
        b = Backend(["- 目的:" + " GPU" * 80, "- 目的:" + " CPU" * 80])
        h = handoff.Handoff(b, handoff.Store(tempfile.mkdtemp()), 8192)
        self.assertEqual(h.write_clean("s", "u", 100), "- 目的: GPU")
        b = Backend([good])
        h = handoff.Handoff(b, handoff.Store(tempfile.mkdtemp()), 8192)
        self.assertEqual((h.write_clean("s", "u", 100), b.temps), (good, [0.3]))


class ConductorTest(unittest.TestCase):
    def setUp(self):
        p = mock.patch.object(preview, "CONCERTO", True)
        p.start()
        self.addCleanup(p.stop)

    def team(self):
        return conductor.parse_team({"conductor": {"model": "qwen3.5-9b", "gpu": "CUDA0"},
                                     "agents": [{"name": "code", "role": "code", "model": "qwen3.5-9b",
                                                 "gpu": "CUDA1"}]}, base_port=9000)

    def test_the_conductor_is_stopped_when_it_runs_away(self):
        closed = []

        def post_stream(port, body):
            try:
                for _ in range(5000):
                    yield {"choices": [{"index": 0, "delta": {"content": " word"}}]}
            finally:
                closed.append(True)
        o = conductor.Orchestra(self.team(), post=lambda p, b: {}, post_stream=post_stream)
        words = []
        out = o.answer({"messages": [{"role": "user", "content": "こんにちは"}]}, on_text=words.append)
        self.assertEqual(closed, [True])
        self.assertIn("自動で止めました", words[-1])
        self.assertLess(len(out["choices"][0]["message"]["content"]), 2000)

    def test_a_member_is_stopped_when_it_runs_away(self):
        def post_stream(port, body):
            for _ in range(5000):
                yield {"choices": [{"index": 0, "delta": {"content": " again"}}]}
        o = conductor.Orchestra(self.team(), post=lambda p, b: {}, post_stream=post_stream)
        words = []
        text, problem = o._ask(o.team.agents[0], "write it", {}, on_text=words.append)
        self.assertIsNone(problem)
        self.assertIn("stopped automatically", words[-1])
        self.assertLess(len(text), 2000)


if __name__ == "__main__":
    unittest.main()
