import json
import os
import random
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpuensemble_planner import handoff
from gpuensemble_planner.handoff import Backend, Front, Handoff, Sizes, Store

CONTEXT = 2048  # Sizes: trigger 1536, keep 512, memo 512
CHARS_PER_TOKEN = 4


class FakeLlama:
    """llama-server's endpoints that the handoff layer uses: a token is 4 characters of the prompt,
    and the prompt is the messages one after another."""

    def __init__(self, n_ctx: int = CONTEXT) -> None:
        self.chats: list[dict] = []  # answered chat requests (not memo requests)
        self.memos: list[dict] = []  # memo requests
        self.fail_memo = False
        self.cut = False  # the memo stops at max_tokens in the middle of a line
        self.n_ctx = n_ctx
        fake = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def send(self, code, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                if self.path == "/props":
                    self.send(200, {"default_generation_settings": {"n_ctx": fake.n_ctx}})
                else:
                    self.send(200, b"<html>llama-server's own page</html>", "text/html")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/apply-template":
                    prompt = "".join(f"<{m['role']}>{handoff.text_of(m.get('content'))}" for m in body["messages"])
                    self.send(200, {"prompt": prompt})
                elif self.path == "/tokenize":
                    self.send(200, {"tokens": list(range(len(body["content"]) // CHARS_PER_TOKEN))})
                elif body["messages"][0]["content"] in [*handoff.SUMMARY_SYSTEM.values(), *handoff.DIGEST_SYSTEM.values()]:
                    fake.memos.append(body)
                    if fake.fail_memo:
                        self.send(500, {"error": "no"})
                        return
                    self.send(200, {"choices": [{"message": {"content": f"<think>x</think>MEMO{len(fake.memos)}"
                                                                     + ("\n- cut in the mid" if fake.cut else "")},
                                                 "finish_reason": "length" if fake.cut else "stop"}]})
                else:
                    fake.chats.append(body)
                    if body.get("stream"):
                        data = (b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n' b"data: [DONE]\n\n")
                        self.send(200, data, "text/event-stream")
                    else:
                        self.send(200, {"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def chat(turns: int, size: int = 400, japanese: bool = False) -> list[dict]:
    """A chat of ``turns`` questions and answers of ``size`` characters each (100 tokens), and a last question."""
    word = "あ" if japanese else "a"
    messages = [{"role": "system", "content": "be kind"}]
    for i in range(turns):
        messages.append({"role": "user", "content": f"q{i} " + word * size})
        # (letters that do not repeat: one letter 400 times would be cut as a runaway answer, see runaway)
        rnd = random.Random(i)
        messages.append({"role": "assistant", "content": f"a{i} " + "".join(rnd.choice("bcdefg") for _ in range(size))})
    messages.append({"role": "user", "content": "last question"})
    return messages


class SizesTest(unittest.TestCase):
    def test_follow_the_context(self):
        s = Sizes.for_context(8192)
        self.assertEqual((s.trigger_tokens, s.keep_recent_tokens, s.summary_max_tokens), (6144, 2048, 1024))
        self.assertLessEqual(s.summary_chunk_tokens + 2 * s.summary_max_tokens + 1024, 8192)
        # the 4090 PC's proxy, with its 131072 tokens: memo 4096, chunks of 70000
        s = Sizes.for_context(131072)
        self.assertEqual((s.trigger_tokens, s.summary_max_tokens, s.summary_chunk_tokens), (98304, 4096, 70000))

    def test_language(self):
        self.assertEqual(handoff.language_of(chat(1, japanese=True)), "ja")
        self.assertEqual(handoff.language_of(chat(1)), "en")
        self.assertEqual(handoff.short(98304), "98K")
        self.assertEqual(handoff.short(1536), "1.5K")


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.llama = FakeLlama()
        self.addCleanup(self.llama.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(os.path.join(tmp.name, "handoff"))
        self.h = Handoff(Backend("127.0.0.1", self.llama.port), self.store, 8192)

    def test_short_chat_is_left_alone(self):
        payload = {"messages": chat(3)}
        out, info = self.h.prepare(payload)
        self.assertIs(out, payload)
        self.assertIsNone(info)
        self.assertEqual(self.h.sizes().context, CONTEXT)  # llama-server's own context, smaller than --ctx

    def test_long_chat_is_summarized_and_the_memo_reused(self):
        messages = chat(20)  # ~4000 tokens > 1536
        out, info = self.h.prepare({"messages": messages, "stream": True})
        self.assertEqual(info["handoff"], "new")
        self.assertEqual(info["lang"], "en")
        sent = out["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertTrue(sent[0]["content"].startswith("be kind\n\n# Handoff memo"))
        # the last of the memo requests (one per chunk of the chat) is the memo; the thinking is left out
        self.assertTrue(sent[0]["content"].endswith(f"MEMO{len(self.llama.memos)}"))
        self.assertEqual(sent[-1], messages[-1])
        self.assertEqual(sent[1]["role"], "user")  # the cut is before a user's message
        self.assertLessEqual(info["prompt_tokens_after"], 512 + 200)
        self.assertTrue(out["stream"])
        asked = len(self.llama.memos)
        self.assertGreater(asked, 1)  # the summarized part is longer than one memo request takes
        self.assertIn("MEMO1", self.llama.memos[1]["messages"][1]["content"])  # each chunk builds on the last
        memo_request = self.llama.memos[0]["messages"][1]["content"]
        self.assertIn("q0 ", memo_request)
        self.assertEqual(self.llama.memos[0]["max_tokens"], 512)
        self.assertIn("384", memo_request)  # asked for less than it may write, so that it ends the memo
        # the next question of the same chat: the memo is reused, nothing is summarized again
        longer = messages + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "and?"}]
        out2, info2 = self.h.prepare({"messages": longer})
        self.assertEqual(info2["handoff"], "reused")
        self.assertEqual(out2["messages"][0], sent[0])
        self.assertEqual(out2["messages"][-1]["content"], "and?")
        self.assertEqual(len(self.llama.memos), asked)

    def test_the_memo_grows_with_the_chat(self):
        messages = chat(20)
        self.h.prepare({"messages": messages})
        first = len(self.llama.memos)
        more = list(messages)
        for i in range(20, 40):
            more += [{"role": "assistant", "content": "c" * 400}, {"role": "user", "content": f"q{i} " + "d" * 400}]
        out, info = self.h.prepare({"messages": more})
        self.assertEqual(info["handoff"], "new")
        self.assertGreater(len(self.llama.memos), first)
        # the old memo goes into the new one
        self.assertIn(f"MEMO{first}\n", self.llama.memos[first]["messages"][1]["content"])
        self.assertTrue(out["messages"][0]["content"].endswith(f"MEMO{len(self.llama.memos)}"))

    def test_a_memo_cut_off_at_its_limit_leaves_out_the_broken_line(self):
        self.llama.cut = True
        out, _ = self.h.prepare({"messages": chat(20)})
        self.assertTrue(out["messages"][0]["content"].endswith(f"MEMO{len(self.llama.memos)}"))

    def test_one_message_too_long_by_itself_is_rewritten_shorter(self):
        # "request (14699 tokens) exceeds the available context size (8192 tokens)": a pasted document
        doc = "以下の文書を要約して。" + "とても長い文書の本文です。" * 900  # ~3000 tokens > 1536
        payload = {"messages": [{"role": "system", "content": "be kind"}, {"role": "user", "content": doc}],
                   "stream": True}
        out, info = self.h.prepare(payload)
        self.assertEqual(info["handoff"], "digest")
        self.assertEqual(info["digested_messages"], 1)
        self.assertLessEqual(info["prompt_tokens_after"], 1536)
        sent = out["messages"]
        self.assertEqual(sent[0], payload["messages"][0])
        self.assertTrue(sent[1]["content"].startswith("（このメッセージは長すぎて一度に読めないため"))
        self.assertTrue(sent[1]["content"].endswith(f"MEMO{len(self.llama.memos)}"))
        self.assertGreater(len(self.llama.memos), 1)  # read in chunks, each building on the last
        self.assertIn("原文のまま残す", self.llama.memos[0]["messages"][1]["content"])
        self.assertIn("長すぎるメッセージ", handoff.done_note(info))
        # asked again (the answer was stopped, or the page sends it again): the summary is reused
        asked = len(self.llama.memos)
        self.h.prepare(payload)
        self.assertEqual(len(self.llama.memos), asked)

    def test_a_long_chat_ending_in_a_long_message(self):
        messages = chat(20)
        messages[-1] = {"role": "user", "content": "please read: " + "x" * 12000}  # ~3000 tokens alone
        out, info = self.h.prepare({"messages": messages})
        self.assertEqual(info["handoff"], "new")
        self.assertEqual(info["digested_messages"], 1)
        self.assertLessEqual(info["prompt_tokens_after"], 1536)
        self.assertTrue(out["messages"][-1]["content"].startswith("(This message was too long"))

    def test_japanese_chat_gets_the_japanese_memo(self):
        out, info = self.h.prepare({"messages": chat(20, size=400, japanese=True)})
        self.assertEqual(info["lang"], "ja")
        self.assertIn("引き継ぎメモ", self.llama.memos[0]["messages"][1]["content"])
        self.assertIn("これまでの会話の引き継ぎメモ", out["messages"][0]["content"])
        self.assertIn("文脈が約", handoff.done_note(info))

    def test_an_error_lets_the_request_go_on_unchanged(self):
        self.llama.fail_memo = True
        payload = {"messages": chat(20)}
        logged = []
        self.h.log = logged.append
        out, info = self.h.prepare_waiting(payload, lambda: None, lambda: None)
        self.assertIs(out, payload)
        self.assertEqual(info, {"handoff": "error"})
        self.assertTrue(logged and "error" in logged[0])

    def test_a_slow_memo_says_so_and_keeps_the_connection(self):
        said = []
        payload = {"messages": chat(20)}
        real = self.h.prepare

        def slow(p):
            import time
            time.sleep(0.3)
            return real(p)

        self.h.prepare = slow
        out, info = self.h.prepare_waiting(payload, lambda: said.append("wait"), lambda: said.append("tick"),
                                           first_wait=0.05, tick=0.1)
        self.assertEqual(info["handoff"], "new")
        self.assertEqual(said[0], "wait")
        self.assertIn("tick", said)

    def test_old_memos_are_removed(self):
        store = Store(self.store.dir, keep=3)
        for i in range(5):
            store.put(f"k{i}", {"summary": str(i)})
            os.utime(store.dir / f"k{i}.json", (i, i))
        store.put("k5", {"summary": "5"})
        self.assertEqual(sorted(p.stem for p in store.dir.glob("*.json")), ["k3", "k4", "k5"])


class FrontTest(unittest.TestCase):
    def setUp(self):
        self.llama = FakeLlama()
        self.addCleanup(self.llama.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        h = Handoff(Backend("127.0.0.1", self.llama.port), Store(os.path.join(tmp.name, "h")), 8192)
        self.front = Front(("127.0.0.1", 0), ("127.0.0.1", self.llama.port), h).start()
        self.addCleanup(self.front.close)
        self.url = f"http://127.0.0.1:{self.front.server_address[1]}"

    def post(self, body: dict):
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.headers, r.read().decode()

    def test_everything_else_passes_through(self):
        with urllib.request.urlopen(self.url + "/", timeout=5) as r:
            self.assertIn("llama-server's own page", r.read().decode())
        with urllib.request.urlopen(self.url + handoff.HEALTH_PATH, timeout=5) as r:
            self.assertEqual(json.loads(r.read()), {"status": "ok", "backend": f"127.0.0.1:{self.llama.port}",
                                                    "handoff": True, "trigger_tokens": 1536})

    def test_a_chat_page_of_its_own_for_a_server_without_one(self):
        # gpue-server has no chat page: the proxy answers GET / itself, with or without the handoff
        from gpuensemble_planner import enginepage
        for h in (self.front.handoff, None):
            front = Front(("127.0.0.1", 0), ("127.0.0.1", self.llama.port), h, page=enginepage.PAGE).start()
            self.addCleanup(front.close)
            url = f"http://127.0.0.1:{front.server_address[1]}"
            for path in ("/", "/index.html", "/?x=1"):
                with urllib.request.urlopen(url + path, timeout=5) as r:
                    text = r.read().decode()
                    self.assertEqual(r.headers["Content-Type"], "text/html; charset=utf-8")
                self.assertIn("<title>GPUEnsemble Chat</title>", text)
                self.assertIn("/v1/chat/completions", text)
                self.assertNotIn("/conductor/", text)  # (the concerto page's look, not its team)
                self.assertNotIn("__STYLE__", text)
            # everything else still goes to the server behind
            with urllib.request.urlopen(url + "/props", timeout=5) as r:
                self.assertEqual(json.loads(r.read())["default_generation_settings"]["n_ctx"], self.llama.n_ctx)
            req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps({"messages": chat(2)}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                self.assertEqual(json.loads(r.read())["choices"][0]["message"]["content"], "ok")

    def test_a_short_chat_goes_as_it_is(self):
        body = {"messages": chat(2)}
        headers, text = self.post(body)
        self.assertEqual(json.loads(text)["choices"][0]["message"]["content"], "ok")
        self.assertEqual(self.llama.chats, [body])
        self.assertIsNone(headers.get("X-GPUEnsemble-Handoff"))

    def test_a_long_chat_is_carried_on_and_the_chat_is_told(self):
        headers, text = self.post({"messages": chat(20), "stream": True})
        self.assertEqual(headers["X-GPUEnsemble-Handoff"], "new")
        self.assertIn("summarized and carried over into a fresh context", text)
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))
        sent = self.llama.chats[0]["messages"]
        self.assertTrue(sent[0]["content"].endswith(f"MEMO{len(self.llama.memos)}"))
        self.assertLess(len(sent), len(chat(20)))


class GatewayTest(unittest.TestCase):
    """The conductor's gateway asks the handoff layer before the team sees the chat."""

    def test_gateway_uses_the_handoff(self):
        from gpuensemble_planner import conductor

        def free():
            return handoff.free_port()

        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0", "port": free()},
                                  "agents": [{"role": "code", "model": "m", "gpu": "CUDA1"}]}, base_port=free())
        seen = []

        def post(port, body):
            seen.append(body["messages"])
            return {"choices": [{"message": {"role": "assistant", "content": "hello"}}]}

        class Short:
            def prepare_waiting(self, request, on_wait, on_tick):
                on_wait()
                return dict(request, messages=[{"role": "user", "content": "shortened"}]), {
                    "handoff": "new", "prompt_tokens_before": 7000, "prompt_tokens_after": 1500, "lang": "en"}

        o = conductor.Orchestra(t, post=post)
        port = free()
        gw = conductor.make_gateway(o, "127.0.0.1", port, handoff=Short())
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        try:
            for stream in (False, True):
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                             data=json.dumps({"messages": [{"role": "user", "content": "long"}],
                                                              "stream": stream}).encode(),
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as r:
                    text = r.read().decode()
                self.assertEqual(seen[-1][-1]["content"], "shortened")
                if stream:
                    self.assertIn("The conversation has grown long", text)
                    self.assertIn("now about 1.5K tokens", text)
        finally:
            gw.shutdown()
            gw.server_close()


if __name__ == "__main__":
    unittest.main()
