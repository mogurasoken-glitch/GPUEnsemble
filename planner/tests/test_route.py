"""route: easy turns to a small model, hard ones to a large one, both on the user's own PCs (after Fireworks Nexus)."""

import json
import threading
import unittest
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpuensemble_planner import route


class FakeServer:
    """A stand-in for llama-server or a paid API: records requests, answers a judge digit or a fixed reply."""

    def __init__(self, name: str, judge_digit: str = "2") -> None:
        self.name, self.judge_digit, self.requests = name, judge_digit, []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                judging = any("Reply with one digit" in str(m.get("content")) for m in body.get("messages", []))
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for word in ("a", "b"):
                        self.wfile.write(f"data: {json.dumps({'w': word, 'by': outer.name})}\n\n".encode())
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    return
                text = outer.judge_digit if judging else f"answer from {outer.name}"
                raw = json.dumps({"choices": [{"message": {"content": text}}], "by": outer.name}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def answers(self) -> list:
        return [r for r in self.requests if not any("Reply with one digit" in str(m.get("content"))
                                                    for m in r[2].get("messages", []))]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def post(url: str, body: dict, headers: dict | None = None):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.headers.get("X-GPUEnsemble-Route"), r.read().decode()


class HeuristicTest(unittest.TestCase):
    def test_greeting_is_easy(self):
        self.assertEqual(route.heuristic_score("こんにちは"), 1)
        self.assertEqual(route.heuristic_score("hello there"), 1)

    def test_hard_words_and_code_raise_the_score(self):
        self.assertGreaterEqual(route.heuristic_score("この関数の計算量を最適化して\n```python\ndef f(x):\n  return x\n```"), 4)

    def test_long_text_is_harder(self):
        self.assertGreater(route.heuristic_score("a " * 2000), route.heuristic_score("a b"))

    def test_score_stays_in_range(self):
        self.assertLessEqual(route.heuristic_score("prove " + "```def x: return 1``` " * 400), 5)
        self.assertEqual(route.heuristic_score(""), 1)


class TurnTest(unittest.TestCase):
    def test_openai_last_user_text(self):
        t = route.turn_of({"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "q1"},
                                        {"role": "assistant", "content": "a"},
                                        {"role": "user", "content": [{"type": "text", "text": "q2"}]}]}, False)
        self.assertEqual(t.text, "q2")
        self.assertFalse(t.follow_up)

    def test_tool_turns_are_follow_ups(self):
        self.assertTrue(route.turn_of({"messages": [{"role": "user", "content": "q"},
                                                    {"role": "tool", "content": "out"}]}, False).follow_up)
        self.assertTrue(route.turn_of({"messages": [{"role": "user", "content": "q"}, {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "x", "content": "out"}]}]}, True).follow_up)

    def test_same_conversation_same_key(self):
        a = route.turn_of({"system": "sys", "messages": [{"role": "user", "content": "q"}]}, True)
        b = route.turn_of({"system": "sys", "messages": [{"role": "user", "content": "q"},
                                                         {"role": "assistant", "content": "x"},
                                                         {"role": "user", "content": "more"}]}, True)
        self.assertEqual(a.key, b.key)

    def test_parse_score(self):
        self.assertEqual(route.parse_score(" 4\n"), 4)
        self.assertEqual(route.parse_score("Rating: 2"), 2)
        self.assertIsNone(route.parse_score("none"))
        self.assertIsNone(route.parse_score("9"))

    def test_clip_keeps_head_and_tail(self):
        out = route.clip("A" * 5000 + "Z" * 5000, 100)
        self.assertTrue(out.startswith("A") and out.endswith("Z") and len(out) < 200)


class RouterTest(unittest.TestCase):
    def make(self, score):
        return route.Router(route.Backend("local", "http://x"), route.Backend("strong", "http://y"),
                            threshold=2, ask=lambda b, t: score)

    def test_threshold(self):
        self.assertEqual(self.make(2).decide({"messages": [{"role": "user", "content": "q"}]}, False).side, "small")
        self.assertEqual(self.make(3).decide({"messages": [{"role": "user", "content": "q"}]}, False).side, "large")

    def test_heuristic_when_judge_fails(self):
        d = self.make(None).decide({"messages": [{"role": "user", "content": "こんにちは"}]}, False)
        self.assertEqual((d.side, d.reason), ("small", "heuristic"))

    def test_follow_up_goes_where_the_task_went(self):
        r = self.make(5)
        first = {"messages": [{"role": "user", "content": "fix the bug"}]}
        self.assertEqual(r.decide(first, True).side, "large")
        r.ask = lambda b, t: 1  # would say local now, but the agent is still on the same task
        tool = {"messages": first["messages"] + [{"role": "assistant", "content": [{"type": "tool_use", "id": "t"}]},
                                                 {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t"}]}]}
        d = r.decide(tool, True)
        self.assertEqual((d.side, d.reason), ("large", "follow-up"))

    def test_easy_model_goes_small(self):
        r = self.make(5)
        r.easy_models = ("tiny",)
        d = r.decide({"model": "my-tiny-model", "messages": [{"role": "user", "content": "q"}]}, True)
        self.assertEqual((d.side, d.reason), ("small", "easy-model"))
        self.assertEqual(self.make(5).decide({"model": "my-tiny-model", "messages": [{"role": "user", "content": "q"}]},
                                             True).side, "large")  # no easy models by default


class FrontTest(unittest.TestCase):
    def setUp(self):
        self.local = FakeServer("local", judge_digit="2")
        self.strong = FakeServer("strong")
        self.router = route.Router(route.Backend("local", self.local.url),
                                   route.Backend("strong", self.strong.url, model="big"))
        self.front = route.Front(("127.0.0.1", 0), self.router, route.Stats(None)).start()
        self.url = f"http://127.0.0.1:{self.front.server_address[1]}"

    def tearDown(self):
        self.front.shutdown()
        self.front.server_close()
        self.local.close()
        self.strong.close()

    def test_easy_turn_answered_by_the_small_model(self):
        how, out = post(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]},
                        {"Authorization": "Bearer client-key"})
        self.assertTrue(how.startswith("small;score=2;reason=judge"))
        self.assertIn("answer from local", out)
        path, headers, _ = self.local.answers()[0]
        self.assertNotIn("Authorization", headers)
        self.assertEqual(self.strong.requests, [])

    def test_hard_turn_goes_large_with_its_model_and_no_key(self):
        self.local.judge_digit = "5"
        how, out = post(self.url + "/v1/messages", {"model": "x", "max_tokens": 10,
                                                    "messages": [{"role": "user", "content": "prove it"}]},
                        {"x-api-key": "client-key", "anthropic-version": "2023-06-01"})
        self.assertTrue(how.startswith("large;score=5"))
        path, headers, body = self.strong.requests[0]
        self.assertEqual(path, "/v1/messages")
        self.assertNotIn("x-api-key", {k.lower() for k in headers})
        self.assertEqual(headers.get("anthropic-version"), "2023-06-01")
        self.assertEqual(body["model"], "big")

    def test_stream_passes_through(self):
        how, out = post(self.url + "/v1/chat/completions",
                        {"stream": True, "messages": [{"role": "user", "content": "hi"}]})
        self.assertIn('"w": "a"', out)
        self.assertIn("[DONE]", out)

    def test_small_down_falls_back_to_large(self):
        self.local.close()
        self.router.judge = "heuristic"
        how, out = post(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        self.assertTrue(how.startswith("large;"))
        self.assertIn("answer from strong", out)

    def test_stats(self):
        post(self.url + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
        with urllib.request.urlopen(self.url + route.STATS_PATH, timeout=5) as r:
            stats = json.loads(r.read())
        self.assertEqual(stats["counts"].get("small"), 1)

    def test_url_with_v1_prefix(self):
        self.assertEqual(route.Backend("s", "http://pc:8080/v1").path("/v1/chat/completions"), "/v1/chat/completions")
        self.assertEqual(route.Backend("s", "http://pc:8080").path("/v1/messages"), "/v1/messages")


class ThinkTest(unittest.TestCase):
    def test_side_sets_thinking_unless_the_request_does(self):
        self.assertEqual(route.Backend("s", "http://x", think="off").apply({})["chat_template_kwargs"],
                         {"enable_thinking": False})
        self.assertEqual(route.Backend("l", "http://x", think="low").apply({})["chat_template_kwargs"],
                         {"reasoning_effort": "low"})
        mine = {"chat_template_kwargs": {"enable_thinking": True}}
        self.assertEqual(route.Backend("s", "http://x", think="off").apply(dict(mine)), mine)
        self.assertNotIn("chat_template_kwargs", route.Backend("l", "http://x").apply({}))


class LocalOnlyTest(unittest.TestCase):
    """No cloud AI (2026-12-21): both sides must be the user's own PCs."""

    def test_own_pcs_pass(self):
        for url in ("http://127.0.0.1:8080", "http://localhost:8080", "http://192.168.10.2:8080",
                    "http://100.101.102.103:8080", "http://desktop-abc123:8080", "http://pc.tail1234.ts.net:8080",
                    "127.0.0.1:8091"):
            self.assertIsNone(route.local_only(url, resolve=lambda h: [h]), url)

    def test_cloud_refused(self):
        self.assertIsNotNone(route.local_only("https://api.anthropic.com"))
        self.assertIsNotNone(route.local_only("http://api.example.com", resolve=lambda h: ["93.184.216.34"]))
        self.assertIsNotNone(route.local_only("http://8.8.8.8:8080", resolve=lambda h: [h]))


if __name__ == "__main__":
    unittest.main()
