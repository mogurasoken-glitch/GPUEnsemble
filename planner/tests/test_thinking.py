import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from gpuensemble_planner import cadenza, conductor, handoff, thinking


class Strict(BaseHTTPRequestHandler):
    """A llama-server whose template refuses enable_thinking together with reasoning_effort (Qwen4's)."""
    bodies: list = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Strict.bodies.append(body)
        kwargs = body.get("chat_template_kwargs") or {}
        if "enable_thinking" in kwargs and "reasoning_effort" in kwargs:
            raw = b'{"error":{"code":500,"message":"Conflicting thinking settings: enable_thinking=false with reasoning_effort=low"}}'
            self.send_response(500)
        elif body.get("stream"):
            raw = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n'
            self.send_response(200)
        else:
            raw = json.dumps({"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


class ThinkingTest(unittest.TestCase):
    def setUp(self):
        thinking._strict.clear()
        Strict.bodies = []
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Strict)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        thinking._strict.clear()

    def test_without_effort(self):
        self.assertEqual(thinking.without_effort(dict(thinking.OFF, x=1)),
                         {"x": 1, "chat_template_kwargs": {"enable_thinking": False}})
        self.assertIsNone(thinking.without_effort({"chat_template_kwargs": {"reasoning_effort": "low"}}))
        self.assertIsNone(thinking.without_effort({}))

    def test_cadenza_ask_retries_once_then_remembers(self):
        ask = cadenza.llama_ask(self.port)
        self.assertEqual(ask([{"role": "user", "content": "x"}], 10), "ok")
        self.assertEqual(len(Strict.bodies), 2)
        self.assertEqual(ask([{"role": "user", "content": "x"}], 10), "ok")
        self.assertEqual(len(Strict.bodies), 3)  # the second request went out without reasoning_effort at once
        self.assertNotIn("reasoning_effort", Strict.bodies[-1]["chat_template_kwargs"])

    def test_conductor_post_and_stream(self):
        out = conductor.post_json(self.port, dict(thinking.OFF, messages=[]))
        self.assertEqual(out["choices"][0]["message"]["content"], "ok")
        thinking._strict.clear()
        chunks = list(conductor.stream_json(self.port, dict(thinking.OFF, messages=[], stream=True)))
        self.assertEqual(chunks[0]["choices"][0]["delta"]["content"], "hi")

    def test_handoff_backend_write(self):
        self.assertEqual(handoff.Backend("127.0.0.1", self.port).write("s", "u", 10), "ok")

    def test_other_errors_are_not_retried(self):
        calls = []

        def fail(body):
            calls.append(body)
            raise OSError("out of memory")
        with self.assertRaises(OSError):
            thinking.send("x", dict(thinking.OFF), fail, lambda e: False)
        self.assertEqual(len(calls), 1)
        self.assertFalse(thinking.refused(500, "out of memory"))
        self.assertFalse(thinking.refused(404, "thinking"))
        self.assertTrue(thinking.refused(500, "Conflicting thinking settings"))


if __name__ == "__main__":
    unittest.main()
