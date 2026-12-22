import dataclasses
import json
import os
import socket
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

from gpuensemble_planner import conductor, preview
from gpuensemble_planner.devices import GIB, Device, Host
from gpuensemble_planner.model import ModelProfile
from gpuensemble_planner.plan import make_plan


# Concerto mode is off in the public release (preview.py); these tests turn it on themselves.
_concerto = mock.patch.object(preview, "CONCERTO", True)


def setUpModule() -> None:
    _concerto.start()


def tearDownModule() -> None:
    _concerto.stop()

EXAMPLES = os.path.join(os.path.dirname(__file__), "..", "examples")


def team(**extra) -> conductor.Team:
    return conductor.parse_team({
        "conductor": {"model": "qwen3.5-9b", "gpu": "CUDA0"},
        "agents": [{"name": "code", "role": "code", "model": "qwen3.5-9b", "gpu": "CUDA1"},
                   {"name": "math", "role": "reasoning", "model": "gpt-oss-20b", "gpu": "CUDA2"}],
        **extra,
    }, base_port=9000)


def reply(content="", calls=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function",
                              "function": {"name": name, "arguments": json.dumps(args)}}
                             for i, (name, args) in enumerate(calls)]
    return {"choices": [{"message": msg}], "usage": {"total_tokens": 1}}


class Script:
    """A fake set of llama-servers: the conductor's replies in order, the agents echo their task."""

    def __init__(self, conductor_replies, agent_delay=0.0):
        self.replies = list(conductor_replies)
        self.agent_delay = agent_delay
        self.requests = []
        self.lock = threading.Lock()
        self.agent_times = []

    def __call__(self, port, body):
        with self.lock:
            self.requests.append((port, body))
        if port == 9000:
            with self.lock:
                return self.replies.pop(0)
        start = time.time()
        time.sleep(self.agent_delay)
        with self.lock:
            self.agent_times.append((start, time.time()))
        return reply(f"[{port}] " + body["messages"][-1]["content"])


class TeamFileTest(unittest.TestCase):
    def test_roles_fill_in_description_and_prompt(self):
        t = team()
        self.assertEqual([m.port for m in t.members], [9000, 9001, 9002])
        self.assertIn("code", t.agents[0].description.lower())
        self.assertIn("conductor", t.conductor.prompt)
        self.assertEqual(t.agents[1].label, "推論・計算")

    def test_example_file_reads(self):
        t = conductor.load_team(os.path.join(EXAMPLES, "team-e5.json"))
        self.assertEqual(t.conductor.gpu, "CUDA0")
        self.assertEqual(len(t.agents), 1)

    def test_mistakes_are_refused(self):
        base = {"conductor": {"model": "m", "gpu": "CUDA0"}}
        for data, words in [
            ({}, "conductor"),
            (dict(base, agents=[]), "at least one agent"),
            (dict(base, agents=[{"name": "x", "model": "m", "gpu": "CUDA1"}]), "role"),
            (dict(base, agents=[{"name": "Bad Name", "role": "code", "model": "m", "gpu": "CUDA1"}]), "lower-case"),
            (dict(base, agents=[{"role": "code", "model": "m", "gpu": "CUDA0"}]), "card of its own"),
            (dict(base, agents=[{"role": "code", "model": "m", "gpu": "CUDA1"},
                                {"role": "code", "model": "m", "gpu": "CUDA2"}]), "same name"),
            (dict(base, agents=[{"role": "code", "gpu": "CUDA1"}]), "model"),
        ]:
            with self.subTest(words=words):
                with self.assertRaises(ValueError) as e:
                    conductor.parse_team(data)
                self.assertIn(words, str(e.exception))


class SeatTest(unittest.TestCase):
    def test_each_member_alone_on_its_card_and_ram_is_shared(self):
        moe = ModelProfile.from_json_file(os.path.join(EXAMPLES, "qwen3-30b-a3b-q4_k_m.json"))
        devices = [Device("2080 Ti", 10 * GIB, 463e9, llama_device="CUDA0"),
                   Device("2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA1"),
                   Device("2080 SUPER b", 7 * GIB, 362e9, llama_device="CUDA2")]
        host = Host(ram_bytes=40 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
        seen = []

        def plan(model, devs, h, context):
            seen.append((devs, h.ram_bytes))
            return make_plan(model, devs, h, context=context)

        seats = conductor.seat_team(team(), devices, host, 8192, lambda name: (moe, None), plan)
        self.assertEqual([[d.llama_device for d in devs] for devs, _ in seen], [["CUDA0"], ["CUDA1"], ["CUDA2"]])
        # the second member sees what the first left of the RAM
        self.assertEqual(seen[1][1], 40 * GIB - seats[0].plan.cpu_bytes)
        self.assertGreater(seats[0].plan.cpu_bytes, 0)  # 17 GiB of model on a 10 GiB card
        self.assertIn("conductor", conductor.format_team(seats))

    def test_unknown_or_remote_card(self):
        devices = [Device("2080 Ti", 10 * GIB, 463e9, llama_device="CUDA0"),
                   Device("far", 20 * GIB, 800e9, rpc="10.0.0.2:50052")]
        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0"},
                                  "agents": [{"role": "code", "model": "m", "gpu": "far"}]})
        host = Host(ram_bytes=40 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9)
        with self.assertRaisesRegex(ValueError, "only lends its cards"):
            conductor.seat_team(t, devices, host, 8192, lambda n: (None, None), lambda *a, **k: None)
        with self.assertRaisesRegex(ValueError, "no card 'CUDA7'"):
            conductor.find_device("CUDA7", devices)


    def test_a_member_on_another_pc(self):
        local = Device("2080 Ti", 10 * GIB, 463e9, llama_device="CUDA0")
        far = Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0", rpc="100.64.0.20:50052", rpc_serve=True)
        devices = [local, far]
        # CUDA0 means this PC's card even when the other PC has a CUDA0 too
        self.assertIs(conductor.find_device("CUDA0", devices), local)
        for name in ("100.64.0.20", "100.64.0.20:50052", "remote", "RTX 4090"):
            self.assertIs(conductor.find_device(name, devices), far)
        moe = ModelProfile.from_json_file(os.path.join(EXAMPLES, "qwen3-30b-a3b-q4_k_m.json"))
        t = conductor.parse_team({"conductor": {"model": "qwen3.8-27b", "gpu": "remote"},
                                  "agents": [{"role": "code", "model": "qwen3.5-9b", "gpu": "CUDA0"}]})
        host = Host(ram_bytes=40 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9)
        asked = []
        seats = conductor.seat_team(t, devices, host, 8192, lambda n: (asked.append(n) or (moe, None)),
                                    lambda m, d, h, context: make_plan(m, d, h, context=context))
        self.assertEqual(asked, ["qwen3.5-9b"])  # nothing is read or downloaded here for the other PC
        self.assertTrue(seats[0].remote)
        self.assertIsNone(seats[0].plan)
        self.assertIn("on the other PC", conductor.format_team(seats))
        bad = conductor.parse_team({"conductor": {"model": "x.gguf", "gpu": "remote"},
                                    "agents": [{"role": "code", "model": "m", "gpu": "CUDA0"}]})
        with self.assertRaisesRegex(ValueError, "catalog id"):
            conductor.seat_team(bad, devices, host, 8192, lambda n: (moe, None), lambda *a, **k: None)


class OrchestraTest(unittest.TestCase):
    def ask(self, script, **request):
        o = conductor.Orchestra(team(), post=script)
        return o.answer({"messages": [{"role": "user", "content": "hi"}], **request}), o

    def test_conductor_answers_by_itself(self):
        s = Script([reply("hello")])
        out, _ = self.ask(s, temperature=0.2)
        self.assertEqual(out["choices"][0]["message"]["content"], "hello")
        self.assertEqual(out["x_conductor"]["asked"], [])
        port, body = s.requests[0]
        self.assertEqual([t["function"]["name"] for t in body["tools"]], ["ask_code", "ask_math"])
        self.assertEqual(body["temperature"], 0.2)
        self.assertEqual(body["messages"][0]["role"], "system")

    def test_the_users_language_reaches_the_conductor_and_the_agents(self):
        self.assertEqual(conductor.language_of([{"role": "user", "content": "間取り図を描いて"}]), "Japanese")
        self.assertEqual(conductor.language_of([{"role": "user", "content": "안녕하세요"}]), "Korean")
        self.assertIsNone(conductor.language_of([{"role": "user", "content": "hi"}]))
        # the last question counts, in OpenAI content parts too
        self.assertIsNone(conductor.language_of([{"role": "user", "content": "日本の首都は？"},
                                                 {"role": "assistant", "content": "東京"},
                                                 {"role": "user", "content": [{"type": "text", "text": "and France?"}]}]))
        s = Script([reply(calls=[("ask_code", {"task": "write fizzbuzz", "hand_over": True})])])
        o = conductor.Orchestra(team(), post=s)
        o.answer({"messages": [{"role": "user", "content": "fizzbuzz を書いて"}]})
        (_, boss), (_, agent) = s.requests
        self.assertIn("The user writes in Japanese", boss["messages"][0]["content"])
        self.assertEqual(agent["messages"][1]["content"], "write fizzbuzz\n\n(Answer in Japanese.)")

    def test_a_drawing_is_drawn_by_the_conductor_when_no_agent_draws(self):
        for text in ("6畳の寝室と12畳のLDKがある間取り図を描いて", "Draw a floor plan", "売上のグラフを作って"):
            self.assertTrue(conductor.is_drawing([{"role": "user", "content": text}]), text)
        self.assertFalse(conductor.is_drawing([{"role": "user", "content": "fizzbuzz を書いて"}]))
        s = Script([reply("```svg\n<svg/>\n```")])
        o = conductor.Orchestra(team(delegate="always"), post=s)
        out = o.answer({"messages": [{"role": "user", "content": "間取り図を描いて"}]})
        (_, body), = s.requests
        self.assertNotIn("tools", body)  # it cannot hand the drawing to the code agent
        self.assertNotIn("tool_choice", body)
        self.assertEqual(out["x_conductor"]["asked"], [])
        # with an agent for drawings, it may ask that one
        drawer = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0"},
                                       "agents": [{"role": "drawing", "model": "m", "gpu": "CUDA1"}]}, base_port=9000)
        s = Script([reply("ok")])
        conductor.Orchestra(drawer, post=s).answer({"messages": [{"role": "user", "content": "間取り図を描いて"}]})
        self.assertEqual([t["function"]["name"] for t in s.requests[0][1]["tools"]], ["ask_drawing"])

    def test_a_calculation_is_checked_by_the_conductor_not_handed_over(self):
        s = Script([reply(calls=[("ask_math", {"task": "1234*5678", "hand_over": True})]), reply("7006652")])
        out, _ = self.ask(s)
        self.assertIsNone(out["x_conductor"]["handed_to"])
        self.assertEqual(out["choices"][0]["message"]["content"], "7006652")
        tool = s.requests[-1][1]["messages"][-1]
        self.assertEqual(tool["content"], "[9002] 1234*5678" + conductor.CHECK_NOTE)

    def test_hand_over_returns_the_agents_answer_as_it_is(self):
        s = Script([reply(calls=[("ask_code", {"task": "write fizzbuzz", "hand_over": True})])])
        out, _ = self.ask(s)
        self.assertEqual(out["choices"][0]["message"]["content"], "[9001] write fizzbuzz")
        self.assertEqual(out["x_conductor"]["handed_to"], "code")
        self.assertEqual(len(s.requests), 2)  # no second round for the conductor
        agent_body = s.requests[1][1]
        self.assertIn("programmer", agent_body["messages"][0]["content"])
        self.assertNotIn("tools", agent_body)

    def test_split_runs_agents_at_once_then_the_conductor_writes_the_answer(self):
        s = Script([reply(calls=[("ask_code", {"task": "A"}), ("ask_math", {"task": "B"})]), reply("A and B")],
                   agent_delay=0.3)
        out, o = self.ask(s)
        self.assertEqual(out["choices"][0]["message"]["content"], "A and B")
        self.assertEqual([a["agent"] for a in out["x_conductor"]["asked"]], ["code", "math"])
        (s1, e1), (s2, e2) = s.agent_times
        self.assertLess(max(s1, s2), min(e1, e2))  # they overlapped
        last = s.requests[-1][1]["messages"]
        self.assertEqual(last[-3]["tool_calls"][0]["function"]["name"], "ask_code")
        # the reasoning agent's calculation comes back with a request to check it
        self.assertEqual([m["content"] for m in last[-2:]], ["[9001] A", "[9002] B" + conductor.CHECK_NOTE])
        self.assertEqual(len(o.board.done), 2)
        self.assertEqual(o.board.active, [])

    def test_delegate_policy(self):
        s = Script([reply("hi")])
        o = conductor.Orchestra(team(delegate="always"), post=s)
        o.answer({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 100})
        body = s.requests[0][1]
        self.assertEqual(body["tool_choice"], "required")
        self.assertNotIn("max_tokens", body)  # a thinking model would spend it all on reasoning
        self.assertIn("never answer the question yourself", body["messages"][0]["content"])
        s = Script([reply("hi")])
        conductor.Orchestra(team(), post=s).answer({"messages": [{"role": "user", "content": "hi"}]})
        self.assertNotIn("tool_choice", s.requests[0][1])
        self.assertIn("even when you could answer it yourself", s.requests[0][1]["messages"][0]["content"])
        with self.assertRaisesRegex(ValueError, "delegate"):
            team(delegate="never")

    def test_an_empty_agent_answer_is_not_handed_over(self):
        def post(port, body):
            if port == 9000:
                return post.replies.pop(0)
            self.assertNotIn("max_tokens", body)
            return {"choices": [{"message": {"role": "assistant", "content": "", "reasoning_content": "hmm"},
                                 "finish_reason": "length"}]}
        post.replies = [reply(calls=[("ask_math", {"task": "1234*5678", "hand_over": True})]), reply("7006652")]
        o = conductor.Orchestra(team(), post=post)
        out = o.answer({"messages": [{"role": "user", "content": "x"}], "max_tokens": 2048})
        self.assertEqual(out["choices"][0]["message"]["content"], "7006652")
        self.assertIsNone(out["x_conductor"]["handed_to"])
        self.assertEqual(out["x_conductor"]["asked"][0]["problem"], "ran out of tokens while thinking")
        self.assertEqual(o.board.done[0].error, "ran out of tokens while thinking")

    def test_streamed_conductor_words_and_tool_calls(self):
        def chunks(*deltas):
            return [{"choices": [{"index": 0, "delta": d}]} for d in deltas]
        rounds = [
            chunks({"role": "assistant"},
                   {"tool_calls": [{"index": 0, "id": "a", "function": {"name": "ask_code", "arguments": ""}}]},
                   {"tool_calls": [{"index": 0, "function": {"arguments": '{"task": "A"'}}]},
                   {"tool_calls": [{"index": 1, "id": "b", "function": {"name": "ask_math", "arguments": '{"task":'}}]},
                   {"tool_calls": [{"index": 0, "function": {"arguments": "}"}}]},
                   {"tool_calls": [{"index": 1, "function": {"arguments": ' "B"}'}}]}),
            chunks({"content": "A "}, {"content": "and B"}),
        ]
        seen = []

        def post_stream(port, body):
            seen.append(body)
            self.assertTrue(body["stream"])
            yield from rounds.pop(0)
        s = Script([])
        o = conductor.Orchestra(team(), post=s, post_stream=post_stream)
        words = []
        out = o.answer({"messages": [{"role": "user", "content": "hi"}]}, on_text=words.append)
        self.assertEqual(words, ["A ", "and B"])
        self.assertEqual(out["choices"][0]["message"]["content"], "A and B")
        self.assertEqual([a["task"] for a in out["x_conductor"]["asked"]], ["A", "B"])
        self.assertEqual(seen[1]["messages"][-3]["tool_calls"][1]["function"]["arguments"], '{"task": "B"}')

    def test_a_leaked_think_block_is_cut(self):
        s = Script([reply("<think>\nhmm\n</think>\n\nHello!")])
        out, _ = self.ask(s)
        self.assertEqual(out["choices"][0]["message"]["content"], "Hello!")
        self.assertEqual(conductor.strip_thinking("a </think> b"), " b")
        self.assertEqual(conductor.strip_thinking("plain"), "plain")

    def test_rounds_are_limited(self):
        loop = reply(calls=[("ask_math", {"task": "again"})])
        s = Script([loop] * conductor.MAX_ROUNDS + [reply("enough")])
        out, _ = self.ask(s)
        self.assertEqual(out["choices"][0]["message"]["content"], "enough")
        self.assertNotIn("tools", s.requests[-1][1])

    def test_unknown_tool_and_bad_arguments(self):
        bad = {"choices": [{"message": {"role": "assistant", "content": "",
                                        "tool_calls": [{"id": "x", "function": {"name": "ask_math",
                                                                                "arguments": "not json"}}]}}]}
        s = Script([reply("plain", calls=[("ask_nobody", {"task": "x"})])])
        out, _ = self.ask(s)
        self.assertEqual(out["choices"][0]["message"]["content"], "plain")
        s = Script([bad, reply("ok")])
        out, _ = self.ask(s)
        self.assertEqual(out["x_conductor"]["asked"][0]["task"], "not json")

    def test_a_failing_agent_is_reported_to_the_conductor(self):
        def post(port, body):
            if port == 9000:
                return post.replies.pop(0)
            raise urllib.error.URLError("refused")
        post.replies = [reply(calls=[("ask_code", {"task": "x"})]), reply("sorry")]
        o = conductor.Orchestra(team(), post=post)
        out = o.answer({"messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(out["choices"][0]["message"]["content"], "sorry")
        self.assertIsNotNone(o.board.done[0].error)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def free_ports_from(span: int = 12) -> int:
    """A gateway port whose members' ports (port + 1 .. port + span) can be bound too. Windows keeps ranges
    of ports for itself (Hyper-V, WinNAT): on the 4090 PC's Local CI (2026-12-04) port + 10 was one of them
    and binding it failed with WinError 10013."""
    for _ in range(50):
        base = free_port()
        socks = []
        try:
            for p in range(base, base + span + 1):
                s = socket.socket()
                socks.append(s)
                s.bind(("127.0.0.1", p))
            return base
        except OSError:
            continue
        finally:
            for s in socks:
                s.close()
    raise OSError("no run of free ports")


class GatewayTest(unittest.TestCase):
    def setUp(self):
        self.ready = [True]
        self.script = Script([reply("hello")])
        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0", "port": free_port()},
                                  "agents": [{"role": "code", "model": "m", "gpu": "CUDA1"}]}, base_port=free_port())
        self.team = t
        o = conductor.Orchestra(t, post=lambda port, body: self.script(9000 if port == t.conductor.port else port, body))
        self.port = free_port()
        self.server = conductor.make_gateway(o, "127.0.0.1", self.port, ready=lambda: self.ready[0])
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def post(self, body):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.read().decode()

    def test_chat_health_models_status(self):
        out = json.loads(self.post({"messages": [{"role": "user", "content": "hi"}]}))
        self.assertEqual(out["choices"][0]["message"]["content"], "hello")
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/v1/models", timeout=5) as r:
            self.assertEqual(json.loads(r.read())["data"][0]["id"], "conductor")
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/conductor/status", timeout=5) as r:
            status = json.loads(r.read())
        self.assertEqual([m["name"] for m in status["members"]], ["conductor", "code"])
        self.ready[0] = False
        with self.assertRaises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5)
        self.assertEqual(e.exception.code, 503)

    def test_its_own_chat_page(self):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/chat", timeout=5) as r:
            self.assertEqual(r.headers["Content-Type"], "text/html; charset=utf-8")
            page = r.read().decode("utf-8")
        # it asks the gateway only, and shows drawings as pictures whose scripts do not run
        for part in ("/v1/chat/completions", "/conductor/status", "x_conductor", "image/svg+xml"):
            self.assertIn(part, page)
        self.assertNotIn("http://", page.replace("http://www.w3.org", ""))
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/conductor/status", timeout=5) as r:
            self.assertEqual([m["role_key"] for m in json.loads(r.read())["members"]], ["", "code"])

    def test_the_chat_page_and_other_paths_come_from_the_conductors_server(self):
        seen = []

        class Page(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                seen.append(("GET", self.path))
                body = b"<html>chat</html>"
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):  # noqa: N802
                seen.append(("POST", self.path, self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass

        page = ThreadingHTTPServer(("127.0.0.1", self.team.conductor.port), Page)
        threading.Thread(target=page.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=5) as r:
                self.assertEqual(r.read(), b"<html>chat</html>")
                self.assertEqual(r.headers["Content-Type"], "text/html")
            req = urllib.request.Request(f"http://127.0.0.1:{self.port}/tokenize", data=b'{"content": "a"}',
                                         headers={"Content-Type": "application/json"})
            with self.assertRaises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(req, timeout=5)
            self.assertEqual(e.exception.code, 404)
        finally:
            page.shutdown()
            page.server_close()
        self.assertEqual(seen, [("GET", "/"), ("POST", "/tokenize", b'{"content": "a"}')])
        # questions from that page still go through the team
        self.assertEqual(json.loads(self.post({"messages": [{"role": "user", "content": "hi"}]}))
                         ["choices"][0]["message"]["content"], "hello")

    def test_stream(self):
        text = self.post({"messages": [{"role": "user", "content": "hi"}], "stream": True})
        events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        self.assertEqual(events[-1], "[DONE]")
        self.assertEqual(json.loads(events[0])["choices"][0]["delta"], {"role": "assistant"})
        self.assertEqual(json.loads(events[1])["choices"][0]["delta"]["content"], "hello")
        last = json.loads(events[-2])
        self.assertEqual(last["choices"][0]["finish_reason"], "stop")
        self.assertIn("asked", last["x_conductor"])  # who was asked, as in a whole answer
        self.assertEqual(json.loads(events[-2])["choices"][0]["finish_reason"], "stop")

    def test_client_tools_go_straight_to_the_conductors_model(self):
        seen = []

        class Fake(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                data = json.dumps(reply("direct")).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        fake = ThreadingHTTPServer(("127.0.0.1", self.team.conductor.port), Fake)
        threading.Thread(target=fake.serve_forever, daemon=True).start()
        try:
            body = {"messages": [{"role": "user", "content": "hi"}], "tools": [{"type": "function",
                    "function": {"name": "read_file", "parameters": {"type": "object"}}}]}
            out = json.loads(self.post(body))
        finally:
            fake.shutdown()
            fake.server_close()
        self.assertEqual(out["choices"][0]["message"]["content"], "direct")
        self.assertEqual(seen[0]["tools"][0]["function"]["name"], "read_file")
        self.assertEqual(self.script.requests, [])


class FakeLlamaServer:
    """A llama-server stand-in on a real port: streams when asked, like llama-server does."""

    def __init__(self, answer):
        self.answer = answer  # body -> list of deltas (stream) / message (no stream)
        self.bodies = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.bodies.append(body)
                deltas = outer.answer(body)
                if body.get("stream"):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for d in deltas:
                        self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": d}]}).encode()
                                         + b"\n\n")
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.close_connection = True
                else:
                    msg = {"role": "assistant", "content": "".join(d.get("content", "") for d in deltas)}
                    calls = [{"id": c.get("id", ""), "type": "function", "function": c["function"]}
                             for d in deltas for c in d.get("tool_calls") or []]
                    if calls:
                        msg["tool_calls"] = calls
                    data = json.dumps({"choices": [{"message": msg, "finish_reason": "stop"}]}).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class RealHttpTest(unittest.TestCase):
    def test_handed_over_answer_streams_and_think_is_passed(self):
        cond = FakeLlamaServer(lambda body: [{"tool_calls": [{"index": 0, "id": "t", "function": {
            "name": "ask_math", "arguments": '{"task": "6*7", "hand_over": true}'}}]}])
        math = FakeLlamaServer(lambda body: [{"content": "4"}, {"content": "2"}])
        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0", "port": cond.port, "think": True},
                                  "agents": [{"name": "math", "role": "general", "model": "m", "gpu": "CUDA1",
                                              "port": math.port, "think": False}]})
        try:
            words = []
            out = conductor.Orchestra(t).answer({"messages": [{"role": "user", "content": "6*7?"}]},
                                                on_text=words.append)
        finally:
            cond.close()
            math.close()
        self.assertEqual(words, ["4", "2"])
        self.assertEqual(out["choices"][0]["message"]["content"], "42")
        self.assertTrue(math.bodies[0]["stream"])
        self.assertEqual(math.bodies[0]["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(cond.bodies[0]["chat_template_kwargs"], {"enable_thinking": True})

    def test_streamed_through_real_sockets(self):
        def boss(body):
            if any(m["role"] == "tool" for m in body["messages"]):
                return [{"content": "The answer "}, {"content": "is 42."}]
            return [{"tool_calls": [{"index": 0, "id": "t1", "function": {"name": "ask_math",
                                                                           "arguments": '{"task": "6*7"}'}}]}]
        cond = FakeLlamaServer(boss)
        math = FakeLlamaServer(lambda body: [{"content": "42"}])
        t = conductor.parse_team({"conductor": {"model": "m", "gpu": "CUDA0", "port": cond.port},
                                  "agents": [{"name": "math", "role": "reasoning", "model": "m", "gpu": "CUDA1",
                                              "port": math.port}]})
        o = conductor.Orchestra(t)
        gport = free_port()
        gw = conductor.make_gateway(o, "127.0.0.1", gport)
        threading.Thread(target=gw.serve_forever, daemon=True).start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{gport}/v1/chat/completions",
                                         data=json.dumps({"messages": [{"role": "user", "content": "6*7?"}],
                                                          "stream": True}).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=10) as r:
                text = r.read().decode()
        finally:
            gw.shutdown()
            gw.server_close()
            cond.close()
            math.close()
        events = [json.loads(line[6:]) for line in text.splitlines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
        words = [e["choices"][0]["delta"].get("content") for e in events if e["choices"][0]["delta"].get("content")]
        self.assertEqual(words, ["The answer ", "is 42."])  # one event per piece the model sent
        self.assertTrue(all(b["stream"] for b in cond.bodies))
        self.assertFalse(math.bodies[0]["stream"])
        self.assertTrue(text.rstrip().endswith("data: [DONE]"))


class UpConductorTest(unittest.TestCase):
    """`up --mode conductor` end to end with stand-ins: a local member whose llama-server is a fake,
    and a member on another PC whose worker (serving.ask) hands back a fake server's port."""

    def test_local_and_remote_members_answer_through_the_gateway(self):
        import argparse
        from unittest import mock
        from gpuensemble_planner import cli

        boss = FakeLlamaServer(lambda body: [{"tool_calls": [{"index": 0, "id": "t", "function": {
            "name": "ask_far", "arguments": '{"task": "x", "hand_over": true}'}}]}])
        far = FakeLlamaServer(lambda body: [{"content": "from the 4090"}])

        class Health(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        for fake in (boss, far):
            fake.server.RequestHandlerClass.do_GET = Health.do_GET

        gport = free_ports_from()
        cport, aport = gport + 10, gport + 11
        with tempfile_team({"conductor": {"model": "qwen3.5-9b", "gpu": "CUDA0"},
                            "agents": [{"name": "far", "role": "general", "model": "qwen3.8-27b",
                                        "gpu": "remote"}]}) as path:
            stop_all = threading.Event()

            def fake_run(exe, command, model_path, extra, warmup=False, log=None, stop=None):
                port = int(extra[extra.index("--port") + 1])
                relay = Forward(port, boss.port)
                stop.wait()
                relay.close()
                return 130

            class FakeSession:
                port = far.port

                def wait(self, say):
                    stop_all.wait()
                    return 0

                def close(self):
                    stop_all.set()

            class FakeRelay:
                def __init__(self, listen, target, say):
                    self.f = Forward(listen[1], target[1])

                def start(self):
                    pass

                def close(self):
                    self.f.close()

            local = Device("2080 Ti", 10 * GIB, 463e9, llama_device="CUDA0")
            remote = Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0", rpc="127.0.0.1:50052", rpc_serve=True)
            host = Host(ram_bytes=40 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, threads=8)
            moe = ModelProfile.from_json_file(os.path.join(EXAMPLES, "qwen3-30b-a3b-q4_k_m.json"))
            asked = []
            args = argparse.Namespace(mode="conductor", team=path, port=gport, host="127.0.0.1", ctx=8192, kv="auto",
                                      threads=None, catalog=None, dir=None, yes=True, exe="/fake/llama-server",
                                      extra=[], rig=None, ram_gib=None, remote=None)
            with mock.patch.object(cli, "_hardware", return_value=([local, remote], host)), \
                    mock.patch.object(cli, "_find_entry", return_value={"id": "qwen3.5-9b", "name": "Qwen3.5 9B"}), \
                    mock.patch.object(cli, "find_local", return_value="/m/q.gguf"), \
                    mock.patch.object(cli, "_load_model", return_value=moe), \
                    mock.patch.object(cli, "run", side_effect=fake_run), \
                    mock.patch.object(cli.serving, "ask",
                                      side_effect=lambda *a, **k: asked.append(a) or FakeSession()), \
                    mock.patch.object(cli.serving, "Relay", FakeRelay), \
                    tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": home}):
                from gpuensemble_planner import monitor
                result = {}
                th = threading.Thread(target=lambda: result.update(code=cli._up_conductor(args, lambda s: None)),
                                      daemon=True)
                th.start()
                answer = None
                for _ in range(100):
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{gport}/v1/chat/completions",
                            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                            headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=5) as r:
                            answer = json.loads(r.read())
                        break
                    except (OSError, urllib.error.HTTPError):
                        time.sleep(0.1)
                running = monitor.read_run()  # what `monitor` and the app read
                stop_all.set()
                th.join(timeout=30)
                self.assertIsNone(monitor.read_run())  # removed when the team stops
        boss.close()
        far.close()
        self.assertIsNotNone(answer)
        self.assertEqual(answer["choices"][0]["message"]["content"], "from the 4090")
        self.assertEqual(answer["x_conductor"]["handed_to"], "far")
        self.assertEqual(running["mode"], "conductor")
        self.assertEqual([m["name"] for m in running["members"]], ["conductor", "far"])
        self.assertTrue(running.get("ready"))
        self.assertEqual(asked[0][:4], ("127.0.0.1", 50053, "qwen3.8-27b", 8192))  # the worker's request port
        th.join(timeout=10)  # the session ended, so the team stops
        self.assertEqual(result.get("code"), 1)


class UpConductorRefusedMemberTest(unittest.TestCase):
    """An agent whose PC refuses to start it (the laptop on 2026-12-04: "Qwen3-Coder-Next does not fit")
    no longer stops the team: the others answer, and the run file leaves it out."""

    def test_team_goes_on_without_a_refused_agent(self):
        import argparse
        from unittest import mock
        from gpuensemble_planner import cli, monitor
        from gpuensemble_planner.llamacpp import LineLog

        boss = FakeLlamaServer(lambda body: [{"tool_calls": [{"index": 0, "id": "t", "function": {
            "name": "ask_far", "arguments": '{"task": "x", "hand_over": true}'}}]}])
        far = FakeLlamaServer(lambda body: [{"content": "from the 4090"}])

        class Health(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def log_message(self, *a):
                pass
        for fake in (boss, far):
            fake.server.RequestHandlerClass.do_GET = Health.do_GET

        gport = free_ports_from()
        with tempfile_team({"conductor": {"model": "qwen3.5-9b", "gpu": "CUDA0"},
                            "agents": [{"name": "code", "role": "code", "model": "qwen3-coder-next",
                                        "gpu": "127.0.0.2:50052"},
                                       {"name": "far", "role": "general", "model": "qwen3.8-27b",
                                        "gpu": "127.0.0.1:50052"}]}) as path:
            stop_all = threading.Event()

            def fake_run(exe, command, model_path, extra, warmup=False, log=None, stop=None):
                relay = Forward(int(extra[extra.index("--port") + 1]), boss.port)
                stop.wait()
                relay.close()
                return 130

            class FakeSession:
                port = far.port
                see = False

                def wait(self, say):
                    stop_all.wait()
                    return 0

                def close(self):
                    stop_all.set()

            def ask(address, port, model, ctx, say, **kw):
                if model == "qwen3-coder-next":
                    raise OSError("Qwen3-Coder-Next does not fit: it needs about 45.2 GiB of weights plus KV "
                                  "cache, and the GPUs and RAM offer 45.5 GiB")
                return FakeSession()

            class FakeRelay:
                def __init__(self, listen, target, say):
                    self.f = Forward(listen[1], target[1])

                def start(self):
                    pass

                def close(self):
                    self.f.close()

            local = Device("2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA0")
            laptop = Device("RTX 3050 Laptop", 3 * GIB, 144e9, llama_device="CUDA0", rpc="127.0.0.2:50052",
                            rpc_serve=True)
            remote = Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0", rpc="127.0.0.1:50052", rpc_serve=True)
            host = Host(ram_bytes=40 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, threads=8)
            moe = ModelProfile.from_json_file(os.path.join(EXAMPLES, "qwen3-30b-a3b-q4_k_m.json"))
            said = []
            shared = io.StringIO()
            args = argparse.Namespace(mode="conductor", team=path, port=gport, host="127.0.0.1", ctx=8192, kv="auto",
                                      threads=None, catalog=None, dir=None, yes=True, exe="/fake/llama-server",
                                      extra=[], rig=None, ram_gib=None, remote=None, no_handoff=True)
            with mock.patch.object(cli, "_hardware", return_value=([local, laptop, remote], host)), \
                    mock.patch.object(cli, "_find_entry", return_value={"id": "qwen3.5-9b", "name": "Qwen3.5 9B"}), \
                    mock.patch.object(cli, "find_local", return_value="/m/q.gguf"), \
                    mock.patch.object(cli, "_load_model", return_value=moe), \
                    mock.patch.object(cli, "run", side_effect=fake_run), \
                    mock.patch.object(cli.serving, "ask", side_effect=ask), \
                    mock.patch.object(cli.serving, "Relay", FakeRelay), \
                    mock.patch.object(cli, "LineLog", lambda: LineLog(shared)), \
                    tempfile.TemporaryDirectory() as home, mock.patch.dict(os.environ, {"GPUENSEMBLE_HOME": home}):
                result = {}
                th = threading.Thread(target=lambda: result.update(code=cli._up_conductor(args, said.append)),
                                      daemon=True)
                th.start()
                answer = None
                for _ in range(100):
                    try:
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{gport}/v1/chat/completions",
                            data=json.dumps({"messages": [{"role": "user", "content": "hi"}]}).encode(),
                            headers={"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=5) as r:
                            answer = json.loads(r.read())
                        break
                    except (OSError, urllib.error.HTTPError):
                        time.sleep(0.1)
                running = monitor.read_run()
                stop_all.set()
                th.join(timeout=30)
        boss.close()
        far.close()
        self.assertIsNotNone(answer, (said, shared.getvalue()))  # the team answered without the code agent
        self.assertEqual(answer["x_conductor"]["handed_to"], "far")
        self.assertEqual([m["name"] for m in running["members"]], ["conductor", "far"])
        self.assertTrue(running.get("ready"))
        out = shared.getvalue()
        self.assertIn("[code@127.0.0.2] error: the other PC did not start it (Qwen3-Coder-Next does not fit", out)
        self.assertIn("note: code stopped; the team goes on without it (far left)", out)
        self.assertEqual(result.get("code"), 1)  # far's session ended last: no agent left, the team stops


class Forward:
    """Passes connections from 127.0.0.1:listen to 127.0.0.1:target (a stand-in for a relay)."""

    def __init__(self, listen: int, target: int):
        self.sock = socket.socket()
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", listen))
        self.sock.listen()
        self.target = target
        self.open = True
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self):
        while self.open:
            try:
                a, _ = self.sock.accept()
            except OSError:
                return
            b = socket.create_connection(("127.0.0.1", self.target))
            for x, y in ((a, b), (b, a)):
                threading.Thread(target=self._pipe, args=(x, y), daemon=True).start()

    @staticmethod
    def _pipe(x, y):
        try:
            while True:
                data = x.recv(65536)
                if not data:
                    break
                y.sendall(data)
        except OSError:
            pass
        finally:
            for s in (x, y):
                try:
                    s.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def close(self):
        self.open = False
        self.sock.close()


import contextlib  # noqa: E402
import io  # noqa: E402
import tempfile  # noqa: E402


def _profiles():
    load = lambda name: ModelProfile.from_json_file(os.path.join(EXAMPLES, name))  # noqa: E731
    return {"llama-70b": load("llama-70b-q4_k_m.json"), "qwen3-32b": load("qwen3-32b-q4_k_m.json"),
            "qwen3-30b-a3b": load("qwen3-30b-a3b-q4_k_m.json"), "qwen3-coder-30b": load("qwen3-30b-a3b-q4_k_m.json"),
            "gpt-oss-20b": load("gpt-oss-20b.json"), "gpt-oss-120b": load("gpt-oss-120b.json")}


# ranked as a catalog would: the big ones first
ENTRIES = [{"id": "gpt-oss-120b", "rank": 1, "params_b": 117}, {"id": "llama-70b", "rank": 2, "params_b": 70},
           {"id": "qwen3-32b", "rank": 3, "params_b": 32.8}, {"id": "unread-9b", "rank": 4, "params_b": 9},
           {"id": "qwen3-30b-a3b", "rank": 5, "params_b": 30.5}, {"id": "qwen3-coder-30b", "rank": 6, "params_b": 30.5},
           {"id": "gpt-oss-20b", "rank": 7, "params_b": 21}]


def _profile(entry):
    found = _profiles().get(entry["id"])
    if found is None:
        raise LookupError(f"{entry['id']}: its profile has not been read yet")
    return found


def _e5(far=False):
    devices = [Device("RTX 2080 Ti", int(9.85 * GIB), 463e9, llama_device="CUDA0"),
               Device("RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA1")]
    if far:
        devices.append(Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0", rpc="100.64.0.20:50052",
                              rpc_serve=True))
    host = Host(ram_bytes=52 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
    return devices, host


def _plan(m, d, h, context):
    return make_plan(m, d, h, context=context)


class PickTeamTest(unittest.TestCase):
    def test_roles_and_hints(self):
        self.assertEqual(conductor.role_of({"id": "qwen3-coder-next"}), "code")
        self.assertEqual(conductor.role_of({"id": "devstral-small-2-24b"}), "code")
        self.assertEqual(conductor.role_of({"id": "gpt-oss-20b"}), "reasoning")
        self.assertEqual(conductor.role_of({"id": "gemma-4-12b"}), "general")
        self.assertTrue(conductor.can_conduct({"id": "qwen3.8-27b"}))
        self.assertFalse(conductor.can_conduct({"id": "llama-70b"}))

    def test_the_conductor_on_joined_cards_when_the_4090_makes_videos(self):
        # 2026-12-03: the E5's two 2080 SUPERs joined conduct, the RTX 4090 makes the videos
        devices, host = _e5(far=True)
        devices[0] = Device("RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA0")
        video = [{"model": "wan2.2-ti2v-5b", "gpu": "100.64.0.20", "role": "video"}]
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, painters=video)
        self.assertEqual(team.conductor.gpu, "CUDA0+CUDA1")
        self.assertEqual([(a.role, a.gpu) for a in team.agents], [("video", "100.64.0.20")])
        self.assertEqual(len(picks[0].seat), 2)
        # without the video member the 4090 conducts and each 2080 SUPER has an agent, as before
        team, _ = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan)
        self.assertEqual(team.conductor.gpu, "100.64.0.20")
        self.assertEqual([a.gpu for a in team.agents], ["CUDA0", "CUDA1"])
        # the E5 alone: joining both cards would leave nobody to direct
        devices, host = _e5()
        team, _ = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan)
        self.assertEqual(len(team.agents), 1)
        self.assertNotIn("+", team.conductor.gpu)

    def test_e5_and_the_4090(self):
        devices, host = _e5(far=True)
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan)
        # the 4090's PC is the largest seat: the best model that can conduct and is fast enough there
        self.assertEqual(team.conductor.gpu, "100.64.0.20")
        self.assertTrue(conductor.can_conduct(picks[0].entry))
        self.assertGreaterEqual(picks[0].speed, conductor.CONDUCTOR_MIN_SPEED)
        self.assertFalse(team.conductor.think)
        # then the 2080 Ti for code (the coder model), the SUPER for reasoning (gpt-oss)
        self.assertEqual([(a.name, a.gpu) for a in team.agents], [("code", "CUDA0"), ("reasoning", "CUDA1")])
        self.assertEqual(team.agents[0].model, "qwen3-coder-30b")
        self.assertEqual(team.agents[1].model, "gpt-oss-20b")
        self.assertTrue(team.agents[1].think)  # 21B: big enough to think first
        self.assertEqual([a.port for a in team.agents], [8091, 8092])
        # the seats really take the team
        seated = conductor.seat_team(team, devices, host, 8192, lambda n: (_profiles()[n], None), _plan)
        self.assertTrue(seated[0].remote)
        # what pick_team shows, and the file it saves gives the same team back
        self.assertIn("agent reasoning", conductor.format_picks(team, picks))
        again = conductor.parse_team(json.loads(json.dumps(conductor.team_json(team))))
        self.assertEqual([(m.name, m.model, m.gpu, m.think) for m in again.members],
                         [(m.name, m.model, m.gpu, m.think) for m in team.members])

    def test_e5_alone_shares_its_ram(self):
        devices, host = _e5()
        seen = []

        def plan(m, d, h, context):
            seen.append(h.ram_bytes)
            return _plan(m, d, h, context)

        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, plan)
        self.assertEqual(team.conductor.gpu, "CUDA0")
        self.assertEqual(team.agents[0].gpu, "CUDA1")
        # the only model fast enough on the SUPER alone: it is in the team twice rather than not at all
        self.assertEqual(team.agents[0].model, team.conductor.model)
        # the agent's card was planned with what the conductor left of the RAM
        self.assertEqual(min(seen), 52 * GIB - picks[0].plan.cpu_bytes)
        self.assertFalse(any(p.entry["id"] in ("llama-70b", "unread-9b") for p in picks))

    def test_an_agent_is_another_model_when_one_fits(self):
        from unittest import mock

        devices, host = _e5()
        # gpt-oss-20b ranked above qwen3-30b-a3b, and no model known for code: the agent is still not a
        # second gpt-oss-20b
        entries = [dict(e, rank=4.5) if e["id"] == "gpt-oss-20b" else e
                   for e in ENTRIES if e["id"] != "qwen3-coder-30b"]
        with mock.patch.object(conductor, "AGENT_MIN_SPEED", 5.0):
            team, _ = conductor.pick_team(entries, devices, host, 8192, _profile, _plan)
        self.assertEqual(team.conductor.model, "gpt-oss-20b")
        self.assertEqual(team.agents[0].model, "qwen3-30b-a3b")

    def test_small_models_are_not_agents(self):
        devices, host = _e5(far=True)
        tiny = {"id": "qwen-tiny-coder-4b", "rank": 0.5, "params_b": 4}
        profiles = dict(_profiles(), **{tiny["id"]: _profiles()["gpt-oss-20b"]})
        team, _ = conductor.pick_team([tiny, *ENTRIES], devices, host, 8192, lambda e: profiles[e["id"]], _plan)
        # ranked first, but 4B: it may conduct on its own card, never answer as an agent
        self.assertNotIn("qwen-tiny-coder-4b", [a.model for a in team.agents])
        small, _ = conductor.pick_team([tiny, *ENTRIES], devices, host, 8192,
                                       lambda e: profiles[e["id"]], _plan, min_params_b=0)
        self.assertIn("qwen-tiny-coder-4b", [a.model for a in small.agents])

    def test_an_uncensored_model_is_never_put_in_the_team_by_itself(self):
        devices, host = _e5(far=True)
        # ranked first and downloaded, but tagged (or named) uncensored: the user chooses it by hand only
        tagged = {"id": "qwen-chat-30b", "rank": 0.5, "params_b": 30.5, "tags": ["uncensored"]}
        named = {"id": "gpt-oss-20b-heretic", "rank": 0.6, "params_b": 21}
        profiles = dict(_profiles(), **{tagged["id"]: _profiles()["qwen3-30b-a3b"],
                                        named["id"]: _profiles()["gpt-oss-20b"]})
        team, _ = conductor.pick_team([tagged, named, *ENTRIES], devices, host, 8192, lambda e: profiles[e["id"]],
                                      _plan, have=lambda e: e["id"] in (tagged["id"], named["id"]))
        self.assertFalse({m.model for m in team.members} & {tagged["id"], named["id"]})

    def test_a_card_left_over_joins_another(self):
        devices, host = _e5(far=True)
        # nothing of 25B or more fits the SUPER alone: it joins the 2080 Ti, and the two run one model
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, min_params_b=25)
        self.assertEqual([(a.name, a.gpu) for a in team.agents], [("code", "CUDA0+CUDA1")])
        self.assertEqual([d.llama_device for d in picks[1].seat], ["CUDA0", "CUDA1"])
        self.assertGreater(picks[1].speed, 20)  # all of it on the cards now, not half in RAM
        seated = conductor.seat_team(team, devices, host, 8192, lambda n: (_profiles()[n], None), _plan)
        self.assertEqual([d.llama_device for d in seated[1].devices], ["CUDA0", "CUDA1"])
        self.assertEqual(len(seated[1].plan.cards if hasattr(seated[1].plan, "cards") else seated[1].plan.stages), 2)
        info = conductor.run_info(seated, "127.0.0.1", 8080)
        self.assertEqual([(s["index"], s["member"]) for s in info["stages"] if s["here"]], [(0, "code"), (1, "code")])
        # the app names the role by its key (the label 「コード」 is for the chat pages)
        self.assertIn(("コード", "code"), [(m["role"], m["role_key"]) for m in info["members"]])
        self.assertIn("CUDA0+CUDA1", conductor.format_team(seated))

    def test_a_downloaded_model_on_joined_cards_before_downloads(self):
        devices, host = _e5(far=True)
        # r8: a downloaded model on both E5 cards together beats a model per card that needs a download
        here = {"qwen3-30b-a3b"}
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, have=lambda e: e["id"] in here)
        self.assertEqual([(a.model, a.gpu) for a in team.agents], [("qwen3-30b-a3b", "CUDA0+CUDA1")])
        # nothing downloaded that fits: the list's choice, a model per card
        team, _ = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, have=lambda e: False)
        self.assertEqual([a.gpu for a in team.agents], ["CUDA0", "CUDA1"])

    def test_a_laptop_with_much_ram_runs_a_moe_agent_itself(self):
        # a test laptop (2026-12-02): RTX 3050 Laptop 4 GB, 64 GB RAM, its worker tells the RAM it may use
        devices, host = _e5(far=True)
        # the other PC's CPU is planned at this PC's rates: those of detect_host here
        host = dataclasses.replace(host, expert_bandwidth=23.5e9)
        laptop = Device("RTX 3050 Laptop", int(3.8 * GIB), 144e9, llama_device="CUDA0", rpc="100.64.0.30:50052",
                        rpc_serve=True, pc_ram_bytes=int(51.2 * GIB), pc_threads=12)
        team, picks = conductor.pick_team(ENTRIES, [*devices, laptop], host, 8192, _profile, _plan)
        [(agent, pick)] = [(a, p) for a, p in zip(team.agents, picks[1:]) if a.gpu == "100.64.0.30"]
        self.assertGreaterEqual(float(pick.entry["params_b"]), conductor.AGENT_MIN_PARAMS_B)
        there = pick.plan.on_other_pc
        self.assertGreater(there.expert_ram_bytes, 0)  # experts in the laptop's RAM
        self.assertEqual(there.cpu_layers, 0)
        self.assertGreaterEqual(pick.speed, conductor.AGENT_MIN_SPEED)
        self.assertEqual(pick.speed, pick.plan.tokens_per_second_on_other_pc)

    def test_the_laptop_is_planned_with_the_room_it_leaves_itself(self):
        # r3 on 2026-12-03: read from its worker's entry, the laptop's card had 1 GiB more kept free for
        # an RPC plan (REMOTE_FREE_MARGIN); its own model was then planned with layers on its CPU and the
        # laptop got no seat, while started there it ran all layers on the card
        from gpuensemble_planner.devices import load_gpus
        from gpuensemble_planner.worker import rig_entries
        devices, host = _e5(far=True)
        host = dataclasses.replace(host, expert_bandwidth=23.5e9)
        card = Device("RTX 3050 Laptop", int(3.8 * GIB), 144e9, llama_device="CUDA0")
        entries = rig_entries([card], "100.64.0.30:50052", serve=True, pc_ram_bytes=int(51.2 * GIB),
                              pc_threads=12, pc_models=["qwen3-30b-a3b"])
        [laptop] = load_gpus(entries)
        self.assertLess(laptop.usable_bytes, card.usable_bytes)  # an RPC plan still keeps the margin
        team, picks = conductor.pick_team(ENTRIES, [*devices, laptop], host, 8192, _profile, _plan,
                                          have=lambda e: False)
        [(agent, pick)] = [(a, p) for a, p in zip(team.agents, picks[1:]) if a.gpu == "100.64.0.30"]
        self.assertEqual(agent.model, "qwen3-30b-a3b")
        self.assertEqual(pick.plan.on_other_pc.cpu_layers, 0)

    def test_ram_used_here_does_not_keep_the_laptop_out(self):
        # r4 on 2026-12-03: the E5's members took its RAM first, and the laptop's own model was then
        # planned with what was left here, failed, and the laptop got no seat
        devices, host = _e5(far=True)
        host = dataclasses.replace(host, expert_bandwidth=23.5e9, ram_bytes=20 * GIB)
        laptop = Device("RTX 3050 Laptop", int(3.8 * GIB), 144e9, llama_device="CUDA0", rpc="100.64.0.30:50052",
                        rpc_serve=True, pc_ram_bytes=int(51.2 * GIB), pc_threads=12, pc_models=("qwen3-30b-a3b",))
        team, picks = conductor.pick_team(ENTRIES, [*devices, laptop], host, 8192, _profile, _plan,
                                          have=lambda e: False)
        here = sum(getattr(p.plan, "cpu_bytes", 0) for p in picks[1:] if not p.seat[0].is_remote)
        self.assertGreater(here, 10 * GIB)  # the E5's members leave too little for the laptop's model here
        [agent] = [a for a in team.agents if a.gpu == "100.64.0.30"]
        self.assertEqual(agent.model, "qwen3-30b-a3b")

    def test_a_model_the_other_pc_has_comes_first(self):
        # r1/r2 on 2026-12-02: the team asked the laptop for gpt-oss-20b (ranked higher, not there) while its
        # own Qwen3-30B-class model fit; the worker now tells what it has
        devices, host = _e5(far=True)
        host = dataclasses.replace(host, expert_bandwidth=23.5e9)

        def laptop(models):
            return Device("RTX 3050 Laptop", int(3.8 * GIB), 144e9, llama_device="CUDA0", rpc="100.64.0.30:50052",
                          rpc_serve=True, pc_ram_bytes=int(51.2 * GIB), pc_threads=12, pc_models=models)

        def agent_there(models, have=lambda e: False):
            team, _ = conductor.pick_team(ENTRIES, [*devices, laptop(models)], host, 8192, _profile, _plan, have=have)
            return [a.model for a in team.agents if a.gpu == "100.64.0.30"]

        ranked = agent_there(None)  # an older worker: by rank, as before
        self.assertEqual(ranked, ["qwen3-30b-a3b"])
        self.assertEqual(agent_there(("gpt-oss-20b",)), ["gpt-oss-20b"])
        # nothing it has fits: by rank
        self.assertEqual(agent_there(("llama-70b",)), ranked)
        # --best (no have): by rank, whatever it has
        team, _ = conductor.pick_team(ENTRIES, [*devices, laptop(("gpt-oss-20b",))], host, 8192, _profile, _plan)
        self.assertEqual([a.model for a in team.agents if a.gpu == "100.64.0.30"], ranked)

    def test_a_pc_that_runs_its_member_itself_gets_none_that_does_not_fit_there(self):
        devices, host = _e5(far=True)
        tiny = Device("RTX 3050 Laptop", int(3.8 * GIB), 144e9, llama_device="CUDA0", rpc="100.64.0.30:50052",
                      rpc_serve=True, pc_ram_bytes=1 * GIB, pc_threads=12)
        team, _ = conductor.pick_team(ENTRIES, [*devices, tiny], host, 8192, _profile, _plan)
        self.assertNotIn("100.64.0.30", [a.gpu for a in team.agents])

    def test_only_bounded_thinkers_think(self):
        devices, host = _e5(far=True)
        entries = [dict(e, id="qwen3-reasoner-30b") if e["id"] == "gpt-oss-20b" else e for e in ENTRIES]
        profiles = dict(_profiles(), **{"qwen3-reasoner-30b": _profiles()["gpt-oss-20b"]})
        team, _ = conductor.pick_team(entries, devices, host, 8192, lambda e: profiles[e["id"]], _plan)
        reasoning = [a for a in team.agents if a.role == "reasoning"]
        self.assertTrue(reasoning)
        self.assertFalse(any(a.think for a in reasoning))  # Qwen-style thinking filled the context in r8

    def test_small_cards_run_one_model_together(self):
        devices = [Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0")] + \
            [Device(f"RTX 2080 SUPER {i}", 7 * GIB, 362e9, llama_device=f"CUDA{i}") for i in (1, 2)]
        host = Host(ram_bytes=52 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, min_params_b=25)
        self.assertEqual(team.conductor.gpu, "CUDA0")
        self.assertEqual([a.gpu for a in team.agents], ["CUDA1+CUDA2"])

    def test_joined_cards_in_a_team_file(self):
        devices, host = _e5(far=True)
        base = {"conductor": {"model": "qwen3-32b", "gpu": "remote"}}
        team = conductor.parse_team(dict(base, agents=[{"name": "code", "model": "qwen3-coder-30b",
                                                        "gpu": "CUDA0+CUDA1"}]))
        self.assertEqual(conductor.gpu_names(team.agents[0].gpu), ["CUDA0", "CUDA1"])
        with self.assertRaisesRegex(ValueError, "same gpu"):
            conductor.parse_team(dict(base, agents=[{"name": "code", "model": "a", "gpu": "CUDA0+CUDA1"},
                                                    {"name": "math", "role": "reasoning", "model": "b", "gpu": "CUDA1"}]))
        with self.assertRaisesRegex(ValueError, "this PC"):
            conductor.find_devices("CUDA0+remote", devices)

    def test_downloaded_models_first_and_better_ones_proposed(self):
        devices, host = _e5(far=True)
        here = {"gpt-oss-20b"}
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, have=lambda e: e["id"] in here)
        best, best_picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan)
        # the other PC fetches its member itself: picked by rank alone
        self.assertEqual(team.conductor.model, best.conductor.model)
        # this PC's cards get what is downloaded, though the list ranks the coder model higher for code
        self.assertEqual([a.model for a in team.agents], ["gpt-oss-20b", "gpt-oss-20b"])
        self.assertEqual(best.agents[0].model, "qwen3-coder-30b")
        better = conductor.better_picks(team, picks, best, best_picks)
        self.assertEqual([(b["name"], b["model"], b["instead_of"]) for b in better],
                         [("code", "qwen3-coder-30b", "gpt-oss-20b")])
        self.assertIn("instead of", conductor.format_better(better))
        state = conductor.team_state(team, picks, {}, better)
        self.assertEqual(state["better"][0]["gpu"], "CUDA0")
        # nothing downloaded that fits: the list's choice, and nothing to propose
        team, picks = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan, have=lambda e: False)
        self.assertEqual([a.model for a in team.agents], [a.model for a in best.agents])
        self.assertEqual(conductor.better_picks(team, picks, best, best_picks), [])

    def test_not_enough_cards_or_models(self):
        devices, host = _e5()
        with self.assertRaisesRegex(ValueError, "at least two cards"):
            conductor.pick_team(ENTRIES, devices[:1], host, 8192, _profile, _plan)
        # a card on another PC that only lends its cards is no seat of its own
        lent = Device("far", 22 * GIB, 820e9, rpc="10.0.0.2:50052")
        with self.assertRaisesRegex(ValueError, "at least two cards"):
            conductor.pick_team(ENTRIES, [devices[0], lent], host, 8192, _profile, _plan)
        with self.assertRaisesRegex(ValueError, "can conduct"):
            conductor.pick_team([e for e in ENTRIES if e["id"] == "llama-70b"], devices, host, 8192, _profile, _plan)

    def test_team_command(self):
        from unittest import mock

        from gpuensemble_planner import cli

        devices, host = _e5()
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.object(cli, "_hardware", return_value=(devices, host)), \
                mock.patch.object(cli, "load_catalog", return_value=ENTRIES), \
                mock.patch.object(cli, "profile_of", lambda e, fetch=True: _profile(e)), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            path = os.path.join(d, "team.json")
            self.assertEqual(cli.main(["team", "--save", path]), 0)
            team = conductor.load_team(path)
            with mock.patch.object(cli, "_hardware", return_value=_e5(far=True)), \
                    mock.patch.object(cli, "find_local", lambda e, d=None: "/m/x.gguf" if e["id"] == "gpt-oss-20b" else None):
                self.assertEqual(cli.main(["team", "--save", path]), 0)
                here = conductor.load_team(path)
                self.assertEqual(cli.main(["team", "--best", "--save", path]), 0)
                best = conductor.load_team(path)
        self.assertEqual(team.conductor.gpu, "CUDA0")
        # with gpt-oss-20b downloaded, it takes the 2080 Ti for code; the coder model, ranked higher, is proposed
        self.assertEqual(here.agents[0].model, "gpt-oss-20b")
        self.assertIn("better models in the list", out.getvalue())
        self.assertEqual(best.agents[0].model, "qwen3-coder-30b")
        self.assertIn("1 more model(s) in the list are not read yet", out.getvalue())


class RunFileTest(unittest.TestCase):
    def test_monitor_shows_each_member(self):
        from gpuensemble_planner import monitor

        devices, host = _e5(far=True)
        team, _ = conductor.pick_team(ENTRIES, devices, host, 8192, _profile, _plan)
        seats = conductor.seat_team(team, devices, host, 8192, lambda n: (_profiles()[n], None), _plan)
        info = conductor.run_info(seats, "0.0.0.0", 8080)
        info["ready"] = 1.0
        self.assertEqual(info["host"], "127.0.0.1")
        self.assertEqual(monitor.remote_endpoints(info), ["100.64.0.20:50052"])  # its cards are read too
        smi = ("0, NVIDIA GeForce RTX 2080 Ti, 9810, 11264, 71, 64, 1905, 2100, 180.52, P2\n"
               "1, NVIDIA GeForce RTX 2080 SUPER, 7302, 8192, 58, 31, 390, 2100, 41.10, P5\n")
        counters = {8091: "llamacpp:tokens_predicted_total 300\nllamacpp:tokens_predicted_seconds_total 10\n"
                          "llamacpp:requests_processing 1\n"}
        status = {"active": [{"agent": "code", "task": "write fizzbuzz", "seconds": 2.0}], "done": []}
        asked = []

        class Remote:
            def read(self, endpoints):
                card = monitor.parse_gpus("0, NVIDIA GeForce RTX 4090, 18000, 24564, 50, 90, 2520, 3105, 300.0, P2\n")
                return [dict(card[0], rpc=endpoints[0], pc="PC4090")], []

        def metrics(h, port):
            asked.append(port)
            text = counters.get(port)
            return monitor.parse_metrics(text) if text else None

        out = []
        monitor.watch(1.0, 1, out.append, read_run_=lambda: info, read_gpus_=lambda: monitor.parse_gpus(smi),
                      read_metrics_=metrics, remote_=Remote(), read_status_=lambda h, p: status)
        snap = out[0]
        self.assertEqual(sorted(asked), [8090, 8091, 8092])  # each member's server, not the gateway
        self.assertEqual(snap["mode"], "conductor")
        code = next(m for m in snap["members"] if m["name"] == "code")
        self.assertEqual((code["speed"], code["busy"], code["task"]), (30.0, True, "write fizzbuzz"))
        self.assertTrue(snap["busy"])
        self.assertEqual([g.get("member") for g in snap["gpus"]], ["code", "reasoning", "conductor"])
        text = monitor.format_text(snap)
        self.assertIn("agent code", text)
        self.assertIn("working on: write fizzbuzz", text)
        self.assertIn("[conductor]", text)
        json.dumps(snap)  # the app reads it as JSON


@contextlib.contextmanager
def tempfile_team(data):
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "team.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        yield path


if __name__ == "__main__":
    unittest.main()
