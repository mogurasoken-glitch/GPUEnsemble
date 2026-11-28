import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import chatpage, conductor, hub
from gpuensemble_planner.devices import GIB, Device, Host

try:  # run by discover (-s tests) or by name (tests.test_vision)
    import test_conductor as tc
except ImportError:
    from tests import test_conductor as tc

JPEG = "data:image/jpeg;base64,/9j/4AAQSkZJRgABAQ=="
PICTURE = {"type": "image_url", "image_url": {"url": JPEG}}


def reply(content="", calls=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(calls)]
    return {"choices": [{"message": msg}]}


def team(conductor_sees=False, agent_sees=True, painter=False):
    agents = [{"name": "code", "role": "code", "model": "qwen3-coder-30b", "gpu": "CUDA1"},
              {"name": "eyes", "role": "general", "model": "qwen3.5-27b", "gpu": "CUDA2", "see": agent_sees}]
    if painter:
        agents.append({"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "CUDA3"})
    return conductor.parse_team({"conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0", "see": conductor_sees},
                                 "agents": agents}, base_port=9000)


def asking(text, *pictures):
    return {"role": "user", "content": [{"type": "text", "text": text}, *pictures]}


class ProjectorFileTest(unittest.TestCase):
    def test_which_projector(self):
        files = [hub.RemoteFile("Qwen3.8-27B-Q4_K_M.gguf", 16),
                 hub.RemoteFile("mmproj-F32.gguf", 4), hub.RemoteFile("mmproj-BF16.gguf", 2),
                 hub.RemoteFile("mmproj-F16.gguf", 2), hub.RemoteFile("old/mmproj-F16.gguf", 2)]
        self.assertEqual(hub.select_mmproj(files).path, "mmproj-F16.gguf")
        self.assertEqual(hub.select_mmproj(files[:3]).path, "mmproj-BF16.gguf")
        # bartowski's way of naming it
        self.assertEqual(hub.select_mmproj([hub.RemoteFile("mmproj-Qwen_Qwen3.8-27B-f16.gguf", 1),
                                            hub.RemoteFile("mmproj-Qwen_Qwen3.8-27B-bf16.gguf", 1)]).path,
                         "mmproj-Qwen_Qwen3.8-27B-f16.gguf")
        with self.assertRaisesRegex(LookupError, "cannot see"):
            hub.select_mmproj(files[:1])
        # the model itself never takes the projector's place
        self.assertEqual([f.path for f in hub.select_gguf(files, "Q4_K_M")], ["Qwen3.8-27B-Q4_K_M.gguf"])

    def test_found_and_downloaded_next_to_the_model(self):
        entry = {"id": "qwen3.8-27b", "name": "Qwen3.8 27B", "hf_repo": "someone/Qwen3.8-27B-GGUF"}
        listing = [{"type": "file", "path": "Qwen3.8-27B-Q4_K_M.gguf", "size": 16},
                   {"type": "file", "path": "mmproj-F16.gguf", "size": 5}]

        class Response(io.BytesIO):
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *a):
                self.close()
        urls = []

        def opener(req, timeout=None):
            urls.append(req.full_url)
            return Response(json.dumps(listing).encode() if "/api/" in req.full_url else b"12345")
        with tempfile.TemporaryDirectory() as base:
            self.assertIsNone(hub.find_mmproj(entry, base))
            with self.assertRaisesRegex(LookupError, "not downloaded"):
                hub.pull_mmproj(entry, base, opener=opener, say=lambda s: None, confirm=lambda q: False)
            asked = []
            path = hub.pull_mmproj(entry, base, opener=opener, say=lambda s: None,
                                   confirm=lambda q: asked.append(q) or True)
            self.assertIn("picture reader", asked[0])
            self.assertEqual(path, os.path.join(hub.local_path(entry, base), "mmproj-F16.gguf"))
            self.assertTrue(urls[-1].endswith("/someone/Qwen3.8-27B-GGUF/resolve/main/mmproj-F16.gguf"))
            self.assertEqual(hub.find_mmproj(entry, base), path)
            # found on disk: no network
            n = len(urls)
            self.assertEqual(hub.pull_mmproj(entry, base, opener=opener), path)
            self.assertEqual(len(urls), n)


class TeamTest(unittest.TestCase):
    def test_which_models_see(self):
        for i in ("qwen3.8-27b", "qwen3.5-9b", "gemma-4-31b", "ministral-3-14b", "nemotron-3.5-super-vl"):
            self.assertTrue(conductor.can_see({"id": i}), i)
        for i in ("gpt-oss-20b", "qwen3-32b", "qwen3-coder-next", "devstral-2-123b"):
            self.assertFalse(conductor.can_see({"id": i}), i)
        self.assertFalse(conductor.can_see({"id": "gemma-4-31b", "vision": False}))
        self.assertTrue(conductor.can_see({"id": "my-vl", "vision": True}))

    def test_team_file(self):
        t = team()
        self.assertEqual([m.see for m in t.members], [False, False, True])
        again = conductor.parse_team(conductor.team_json(t))
        self.assertEqual([m.see for m in again.members], [False, False, True])
        self.assertNotIn("see", conductor.team_json(t)["agents"][0])
        with self.assertRaisesRegex(ValueError, "picture member"):
            conductor.parse_team({"conductor": {"model": "a", "gpu": "CUDA0"},
                                  "agents": [{"name": "image", "role": "image", "model": "z-image-turbo",
                                              "gpu": "CUDA1", "see": True}]})
        tool = {x["function"]["name"]: x for x in conductor.tools_for(t.agents)}
        self.assertIn("sees the pictures", tool["ask_eyes"]["function"]["description"])
        self.assertNotIn("sees the pictures", tool["ask_code"]["function"]["description"])

    def test_seats_keep_room_for_the_projector(self):
        devices = [Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0"),
                   Device("A", 10 * GIB, 463e9, llama_device="CUDA1"),
                   Device("B", 10 * GIB, 463e9, llama_device="CUDA2")]
        host = Host(ram_bytes=52 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
        planned = {}

        def plan(m, d, h, context):
            planned[d[0].llama_device] = d[0].reserve_bytes
            return mock.Mock(cpu_bytes=0, tokens_per_second=40.0)
        with tempfile.TemporaryDirectory() as d:
            mmproj = os.path.join(d, "mmproj-F16.gguf")
            with open(mmproj, "wb") as f:
                f.truncate(GIB)
            seats = conductor.seat_team(team(), devices, host, 8192, lambda n: (n, None), plan,
                                        projector=lambda name: mmproj)
            self.assertEqual(seats[2].mmproj, mmproj)
            self.assertIsNone(seats[1].mmproj)
            self.assertEqual(planned["CUDA2"] - planned["CUDA1"], GIB + conductor.PROJECTOR_WORK_BYTES)
            self.assertIn("reads pictures", conductor.format_team(seats))
            self.assertEqual(devices[2].reserve_bytes, 1 * GIB)  # the card itself is left as it was

            def none(name):
                raise LookupError("no projector (mmproj .gguf) in this repository")
            t = team()
            seats = conductor.seat_team(t, devices, host, 8192, lambda n: (n, None), plan, projector=none)
            self.assertFalse(t.agents[1].see)
            self.assertIn("runs without reading pictures", conductor.format_team(seats))

    def test_a_member_on_another_pc_finds_its_projector_there(self):
        devices, host = tc._e5(far=True)
        t = conductor.parse_team({"conductor": {"model": "qwen3.8-27b", "gpu": "remote", "see": True},
                                  "agents": [{"name": "code", "role": "code", "model": "qwen3-32b", "gpu": "CUDA0"}]})
        seats = conductor.seat_team(t, devices, host, 8192, lambda n: (tc._profiles()[n], None), tc._plan,
                                    projector=lambda n: self.fail("not asked for a member on another PC"))
        self.assertTrue(t.conductor.see)  # asked of that PC when it starts the model (serving.ask)
        self.assertEqual(seats[0].notes, [])

    def test_pick_team_gives_one_member_eyes(self):
        entries = copy.deepcopy(tc.ENTRIES)
        for e in entries:
            e["vision"] = True
        devices, host = tc._e5()
        t, picks = conductor.pick_team(entries, devices, host, 8192, tc._profile, tc._plan)
        self.assertEqual([m.see for m in t.members], [True] + [False] * len(t.agents))
        self.assertIn("reads pictures", conductor.format_picks(t, picks))
        # the conductor on the other PC sees there too (its worker loads the projector)
        devices, host = tc._e5(far=True)
        t, picks = conductor.pick_team(entries, devices, host, 8192, tc._profile, tc._plan)
        self.assertEqual(t.conductor.gpu, "100.64.0.20")
        self.assertEqual([m.see for m in t.members], [True] + [False] * len(t.agents))
        # a conductor whose model cannot: the first agent that can
        for e in entries:
            e["vision"] = e["id"] != picks[0].entry["id"]
        t, _ = conductor.pick_team(entries, devices, host, 8192, tc._profile, tc._plan)
        self.assertFalse(t.conductor.see)
        self.assertEqual([a.see for a in t.agents], [True] + [False] * (len(t.agents) - 1))
        # nobody sees when no model can
        t, _ = conductor.pick_team(tc.ENTRIES, devices, host, 8192, tc._profile, tc._plan)
        self.assertFalse(any(m.see for m in t.members))


class OrchestraTest(unittest.TestCase):
    def run_one(self, t, messages, replies):
        bodies = []

        def post(port, body):
            bodies.append((port, body))
            return replies.pop(0)
        o = conductor.Orchestra(t, post=post, picture=lambda *a: self.fail("no picture is made"))
        return o.answer({"messages": messages}), bodies

    def test_the_conductor_asks_the_member_that_sees(self):
        out, bodies = self.run_one(team(painter=True), [asking("この写真に写っているものは？", PICTURE)], [
            reply("", [("ask_eyes", {"task": "What is in the picture?", "hand_over": True})]),
            reply("猫が窓辺に座っています。")])
        port, first = bodies[0]
        self.assertEqual(port, 9000)
        # only the seeing member's tool, and it must be used, though the message says 写真
        self.assertEqual([x["function"]["name"] for x in first["tools"]], ["ask_eyes"])
        self.assertEqual(first["tool_choice"], "required")
        # the conductor cannot see: the picture is a note in its text
        self.assertEqual(first["messages"][-1]["content"], "[1 picture(s) attached] この写真に写っているものは？")
        self.assertIn("the eyes agent can", first["messages"][0]["content"])
        # the member gets the picture with its task
        port, second = bodies[1]
        self.assertEqual(port, 9002)
        content = second["messages"][-1]["content"]
        self.assertEqual(content[0]["type"], "text")
        self.assertTrue(content[0]["text"].startswith("What is in the picture?"))
        self.assertEqual(content[1:], [PICTURE])
        self.assertEqual(out["choices"][0]["message"]["content"], "猫が窓辺に座っています。")
        self.assertEqual(out["x_conductor"]["handed_to"], "eyes")

    def test_a_conductor_that_sees_reads_it_itself(self):
        out, bodies = self.run_one(team(conductor_sees=True, agent_sees=False, painter=True),
                                   [asking("この間取り図の広さは？", PICTURE)], [reply("約 70 m² です。")])
        first = bodies[0][1]
        self.assertEqual(first["messages"][-1]["content"][1], PICTURE)
        self.assertNotIn("tool_choice", first)  # no picture made, no drawing forced
        self.assertEqual(len(first["tools"]), 3)
        self.assertIn("look at them yourself", first["messages"][0]["content"])
        self.assertEqual(out["choices"][0]["message"]["content"], "約 70 m² です。")

    def test_nobody_sees(self):
        _, bodies = self.run_one(team(agent_sees=False), [asking("これは何？", PICTURE)],
                                 [reply("この構成では画像を見られません。")])
        first = bodies[0][1]
        self.assertIn("no member of this team can see", first["messages"][0]["content"])
        self.assertIsInstance(first["messages"][-1]["content"], str)
        self.assertNotIn("tool_choice", first)

    def test_a_follow_up_is_about_the_earlier_picture(self):
        messages = [asking("これは何？", PICTURE), {"role": "assistant", "content": "猫です。"},
                    {"role": "user", "content": "何色？"}]
        _, bodies = self.run_one(team(), messages, [
            reply("", [("ask_eyes", {"task": "What colour is the cat?", "hand_over": True})]), reply("茶色です。")])
        first = bodies[0][1]
        self.assertNotIn("tool_choice", first)  # not forced: the last message has no picture
        self.assertIn("earlier in this conversation", first["messages"][0]["content"])
        self.assertEqual(bodies[1][1]["messages"][-1]["content"][1:], [PICTURE])

    def test_other_members_never_get_pictures(self):
        _, bodies = self.run_one(team(), [asking("この画面のコードを直して", PICTURE)], [
            reply("", [("ask_eyes", {"task": "Read the code in the screenshot."})]),
            reply("print('hi')"),
            reply("", [("ask_code", {"task": "Fix: print('hi'", "hand_over": True})]),
            reply("print('hi')")])
        ports = [p for p, _ in bodies]
        self.assertEqual(ports, [9000, 9002, 9000, 9001])
        self.assertEqual(len(bodies[2][1]["tools"]), 2)  # after the first round, every tool again
        self.assertIsInstance(bodies[3][1]["messages"][-1]["content"], str)


class OtherPcTest(unittest.TestCase):
    """A member on another PC: the main PC asks its worker to load the projector too."""

    def test_the_worker_loads_the_projector(self):
        from gpuensemble_planner import serving
        try:
            import test_serving as ts
        except ImportError:
            from tests import test_serving as ts
        lt = ts.LaunchTest()
        lt.setUp()
        with tempfile.TemporaryDirectory() as d:
            mmproj = os.path.join(d, "mmproj-F16.gguf")
            with open(mmproj, "wb") as f:
                f.truncate(GIB)
            ready = []
            asked = []

            def start(exe, command, path, extra, **options):
                lt.started.append((exe, command, path, extra, options))
                options["on_ready"]("127.0.0.1", 51234)
                return 0
            cards = [Device("RTX 4090", 24 * GIB, 820e9, llama_device="CUDA0")]
            planned = []
            real_plan = serving.make_plan

            def plan(model, devices, host, context):
                planned.append(devices[0].reserve_bytes)
                return real_plan(model, devices, host, context=context)
            with mock.patch.object(serving, "make_plan", plan):
                code = serving.launch("qwen3-32b", 8192, 51234, lt.log, lt.stop,
                                      lambda host, port, see=False: ready.append(see),
                                      devices=lambda: cards, host_of=lambda ram: Host(int(24 * GIB), 20e9, 17e9, threads=36),
                                      install=lambda log: ts.Install("b1", "cuda", "/opt/llama"),
                                      find=lambda entry, base: "/models/qwen.gguf", load=lambda path: ts.QWEN,
                                      start=start, see=True,
                                      projector=lambda entry, base=None, say=None: asked.append(entry["id"]) or mmproj)
            self.assertEqual(code, 0)
            self.assertEqual(asked, ["qwen3-32b"])
            extra = lt.started[0][3]
            self.assertEqual(extra[:2], ["--mmproj", mmproj])
            self.assertEqual(ready, [True])
            self.assertEqual(planned, [1 * GIB + GIB + conductor.PROJECTOR_WORK_BYTES])
            self.assertEqual(cards[0].reserve_bytes, 1 * GIB)

            # no projector: it runs as before and says so
            def none(entry, base=None, say=None):
                raise LookupError("no projector (mmproj .gguf) in this repository")
            lt.started.clear()
            ready.clear()
            serving.launch("qwen3-32b", 8192, 51234, lt.log, lt.stop, lambda host, port, see=False: ready.append(see),
                           devices=lambda: cards, host_of=lambda ram: Host(int(24 * GIB), 20e9, 17e9, threads=36),
                           install=lambda log: ts.Install("b1", "cuda", "/opt/llama"),
                           find=lambda entry, base: "/models/qwen.gguf", load=lambda path: ts.QWEN,
                           start=start, see=True, projector=none)
            self.assertNotIn("--mmproj", lt.started[0][3])
            self.assertEqual(ready, [False])
            self.assertIn("runs without reading pictures", lt.out.getvalue())

    def test_asked_and_told_over_the_network(self):
        from gpuensemble_planner import serving
        try:
            import test_serving as ts
        except ImportError:
            from tests import test_serving as ts
        got = []

        class Seeing(ts.Worker):
            def launch(self, model_id, ctx, port, log, stop, on_ready, see=False):
                got.append(see)
                return super().launch(model_id, ctx, port, log, stop,
                                      (lambda h, p: on_ready(h, p, see=True)) if see else on_ready)
        worker = Seeing(self)
        session = serving.ask("127.0.0.1", worker.port, "qwen3.8-27b", 8192, lambda s: None, see=True)
        self.assertTrue(session.see)
        session.close()
        self.assertTrue(worker.stopped.wait(5))
        worker.stopped.clear()
        session = serving.ask("127.0.0.1", worker.port, "qwen3.8-27b", 8192, lambda s: None)
        self.assertFalse(session.see)
        session.close()
        self.assertEqual(got, [True, False])
        # an older worker: it ignores "see" and its ready line does not say so
        self.assertTrue(worker.stopped.wait(5))
        class Old(ts.Worker):  # on the wire like an older worker: its ready line has no "see"
            def launch(self, model_id, ctx, port, log, stop, on_ready, **ignored):
                return super().launch(model_id, ctx, port, log, stop, on_ready)
        old = Old(self)
        session = serving.ask("127.0.0.1", old.port, "qwen3.8-27b", 8192, lambda s: None, see=True)
        self.assertFalse(session.see)
        session.close()


class ChatPageTest(unittest.TestCase):
    def test_the_page_can_add_pictures(self):
        page = chatpage.PAGE
        self.assertIn('id="attach"', page)
        self.assertIn('accept="image/*"', page)
        self.assertIn(f"const MAX_SIDE = {chatpage.MAX_SIDE};", page)
        self.assertNotIn("__MAX_SIDE__", page)
        self.assertIn("image_url", page)
        self.assertIn("messages: outgoing()", page)


if __name__ == "__main__":
    unittest.main()
