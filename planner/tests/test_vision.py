import base64
import copy
import io
import json
import os
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import chatpage, conductor, hub, imagegen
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
        # llmfan46's Gemma-4-E4B names it after the model (2026-12-04)
        self.assertEqual(hub.select_mmproj([hub.RemoteFile("gemma-4-E4B-it-ultra-uncensored-heretic-Q4_K_M.gguf", 5),
                                            hub.RemoteFile("gemma-4-E4B-it-mmproj-BF16.gguf", 1)]).path,
                         "gemma-4-E4B-it-mmproj-BF16.gguf")
        self.assertFalse(hub.is_projector("mmprojector-notes.gguf"))
        self.assertFalse(hub.is_projector("mmproj-F16.bin"))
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


def concerto_team(conductor_sees=True, agent_sees=False):
    """The E5's team of 2026-12-04: a conductor that sees, code on another PC, picture and video members."""
    agents = [{"name": "code", "role": "code", "model": "qwen3-coder-next", "gpu": "192.168.1.23"},
              {"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "CUDA0"},
              {"name": "video", "role": "video", "model": "minimax-h3-flash", "gpu": "100.64.0.20"}]
    if agent_sees:
        agents.append({"name": "eyes", "role": "general", "model": "qwen3.5-27b", "gpu": "CUDA2", "see": True})
    return conductor.parse_team({"conductor": {"model": "qwen3.6-35b-a3b", "gpu": "CUDA1", "see": conductor_sees},
                                 "agents": agents}, base_port=9000)


class VideoOfAttachedPictureTest(unittest.TestCase):
    """The E5, 2026-12-04: 「画像のキャラをモデルに動画を 5 本作製して」 with a picture; the conductor (which
    sees) answered by itself that videos were outside its field."""

    ASK = "画像のキャラをモデルに動画を 5 本作製して\n内容は任せる"

    def run_one(self, t, replies):
        bodies, made = [], []

        def post(port, body):
            bodies.append((port, body))
            return replies.pop(0)

        def video(agent, prompt, shape, seconds, progress):
            made.append(prompt)
            return imagegen.Video(b"v", "mp4", "video/mp4", 1.0, 864, 480, 39, 24)
        o = conductor.Orchestra(t, post=post, picture=lambda *a: self.fail("no picture"), video=video)
        return o.answer({"messages": [asking(self.ASK, PICTURE)]}), bodies, made

    def test_a_conductor_that_sees_describes_the_character_to_the_video_member(self):
        clip = {"task": "An anime girl with long white hair and a red umbrella twirls in the rain"}
        out, bodies, made = self.run_one(concerto_team(), [
            reply("", [("ask_video", clip)] * 5), reply("4 本作りました。残りの 1 本はもう一度頼んでください。")])
        first = bodies[0][1]
        self.assertEqual([x["function"]["name"] for x in first["tools"]], ["ask_video"])
        self.assertEqual(first["tool_choice"], "required")
        self.assertEqual(first["messages"][1]["content"][1], PICTURE)  # it sees the picture
        system = first["messages"][0]["content"]
        self.assertIn("describe the subject of the pictures in detail", system)
        self.assertNotIn("only for work the pictures do not need", system)
        self.assertEqual(len(made), conductor.MAX_MEDIA_JOBS)  # five asked, four made
        self.assertEqual(len(out["x_conductor"]["pictures"]), 4)
        self.assertEqual(sum("problem" in a for a in out["x_conductor"]["asked"]), 1)

    def test_a_conductor_that_cannot_see_asks_for_a_description_then_the_video(self):
        t = concerto_team(conductor_sees=False, agent_sees=True)
        out, bodies, made = self.run_one(t, [
            reply("", [("ask_eyes", {"task": "Describe the character.", "hand_over": True})]),
            reply("A girl with long white hair, red kimono, red umbrella."),
            reply("", [("ask_video", {"task": "A girl with long white hair in a red kimono walks in the rain"})]),
            reply("動画を作りました。")])
        ports = [p for p, _ in bodies]
        self.assertEqual(ports, [9000, 9004, 9000, 9000])
        self.assertEqual([x["function"]["name"] for x in bodies[0][1]["tools"]], ["ask_eyes"])
        # the description is not handed to the user: the next round must ask the video member
        second = bodies[2][1]
        self.assertEqual([x["function"]["name"] for x in second["tools"]], ["ask_video"])
        self.assertEqual(second["tool_choice"], "required")
        self.assertEqual(made, ["A girl with long white hair in a red kimono walks in the rain"])
        self.assertIsNone(out["x_conductor"]["handed_to"])

    def test_the_conductor_knows_its_team(self):
        b = conductor.team_briefing(concerto_team())
        self.assertIn("You: the conductor, model qwen3.6-35b-a3b, on CUDA1 of this PC", b)
        self.assertIn("You have no field of your own", b)
        self.assertIn("small talk and everyday questions that no field covers you answer yourself", b)
        self.assertIn("- video (動画): model minimax-h3-flash, on another PC.", b)
        self.assertIn("ask_video with an English description of one clip", b)
        self.assertIn("- code (コード): model qwen3-coder-next, on another PC.", b)
        self.assertIn("- image (画像): model z-image-turbo, on CUDA0 of this PC.", b)
        o = conductor.Orchestra(concerto_team(), post=lambda p, b: reply("こんにちは。"))
        o.leave_out("video")
        self.assertNotIn("- video", o.briefing)

    def test_the_conductor_is_never_out_of_field(self):
        self.assertIn("Never answer that a request is outside your field", conductor.CONDUCTOR_PROMPT)
        self.assertIn(f"At most {conductor.MAX_MEDIA_JOBS} pictures or videos", conductor.CONDUCTOR_PROMPT)


class VideoFollowUpTest(unittest.TestCase):
    """The E5, 2026-12-04: follow-ups in a video chat ("やりなおし", "プロンプトを整備してから送ってね") named no
    video, so the conductor answered 「送信しました」 without calling the video member; questions such as
    「動画はいつごろできる？」 were forced to the video member and started new clips."""

    CLIP = "![a girl in the rain](/conductor/media/20261204-130158-dd07984f.mp4)"

    def chat(self, last):
        return [{"role": "user", "content": "このイラストを動く動画にして"},
                {"role": "assistant", "content": "動画を作りました。\n\n" + self.CLIP},
                {"role": "user", "content": last}]

    def run_one(self, messages, replies, stream=False):
        bodies, made = [], []

        def post(port, body):
            bodies.append(copy.deepcopy(body))
            return replies.pop(0)

        def video(agent, prompt, shape, seconds, progress):
            made.append(prompt)
            return imagegen.Video(b"v", "mp4", "video/mp4", 1.0, 864, 480, 39, 24)
        o = conductor.Orchestra(concerto_team(conductor_sees=False), post=post,
                                picture=lambda *a: self.fail("no picture"), video=video)
        return o.answer({"messages": messages}), bodies, made

    def test_which_messages_ask_for_a_video(self):
        asks = conductor.is_video
        self.assertTrue(asks(self.chat("衣装が違うのでやりなおし")))
        self.assertTrue(asks(self.chat("あなたがプロンプトの内容を詳しく整備してから送ってね")))
        self.assertTrue(asks(self.chat("全然キャラクターが違うので元の画像をよく分析して反映して")))
        self.assertTrue(asks(self.chat("もう1本作って")))
        self.assertFalse(asks(self.chat("動画はいつごろできる？")))
        self.assertFalse(asks(self.chat("今は作業中？")))
        self.assertFalse(asks(self.chat("ちゃんと作業が始まっているか確認して")))
        self.assertFalse(asks(self.chat("ありがとう")))
        # outside a video chat a redo is not a video
        self.assertFalse(asks([{"role": "user", "content": "このコードを直して"}]))
        self.assertTrue(asks([{"role": "user", "content": "猫の動画を作って"}]))
        # a picture attached and asked to move (the E5, 2026-12-04: no video member was asked)
        pic = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
        self.assertTrue(asks([{"role": "user", "content": [{"type": "text", "text": "この絵を動かして"}, pic]}]))
        self.assertTrue(asks([{"role": "user", "content": [{"type": "text", "text": "animate this"}, pic]}]))
        self.assertFalse(asks([{"role": "user", "content": "この絵を動かして"}]))  # no picture: ask what is meant
        self.assertFalse(asks([{"role": "user", "content": [{"type": "text", "text": "この猫は何色？"}, pic]}]))

    def test_a_redo_goes_to_the_video_member(self):
        out, bodies, made = self.run_one(self.chat("あなたがプロンプトの内容を詳しく整備してから送ってね"), [
            reply("", [("ask_video", {"task": "A girl with long white hair walks in the rain"})]),
            reply("作り直しました。")])
        self.assertEqual([x["function"]["name"] for x in bodies[0]["tools"]], ["ask_video"])
        self.assertEqual(bodies[0]["tool_choice"], "required")
        self.assertEqual(made, ["A girl with long white hair walks in the rain"])

    def test_a_status_question_starts_no_clip(self):
        out, bodies, made = self.run_one(self.chat("動画はいつごろできる？"), [
            reply("動画はもう完成して、上に表示されています。")])
        self.assertNotIn("tool_choice", bodies[0])
        self.assertEqual(made, [])
        self.assertIn("nothing goes on running between messages", bodies[0]["messages"][0]["content"])

    def test_sent_without_a_call_is_sent_after_all(self):
        claim = "承知しました。動画担当エージェントに、プロンプトを整備して送信しました。少しお待ちください。"
        out, bodies, made = self.run_one(self.chat("ありがとう、次は夜の場面で"), [
            reply(claim),
            reply("", [("ask_video", {"task": "The same girl at night under the moon"})]),
            reply("夜の場面を作りました。")])
        self.assertNotIn("tool_choice", bodies[0])  # not seen as a video request
        retry = bodies[1]
        self.assertEqual(retry["tool_choice"], "required")
        self.assertEqual(retry["messages"][-2], {"role": "assistant", "content": claim})
        self.assertIn("called no tool", retry["messages"][-1]["content"])
        self.assertEqual(made, ["The same girl at night under the moon"])
        # the claim and the note are not left in the conversation the conductor answers from
        self.assertNotIn(claim, [m.get("content") for m in bodies[2]["messages"]])
        self.assertEqual(out["choices"][0]["message"]["content"].split("\n\n")[0], "夜の場面を作りました。")

    def test_an_honest_answer_is_left_alone(self):
        out, bodies, made = self.run_one(self.chat("ありがとう"), [reply("どういたしまして。")])
        self.assertEqual(len(bodies), 1)
        self.assertEqual(out["choices"][0]["message"]["content"], "どういたしまして。")

    def test_the_copied_note_is_taken_out(self):
        out, _, _ = self.run_one(self.chat("ありがとう"), [reply("どういたしまして。" + conductor.MEDIA_NOTE)])
        self.assertEqual(out["choices"][0]["message"]["content"], "どういたしまして。")
        shown = []
        f = conductor.NoteFilter(shown.append)
        for piece in ["はい。(a picture or ", "video made by the team was shown here)", " 以上", "です。(a"]:
            f.feed(piece)
        f.flush()
        self.assertEqual("".join(shown), "はい。 以上です。(a")


def png(width, height):
    import struct
    return b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">II", width, height) + b"\x08\x06\0\0\0"


class VideoFromPictureTest(unittest.TestCase):
    """2026-12-04: told the character in words, MiniMax H3 drew someone else; the user's picture now
    goes to the video member as the clip's first frame."""

    PORTRAIT = {"type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(948, 1659)).decode()}}

    def h3_team(self, conductor_sees=True):
        return conductor.parse_team({
            "conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0", "see": conductor_sees},
            "agents": [{"name": "video", "role": "video", "model": "minimax-h3", "gpu": "100.64.0.20"},
                       {"name": "general", "role": "general", "model": "gemma-4-e4b", "gpu": "192.168.1.23"}]},
            base_port=9000)

    def run_one(self, t, messages, replies):
        bodies, made = [], []

        def post(port, body):
            bodies.append(copy.deepcopy(body))
            return replies.pop(0)

        def video(agent, prompt, shape, seconds, progress, picture=None):
            made.append((prompt, shape, picture))
            return imagegen.Video(b"v", "mp4", "video/mp4", 1.0, 1088, 1920, 124, 24)
        o = conductor.Orchestra(t, post=post, picture=lambda *a: self.fail("no picture"), video=video)
        return o.answer({"messages": messages}), bodies, made

    def test_the_picture_is_the_first_frame(self):
        out, bodies, made = self.run_one(self.h3_team(), [asking("このイラストを動く動画にして", self.PORTRAIT)], [
            reply("", [("ask_video", {"task": "She twirls her red umbrella and smiles"})]), reply("作りました。")])
        tool = bodies[0]["tools"][0]["function"]
        self.assertIn("first frame", tool["description"])
        self.assertIn("from_picture", tool["parameters"]["properties"])
        self.assertEqual(bodies[0]["tool_choice"], "required")
        self.assertIn("starts each clip from the user's picture", bodies[0]["messages"][0]["content"])
        [(prompt, shape, picture)] = made
        self.assertEqual(prompt, "She twirls her red umbrella and smiles")
        self.assertEqual(shape, "portrait")  # the picture's shape
        self.assertEqual(picture, (png(948, 1659), "png"))
        self.assertTrue(out["x_conductor"]["pictures"][0]["from_picture"])

    def test_a_conductor_that_cannot_see_still_sends_the_picture(self):
        out, bodies, made = self.run_one(self.h3_team(conductor_sees=False),
                                         [asking("このキャラで動画を作って", self.PORTRAIT)], [
            reply("", [("ask_video", {"task": "She walks forward", "shape": "landscape"})]), reply("作りました。")])
        self.assertEqual([x["function"]["name"] for x in bodies[0]["tools"]], ["ask_video"])
        self.assertIn("the video agent gets the latest one", bodies[0]["messages"][0]["content"])
        [(prompt, shape, picture)] = made
        self.assertEqual(shape, "landscape")  # the conductor's choice wins
        self.assertEqual(picture[1], "png")

    def test_a_redo_later_starts_from_the_same_picture(self):
        messages = [asking("このイラストを動く動画にして", self.PORTRAIT),
                    {"role": "assistant", "content": "作りました。\n\n![x](/conductor/media/20261204-1-ab.mp4)"},
                    {"role": "user", "content": "もっと大きく動くようにやりなおし"}]
        _, _, made = self.run_one(self.h3_team(), messages, [
            reply("", [("ask_video", {"task": "She dances"})]), reply("作り直しました。")])
        self.assertEqual(made[0][2][1], "png")

    def test_not_from_the_picture_when_told(self):
        _, _, made = self.run_one(self.h3_team(), [asking("この絵とは関係なく海の動画を作って", self.PORTRAIT)], [
            reply("", [("ask_video", {"task": "Waves on a beach", "from_picture": False})]), reply("作りました。")])
        self.assertEqual(made, [("Waves on a beach", "landscape", None)])

    def test_picture_sizes(self):
        self.assertEqual(imagegen.picture_size(png(948, 1659)), (948, 1659))
        self.assertEqual(imagegen.shape_of(png(948, 1659)), "portrait")
        self.assertEqual(imagegen.shape_of(png(1920, 1080)), "landscape")
        self.assertEqual(imagegen.shape_of(png(1000, 1000)), "square")
        jpeg = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00" \
               b"\xff\xc0\x00\x11\x08\x02\xd0\x05\x00\x03"
        self.assertEqual(imagegen.picture_size(jpeg), (1280, 720))
        self.assertEqual(imagegen.shape_of(b"nothing"), "landscape")


def frame(width, height):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png(width, height)).decode()}}


class AttachedVideoTest(unittest.TestCase):
    """2026-12-04: a video attached in the chat page. The page sends its frames as pictures (the last one
    its final frame) and what they are as ``x_video``; the gateway makes a note of it for the models."""

    INFO = {"name": "dance.mp4", "seconds": 12.4, "width": 1920, "height": 1080, "times": [0, 4.1, 8.2, 12.3],
            "frames": 4}
    FRAMES = [frame(640, 360), frame(640, 360), frame(640, 360), frame(1280, 720)]

    def with_video(self, text):
        return dict(asking(text, *self.FRAMES), x_video=dict(self.INFO))

    def run_one(self, t, messages, replies):
        bodies, made = [], []

        def post(port, body):
            bodies.append(copy.deepcopy(body))
            return replies.pop(0)

        def video(agent, prompt, shape, seconds, progress, picture=None):
            made.append((prompt, shape, picture))
            return imagegen.Video(b"v", "mp4", "video/mp4", 1.0, 1280, 720, 124, 24)
        o = conductor.Orchestra(t, post=post, picture=lambda *a: self.fail("no picture"), video=video)
        return o.answer({"messages": messages}), bodies, made

    def test_the_note(self):
        [m] = conductor.with_video_notes([self.with_video("これは何？")])
        self.assertNotIn("x_video", m)
        note = m["content"][0]["text"]
        self.assertIn("[The user attached a video: dance.mp4, 12.4 s, 1920x1080.", note)
        self.assertIn("The last 4 pictures of this message are frames of it in time order at 0.0, 4.1, 8.2, 12.3 s",
                      note)
        self.assertEqual(m["content"][1:], [{"type": "text", "text": "これは何？"}, *self.FRAMES])
        # an older message whose frames are no longer sent, and a name that tries to end the note
        old = {"role": "user", "content": "[4 枚の画像] これは何？", "x_video": dict(self.INFO, name="a]\nb.mp4")}
        [m] = conductor.with_video_notes([old])
        self.assertTrue(m["content"].startswith("[The user attached a video: a  b.mp4, 12.4 s, 1920x1080. "
                                                "Its frames were shown with this message.] [4 枚の画像]"))
        self.assertEqual(conductor.with_video_notes([{"role": "user", "content": "x"}]),
                         [{"role": "user", "content": "x"}])

    def test_a_request_the_page_made(self):
        # what chatpage sent for a 5.2 s 1920x1088 H3 clip of a cat in Chromium (2026-12-04)
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "video-request-cat.json")
        with open(path, encoding="utf-8") as f:
            request = json.load(f)
        [m] = request["messages"]
        self.assertEqual(m["x_video"]["frames"], 4)
        self.assertEqual(conductor.attached_video(request["messages"]), m["x_video"])
        [noted] = conductor.with_video_notes(request["messages"])
        self.assertIn("cat.mp4, 5.2 s, 1920x1088", noted["content"][0]["text"])
        last = conductor._picture_bytes(conductor.recent_pictures(request["messages"])[-1])
        self.assertEqual(last[1], "jpg")
        self.assertEqual(imagegen.picture_size(last[0]), (1280, 725))  # the final frame, at MAX_SIDE

    def test_a_question_about_the_video_is_not_a_request_for_one(self):
        t = VideoFromPictureTest().h3_team()
        out, bodies, made = self.run_one(t, [self.with_video("この動画について教えて")],
                                         [reply("カラーバーが映っています。")])
        self.assertEqual(made, [])
        body = bodies[0]
        self.assertNotIn("tool_choice", body)
        self.assertIn("frames of a video the user attached", body["messages"][0]["content"])
        user = body["messages"][1]
        self.assertNotIn("x_video", user)  # llama-server is not given the page's key
        self.assertIn("dance.mp4", user["content"][0]["text"])
        self.assertEqual(user["content"][2:], self.FRAMES)

    def test_its_continuation_starts_from_the_final_frame(self):
        t = VideoFromPictureTest().h3_team()
        out, bodies, made = self.run_one(t, [self.with_video("この動画の続きを作って")], [
            reply("", [("ask_video", {"task": "She keeps dancing and turns to the camera"})]), reply("作りました。")])
        self.assertEqual(bodies[0]["tool_choice"], "required")
        self.assertIn("continues the user's video from where it ends", bodies[0]["messages"][0]["content"])
        [(prompt, shape, picture)] = made
        self.assertEqual(picture, (png(1280, 720), "png"))  # the final frame
        self.assertEqual(shape, "landscape")

    def test_a_seeing_member_is_told_they_are_frames(self):
        t = team(conductor_sees=False, agent_sees=True)
        out, bodies, _ = self.run_one(t, [self.with_video("この動画では何が起きている？")], [
            reply("", [("ask_eyes", {"task": "What happens in the video?", "hand_over": True})]),
            reply("A woman dances.")])
        conductor_body, eyes_body = bodies[0], bodies[1]
        self.assertEqual(eyes_body["messages"][1]["content"][1]["text"][:28], "[The user attached a video: ")
        self.assertEqual(eyes_body["messages"][1]["content"][2:], self.FRAMES)
        # the conductor that cannot see gets the note in its text
        self.assertIn("dance.mp4", conductor_body["messages"][1]["content"])
        self.assertIn("frames of a video", conductor_body["messages"][0]["content"])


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
        self.assertIn('accept="image/*', page)
        self.assertIn(f"const MAX_SIDE = {chatpage.MAX_SIDE};", page)
        self.assertNotIn("__MAX_SIDE__", page)
        self.assertIn("image_url", page)
        self.assertIn("messages: outgoing()", page)

    def test_the_page_can_add_a_video(self):
        page = chatpage.PAGE
        self.assertIn('accept="image/*,video/*"', page)
        self.assertIn(f"const FRAME_SIDE = {chatpage.FRAME_SIDE}, FRAMES_MIN = {chatpage.FRAMES_MIN}", page)
        self.assertNotIn("__FRAME", page)
        self.assertIn("x_video: m.video", page)
        self.assertIn("pending.concat(video.frames)", page)  # the final frame is the latest picture


if __name__ == "__main__":
    unittest.main()
