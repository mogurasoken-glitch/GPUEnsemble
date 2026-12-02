import base64
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.request
from unittest import mock

from gpuensemble_planner import cli, comfyvideo, conductor, hub, imagegen, preview
from gpuensemble_planner.devices import GIB, Device, Host


# Concerto mode is off in the public release (preview.py); these tests turn it on themselves.
_concerto = mock.patch.object(preview, "CONCERTO", True)


def setUpModule() -> None:
    _concerto.start()


def tearDownModule() -> None:
    _concerto.stop()

try:  # run by discover (-s tests) or by name (tests.test_imagegen)
    import test_conductor as tc
except ImportError:
    from tests import test_conductor as tc

PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==")


def picture_team(**extra):
    return conductor.parse_team({
        "conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0"},
        "agents": [{"name": "code", "role": "code", "model": "qwen3.5-9b", "gpu": "CUDA1"},
                   {"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "CUDA2"}],
        **extra,
    }, base_port=9000)


def reply(content="", calls=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(calls)]
    return {"choices": [{"message": msg}]}


class ModelListTest(unittest.TestCase):
    def test_every_model_names_its_parts(self):
        for m in imagegen.IMAGE_MODELS:
            self.assertTrue(m["license"])
            self.assertIn("diffusion_model", m["files"])
            for slot, part in m["files"].items():
                self.assertIn(slot, imagegen.OPTION)
                self.assertTrue(("quant" in part) != ("file" in part), slot)
        self.assertEqual(imagegen.find_model("Z-Image-Turbo")["id"], "z-image-turbo")
        with self.assertRaisesRegex(LookupError, "z-image-turbo"):
            imagegen.find_model("nope")

    def test_files_on_disk(self):
        model = imagegen.find_model("z-image-turbo")
        with tempfile.TemporaryDirectory() as base:
            self.assertIsNone(imagegen.find_files(model, base))
            for part, name in ((model["files"]["diffusion_model"], "z_image_turbo-Q4_K.gguf"),
                               (model["files"]["llm"], "Qwen3-4B-Instruct-2507-Q4_K_M.gguf")):
                folder = os.path.join(base, part["repo"].replace("/", "__"))
                os.makedirs(folder, exist_ok=True)
                open(os.path.join(folder, name), "wb").close()
            self.assertIsNone(imagegen.find_files(model, base))  # the VAE is still missing
            vae = model["files"]["vae"]
            path = os.path.join(base, vae["repo"].replace("/", "__"), *vae["file"].split("/"))
            os.makedirs(os.path.dirname(path))
            open(path, "wb").close()
            files = imagegen.find_files(model, base)
            self.assertTrue(files["diffusion_model"].endswith("z_image_turbo-Q4_K.gguf"))
            self.assertTrue(files["vae"].endswith("ae.safetensors"))


class InstallTest(unittest.TestCase):
    def test_backend(self):
        # the E5's driver is too old for the CUDA 12.8 build
        self.assertEqual(imagegen.choose_backend("win32", (560, 94))[0], "vulkan")
        self.assertEqual(imagegen.choose_backend("win32", (581, 57))[0], "cuda")
        self.assertEqual(imagegen.choose_backend("linux", (580, 1))[0], "vulkan")
        self.assertEqual(imagegen.choose_backend("win32", None)[0], "cpu")
        self.assertEqual(imagegen.choose_backend("win32", (581, 57), ["Radeon RX 7900"])[0], "vulkan")

    def test_release_files(self):
        import re

        names = ["sd-master-612-00a944f-bin-win-cuda12-x64.zip", "cudart-sd-bin-win-cu12-x64.zip",
                 "sd-master-612-00a944f-bin-win-vulkan-x64.zip",
                 "sd-master-612-00a944f-bin-Linux-Ubuntu-24.04-x86_64.zip",
                 "sd-master-612-00a944f-bin-Linux-Ubuntu-24.04-x86_64-vulkan.zip"]

        def match(platform, backend):
            return [n for p in imagegen.asset_patterns(platform, backend) for n in names if re.fullmatch(p, n)]
        self.assertEqual(match("win32", "cuda"), names[:2])
        self.assertEqual(match("win32", "vulkan"), [names[2]])
        self.assertEqual(match("linux", "cpu"), [names[3]])
        self.assertEqual(match("linux", "vulkan"), [names[4]])

    def test_the_card_by_its_name(self):
        devices = ["CPU\tIntel Xeon E5-2680", "Vulkan0\tNVIDIA GeForce RTX 2080 SUPER",
                   "Vulkan1\tNVIDIA GeForce RTX 2080 Ti", "Vulkan2\tNVIDIA GeForce RTX 2080 SUPER"]
        self.assertEqual(imagegen.device_for("RTX 2080 Ti", 0, devices), "Vulkan1")
        self.assertEqual(imagegen.device_for("NVIDIA GeForce RTX 2080 SUPER", 1, devices), "Vulkan2")
        with self.assertRaisesRegex(LookupError, "RTX 4090"):
            imagegen.device_for("RTX 4090", 0, devices)

    def test_command(self):
        argv = imagegen.command("sd-server", {"diffusion_model": "d.gguf", "llm": "q.gguf", "vae": "ae.safetensors"},
                                8093, "Vulkan1")
        self.assertEqual(argv[:5], ["sd-server", "--listen-ip", "127.0.0.1", "--listen-port", "8093"])
        for pair in (["--diffusion-model", "d.gguf"], ["--llm", "q.gguf"], ["--vae", "ae.safetensors"],
                     ["--backend", "Vulkan1"]):
            i = argv.index(pair[0])
            self.assertEqual(argv[i:i + 2], pair)


class GenerateTest(unittest.TestCase):
    def test_a_job_followed_to_its_picture(self):
        calls = []
        states = [{"status": "queued", "progress": {"stage": "queued"}},
                  {"status": "generating", "progress": {"stage": "sampling", "completed": 3, "total": 8}},
                  {"status": "completed", "started": 1000, "completed": 13500,
                   "result": {"images": [{"index": 0, "b64_json": base64.b64encode(PNG).decode()}]}}]

        def fetch(url, body):
            calls.append((url, body))
            if body is not None and url.endswith("/img_gen"):
                return {"id": "job_1", "status": "queued", "poll_url": "/sdcpp/v1/jobs/job_1"}
            return states.pop(0)
        seen = []
        pic = imagegen.generate(8093, "a cat", imagegen.find_model("z-image-turbo"), "landscape", seen.append,
                                fetch=fetch, sleep=lambda s: None)
        self.assertEqual(pic.png, PNG)
        self.assertEqual(pic.seconds, 12.5)
        self.assertEqual((pic.width, pic.height), imagegen.SIZES["landscape"])
        sent = calls[0][1]
        self.assertEqual(sent["prompt"], "a cat")
        self.assertEqual(sent["sample_params"]["sample_steps"], 8)
        self.assertEqual(calls[1][0], "http://127.0.0.1:8093/sdcpp/v1/jobs/job_1")
        self.assertIn("3/8", seen)

    def test_a_failed_job(self):
        def fetch(url, body):
            if url.endswith("/img_gen"):
                return {"id": "j"}
            return {"status": "failed", "error": {"message": "out of memory"}}
        with self.assertRaisesRegex(OSError, "out of memory"):
            imagegen.generate(1, "x", imagegen.find_model("z-image-turbo"), fetch=fetch, sleep=lambda s: None)


class PictureMemberTest(unittest.TestCase):
    def test_team_file_and_tools(self):
        example = conductor.load_team(os.path.join(os.path.dirname(__file__), "..", "examples",
                                                   "team-e5-4090-image.json"))
        self.assertEqual([a.is_image for a in example.agents], [False, True])
        t = picture_team()
        painter = t.agents[1]
        self.assertTrue(painter.is_image)
        self.assertEqual(painter.label, "画像")
        tool = {x["function"]["name"]: x for x in conductor.tools_for(t.agents)}["ask_image"]
        props = tool["function"]["parameters"]["properties"]
        self.assertIn("English", props["task"]["description"])
        self.assertEqual(props["size"]["enum"], list(imagegen.SIZES))
        self.assertNotIn("hand_over", props)

    def test_a_picture_goes_under_the_answer(self):
        t = picture_team()
        bodies = []
        replies = [reply("", [("ask_image", {"task": "a watercolour of a cat on a windowsill", "size": "landscape"})]),
                   reply("窓辺の猫の水彩画です。")]

        def post(port, body):
            bodies.append(body)
            self.assertEqual(port, 9000)  # only the conductor is asked through llama-server
            return replies.pop(0)
        made = []

        def picture(agent, prompt, size, progress):
            progress("4/8")
            made.append((agent.name, prompt, size))
            return imagegen.Picture(PNG, 9.5, 1216, 832)
        media = conductor.Media()
        o = conductor.Orchestra(t, post=post, picture=picture, media=media)
        out = o.answer({"messages": [{"role": "user", "content": "猫の絵を描いて"}]})
        # a picture request: only the picture tool, and it must be used
        self.assertEqual([x["function"]["name"] for x in bodies[0]["tools"]], ["ask_image"])
        self.assertEqual(bodies[0]["tool_choice"], "required")
        self.assertEqual(made, [("image", "a watercolour of a cat on a windowsill", "landscape")])
        # then the conductor only says what it shows, without tools
        self.assertNotIn("tools", bodies[1])
        self.assertIn("shown to the user", bodies[1]["messages"][-1]["content"])
        text = out["choices"][0]["message"]["content"]
        pics = out["x_conductor"]["pictures"]
        self.assertEqual(len(pics), 1)
        self.assertTrue(text.startswith("窓辺の猫の水彩画です。"))
        self.assertIn(f"]({pics[0]['url']})", text)
        self.assertEqual(media.get(pics[0]["url"].rsplit("/", 1)[1][:-4]), PNG)
        self.assertEqual(o.board.done[-1].progress, "4/8")

    def test_floor_plans_still_drawn_as_svg(self):
        t = picture_team()
        bodies = []

        def post(port, body):
            bodies.append(body)
            return reply("```svg\n<svg/>\n```")
        conductor.Orchestra(t, post=post, picture=lambda *a: None).answer(
            {"messages": [{"role": "user", "content": "6畳の寝室の間取り図を描いて"}]})
        self.assertNotIn("tools", bodies[0])

    def test_a_failed_picture_is_told(self):
        t = picture_team()
        replies = [reply("", [("ask_image", {"task": "a cat"})]), reply("描けませんでした。")]
        bodies = []

        def post(port, body):
            bodies.append(body)
            return replies.pop(0)

        def picture(*a):
            raise OSError("out of memory")
        out = conductor.Orchestra(t, post=post, picture=picture).answer(
            {"messages": [{"role": "user", "content": "猫の絵を描いて"}]})
        self.assertNotIn("pictures", out["x_conductor"])
        self.assertIn("out of memory", bodies[1]["messages"][-1]["content"])

    def test_the_gateway_serves_pictures_and_the_page_shows_them(self):
        import socket

        def free_port():
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                return s.getsockname()[1]
        media = conductor.Media()
        key = media.add(PNG)
        o = conductor.Orchestra(picture_team(), post=lambda p, b: reply("x"), media=media)
        port = free_port()
        server = conductor.make_gateway(o, "127.0.0.1", port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/media/{key}.png", timeout=5) as r:
                self.assertEqual(r.headers["Content-Type"], "image/png")
                self.assertEqual(r.read(), PNG)
            for bad in ("nope.png", "..%2F..%2Fetc.png", "20261126-000000-00000000.png"):
                with self.assertRaises(urllib.error.HTTPError) as e:
                    urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/media/{bad}", timeout=5)
                self.assertEqual(e.exception.code, 404)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/status", timeout=5) as r:
                members = json.loads(r.read())["members"]
            self.assertEqual([m["image"] for m in members], [False, False, True])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/chat", timeout=5) as r:
                page = r.read().decode("utf-8")
            self.assertIn("/conductor/media/", page)
            self.assertIn("画像を保存", page)
        finally:
            server.shutdown()
            server.server_close()

    def test_saved_to_a_folder(self):
        with tempfile.TemporaryDirectory() as d:
            key = conductor.Media(os.path.join(d, "pictures")).add(PNG)
            with open(os.path.join(d, "pictures", key + ".png"), "rb") as f:
                self.assertEqual(f.read(), PNG)

    def test_seated_without_a_plan(self):
        devices = [Device("RTX 4090", 22 * GIB, 820e9, llama_device="CUDA0"),
                   Device("RTX 2080 Ti", int(9.85 * GIB), 463e9, llama_device="CUDA1"),
                   Device("RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA2")]
        host = Host(ram_bytes=52 * GIB, cpu_bandwidth=36e9, expert_bandwidth=9e9, expert_path="cpu", threads=32)
        planned = []

        def plan(m, d, h, context):
            planned.append(d)
            return mock.Mock(cpu_bytes=0, tokens_per_second=50.0)
        seats = conductor.seat_team(picture_team(), devices, host, 8192, lambda n: (n, None), plan)
        self.assertEqual(len(planned), 2)  # the picture member is not planned as a language model
        self.assertIsNone(seats[2].plan)
        self.assertIn("pictures (stable-diffusion.cpp)", conductor.format_team(seats))


class PickWithPainterTest(unittest.TestCase):
    def test_the_painter_takes_its_card_first(self):
        devices, host = tc._e5(far=True)
        team, picks = conductor.pick_team(tc.ENTRIES, devices, host, 8192, tc._profile, tc._plan,
                                          painters=[{"model": "z-image-turbo", "gpu": "CUDA1"}])
        self.assertEqual(team.conductor.gpu, "100.64.0.20")
        self.assertEqual([(a.role, a.gpu) for a in team.agents], [("code", "CUDA0"), ("image", "CUDA1")])
        self.assertEqual(len(picks), len(team.members))
        self.assertIn("pictures", conductor.format_picks(team, picks))
        # the E5 alone: a conductor and a painter are a team
        devices, host = tc._e5()
        team, _ = conductor.pick_team(tc.ENTRIES, devices, host, 8192, tc._profile, tc._plan,
                                      painters=[{"model": "z-image-turbo", "gpu": "CUDA1"}])
        self.assertEqual([(m.role or "conductor", m.gpu) for m in team.members], [("conductor", "CUDA0"),
                                                                                   ("image", "CUDA1")])

    def test_image_option(self):
        devices, _ = tc._e5(far=True)
        args = mock.Mock(image="z-image-turbo", video=None)
        self.assertEqual(cli._painters(args, devices),
                         [{"model": "z-image-turbo", "gpu": "CUDA1", "role": "image"}])  # the smallest
        args.image = "z-image-turbo@CUDA0"
        self.assertEqual(cli._painters(args, devices)[0]["gpu"], "CUDA0")
        args.image = "z-image-turbo@100.64.0.20"
        with self.assertRaisesRegex(ValueError, "this PC"):
            cli._painters(args, devices)
        args.image = None
        self.assertEqual(cli._painters(args, devices), [])

    def test_video_option(self):
        devices, _ = tc._e5(far=True)
        args = mock.Mock(image="z-image-turbo", video="wan2.2-ti2v-5b")
        # the picture member on the smallest card, the video member on the largest one left
        self.assertEqual([(p["role"], p["gpu"]) for p in cli._painters(args, devices)],
                         [("image", "CUDA1"), ("video", "CUDA0")])
        args.video = "wan2.2-ti2v-5b@CUDA1"
        with self.assertRaisesRegex(ValueError, "a card each"):
            cli._painters(args, devices)
        args.image, args.video = None, "minimax-h3"  # run by ComfyUI, offered like the others
        self.assertEqual(cli._painters(args, devices), [{"model": "minimax-h3", "gpu": "CUDA0", "role": "video"}])
        args.video = "z-image-turbo"  # a picture model is not a video model
        with self.assertRaises(LookupError):
            cli._painters(args, devices)

    def test_a_video_member_in_the_team(self):
        devices, host = tc._e5()
        team, picks = conductor.pick_team(tc.ENTRIES, devices, host, 8192, tc._profile, tc._plan,
                                          painters=[{"model": "wan2.2-ti2v-5b", "gpu": "CUDA1", "role": "video"}])
        video = team.agents[-1]
        self.assertEqual((video.name, video.role, video.gpu), ("video", "video", "CUDA1"))
        self.assertTrue(video.is_video and video.is_media and not video.is_image)
        self.assertIn("videos", conductor.format_picks(team, picks))


WEBM = b"\x1aE\xdf\xa3fake-webm"


def video_team():
    return conductor.parse_team({
        "conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0"},
        "agents": [{"name": "image", "role": "image", "model": "z-image-turbo", "gpu": "CUDA1"},
                   {"name": "video", "role": "video", "model": "wan2.2-ti2v-5b", "gpu": "CUDA2"}],
    }, base_port=9000)


class VideoModelTest(unittest.TestCase):
    def test_the_list(self):
        for m in imagegen.VIDEO_MODELS:
            self.assertTrue(m["license"])
            if m.get("available", True):
                self.assertIn("diffusion_model", m["files"])
                for slot, part in m["files"].items():
                    self.assertIn(slot, comfyvideo.FOLDER if imagegen.engine_of(m) == "comfyui" else imagegen.OPTION)
            else:
                self.assertTrue(m["reason"])
        self.assertEqual(imagegen.kind_of(imagegen.find_model("wan2.2-ti2v-5b")), "video")
        self.assertEqual(imagegen.kind_of(imagegen.find_model("z-image-turbo")), "image")
        with self.assertRaises(LookupError):
            imagegen.find_model("wan2.2-ti2v-5b", "image")
        self.assertEqual(imagegen.engine_of(imagegen.find_model("minimax-h3")), "comfyui")
        self.assertEqual(imagegen.engine_of(imagegen.find_model("minimax-h3-flash")), "sd-server")

    def test_frames_and_shapes(self):
        wan = imagegen.find_model("wan2.2-ti2v-5b")
        ltx = imagegen.find_model("ltx-2.3-distilled")
        self.assertEqual(imagegen.video_frames(wan, None), wan["frames"])
        self.assertEqual(imagegen.video_frames(wan, 1) % 4, 1)  # Wan counts 4n + 1
        self.assertEqual(imagegen.video_frames(ltx, 3) % 8, 1)  # LTX 8n + 1
        self.assertLessEqual(imagegen.video_frames(wan, 600), wan["frames"] * 2 + 1)
        w, h = imagegen.video_shape(wan, "landscape")
        self.assertEqual(imagegen.video_shape(wan, "portrait"), (h, w))
        side, other = imagegen.video_shape(wan, "square")
        self.assertEqual((side, side % 32), (other, 0))

    def test_minimax_h3_flash(self):
        h3 = imagegen.find_model("minimax-h3-flash")
        self.assertIn("audio_vae", h3["files"])
        self.assertEqual(imagegen.video_frames(h3, None), 39)
        for seconds in (0.5, 1, 2, 3):
            self.assertEqual(imagegen.video_frames(h3, seconds) % 17, 5)  # MiniMax counts 17n + 5
        self.assertEqual(imagegen.video_frames(h3, 1), 22)
        argv = imagegen.command("sd-server", {"diffusion_model": "d.gguf", "llm": "e.safetensors",
                                              "vae": "v.safetensors", "audio_vae": "a.safetensors"}, 8096, "CUDA0")
        i = argv.index("--audio-vae")
        self.assertEqual(argv[i + 1], "a.safetensors")
        sent = []

        def fetch(url, body):
            if url.endswith("/capabilities"):
                return {"output_formats_by_mode": {"vid_gen": ["webm"]}}
            if url.endswith("/vid_gen"):
                sent.append(body)
                return {"id": "j"}
            return {"status": "completed", "result": {"output_format": "webm", "fps": 24, "frame_count": 39,
                                                       "b64_json": base64.b64encode(WEBM).decode()}}
        imagegen.make_video(8096, "a cat", h3, fetch=fetch, sleep=lambda s: None)
        params = sent[0]["sample_params"]
        self.assertEqual(params["sample_method"], "euler")
        self.assertEqual(len(params["custom_sigmas"]), 7)
        self.assertEqual((sent[0]["width"], sent[0]["height"], sent[0]["video_frames"]), (864, 480, 39))

    def test_files_by_pattern(self):
        ltx = imagegen.find_model("ltx-2.3-distilled")
        # the real layout of unsloth/LTX-2.3-GGUF (read on 2026-11-27): dev and distilled side by side
        names = ["distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf", "distilled/ltx-2.3-22b-distilled-Q8_0.gguf",
                 "distilled-1.1/ltx-2.3-22b-distilled-1.1-Q4_K_M.gguf",
                 "text_encoders/ltx-2.3-22b-dev_embeddings_connectors.safetensors",
                 "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors",
                 "vae/ltx-2.3-22b-dev_video_vae.safetensors", "vae/ltx-2.3-22b-distilled_video_vae.safetensors",
                 "vae/ltx-2.3-22b-dev_audio_vae.safetensors", "vae/ltx-2.3-22b-distilled_audio_vae.safetensors"]
        files = [hub.RemoteFile(n, 1) for n in names]
        self.assertEqual(imagegen._pick(files, ltx["files"]["diffusion_model"]).path, "distilled/ltx-2.3-22b-distilled-Q4_K_M.gguf")
        self.assertEqual(imagegen._pick(files, ltx["files"]["vae"]).path, "vae/ltx-2.3-22b-distilled_video_vae.safetensors")
        self.assertEqual(imagegen._pick(files, ltx["files"]["embeddings_connectors"]).path,
                         "text_encoders/ltx-2.3-22b-distilled_embeddings_connectors.safetensors")

    def test_a_job_followed_to_its_video(self):
        calls = []
        states = [{"status": "generating", "progress": {"stage": "sampling", "completed": 5, "total": 20}},
                  {"status": "completed", "started": 1000, "completed": 91000,
                   "result": {"output_format": "webm", "mime_type": "video/webm", "fps": 24, "frame_count": 25,
                              "b64_json": base64.b64encode(WEBM).decode()}}]

        def fetch(url, body):
            calls.append((url, body))
            if url.endswith("/capabilities"):
                return {"output_formats_by_mode": {"vid_gen": ["avi", "webp", "webm"]}}
            if url.endswith("/vid_gen"):
                return {"id": "job_2"}
            return states.pop(0)
        seen = []
        wan = imagegen.find_model("wan2.2-ti2v-5b")
        clip = imagegen.make_video(8094, "a cat walking", wan, "portrait", 1, seen.append, fetch=fetch,
                                   sleep=lambda s: None)
        self.assertEqual((clip.data, clip.ext, clip.mime, clip.seconds), (WEBM, "webm", "video/webm", 90.0))
        self.assertEqual((clip.frames, clip.fps), (25, 24))
        self.assertEqual((clip.width, clip.height), imagegen.video_shape(wan, "portrait"))
        sent = [b for u, b in calls if u.endswith("/vid_gen")][0]
        self.assertEqual(sent["output_format"], "webm")
        self.assertEqual(sent["video_frames"], imagegen.video_frames(wan, 1))
        self.assertEqual(sent["sample_params"]["flow_shift"], wan["flow_shift"])
        self.assertIn("5/20", seen)

    def test_an_unknown_format_is_refused(self):
        def fetch(url, body):
            if url.endswith("/capabilities"):
                raise OSError("old server")
            if url.endswith("/vid_gen"):
                return {"id": "j"}
            return {"status": "completed", "result": {"output_format": "mp4", "b64_json": "AA=="}}
        with self.assertRaisesRegex(OSError, "mp4"):
            imagegen.make_video(1, "x", imagegen.find_model("wan2.2-ti2v-5b"), fetch=fetch, sleep=lambda s: None)


class VideoMemberTest(unittest.TestCase):
    def test_tools(self):
        t = video_team()
        tool = {x["function"]["name"]: x for x in conductor.tools_for(t.agents)}["ask_video"]
        props = tool["function"]["parameters"]["properties"]
        self.assertEqual(props["shape"]["enum"], list(imagegen.VIDEO_SHAPES))
        self.assertIn("seconds", props)
        self.assertEqual(t.agents[1].label, "動画")

    def test_a_video_goes_under_the_answer(self):
        t = video_team()
        bodies = []
        replies = [reply("", [("ask_video", {"task": "a cat walking on a beach at sunset", "shape": "landscape",
                                             "seconds": 2})]),
                   reply("夕暮れの浜辺を歩く猫の動画です。")]

        def post(port, body):
            bodies.append(body)
            return replies.pop(0)
        made = []

        def video(agent, prompt, shape, seconds, progress):
            progress("10/20")
            made.append((agent.name, prompt, shape, seconds))
            return imagegen.Video(WEBM, "webm", "video/webm", 80.0, 1280, 704, 49, 24)
        media = conductor.Media()
        o = conductor.Orchestra(t, post=post, picture=lambda *a: self.fail("not a picture"), video=video,
                                media=media)
        out = o.answer({"messages": [{"role": "user", "content": "猫が浜辺を歩く動画を作って"}]})
        self.assertEqual([x["function"]["name"] for x in bodies[0]["tools"]], ["ask_video"])
        self.assertEqual(bodies[0]["tool_choice"], "required")
        self.assertEqual(made, [("video", "a cat walking on a beach at sunset", "landscape", 2)])
        self.assertIn("shown to the user", bodies[1]["messages"][-1]["content"])
        pics = out["x_conductor"]["pictures"]
        self.assertEqual(pics[0]["kind"], "video")
        self.assertTrue(pics[0]["url"].endswith(".webm"))
        self.assertIn(f"]({pics[0]['url']})", out["choices"][0]["message"]["content"])
        self.assertEqual(media.get(pics[0]["url"].rsplit("/", 1)[1].split(".")[0]), WEBM)

    def test_a_picture_request_still_goes_to_the_picture_member(self):
        t = video_team()
        bodies = []

        def post(port, body):
            bodies.append(body)
            return reply("ok")
        conductor.Orchestra(t, post=post, picture=lambda *a: None, video=lambda *a: None).answer(
            {"messages": [{"role": "user", "content": "猫の絵を描いて"}]})
        self.assertEqual([x["function"]["name"] for x in bodies[0]["tools"]], ["ask_image"])

    def test_the_gateway_serves_videos_and_the_page_plays_them(self):
        import socket

        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        media = conductor.Media()
        key = media.add(WEBM, "webm")
        o = conductor.Orchestra(video_team(), post=lambda p, b: reply("x"), media=media)
        server = conductor.make_gateway(o, "127.0.0.1", port)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/media/{key}.webm", timeout=5) as r:
                self.assertEqual(r.headers["Content-Type"], "video/webm")
                self.assertEqual(r.read(), WEBM)
            with self.assertRaises(urllib.error.HTTPError) as e:  # not under another extension
                urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/media/{key}.png", timeout=5)
            self.assertEqual(e.exception.code, 404)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/conductor/status", timeout=5) as r:
                members = json.loads(r.read())["members"]
            self.assertEqual([m.get("video") for m in members], [False, False, True])
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/chat", timeout=5) as r:
                page = r.read().decode("utf-8")
            self.assertIn("<video controls", page)
            self.assertIn("動画を保存", page)
            self.assertIn("コンチェルトモード", page)
        finally:
            server.shutdown()
            server.server_close()

    def test_weights_placed_by_sd_server(self):
        small = Device("RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA0")
        seat = mock.Mock(device=small, member=video_team().agents[1])
        seat.member.model = "ltx-2.3-distilled"
        inst = mock.Mock(server="sd-server", backend="cpu", devices=[])
        args = mock.Mock(dir=None, yes=True)
        said = []
        with mock.patch.object(imagegen, "installed", return_value=inst), \
                mock.patch.object(imagegen, "find_files", return_value={"diffusion_model": "d.gguf"}):
            argv = cli._picture_commands([seat], [small], args, said.append)["video"]
        # forcing every weight into RAM ran a 32 GB PC out of it (2026-11-28); auto-fit placed them
        self.assertNotIn("--offload-to-cpu", argv)
        self.assertTrue(any("RAM or reads it from disk" in x for x in said))


if __name__ == "__main__":
    unittest.main()
