import json
import os
import subprocess
import tempfile
import unittest
from unittest import mock

from gpuensemble_planner import comfyvideo, conductor, imagegen, preview

_concerto = mock.patch.object(preview, "CONCERTO", True)


def setUpModule() -> None:
    _concerto.start()


def tearDownModule() -> None:
    _concerto.stop()


# The recipe's API graph (sepiablue-ai/ComfyUI-H3-piFlow-X2-Stream, workflows/sm89/api), shortened
TEMPLATE = {
    "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "minimax_h3_fl2va_pruned_int8_convrot.safetensors"}},
    "2": {"class_type": "Load LakonLab Adapter", "inputs": {"model": ["1", 0], "adapter_name": "pi_h3_2step_adapter.safetensors"}},
    "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"}},
    "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "21": {"class_type": "LoadImage", "inputs": {"image": "fl2va_case01_no_text_948x1659.png"}},
    "23": {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "width": 544, "height": 960}},
    "6": {"class_type": "MiniMaxH3ImageToVideo",
          "inputs": {"clip": ["3", 0], "vae": ["4", 0], "first_frame": ["23", 0], "prompt": "x",
                     "width": 544, "height": 960, "length": 124}},
    "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": 44}},
    "15": {"class_type": "H3X2StreamSave", "inputs": {"filename_prefix": "H3_piFlow_X2_Stream/dynamic_5s"}},
}

SMI = ("NVIDIA GeForce RTX 4090, 8.9\n"
       "NVIDIA GeForce RTX 2080 SUPER, 7.5\n")


def smi(stdout=SMI, code=0):
    return lambda argv, **kw: subprocess.CompletedProcess(argv, code, stdout, "")


class CheckTest(unittest.TestCase):
    def test_cards(self):
        cards = comfyvideo.gpus(smi())
        self.assertEqual(cards, [("NVIDIA GeForce RTX 4090", (8, 9)), ("NVIDIA GeForce RTX 2080 SUPER", (7, 5))])
        self.assertEqual(comfyvideo.check("NVIDIA GeForce RTX 4090", "win32", (610, 88), cards), "sm89")
        self.assertEqual(comfyvideo.check("RTX 4090", "win32", (610, 88), cards), "sm89")
        # the name GPUEnsemble gives a detected card (devices.parse_nvidia_smi), as `up` passes it
        self.assertEqual(comfyvideo.check("GPU0 NVIDIA GeForce RTX 4090", "win32", (610, 88), cards), "sm89")
        self.assertEqual(comfyvideo.check("GPU0 NVIDIA GeForce RTX 4090 (bandwidth guessed)", "win32", (610, 88),
                                          cards), "sm89")
        # RTX 20: no Spark-H3 build, the graph without it (E5, 2026-12-01)
        self.assertEqual(comfyvideo.check("GPU1 NVIDIA GeForce RTX 2080 SUPER", "win32", (621, 40), cards), "sm75")
        self.assertEqual(comfyvideo.check("NVIDIA GeForce RTX 2080 SUPER", "win32", (621, 40), cards), "sm75")
        with self.assertRaisesRegex(LookupError, "SM61"):
            comfyvideo.check("GTX 1070", "win32", (621, 40), [("NVIDIA GeForce GTX 1070", (6, 1))])
        with self.assertRaisesRegex(LookupError, "560.94"):  # the E5's driver: no CUDA 13.0
            comfyvideo.check("NVIDIA GeForce RTX 4090", "win32", (560, 94), cards)
        with self.assertRaisesRegex(LookupError, "Windows"):
            comfyvideo.check("NVIDIA GeForce RTX 4090", "linux", (610, 88), cards)
        with self.assertRaisesRegex(LookupError, "does not list"):
            comfyvideo.check("RTX 3060", "win32", (610, 88), cards)
        self.assertEqual(comfyvideo.gpus(smi(code=9)), [])

    def test_cuda_index(self):
        self.assertEqual(comfyvideo.cuda_index("CUDA1"), 1)
        with self.assertRaises(LookupError):
            comfyvideo.cuda_index("Vulkan0")
        with self.assertRaises(LookupError):
            comfyvideo.cuda_index(None)


class ModelTest(unittest.TestCase):
    def test_entry(self):
        h3 = imagegen.find_model("minimax-h3", "video")
        self.assertEqual(imagegen.engine_of(h3), comfyvideo.ENGINE)
        self.assertEqual(set(h3["files"]), set(comfyvideo.FOLDER))
        self.assertEqual(imagegen.video_frames(h3, None), 124)
        self.assertEqual(imagegen.video_frames(h3, 2), 56)  # 17n + 5
        self.assertEqual(imagegen.video_frames(h3, 30), 124)  # no longer than 5 s
        self.assertEqual(imagegen.video_shape(h3, "portrait"), (544, 960))
        self.assertEqual(imagegen.health("minimax-h3"), comfyvideo.HEALTH)
        self.assertEqual(imagegen.health("wan2.2-ti2v-5b"), imagegen.HEALTH)

    def test_model_paths(self):
        files = {"diffusion_model": r"C:\m\Comfy-Org__MiniMax-H3\diffusion_models\d.safetensors",
                 "vae": r"C:\m\Comfy-Org__MiniMax-H3\vae\v.safetensors",
                 "audio_vae": r"C:\m\Comfy-Org__MiniMax-H3\vae\a.safetensors",
                 "x2_vae": r"C:\m\speach1sdef178__X2\x.safetensors",
                 "adapter": r"C:\m\Lakonik__pi-H3\pi_h3_2step_adapter\diffusion_pytorch_model.safetensors"}
        text = comfyvideo.model_paths(files)
        self.assertTrue(text.startswith("gpuensemble:\n"))
        vae = text.split("  vae: |\n")[1].split("  loras")[0]
        self.assertEqual(vae.count("Comfy-Org__MiniMax-H3/vae"), 1)  # one folder for both VAEs
        self.assertIn("speach1sdef178__X2", vae)
        self.assertNotIn("\\", text)
        self.assertNotIn("loras", text)  # the adapter is linked into ComfyUI's own folder


class GraphTest(unittest.TestCase):
    def test_from_words_alone(self):
        g = comfyvideo.graph(TEMPLATE, "a cat on a beach", 960, 544, 124, 7, "GPUEnsemble/abc",
                             "diffusion_pytorch_model.safetensors")
        self.assertNotIn("21", g)
        self.assertNotIn("23", g)
        i2v = g["6"]["inputs"]
        self.assertNotIn("first_frame", i2v)
        self.assertEqual((i2v["prompt"], i2v["width"], i2v["height"], i2v["length"]), ("a cat on a beach", 960, 544, 124))
        self.assertEqual(g["10"]["inputs"]["noise_seed"], 7)
        self.assertEqual(g["2"]["inputs"]["adapter_name"], "diffusion_pytorch_model.safetensors")
        g2 = comfyvideo.graph(TEMPLATE, "x", 960, 544, 124, 7, "p", comfyvideo.ADAPTER)
        self.assertEqual(g2["2"]["inputs"]["adapter_name"], TEMPLATE["2"]["inputs"]["adapter_name"])
        self.assertEqual(g["15"]["inputs"]["filename_prefix"], "GPUEnsemble/abc")
        self.assertIn("first_frame", TEMPLATE["6"]["inputs"])  # the template is left as it was

    def test_from_the_users_picture(self):
        g = comfyvideo.graph(TEMPLATE, "she opens her umbrella and smiles", 544, 960, 124, 7, "GPUEnsemble/abc",
                             comfyvideo.ADAPTER, first_frame="GPUEnsemble/first-abc.png")
        self.assertEqual(g["21"]["inputs"]["image"], "GPUEnsemble/first-abc.png")
        self.assertEqual((g["23"]["inputs"]["width"], g["23"]["inputs"]["height"]), (544, 960))
        i2v = g["6"]["inputs"]
        self.assertEqual(i2v["first_frame"], ["23", 0])
        self.assertTrue(i2v["prompt"].startswith("For the target video, at 0.00 seconds"))
        self.assertIn("<Picture 1>", i2v["prompt"])
        self.assertTrue(i2v["prompt"].endswith("she opens her umbrella and smiles"))
        self.assertEqual((i2v["width"], i2v["height"], i2v["length"]), (544, 960, 124))
        self.assertEqual(TEMPLATE["21"]["inputs"]["image"], "fl2va_case01_no_text_948x1659.png")

    def test_the_picture_goes_up_first(self):
        model = next(m for m in imagegen.MEDIA_MODELS if m["id"] == "minimax-h3")
        uploads, sent = [], []

        def send(url, body, content_type):
            uploads.append((url, body, content_type))
            return {"name": "first-1.png", "subfolder": "GPUEnsemble", "type": "input"}

        def fetch(url, body):
            if url.endswith("/models/vae"):
                return [comfyvideo.X2_INT8]
            if url.endswith("/prompt"):
                sent.append(body["prompt"])
                return {"prompt_id": "p1"}
            return {"p1": {"status": {"completed": True, "status_str": "success", "messages": []},
                           "outputs": {"15": {"images": [{"filename": "x.mp4", "subfolder": "", "type": "output"}]}}}}

        def read(url):
            if "type=input" in url:
                return json.dumps(TEMPLATE).encode("utf-8")
            return b"mp4data"
        with mock.patch.object(comfyvideo, "installed", return_value=None):
            clip = comfyvideo.make_video(8100, "she waves", model, "portrait", None, fetch=fetch, read=read,
                                         sleep=lambda s: None, picture=(b"\x89PNGfake", "png"), send=send)
        self.assertEqual(clip.data, b"mp4data")
        [(url, body, content_type)] = uploads
        self.assertEqual(url, "http://127.0.0.1:8100/upload/image")
        self.assertTrue(content_type.startswith("multipart/form-data; boundary="))
        self.assertIn(b"\x89PNGfake", body)
        self.assertIn(b'name="image"; filename="first-', body)
        self.assertEqual(sent[0]["21"]["inputs"]["image"], "GPUEnsemble/first-1.png")
        self.assertEqual((sent[0]["6"]["inputs"]["width"], sent[0]["6"]["inputs"]["height"]), (544, 960))

    def test_picture_used_elsewhere(self):
        t = json.loads(json.dumps(TEMPLATE))
        t["99"] = {"class_type": "PreviewImage", "inputs": {"images": ["23", 0]}}
        with self.assertRaises(ValueError):
            comfyvideo.graph(t, "x", 960, 544, 124, 1, "p", "a")


# The Spark node as the recipe's graph has it, between the sigma shift and the feed-forward chunking
SPARK = {
    "19": {"class_type": "MiniMaxH3SigmaShift", "inputs": {"model": ["2", 0], "shift_video": 12.0}},
    "20": {"class_type": "MiniMaxH3SparkAttentionSM86", "inputs": {"model": ["19", 0], "mode": "speed"}},
    "30": {"class_type": "H3X2ChunkFeedForward", "inputs": {"model": ["20", 0], "chunks": 0}},
    "9": {"class_type": "BasicGuider", "inputs": {"model": ["30", 0], "conditioning": ["6", 0]}},
}


class DenseTest(unittest.TestCase):
    def test_spark_node_taken_out(self):
        t = dict(TEMPLATE, **SPARK)
        g = comfyvideo.dense(t)
        self.assertNotIn("20", g)
        self.assertEqual(g["30"]["inputs"]["model"], ["19", 0])
        self.assertEqual(g["9"]["inputs"]["model"], ["30", 0])
        self.assertIn("20", t)  # the template is left as it was
        self.assertEqual(comfyvideo.dense(TEMPLATE), TEMPLATE)

    def test_install_on_a_dense_card(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = comfyvideo.Install(tmp, "sm75")
            self.assertIn(os.path.join("workflows", "sm86", "api"), inst.workflow())
            os.makedirs(os.path.dirname(inst.workflow()))
            with open(inst.workflow(), "w", encoding="utf-8") as f:
                json.dump(dict(TEMPLATE, **SPARK), f)
            with open(comfyvideo.share_workflow(inst), encoding="utf-8") as f:
                shared = json.load(f)
            self.assertNotIn("20", shared)
            self.assertEqual(shared["30"]["inputs"]["model"], ["19", 0])
            spark = comfyvideo.Install(tmp, "sm86")
            self.assertIn("20", spark.template())  # a Spark card keeps the node


class MakeVideoTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.inst = comfyvideo.Install(self.tmp.name, "sm89")
        os.makedirs(os.path.dirname(self.inst.workflow()))
        with open(self.inst.workflow(), "w", encoding="utf-8") as f:
            json.dump(TEMPLATE, f)

    def tearDown(self):
        self.tmp.cleanup()

    def run_one(self, vae_list, shared=False, inst="here"):
        inst = self.inst if inst == "here" else inst
        sent = []

        def fetch(url, body):
            if url.endswith("/models/vae"):
                return vae_list
            if url.endswith("/prompt"):
                sent.append(body["prompt"])
                return {"prompt_id": f"p{len(sent)}"}
            pid = url.rsplit("/", 1)[1]
            outputs = {} if pid == "p1" and len(sent) == 2 else {
                "15": {"images": [{"filename": "x_00001_.mp4", "subfolder": "GPUEnsemble", "type": "output",
                                   "metadata": {"width": 1920, "height": 1088, "frame_count": 124, "fps": 24.0}}]}}
            return {pid: {"status": {"completed": True, "status_str": "success",
                                     "messages": [["execution_start", {"timestamp": 1000}],
                                                  ["execution_success", {"timestamp": 17000}]]},
                          "outputs": outputs}}

        reads = []

        def read(url):
            if "type=input" in url:  # a ComfyUI that shares the graph (share_workflow), when asked to
                if not shared:
                    raise OSError("404")
                return json.dumps(TEMPLATE).encode("utf-8")
            reads.append(url)
            return b"mp4data"
        with mock.patch.object(comfyvideo, "installed", return_value=None):
            clip = comfyvideo.make_video(8100, "a cat", imagegen.find_model("minimax-h3"), "landscape", None,
                                         fetch=fetch, read=read, sleep=lambda s: None, inst=inst)
        return clip, sent, reads

    def test_clip(self):
        clip, sent, reads = self.run_one([f"h3_x2_stream\\{comfyvideo.X2_INT8}", "a.safetensors"])
        self.assertEqual(len(sent), 1)  # the X2 VAE was ready
        self.assertEqual((clip.ext, clip.mime, clip.data), ("mp4", "video/mp4", b"mp4data"))
        self.assertEqual((clip.width, clip.height, clip.frames, clip.fps, clip.seconds), (1920, 1088, 124, 24, 16.0))
        self.assertIn("filename=x_00001_.mp4", reads[0])
        self.assertIn("subfolder=GPUEnsemble", reads[0])

    def test_the_member_on_another_pc(self):
        # no ComfyUI on this PC (2026-12-02: the E5 in charge, the 4090 PC films): the graph comes from
        # the ComfyUI that makes the clip
        clip, sent, reads = self.run_one([comfyvideo.X2_INT8], shared=True, inst=None)
        self.assertEqual(clip.data, b"mp4data")
        [node] = [n for n in sent[0].values() if n["class_type"] == "MiniMaxH3ImageToVideo"]
        self.assertEqual(node["inputs"]["prompt"], "a cat")
        with self.assertRaisesRegex(OSError, "shares no graph"):
            self.run_one([comfyvideo.X2_INT8], shared=False, inst=None)

    def test_shared_graph(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = comfyvideo.Install(tmp, "sm89")
            os.makedirs(os.path.dirname(inst.workflow()))
            with open(inst.workflow(), "w", encoding="utf-8") as f:
                json.dump(TEMPLATE, f)
            dest = comfyvideo.share_workflow(inst)
            self.assertEqual(dest, os.path.join(inst.comfy, "input", comfyvideo.SHARED_WORKFLOW))
            with open(dest, encoding="utf-8") as f:
                self.assertEqual(json.load(f), TEMPLATE)

    def test_x2_prepared_first(self):
        clip, sent, _ = self.run_one(["a.safetensors"])
        self.assertEqual(len(sent), 2)
        self.assertEqual(sent[0]["1"]["class_type"], "H3X2PrepareINT8VAE")
        self.assertEqual(sent[0]["1"]["inputs"]["output_name"], comfyvideo.X2_INT8)

    def test_failure(self):
        def fetch(url, body):
            if url.endswith("/models/vae"):
                return [comfyvideo.X2_INT8]
            if url.endswith("/prompt"):
                return {"prompt_id": "p"}
            return {"p": {"status": {"completed": False, "status_str": "error",
                                     "messages": [["execution_error", {"exception_message": "CUDA out of memory"}]]}}}

        with self.assertRaisesRegex(OSError, "out of memory"):
            comfyvideo.make_video(8100, "a cat", imagegen.find_model("minimax-h3"), fetch=fetch,
                                  read=lambda url: b"", sleep=lambda s: None, inst=self.inst)


class SetupTest(unittest.TestCase):
    def test_reuse_and_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(comfyvideo.installed(tmp))
            inst = comfyvideo.Install(tmp, "sm89")
            os.makedirs(os.path.dirname(inst.python))
            open(inst.python, "w").close()
            with open(os.path.join(tmp, "installed.json"), "w") as f:
                json.dump({"arch": "sm89", "comfyui": comfyvideo.COMFYUI[2], "recipe": comfyvideo.RECIPE[1],
                           "uv": comfyvideo.UV[0]}, f)
            self.assertEqual(comfyvideo.installed(tmp).arch, "sm89")
            os.makedirs(os.path.join(tmp, "m"))
            adapter = os.path.join(tmp, "m", "diffusion_pytorch_model.safetensors")
            with open(adapter, "wb") as f:
                f.write(b"adapter")
            files = {"vae": os.path.join(tmp, "m", "v.safetensors"), "adapter": adapter}
            with mock.patch("gpuensemble_planner.llamabin.nvidia_driver", return_value=(610, 88)):
                got = comfyvideo.setup(files, "NVIDIA GeForce RTX 4090", tmp, run=smi(), platform="win32",
                                       log=lambda s: None)
                self.assertEqual(got.arch, "sm89")
                with open(inst.paths, encoding="utf-8") as f:
                    self.assertIn("/m", f.read())
                with open(os.path.join(inst.comfy, "models", "loras", comfyvideo.ADAPTER), "rb") as f:
                    self.assertEqual(f.read(), b"adapter")
                with self.assertRaisesRegex(LookupError, "SM89"):  # one generation per PC
                    comfyvideo.setup(files, "NVIDIA GeForce RTX 5090", tmp, platform="win32", log=lambda s: None,
                                     run=smi("NVIDIA GeForce RTX 5090, 12.0\n"))
            with open(os.path.join(tmp, "installed.json"), "w") as f:
                json.dump({"arch": "sm89", "comfyui": "old", "recipe": comfyvideo.RECIPE[1], "uv": comfyvideo.UV[0]}, f)
            self.assertIsNone(comfyvideo.installed(tmp))  # another ComfyUI version: made again

    def test_dense_card_without_the_recipe_setup(self):
        import io
        import zipfile

        def opener(req, timeout=None):
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as z:
                z.writestr("top/requirements.txt", "av\n")
                z.writestr("top/main.py", "")
            return io.BytesIO(buf.getvalue())

        ran = []

        def run(argv, **kw):
            ran.append(argv)
            if argv[:1] == ["nvidia-smi"]:
                return subprocess.CompletedProcess(argv, 0, "NVIDIA GeForce RTX 2080 SUPER, 7.5\n", "")
            if len(argv) > 2 and argv[1:3] == ["venv", "--python"]:  # uv makes the venv: its Python appears
                inst = comfyvideo.Install(tmp, "sm75")
                os.makedirs(os.path.dirname(inst.python), exist_ok=True)
                open(inst.python, "w").close()
            return subprocess.CompletedProcess(argv, 0, "", "")

        with tempfile.TemporaryDirectory() as tmp:
            adapter = os.path.join(tmp, "a.safetensors")
            with open(adapter, "wb") as f:
                f.write(b"adapter")
            with mock.patch("gpuensemble_planner.llamabin.nvidia_driver", return_value=(621, 40)), \
                    mock.patch("gpuensemble_planner.llamabin._extract"), \
                    mock.patch.object(comfyvideo.hub, "download", return_value="uv.zip"), \
                    mock.patch.object(comfyvideo.shutil, "disk_usage", return_value=mock.Mock(free=100 * 1024**3)):
                inst = comfyvideo.setup({"adapter": adapter}, "GPU1 NVIDIA GeForce RTX 2080 SUPER", tmp,
                                        opener=opener, run=run, platform="win32", log=lambda s: None)
            self.assertEqual(inst.arch, "sm75")
            self.assertFalse(any("setup.py" in str(a) for argv in ran for a in argv))  # Spark-H3 for every card
            for name, _, _ in comfyvideo.NODE_PACKS:
                self.assertTrue(os.path.exists(os.path.join(inst.comfy, "custom_nodes", name, "main.py")))
            self.assertTrue(any("--no-deps" in argv and any("ComfyUI-H3-X2-Stream" in a for a in argv) for argv in ran))
            with open(os.path.join(tmp, "installed.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f)["arch"], "sm75")

    def test_command(self):
        inst = comfyvideo.Install(os.path.join("h", "comfyui-h3"), "sm89")
        argv = comfyvideo.command(inst, 8100, 1)
        self.assertEqual(argv[0], inst.python)
        for a, b in (("--port", "8100"), ("--cuda-device", "1"), ("--listen", "127.0.0.1"),
                     ("--extra-model-paths-config", inst.paths)):
            self.assertEqual(argv[argv.index(a) + 1], b)
        self.assertIn("--disable-pinned-memory", argv)


class GatewayTest(unittest.TestCase):
    def test_mp4_is_served_and_shown(self):
        media = conductor.Media()
        key = media.add(b"mp4data", "mp4")
        self.assertEqual(media.get_file(key), (b"mp4data", "mp4"))
        self.assertEqual(conductor.MEDIA_TYPES["mp4"], "video/mp4")
        from gpuensemble_planner.chatpage import PAGE
        self.assertIn('ext === "mp4"', PAGE)

    def test_video_member_goes_to_comfyui(self):
        team = conductor.parse_team({
            "conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0"},
            "agents": [{"name": "video", "role": "video", "model": "minimax-h3", "gpu": "CUDA1"}]}, base_port=9000)
        agent = team.agents[0]
        with mock.patch.object(comfyvideo, "make_video", return_value="clip") as made, \
                mock.patch.object(imagegen, "make_video") as sd:
            self.assertEqual(conductor._default_video(agent, "a cat", "landscape", None, lambda s: None), "clip")
        made.assert_called_once()
        sd.assert_not_called()


class CommandsTest(unittest.TestCase):
    def seat(self, card):
        team = conductor.parse_team({
            "conductor": {"model": "qwen3.8-27b", "gpu": "CUDA0"},
            "agents": [{"name": "video", "role": "video", "model": "minimax-h3", "gpu": card.llama_device}]},
            base_port=9000)
        return mock.Mock(device=card, member=team.agents[0], remote=False)

    def test_refused_before_any_download(self):
        from gpuensemble_planner import cli
        from gpuensemble_planner.devices import GIB, Device

        card = Device("NVIDIA GeForce RTX 2080 SUPER", 7 * GIB, 362e9, llama_device="CUDA1")
        args = mock.Mock(dir=None, yes=True)
        with mock.patch("gpuensemble_planner.llamabin.nvidia_driver", return_value=(560, 94)), \
                mock.patch.object(comfyvideo, "gpus", return_value=[("NVIDIA GeForce RTX 2080 SUPER", (7, 5))]), \
                mock.patch.object(imagegen, "pull") as pull, \
                self.assertRaisesRegex(LookupError, "driver"):
            cli._picture_commands([self.seat(card)], [card], args, lambda s: None)
        pull.assert_not_called()

    def test_comfyui_command(self):
        from gpuensemble_planner import cli
        from gpuensemble_planner.devices import GIB, Device

        card = Device("NVIDIA GeForce RTX 4090", 22 * GIB, 1e12, llama_device="CUDA1")
        args = mock.Mock(dir=None, yes=True)
        inst = comfyvideo.Install("h", "sm89")
        with mock.patch("gpuensemble_planner.llamabin.nvidia_driver", return_value=(610, 88)), \
                mock.patch.object(comfyvideo, "gpus", return_value=[("NVIDIA GeForce RTX 4090", (8, 9))]), \
                mock.patch.object(imagegen, "find_files", return_value={"vae": "v"}), \
                mock.patch.object(comfyvideo, "installed", return_value=inst), \
                mock.patch.object(comfyvideo, "setup", return_value=inst) as setup, \
                mock.patch.object(imagegen, "setup") as sd_setup:
            argv = cli._picture_commands([self.seat(card)], [card], args, lambda s: None)["video"]
        setup.assert_called_once()
        sd_setup.assert_not_called()  # no sd-server for a team without sd-server members
        self.assertEqual(argv[argv.index("--cuda-device") + 1], "1")


if __name__ == "__main__":
    unittest.main()
