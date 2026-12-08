"""Continuing a MiniMax H3 clip with H3 Motion Context (concerto mode's 「続きを作って」)."""

import io
import json
import os
import tempfile
import unittest
import zipfile
from unittest import mock

from gpuensemble_planner import comfyvideo, conductor, imagegen, preview

_concerto = mock.patch.object(preview, "CONCERTO", True)


def setUpModule() -> None:
    _concerto.start()


def tearDownModule() -> None:
    _concerto.stop()


# The wiring of the recipe's sm89 API graph (the RTX 4090 PC, 2026-12-08), settings left out
GRAPH = {
    "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"}},
    "4": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_video_vae_int8_convrot.safetensors"}},
    "5": {"class_type": "VAELoader", "inputs": {"vae_name": "minimax_h3_audio_vae_fp32.safetensors"}},
    "21": {"class_type": "LoadImage", "inputs": {"image": "fl2va_case01_no_text_948x1659.png"}},
    "23": {"class_type": "ImageScale", "inputs": {"image": ["21", 0], "width": 544, "height": 960}},
    "6": {"class_type": "MiniMaxH3ImageToVideo",
          "inputs": {"clip": ["3", 0], "vae": ["4", 0], "prompt": "x", "width": 544, "height": 960, "length": 124,
                     "first_frame": ["23", 0]}},
    "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": 44}},
    "30": {"class_type": "H3X2ChunkFeedForward", "inputs": {}},
    "9": {"class_type": "BasicGuider", "inputs": {"model": ["30", 0], "conditioning": ["6", 0]}},
    "11": {"class_type": "SamplerCustomAdvanced",
           "inputs": {"noise": ["10", 0], "guider": ["9", 0], "latent_image": ["6", 1]}},
    "13": {"class_type": "VAEDecodeAudio", "inputs": {"samples": ["11", 0], "vae": ["5", 0]}},
    "15": {"class_type": "H3X2StreamSave",
           "inputs": {"samples": ["11", 0], "audio": ["13", 0], "filename_prefix": "H3_piFlow_X2_Stream/dynamic_5s"}},
}
LATENT = "GPUEnsemble/latents/abc/clip_00001.safetensors"


class GraphTest(unittest.TestCase):
    def test_every_clip_saves_its_latent(self):
        g = comfyvideo.graph(GRAPH, "a cat", 960, 544, 124, 7, "GPUEnsemble/x", "a.safetensors",
                             save_latent="GPUEnsemble/latents/abc/clip")
        save = g["gpue_save_latent"]
        self.assertEqual(save["class_type"], "MiniMaxH3MotionContextSaveLatent")
        self.assertEqual(save["inputs"], {"latent": ["11", 0], "filename_prefix": "GPUEnsemble/latents/abc/clip",
                                          "clip_index": 1})
        self.assertNotIn("gpue_motion", g)
        self.assertEqual(g["9"]["inputs"]["conditioning"], ["6", 0])

    def test_a_continuation(self):
        g = comfyvideo.graph(GRAPH, "she keeps walking", 544, 960, 124, 7, "GPUEnsemble/x", "a.safetensors",
                             first_frame="GPUEnsemble/first.png", save_latent="GPUEnsemble/latents/def/clip",
                             after=LATENT)
        # no first-frame picture: the held frames are the clip's start
        self.assertNotIn("21", g)
        self.assertNotIn("first_frame", g["6"]["inputs"])
        self.assertEqual(g["6"]["inputs"]["prompt"], "she keeps walking")
        motion = g["gpue_motion"]
        self.assertEqual(motion["class_type"], comfyvideo.MOTION_NODE)
        self.assertEqual(motion["inputs"]["conditioning"], ["6", 0])
        self.assertEqual(motion["inputs"]["latent"], ["6", 1])
        self.assertEqual(motion["inputs"]["vae"], ["4", 0])
        self.assertEqual(motion["inputs"]["context_latent"], ["gpue_load_latent", 0])
        self.assertEqual((motion["inputs"]["hold"], motion["inputs"]["geiru_drop"], motion["inputs"]["context_length"]),
                         ("masked", False, "22"))
        self.assertEqual(g["gpue_load_latent"]["inputs"]["latent_path"], LATENT)
        self.assertEqual(g["gpue_load_latent"]["inputs"]["clip_index"], 1)  # above 0: the file is read
        # the guider takes its conditioning and the sampler its latent (masked hold puts the frames there)
        self.assertEqual(g["9"]["inputs"]["conditioning"], ["gpue_motion", 0])
        self.assertEqual(g["11"]["inputs"]["latent_image"], ["gpue_motion", 2])
        self.assertEqual(g["gpue_save_latent"]["inputs"]["latent"], ["11", 0])
        self.assertEqual(g["15"]["inputs"]["samples"], ["11", 0])  # the whole clip decoded, held frames too


def history(latent=True):
    outputs = {"15": {"images": [{"filename": "x_00001_.mp4", "subfolder": "GPUEnsemble", "type": "output",
                                  "metadata": {"width": 1088, "height": 1920, "frame_count": 124, "fps": 24.0}}]}}
    if latent:
        outputs["gpue_save_latent"] = {"latents": [{"filename": "clip_00001.safetensors",
                                                    "subfolder": "GPUEnsemble\\latents\\def", "type": "output"}]}
    return {"status": {"completed": True, "status_str": "success",
                       "messages": [["execution_start", {"timestamp": 1000}],
                                    ["execution_success", {"timestamp": 14000}]]},
            "outputs": outputs}


class MakeVideoTest(unittest.TestCase):
    def run_one(self, motion=True, **kw):
        sent, uploads = [], []

        def fetch(url, body):
            if url.endswith("/models/vae"):
                return [comfyvideo.X2_INT8]
            if "/object_info/" in url:
                return {comfyvideo.MOTION_NODE: {}} if motion else {}
            if url.endswith("/prompt"):
                sent.append(body["prompt"])
                return {"prompt_id": "p1"}
            return {"p1": history(latent=motion)}

        def read(url):
            if "type=input" in url:
                return json.dumps(GRAPH).encode("utf-8")
            return b"mp4data"

        def send(url, body, content_type):
            uploads.append(url)
            return {"name": "first.png", "subfolder": "GPUEnsemble"}
        with mock.patch.object(comfyvideo, "installed", return_value=None):
            clip = comfyvideo.make_video(8100, "she keeps walking", imagegen.find_model("minimax-h3"), "landscape",
                                         None, fetch=fetch, read=read, sleep=lambda s: None, inst=None, send=send,
                                         **kw)
        return clip, sent, uploads

    def test_the_latent_comes_back(self):
        clip, sent, _ = self.run_one()
        self.assertEqual(clip.latent, "GPUEnsemble/latents/def/clip_00001.safetensors")
        self.assertFalse(clip.continued)
        self.assertIn("gpue_save_latent", sent[0])
        w, h = clip.sampled
        self.assertEqual((sent[0]["6"]["inputs"]["width"], sent[0]["6"]["inputs"]["height"]), (w, h))

    def test_continued_at_the_earlier_clips_size(self):
        clip, sent, uploads = self.run_one(after=(LATENT, 544, 960), picture=(b"png", "png"))
        self.assertTrue(clip.continued)
        self.assertEqual(clip.sampled, (544, 960))
        g = sent[0]
        self.assertEqual((g["6"]["inputs"]["width"], g["6"]["inputs"]["height"]), (544, 960))
        self.assertEqual(g["gpue_load_latent"]["inputs"]["latent_path"], LATENT)
        self.assertEqual(uploads, [])  # the picture is not the start of a continuation

    def test_an_older_comfyui_makes_a_new_clip(self):
        clip, sent, _ = self.run_one(motion=False, after=(LATENT, 544, 960))
        self.assertFalse(clip.continued)
        self.assertIsNone(clip.latent)
        self.assertNotIn("gpue_motion", sent[0])
        self.assertNotIn("gpue_save_latent", sent[0])


def pack_zip() -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("ComfyUI-H3-Motion-Context-a2bc959/__init__.py", "")
        z.writestr("ComfyUI-H3-Motion-Context-a2bc959/nodes.py", "")
    return buf.getvalue()


class Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class PackTest(unittest.TestCase):
    def test_added_once_at_its_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = comfyvideo.Install(tmp, "sm89")
            urls = []

            def opener(req, timeout=0):
                urls.append(req.full_url)
                return Response(pack_zip())
            self.assertTrue(comfyvideo.add_motion_pack(inst, opener))
            pack = os.path.join(inst.comfy, "custom_nodes", comfyvideo.MOTION_PACK[0])
            self.assertTrue(os.path.exists(os.path.join(pack, "nodes.py")))
            self.assertEqual(urls, [f"https://codeload.github.com/{comfyvideo.MOTION_PACK[1]}/zip/"
                                    f"{comfyvideo.MOTION_PACK[2]}"])
            self.assertTrue(comfyvideo.add_motion_pack(inst, opener))
            self.assertEqual(len(urls), 1)  # already there

    def test_a_failed_download_still_makes_clips(self):
        with tempfile.TemporaryDirectory() as tmp:
            said = []

            def opener(req, timeout=0):
                raise OSError("offline")
            self.assertFalse(comfyvideo.add_motion_pack(comfyvideo.Install(tmp, "sm89"), opener, said.append))
            self.assertIn("will not be continued", said[0])

    def test_old_latents_go(self):
        with tempfile.TemporaryDirectory() as tmp:
            inst = comfyvideo.Install(tmp, "sm89")
            top = os.path.join(inst.comfy, "output", "GPUEnsemble", "latents")
            for i in range(5):
                os.makedirs(os.path.join(top, f"c{i}"))
                os.utime(os.path.join(top, f"c{i}"), (1000 + i, 1000 + i))
            comfyvideo.prune_latents(inst, keep=2)
            self.assertEqual(sorted(os.listdir(top)), ["c3", "c4"])


def reply(content="", calls=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [{"id": f"c{i}", "type": "function", "function": {"name": n, "arguments": json.dumps(a)}}
                             for i, (n, a) in enumerate(calls)]
    return {"choices": [{"message": msg}]}


def team():
    return conductor.parse_team({"conductor": {"model": "qwen3.5-9b", "gpu": "CUDA1"},
                                 "agents": [{"name": "video", "role": "video", "model": "minimax-h3",
                                             "gpu": "100.64.0.20"}]}, base_port=9000)


class ConcertoTest(unittest.TestCase):
    def setUp(self):
        self.made = []

        def video(agent, prompt, shape, seconds, progress, picture=None, after=None):
            self.made.append((prompt, picture, after))
            n = len(self.made)
            return imagegen.Video(b"v%d" % n, "mp4", "video/mp4", 13.0, 1088, 1920, 124, 24,
                                  latent=f"GPUEnsemble/latents/c{n}/clip_00001.safetensors", sampled=(544, 960),
                                  continued=after is not None)
        self.o = conductor.Orchestra(team(), post=self.post, picture=lambda *a: self.fail("no picture"),
                                     video=video)
        self.replies = []

    def post(self, port, body):
        return self.replies.pop(0)

    def turn(self, messages, task, extra=None):
        self.replies = [reply("", [("ask_video", {"task": task, **(extra or {})})]), reply("できました。")]
        out = self.o.answer({"messages": messages})
        return out, out["choices"][0]["message"]["content"]

    def test_the_next_clip_goes_on_from_the_last(self):
        first = [{"role": "user", "content": "教室を歩く女の子の動画を作って"}]
        out, text = self.turn(first, "A girl walks along the classroom windows")
        self.assertIsNone(self.made[0][2])
        self.assertIn("/conductor/media/", text)
        chat = first + [{"role": "assistant", "content": text}, {"role": "user", "content": "続きを作って"}]
        out, _ = self.turn(chat, "She reaches the door and opens it")
        self.assertEqual(self.made[1][2], ("GPUEnsemble/latents/c1/clip_00001.safetensors", 544, 960))
        [entry] = out["x_conductor"]["pictures"]
        self.assertTrue(entry["continued"])

    def test_a_new_clip_when_not_asked_to_go_on(self):
        first = [{"role": "user", "content": "猫の動画を作って"}]
        _, text = self.turn(first, "A cat")
        chat = first + [{"role": "assistant", "content": text}, {"role": "user", "content": "次は犬の動画を作って"}]
        self.turn(chat, "A dog")
        self.assertIsNone(self.made[1][2])
        # the conductor may still say so itself
        chat = chat + [{"role": "assistant", "content": text}, {"role": "user", "content": "もう少し長く見たい"}]
        self.turn(chat, "The cat jumps", {"continue_last": True})
        self.assertIsNotNone(self.made[2][2])

    def test_the_users_own_picture_wins(self):
        first = [{"role": "user", "content": "猫の動画を作って"}]
        _, text = self.turn(first, "A cat")
        pic = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}
        chat = first + [{"role": "assistant", "content": text},
                        {"role": "user", "content": [{"type": "text", "text": "この画像の続きを作って"}, pic]}]
        self.turn(chat, "The picture comes alive")
        self.assertIsNone(self.made[1][2])
        self.assertIsNotNone(self.made[1][1])

    def test_a_video_the_gateway_no_longer_knows(self):
        chat = [{"role": "user", "content": "猫の動画を作って"},
                {"role": "assistant", "content": "![a cat](/conductor/media/20261208-100000-0123abcd.mp4)"},
                {"role": "user", "content": "続きを作って"}]
        self.turn(chat, "The cat jumps")
        self.assertIsNone(self.made[0][2])
