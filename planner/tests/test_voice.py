"""Voice chat (``voice``): hearing with Whisper on this PC, reading with VOICEVOX, and the page's part."""
import io
import json
import os
import shutil
import subprocess
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile
from unittest import mock

from gpuensemble_planner import chatpage, enginepage, handoff, preview, voice


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes, headers: dict | None = None) -> None:
        super().__init__(data)
        self.headers = headers or {"Content-Length": str(len(data))}

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class Opener:
    """Answers by URL part; records the requests."""

    def __init__(self, routes: dict) -> None:
        self.routes = routes
        self.seen: list = []

    def __call__(self, req, timeout=None):
        url = req.full_url if hasattr(req, "full_url") else req
        self.seen.append(req)
        for part, answer in self.routes.items():
            if part in url:
                if isinstance(answer, Exception):
                    raise answer
                return FakeResponse(answer() if callable(answer) else answer)
        raise urllib.error.URLError(f"no route for {url}")


class Base(unittest.TestCase):
    def setUp(self) -> None:
        self.home = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.home, True)


class SettingsTest(Base):
    def test_defaults_and_update(self) -> None:
        s = voice.Settings()
        self.assertFalse(s.speak)
        self.assertEqual(s.speaker, 2)
        t = voice.update_settings(s, {"speak": True, "speaker": "3", "speed": 9, "device": "cpu"})
        self.assertEqual((t.speak, t.speaker, t.speed, t.device), (True, 3, 2.0, "cpu"))
        with self.assertRaises(ValueError):
            voice.update_settings(s, {"device": "tpu"})
        with self.assertRaises(ValueError):
            voice.update_settings(s, {"speaker": "x"})

    def test_saved_in_home(self) -> None:
        v = voice.Voice(self.home)
        v.save_settings(voice.update_settings(v.settings, {"speak": True, "speaker": 8}))
        again = voice.Voice(self.home)
        self.assertTrue(again.settings.speak)
        self.assertEqual(again.settings.speaker, 8)
        self.assertTrue(os.path.exists(os.path.join(self.home, "voice", "settings.json")))


class Helpers(unittest.TestCase):
    def test_windows_asset(self) -> None:
        names = ["whisper-bin-Win32.zip", "whisper-bin-x64.zip", "whisper-blas-bin-x64.zip",
                 "whisper-cublas-11.8.0-bin-x64.zip", "whisper-cublas-12.4.0-bin-x64.zip", "whisper-v1.9.6-xcframework.zip"]
        self.assertEqual(voice.windows_asset(names, True), "whisper-cublas-12.4.0-bin-x64.zip")
        self.assertEqual(voice.windows_asset(names, False), "whisper-bin-x64.zip")
        self.assertEqual(voice.windows_asset(["whisper-bin-x64.zip"], True), "whisper-bin-x64.zip")
        self.assertIsNone(voice.windows_asset(["whisper-bin-Win32.zip"], False))
        # the names of the b5907 release (2026-12)
        now = ["whisper-bin-win-cuda-12.4.0-x64.zip", "whisper-bin-win-cuda-11.8.0-x64.zip", "whisper-bin-win-x64.zip"]
        self.assertEqual(voice.windows_asset(now, True), "whisper-bin-win-cuda-12.4.0-x64.zip")
        self.assertEqual(voice.windows_asset(now, False), "whisper-bin-win-x64.zip")

    def test_multipart(self) -> None:
        body, kind = voice.multipart({"response_format": "json"}, "file", "voice.wav", b"RIFFxxxx")
        boundary = kind.split("boundary=")[1]
        self.assertTrue(kind.startswith("multipart/form-data"))
        self.assertIn(b'name="response_format"\r\n\r\njson\r\n', body)
        self.assertIn(b'filename="voice.wav"', body)
        self.assertIn(b"RIFFxxxx", body)
        self.assertTrue(body.endswith(f"--{boundary}--\r\n".encode()))

    def test_clean_heard(self) -> None:
        self.assertEqual(voice.clean_heard("  明日の 天気は？ "), "明日の 天気は？")
        for noise in ("ご視聴ありがとうございました", "ご視聴ありがとうございました。", "[音楽]", "（拍手）", "", "   "):
            self.assertEqual(voice.clean_heard(noise), "", noise)
        self.assertEqual(voice.clean_heard("はい、お願いします"), "はい、お願いします")


class Setup(Base):
    def zip_with_server(self) -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as z:
            z.writestr("Release/whisper-server.exe", b"MZ")
            z.writestr("Release/ggml.dll", b"MZ")
        return out.getvalue()

    def test_downloads_build_and_model(self) -> None:
        releases = [{"tag_name": "v1.9.6", "assets": []},
                    {"tag_name": "b5910", "prerelease": True, "assets": [
                        {"name": "whisper-bin-win-cuda-12.4.0-x64.zip", "browser_download_url": "https://example/pre.zip"}]},
                    {"tag_name": "b5907", "assets": [
                        {"name": "whisper-bin-win-x64.zip", "browser_download_url": "https://example/cpu.zip"},
                        {"name": "whisper-bin-win-cuda-12.4.0-x64.zip", "browser_download_url": "https://example/cuda.zip"}]}]
        opener = Opener({"/releases?": json.dumps(releases).encode(), "cuda.zip": self.zip_with_server(),
                         voice.MODEL: b"model"})
        v = voice.Voice(self.home, opener=opener, cuda=lambda: True)
        with mock.patch.object(voice.sys, "platform", "win32"):
            v._setup()
            self.assertEqual(v.setup_state["error"], "")
            self.assertTrue(v.installed())
            self.assertIn("b5907-whisper-bin-win-cuda-12.4.0-x64", v.server_path())
        self.assertFalse(v.setup_state["running"])
        with open(v.model_path(), "rb") as f:
            self.assertEqual(f.read(), b"model")
        self.assertFalse([n for n in os.listdir(os.path.join(self.home, "voice", "whisper")) if n.endswith(".zip")])

    def test_error_is_kept_for_the_page(self) -> None:
        v = voice.Voice(self.home, opener=Opener({"/releases?": urllib.error.URLError("offline")}), cuda=lambda: False)
        with mock.patch.object(voice.sys, "platform", "win32"):
            v._setup()
        self.assertIn("offline", v.setup_state["error"])
        self.assertFalse(v.installed())


class Speaking(Base):
    def test_speakers_and_speak(self) -> None:
        speakers = [{"name": "四国めたん", "styles": [{"name": "ノーマル", "id": 2}, {"name": "あまあま", "id": 0}]},
                    {"name": "ずんだもん", "styles": [{"name": "ノーマル", "id": 3}]}]
        opener = Opener({"/speakers": json.dumps(speakers).encode(), "/audio_query": b'{"speedScale": 1.0}',
                         "/synthesis": b"RIFFwav"})
        v = voice.Voice(self.home, opener=opener, voicevox="http://vv")
        self.assertEqual(v.speakers()[0], {"id": 2, "name": "四国めたん（ノーマル）"})
        self.assertEqual(len(v.speakers()), 3)
        v.save_settings(voice.update_settings(v.settings, {"speaker": 3, "speed": 1.3}))
        self.assertEqual(v.speak("こんにちは。\n元気？"), b"RIFFwav")
        query = [r for r in opener.seen if "/audio_query" in r.full_url][0]
        self.assertIn("speaker=3", query.full_url)
        synth = [r for r in opener.seen if "/synthesis" in r.full_url][0]
        self.assertEqual(json.loads(synth.data)["speedScale"], 1.3)
        # another member of a Concerto talk speaks in its own voice; the chosen one stays as it was
        code, kind, data = voice.handle(v, "POST", voice.PREFIX + "/speak", '{"text": "やあ", "speaker": 8}'.encode(), "127.0.0.1")
        self.assertEqual((code, kind), (200, "audio/wav"))
        self.assertIn("speaker=8", [r for r in opener.seen if "/audio_query" in r.full_url][-1].full_url)
        self.assertEqual(v.settings.speaker, 3)

    def test_no_voicevox(self) -> None:
        v = voice.Voice(self.home, opener=Opener({}), voicevox="http://vv")
        self.assertEqual(v.speakers(), [])
        code, kind, data = voice.handle(v, "POST", voice.PREFIX + "/speak", '{"text": "はい"}'.encode(), "127.0.0.1")
        self.assertEqual(code, 503)


class Hearing(Base):
    def test_not_set_up(self) -> None:
        v = voice.Voice(self.home)
        code, _, data = voice.handle(v, "POST", voice.PREFIX + "/listen", b"RIFF", "127.0.0.1")
        self.assertEqual(code, 409)

    def test_listen_posts_the_wav(self) -> None:
        opener = Opener({"/inference": b'{"text": " \\u660e\\u65e5\\u306e\\u5929\\u6c17\\u306f\\uff1f\\n"}'})
        v = voice.Voice(self.home, opener=opener)
        v.port = 4321
        with mock.patch.object(v, "ensure_server"):
            out = voice.handle(v, "POST", voice.PREFIX + "/listen", b"RIFFdata", "127.0.0.1")
        self.assertEqual(out[0], 200)
        self.assertEqual(json.loads(out[2])["text"], "明日の天気は？")
        req = opener.seen[0]
        self.assertEqual(req.full_url, "http://127.0.0.1:4321/inference")
        self.assertIn(b"RIFFdata", req.data)

    def test_server_falls_back_to_the_cpu(self) -> None:
        folder = os.path.join(self.home, "voice", "whisper", "b")
        os.makedirs(folder)
        exe = os.path.join(folder, "whisper-server.exe" if os.name == "nt" else "whisper-server")
        open(exe, "wb").close()
        os.makedirs(os.path.join(self.home, "voice", "models"))
        open(os.path.join(self.home, "voice", "models", voice.MODEL), "wb").close()
        started = []

        class Proc:
            def __init__(self, args, **kw):
                started.append(args)
                self.cpu = "-ng" in args
                self.port = int(args[args.index("--port") + 1])
                self.server = None
                if self.cpu:
                    import socket
                    self.server = socket.socket()
                    self.server.bind(("127.0.0.1", self.port))
                    self.server.listen(1)

            def poll(self):
                return None if self.cpu else 1

            def terminate(self):
                if self.server:
                    self.server.close()

            def wait(self, timeout=None):
                return 0

        v = voice.Voice(self.home, popen=Proc)
        v.ensure_server()
        self.assertEqual(len(started), 2)
        self.assertNotIn("-ng", started[0])
        self.assertIn("-ng", started[1])
        self.assertEqual(started[1][started[1].index("-t") + 1], str(voice.cpu_threads()))
        self.assertIn("-l", started[0])
        self.assertTrue(v.on_cpu)
        v.stop()


class Handle(Base):
    def test_paths_and_guards(self) -> None:
        v = voice.Voice(self.home, opener=Opener({}))
        self.assertIsNone(voice.handle(v, "GET", "/gpuensemble/chats", None, "127.0.0.1"))
        self.assertEqual(voice.handle(v, "GET", voice.PREFIX, None, "192.168.1.5")[0], 403)
        self.assertEqual(voice.handle(None, "GET", voice.PREFIX, None, "127.0.0.1")[0], 404)
        with mock.patch.object(preview, "VOICE", False):
            self.assertEqual(voice.handle(v, "GET", voice.PREFIX, None, "127.0.0.1")[0], 404)
        code, kind, data = voice.handle(v, "GET", voice.PREFIX, None, "127.0.0.1")
        self.assertEqual(code, 200)
        state = json.loads(data)
        self.assertFalse(state["installed"])
        self.assertFalse(state["voicevox"])
        code, _, data = voice.handle(v, "PUT", voice.PREFIX, b'{"speak": true}', "127.0.0.1")
        self.assertTrue(json.loads(data)["settings"]["speak"])
        self.assertEqual(voice.handle(v, "PUT", voice.PREFIX, b'{"device": "x"}', "127.0.0.1")[0], 400)
        self.assertEqual(voice.handle(v, "GET", voice.PREFIX + "/nope", None, "127.0.0.1")[0], 404)

    def test_front_routes_voice(self) -> None:
        page = enginepage.page(False)
        front = handoff.Front(("127.0.0.1", 0), ("127.0.0.1", 9), None, page=page, home=self.home).start()
        self.addCleanup(front.close)
        port = front.server_address[1]
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{voice.PREFIX}", timeout=10) as r:
            self.assertIn("settings", json.load(r))
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/chat", timeout=10) as r:
            self.assertIn("Voice.init(", r.read().decode("utf-8"))


class Page(unittest.TestCase):
    def test_in_both_pages(self) -> None:
        for page in (chatpage.PAGE, enginepage.PAGE):
            self.assertIn("const Voice = (() => {", page)
            self.assertIn("Voice.init({state:", page)
            self.assertIn("#voicePanel", page)
            self.assertLess(page.index("const Voice ="), page.index("Voice.init("))
            self.assertIn("Voice.heard()", page)
            self.assertIn("Voice.said(m)", page)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_script_parses_and_helpers_work(self) -> None:
        body = voice.SCRIPT.split("const Voice = (() => {", 1)[1]
        js = ("const navigator = {language: 'ja'}; const localStorage = {getItem: () => null};\n"
              "function inner() {" + body.rsplit("return {init, heard, said, named};", 1)[0]
              + "\nreturn {sentences, wav16k, heard, said, sides};}\n"
              "const {sentences, wav16k, heard, said, sides} = inner();\n"
              "const out = {};\n"
              "out.part = sentences('こんにちは。今日は晴れ', false);\n"
              "out.all = sentences('こんにちは。今日は晴れ', true);\n"
              "out.dots = sentences('「…」。\\n\\nはい！', true);\n"
              "out.heard = [heard(), said({role: 'user', content: 'a'}), said({role: 'user', content: 'a', voice: true}).startsWith('a\\n\\n（音声'), said({role: 'assistant', content: 'b', voice: true})];\n"
              "out.sides = [sides('\\u0001A\\u0002\\nそう。（B: へー）でね。（C「いや、それは—」「あっ、どうぞ」）'), sides('注（メモ: 下）')];\n"
              "const blob = wav16k([new Float32Array(48000).fill(0.5)], 48000);\n"
              "blob.arrayBuffer().then(b => { const v = new DataView(b); out.wav = [b.byteLength, v.getUint32(24, true), v.getInt16(44, true)];\n"
              "console.log(JSON.stringify(out)); });\n")
        # through stdin as UTF-8 (on Windows a Japanese ``-e`` argument and the console code page break it)
        run = subprocess.run(["node", "-"], input=js.replace("console.log(JSON.stringify(out))",
                                                              "console.log(JSON.stringify(out).replace(/[^\\x00-\\x7f]/g, "
                                                              "c => '\\\\u' + c.charCodeAt(0).toString(16).padStart(4, '0')))"
                                                              ).encode("utf-8"), capture_output=True, check=True)
        out = json.loads(run.stdout.decode("ascii"))
        self.assertEqual(out["part"], [["こんにちは。"], 6])
        self.assertEqual(out["all"], [["こんにちは。", "今日は晴れ"], 11])
        self.assertEqual(out["dots"][0], ["はい！"])
        self.assertEqual(out["heard"], [{}, "a", True, "b"])
        # side lines in a 雑談 are read in the speaker's voice without the name, then back (no name in a plain answer)
        self.assertEqual(out["sides"], ["\u0001A\u0002\nそう。\u0001\u0003B\u0002へー。\u0001\u0003\u0002でね。"
                                        "\u0001\u0003C\u0002いや、それは。あっ、どうぞ。\u0001\u0003\u0002",
                                        "注（メモ: 下）"])
        self.assertEqual(out["wav"], [44 + 16000 * 2, 16000, 16383])


if __name__ == "__main__":
    unittest.main()


class ScriptTest(unittest.TestCase):
    def test_no_statement_after_a_line_comment(self) -> None:
        # a statement written after `//` on the same line is silently a comment (the 🔊 button lost
        # its title and stayed shown when voice could not be used)
        for line in voice.SCRIPT.splitlines():
            if "//" in line and "://" not in line:
                after = line.split("//", 1)[1]
                self.assertNotRegex(after, r"\b\w+(\.\w+)+\s*=\s*[^=]", line)
