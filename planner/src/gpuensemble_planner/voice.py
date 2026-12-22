"""Talking with the chat pages by voice: the user's speech heard on this PC, the answers read aloud.

2026-12-15: 「音声での会話もしてみたい」, and on the card: hearing on this PC with Whisper from the start
(the voice does not leave the PC).

* Hearing: whisper.cpp's ``whisper-server`` with ``ggml-large-v3-turbo-q5_0.bin`` (0.57 GB; the CUDA build is 0.7 GB more), both fetched once
  into ``home/voice`` when the user agrees in the page (the release's Windows build: CUDA when the NVIDIA driver
  runs it, else the CPU one). The page records the microphone, cuts at a pause, makes a 16 kHz WAV and posts it
  to ``POST /gpuensemble/voice/listen``; the text goes into the chat as the user's message. The server starts on
  the first use and stays up; when it cannot start on the card (no room) it runs on the CPU.
* Speaking: a VOICEVOX ENGINE on this PC (``127.0.0.1:50021``, the VOICEVOX app starts one) reads answers and
  Aria's messages, one sentence at a time (``POST /gpuensemble/voice/speak`` gives a WAV). Without VOICEVOX the
  page uses the browser's own voice (Windows has Japanese ones).

Everything under ``/gpuensemble/voice`` answers a page on this PC only.
"""
from __future__ import annotations

import atexit
import io
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import asdict, dataclass
from typing import Callable

PREFIX = "/gpuensemble/voice"
LOCAL = {"127.0.0.1", "::1", "::ffff:127.0.0.1"}
REPO = "ggml-org/whisper.cpp"
API = "https://api.github.com"
MODEL = "ggml-large-v3-turbo-q5_0.bin"
MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/" + MODEL
VOICEVOX = "http://127.0.0.1:50021"
MAX_AUDIO = 16 * 1024 * 1024  # bytes of one recording (16 kHz 16-bit mono: about 8 minutes)
MAX_SPEAK = 400  # characters read in one request (the page sends a sentence at a time)
START_WAIT = 90.0  # seconds for whisper-server to load its model
# What Whisper writes for silence or noise: YouTube endings from its training data (well known for Japanese).
HALLUCINATIONS = re.compile(r"^(?:ご視聴ありがとうございました|ご清聴ありがとうございました|チャンネル登録(?:を)?お願いします|"
                            r"おやすみなさい|はい|ん|\[.*\]|\(.*\)|（.*）)[。！!、\s]*$")


@dataclass
class Settings:
    speak: bool = False  # read answers aloud
    speaker: int = 2  # VOICEVOX style id (2: 四国めたん ノーマル)
    speed: float = 1.1
    device: str = "gpu"  # where Whisper runs: "gpu" (falls back to the CPU) or "cpu"

    def public(self) -> dict:
        return asdict(self)


def update_settings(s: Settings, data: dict) -> Settings:
    out = Settings(**asdict(s))
    if "speak" in data:
        out.speak = bool(data["speak"])
    if "speaker" in data:
        try:
            out.speaker = int(data["speaker"])
        except (TypeError, ValueError):
            raise ValueError("speaker: a VOICEVOX style id") from None
    if "speed" in data:
        try:
            out.speed = min(2.0, max(0.5, float(data["speed"])))
        except (TypeError, ValueError):
            raise ValueError("speed: 0.5 to 2.0") from None
    if "device" in data:
        if data["device"] not in ("gpu", "cpu"):
            raise ValueError("device: gpu or cpu")
        out.device = data["device"]
    return out


# Windows builds by name: today ``whisper-bin-win-cuda-12.4.0-x64.zip``, before ``whisper-cublas-12.4.0-bin-x64.zip``
CUDA_ASSET = re.compile(r"whisper-(?:bin-win-cuda-12[\d.]*-x64|cublas-12[\d.]*-bin-x64)\.zip")
CPU_ASSET = re.compile(r"whisper-bin-(?:win-)?(?:cpu-)?x64\.zip")


def windows_asset(names: list[str], cuda: bool) -> str | None:
    """The release file for Windows: the CUDA 12 build when ``cuda``, else (or without one) the CPU build."""
    if cuda:
        found = sorted((n for n in names if CUDA_ASSET.fullmatch(n)), reverse=True)
        if found:
            return found[0]
    found = sorted(n for n in names if CPU_ASSET.fullmatch(n))
    return found[0] if found else None


def find_server(folder: str) -> str | None:
    exe = "whisper-server.exe" if sys.platform == "win32" else "whisper-server"
    for root, _dirs, files in os.walk(folder):
        if exe in files:
            return os.path.join(root, exe)
    return None


def multipart(fields: dict[str, str], name: str, filename: str, data: bytes) -> tuple[bytes, str]:
    boundary = "gpue" + uuid.uuid4().hex
    out = io.BytesIO()
    for k, v in fields.items():
        out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    out.write(f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
              f"Content-Type: audio/wav\r\n\r\n".encode())
    out.write(data)
    out.write(f"\r\n--{boundary}--\r\n".encode())
    return out.getvalue(), f"multipart/form-data; boundary={boundary}"


def clean_heard(text: str) -> str:
    text = " ".join(text.split())
    return "" if not text or HALLUCINATIONS.match(text) else text


def cpu_threads() -> int:
    """Threads for hearing on the CPU: whisper-server takes 4 by itself (17 s per sentence on 36 threads)."""
    return max(4, min(16, (os.cpu_count() or 8) // 2))


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Voice:
    """Whisper's install and server for one home folder, and the way to VOICEVOX."""

    def __init__(self, home: str, opener: Callable = urllib.request.urlopen, popen: Callable = subprocess.Popen,
                 cuda: Callable[[], bool] | None = None, voicevox: str = VOICEVOX) -> None:
        self.home = home
        self.folder = os.path.join(home, "voice")
        self.opener = opener
        self.popen = popen
        self.cuda = cuda or _cuda_ok
        self.voicevox = voicevox
        self.lock = threading.Lock()
        self.setup_state: dict = {"running": False, "done": 0, "total": 0, "step": "", "error": ""}
        self.proc = None
        self.port = 0
        self.on_cpu = False

    # -- settings --------------------------------------------------------------------------------------
    def settings_path(self) -> str:
        return os.path.join(self.folder, "settings.json")

    @property
    def settings(self) -> Settings:
        try:
            with open(self.settings_path(), encoding="utf-8") as f:
                data = json.load(f)
            return update_settings(Settings(), data if isinstance(data, dict) else {})
        except (OSError, ValueError):
            return Settings()

    def save_settings(self, s: Settings) -> None:
        os.makedirs(self.folder, exist_ok=True)
        with open(self.settings_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(s.public(), f, indent=1)
        os.replace(self.settings_path() + ".tmp", self.settings_path())

    # -- install ---------------------------------------------------------------------------------------
    def model_path(self) -> str:
        return os.path.join(self.folder, "models", MODEL)

    def server_path(self) -> str | None:
        return find_server(os.path.join(self.folder, "whisper"))

    def installed(self) -> bool:
        return bool(self.server_path()) and os.path.exists(self.model_path())

    def start_setup(self) -> dict:
        with self.lock:
            if self.setup_state["running"]:
                return dict(self.setup_state)
            self.setup_state = {"running": True, "done": 0, "total": 0, "step": "", "error": ""}
        threading.Thread(target=self._setup, name="voice-setup", daemon=True).start()
        return dict(self.setup_state)

    def _progress(self, step: str, done: int, total: int) -> None:
        with self.lock:
            self.setup_state.update(step=step, done=done, total=total)

    def _setup(self) -> None:
        try:
            if not self.server_path():
                if sys.platform != "win32":
                    raise OSError("whisper.cpp publishes builds for Windows only: build whisper-server and put it "
                                  f"under {os.path.join(self.folder, 'whisper')}")
                # the newest release that carries a Windows build: the tagged versions (v1.9.6) come without
                # files, the builds sit on build-number releases (b5907)
                req = urllib.request.Request(f"{API}/repos/{REPO}/releases?per_page=30",
                                             headers={"Accept": "application/vnd.github+json",
                                                      "User-Agent": "GPUEnsemble"})
                with self.opener(req, timeout=60) as r:
                    releases = json.load(r)
                cuda = self.cuda()
                release, name = {}, None
                for rel in releases if isinstance(releases, list) else []:
                    if rel.get("draft") or rel.get("prerelease"):
                        continue
                    name = windows_asset([a.get("name", "") for a in rel.get("assets") or []], cuda)
                    if name:
                        release = rel
                        break
                if not name:
                    raise OSError(f"no Windows build in the last {len(releases)} whisper.cpp releases")
                assets = {a["name"]: a for a in release.get("assets", [])}
                tag = str(release.get("tag_name") or "latest")
                archive = os.path.join(self.folder, "whisper", f"{tag}-{name}")
                self._download(assets[name]["browser_download_url"], archive, "whisper.cpp")
                dest = archive[:-len(".zip")]
                with zipfile.ZipFile(archive) as z:
                    z.extractall(dest)
                os.remove(archive)
                if not find_server(dest):
                    raise OSError(f"no whisper-server in {name}")
            if not os.path.exists(self.model_path()):
                self._download(MODEL_URL, self.model_path(), MODEL)
            with self.lock:
                self.setup_state.update(running=False, step="done")
        except Exception as e:  # noqa: BLE001 - shown in the page
            with self.lock:
                self.setup_state.update(running=False, error=str(e))

    def _download(self, url: str, dest: str, step: str) -> None:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        part = dest + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "GPUEnsemble"})
        with self.opener(req, timeout=120) as r, open(part, "wb") as f:
            total = int(r.headers.get("Content-Length") or 0) if getattr(r, "headers", None) else 0
            done = 0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                self._progress(step, done, total)
        os.replace(part, dest)

    # -- the server ----------------------------------------------------------------------------------------
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def ensure_server(self) -> None:
        with self.lock:
            if self.running():
                return
            exe = self.server_path()
            if not exe or not os.path.exists(self.model_path()):
                raise LookupError("Whisper is not set up yet")
            tries = [False, True] if self.settings.device == "gpu" else [True]
            last = ""
            for cpu in tries:
                self.port = free_port()
                args = [exe, "-m", self.model_path(), "--host", "127.0.0.1", "--port", str(self.port),
                        "-l", "ja", "-fa"] + (["-ng", "-t", str(cpu_threads())] if cpu else [])
                with open(os.path.join(self.folder, "whisper-server.log"), "ab") as log:  # the child keeps its copy
                    self.proc = self.popen(args, stdout=log, stderr=subprocess.STDOUT, cwd=os.path.dirname(exe),
                                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                end = time.monotonic() + START_WAIT
                while time.monotonic() < end and self.proc.poll() is None:
                    try:
                        with socket.create_connection(("127.0.0.1", self.port), timeout=1):
                            self.on_cpu = cpu
                            return
                    except OSError:
                        time.sleep(0.3)
                last = f"whisper-server stopped (code {self.proc.poll()})" if self.proc.poll() is not None \
                    else "whisper-server did not start in time"
                self.stop_locked()
            raise OSError(last + f"; see {os.path.join(self.folder, 'whisper-server.log')}")

    def stop_locked(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except Exception:  # noqa: BLE001
                self.proc.kill()
        self.proc = None

    def stop(self) -> None:
        with self.lock:
            self.stop_locked()

    def listen(self, wav: bytes) -> dict:
        if not wav or len(wav) > MAX_AUDIO:
            raise ValueError("no recording, or a recording too long")
        self.ensure_server()
        body, kind = multipart({"response_format": "json", "temperature": "0.0", "language": "ja"},
                               "file", "voice.wav", wav)
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/inference", data=body,
                                     headers={"Content-Type": kind})
        start = time.monotonic()
        with self.opener(req, timeout=120) as r:
            data = json.loads(r.read().decode("utf-8") or "{}")
        return {"text": clean_heard(str(data.get("text") or "")), "seconds": round(time.monotonic() - start, 2),
                "cpu": self.on_cpu}

    # -- VOICEVOX ---------------------------------------------------------------------------------------
    def speakers(self) -> list[dict]:
        """``[{"id", "name"}]`` of the styles of a running VOICEVOX ENGINE, or [] without one."""
        try:
            with self.opener(urllib.request.Request(self.voicevox + "/speakers"), timeout=2) as r:
                data = json.loads(r.read().decode("utf-8"))
        except (OSError, ValueError, urllib.error.URLError):
            return []
        out = []
        for sp in data if isinstance(data, list) else []:
            for st in sp.get("styles") or []:
                if isinstance(st.get("id"), int):
                    out.append({"id": st["id"], "name": f"{sp.get('name', '')}（{st.get('name', '')}）"})
        return out

    def speak(self, text: str, speaker: int | None = None) -> bytes:
        """A WAV of ``text`` in the chosen voice, or in ``speaker`` (another member of a Concerto talk)."""
        text = " ".join(str(text).split())[:MAX_SPEAK]
        if not text:
            raise ValueError("no text")
        s = self.settings
        if speaker is not None:
            s.speaker = speaker
        q = urllib.parse.urlencode({"text": text, "speaker": s.speaker})
        with self.opener(urllib.request.Request(f"{self.voicevox}/audio_query?{q}", data=b"", method="POST"),
                         timeout=30) as r:
            query = json.loads(r.read().decode("utf-8"))
        query["speedScale"] = s.speed
        req = urllib.request.Request(f"{self.voicevox}/synthesis?speaker={s.speaker}",
                                     data=json.dumps(query).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with self.opener(req, timeout=60) as r:
            return r.read()

    def status(self) -> dict:
        with self.lock:
            setup = dict(self.setup_state)
        return {"settings": self.settings.public(), "installed": self.installed(), "running": self.running(),
                "cpu": self.on_cpu, "setup": setup, "model": MODEL, "voicevox": bool(self.speakers())}


def _cuda_ok() -> bool:
    from . import llamabin
    driver = llamabin.nvidia_driver()
    need = llamabin.CUDA_MIN_DRIVER.get("win32")
    return driver is not None and need is not None and driver >= need


_services: dict[str, Voice] = {}
_services_lock = threading.Lock()


def service(home: str | None) -> Voice | None:
    if not home:
        return None
    with _services_lock:
        if home not in _services:
            _services[home] = Voice(home)
        return _services[home]


@atexit.register
def _stop_all() -> None:
    for v in list(_services.values()):
        try:
            v.stop()
        except Exception:  # noqa: BLE001
            pass


def _json(code: int, body: dict) -> tuple[int, str, bytes]:
    return code, "application/json; charset=utf-8", json.dumps(body, ensure_ascii=False).encode("utf-8")


def handle(v: Voice | None, method: str, path: str, body: bytes | None,
           client: str) -> tuple[int, str, bytes] | None:
    """(status, content type, bytes) for a request under ``PREFIX``, or None for another path. ``GET`` state,
    ``PUT`` settings, ``POST /setup`` fetch Whisper, ``POST /listen`` a WAV -> ``{"text"}``, ``GET /speakers``,
    ``POST /speak`` ``{"text"}`` -> WAV (503 without VOICEVOX: the page uses the browser's voice)."""
    path = path.split("?")[0]
    if path != PREFIX and not path.startswith(PREFIX + "/"):
        return None
    from . import preview
    if v is None or not preview.VOICE:
        return _json(404, {"error": {"message": "voice is not on here"}})
    if client not in LOCAL:
        return _json(403, {"error": {"message": "voice is used only from this PC"}})
    rest = path[len(PREFIX):].strip("/")
    try:
        if rest == "" and method == "GET":
            return _json(200, v.status())
        if rest == "" and method == "PUT":
            data = json.loads((body or b"{}").decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("a JSON object is wanted")
            v.save_settings(update_settings(v.settings, data))
            return _json(200, v.status())
        if rest == "setup" and method == "POST":
            return _json(200, {"setup": v.start_setup()})
        if rest == "listen" and method == "POST":
            return _json(200, v.listen(body or b""))
        if rest == "speakers" and method == "GET":
            return _json(200, {"speakers": v.speakers()})
        if rest == "speak" and method == "POST":
            data = json.loads((body or b"{}").decode("utf-8"))
            try:
                who = (data or {}).get("speaker")
                return 200, "audio/wav", v.speak(str((data or {}).get("text") or ""),
                                                 who if isinstance(who, int) and not isinstance(who, bool) else None)
            except (OSError, urllib.error.URLError) as e:
                return _json(503, {"error": {"message": f"VOICEVOX is not running here: {e}"}})
    except LookupError as e:
        return _json(409, {"error": {"message": str(e)}})
    except (ValueError, UnicodeDecodeError) as e:
        return _json(400, {"error": {"message": str(e)}})
    except (OSError, urllib.error.URLError) as e:
        return _json(500, {"error": {"message": str(e)}})
    return _json(404, {"error": {"message": "no such voice request"}})


# -- the page's part -------------------------------------------------------------------------------------------
STYLE = r"""
#mic { font-size: 16px; padding: 6px 10px; }
#mic.on { border-color: var(--gold); color: var(--ink); background: var(--soft); animation: voicepulse 1s infinite alternate; }
@keyframes voicepulse { from { opacity: .55; } to { opacity: 1; } }
#mic.heard { border-color: var(--gold); }
.voicebtn.on { color: var(--ink); border-color: var(--gold); background: var(--soft); }
#voicePanel { position: fixed; top: 56px; right: 16px; z-index: 21; width: min(380px, calc(100vw - 32px));
  background: var(--chrome); border: 1px solid var(--line); border-radius: 10px; padding: 12px; font-size: 13px; }
#voicePanel[hidden] { display: none; }
#voicePanel label { display: flex; gap: 8px; align-items: center; margin: 8px 0 4px; color: var(--muted); }
#voicePanel label input[type=checkbox] { width: auto; }
#voicePanel select, #voicePanel input[type=number] { width: 100%; box-sizing: border-box; background: var(--surface);
  color: var(--ink); border: 1px solid var(--line); border-radius: 6px; padding: 6px; font: inherit; }
#voicePanel .row { display: flex; gap: 8px; justify-content: flex-end; align-items: center; margin-top: 10px; }
#voicePanel .note { color: var(--muted); font-size: 12px; margin-top: 8px; }
#voicePanel .credit { color: var(--gold); font-size: 12px; margin-top: 6px; }
"""

SCRIPT = r"""
const Voice = (() => {
  const API = "/gpuensemble/voice";
  const JA = (navigator.language || "ja").toLowerCase().startsWith("ja");
  const T = JA ? {
    title: "声の会話: マイク・読み上げ・声の設定", mic: "話す（もう一度押すとすぐ送ります）",
    speak: "答えとアリアの話を読み上げる", who: "討論・雑談の話し手ごとの声", talk: "会話モード（読み終わったら続けて聞く）", voice: "声（VOICEVOX）",
    speed: "読む速さ", device: "聞き取り（Whisper）を動かす場所", gpu: "カード（入らなければ CPU）", cpu: "CPU",
    noVoicevox: "VOICEVOX が動いていないので、ブラウザーの声で読みます。VOICEVOX を起動すると声を選べます。",
    setup: "聞き取りの準備", setupNote: "声の聞き取りはこの PC の中の Whisper（whisper.cpp と large-v3-turbo。CUDA 版で約 1.3 GB）で行い、声は外に出ません。最初の 1 回だけダウンロードします。",
    install: "ダウンロードして準備", installing: "ダウンロード中", ready: "準備できています", close: "閉じる",
    listening: "聞いています…", hearing: "聞き取り中…", nothing: "聞き取れませんでした", notLocal: "マイクはこの PC で開いたページ（127.0.0.1）でだけ使えます。",
    noMic: "マイクを使えませんでした: ", cpuNote: "（CPU で聞き取り中）", credit: n => `VOICEVOX:${n}`,
  } : {
    title: "Voice chat: microphone, reading aloud, voices", mic: "Speak (press again to send at once)",
    speak: "Read answers and Aria's messages aloud", who: "Voice of each speaker in a talk", talk: "Conversation mode (listen again after reading)",
    voice: "Voice (VOICEVOX)", speed: "Speed", device: "Where hearing (Whisper) runs", gpu: "Card (CPU if it does not fit)",
    cpu: "CPU", noVoicevox: "VOICEVOX is not running, so the browser's voice reads. Start VOICEVOX to choose voices.",
    setup: "Set up hearing", setupNote: "Your speech is heard on this PC by Whisper (whisper.cpp + large-v3-turbo, about 1.3 GB with the CUDA build); the voice never leaves the PC. Downloaded once.",
    install: "Download and set up", installing: "Downloading", ready: "Ready", close: "Close",
    listening: "Listening…", hearing: "Hearing…", nothing: "Nothing heard", notLocal: "The microphone works only in a page opened on this PC (127.0.0.1).",
    noMic: "Could not use the microphone: ", cpuNote: " (hearing on the CPU)", credit: n => `VOICEVOX:${n}`,
  };
  let hooks = null, state = null, speakers = [], panel = null, mic = null, btn = null, usable = false;
  let talk = localStorage.getItem("gpue-voice-talk") === "1";

  async function call(path, method, body, raw) {
    const r = await fetch(API + path, Object.assign({method: method || "GET", cache: "no-store"},
      raw ? {headers: {"Content-Type": "audio/wav"}, body: raw}
          : body ? {headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)} : {}));
    if (r.ok && (r.headers.get("Content-Type") || "").startsWith("audio/")) return r.blob();
    const j = await r.json().catch(() => ({}));
    if (!r.ok) { const e = new Error((j.error || {}).message || String(r.status)); e.status = r.status; throw e; }
    return j;
  }
  function hint(text) {
    const h = document.getElementById("hint");
    if (h) h.textContent = text || "";
  }

  // ---- reading aloud ---------------------------------------------------------------------------------------
  // the chat's last answer is read sentence by sentence while it is still being written
  let current = null, spoken = 0, count = -1, chat = null, queue = [], playing = false, audio = null, browserVoice = false;
  // In 討論・雑談・企画会議 one answer holds several models' lines, each after a bold heading such as
  // 「💬 Qwen3.5-9B · 指揮者」: the heading is not read, it switches to that model's own voice.
  // 「⚡ 名前」 is a line that cut in. Side lines in a 雑談, 「（名前: へー）」 (a backchannel) and
  // 「（名前「…—」「あっ、どうぞ」）」 (an overlap), are read in that model's voice without its name, then the voice goes back.
  const HEAD = /^\s*[\u{1F4AC}\u{1F7E2}\u{1F534}\u{1F535}\u{1F7E3}\u{1F4A1}\u{1F3AF}\u{26A1}]/u;
  function sides(t) {
    if (t.indexOf("\u0001") < 0) return t;  // only inside a talk: elsewhere 「（注: …）」 is plain text
    return t.replace(/（([^（）「」:：\n\u0001\u0002]{1,60})「([^」\n]*)」(?:「([^」\n]*)」)?）/g,
                     (_, n, a, b) => "\u0001\u0003" + n.trim() + "\u0002" + a.replace(/[—―-]+$/, "") + "。" + (b ? b + "。" : "") + "\u0001\u0003\u0002")
            .replace(/（([^（）「」:：\n\u0001\u0002]{1,60})[:：]\s*([^（）\n]{1,20})）/g,
                     (_, n, a) => "\u0001\u0003" + n.trim() + "\u0002" + a + "。\u0001\u0003\u0002");
  }
  function plain(el) {
    const copy = el.cloneNode(true);
    copy.querySelectorAll("details, pre, .who, .cadtag, .working, img, video, button, .webnote").forEach(n => n.remove());
    copy.querySelectorAll("b, strong").forEach(b => {
      const t = b.textContent || "";
      if (HEAD.test(t)) b.textContent = "\u0001" + t.replace(HEAD, "").split(/[·(（]/)[0].trim() + "\u0002\n";
    });
    return sides((copy.textContent || "").replace(/\u0002\n\s*[·・]\s*(?:指揮者|conductor)/g, "\u0002\n"))  // 「💬 名前 · 指揮者」
      .replace(/https?:\/\/\S+/g, "").replace(/[*#>`|_~]/g, " ")
      .replace(/[\u{1F300}-\u{1FAFF}\u{2600}-\u{27BF}]/gu, "");
  }
  function sentences(text, all) {
    const out = [];
    let at = 0;
    const re = /[。！？!?\n]+|\.(?=\s)/g;
    let m;
    while ((m = re.exec(text))) { out.push(text.slice(at, m.index + m[0].length)); at = m.index + m[0].length; }
    if (all && at < text.length) { out.push(text.slice(at)); at = text.length; }
    return [out.map(s => s.trim()).filter(s => /[\p{L}\p{N}]/u.test(s)), at];
  }
  function tick() {
    if (!usable || !hooks) return;
    const s = hooks.state();
    const bots = document.querySelectorAll("#log .msg.bot");
    const last = bots[bots.length - 1] || null;
    if (s.chat !== chat || bots.length < count || bots.length > count + 2 || !(state && state.settings.speak)) {
      // another chat, a page drawn again, or reading is off: nothing that is there now is read
      chat = s.chat; count = bots.length; current = last; spoken = last ? plain(last).length : 0;
      return;
    }
    count = bots.length;
    if (waiting >= 0 && !s.busy && !playing && !recording && bots.length > waiting
        && (!last || spoken >= plain(last).length)) {
      // conversation mode: the answer to what was heard has been read, so listen again
      waiting = -1;
      if (talk) setTimeout(() => { if (!playing && !recording) listen(); }, 300);
    }
    if (!last) return;
    if (last !== current) { current = last; spoken = 0; who = main = null; }
    if (last.classList.contains("error")) return;
    const text = plain(last);
    for (;;) {
      const rest = text.slice(spoken), at = rest.indexOf("\u0001");
      if (at < 0) {
        const [parts, used] = sentences(rest, !s.busy);
        spoken += used;
        parts.forEach(p => say(p, who));
        return;
      }
      const end = rest.indexOf("\u0002", at);
      if (end < 0) {  // the heading is still being written: read what is before it
        const [parts] = sentences(rest.slice(0, at), true);
        spoken += at;
        parts.forEach(p => say(p, who));
        return;
      }
      sentences(rest.slice(0, at), true)[0].forEach(p => say(p, who));
      const name = rest.slice(at + 1, end);
      if (name[0] === "\u0003") who = name.slice(1) || main;  // a side line, or back to the one speaking
      else main = who = name;
      spoken += end + 1;
    }
  }
  // a voice for each model of a talk: the chosen one first, then one style of each other VOICEVOX character
  let who = null, main = null;
  const voices = (() => { try { return JSON.parse(localStorage.getItem("gpue-voice-who") || "{}") || {}; } catch (e) { return {}; } })();
  function keepVoices() { try { localStorage.setItem("gpue-voice-who", JSON.stringify(voices)); } catch (e) {} drawWho(); tellChat(); }
  // the VOICEVOX voice of each model, by name, so a 雑談 lets each one call itself as its character does
  // (2026-12-18: 「ボイスロイドの音声に合わせた一人称」); {} when nothing is read aloud in VOICEVOX voices
  function named() {
    if (!state || !state.settings.speak || browserVoice || !speakers.length) return {};
    const out = {};
    for (const [name, id] of Object.entries(voices)) {
      const v = speakers.find(s => s.id === id);
      if (v) out[name] = v.name;
    }
    return out;
  }
  function tellChat() {  // a 雑談 that is running takes a new or changed voice from its next line (409 when none runs)
    const v = named();
    if (!Object.keys(v).length) return;
    fetch("/gpuensemble/chat/say", {method: "POST", headers: {"Content-Type": "application/json"},
                                    body: JSON.stringify({voices: v})}).catch(() => {});
  }
  function voiceOf(name) {
    if (!name) return null;
    if (!(name in voices)) {
      const mine = state ? state.settings.speaker : 2;
      const base = n => (n || "").replace(/（.*$/, "");
      const chosen = speakers.find(v => v.id === mine);
      const used = new Set(Object.values(voices).map(id => base((speakers.find(v => v.id === id) || {}).name)));
      if (!Object.keys(voices).length) voices[name] = mine;
      else {
        const next = speakers.find(v => !used.has(base(v.name)) && (!chosen || base(v.name) !== base(chosen.name)) || false);
        voices[name] = next ? next.id : mine;
      }
      keepVoices();
    }
    return voices[name];
  }
  function say(text, name) {
    const speaker = voiceOf(name);
    const item = {text, wav: browserVoice ? null : call("/speak", "POST", speaker === null ? {text} : {text, speaker}).catch(e => e)};
    queue.push(item);
    if (!playing) play();
  }
  function browserSay(text) {
    return new Promise(done => {
      if (!window.speechSynthesis) return done();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = JA ? "ja-JP" : (navigator.language || "en-US");
      u.rate = (state && state.settings.speed) || 1.1;
      u.onend = u.onerror = () => done();
      speechSynthesis.speak(u);
    });
  }
  async function play() {
    playing = true;
    while (queue.length) {
      const item = queue.shift();
      const wav = item.wav ? await item.wav : null;
      if (wav instanceof Blob) {
        await new Promise(done => {
          audio = new Audio(URL.createObjectURL(wav));
          audio.onended = audio.onerror = () => { URL.revokeObjectURL(audio.src); done(); };
          audio.play().catch(done);
        });
        audio = null;
      } else {
        if (wav && wav.status === 503) browserVoice = true;  // no VOICEVOX here: the browser reads from now on
        await browserSay(item.text);
      }
    }
    playing = false;
  }
  function hush() {
    queue = [];
    if (audio) { audio.pause(); audio.onended && audio.onended(); }
    if (window.speechSynthesis) speechSynthesis.cancel();
  }

  // ---- hearing -----------------------------------------------------------------------------------------
  // a message that came from the microphone is marked, and the model is asked to answer it as one speaks:
  // short, no lists (the note goes with every marked message, so earlier turns stay the same for the cache)
  const NOTE = JA ? "\n\n（音声での会話です。声に出して話すように、1〜3 文で短く答えてください。箇条書き・見出し・表・記号は使わず、ときどき聞き返して会話を続けてください。）"
                  : "\n\n(Spoken conversation: answer as you would say it aloud, in 1 to 3 short sentences, without lists, headings, tables or symbols, and now and then ask back to keep the talk going.)";
  let fromMic = false;
  function heard() { const was = fromMic; fromMic = false; return was ? {voice: true} : {}; }
  function said(m) { return (m.content || "") + (m.voice && m.role === "user" ? NOTE : ""); }
  let recording = null, waiting = -1;  // waiting: the answers counted when a heard message was sent
  function wav16k(chunks, rate) {
    const total = chunks.reduce((n, c) => n + c.length, 0);
    const step = rate / 16000, n = Math.floor(total / step);
    const all = new Float32Array(total);
    let o = 0;
    for (const c of chunks) { all.set(c, o); o += c.length; }
    const out = new DataView(new ArrayBuffer(44 + n * 2));
    const str = (at, s) => { for (let i = 0; i < s.length; i++) out.setUint8(at + i, s.charCodeAt(i)); };
    str(0, "RIFF"); out.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
    out.setUint32(16, 16, true); out.setUint16(20, 1, true); out.setUint16(22, 1, true);
    out.setUint32(24, 16000, true); out.setUint32(28, 32000, true); out.setUint16(32, 2, true); out.setUint16(34, 16, true);
    str(36, "data"); out.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) {
      const from = Math.floor(i * step), to = Math.min(total, Math.floor((i + 1) * step));
      let sum = 0;
      for (let j = from; j < to; j++) sum += all[j];
      const v = Math.max(-1, Math.min(1, sum / Math.max(1, to - from)));
      out.setInt16(44 + i * 2, v < 0 ? v * 0x8000 : v * 0x7FFF, true);
    }
    return new Blob([out.buffer], {type: "audio/wav"});
  }
  async function listen() {
    if (recording) { recording.finish(); return; }
    if (!state || !state.installed) { open(); return; }
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) { hint(T.notLocal); return; }
    hush();
    let stream;
    try { stream = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, channelCount: 1}}); }
    catch (e) { hint(T.noMic + (e.message || e)); return; }
    const ctx = new AudioContext();
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(4096, 1, 1);
    const chunks = [];
    let floor = 0, frames = 0, spoke = false, quiet = 0, ended = false;
    const step = 4096 / ctx.sampleRate;
    const rec = recording = {};
    mic.classList.add("on");
    hint(T.listening);
    rec.finish = async cancel => {
      if (ended) return;
      ended = true;
      node.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop()); ctx.close();
      recording = null;
      mic.classList.remove("on");
      if (cancel || !spoke) { hint(cancel ? "" : T.nothing); return; }
      hint(T.hearing);
      try {
        const r = await call("/listen", "POST", null, wav16k(chunks, ctx.sampleRate));
        if (!r.text) { hint(T.nothing); return; }
        hint(r.cpu ? T.cpuNote.trim() : "");
        const input = document.getElementById("input");
        input.value = (input.value ? input.value + " " : "") + r.text;
        if (hooks && !hooks.state().busy) {
          waiting = document.querySelectorAll("#log .msg.bot").length;
          fromMic = true;
          document.getElementById("form").requestSubmit();
        }
      } catch (e) { hint(String(e.message || e)); }
    };
    node.onaudioprocess = e => {
      const data = new Float32Array(e.inputBuffer.getChannelData(0));
      let sum = 0;
      for (let i = 0; i < data.length; i += 4) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / (data.length / 4));
      frames++;
      if (frames <= 4) { floor = Math.max(floor, rms); chunks.push(data); return; }
      chunks.push(data);
      const loud = rms > Math.max(0.012, floor * 2.5);
      if (loud) { spoke = true; quiet = 0; mic.classList.add("heard"); }
      else quiet += step;
      if (!spoke && chunks.length > 12) chunks.shift();  // keep ~1 s before the first word
      if ((spoke && quiet > 1.0) || (!spoke && frames * step > 12) || frames * step > 45) { mic.classList.remove("heard"); rec.finish(); }
    };
    src.connect(node);
    node.connect(ctx.destination);
  }

  // ---- the panel ---------------------------------------------------------------------------------------
  function draw() {
    if (!panel || !state) return;
    const s = state.settings;
    btn.classList.toggle("on", !!s.speak);
    panel.querySelector("[name=speak]").checked = !!s.speak;
    panel.querySelector("[name=talk]").checked = talk;
    panel.querySelector("[name=speed]").value = s.speed;
    panel.querySelector("[name=device]").value = s.device;
    const sel = panel.querySelector("[name=speaker]");
    sel.innerHTML = speakers.map(v => `<option value="${v.id}">${v.name.replace(/[&<>"]/g, "")}</option>`).join("");
    sel.value = String(s.speaker);
    sel.disabled = !speakers.length;
    const named = speakers.find(v => v.id === s.speaker);
    panel.querySelector(".credit").textContent = named ? T.credit(named.name.replace(/（.*$/, "")) : "";
    panel.querySelector(".novv").hidden = !!speakers.length;
    const st = state.setup || {};
    const box = panel.querySelector(".setup");
    box.hidden = !!state.installed && !st.running;
    panel.querySelector("[name=install]").disabled = !!st.running;
    panel.querySelector(".progress").textContent = st.error ? st.error
      : st.running ? `${T.installing}: ${st.step || ""} ${st.total ? Math.round(st.done / st.total * 100) + " %" : Math.round((st.done || 0) / 1048576) + " MB"}`
      : state.installed ? T.ready : "";
  }
  // the voice of each model heard in 討論・雑談・企画会議, to change by hand
  function drawWho() {
    if (!panel) return;
    const box = panel.querySelector(".voicewho");
    const names = Object.keys(voices);
    box.hidden = !names.length || !speakers.length;
    box.querySelector(".list").innerHTML = "";
    for (const name of names) {
      const row = document.createElement("label");
      row.textContent = name;
      const sel = document.createElement("select");
      sel.innerHTML = speakers.map(v => `<option value="${v.id}">${v.name.replace(/[&<>"]/g, "")}</option>`).join("");
      sel.value = String(voices[name]);
      sel.onchange = () => { voices[name] = Number(sel.value); keepVoices(); };
      box.querySelector(".list").append(row, sel);
    }
  }
  async function refresh(withSpeakers) {
    try {
      state = await call("");
      if (withSpeakers) speakers = (await call("/speakers")).speakers || [];
      browserVoice = !state.voicevox;
      draw();
      drawWho();
      if (state.setup && state.setup.running) setTimeout(() => refresh(false), 1000);
    } catch (e) { if (panel) panel.querySelector(".progress").textContent = String(e.message || e); }
  }
  async function save(change) {
    try { state = await call("", "PUT", change); draw(); } catch (e) { panel.querySelector(".progress").textContent = String(e.message || e); }
  }
  function open() { panel.hidden = false; refresh(true); }
  function init(h) {
    hooks = h;
    const form = document.getElementById("form"), send = document.getElementById("send");
    const head = document.querySelector("header .headrow") || document.querySelector("header");
    if (!form || !send || !head) return;
    mic = document.createElement("button");
    mic.type = "button"; mic.id = "mic"; mic.className = "ghost"; mic.textContent = "🎤"; mic.title = T.mic; mic.hidden = true;
    form.insertBefore(mic, send);
    mic.onclick = () => listen();
    btn = document.createElement("button");
    btn.type = "button"; btn.className = "ghost voicebtn"; btn.textContent = "🔊"; btn.title = T.title; btn.hidden = true;  // one sign: the header is already full at 800 px
    const before = document.getElementById("clear");
    head.insertBefore(btn, before && before.parentNode === head ? before : null);
    panel = document.createElement("div");
    panel.id = "voicePanel"; panel.hidden = true;
    panel.innerHTML = `<b>${T.title}</b>`
      + `<label><input type="checkbox" name="speak">${T.speak}</label>`
      + `<label><input type="checkbox" name="talk">${T.talk}</label>`
      + `<label>${T.voice}</label><select name="speaker"></select><div class="credit"></div><div class="note novv">${T.noVoicevox}</div>`
      + `<div class="voicewho" hidden><label>${T.who}</label><div class="list"></div></div>`
      + `<label>${T.speed}</label><input type="number" name="speed" min="0.5" max="2" step="0.1">`
      + `<label>${T.device}</label><select name="device"><option value="gpu">${T.gpu}</option><option value="cpu">${T.cpu}</option></select>`
      + `<div class="setup"><label>${T.setup}</label><div class="note">${T.setupNote}</div>`
      + `<div class="row"><button type="button" name="install">${T.install}</button></div></div>`
      + `<div class="note progress"></div>`
      + `<div class="row"><button type="button" class="ghost" name="close">${T.close}</button></div>`;
    document.body.appendChild(panel);
    btn.onclick = () => { if (panel.hidden) open(); else panel.hidden = true; };
    panel.querySelector("[name=close]").onclick = () => { panel.hidden = true; };
    panel.querySelector("[name=speak]").onchange = e => { save({speak: e.target.checked}); if (!e.target.checked) hush(); };
    panel.querySelector("[name=talk]").onchange = e => {
      talk = e.target.checked;
      localStorage.setItem("gpue-voice-talk", talk ? "1" : "0");
      if (talk && !state.settings.speak) save({speak: true});  // conversation mode reads the answers
    };
    panel.querySelector("[name=speaker]").onchange = e => save({speaker: Number(e.target.value)});
    panel.querySelector("[name=speed]").onchange = e => save({speed: Number(e.target.value)});
    panel.querySelector("[name=device]").onchange = e => save({device: e.target.value});
    panel.querySelector("[name=install]").onclick = async () => {
      try { await call("/setup", "POST", {}); } catch (e) { panel.querySelector(".progress").textContent = String(e.message || e); }
      refresh(false);
    };
    call("/speakers").then(r => { speakers = r.speakers || []; }).catch(() => {});
    call("").then(s => {
      state = s; usable = true; browserVoice = !s.voicevox; mic.hidden = false; btn.hidden = false; draw();
      setInterval(tick, 300);
    }).catch(() => {});
  }
  return {init, heard, said, named};
})();
"""


def into(page: str) -> str:
    """``page`` (one of the chat pages) with the voice part: its style and its script before the page's own."""
    page = page.replace("</style>", STYLE + "</style>", 1)
    page = page.replace("<script>\n", "<script>\n" + SCRIPT + "\n", 1)
    return page
