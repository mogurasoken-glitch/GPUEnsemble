"""Pictures for conductor mode: an image member runs stable-diffusion.cpp's ``sd-server`` on a card.

stable-diffusion.cpp (github.com/leejet/stable-diffusion.cpp) is the image and video counterpart of
llama.cpp: plain C++ on ggml, GGUF weights, CUDA / Vulkan / CPU builds. Its ``sd-server`` keeps a
model loaded and takes jobs over HTTP (``POST /sdcpp/v1/img_gen``, then ``GET /sdcpp/v1/jobs/{id}``
until the job is done), which reports progress step by step.

This module knows

* ``IMAGE_MODELS``: the picture models GPUEnsemble offers, with the files each one needs (a
  diffusion model, a text encoder, a VAE) and where they are on Hugging Face;
* how to install ``sd-server`` for this PC (``setup``: the newest release, CUDA when the driver
  runs the CUDA 12.8 build, otherwise Vulkan, or the CPU build);
* the command that starts it on one card (``command``), and
* a small client (``generate``) that sends a prompt and returns the PNG.

Video models run on the same server (``POST /sdcpp/v1/vid_gen``, followed the same way): a video
member is an sd-server with a video model on a card of its own. ``VIDEO_MODELS`` is the list to
choose from; ``make_video`` asks for one clip and returns it as WebM (or animated WebP, or AVI,
whatever the server can write; the release builds write WebM).
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Callable

from . import hub

REPO = "leejet/stable-diffusion.cpp"
API = "https://api.github.com"
# The CUDA build of stable-diffusion.cpp is made with CUDA 12.8, which needs this driver or newer
# (CUDA 12.8 release notes). The E5's driver 560.94 is older: it gets the Vulkan build.
CUDA_MIN_DRIVER = {"win32": (570, 65), "linux": (570, 26)}

# The picture models offered, best first. Sizes are approximate (for the download message and to
# see whether a card can hold the model); ``files`` say where each part comes from:
#   {"repo": ..., "quant": "Q4_K"}  a GGUF file of that quantization (hub.select_gguf)
#   {"repo": ..., "file": "path"}   one exact file
IMAGE_MODELS: list[dict] = [
    {
        "id": "z-image-turbo",
        "name": "Z-Image-Turbo",
        "license": "Apache-2.0",
        "vram_gib": 10.0,  # measured on an RTX 4090 at 1024x1024: ~9.7 GiB peak on the first picture, ~7.7 after
        "steps": 8,
        "cfg": 1.0,
        "size": (1024, 1024),
        "note": "fast (8 steps), photos and illustrations, writes Japanese and English text in pictures",
        "files": {
            "diffusion_model": {"repo": "leejet/Z-Image-Turbo-GGUF", "quant": "Q4_K", "gib": 3.6},
            "llm": {"repo": "unsloth/Qwen3-4B-Instruct-2507-GGUF", "quant": "Q4_K_M", "gib": 2.3},
            "vae": {"repo": "Comfy-Org/z_image_turbo", "file": "split_files/vae/ae.safetensors", "gib": 0.3},
        },
    },
]

# The video models offered, best fit for one consumer card first. ``frames`` at ``fps`` make the clip;
# ``size`` is the landscape shape (portrait swaps it). Where the weights go (card, RAM, disk) is left to
# sd-server's --auto-fit, by the memory free at the time: forcing them all into RAM with --offload-to-cpu
# ran a 32 GB PC out of RAM with LTX-2.3 (RTX 4090, 2026-11-28), auto-fit made the clip. ``available: False``
# lists a model people ask about that cannot run here yet, with the reason. File names are from
# stable-diffusion.cpp's docs and recipes and were checked on Hugging Face; each model below made a clip
# on an RTX 4090 (2026-11-27/28).
VIDEO_MODELS: list[dict] = [
    {
        "id": "wan2.2-ti2v-5b",
        "kind": "video",
        "name": "Wan 2.2 TI2V 5B",
        "license": "Apache-2.0",
        "vram_gib": 12.0,  # measured on an RTX 4090: 11.2 GiB peak for 49 frames at 1280x704 (VAE decode)
        "steps": 20,
        "cfg": 5.0,
        "flow_shift": 5.0,
        "size": (1280, 704),
        "frames": 49,  # about 2 s
        "fps": 24,
        "frame_step": 4,  # frames = 4n + 1
        "note": "small and open (Apache-2.0): 720p clips of about 2 s from a description",
        "files": {
            "diffusion_model": {"repo": "QuantStack/Wan2.2-TI2V-5B-GGUF", "quant": "Q4_K_M", "gib": 3.4},
            "t5xxl": {"repo": "city96/umt5-xxl-encoder-gguf", "quant": "Q4_K_M", "gib": 3.6},
            "vae": {"repo": "Comfy-Org/Wan_2.2_ComfyUI_Repackaged", "file": "split_files/vae/wan2.2_vae.safetensors",
                    "gib": 1.3},
        },
    },
    {
        "id": "ltx-2.3-distilled",
        "kind": "video",
        "name": "LTX 2.3 Distilled",
        "license": "LTX-2 Community License (free under US$10M yearly revenue)",
        "vram_gib": 22.0,  # measured on an RTX 4090: 21.4 GiB peak (auto-fit swaps Gemma out for the 22B)
        "steps": 8,
        "cfg": 1.0,
        "size": (768, 512),
        "frames": 121,  # 5 s
        "fps": 24,
        "frame_step": 8,  # frames = 8n + 1
        "note": "longer clips (5 s at 24 fps) in 8 steps; big (22B), wants a 24 GB card",
        "files": {
            "diffusion_model": {"repo": "unsloth/LTX-2.3-GGUF", "pattern": r"(?i)distilled.*q4_k_m.*\.gguf$", "gib": 13.0},
            "llm": {"repo": "unsloth/gemma-3-12b-it-GGUF", "quant": "Q4_K_M", "gib": 6.8},
            "embeddings_connectors": {"repo": "unsloth/LTX-2.3-GGUF",
                                      "pattern": r"(?i)^text_encoders/.*distilled.*\.safetensors$", "gib": 2.0},
            "vae": {"repo": "unsloth/LTX-2.3-GGUF", "pattern": r"(?i)^vae/.*distilled.*video.*\.safetensors$", "gib": 1.5},
        },
    },
    {
        "id": "minimax-h3-flash",
        "kind": "video",
        "name": "MiniMax H3 Flash (HyperFlow, 4B text encoder)",
        "license": "MiniMax open weights licence (not for the EU, UK, KR or US)",
        # measured on an RTX 4090 (2026-11-28): 17.8 GiB peak over the idle card, 39 frames at 864x480 with
        # sound in 23 s; the 14B 6-step HyperFlow transformer and the 4B P-H3-Image text encoder in place
        # of MiniMax's own Qwen3-VL-32B (smaller, so maybe a little worse at following the description)
        "vram_gib": 18.0,
        "steps": 6,
        "cfg": 1.0,
        "sample_method": "euler",
        # sd-server's "hyperflow-h3-flash-6" schedule, sent with each request
        "sigmas": [1.0, 0.982655942440033, 0.9146425724029541, 0.6747556924819946, 0.38522374629974365,
                   0.15905533730983734, 0.0],
        "size": (864, 480),
        "frames": 39,  # about 1.6 s
        "fps": 24,  # the model's own; fixed
        "frame_step": 17,  # frames = 17n + 5
        "frame_offset": 5,
        "note": "video with sound in 6 steps (MiniMax H3, distilled); fast, about 18 GB of VRAM",
        "files": {
            "diffusion_model": {"repo": "VideoRebirthAI/hyperflow-h3-flash",
                                "file": "fl2va_gguf/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf", "gib": 8.4},
            "llm": {"repo": "PrunaAI/P-H3-Image-Comfy",
                    "file": "text_encoders/p-h3-image_text_encoder_int8_convrot.safetensors", "gib": 4.8},
            "vae": {"repo": "Comfy-Org/MiniMax-H3", "file": "vae/minimax_h3_video_vae_fp16.safetensors", "gib": 4.9},
            "audio_vae": {"repo": "Comfy-Org/MiniMax-H3", "file": "vae/minimax_h3_audio_vae_fp32.safetensors",
                          "gib": 0.6},
        },
    },
    {
        "id": "minimax-h3",
        "kind": "video",
        "engine": "comfyui",  # run by ComfyUI (comfyvideo.py), not sd-server
        "name": "MiniMax H3 (Hailuo 3, pi-H3 2 steps, X2 VAE)",
        "license": "MiniMax open weights licence (not for the EU, UK, KR or US)",
        # ComfyUI's Dynamic VRAM streams the weights through the card: 12 GB cards run it (RTX 4070: peak
        # 11.6-11.8 GB, the recipe's author); on an RTX 4090 it takes what is free (2026-11-29)
        "vram_gib": 12.0,
        "size": (960, 544),  # what the model makes; the X2 VAE decodes it at twice the size (1920x1088)
        "frames": 124,  # 5 s
        "max_frames": 124,  # longer clips lose their sound quality (the recipe's tests: 14 s was bad)
        "fps": 24,
        "frame_step": 17,  # frames = 17n + 5
        "frame_offset": 5,
        "note": ("video with sound from MiniMax H3 itself (its 32B text encoder): 5 s at 1920x1088 in about "
                 "15-80 s on an RTX 4090; RTX 30/40/50 cards on Windows; sets up its own ComfyUI (~8 GiB)"),
        "files": {
            "diffusion_model": {"repo": "Comfy-Org/MiniMax-H3",
                                "file": "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                                "gib": 19.5},
            "text_encoder": {"repo": "Comfy-Org/MiniMax-H3",
                             "file": "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "gib": 14.6},
            "vae": {"repo": "Comfy-Org/MiniMax-H3", "file": "vae/minimax_h3_video_vae_int8_convrot.safetensors",
                    "gib": 2.6},
            "audio_vae": {"repo": "Comfy-Org/MiniMax-H3", "file": "vae/minimax_h3_audio_vae_fp32.safetensors",
                          "gib": 0.6},
            "adapter": {"repo": "Lakonik/pi-H3", "file": "pi_h3_2step_adapter/diffusion_pytorch_model.safetensors",
                        "gib": 0.5},
            "x2_vae": {"repo": "speach1sdef178/MiniMax-H3-X2-Detail-VAE",
                       "file": "MiniMax-H3-X2-Detail-v1.safetensors", "gib": 4.9},
        },
    },
]

MEDIA_MODELS = IMAGE_MODELS + VIDEO_MODELS

# Which sd-server option takes each part.
OPTION = {"diffusion_model": "--diffusion-model", "llm": "--llm", "vae": "--vae", "model": "--model",
          "clip_l": "--clip_l", "t5xxl": "--t5xxl", "embeddings_connectors": "--embeddings-connectors",
          "audio_vae": "--audio-vae"}


def kind_of(model: dict) -> str:
    return model.get("kind", "image")


def engine_of(model: dict) -> str:
    """What runs the model: "sd-server" (stable-diffusion.cpp) or "comfyui" (comfyvideo.py)."""
    return model.get("engine", "sd-server")


def health(model_id: str) -> str:
    """The address that answers once the member's server is up."""
    from . import comfyvideo

    model = next((m for m in MEDIA_MODELS if m["id"] == model_id.lower()), {})
    return comfyvideo.HEALTH if engine_of(model) == comfyvideo.ENGINE else HEALTH


def find_model(model_id: str, kind: str | None = None) -> dict:
    """A model of the picture or video list by its id (``kind`` "image" or "video" narrows it)."""
    pool = [m for m in MEDIA_MODELS if kind is None or kind_of(m) == kind]
    for m in pool:
        if m["id"] == model_id.lower():
            if m.get("available") is False:
                raise LookupError(f"{m['name']} cannot run here yet: {m['reason']}")
            return m
    what = {"image": "picture", "video": "video"}.get(kind or "", "picture or video")
    raise LookupError(f"no {what} model {model_id!r}; the list has: "
                      + ", ".join(m["id"] for m in pool if m.get("available") is not False))


def download_gib(model: dict) -> float:
    return sum(float(f.get("gib") or 0) for f in model["files"].values())


# ---------------------------------------------------------------- the model's files


def _folder(part: dict, base: str | None) -> str:
    return os.path.join(base or hub.models_dir(), part["repo"].replace("/", "__"))


def _pick(files: list[hub.RemoteFile], part: dict) -> hub.RemoteFile:
    if "file" in part:
        for f in files:
            if f.path == part["file"]:
                return f
        raise LookupError(f"{part['repo']}: no file {part['file']}")
    if "pattern" in part:
        found = [f for f in files if re.search(part["pattern"], f.path)]
        if not found:
            raise LookupError(f"{part['repo']}: no file matches {part['pattern']}")
        return min(found, key=lambda f: (f.path.count("/"), len(f.path), f.path))
    found = hub.select_gguf(files, part["quant"])
    if len(found) != 1:
        raise LookupError(f"{part['repo']}: {part['quant']} is split into {len(found)} files")
    return found[0]


def find_files(model: dict, base: str | None = None) -> dict[str, str] | None:
    """The model's parts on this PC ({slot: path}), or None when one of them is missing."""
    out = {}
    for slot, part in model["files"].items():
        folder = _folder(part, base)
        if not os.path.isdir(folder):
            return None
        try:
            f = _pick(hub._local_files(folder), part)
        except LookupError:
            return None
        out[slot] = os.path.join(folder, *f.path.split("/"))
    return out


def pull(model: dict, base: str | None = None, token: str | None = None,
         opener: Callable = urllib.request.urlopen, say: Callable[[str], None] = hub._say) -> dict[str, str]:
    """Download what is missing of a picture model; {slot: path}."""
    have = find_files(model, base)
    if have:
        say(f"{model['name']}: already downloaded")
        return have
    token = token or os.environ.get("HF_TOKEN") or None
    plan = []
    for slot, part in model["files"].items():
        f = _pick(hub.list_repo(part["repo"], token, opener), part)
        plan.append((slot, part, f, os.path.join(_folder(part, base), *f.path.split("/"))))
    missing = sum(f.size - hub._have(dest) for _, _, f, dest in plan)
    first = _folder(plan[0][1], base)
    os.makedirs(first, exist_ok=True)
    free = shutil.disk_usage(first).free
    if missing > free:
        raise OSError(f"{model['name']} needs {missing / 1024**3:.1f} GiB more but {first} has "
                      f"{free / 1024**3:.1f} GiB free")
    say(f"{model['name']}: {len(plan)} files, {sum(f.size for _, _, f, _ in plan) / 1024**3:.1f} GiB")
    out = {}
    for slot, part, f, dest in plan:
        url = f"{hub.HF}/{part['repo']}/resolve/main/{urllib.parse.quote(f.path)}"
        out[slot] = hub.download(url, dest, f.size, f.sha256, token, opener, say=say)
    return out


# ---------------------------------------------------------------- installing sd-server


@dataclass
class Install:
    tag: str
    backend: str
    folder: str
    devices: list[str] = field(default_factory=list)  # "name<TAB>description" from --list-devices

    @property
    def server(self) -> str:
        return os.path.join(self.folder, "sd-server.exe" if sys.platform == "win32" else "sd-server")


def sd_root() -> str:
    return os.path.join(hub.home_dir(), "bin", "sd.cpp")


def choose_backend(platform: str, driver: tuple[int, ...] | None, others: list[str] | None = None) -> tuple[str, str]:
    """(backend, reason): CUDA when the NVIDIA driver runs the CUDA 12.8 build (Windows), otherwise
    Vulkan (any maker's card), or the CPU build without a GPU."""
    if others:
        return "vulkan", f"{', '.join(others)} found; the Vulkan build runs every maker's cards"
    if driver is None:
        return "cpu", "no NVIDIA GPU found"
    shown = ".".join(str(x) for x in driver)
    need = CUDA_MIN_DRIVER.get(platform)
    if platform == "win32" and need and driver >= need:
        return "cuda", f"NVIDIA driver {shown} runs the CUDA 12.8 build"
    if platform == "win32":
        return "vulkan", f"NVIDIA driver {shown} is older than {need[0]}.{need[1]}, which the CUDA 12.8 build needs"
    return "vulkan", "the Linux release of stable-diffusion.cpp has no CUDA build"


def asset_patterns(platform: str, backend: str) -> list[str]:
    if platform == "win32":
        if backend == "cuda":
            return [r"sd-.+-bin-win-cuda12-x64\.zip", r"cudart-sd-bin-win-cu12-x64\.zip"]
        return [rf"sd-.+-bin-win-{backend}-x64\.zip"]
    if platform == "linux":
        return [r"sd-.+-bin-Linux-Ubuntu-[\d.]+-x86_64-vulkan\.zip" if backend == "vulkan"
                else r"sd-.+-bin-Linux-Ubuntu-[\d.]+-x86_64\.zip"]
    raise LookupError(f"stable-diffusion.cpp publishes no build for {platform}")


def latest_release(opener: Callable = urllib.request.urlopen) -> tuple[str, list]:
    from .llamabin import Asset

    req = hub._request(f"{API}/repos/{REPO}/releases/latest", os.environ.get("GITHUB_TOKEN") or None,
                       headers={"Accept": "application/vnd.github+json"})
    try:
        with opener(req, timeout=60) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        if e.code in (403, 429):
            raise OSError("GitHub refused the request (hourly limit for anonymous use); "
                          "wait an hour or set GITHUB_TOKEN") from e
        raise
    assets = []
    for a in data.get("assets", []):
        digest = a.get("digest") or ""
        assets.append(Asset(a["name"], a["browser_download_url"], int(a.get("size", 0)),
                            digest[len("sha256:"):] if digest.startswith("sha256:") else None))
    return data["tag_name"], assets


def list_devices(server: str, run: Callable = subprocess.run) -> tuple[int, list[str], str]:
    """``sd-server --list-devices``: (exit code, ["name<TAB>description", ...], output)."""
    try:
        out = run([server, "--list-devices"], capture_output=True, text=True, encoding="utf-8",
                  errors="replace", timeout=300)
    except subprocess.TimeoutExpired:
        return -1, [], "sd-server --list-devices did not finish in 5 minutes"
    text = (out.stdout or "") + (out.stderr or "")
    devices = [line.strip() for line in (out.stdout or "").splitlines() if "\t" in line]
    return out.returncode, devices, text


def installed(root: str | None = None) -> Install | None:
    try:
        with open(os.path.join(root or sd_root(), "installed.json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    inst = Install(data["tag"], data["backend"], data["folder"], data.get("devices", []))
    return inst if os.path.exists(inst.server) else None


def setup(backend: str = "auto", root: str | None = None, opener: Callable = urllib.request.urlopen,
          run: Callable = subprocess.run, platform: str | None = None,
          log: Callable[[str], None] | None = None) -> Install:
    """Download, unpack and check the newest sd-server; reuses an install of the same release."""
    from .llamabin import _extract, _platform, add_local_runtime, nvidia_driver

    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    platform = platform or _platform()
    root = root or sd_root()
    if backend == "auto":
        from .devices import other_cards

        others = [a.name for a in other_cards()] if platform == _platform() and run is subprocess.run else []
        backend, why = choose_backend(platform, nvidia_driver(run), others)
        log(f"stable-diffusion.cpp backend: {backend} ({why})")
    previous = installed(root)
    tag, assets = latest_release(opener)
    if previous and (previous.tag, previous.backend) == (tag, backend):
        return previous
    chosen = []
    for pattern in asset_patterns(platform, backend):
        match = [a for a in assets if re.fullmatch(pattern, a.name)]
        if not match:
            raise LookupError(f"stable-diffusion.cpp release {tag} has no file matching {pattern}")
        chosen.append(match[0])
    folder = os.path.join(root, f"{tag}-{backend}")
    downloads = os.path.join(root, "downloads")
    staging = folder + ".new"
    shutil.rmtree(staging, ignore_errors=True)
    os.makedirs(staging)
    for a in chosen:
        log(f"downloading {a.name} ({a.size / 1e6:.0f} MB)")
        _extract(hub.download(a.url, os.path.join(downloads, a.name), a.size, a.sha256, opener=opener), staging)
    exe_dir = None
    for d, _, names in os.walk(staging):
        if "sd-server.exe" in names or "sd-server" in names:
            exe_dir = d
            break
    if exe_dir is None:
        raise OSError(f"no sd-server in {', '.join(a.name for a in chosen)}")
    if exe_dir != staging:  # the CUDA runtime DLLs sit at the top of their archive
        for n in os.listdir(staging):
            if n.lower().endswith(".dll") and not os.path.exists(os.path.join(exe_dir, n)):
                shutil.move(os.path.join(staging, n), exe_dir)
    if platform != "win32":
        for n in os.listdir(exe_dir):
            p = os.path.join(exe_dir, n)
            if os.path.isfile(p) and n.startswith("sd-") and "." not in n:
                os.chmod(p, 0o755)
    shutil.rmtree(folder, ignore_errors=True)
    os.replace(staging, folder)
    inst = Install(tag, backend, os.path.normpath(os.path.join(folder, os.path.relpath(exe_dir, staging))))
    code, devices, text = list_devices(inst.server, run)
    if code != 0 and platform == "win32":
        source = add_local_runtime(inst.folder)  # the same old Visual C++ runtime problem as llama.cpp
        if source:
            log(f"copied a newer Visual C++ runtime from {source} next to sd-server")
            code, devices, text = list_devices(inst.server, run)
    if code != 0:
        raise OSError(f"sd-server does not start (exit code {code}):\n{text.strip()[-2000:]}")
    inst.devices = devices
    with open(os.path.join(root, "installed.json"), "w", encoding="utf-8") as f:
        json.dump({"tag": inst.tag, "backend": inst.backend, "folder": inst.folder, "devices": devices}, f, indent=2)
    for a in chosen:
        with contextlib.suppress(OSError):
            os.remove(os.path.join(downloads, a.name))
    return inst


def device_for(card_name: str, ordinal: int, devices: list[str]) -> str:
    """sd-server's name for a card ("cuda0", "vulkan1"): the ``ordinal``-th device whose description
    names the card. Its CUDA or Vulkan numbering need not match llama.cpp's."""
    want = re.sub(r"^(nvidia|amd|intel)\s+(geforce\s+)?", "", card_name.lower()).strip()
    found = []
    for line in devices:
        name, _, desc = line.partition("\t")
        if want and want in desc.lower() and not name.lower().startswith("cpu"):
            found.append(name.strip())
    if ordinal < len(found):
        return found[ordinal]
    raise LookupError(f"sd-server does not list the card {card_name!r}: " + "; ".join(devices or ["no devices"]))


# ---------------------------------------------------------------- running it


def command(server: str, files: dict[str, str], port: int, device: str | None) -> list[str]:
    """The sd-server command for one card (``device``, e.g. "cuda1"; None: the server's own choice)."""
    args = [server, "--listen-ip", "127.0.0.1", "--listen-port", str(port)]
    for slot, path in files.items():
        args += [OPTION[slot], path]
    if device:
        args += ["--backend", device]
    return args


HEALTH = "/sdcpp/v1/models/status"  # answers once the server is up (it has no /health)


@dataclass
class Picture:
    png: bytes
    seconds: float
    width: int
    height: int


def _json(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


SIZES = {"square": (1024, 1024), "landscape": (1216, 832), "portrait": (832, 1216)}


def _follow(base: str, job: dict, what: str, progress: Callable[[str], None], timeout: float,
            fetch: Callable, sleep: Callable[[float], None]) -> tuple[dict, float]:
    """Follow a native job until it is done: its last state and the seconds it took."""
    poll = base + (job.get("poll_url") or f"/sdcpp/v1/jobs/{job['id']}")
    started = time.time()
    while True:
        state = fetch(poll, None)
        status = state.get("status")
        if status == "completed":
            seconds = ((state.get("completed") or 0) - (state.get("started") or 0)) / 1000 or time.time() - started
            return state, round(seconds, 1)
        if status in ("failed", "cancelled"):
            err = state.get("error") or {}
            raise OSError(f"the {what} job {status}: {err.get('message') or err.get('code') or '?'}")
        p = state.get("progress") or {}
        if p.get("stage") == "sampling" and p.get("total"):
            progress(f"{p.get('completed') or 0}/{p['total']}")
        elif p.get("stage"):
            progress(str(p["stage"]))
        if time.time() - started > timeout:
            with contextlib.suppress(OSError, ValueError):
                fetch(f"{base}/sdcpp/v1/jobs/{job['id']}/cancel", {})
            raise OSError(f"the {what} took longer than {timeout:.0f} s")
        sleep(0.5)


def generate(port: int, prompt: str, model: dict, size: str = "square",
             progress: Callable[[str], None] = lambda s: None, timeout: float = 900.0,
             fetch: Callable = _json, sleep: Callable[[float], None] = time.sleep) -> Picture:
    """One picture from the sd-server on ``port``: submit the job, follow it, return the PNG."""
    width, height = SIZES.get(size, model.get("size") or SIZES["square"])
    body = {"prompt": prompt, "width": width, "height": height, "seed": -1, "batch_count": 1,
            "output_format": "png",
            "sample_params": {"sample_steps": int(model.get("steps") or 20),
                              "guidance": {"txt_cfg": float(model.get("cfg") or 1.0)}}}
    base = f"http://127.0.0.1:{port}"
    job = fetch(f"{base}/sdcpp/v1/img_gen", body)
    state, seconds = _follow(base, job, "picture", progress, timeout, fetch, sleep)
    images = (state.get("result") or {}).get("images") or []
    if not images:
        raise OSError("the picture job finished without a picture")
    return Picture(base64.b64decode(images[0]["b64_json"]), seconds, width, height)


@dataclass
class Video:
    data: bytes
    ext: str  # "webm", "webp" or "avi"
    mime: str
    seconds: float  # to make it
    width: int
    height: int
    frames: int
    fps: int


VIDEO_SHAPES = ("landscape", "portrait", "square")
VIDEO_FORMATS = ("webm", "webp", "avi")  # what sd-server writes; ComfyUI's MiniMax H3 member writes mp4  # in the order taken: a browser plays WebM; WebP shows as a picture
MIME = {"mp4": "video/mp4", "webm": "video/webm", "webp": "image/webp", "avi": "video/x-msvideo", "png": "image/png"}


def video_shape(model: dict, shape: str) -> tuple[int, int]:
    width, height = model["size"]
    if shape == "portrait":
        return height, width
    if shape == "square":
        side = (min(width, height) + max(width, height)) // 2 // 32 * 32
        return side, side
    return width, height


def video_frames(model: dict, seconds: float | None) -> int:
    """Frames for a clip of about ``seconds`` (the model's own length when None), as the model counts
    them (``frame_step`` n + ``frame_offset``, 1 unless set), at most twice its own length."""
    fps = int(model.get("fps") or 24)
    step = int(model.get("frame_step") or 1)
    offset = int(model.get("frame_offset") or 1)
    own = int(model["frames"])
    if not seconds or seconds <= 0:
        return own
    want = min(int(round(seconds * fps)), int(model.get("max_frames") or own * 2))
    n = max(1, round((want - offset) / step))
    return n * step + offset


def output_format(port: int, fetch: Callable = _json) -> str:
    """The best video format this sd-server writes (its capabilities), WebM when it can."""
    try:
        caps = fetch(f"http://127.0.0.1:{port}/sdcpp/v1/capabilities", None)
        have = (caps.get("output_formats_by_mode") or {}).get("vid_gen") or []
    except (OSError, ValueError):
        have = []
    for f in VIDEO_FORMATS:
        if f in have:
            return f
    return "webm"


def make_video(port: int, prompt: str, model: dict, shape: str = "landscape", seconds: float | None = None,
               progress: Callable[[str], None] = lambda s: None, timeout: float = 3600.0,
               fetch: Callable = _json, sleep: Callable[[float], None] = time.sleep) -> Video:
    """One clip from the sd-server on ``port`` (a video model): submit, follow, return the file."""
    width, height = video_shape(model, shape)
    frames = video_frames(model, seconds)
    fmt = output_format(port, fetch)
    sample = {"sample_steps": int(model.get("steps") or 20), "guidance": {"txt_cfg": float(model.get("cfg") or 1.0)}}
    if model.get("flow_shift") is not None:
        sample["flow_shift"] = float(model["flow_shift"])
    if model.get("sample_method"):
        sample["sample_method"] = model["sample_method"]
    if model.get("sigmas"):
        sample["custom_sigmas"] = [float(x) for x in model["sigmas"]]
    body = {"prompt": prompt, "width": width, "height": height, "seed": -1, "video_frames": frames,
            "fps": int(model.get("fps") or 24), "output_format": fmt, "sample_params": sample}
    base = f"http://127.0.0.1:{port}"
    job = fetch(f"{base}/sdcpp/v1/vid_gen", body)
    state, took = _follow(base, job, "video", progress, timeout, fetch, sleep)
    result = state.get("result") or {}
    if not result.get("b64_json"):
        raise OSError("the video job finished without a video")
    ext = str(result.get("output_format") or fmt).lower()
    if ext not in VIDEO_FORMATS:
        raise OSError(f"the video came back as {ext!r}, which the chat page cannot show")
    return Video(base64.b64decode(result["b64_json"]), ext, str(result.get("mime_type") or MIME.get(ext, "")),
                 took, width, height, int(result.get("frame_count") or frames), int(result.get("fps") or body["fps"]))


def serve(argv: list[str], log, stop) -> int:
    """Run sd-server until it ends or ``stop`` (a threading.Event) is set; its output goes to ``log``
    (a llamacpp.LineLog or _Prefixed). Returns its exit code, or 130 when stopped."""
    import threading

    from .childproc import spawn
    from .llamacpp import _wait

    proc, guard = spawn(argv, None, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    threading.Thread(target=log.forward, args=(proc.stdout,), daemon=True).start()
    if not guard.active:
        log.say(f"note: if this launcher is killed, sd-server may keep running ({guard.how})")
    try:
        return _wait(proc, stop)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
