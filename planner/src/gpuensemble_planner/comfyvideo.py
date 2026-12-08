"""MiniMax H3 with its own 32B text encoder for concerto mode, run by ComfyUI on one card.

stable-diffusion.cpp cannot hold the full MiniMax H3 on a consumer card. ComfyUI can: its Dynamic
VRAM streams the INT8 transformer (21 GB) and the NVFP4 Qwen3-VL-32B text encoder (15.7 GB) through
the card as they are used. With the pi-H3 2-step adapter (Lakonik/pi-H3), Spark-H3's sparse attention
and the X2 Detail VAE, which decodes at twice the size, a 5 s clip with sound comes out at 1920x1088
(sepiablue-ai/ComfyUI-H3-piFlow-X2-Stream, measured by its author on an RTX 4070 12GB: 35.7 s). On
the RTX 4090 (2026-11-29) a 5 s clip from a description took 14-33 s, up to 78 s when the 32 GB of RAM
had to read the weights again, and 52 s the first time.

Nothing of it is bundled: ``setup`` builds a ComfyUI of its own under GPUEnsemble's home on the
first use, at fixed versions (uv, Python 3.13, PyTorch 2.14 for CUDA 13.0, Triton, ComfyUI 0.45.0),
and runs the recipe's own ``setup.py``, which adds its three node packs (ComfyUI-piFlow, Spark-H3 and
ComfyUI-H3-X2-Stream, GPL-3.0) at the commits it pins. Spark-H3 has builds for RTX 30 (SM86), RTX 40
(SM89) and RTX 50 (SM120) cards on Windows only, and CUDA 13.0 needs an R580 driver or newer.

RTX 20 cards (SM75) have no Spark-H3 build. They run the same graph without the Spark node, on
PyTorch's own attention: ``setup`` then adds the other two node packs itself, at the recipe's commits.
On an RTX 2080 SUPER 8 GB (E5, 2026-12-01, driver 621) a 2 s clip took 57 s to sample and a 5 s clip
213 s; with the first load of the weights each took about 330 s. The card peaked at 7.6 GiB.

``command`` starts that ComfyUI on one card; ``make_video`` sends the recipe's graph and returns the MP4.

Continuing a clip (``make_video(after=...)``): ``setup`` also adds NikoDemon80/ComfyUI-H3-Motion-Context
(GPL-3.0, at a fixed commit). Every clip's latent (picture and sound together) is saved beside its MP4, and
a continuation starts from the previous clip's last 22 frames, held in the new clip's latent with a noise
mask of 0, and its sound under them. Nothing is decoded and encoded again, so motion, speed and sound go on
across the join. On the RTX 4090 (2026-12-08, 544x960, 2-step) four 5 s clips joined into 15.8 s with no
visible seam, 13 s per clip. The new clip starts with those 22 frames (0.9 s): it plays as "the last moment,
then what happens next".
The recipe makes a clip from a first-frame picture (image to video); with the user's picture the clip
starts from it and keeps its character and style, without one the picture is taken out of the graph
(MiniMax H3 makes a clip from words alone as well).
"""

from __future__ import annotations

import contextlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass
from typing import Callable

from . import hub

ENGINE = "comfyui"
HEALTH = "/system_stats"

UV = ("0.13.10", "https://github.com/astral-sh/uv/releases/download/0.13.10/uv-x86_64-pc-windows-msvc.zip",
      15641577, "297b3881fe1adfb922becc2c1613202abb41dc83ea5ff43d472aa087ca1f8683")
PYTHON = "3.13"
COMFYUI = ("v0.45.0", "comfyanonymous/ComfyUI", "989d93d0d968e704c589ce0146bb18c77f6b50cc")
RECIPE = ("sepiablue-ai/ComfyUI-H3-piFlow-X2-Stream", "14d0c4c27cf7f7ac3548f6ec7e53b8106370e0b9")
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
TORCH = ["torch==2.14.1", "torchvision==0.29.1", "torchaudio==2.11.0"]
TRITON = "triton-windows==3.8.0.post28"
ENV_GIB = 8.0  # Python, PyTorch for CUDA 13.0 and the rest, as installed (7.7 GiB on the RTX 4090 PC)
INSTALL_GIB = 13.0  # while installing: uv's download cache (4.5 GiB) too, removed at the end

# Spark-H3's builds, by the card's compute capability
ARCH = {(8, 6): "sm86", (8, 9): "sm89", (12, 0): "sm120"}
# Cards without a Spark-H3 build that run the graph without it (dense attention, PyTorch's own)
DENSE = {(7, 5): "sm75"}
DENSE_GRAPH = "sm86"  # whose graph a dense card uses, its Spark node taken out (``dense``)
# The recipe's node packs other than Spark-H3, at the commits its setup.py pins (for a dense card,
# which does not run that setup: it installs Spark-H3 for every card)
NODE_PACKS = (
    ("ComfyUI-H3-X2-Stream", "sepiablue-ai/ComfyUI-H3-X2-Stream", "e05e79ab3242abaafddd673e88e19c1824cd863c"),
    ("ComfyUI-piFlow", "Lakonik/ComfyUI-piFlow", "e0ca46f7a7dcd080d8ab1d759719e8bc046617f0"),
)
SPARK_NODE = "MiniMaxH3SparkAttention"
# Continuing a clip from its saved latent (``graph(after=...)``), installed by ``setup`` for every card
MOTION_PACK = ("ComfyUI-H3-Motion-Context", "NikoDemon80/ComfyUI-H3-Motion-Context",
               "a2bc9596aa5f1783c8cb0a3b856fb941261aff89")  # v0.9.2
MOTION_NODE = "MiniMaxH3MotionContext"
CONTEXT_FRAMES = "22"  # frames of the previous clip held at the head of the next: "nearly seamless" (the pack)
AUDIO_CONTEXT = 18  # frames of its sound the model hears back from the join (the pack's tested value)
LATENTS = "GPUEnsemble/latents"  # under ComfyUI's output folder
KEEP_LATENTS = 30  # latent files kept there (22 MB each at 544x960, 5 s)
CUDA13_MIN_DRIVER = (580, 0)  # CUDA 13.0 runs on R580 drivers and newer

# Where ComfyUI looks for each part of the model (``files`` of the model entry in imagegen.VIDEO_MODELS)
FOLDER = {"diffusion_model": "diffusion_models", "text_encoder": "text_encoders", "vae": "vae",
          "audio_vae": "vae", "x2_vae": "vae", "adapter": "loras"}
X2_INT8 = "MiniMax-H3-X2-Detail-v1-decoder-int8-convrot.safetensors"
# The adapter's file is "diffusion_pytorch_model.safetensors" on Hugging Face; the recipe (and its setup
# check) knows it by this name, so ComfyUI's own loras folder gets a link to it under this name.
ADAPTER = "pi_h3_2step_adapter.safetensors"


def root() -> str:
    return os.path.join(hub.home_dir(), "bin", "comfyui-h3")


@dataclass
class Install:
    folder: str
    arch: str

    @property
    def comfy(self) -> str:
        return os.path.join(self.folder, "ComfyUI")

    @property
    def python(self) -> str:
        return os.path.join(self.comfy, ".venv", "Scripts" if sys.platform == "win32" else "bin",
                            "python.exe" if sys.platform == "win32" else "python")

    @property
    def recipe(self) -> str:
        return os.path.join(self.folder, "recipe")

    @property
    def paths(self) -> str:
        return os.path.join(self.comfy, "extra_model_paths.yaml")

    def workflow(self) -> str:
        arch = DENSE_GRAPH if self.arch in DENSE.values() else self.arch
        return os.path.join(self.recipe, "workflows", arch, "api", f"piH3_2step_dynamic_x2_5s_{arch}.api.json")

    def template(self) -> dict:
        """The graph for this card: the recipe's, without the Spark node on a dense card."""
        with open(self.workflow(), encoding="utf-8") as f:
            g = json.load(f)
        return dense(g) if self.arch in DENSE.values() else g


def dense(template: dict) -> dict:
    """The graph with Spark-H3's attention node taken out: what used its model uses the model it was given."""
    g = json.loads(json.dumps(template))
    spark = {k: n for k, n in g.items() if str(n.get("class_type", "")).startswith(SPARK_NODE)}
    for k in spark:
        del g[k]
    for n in g.values():
        inputs = n.get("inputs") or {}
        for name, v in list(inputs.items()):
            seen = set()
            while isinstance(v, list) and v and str(v[0]) in spark:
                if str(v[0]) in seen:
                    raise ValueError("the Spark nodes feed each other")
                seen.add(str(v[0]))
                v = (spark[str(v[0])].get("inputs") or {}).get("model")
                if v is None:
                    raise ValueError("a Spark node without a model input")
            inputs[name] = v
    return g


# ---------------------------------------------------------------- can this card run it


def gpus(run: Callable = subprocess.run) -> list[tuple[str, tuple[int, int] | None]]:
    """(name, compute capability) of each NVIDIA card, in nvidia-smi's order."""
    try:
        out = run(["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
                  capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return []
    found = []
    for line in (out.stdout or "").splitlines() if out.returncode == 0 else []:
        name, _, cap = line.rpartition(",")
        try:
            major, minor = (int(x) for x in cap.strip().split("."))
            found.append((name.strip(), (major, minor)))
        except ValueError:
            found.append((name.strip(), None))
    return found


def _bare(name: str) -> str:
    """A card's name without what GPUEnsemble adds ("GPU0 ", " (bandwidth guessed)") and the maker
    ("NVIDIA GeForce "): "GPU0 NVIDIA GeForce RTX 4090" and nvidia-smi's "NVIDIA GeForce RTX 4090" match."""
    n = re.sub(r"\s*\(bandwidth guessed\)$", "", name.strip(), flags=re.IGNORECASE)
    n = re.sub(r"^gpu\d+\s+", "", n, flags=re.IGNORECASE)
    return re.sub(r"^(nvidia\s+)?(geforce\s+)?", "", n, flags=re.IGNORECASE).strip().lower()


def check(card_name: str, platform: str, driver: tuple[int, ...] | None,
          cards: list[tuple[str, tuple[int, int] | None]]) -> str:
    """The card's generation as the install knows it: a Spark-H3 build ("sm89") or a dense card
    ("sm75"); LookupError saying why it cannot run here."""
    if platform != "win32":
        raise LookupError("MiniMax H3 runs on Windows only (Spark-H3 publishes Windows builds)")
    if driver is None:
        raise LookupError("MiniMax H3 needs an NVIDIA card")
    if driver < CUDA13_MIN_DRIVER:
        raise LookupError(f"MiniMax H3 needs PyTorch for CUDA 13.0, which needs NVIDIA driver "
                          f"{CUDA13_MIN_DRIVER[0]} or newer; this PC has {'.'.join(map(str, driver))}")
    want = _bare(card_name)
    caps = {cap for name, cap in cards if want and (_bare(name) == want or want in _bare(name) or _bare(name) in want)}
    if not caps:
        raise LookupError(f"nvidia-smi does not list the card {card_name!r}")
    cap = caps.pop()
    if cap in DENSE:
        return DENSE[cap]
    if cap not in ARCH:
        shown = f"SM{cap[0]}{cap[1]}" if cap else "an unknown generation"
        raise LookupError(f"MiniMax H3 runs on RTX 20, 30, 40 and 50 cards (SM75 without Spark-H3; Spark-H3 builds "
                          f"for SM86, SM89 and SM120); {card_name} is {shown}")
    return ARCH[cap]


def cuda_index(llama_device: str | None) -> int:
    """ComfyUI's --cuda-device for a card llama.cpp calls "CUDA1" (both count in the CUDA runtime's order)."""
    m = re.fullmatch(r"(?i)cuda(\d+)", llama_device or "")
    if not m:
        raise LookupError(f"MiniMax H3 runs on a CUDA card; {llama_device or 'this card'} is not one")
    return int(m.group(1))


# ---------------------------------------------------------------- installing


def installed(folder: str | None = None) -> Install | None:
    folder = folder or root()
    try:
        with open(os.path.join(folder, "installed.json"), encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    if (data.get("comfyui"), data.get("recipe"), data.get("uv")) != (COMFYUI[2], RECIPE[1], UV[0]):
        return None
    inst = Install(folder, data["arch"])
    return inst if os.path.exists(inst.python) else None


def model_paths(files: dict[str, str]) -> str:
    """extra_model_paths.yaml that shows ComfyUI the model's parts where GPUEnsemble downloaded them."""
    by_folder: dict[str, list[str]] = {}
    for slot, path in files.items():
        if slot == "adapter":  # linked into ComfyUI's loras folder (place_adapter)
            continue
        where = os.path.dirname(os.path.abspath(path)).replace("\\", "/")
        dirs = by_folder.setdefault(FOLDER[slot], [])
        if where not in dirs:
            dirs.append(where)
    lines = ["gpuensemble:"]
    for kind, dirs in by_folder.items():
        lines.append(f"  {kind}: |")
        lines += [f"    {d}" for d in dirs]
    return "\n".join(lines) + "\n"


SHARED_WORKFLOW = "gpuensemble-h3-workflow.json"


def share_workflow(inst: Install) -> str:
    """The recipe's graph for this PC's card, copied into ComfyUI's input folder, where ComfyUI itself
    serves it (``/view?type=input``): a main PC whose video member runs on this PC (``serving``) reads
    the graph from there, as it has no ComfyUI of its own, or one for another card."""
    dest = os.path.join(inst.comfy, "input", SHARED_WORKFLOW)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with open(dest, "w", encoding="utf-8") as f:
        json.dump(inst.template(), f, indent=1)
    return dest


def place_adapter(inst: Install, source: str) -> str:
    """The adapter in ComfyUI's loras folder under the recipe's name: a hard link (a copy, 0.5 GB, on
    another drive)."""
    dest = os.path.join(inst.comfy, "models", "loras", ADAPTER)
    if os.path.exists(dest) and os.path.getsize(dest) == os.path.getsize(source):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        os.remove(dest)
    try:
        os.link(source, dest)
    except OSError:
        shutil.copy2(source, dest)
    return dest


def _fetch_zip(url: str, dest: str, opener: Callable) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "GPUEnsemble"})
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    with opener(req, timeout=300) as r, open(dest + ".part", "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(dest + ".part", dest)
    return dest


def _unpack_repo(archive: str, dest: str) -> None:
    """A GitHub source zip (one top folder) into ``dest``."""
    staging = dest + ".new"
    shutil.rmtree(staging, ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(staging)  # drops absolute paths and ".." parts
    tops = os.listdir(staging)
    if len(tops) != 1:
        raise OSError(f"{os.path.basename(archive)}: expected one folder, found {len(tops)}")
    shutil.rmtree(dest, ignore_errors=True)
    os.replace(os.path.join(staging, tops[0]), dest)
    shutil.rmtree(staging, ignore_errors=True)


def _env(folder: str) -> dict[str, str]:
    return dict(os.environ, UV_CACHE_DIR=os.path.join(folder, "cache"),
                UV_PYTHON_INSTALL_DIR=os.path.join(folder, "python"), UV_LINK_MODE="copy",
                PYTHONIOENCODING="utf-8")


def add_motion_pack(inst: Install, opener: Callable = urllib.request.urlopen,
                    log: Callable[[str], None] = lambda s: None) -> bool:
    """ComfyUI-H3-Motion-Context in ComfyUI's custom_nodes at ``MOTION_PACK``'s commit (1.3 MB, once; needs no
    package that ComfyUI does not have). Without it clips are still made, only not continued: False then."""
    name, repo, sha = MOTION_PACK
    pack = os.path.join(inst.comfy, "custom_nodes", name)
    mark = os.path.join(pack, ".gpuensemble-commit")
    try:
        with open(mark, encoding="utf-8") as f:
            if f.read().strip() == sha:
                return True
    except OSError:
        pass
    try:
        archive = _fetch_zip(f"https://codeload.github.com/{repo}/zip/{sha}",
                             os.path.join(inst.folder, "downloads", f"{name}.zip"), opener)
        _unpack_repo(archive, pack)
        with open(mark, "w", encoding="utf-8") as f:
            f.write(sha)
        with contextlib.suppress(OSError):
            os.remove(archive)
    except (OSError, ValueError, zipfile.BadZipFile, urllib.error.URLError) as e:
        log(f"MiniMax H3: {name} could not be added ({e}); clips will not be continued")
        return False
    log(f"MiniMax H3: {name} added (continuing a clip)")
    return True


def setup(files: dict[str, str], card_name: str, folder: str | None = None,
          opener: Callable = urllib.request.urlopen, run: Callable = subprocess.run,
          platform: str | None = None, log: Callable[[str], None] | None = None) -> Install:
    """ComfyUI with the recipe's node packs for this card, made once (reused while the versions
    match); the model's parts (``files``, {slot: path}) are shown to it through extra_model_paths.yaml."""
    from .llamabin import _extract, _platform, nvidia_driver

    log = log or (lambda s: print(s, file=sys.stderr, flush=True))
    folder = folder or root()
    arch = check(card_name, platform or _platform(), nvidia_driver(run), gpus(run))
    inst = installed(folder)
    if inst and inst.arch != arch:
        raise LookupError(f"the ComfyUI for MiniMax H3 here is built for {inst.arch.upper()} cards and "
                          f"{card_name} is {arch.upper()}; one PC runs it on cards of one generation")
    if inst:
        with open(inst.paths, "w", encoding="utf-8") as f:
            f.write(model_paths(files))
        place_adapter(inst, files["adapter"])
        add_motion_pack(inst, opener, log)
        prune_latents(inst)  # (a ComfyUI that films for another PC keeps them: that PC cannot remove them)
        return inst
    os.makedirs(folder, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < (INSTALL_GIB + 1) * 1024**3:
        raise OSError(f"the ComfyUI for MiniMax H3 needs about {INSTALL_GIB:.0f} GiB while it is set up and {folder} has "
                      f"{free / 1024**3:.1f} GiB free")
    downloads = os.path.join(folder, "downloads")
    inst = Install(folder, arch)
    env = _env(folder)

    def step(argv: list[str], what: str) -> subprocess.CompletedProcess:
        log(f"MiniMax H3: {what}")
        out = run(argv, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if out.returncode != 0:
            raise OSError(f"{what} failed (exit code {out.returncode}):\n"
                          + ((out.stdout or "") + (out.stderr or "")).strip()[-2000:])
        return out

    log(f"MiniMax H3: making a ComfyUI of its own in {folder} (about {ENV_GIB:.0f} GiB, once)")
    uv_dir = os.path.join(folder, "uv")
    _extract(hub.download(UV[1], os.path.join(downloads, os.path.basename(UV[1])), UV[2], UV[3],
                          opener=opener, say=log), uv_dir)
    uv = os.path.join(uv_dir, "uv.exe" if sys.platform == "win32" else "uv")
    tag, repo, sha = COMFYUI
    _unpack_repo(_fetch_zip(f"https://codeload.github.com/{repo}/zip/{sha}",
                            os.path.join(downloads, f"ComfyUI-{tag}.zip"), opener), inst.comfy)
    _unpack_repo(_fetch_zip(f"https://codeload.github.com/{RECIPE[0]}/zip/{RECIPE[1]}",
                            os.path.join(downloads, "recipe.zip"), opener), inst.recipe)
    venv = os.path.join(inst.comfy, ".venv")
    step([uv, "venv", "--python", PYTHON, venv], f"Python {PYTHON}")
    step([uv, "pip", "install", "--python", inst.python, *TORCH, "--index-url", TORCH_INDEX],
         "PyTorch for CUDA 13.0 (about 3 GB)")
    step([uv, "pip", "install", "--python", inst.python, "-r", os.path.join(inst.comfy, "requirements.txt"),
          TRITON, "pip"], f"ComfyUI {tag} and Triton")
    with open(inst.paths, "w", encoding="utf-8") as f:
        f.write(model_paths(files))
    place_adapter(inst, files["adapter"])
    if arch in DENSE.values():
        # no Spark-H3 for this card, and the recipe's setup installs it for every card: the other two packs
        for name, repo, sha in NODE_PACKS:
            pack = os.path.join(inst.comfy, "custom_nodes", name)
            _unpack_repo(_fetch_zip(f"https://codeload.github.com/{repo}/zip/{sha}",
                                    os.path.join(downloads, f"{name}.zip"), opener), pack)
            reqs = os.path.join(pack, "requirements.txt")
            if name == "ComfyUI-H3-X2-Stream" and os.path.exists(reqs):  # as the recipe's setup does
                step([uv, "pip", "install", "--python", inst.python, "--no-deps", "-r", reqs], f"{name}'s packages")
        log(f"MiniMax H3: {arch.upper()} has no Spark-H3 build; the graph runs without it (slower)")
    else:
        # the recipe's own setup: its three node packs at the commits it pins, and Spark-H3 for this card
        out = step([inst.python, "-X", "utf8", os.path.join(inst.recipe, "setup.py"), inst.comfy, inst.python,
                    "--install-dependencies", "--arch", arch], f"node packs (Spark-H3 {arch.upper()})")
        found = re.search(r"\{\s*\"status\".*\}", out.stdout or "", re.DOTALL)
        report = json.loads(found.group(0)) if found else {}
        if report.get("status") != "installed" or not (report.get("routes_ready") or {}).get("dynamic"):
            raise OSError("the node packs are in but the check did not pass:\n" + (out.stdout or "")[-2000:])
    with open(os.path.join(folder, "installed.json"), "w", encoding="utf-8") as f:
        json.dump({"arch": arch, "comfyui": COMFYUI[2], "recipe": RECIPE[1], "uv": UV[0]}, f, indent=2)
    add_motion_pack(inst, opener, log)
    for done in (downloads, env["UV_CACHE_DIR"]):
        shutil.rmtree(done, ignore_errors=True)
    return inst


# ---------------------------------------------------------------- running it


def command(inst: Install, port: int, cuda_device: int) -> list[str]:
    """ComfyUI on one card. Pinned memory off as the recipe measured it (Dynamic VRAM stays on)."""
    return [inst.python, "-X", "utf8", os.path.join(inst.comfy, "main.py"), "--listen", "127.0.0.1",
            "--port", str(port), "--cuda-device", str(cuda_device), "--disable-pinned-memory",
            "--disable-auto-launch", "--extra-model-paths-config", inst.paths]


def _json(url: str, body: dict | None = None, timeout: float = 30.0) -> dict:
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="POST" if body is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as e:  # ComfyUI says what is wrong with a graph in the body
        raise OSError(f"ComfyUI: {e.code} {e.read().decode('utf-8', 'replace')[:1500]}") from e


def _read(url: str, timeout: float = 120.0) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read()


# How the recipe's own prompt ties the clip to its first-frame picture (MiniMax H3's multimodal prompt).
FIRST_FRAME_PROMPT = ("For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is "
                      "fully referenced.\n\nintegrated_multimodal_description: [Shot 1] Begin with the exact "
                      "character, outfit, colours, art style and background shown in <Picture 1>, and keep them "
                      "the same throughout. ")


def graph(template: dict, prompt: str, width: int, height: int, frames: int, seed: int, prefix: str,
          adapter: str, first_frame: str | None = None, save_latent: str | None = None,
          after: str | None = None) -> dict:
    """The recipe's graph for one clip: from a description, its first-frame picture taken out; with
    ``first_frame`` (a picture in ComfyUI's input folder, ``upload_picture``), starting from that picture.
    ``save_latent`` (a name under ComfyUI's output folder) also saves the clip's latent, and ``after`` (a
    latent saved that way, of a clip of the same size) continues that clip (``continued``)."""
    g = _graph(template, prompt, width, height, frames, seed, prefix, adapter, None if after else first_frame)
    if after:
        g = continued(g, after)
    samplers = [k for k, n in g.items() if n.get("class_type") == "SamplerCustomAdvanced"]
    if save_latent and len(samplers) == 1:
        sampler = samplers[0]
        g["gpue_save_latent"] = {"class_type": "MiniMaxH3MotionContextSaveLatent",
                                 "inputs": {"latent": [sampler, 0], "filename_prefix": save_latent, "clip_index": 1}}
    return g


def continued(g: dict, latent: str) -> dict:
    """The graph continuing the clip whose latent is ``latent`` (under ComfyUI's output folder): H3 Motion
    Context between the clip's conditioning node and what takes its outputs. Masked hold: the previous
    clip's last ``CONTEXT_FRAMES`` frames and their sound are put into this clip's latent and kept as they
    are (noise mask 0). Geiru drop stays off: the user saw the previous clip to its end, so this one goes
    on from that end."""
    g = json.loads(json.dumps(g))
    [cond] = [k for k, n in g.items() if n.get("class_type") == "MiniMaxH3ImageToVideo"]
    for n in g.values():
        for name, v in n["inputs"].items():
            if isinstance(v, list) and len(v) == 2 and v[0] == cond:
                n["inputs"][name] = ["gpue_motion", 0 if v[1] == 0 else 2]
    g["gpue_load_latent"] = {"class_type": "MiniMaxH3MotionContextLoadLatent",
                             "inputs": {"latent_path": latent, "clip_index": 1, "stock_format": False,
                                        "folder": "output"}}
    g["gpue_motion"] = {"class_type": MOTION_NODE,
                        "inputs": {"conditioning": [cond, 0], "vae": g[cond]["inputs"]["vae"], "latent": [cond, 1],
                                   "context_length": CONTEXT_FRAMES, "audio_context_length": AUDIO_CONTEXT,
                                   "hold": "masked", "geiru_drop": False, "sound_release": 12,
                                   "context_latent": ["gpue_load_latent", 0]}}
    return g


def _graph(template: dict, prompt: str, width: int, height: int, frames: int, seed: int, prefix: str,
           adapter: str, first_frame: str | None = None) -> dict:
    g = json.loads(json.dumps(template))
    if first_frame:
        for n in g.values():
            kind, inputs = n.get("class_type"), n.setdefault("inputs", {})
            if kind == "LoadImage":
                inputs["image"] = first_frame
            elif kind == "ImageScale":
                inputs.update(width=width, height=height, crop="center")
            elif kind == "MiniMaxH3ImageToVideo":
                if "first_frame" not in inputs:
                    raise ValueError("the recipe's graph has no first-frame picture")
                inputs.update(prompt=FIRST_FRAME_PROMPT + prompt, width=width, height=height, length=frames)
            elif kind == "RandomNoise":
                inputs["noise_seed"] = seed
            elif kind == "Load LakonLab Adapter":
                inputs["adapter_name"] = adapter
            elif kind == "H3X2StreamSave":
                inputs["filename_prefix"] = prefix
        return g
    drop = {k for k, n in g.items() if n.get("class_type") in ("LoadImage", "ImageScale")}
    for k in drop:
        del g[k]
    for n in g.values():
        kind, inputs = n.get("class_type"), n.setdefault("inputs", {})
        if kind == "MiniMaxH3ImageToVideo":
            inputs.pop("first_frame", None)
            inputs.update(prompt=prompt, width=width, height=height, length=frames)
        elif kind == "RandomNoise":
            inputs["noise_seed"] = seed
        elif kind == "Load LakonLab Adapter":
            inputs["adapter_name"] = adapter
        elif kind == "H3X2StreamSave":
            inputs["filename_prefix"] = prefix
    for n in g.values():
        for v in n["inputs"].values():
            if isinstance(v, list) and v and str(v[0]) in drop:
                raise ValueError("the recipe's graph uses the first-frame picture elsewhere")
    return g


def _multipart(fields: dict[str, str], name: str, filename: str, data: bytes, mime: str) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
                 f"Content-Type: {mime}\r\n\r\n".encode() + data + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _upload(url: str, body: bytes, content_type: str, timeout: float = 60.0) -> dict:
    req = urllib.request.Request(url, data=body, headers={"Content-Type": content_type}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8") or "null")
    except urllib.error.HTTPError as e:
        raise OSError(f"ComfyUI: {e.code} {e.read().decode('utf-8', 'replace')[:500]}") from e


def upload_picture(base: str, data: bytes, ext: str = "png", send: Callable = _upload) -> str:
    """The user's picture into ComfyUI's input folder (``/upload/image``), as the name LoadImage takes. It
    goes over the same address as the graph, so it reaches a ComfyUI on another PC as well."""
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(ext, "image/png")
    body, content_type = _multipart({"type": "input", "subfolder": "GPUEnsemble", "overwrite": "true"}, "image",
                                    f"first-{uuid.uuid4().hex[:12]}.{ext}", data, mime)
    out = send(f"{base}/upload/image", body, content_type) or {}
    if not out.get("name"):
        raise OSError("ComfyUI did not keep the picture")
    return f"{out['subfolder']}/{out['name']}" if out.get("subfolder") else str(out["name"])


def _queue(base: str, prompt: dict, what: str, progress: Callable[[str], None], timeout: float,
           fetch: Callable, sleep: Callable[[float], None]) -> tuple[dict, float]:
    pid = fetch(f"{base}/prompt", {"prompt": prompt, "client_id": "gpuensemble"})["prompt_id"]
    started = time.time()
    while True:
        h = (fetch(f"{base}/history/{pid}", None) or {}).get(pid)
        status = (h or {}).get("status") or {}
        if status.get("completed") is not None or status.get("status_str") == "error":
            times = {m[0]: (m[1] or {}).get("timestamp") for m in status.get("messages") or []}
            if status.get("status_str") != "success":
                err = next((m[1] for m in status.get("messages") or [] if m[0] == "execution_error"), {}) or {}
                raise OSError(f"the {what} failed: {err.get('exception_message') or status.get('status_str')}")
            begin, end = times.get("execution_start"), times.get("execution_success")
            took = (end - begin) / 1000 if begin and end else time.time() - started
            return h, round(took, 1)
        progress(what)
        if time.time() - started > timeout:
            with contextlib.suppress(OSError, ValueError):
                fetch(f"{base}/interrupt", {})
            raise OSError(f"the {what} took longer than {timeout:.0f} s")
        sleep(1.0)


def prepare_x2(base: str, progress: Callable[[str], None], fetch: Callable = _json,
               sleep: Callable[[float], None] = time.sleep) -> None:
    """The X2 Detail VAE's decoder as INT8, made once in ComfyUI's own models folder (~30 s)."""
    have = fetch(f"{base}/models/vae", None) or []
    if any(os.path.basename(str(n).replace("\\", "/")) == X2_INT8 for n in have):
        return
    _queue(base, {"1": {"class_type": "H3X2PrepareINT8VAE",
                        "inputs": {"source_vae": "MiniMax-H3-X2-Detail-v1.safetensors", "output_name": X2_INT8}}},
           "X2 VAE preparation (once)", progress, 900.0, fetch, sleep)


def has_motion_context(base: str, fetch: Callable = _json) -> bool:
    """Whether the ComfyUI at ``base`` has H3 Motion Context (one set up by an older GPUEnsemble has not)."""
    try:
        return MOTION_NODE in (fetch(f"{base}/object_info/{MOTION_NODE}", None) or {})
    except (OSError, ValueError, urllib.error.URLError):
        return False


def saved_latent(history: dict) -> str | None:
    """The latent a run saved (``graph(save_latent=...)``), as Load Latent takes it: its path under ComfyUI's
    output folder."""
    for out in (history.get("outputs") or {}).values():
        for item in out.get("latents") or []:
            if item.get("type", "output") == "output" and item.get("filename"):
                sub = str(item.get("subfolder") or "").replace("\\", "/").strip("/")
                return f"{sub}/{item['filename']}" if sub else str(item["filename"])
    return None


def prune_latents(inst: Install, keep: int = KEEP_LATENTS) -> None:
    """Only the newest ``keep`` clips' latents stay in ComfyUI's output folder (22 MB each)."""
    top = os.path.join(inst.comfy, "output", *LATENTS.split("/"))
    try:
        dirs = [os.path.join(top, d) for d in os.listdir(top)]
    except OSError:
        return
    dirs = sorted((d for d in dirs if os.path.isdir(d)), key=os.path.getmtime, reverse=True)
    for d in dirs[keep:]:
        shutil.rmtree(d, ignore_errors=True)


def make_video(port: int, prompt: str, model: dict, shape: str = "landscape", seconds: float | None = None,
               progress: Callable[[str], None] = lambda s: None, timeout: float = 3600.0,
               fetch: Callable = _json, read: Callable = _read, sleep: Callable[[float], None] = time.sleep,
               inst: Install | None = None, longest: float | None = None,
               picture: tuple[bytes, str] | None = None, send: Callable = _upload,
               after: tuple[str, int, int] | None = None):
    """One clip with sound from the ComfyUI on ``port``; an imagegen.Video (MP4). ``picture`` (its bytes and
    file type) is the clip's first frame. ``after`` (an earlier clip's ``latent`` and ``sampled`` size, from
    the same ComfyUI) continues that clip; ``picture`` and ``shape`` are not used then. The clip's own latent
    is saved for a continuation of it when ComfyUI has H3 Motion Context (``add_motion_pack``)."""
    from .imagegen import Video, video_frames, video_shape

    base = f"http://127.0.0.1:{port}"
    # The graph for the card ComfyUI runs on, as that ComfyUI shares it (share_workflow): the member may
    # run on another PC (2026-12-02: E5 in charge, the RTX 4090 PC films). A ComfyUI started by an older
    # version shares none; then this PC's own install, which is that ComfyUI's when the member is here.
    try:
        template = json.loads(read(f"{base}/view?" + urllib.parse.urlencode(
            {"filename": SHARED_WORKFLOW, "type": "input"})))
        if not isinstance(template, dict):
            raise ValueError("not a graph")
    except (OSError, ValueError):
        inst = inst or installed()
        if inst is None:
            raise OSError("the ComfyUI for MiniMax H3 shares no graph and none is installed here")
        template = inst.template()
    inst = inst or installed()
    prepare_x2(base, progress, fetch, sleep)
    width, height = video_shape(model, shape)
    frames = video_frames(model, seconds, longest)
    clip_id = uuid.uuid4().hex[:12]
    prefix = f"GPUEnsemble/{clip_id}"
    motion = has_motion_context(base, fetch)
    if after and motion:
        width, height = after[1], after[2]  # a latent cannot be resized
    else:
        after = None
    first = upload_picture(base, picture[0], picture[1], send) if picture and not after else None
    g = graph(template, prompt, width, height, frames, random.randrange(2**31), prefix, ADAPTER, first,
              save_latent=f"{LATENTS}/{clip_id}/clip" if motion else None, after=after[0] if after else None)
    h, took = _queue(base, g, "video", progress, timeout, fetch, sleep)
    latent = saved_latent(h)
    if inst is not None and latent:
        prune_latents(inst)
    for out in (h.get("outputs") or {}).values():
        for item in out.get("images") or []:
            if not str(item.get("filename", "")).lower().endswith(".mp4"):
                continue
            q = urllib.parse.urlencode({"filename": item["filename"], "subfolder": item.get("subfolder", ""),
                                        "type": item.get("type", "output")})
            data = read(f"{base}/view?{q}")
            meta = item.get("metadata") or {}
            if inst is not None:
                with contextlib.suppress(OSError):  # the gateway keeps its own copy (a ComfyUI on another
                    # PC keeps its file: it has no call to remove one)
                    os.remove(os.path.join(inst.comfy, "output", item.get("subfolder", ""), item["filename"]))
            return Video(data, "mp4", "video/mp4", took, int(meta.get("width") or width * 2),
                         int(meta.get("height") or height * 2), int(meta.get("frame_count") or frames),
                         int(round(meta.get("fps") or model.get("fps") or 24)), latent=latent,
                         sampled=(width, height), continued=after is not None)
    raise OSError("the video job finished without a video")
