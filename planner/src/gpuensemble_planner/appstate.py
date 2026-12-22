"""What the Windows app shows, as one JSON object (``state`` command).

The app (``app/`` in the repository, GPUEnsemble.exe in the Windows zip) is
a window over this package: it runs ``state`` for the GPUs, the other PCs and
the models, and starts ``up``, ``pull`` and ``worker`` as child processes for
the rest. Everything it reads from this package goes through ``build``, so the
keys below are the app's contract: add keys freely, but do not rename or drop
one without changing the app too.

    {"version": 1, "context": 8192, "home": "...", "models_dir": "...",
     "llama_cpp": true,
     "host": {"ram_gib": 48.0, "threads": 32},
     "gpus": [{"name": ..., "vram_gib": ..., "here": true, "pc": "this PC", "endpoint": null, "used": true}],
     "workers": [{"name", "address", "endpoint", "allowed", "this_pc", "gpus": [{"name", "vram_gib"}]}],
     "models": [{"id", "name", "rank", "file_gib", "downloaded", "path", "fits", "speed",
                 "speed_empty", "there", "own_engine", "placement", "layout", "error", "cpu_layers",
                 "stages": [{"gpu", "first", "last", "used_gib", "capacity_gib"}]}],
     "best": "gpt-oss-120b" | null,
     "concerto": true,
     "fortissimo": true,
     "fortissimo_pick": {"id", "name", "speed", "file_gib", "downloaded"} | null,
     "team": {"members": [{"name", "role", "label", "conductor", "model", "model_name", "gpus", "here", "pc",
                           "speed", "think", "file_gib", "download_gib"}], "delegate": "prefer", "error": null,
              "better": [{"name", "conductor", "gpu", "gpus", "model", "model_name", "speed", "file_gib",
                          "instead_of", "instead_of_name"}]}
             | {"members": [], "error": "why there is no team", "better": []},
     "notes": ["..."]}

``used`` is false for a card the user left out (``--skip-gpu``, the app's manual choice of GPUs):
it is listed, but the models are planned without it.

``concerto`` says whether this version offers conductor mode (``preview.CONCERTO``; false in the
public release, whose ``team`` is then empty). ``team`` is what conductor mode (``up --mode conductor``) would run: the team
``conductor.pick_team`` picks for these cards (``gpus`` are names in ``gpus``,
``speed`` the estimate on its own cards). This PC's cards get downloaded models first;
``better`` lists the better-ranked ones that would need a download (``up --mode conductor --best``).
With ``state --video auto`` (the app's video member switch) the team has a video member (``role`` "video", ``speed`` 0);
``download_gib`` is what starting a picture or video member on this PC downloads first (0 for the others).

``stages`` is how the plan splits the model's layers over the GPUs (``gpu``
is the name in ``gpus``; ``first``/``last`` are null for a GPU that only holds
the output head), with what each will use; empty for a model that does not fit.
``layout`` says the same as ``placement`` as values (``gpus``, ``cpu_layers``,
``experts_on_gpu`` 0-1 or null, ``kv``, ``there``, ``faster_there`` tokens/s or
null), or is null for a model that does not fit.
``speed`` is the estimated tokens/s with half the context filled (what
``recommend`` ranks by), ``speed_empty`` the one of a new chat. Values the app
shows as text (``placement``, ``notes``) are English, as the rest of the engine's output.
"""

from __future__ import annotations

import os
from typing import Callable

from . import ownengine, preview
from .devices import GIB, Device, Host
from .plan import faster_on_other_pc
from .catalogs import tags_of
from .recommend import Candidate, _placement


def reader_beside(path: str | None) -> bool:
    """Whether a model file of this PC has a picture reader (an mmproj .gguf) in its folder, which
    ``up --see`` then loads with it."""
    from .hub import is_projector

    try:
        return bool(path) and any(is_projector(n) for n in os.listdir(os.path.dirname(os.path.abspath(path))))
    except OSError:
        return False


def can_see(entry: dict) -> bool:
    from .conductor import can_see as sees  # (conductor imports much; only needed here)
    return sees(entry)

VERSION = 1


def _gib(n: float) -> float:
    return round(n / GIB, 1)


def _rate(seconds: float) -> float:
    return round(1.0 / seconds, 1) if seconds > 0 else 0.0


def gpu_entry(d: Device, pcs: dict[str, str], used: bool = True) -> dict:
    """One card; ``pcs`` names the PC behind each RPC endpoint."""
    pc = "this PC" if d.rpc is None else pcs.get(d.rpc, d.rpc)
    return {"name": d.name, "vram_gib": _gib(d.vram_bytes), "here": d.rpc is None, "pc": pc, "endpoint": d.rpc,
            "used": used}


def worker_entry(w, this_pc: bool) -> dict:
    return {
        "name": w.name,
        "address": w.address,
        "endpoint": w.endpoint,
        "allowed": bool(w.allowed),
        "this_pc": this_pc,
        "version": getattr(w, "app", "") or "",  # "" from a version before 0.1.6
        "llama": getattr(w, "llama", "") or "",  # its llama.cpp release ("" from a version before 0.1.7)
        "gpus": [{"name": g.get("name", "?"), "vram_gib": g.get("vram_gib")} for g in w.gpus],
    }


def stage_entries(c: Candidate) -> tuple[list[dict], int]:
    """The plan that will run: its GPUs with their layers, and the layers left on the CPU."""
    if c.plan is None:
        return [], 0
    p = c.plan.on_other_pc if c.there else c.plan
    stages = [{"gpu": s.device, "first": s.first_layer if s.n_layers else None,
               "last": s.last_layer if s.n_layers else None,
               "used_gib": _gib(s.used_bytes), "capacity_gib": _gib(s.capacity_bytes)} for s in p.stages]
    return stages, p.cpu_layers


def layout(c: Candidate) -> dict | None:
    """``placement`` as values, for the app to say in the user's language."""
    if c.plan is None:
        return None
    p = c.plan.on_other_pc if c.there else c.plan
    experts = None
    if p.mode == "moe":
        experts = round(sum(s.expert_fraction_on_gpu * s.n_layers for s in p.stages) / c.model.n_layers, 2)
    return {
        "gpus": sum(1 for s in p.stages if s.n_layers),
        "cpu_layers": p.cpu_layers,
        "experts_on_gpu": experts,
        "kv": p.kv_type,
        "there": bool(c.there),
        "faster_there": round(p.tokens_per_second_on_other_pc, 1) if not c.there and faster_on_other_pc(p) else None,
    }


def model_entry(c: Candidate, path: str | None, own_engine: bool = False) -> dict:
    """``own_engine``: this PC has a gpue-server and it has a placement for the model here."""
    fits = c.plan is not None
    stages, cpu_layers = stage_entries(c)
    return {
        "id": c.entry["id"],
        "name": c.entry.get("name", c.entry["id"]),
        "rank": c.entry.get("rank"),
        "new": bool(c.entry.get("new")),
        "mine": bool(c.entry.get("mine")),
        "tags": tags_of(c.entry),
        "hf_repo": c.entry.get("hf_repo"),
        # reads pictures when started with its projector (`up --see`, the app's 「画像を読む」)
        # (a file the user added from this PC: when its projector, an mmproj .gguf, lies next to it)
        "vision": can_see(c.entry) if c.entry.get("hf_repo") else reader_beside(c.entry.get("path")),
        "local_file": c.entry.get("path"),  # a .gguf of this PC the user added where it is (no hf_repo then)
        "file_gib": c.entry.get("file_gib"),
        "downloaded": path is not None,
        "path": path,
        "fits": fits,
        "speed": _rate(c.seconds()) if fits else 0.0,
        "speed_empty": _rate(c.seconds("seconds_empty")) if fits else 0.0,
        "there": bool(c.there),
        # GPUEnsemble's own engine (beta) may run it here: `up --engine auto` tries it first (the app's choice)
        "own_engine": bool(own_engine and fits and not c.there),
        "placement": _placement(c),
        "layout": layout(c),
        "error": c.error,
        "cpu_layers": cpu_layers,
        "stages": stages,
    }


def build(devices: list[Device], host: Host, candidates: list[Candidate], best: Candidate | None,
          local_paths: dict[str, str | None], workers: list[tuple[object, bool]], context: int,
          home: str, models_dir: str, llama_cpp: bool, notes: list[str] | None = None,
          team: Callable[[dict[str, str]], dict] | None = None, own_engine: bool = False,
          skipped: list[Device] | None = None, fortissimo_pick: Candidate | None = None) -> dict:
    """The state as the app reads it.

    ``own_engine``: this PC has a gpue-server (``ownengine.find_engine``).
    ``local_paths`` maps a catalog id to its downloaded file (or None);
    ``workers`` holds each worker that answered with whether it is this PC itself;
    ``team(pcs)`` gives the ``team`` entry. ``devices`` are all the cards found, and ``skipped``
    those of them the user left out (listed with ``used`` false).
    """
    out = {d.name for d in skipped or []}
    used = [d for d in devices if d.name not in out]
    pcs = {d.rpc: d.rpc for d in devices if d.rpc}
    for w, _ in workers:
        for d in devices:
            if d.rpc and d.rpc.rsplit(":", 1)[0] == w.address:
                pcs[d.rpc] = w.name
    return {
        "version": VERSION,
        "context": context,
        "home": home,
        "models_dir": models_dir,
        "llama_cpp": llama_cpp,
        "host": {"ram_gib": _gib(host.ram_bytes), "threads": host.threads},
        "gpus": [gpu_entry(d, pcs, used=d.name not in out) for d in devices],
        "workers": [worker_entry(w, this_pc) for w, this_pc in workers],
        "models": [model_entry(c, local_paths.get(c.entry["id"]),
                               own_engine and c.plan is not None and not c.there
                               and ownengine.takes(c.model, used, context, host.ram_bytes or None))
                   for c in candidates],
        "best": best.entry["id"] if best is not None else None,
        # whether this version offers concerto mode (preview.py); the app shows its switch only then
        "concerto": preview.CONCERTO,
        # and whether it offers Fortissimo mode (the app's third mode button, and "lend RAM too")
        "fortissimo": preview.FORTISSIMO,
        # the model Fortissimo mode would start by itself (`state --fortissimo`; None when not asked or none fits)
        "fortissimo_pick": None if fortissimo_pick is None else {
            "id": fortissimo_pick.entry["id"], "name": fortissimo_pick.entry.get("name", fortissimo_pick.entry["id"]),
            "speed": _rate(fortissimo_pick.seconds()), "file_gib": fortissimo_pick.entry.get("file_gib", 0),
            "downloaded": local_paths.get(fortissimo_pick.entry["id"]) is not None},
        "team": team(pcs) if team is not None else {"members": [], "error": "not asked"},
        "notes": list(notes or []),
    }
