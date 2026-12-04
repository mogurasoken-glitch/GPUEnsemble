"""Concerto mode with a team chosen by hand: which card does what, and with which model.

Asked for on 2026-12-04: "コンチェルトモード選択 → 使う GPU 選択 → 各 GPU の担当を決める → GPU で使うモデルを選ぶ".
The app writes the team file (``conductor.parse_team``'s form, with ``"defaults": "auto"``) from the
role and model the user gave each card, and ``state --team FILE`` checks it here:

* each member: whether its model fits its card (or its cards joined, or the other PC it names) and
  how fast it runs there, what stays in RAM and what starting it downloads; ``problems`` keep the
  team from starting, ``warnings`` do not;
* for each card (each of this PC's cards alone, each other PC that runs models itself, and each set of
  cards the team joins) the models that fit it, for the app's model lists (``choices``).

``fill_defaults`` gives a hand-written member what ``conductor.pick_team`` would: the conductor does
not think first, a large gpt-oss reasoning agent does, and one member reads pictures.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import replace
from typing import Callable

from . import __version__, conductor
from .devices import GIB, Device, Host

LLM_ROLES = ("code", "reasoning", "general", "drawing")


def fill_defaults(data: dict, entries: list[dict]) -> dict:
    """A team file with ``"defaults": "auto"``: ``think`` and ``see`` as ``pick_team`` sets them, where
    the file does not say."""
    if not isinstance(data, dict) or data.get("defaults") != "auto":
        return data
    by_id = {str(e.get("id", "")).lower(): e for e in entries}
    out = dict(data)
    head = dict(out.get("conductor") or {})
    agents = [dict(a) for a in out.get("agents") or [] if isinstance(a, dict)]
    head.setdefault("think", False)
    for a in agents:
        if a.get("role") in ("image", "video") or "think" in a:
            continue
        entry = by_id.get(str(a.get("model", "")).lower(), {})
        big = float(entry.get("params_b") or 0) >= conductor.THINKING_MIN_PARAMS_B
        bounded = any(f in str(entry.get("id", "")).lower() for f in conductor.BOUNDED_THINKERS)
        a["think"] = bool(a.get("role") == "reasoning" and big and bounded)
    if not any(m.get("see") for m in [head, *agents]):
        if conductor.can_see(by_id.get(str(head.get("model", "")).lower(), {"id": head.get("model", "")})):
            head["see"] = True
        else:
            for a in agents:
                if a.get("role") not in ("image", "video") and \
                        conductor.can_see(by_id.get(str(a.get("model", "")).lower(), {"id": a.get("model", "")})):
                    a["see"] = True
                    break
    out["conductor"], out["agents"] = head, agents
    return out


def _say(code: str, text: str) -> dict:
    return {"code": code, "text": text}


def _host_of(d: Device) -> str:
    return (d.rpc or "").rpartition(":")[0]


def seat_key(seat: list[Device]) -> str:
    """The ``gpu`` a team file gives a member on these cards: another PC's address, or this PC's cards by
    their names joined with ``+``."""
    if seat[0].is_remote:
        return _host_of(seat[0])
    return "+".join(d.name for d in seat)


def _plan_on(entry: dict, seat: list[Device], host: Host, ram: int, context: int,
             profile: Callable[[dict], object], make_plan: Callable):
    """(plan, speed, RAM bytes it keeps) for a catalog model on a seat, as ``pick_team`` plans it; raises
    LookupError (profile not read) or the planner's error (it does not fit)."""
    model = profile(entry)
    there = seat[0].is_remote and seat[0].pc_ram_bytes is not None
    plan = make_plan(model, seat, replace(host, ram_bytes=host.ram_bytes if there else max(0, ram)), context=context)
    if seat[0].is_remote and getattr(plan, "on_other_pc", None) is not None:
        other = plan.on_other_pc
        return plan, plan.tokens_per_second_on_other_pc, getattr(other, "cpu_bytes", 0)
    if seat[0].is_remote and seat[0].pc_ram_bytes is not None:
        raise ValueError("it does not fit on that PC")
    return plan, getattr(plan, "tokens_per_second", 0.0), getattr(plan, "cpu_bytes", 0)


def _downloaded(entry: dict, seat: list[Device], have: Callable[[dict], bool] | None) -> bool | None:
    """Whether the model is already where the seat runs it (None: not known)."""
    if not seat[0].is_remote:
        return None if have is None else bool(have(entry))
    told = [m for d in seat if d.pc_models is not None for m in d.pc_models]
    if not told and all(d.pc_models is None for d in seat):
        return None
    return entry["id"] in set(told)


class ChoiceCache:
    """The models each seat takes, kept between ``state --team`` runs (``data\\team-choices.json``): planning
    every model of the list for each card took the E5 about 36 s of the 58 s that one check took (2026-12-04),
    and the app checks again after every change. A seat's list is kept by what it depends on (its cards, this PC's
    RAM in 4 GiB steps, the context, the list of models and which profiles are read); whether a model is
    downloaded is told afresh each time."""

    KEEP = 64

    def __init__(self, path: str | None = None):
        self.path = path
        self.data: dict[str, list] = {}
        self.changed = False
        if path:
            try:
                with open(path, encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict) and loaded.get("version") == __version__:
                    self.data = dict(loaded.get("seats") or {})
            except (OSError, ValueError):
                pass

    def save(self) -> None:
        if not self.path or not self.changed:
            return
        keys = list(self.data)[-self.KEEP:]
        try:
            os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump({"version": __version__, "seats": {k: self.data[k] for k in keys}}, f)
        except OSError:
            pass


def _seat_key(seat: list[Device], entries: list[dict], host: Host, context: int, read: list[str]) -> str:
    cards = [[d.name, d.vram_bytes // 2**20, d.usable_bytes // 2**20, round(d.bandwidth / 1e9), d.rpc, d.rpc_serve,
              None if d.pc_ram_bytes is None else d.pc_ram_bytes // (4 * GIB), d.pc_threads, d.llama_device] for d in seat]
    fields = {k: v for k, v in vars(host).items() if k != "ram_bytes"}
    signature = [cards, host.ram_bytes // (4 * GIB), repr(sorted(fields.items())), context,
                 [[e.get("id"), e.get("rank"), e.get("file_gib")] for e in entries], read]
    return hashlib.sha256(json.dumps(signature, sort_keys=True, default=str).encode()).hexdigest()


def llm_choices(seat: list[Device], entries: list[dict], host: Host, context: int,
                profile: Callable[[dict], object], make_plan: Callable,
                have: Callable[[dict], bool] | None = None, cache: ChoiceCache | None = None) -> list[dict]:
    """The language models that fit the seat, best-ranked first, with their speed there."""
    key = None
    if cache is not None:
        read = []
        for e in entries:
            try:
                profile(e)
                read.append(e["id"])
            except Exception:
                pass
        key = _seat_key(seat, entries, host, context, read)
        kept = cache.data.get(key)
        if isinstance(kept, list):
            by_id = {e["id"]: e for e in entries}
            return [dict(c, downloaded=_downloaded(by_id[c["id"]], seat, have)) for c in kept if c.get("id") in by_id]
    out = []
    for entry in sorted(entries, key=lambda e: e.get("rank", 999)):
        try:
            _, speed, ram = _plan_on(entry, seat, host, host.ram_bytes, context, profile, make_plan)
        except Exception:  # not read yet, or it does not fit
            continue
        if speed <= 0:
            continue
        out.append({"id": entry["id"], "name": entry.get("name", entry["id"]), "speed": round(speed, 1),
                    "ram_gib": round(ram / GIB, 1), "file_gib": entry.get("file_gib"),
                    "params_b": entry.get("params_b"), "downloaded": _downloaded(entry, seat, have),
                    "conduct": conductor.can_conduct(entry), "see": conductor.can_see(entry),
                    "slow": speed < conductor.AGENT_MIN_SPEED, "rank": entry.get("rank", 999),
                    "tags": list(entry.get("tags") or [])})
    if cache is not None and key is not None:
        cache.data.pop(key, None)
        cache.data[key] = out
        cache.changed = True
    return out


def least_gib(model: dict) -> float:
    """The card memory a picture or video model runs in: MiniMax H3 streams its weights through the card
    (ComfyUI), and a model with a ``small_size`` makes smaller clips on an 8 GB card (seat_team)."""
    from . import imagegen

    if imagegen.engine_of(model) == "comfyui" or model.get("small_size"):
        return min(imagegen.H3_MIN_GIB, float(model.get("vram_gib") or 0))
    return float(model.get("vram_gib") or 0)


def media_card(seat: list[Device]) -> Device:
    """The card a picture or video member uses: this PC's card, or the largest of the other PC's."""
    return max(seat, key=lambda d: d.usable_bytes) if seat[0].is_remote else seat[0]


def media_choices(seat: list[Device], kind: str, base: str | None = None,
                  auto_video: Callable | None = None) -> list[dict]:
    """The picture (``kind`` "image") or video models for a seat of one card (or another PC), with
    whether they fit its memory and which one ``--image auto`` / ``--video auto`` would take."""
    from . import imagegen

    card = media_card(seat)
    here = not card.is_remote
    if kind == "image":
        auto = imagegen.AUTO_IMAGE
    else:
        try:
            auto, _ = (auto_video or imagegen.auto_video)(card, here=here, base=base)
        except Exception:
            auto = imagegen.AUTO_VIDEO[-1]
    out = []
    for m in imagegen.IMAGE_MODELS if kind == "image" else imagegen.VIDEO_MODELS:
        if m.get("available") is False:
            continue
        need = float(m.get("vram_gib") or 0)
        least = least_gib(m)
        files = imagegen.find_files(m, base) if here else None
        out.append({"id": m["id"], "name": m["name"], "vram_gib": need,
                    "fits": card.usable_bytes >= least * GIB, "auto": m["id"] == auto,
                    "downloaded": (files is not None) if here else None,
                    "download_gib": round(imagegen.download_gib(m), 1)})
    return out


def check_team(team: conductor.Team, devices: list[Device], host: Host, context: int, entries: list[dict],
               profile: Callable[[dict], object], make_plan: Callable,
               have: Callable[[dict], bool] | None = None, pcs: dict[str, str] | None = None,
               base: str | None = None, auto_video: Callable | None = None, cache: ChoiceCache | None = None) -> dict:
    """The hand-written team as the app's ``state`` shows it (``team_state``'s members, each with its
    ``problems`` and ``warnings``), with ``choices`` for the cards."""
    from . import imagegen

    pcs = pcs or {}
    by_id = {str(e.get("id", "")).lower(): e for e in entries}
    ram = host.ram_bytes
    members = []
    seats: dict[str, list[Device]] = {}
    remote_pcs: dict[str, str] = {}
    for m in team.members:
        problems, warnings = [], []
        group: list[Device] = []
        try:
            group = conductor.find_devices(m.gpu, devices)
        except ValueError as e:
            text = str(e)
            code = "joined_remote" if "must all be on this PC" in text else "missing_card"
            problems.append(_say(code, text))
        d = group[0] if group else None
        remote = bool(d is not None and d.is_remote)
        if remote:
            group = [x for x in devices if x.is_remote and x.rpc == d.rpc]  # that PC's worker uses all its cards
            if not d.rpc_serve:
                problems.append(_say("not_serving", f"the PC at {_host_of(d)} only lends its cards"))
            if d.rpc in remote_pcs:
                problems.append(_say("same_pc", f"{remote_pcs[d.rpc]} runs on that PC already; one member per PC"))
            remote_pcs.setdefault(d.rpc, m.name)
        if group:
            seats.setdefault(seat_key(group), group)
        speed, ram_bytes, download, name, file_gib = 0.0, 0, 0.0, m.model, None
        if m.is_media:
            kind = "image" if m.is_image else "video"
            try:
                media = imagegen.find_model(m.model, kind)
                name = media["name"]
                file_gib = round(imagegen.download_gib(media), 1)
            except LookupError as e:
                media = None
                problems.append(_say("unknown_model", str(e)))
            if group and len(group) > 1 and not remote:
                problems.append(_say("joined_media", "a picture or video member runs on one card"))
            if media is not None and group:
                card = media_card(group)
                least = least_gib(media)
                if card.usable_bytes < least * GIB:
                    warnings.append(_say("media_big", f"{media['name']} wants about {media.get('vram_gib', 0):.0f} GiB; "
                                                      f"{card.name} has {card.usable_bytes / GIB:.1f}"))
                if not remote and imagegen.find_files(media, base) is None:
                    download = file_gib or 0.0
        else:
            entry = by_id.get(m.model.lower())
            if entry is None:
                if not m.model.lower().endswith(".gguf"):
                    problems.append(_say("unknown_model", f"{m.model} is not in the model list"))
            else:
                name = entry.get("name", m.model)
                file_gib = entry.get("file_gib")
                if group and not any(p["code"] in ("missing_card", "joined_remote", "not_serving") for p in problems):
                    try:
                        _, speed, ram_bytes = _plan_on(entry, group, host, ram, context, profile, make_plan)
                    except LookupError as e:
                        problems.append(_say("unread", str(e)))
                    except Exception as e:  # the planner's error: it does not fit
                        problems.append(_say("no_fit", str(e)))
                    else:
                        if not remote:
                            ram -= ram_bytes
                        least = conductor.CONDUCTOR_MIN_SPEED if m.conductor else conductor.AGENT_MIN_SPEED
                        if speed < least:
                            warnings.append(_say("slow", f"about {speed:.1f} tokens/s (under {least:g})"))
                        if not remote and have is not None and not have(entry):
                            download = float(entry.get("file_gib") or 0)
                        elif remote and _downloaded(entry, group, have) is False:
                            download = float(entry.get("file_gib") or 0)
                if m.conductor and not conductor.can_conduct(entry):
                    warnings.append(_say("cannot_conduct", f"{name} may not ask the others (tool calls)"))
        members.append({
            "name": m.name, "role": m.role or "", "label": m.label, "conductor": m.conductor,
            "model": m.model, "model_name": name, "gpu": m.gpu,
            "gpus": [x.name for x in group], "here": not remote,
            "pc": (pcs.get(d.rpc, d.rpc) if remote else "this PC") if d is not None else "this PC",
            "speed": round(speed, 1), "think": bool(m.think), "see": bool(m.see),
            "file_gib": file_gib, "download_gib": round(download, 1), "ram_gib": round(ram_bytes / GIB, 1),
            "problems": problems, "warnings": warnings,
        })
    choices = cards_choices(devices, entries, host, context, profile, make_plan, have, base, auto_video, seats, cache)
    ok = not any(m["problems"] for m in members)
    return {"manual": True, "members": members, "delegate": team.delegate, "error": None, "error_code": None,
            "ok": ok, "better": [], "choices": choices}


def cards_choices(devices: list[Device], entries: list[dict], host: Host, context: int,
                  profile: Callable[[dict], object], make_plan: Callable,
                  have: Callable[[dict], bool] | None = None, base: str | None = None,
                  auto_video: Callable | None = None, extra: dict[str, list[Device]] | None = None,
                  cache: ChoiceCache | None = None) -> dict:
    """The models each seat can take, by its ``gpu`` (``seat_key``): each of this PC's cards alone, each other
    PC that runs models itself, and the ``extra`` seats (cards a team joins)."""
    seats: dict[str, list[Device]] = {}
    for d in devices:
        if not d.is_remote:
            seats[seat_key([d])] = [d]
    for d in devices:
        if d.is_remote and d.rpc_serve:
            seats.setdefault(seat_key([d]), [x for x in devices if x.is_remote and x.rpc == d.rpc])
    for key, seat in (extra or {}).items():
        seats.setdefault(key, seat)
    out = {}
    for key, seat in seats.items():
        one = len(seat) == 1 or seat[0].is_remote
        out[key] = {"gpus": [d.name for d in seat], "here": not seat[0].is_remote,
                    "llm": llm_choices(seat, entries, host, context, profile, make_plan, have, cache),
                    "image": media_choices(seat, "image", base, auto_video) if one else [],
                    "video": media_choices(seat, "video", base, auto_video) if one else []}
    return out


def team_error(e: Exception, choices: dict | None = None) -> dict:
    """A team file that does not read, as ``state``'s ``team``: why, with a code the app says in its words."""
    text = str(e)
    if "conductor" in text and "needs" in text:
        code = "no_conductor"
    elif "at least one agent" in text:
        code = "no_agent"
    elif "same gpu" in text:
        code = "same_card"
    else:
        code = "bad_file"
    return {"manual": True, "members": [], "error": text, "error_code": code, "ok": False, "better": [], "choices": choices or {}}
