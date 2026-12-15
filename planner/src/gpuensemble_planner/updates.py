"""Whether a newer GPUEnsemble has been released, for the app's Home.

The app said nothing when a new version came out: viewers reported from 0.1.1 and 0.1.5 weeks after
newer ones were public (2026-12). ``check`` asks GitHub's public API for the latest release of the
public repository once a day (the app runs ``catalog --update`` at each start, which calls it) and keeps
the answer in ``<home>/latest-release.json``; ``notice`` reads that file only, so ``state`` never waits on
the network. Nothing about the PC is sent: one plain GET of a public page, no key. The variable
GPUENSEMBLE_NO_UPDATE_CHECK=1 turns it off.
"""

from __future__ import annotations

import datetime
import json
import os
import urllib.request
from typing import Callable

from . import __version__
from .hub import _request, home_dir

RELEASES_URL = "https://api.github.com/repos/mogurasoken-glitch/GPUEnsemble/releases/latest"
FILE = "latest-release.json"
EVERY = datetime.timedelta(hours=20)


def version_tuple(text: str) -> tuple[int, ...]:
    """``v0.1.6`` / ``0.1.6`` -> (0, 1, 6); () when it is not a version."""
    parts = text.strip().lstrip("vV").split("-", 1)[0].split(".")
    try:
        return tuple(int(p) for p in parts)
    except ValueError:
        return ()


def _path(home: str | None) -> str:
    return os.path.join(home or home_dir(), FILE)


def _read(home: str | None) -> dict | None:
    try:
        with open(_path(home), encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def check(home: str | None = None, opener: Callable = urllib.request.urlopen,
          now: datetime.datetime | None = None) -> dict | None:
    """Ask GitHub for the latest release (at most once in ``EVERY``) and keep it; None when off or it fails."""
    if os.environ.get("GPUENSEMBLE_NO_UPDATE_CHECK"):
        return None
    now = now or datetime.datetime.now(datetime.timezone.utc)
    old = _read(home)
    if old and old.get("checked"):
        try:
            if now - datetime.datetime.fromisoformat(old["checked"]) < EVERY:
                return old
        except (TypeError, ValueError):
            pass
    try:
        with opener(_request(RELEASES_URL, headers={"Accept": "application/vnd.github+json"}), timeout=10) as r:
            release = json.load(r)
    except Exception:  # noqa: BLE001 - offline, rate-limited, a proxy: Home just says nothing
        return old
    tag = str(release.get("tag_name") or "")
    if not version_tuple(tag):
        return old
    data = {"version": tag.lstrip("vV"), "url": str(release.get("html_url") or ""), "checked": now.isoformat()}
    try:
        os.makedirs(os.path.dirname(_path(home)), exist_ok=True)
        with open(_path(home), "w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass
    return data


def notice(home: str | None = None, current: str = __version__) -> dict | None:
    """``{"version", "url", "current"}`` of a release newer than this one, from the kept answer; else None."""
    data = _read(home)
    if not data or os.environ.get("GPUENSEMBLE_NO_UPDATE_CHECK"):
        return None
    latest, mine = version_tuple(str(data.get("version") or "")), version_tuple(current)
    if not latest or not mine or latest <= mine:
        return None
    url = str(data.get("url") or "")
    if not url.startswith("https://github.com/"):
        url = "https://github.com/mogurasoken-glitch/GPUEnsemble/releases/latest"
    return {"version": str(data["version"]), "url": url, "current": current}
