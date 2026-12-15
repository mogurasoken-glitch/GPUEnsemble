"""Answering without reasoning first, on any model's chat template.

``OFF`` asks for no thinking in both dialects: ``enable_thinking`` is Qwen's switch, ``reasoning_effort``
gpt-oss's, and most templates ignore the one they do not know. Qwen4's template does not: given both it raises
"Conflicting thinking settings: enable_thinking=false with reasoning_effort=low" and llama-server answers HTTP 500
(measured on the E5 with Qwen4-35B-A3B, 2026-12-11: every request of Aria failed). ``send`` therefore retries
such a refusal once with ``enable_thinking`` alone and remembers the server, so later requests go out that way
at once."""

from __future__ import annotations

import re
from typing import Callable, TypeVar

T = TypeVar("T")

OFF = {"chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}}
REFUSAL = re.compile(r"thinking|reasoning", re.IGNORECASE)  # in the error text of a template that refused OFF

_strict: set[str] = set()  # servers whose template refused both switches together


def without_effort(body: dict) -> dict | None:
    """``body`` without ``reasoning_effort`` where it also sets ``enable_thinking``, else None (nothing to drop)."""
    kwargs = body.get("chat_template_kwargs")
    if not isinstance(kwargs, dict) or "reasoning_effort" not in kwargs or "enable_thinking" not in kwargs:
        return None
    return {**body, "chat_template_kwargs": {k: v for k, v in kwargs.items() if k != "reasoning_effort"}}


def refused(status: int, text: str) -> bool:
    """Whether an error answer is a template refusing the two thinking switches together."""
    return status in (400, 500) and bool(REFUSAL.search(text or ""))


def send(server: str, body: dict, call: Callable[[dict], T], refusal: Callable[[Exception], bool]) -> T:
    """``call(body)``; when ``refusal`` says the error is the template's, once more without ``reasoning_effort``."""
    lite = without_effort(body)
    if lite is not None and server in _strict:
        return call(lite)
    try:
        return call(body)
    except Exception as e:  # noqa: BLE001 - only a refusal is retried, the rest is raised as it was
        if lite is None or not refusal(e):
            raise
        out = call(lite)
        _strict.add(server)
        return out


def urllib_refusal(e: Exception) -> bool:
    """``refusal`` for urllib: an HTTPError whose body names thinking or reasoning (the body is kept readable)."""
    import io
    import urllib.error
    if not isinstance(e, urllib.error.HTTPError):
        return False
    try:
        raw = e.read()
    except Exception:  # noqa: BLE001
        return False
    e.fp = io.BytesIO(raw)  # so that whoever catches it later can still read it
    return refused(e.code, raw.decode("utf-8", "replace"))
