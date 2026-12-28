"""Lightweight text normalization helpers."""

from __future__ import annotations

import re

_WHITESPACE_RE = re.compile(r"\s+")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """Strip control characters and collapse redundant whitespace."""
    if not isinstance(text, str):
        return ""
    cleaned = _CONTROL_CHARS_RE.sub(" ", text)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()
