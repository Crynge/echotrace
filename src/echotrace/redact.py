"""Keeps credentials out of trace files. Traces get committed to git, so this is not optional."""

from __future__ import annotations

import re
from typing import Any

SAFE_HEADERS = {"content-type", "accept", "openai-beta", "anthropic-version", "anthropic-beta", "user-agent"}

_PATTERNS = [
    re.compile(r"sk-(?:proj-|ant-(?:api\d\d-)?)?[A-Za-z0-9_\-]{20,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{40,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\bxox[abposr]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\b(?:sk|rk)_live_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
]
_URL_SECRET = re.compile(r"([?&](?:key|api_key|apikey|token|access_token|sig)=)[^&#\s]+", re.I)


def redact_text(text: str) -> str:
    for pat in _PATTERNS:
        text = pat.sub("[REDACTED]", text)
    return _URL_SECRET.sub(r"\1[REDACTED]", text)


def redact(value: Any) -> Any:
    """Recursively redacts secrets in strings, lists and dicts."""
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(k, str) and k.lower() in {"api_key", "apikey", "password", "secret", "authorization", "x-api-key"}:
                out[k] = "[REDACTED]"
            else:
                out[k] = redact(v)
        return out
    return value


def safe_headers(headers: Any) -> dict[str, str]:
    return {k.lower(): v for k, v in dict(headers).items() if k.lower() in SAFE_HEADERS}
