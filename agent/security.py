from __future__ import annotations

import os
import re
from typing import Any


SENSITIVE_KEY = re.compile(
    r"(token|secret|password|passwd|authorization|credential|api[_-]?key|private[_-]?key)",
    re.IGNORECASE,
)
SECRET_PATTERNS = (
    re.compile(r"gh[pousr]_[A-Za-z0-9_]{20,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    # key=value / "key": "value" assignments, but only when the value is a
    # quoted literal or a long token-like literal containing a digit. This
    # still catches committed credentials while avoiding false positives on
    # ordinary code such as `token = os.environ.get("GH_TOKEN")` or
    # `fallback_token=fallback_token`.
    re.compile(
        r"""(?i)["']?(?:api[_-]?key|token|password|passwd|secret)["']?\s*[=:]\s*"""
        r"""(?:"[^"\s]{8,}"|'[^'\s]{8,}'|(?=[A-Za-z0-9+/_-]*\d)[A-Za-z0-9+/_-]{16,})"""
    ),
)


def redact_text(value: str, known_secrets: tuple[str, ...] = ()) -> str:
    result = value
    for secret in known_secrets:
        if secret and len(secret) >= 6:
            result = result.replace(secret, "[REDACTED]")
    for pattern in SECRET_PATTERNS:
        result = pattern.sub("[REDACTED]", result)
    return result


def redact(value: Any, known_secrets: tuple[str, ...] = ()) -> Any:
    if isinstance(value, dict):
        result: dict[str, Any] = {}
        for key, item in value.items():
            if SENSITIVE_KEY.search(str(key)):
                result[key] = "[REDACTED]"
            else:
                result[key] = redact(item, known_secrets)
        return result
    if isinstance(value, list):
        return [redact(item, known_secrets) for item in value]
    if isinstance(value, tuple):
        return tuple(redact(item, known_secrets) for item in value)
    if isinstance(value, str):
        return redact_text(value, known_secrets)
    return value


def contains_secret(value: str, known_secrets: tuple[str, ...] = ()) -> bool:
    for secret in known_secrets:
        if secret and len(secret) >= 6 and secret in value:
            return True
    return any(pattern.search(value) for pattern in SECRET_PATTERNS)


def environment_secrets(names: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    values: list[str] = []
    for name in names:
        value = os.environ.get(name, "")
        if value:
            values.append(value)
    return tuple(values)
