from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(slots=True)
class RuntimeResult:
    success: bool
    text: str = ""
    structured: dict[str, Any] | None = None
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    duration_seconds: float = 0.0


@dataclass(slots=True)
class RuntimeRequest:
    prompt: str
    workspace: str
    timeout_seconds: int
    purpose: str = "task"


class ModelRuntime(Protocol):
    def run(self, request: RuntimeRequest) -> RuntimeResult:
        raise NotImplementedError

    def check(self) -> tuple[bool, str]:
        raise NotImplementedError
