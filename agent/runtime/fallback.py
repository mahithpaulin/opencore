from __future__ import annotations

import time
from typing import Any, Callable

from agent.runtime.base import RuntimeRequest, RuntimeResult


class FallbackRuntime:
    """Runs the primary runtime and fails over to a secondary one on failure.

    Used so a Colab tunnel that drops mid-shift does not end the shift empty:
    the bounded request is retried once on the fallback model.
    """

    def __init__(
        self,
        primary: Any,
        fallback: Any,
        *,
        primary_name: str = "primary",
        fallback_name: str = "fallback",
        on_fallback: Callable[[str], None] | None = None,
    ) -> None:
        self.primary = primary
        self.fallback = fallback
        self.primary_name = primary_name
        self.fallback_name = fallback_name
        self.on_fallback = on_fallback
        self.fallback_events: list[dict[str, Any]] = []

    def check(self) -> tuple[bool, str]:
        ready, version = self.primary.check()
        if ready:
            return ready, version
        return self.fallback.check()

    def run(self, request: RuntimeRequest) -> RuntimeResult:
        started = time.monotonic()
        result = self.primary.run(request)
        if result.success:
            return result
        primary_error = result.error or "primary runtime failed"
        event = {
            "from": self.primary_name,
            "to": self.fallback_name,
            "error": primary_error[:300],
            "purpose": request.purpose,
        }
        self.fallback_events.append(event)
        if self.on_fallback is not None:
            try:
                self.on_fallback(primary_error)
            except Exception:
                pass
        fallback_result = self.fallback.run(request)
        if fallback_result.success:
            usage = dict(fallback_result.usage or {})
            usage["fallback"] = event
            fallback_result.usage = usage
            fallback_result.duration_seconds = time.monotonic() - started
            return fallback_result
        return RuntimeResult(
            success=False,
            error=(
                f"{self.primary_name} failed: {primary_error}; "
                f"{self.fallback_name} failed: {fallback_result.error or 'unknown error'}"
            ),
            duration_seconds=time.monotonic() - started,
        )
