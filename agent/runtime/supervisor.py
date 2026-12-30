from __future__ import annotations

import threading
import time
from typing import Any, Callable

from agent.domain import utc_now
from agent.runtime.base import ModelRuntime, RuntimeRequest, RuntimeResult


class ModelSupervisor:
    """Keeps work running through model outages.

    Unlike one-shot fallback, the supervisor is sticky: when the primary model
    (for example the Colab Qwen4 tunnel) fails or is unhealthy, requests keep
    using the fallback (DeepSeek) without retrying the dead primary on every
    request. A periodic probe promotes the primary back as soon as it is healthy
    again, so a background Colab restart is picked up automatically.

    ``on_primary_failure`` is called once per outage transition so callers can
    request a background Colab recovery without blocking the work loop.
    """

    def __init__(
        self,
        runtimes: dict[str, ModelRuntime],
        *,
        primary: str,
        fallback: str | None = None,
        probe: Callable[[str], tuple[bool, str]] | None = None,
        on_primary_failure: Callable[[str, str], None] | None = None,
        primary_retry_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        initial_down_reason: str | None = None,
    ) -> None:
        if primary not in runtimes:
            raise ValueError(f"primary runtime {primary!r} is not configured")
        if fallback is not None and fallback not in runtimes:
            raise ValueError(f"fallback runtime {fallback!r} is not configured")
        if fallback is not None and fallback == primary:
            fallback = None
        self.runtimes = dict(runtimes)
        self.primary = primary
        self.fallback = fallback
        self.probe = probe
        self.on_primary_failure = on_primary_failure
        self.primary_retry_seconds = max(1.0, float(primary_retry_seconds))
        self.clock = clock
        self.events: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._primary_down = False
        self._next_probe = 0.0
        self._last_failure_notice = float("-inf")
        self._last_reason = ""
        if initial_down_reason:
            self._mark_primary_down(initial_down_reason, source="startup")

    # -- observation ---------------------------------------------------------
    def _record(self, action: str, **metadata: Any) -> None:
        event = {"timestamp": utc_now(), "action": action, **metadata}
        with self._lock:
            self.events.append(event)
            if len(self.events) > 100:
                del self.events[: len(self.events) - 100]

    def _probe_primary(self) -> tuple[bool, str]:
        if self.probe is None:
            return True, "no health probe configured"
        try:
            ok, reason = self.probe(self.primary)
        except Exception as exc:  # noqa: BLE001
            return False, f"health probe failed: {type(exc).__name__}: {exc}"
        return bool(ok), str(reason)

    def _notify_failure(self, reason: str) -> None:
        if self.on_primary_failure is None:
            return
        now = self.clock()
        if now - self._last_failure_notice >= self.primary_retry_seconds:
            self._last_failure_notice = now
            try:
                self.on_primary_failure(self.primary, reason)
            except Exception as exc:  # noqa: BLE001
                self._record("failure_callback_error", error=f"{type(exc).__name__}: {exc}"[:300])

    def _mark_primary_down(self, reason: str, *, source: str) -> None:
        now = self.clock()
        was_down = self._primary_down
        self._primary_down = True
        self._next_probe = now + self.primary_retry_seconds
        self._last_reason = reason[:400]
        if not was_down:
            self._record(
                "primary_unhealthy",
                profile=self.primary,
                source=source,
                reason=self._last_reason,
                fallback=self.fallback,
            )
        self._notify_failure(self._last_reason)

    def _primary_available(self) -> bool:
        if not self._primary_down:
            return True
        now = self.clock()
        if now < self._next_probe:
            return False
        ok, reason = self._probe_primary()
        if not ok:
            self._next_probe = now + self.primary_retry_seconds
            self._last_reason = reason[:400]
            # Ask the background controller again on each failed retry window
            # (callers like ControlService coalesce these requests by cooldown).
            self._notify_failure(self._last_reason)
            return False
        self._primary_down = False
        self._record("primary_recovered", profile=self.primary, reason=reason[:200])
        return True

    # -- runtime protocol ----------------------------------------------------
    def check(self) -> tuple[bool, str]:
        for name in [self.primary, self.fallback]:
            if not name:
                continue
            runtime = self.runtimes.get(name)
            if runtime is None:
                continue
            try:
                ready, version = runtime.check()
            except Exception:  # noqa: BLE001
                continue
            if ready:
                return True, f"{name}: {version}" if version else name
        return False, ""

    def status(self) -> dict[str, Any]:
        with self._lock:
            events = list(self.events[-20:])
        return {
            "primary": self.primary,
            "fallback": self.fallback,
            "primary_healthy": not self._primary_down,
            "active": self.primary if not self._primary_down else (self.fallback or self.primary),
            "last_error": self._last_reason,
            "events": events,
        }

    def run(self, request: RuntimeRequest) -> RuntimeResult:
        primary_error: str | None = None
        if self._primary_available():
            result = self.runtimes[self.primary].run(request)
            if result.success:
                return result
            primary_error = result.error or "primary runtime failed"
            self._mark_primary_down(primary_error, source=request.purpose)
        if self.fallback and self.fallback != self.primary:
            event = {
                "from": self.primary,
                "to": self.fallback,
                "error": (primary_error or self._last_reason or "primary unhealthy")[:300],
                "purpose": request.purpose,
            }
            self._record(
                "fallback",
                **{key: value for key, value in event.items() if key != "from" and key != "to"},
                from_profile=self.primary,
                to_profile=self.fallback,
            )
            fallback_result = self.runtimes[self.fallback].run(request)
            if fallback_result.success:
                usage = dict(fallback_result.usage or {})
                usage["fallback"] = event
                usage["active_profile"] = self.fallback
                fallback_result.usage = usage
                return fallback_result
            if primary_error:
                return RuntimeResult(
                    success=False,
                    error=(
                        f"{self.primary} failed: {primary_error}; "
                        f"{self.fallback} failed: {fallback_result.error or 'unknown error'}"
                    ),
                    duration_seconds=fallback_result.duration_seconds,
                )
            return fallback_result
        if primary_error is not None:
            return RuntimeResult(success=False, error=primary_error)
        return RuntimeResult(success=False, error="no model runtime available")
