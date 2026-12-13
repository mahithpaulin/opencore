from __future__ import annotations

import json
import signal
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Generic, Iterator, TypeVar

from agent.domain import AgentState


T = TypeVar("T")


class RecoveryError(RuntimeError):
    pass


class CorruptStateError(RecoveryError):
    pass


class ShutdownRequested(RecoveryError):
    pass


@dataclass(frozen=True, slots=True)
class RecoveredValue(Generic[T]):
    value: T
    source: str
    recovered: bool


def backoff_delay(
    attempt: int,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
) -> float:
    if attempt < 1:
        raise ValueError("attempt must be at least one")
    if base_delay_seconds < 0:
        raise ValueError("base_delay_seconds cannot be negative")
    if max_delay_seconds < 0:
        raise ValueError("max_delay_seconds cannot be negative")
    return min(base_delay_seconds * (2 ** (attempt - 1)), max_delay_seconds)


def retry_with_backoff(
    operation: Callable[[], T],
    attempts: int = 3,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    exceptions: tuple[type[BaseException], ...] | type[BaseException] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> T:
    if attempts < 1:
        raise ValueError("attempts must be at least one")
    retry_exceptions = (
        (exceptions,) if isinstance(exceptions, type) else tuple(exceptions)
    )
    for attempt in range(1, attempts + 1):
        try:
            return operation()
        except retry_exceptions as exc:
            if attempt >= attempts:
                raise
            delay = backoff_delay(attempt, base_delay_seconds, max_delay_seconds)
            if on_retry is not None:
                on_retry(exc, attempt, delay)
            if delay:
                sleep(delay)
    raise RecoveryError("retry operation did not complete")


def retry_with_exponential_backoff(
    operation: Callable[[], T],
    attempts: int = 3,
    base_delay_seconds: float = 1.0,
    max_delay_seconds: float = 30.0,
    exceptions: tuple[type[BaseException], ...] | type[BaseException] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
    on_retry: Callable[[BaseException, int, float], None] | None = None,
) -> T:
    return retry_with_backoff(
        operation,
        attempts=attempts,
        base_delay_seconds=base_delay_seconds,
        max_delay_seconds=max_delay_seconds,
        exceptions=exceptions,
        sleep=sleep,
        on_retry=on_retry,
    )


def _backup_path(path: Path) -> Path:
    suffix = path.suffix
    return path.with_suffix(suffix + ".bak") if suffix else path.with_suffix(".bak")


def _read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_json_with_fallback(
    path: Path | str,
    backup_path: Path | str | None = None,
    fallback: Any | Callable[[], Any] | None = None,
) -> RecoveredValue[Any]:
    primary = Path(path)
    secondary = Path(backup_path) if backup_path is not None else _backup_path(primary)
    try:
        value = _read_json(primary)
        return RecoveredValue(value=value, source="primary", recovered=False)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        pass
    try:
        value = _read_json(secondary)
        return RecoveredValue(value=value, source="backup", recovered=True)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        pass
    if fallback is not None:
        value = fallback() if callable(fallback) else fallback
        return RecoveredValue(value=value, source="fallback", recovered=True)
    raise CorruptStateError(f"no recoverable state found for {primary}")


def recover_corrupt_state(
    path: Path | str,
    backup_path: Path | str | None = None,
    fallback: Any | Callable[[], Any] | None = None,
) -> Any:
    return load_json_with_fallback(path, backup_path, fallback).value


def load_agent_state_with_fallback(
    path: Path | str,
    backup_path: Path | str | None = None,
    fallback_state: AgentState | Callable[[], AgentState] | None = None,
) -> RecoveredValue[AgentState]:
    primary = Path(path)
    secondary = Path(backup_path) if backup_path is not None else _backup_path(primary)
    try:
        raw = _read_json(primary)
        state = AgentState.from_dict(raw)
        return RecoveredValue(value=state, source="primary", recovered=False)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        pass
    try:
        raw = _read_json(secondary)
        state = AgentState.from_dict(raw)
        return RecoveredValue(value=state, source="backup", recovered=True)
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError):
        pass
    if fallback_state is not None:
        state = fallback_state() if callable(fallback_state) else fallback_state
        return RecoveredValue(value=state, source="fallback", recovered=True)
    raise CorruptStateError(f"no recoverable agent state found for {primary}")


def recover_agent_state(
    path: Path | str,
    backup_path: Path | str | None = None,
    fallback_state: AgentState | Callable[[], AgentState] | None = None,
) -> AgentState:
    return load_agent_state_with_fallback(path, backup_path, fallback_state).value


class ShutdownFlag:
    def __init__(self) -> None:
        self._event = threading.Event()
        self._previous_handlers: dict[int, Any] = {}
        self._handler: Callable[[int, Any], None] | None = None

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    @property
    def is_set(self) -> bool:
        return self._event.is_set()

    def request(self, signum: int | None = None, frame: Any = None) -> None:
        self._event.set()

    def clear(self) -> None:
        self._event.clear()

    def wait(self, timeout: float | None = None) -> bool:
        return self._event.wait(timeout)

    def raise_if_requested(self) -> None:
        if self._event.is_set():
            raise ShutdownRequested("shutdown requested")

    def _normalize_signals(
        self,
        signals: int | str | Iterable[int | str],
    ) -> tuple[int, ...]:
        if isinstance(signals, int):
            values: Iterable[int | str] = (signals,)
        elif isinstance(signals, str):
            values = (signals,)
        else:
            values = signals
        result: list[int] = []
        for value in values:
            if isinstance(value, str):
                resolved = getattr(signal, value.upper(), None)
                if not isinstance(resolved, int):
                    raise ValueError(f"unknown signal: {value}")
                number = resolved
            else:
                number = int(value)
            if number not in result:
                result.append(number)
        return tuple(result)

    def install(
        self,
        signals: int | str | Iterable[int | str] = (signal.SIGINT, signal.SIGTERM),
    ) -> None:
        if self._previous_handlers:
            return
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError("signal handlers can only be installed in the main thread")
        numbers = self._normalize_signals(signals)
        handler = self._handle_signal
        self._handler = handler
        try:
            for number in numbers:
                self._previous_handlers[number] = signal.getsignal(number)
                signal.signal(number, handler)
        except (OSError, RuntimeError, ValueError):
            self.restore()
            raise

    def _handle_signal(self, signum: int, frame: Any) -> None:
        self.request(signum, frame)

    def restore(self) -> None:
        if not self._previous_handlers:
            self._handler = None
            return
        for number, previous in self._previous_handlers.items():
            current = signal.getsignal(number)
            if current == self._handler:
                signal.signal(number, previous)
        self._previous_handlers.clear()
        self._handler = None

    def __enter__(self) -> ShutdownFlag:
        self.install()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.restore()


@contextmanager
def shutdown_scope(
    flag: ShutdownFlag | None = None,
    signals: int | str | Iterable[int | str] = (signal.SIGINT, signal.SIGTERM),
) -> Iterator[ShutdownFlag]:
    controller = flag or ShutdownFlag()
    controller.install(signals)
    try:
        yield controller
    finally:
        controller.restore()


signal_safe_shutdown = shutdown_scope
