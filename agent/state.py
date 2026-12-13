from __future__ import annotations

import fcntl
import json
import os
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Callable, TypeVar

from agent.domain import AgentState, utc_now


T = TypeVar("T")


class StateStoreError(RuntimeError):
    pass


class StateStoreUnavailable(StateStoreError):
    pass


class CorruptStateError(StateStoreError):
    pass


class StateStore(ABC):
    @abstractmethod
    def load(self) -> AgentState:
        raise NotImplementedError

    @abstractmethod
    def mutate(self, mutator: Callable[[AgentState], T], attempts: int = 5) -> T:
        raise NotImplementedError


class LocalStateStore(StateStore):
    def __init__(self, path: Path | str, agent_id: str) -> None:
        self.path = Path(path)
        self.agent_id = agent_id
        self.lock_path = self.path.with_suffix(self.path.suffix + ".lock")

    def _read_path(self, path: Path) -> AgentState:
        if not path.exists():
            return AgentState(agent_id=self.agent_id)
        try:
            with path.open("r", encoding="utf-8") as handle:
                value = json.load(handle)
            return AgentState.from_dict(value)
        except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            raise CorruptStateError(f"cannot decode state from {path}: {exc}") from exc

    def load(self) -> AgentState:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_SH)
            return self._load_unlocked()

    def _load_unlocked(self) -> AgentState:
        try:
            return self._read_path(self.path)
        except CorruptStateError:
            backup = self.path.with_suffix(self.path.suffix + ".bak")
            if backup.exists():
                return self._read_path(backup)
            raise

    def _write(self, state: AgentState) -> None:
        payload = json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            backup = self.path.with_suffix(self.path.suffix + ".bak")
            temporary_backup = backup.with_suffix(backup.suffix + ".tmp")
            temporary_backup.write_text(self.path.read_text(encoding="utf-8"), encoding="utf-8")
            os.replace(temporary_backup, backup)
        descriptor, temporary_name = tempfile.mkstemp(
            prefix=self.path.name + ".", dir=str(self.path.parent)
        )
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.chmod(temporary_name, 0o600)
            os.replace(temporary_name, self.path)
        finally:
            if os.path.exists(temporary_name):
                os.unlink(temporary_name)

    def mutate(self, mutator: Callable[[AgentState], T], attempts: int = 5) -> T:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            try:
                state = self._load_unlocked()
                result = mutator(state)
                state.revision += 1
                state.updated_at = utc_now()
                self._write(state)
                return result
            except OSError as exc:
                raise StateStoreUnavailable(f"local state store failed: {exc}") from exc


class InMemoryStateStore(StateStore):
    def __init__(self, agent_id: str = "opencore") -> None:
        self.state = AgentState(agent_id=agent_id)

    def load(self) -> AgentState:
        return self.state

    def mutate(self, mutator: Callable[[AgentState], T], attempts: int = 5) -> T:
        result = mutator(self.state)
        self.state.revision += 1
        self.state.updated_at = utc_now()
        return result
