from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


MEMORY_CATEGORIES = frozenset(
    {
        "identity",
        "long_term",
        "working",
        "goal",
        "episodic",
        "knowledge",
    }
)
TASK_STATUSES = frozenset(
    {
        "PENDING",
        "IN_PROGRESS",
        "BLOCKED",
        "WAITING_FOR_APPROVAL",
        "COMPLETED",
        "FAILED",
        "CANCELLED",
    }
)
CONFIDENCE_LEVELS = frozenset({"verified", "assumption", "unverified", "corrected"})
TERMINAL_TASK_STATUSES = frozenset({"COMPLETED", "CANCELLED"})


def bound_payload(
    value: Any,
    *,
    max_depth: int = 6,
    max_items: int = 50,
    max_string: int = 2000,
    max_chars: int = 16000,
) -> Any:
    """Recursively bound untrusted payloads before storing them in durable state."""

    def clean(item: Any, depth: int) -> Any:
        if depth <= 0:
            return "[truncated:depth]"
        if item is None or isinstance(item, (bool, int, float)):
            return item
        if isinstance(item, str):
            if len(item) <= max_string:
                return item
            return item[:max_string] + "...[truncated]"
        if isinstance(item, dict):
            result: dict[str, Any] = {}
            for index, (key, nested) in enumerate(item.items()):
                if index >= max_items:
                    result["..."] = f"[{len(item) - max_items} more keys truncated]"
                    break
                result[str(key)[:200]] = clean(nested, depth - 1)
            return result
        if isinstance(item, (list, tuple, set)):
            items = list(item)
            result = [clean(entry, depth - 1) for entry in items[:max_items]]
            if len(items) > max_items:
                result.append(f"...[{len(items) - max_items} more items truncated]")
            return result
        return clean(str(item), depth)

    bounded = clean(value, max_depth)
    try:
        encoded = json.dumps(bounded, sort_keys=True, default=str)
    except (TypeError, ValueError):
        return {"truncated": str(bounded)[:max_chars]}
    if len(encoded) <= max_chars:
        return bounded
    return {"truncated": encoded[:max_chars]}


def trim_state(
    state: "AgentState",
    *,
    max_memory: int = 700,
    max_terminal_tasks: int = 40,
    max_reports: int = 10,
    max_notifications: int = 80,
    max_shift_runs: int = 15,
    max_events: int = 500,
) -> None:
    """Keep durable state bounded so the Git-backed snapshot stays small."""
    identity = [record for record in state.memory if record.category == "identity"]
    others = [record for record in state.memory if record.category != "identity"]
    if len(others) > max_memory:
        others = sorted(others, key=lambda item: item.updated_at)[-max_memory:]
    state.memory = identity + others

    terminal = sorted(
        (task for task in state.tasks.values() if task.status in TERMINAL_TASK_STATUSES),
        key=lambda item: item.last_updated,
    )
    excess = len(terminal) - max_terminal_tasks
    for task in terminal[: max(0, excess)]:
        state.tasks.pop(task.id, None)
        state.checkpoints.pop(task.id, None)
    live_ids = set(state.tasks)
    for key in list(state.checkpoints):
        if key not in live_ids:
            state.checkpoints.pop(key, None)

    state.reports = list(state.reports)[-max_reports:]
    state.notifications = list(state.notifications)[-max_notifications:]
    state.events = list(state.events)[-max_events:]

    runs = list(state.shift_runs.items())
    if len(runs) > max_shift_runs:
        runs.sort(key=lambda item: (item[1].status == "RUNNING", item[1].started_at))
        keep = dict(runs[-max_shift_runs:])
        # Never drop an actively running shift record.
        for run_id, run in state.shift_runs.items():
            if run.status == "RUNNING":
                keep[run_id] = run
        state.shift_runs = keep


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:16]}"


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    return hashlib.sha256(encoded).hexdigest()


@dataclass(slots=True)
class MemoryRecord:
    id: str
    category: str
    content: str
    confidence: str
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    expires_at: str | None = None
    version: int = 1

    def __post_init__(self) -> None:
        if self.category not in MEMORY_CATEGORIES:
            raise ValueError(f"invalid memory category: {self.category}")
        if self.confidence not in CONFIDENCE_LEVELS:
            raise ValueError(f"invalid confidence level: {self.confidence}")
        if not self.content.strip():
            raise ValueError("memory content cannot be empty")

    @property
    def content_hash(self) -> str:
        return canonical_hash(
            {
                "category": self.category,
                "content": self.content.strip(),
                "source": self.source,
            }
        )

    def to_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value["content_hash"] = self.content_hash
        return value

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> MemoryRecord:
        data = dict(value)
        data.pop("content_hash", None)
        return cls(**data)


@dataclass(slots=True)
class Goal:
    id: str
    title: str
    description: str
    priority: int
    status: str = "ACTIVE"
    deadline: str | None = None
    progress: int = 0
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    completion_status: str = "OPEN"

    def __post_init__(self) -> None:
        if not 0 <= self.priority <= 100:
            raise ValueError("goal priority must be between 0 and 100")
        if not 0 <= self.progress <= 100:
            raise ValueError("goal progress must be between 0 and 100")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Goal:
        return cls(**dict(value))


@dataclass(slots=True)
class Task:
    id: str
    title: str
    description: str
    priority: int
    status: str
    created_at: str
    last_updated: str
    goal_id: str | None
    execution_history: list[dict[str, Any]]
    checkpoint: dict[str, Any] | None
    expected_result: str
    attempts: int = 0
    max_attempts: int = 3
    retry_at: str | None = None
    last_error: str | None = None
    tags: list[str] = field(default_factory=list)
    parent_task_id: str | None = None
    idempotency_key: str | None = None
    lock_owner: str | None = None
    lock_expires_at: str | None = None
    result_summary: str | None = None
    branch: str | None = None
    pull_request_url: str | None = None

    def __post_init__(self) -> None:
        if self.status not in TASK_STATUSES:
            raise ValueError(f"invalid task status: {self.status}")
        if not 0 <= self.priority <= 100:
            raise ValueError("task priority must be between 0 and 100")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Task:
        return cls(**dict(value))


@dataclass(slots=True)
class ExecutionEvent:
    id: str
    category: str
    action: str
    actor: str
    timestamp: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ExecutionEvent:
        return cls(**dict(value))


@dataclass(slots=True)
class Checkpoint:
    task_id: str
    stage: str
    data: dict[str, Any]
    created_at: str = field(default_factory=utc_now)
    version: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Checkpoint:
        return cls(**dict(value))


@dataclass(slots=True)
class ShiftRun:
    id: str
    expected_shift: int
    actual_shift: int
    status: str
    started_at: str
    ended_at: str | None = None
    planned_tasks: list[str] = field(default_factory=list)
    completed_tasks: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    next_shift_plan: list[str] = field(default_factory=list)
    report_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> ShiftRun:
        return cls(**dict(value))


@dataclass(slots=True)
class Notification:
    id: str
    kind: str
    severity: str
    title: str
    body: str
    created_at: str = field(default_factory=utc_now)
    delivered_to: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> Notification:
        return cls(**dict(value))


@dataclass(slots=True)
class AgentState:
    agent_id: str
    revision: int = 1
    memory: list[MemoryRecord] = field(default_factory=list)
    goals: dict[str, Goal] = field(default_factory=dict)
    tasks: dict[str, Task] = field(default_factory=dict)
    events: list[ExecutionEvent] = field(default_factory=list)
    checkpoints: dict[str, Checkpoint] = field(default_factory=dict)
    shift_runs: dict[str, ShiftRun] = field(default_factory=dict)
    notifications: list[Notification] = field(default_factory=list)
    reports: list[dict[str, Any]] = field(default_factory=list)
    control: dict[str, Any] = field(default_factory=dict)
    updated_at: str = field(default_factory=utc_now)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "agent_id": self.agent_id,
            "revision": self.revision,
            "memory": [record.to_dict() for record in self.memory],
            "goals": {key: goal.to_dict() for key, goal in self.goals.items()},
            "tasks": {key: task.to_dict() for key, task in self.tasks.items()},
            "events": [event.to_dict() for event in self.events],
            "checkpoints": {key: checkpoint.to_dict() for key, checkpoint in self.checkpoints.items()},
            "shift_runs": {key: run.to_dict() for key, run in self.shift_runs.items()},
            "notifications": [item.to_dict() for item in self.notifications],
            "reports": list(self.reports),
            "control": dict(self.control),
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> AgentState:
        if not isinstance(value, dict) or value.get("schema_version") != 1:
            raise ValueError("unsupported state schema")
        agent_id = value.get("agent_id")
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("state is missing agent_id")
        return cls(
            agent_id=agent_id,
            revision=int(value.get("revision", 1)),
            memory=[MemoryRecord.from_dict(item) for item in value.get("memory", [])],
            goals={key: Goal.from_dict(item) for key, item in value.get("goals", {}).items()},
            tasks={key: Task.from_dict(item) for key, item in value.get("tasks", {}).items()},
            events=[ExecutionEvent.from_dict(item) for item in value.get("events", [])],
            checkpoints={
                key: Checkpoint.from_dict(item)
                for key, item in value.get("checkpoints", {}).items()
            },
            shift_runs={
                key: ShiftRun.from_dict(item)
                for key, item in value.get("shift_runs", {}).items()
            },
            notifications=[
                Notification.from_dict(item) for item in value.get("notifications", [])
            ],
            reports=list(value.get("reports", [])),
            control=dict(value.get("control", {}) or {}),
            updated_at=str(value.get("updated_at", utc_now())),
        )
