from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from agent.domain import Checkpoint, Task, bound_payload, new_id, utc_now
from agent.state import StateStore


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _parse(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class TaskService:
    def __init__(self, store: StateStore) -> None:
        self.store = store

    def create(
        self,
        title: str,
        description: str,
        priority: int = 50,
        goal_id: str | None = None,
        expected_result: str = "",
        tags: Iterable[str] | None = None,
        idempotency_key: str | None = None,
        parent_task_id: str | None = None,
        max_attempts: int = 3,
    ) -> Task:
        if not title.strip():
            raise ValueError("task title cannot be empty")
        if idempotency_key:
            for existing in self.store.load().tasks.values():
                if existing.idempotency_key == idempotency_key:
                    return existing

        def mutate(state):
            if idempotency_key:
                for existing in state.tasks.values():
                    if existing.idempotency_key == idempotency_key:
                        return existing
            timestamp = utc_now()
            task = Task(
                id=new_id("task"),
                title=title.strip(),
                description=description.strip(),
                priority=max(0, min(100, int(priority))),
                status="PENDING",
                created_at=timestamp,
                last_updated=timestamp,
                goal_id=goal_id,
                execution_history=[],
                checkpoint=None,
                expected_result=expected_result.strip(),
                tags=[str(value).strip() for value in (tags or []) if str(value).strip()],
                parent_task_id=parent_task_id,
                idempotency_key=idempotency_key,
                max_attempts=max(1, int(max_attempts)),
            )
            state.tasks[task.id] = task
            state.checkpoints[task.id] = Checkpoint(
                task_id=task.id,
                stage="created",
                data={"description": task.description, "expected_result": task.expected_result},
            )
            return task

        return self.store.mutate(mutate)

    def get(self, task_id: str) -> Task:
        task = self.store.load().tasks.get(task_id)
        if task is None:
            raise KeyError(task_id)
        return task

    def update_status(
        self,
        task_id: str,
        status: str,
        error: str | None = None,
        result_summary: str | None = None,
    ) -> Task:
        normalized = status.upper()

        def mutate(state):
            task = state.tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            task.status = normalized
            task.last_updated = utc_now()
            task.last_error = error
            if result_summary is not None:
                task.result_summary = result_summary
            task.execution_history.append(
                {
                    "timestamp": utc_now(),
                    "status": normalized,
                    "error": error,
                    "result_summary": result_summary,
                }
            )
            if normalized in {"COMPLETED", "FAILED", "CANCELLED"}:
                task.lock_owner = None
                task.lock_expires_at = None
            return task

        return self.store.mutate(mutate)

    def checkpoint(self, task_id: str, stage: str, data: dict[str, Any]) -> Checkpoint:
        def mutate(state):
            task = state.tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            checkpoint = Checkpoint(
                task_id=task_id,
                stage=stage.strip(),
                data=bound_payload(copy.deepcopy(data)),
                version=len(state.events) + 1,
            )
            state.checkpoints[task_id] = checkpoint
            task.checkpoint = checkpoint.to_dict()
            task.last_updated = utc_now()
            return checkpoint

        return self.store.mutate(mutate)

    def append_execution(self, task_id: str, event: dict[str, Any]) -> Task:
        def mutate(state):
            task = state.tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            task.execution_history.append(
                {"timestamp": utc_now(), **copy.deepcopy(event)}
            )
            task.last_updated = utc_now()
            return task

        return self.store.mutate(mutate)

    def record_delivery(
        self,
        task_id: str,
        *,
        branch: str | None = None,
        pull_request_url: str | None = None,
    ) -> Task:
        """Persist the task branch and pull request for retries and reporting."""
        def mutate(state):
            task = state.tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            if branch:
                task.branch = branch
            if pull_request_url:
                task.pull_request_url = pull_request_url
            task.last_updated = utc_now()
            return task

        return self.store.mutate(mutate)

    def claim_next(
        self,
        owner: str,
        lease_seconds: int = 900,
        now: datetime | None = None,
    ) -> Task | None:
        moment = now or _now()
        timestamp = _iso(moment)
        # Avoid writing durable state on idle polls when nothing is claimable.
        if not any(
            task.status == "PENDING"
            and (task.retry_at is None or (_parse(task.retry_at) or moment) <= moment)
            for task in self.store.load().tasks.values()
        ):
            return None

        def mutate(state):
            candidates = []
            for task in state.tasks.values():
                if task.status == "PENDING" and (
                    task.retry_at is None or (_parse(task.retry_at) or moment) <= moment
                ):
                    candidates.append(task)
            if not candidates:
                return None
            candidates.sort(key=lambda item: (-item.priority, item.created_at, item.id))
            task = candidates[0]
            task.status = "IN_PROGRESS"
            task.attempts += 1
            task.lock_owner = owner
            task.lock_expires_at = _iso(moment + timedelta(seconds=max(60, lease_seconds)))
            task.last_updated = timestamp
            task.execution_history.append(
                {
                    "timestamp": timestamp,
                    "status": "IN_PROGRESS",
                    "owner": owner,
                    "attempt": task.attempts,
                }
            )
            state.checkpoints[task.id] = Checkpoint(
                task_id=task.id,
                stage="claimed",
                data={"owner": owner, "attempt": task.attempts},
            )
            task.checkpoint = state.checkpoints[task.id].to_dict()
            return task

        return self.store.mutate(mutate)

    def recover_expired(self, now: datetime | None = None) -> list[str]:
        moment = now or _now()
        timestamp = _iso(moment)
        recovered: list[str] = []
        # Idle loop cycles call this repeatedly; only touch durable state when
        # an expired lease actually needs recovering.
        if not any(
            task.status == "IN_PROGRESS"
            and (expires := _parse(task.lock_expires_at)) is not None
            and expires <= moment
            for task in self.store.load().tasks.values()
        ):
            return []

        def mutate(state):
            for task in state.tasks.values():
                expires = _parse(task.lock_expires_at)
                if task.status != "IN_PROGRESS" or expires is None or expires > moment:
                    continue
                task.status = "PENDING" if task.attempts < task.max_attempts else "FAILED"
                task.lock_owner = None
                task.lock_expires_at = None
                task.retry_at = timestamp
                task.last_updated = timestamp
                task.last_error = "worker lease expired; task recovered"
                task.execution_history.append(
                    {
                        "timestamp": timestamp,
                        "status": task.status,
                        "reason": "lease_expired",
                    }
                )
                state.checkpoints[task.id] = Checkpoint(
                    task_id=task.id,
                    stage="recovered",
                    data={"reason": "lease_expired", "attempts": task.attempts},
                )
                task.checkpoint = state.checkpoints[task.id].to_dict()
                recovered.append(task.id)
            return recovered

        return self.store.mutate(mutate)

    def recover_owners(
        self,
        owners: Iterable[str],
        reason: str = "previous runner ended before task completion",
    ) -> list[str]:
        owner_set = {str(owner) for owner in owners if str(owner)}
        if not owner_set:
            return []
        timestamp = _iso(_now())
        recovered: list[str] = []

        def mutate(state):
            for task in state.tasks.values():
                if task.status != "IN_PROGRESS" or task.lock_owner not in owner_set:
                    continue
                previous_owner = task.lock_owner
                task.status = "PENDING" if task.attempts < task.max_attempts else "FAILED"
                task.lock_owner = None
                task.lock_expires_at = None
                task.retry_at = timestamp
                task.last_updated = timestamp
                task.last_error = reason
                task.execution_history.append(
                    {
                        "timestamp": timestamp,
                        "status": task.status,
                        "reason": reason,
                        "previous_owner": previous_owner,
                    }
                )
                state.checkpoints[task.id] = Checkpoint(
                    task_id=task.id,
                    stage="recovered",
                    data={"reason": reason, "attempts": task.attempts},
                )
                task.checkpoint = state.checkpoints[task.id].to_dict()
                recovered.append(task.id)
            return recovered

        return self.store.mutate(mutate)

    def complete(self, task_id: str, result_summary: str) -> Task:
        return self.update_status(
            task_id,
            "COMPLETED",
            result_summary=result_summary,
        )

    def fail(self, task_id: str, error: str, retryable: bool = True) -> Task:
        def mutate(state):
            task = state.tasks.get(task_id)
            if task is None:
                raise KeyError(task_id)
            task.last_updated = utc_now()
            task.last_error = error
            task.execution_history.append(
                {"timestamp": utc_now(), "status": "FAILED", "error": error}
            )
            if retryable and task.attempts < task.max_attempts:
                delay = min(3600, 60 * (2 ** max(0, task.attempts - 1)))
                task.status = "PENDING"
                task.retry_at = (
                    _now() + timedelta(seconds=delay)
                ).isoformat(timespec="seconds").replace("+00:00", "Z")
                task.lock_owner = None
                task.lock_expires_at = None
            else:
                task.status = "FAILED"
                task.lock_owner = None
                task.lock_expires_at = None
            return task

        return self.store.mutate(mutate)

    def block(self, task_id: str, reason: str) -> Task:
        return self.update_status(task_id, "BLOCKED", error=reason)

    def request_approval(self, task_id: str, reason: str) -> Task:
        return self.update_status(task_id, "WAITING_FOR_APPROVAL", error=reason)

    def cancel(self, task_id: str, reason: str) -> Task:
        return self.update_status(
            task_id,
            "CANCELLED",
            error=reason,
            result_summary=reason,
        )

    def split(
        self,
        task_id: str,
        subtasks: Iterable[dict[str, Any]],
    ) -> list[Task]:
        created: list[Task] = []

        def mutate(state):
            parent = state.tasks.get(task_id)
            if parent is None:
                raise KeyError(task_id)
            for index, item in enumerate(subtasks):
                key = item.get("idempotency_key")
                if key:
                    existing = next(
                        (
                            task
                            for task in state.tasks.values()
                            if task.idempotency_key == key
                        ),
                        None,
                    )
                    if existing is not None:
                        created.append(existing)
                        continue
                timestamp = utc_now()
                task = Task(
                    id=new_id("task"),
                    title=str(item.get("title", "Subtask")).strip(),
                    description=str(item.get("description", "")).strip(),
                    priority=int(item.get("priority", parent.priority)),
                    status="PENDING",
                    created_at=timestamp,
                    last_updated=timestamp,
                    goal_id=parent.goal_id,
                    execution_history=[],
                    checkpoint=None,
                    expected_result=str(item.get("expected_result", "")).strip(),
                    tags=[str(value) for value in item.get("tags", parent.tags)],
                    parent_task_id=parent.id,
                    idempotency_key=key,
                )
                state.tasks[task.id] = task
                state.checkpoints[task.id] = Checkpoint(
                    task_id=task.id,
                    stage="split",
                    data={"parent_task_id": parent.id, "index": index},
                )
                task.checkpoint = state.checkpoints[task.id].to_dict()
                created.append(task)
            parent.status = "BLOCKED"
            parent.last_error = f"split into {len(created)} subtasks"
            parent.last_updated = utc_now()
            parent.execution_history.append(
                {
                    "timestamp": utc_now(),
                    "status": "BLOCKED",
                    "reason": "split",
                    "subtask_ids": [task.id for task in created],
                }
            )
            return created

        return self.store.mutate(mutate)
