from __future__ import annotations

import copy
from typing import Any, Iterable

from agent.domain import Goal, new_id, utc_now
from agent.state import StateStore


class GoalService:
    def __init__(self, store: StateStore) -> None:
        self.store = store

    def seed(self, goals: Iterable[dict[str, Any]]) -> list[Goal]:
        def mutate(state):
            created: list[Goal] = []
            for item in goals:
                goal_id = str(item.get("id") or new_id("goal"))
                existing = state.goals.get(goal_id)
                if existing is not None:
                    continue
                goal = Goal(
                    id=goal_id,
                    title=str(item.get("title", "Untitled goal")).strip(),
                    description=str(item.get("description", "")).strip(),
                    priority=int(item.get("priority", 50)),
                    status=str(item.get("status", "ACTIVE")),
                    deadline=item.get("deadline"),
                    progress=int(item.get("progress", 0)),
                    completion_status=str(item.get("completion_status", "OPEN")),
                )
                state.goals[goal.id] = goal
                created.append(goal)
            return created

        return self.store.mutate(mutate)

    def create(
        self,
        title: str,
        description: str,
        priority: int = 50,
        goal_id: str | None = None,
        deadline: str | None = None,
    ) -> Goal:
        if not title.strip():
            raise ValueError("goal title cannot be empty")

        def mutate(state):
            goal = Goal(
                id=goal_id or new_id("goal"),
                title=title.strip(),
                description=description.strip(),
                priority=priority,
                deadline=deadline,
            )
            state.goals[goal.id] = goal
            return goal

        return self.store.mutate(mutate)

    def list_active(self) -> list[Goal]:
        values = [
            goal
            for goal in self.store.load().goals.values()
            if goal.status.upper() == "ACTIVE" and goal.completion_status.upper() != "COMPLETED"
        ]
        values.sort(key=lambda item: (-item.priority, item.created_at))
        return values

    def update(self, goal_id: str, **changes: Any) -> Goal:
        allowed = {
            "title",
            "description",
            "priority",
            "status",
            "deadline",
            "progress",
            "completion_status",
        }
        invalid = set(changes) - allowed
        if invalid:
            raise ValueError(f"invalid goal fields: {sorted(invalid)}")

        def mutate(state):
            goal = state.goals.get(goal_id)
            if goal is None:
                raise KeyError(goal_id)
            for key, value in changes.items():
                setattr(goal, key, copy.deepcopy(value))
            goal.updated_at = utc_now()
            return goal

        return self.store.mutate(mutate)

    def progress(self, goal_id: str, percent: int) -> Goal:
        return self.update(goal_id, progress=max(0, min(100, int(percent))))

    def complete(self, goal_id: str) -> Goal:
        return self.update(
            goal_id,
            progress=100,
            completion_status="COMPLETED",
            status="COMPLETED",
        )
