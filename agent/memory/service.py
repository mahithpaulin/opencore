from __future__ import annotations

import copy
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from agent.domain import MEMORY_CATEGORIES, MemoryRecord, new_id, utc_now
from agent.state import StateStore


DEFAULT_RETENTION_DAYS = {
    "identity": 3650,
    "long_term": 365,
    "working": 30,
    "goal": 365,
    "episodic": 90,
    "knowledge": 365,
}


def _parse_time(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


class MemoryService:
    def __init__(
        self,
        store: StateStore,
        retention_days: dict[str, int] | None = None,
    ) -> None:
        self.store = store
        self.retention_days = dict(DEFAULT_RETENTION_DAYS)
        if retention_days:
            self.retention_days.update(
                {str(key): int(value) for key, value in retention_days.items()}
            )

    def remember(
        self,
        category: str,
        content: str,
        confidence: str = "unverified",
        source: str = "",
        metadata: dict[str, Any] | None = None,
        record_id: str | None = None,
        ttl_days: int | None = None,
    ) -> MemoryRecord:
        if category not in MEMORY_CATEGORIES:
            raise ValueError(f"invalid memory category: {category}")
        if not content.strip():
            raise ValueError("memory content cannot be empty")
        created = utc_now()
        expires_at = None
        retention = self.retention_days.get(category, 365)
        days = retention if ttl_days is None else max(1, int(ttl_days))
        expires_at = (
            datetime.now(timezone.utc) + timedelta(days=days)
        ).isoformat(timespec="seconds").replace("+00:00", "Z")
        candidate = MemoryRecord(
            id=record_id or new_id("memory"),
            category=category,
            content=content.strip(),
            confidence=confidence,
            source=source.strip(),
            metadata=copy.deepcopy(metadata or {}),
            created_at=created,
            updated_at=created,
            expires_at=expires_at,
        )

        def mutate(state):
            for existing in state.memory:
                if existing.content_hash == candidate.content_hash:
                    existing.metadata.update(candidate.metadata)
                    existing.updated_at = utc_now()
                    return existing
            state.memory.append(candidate)
            return candidate

        return self.store.mutate(mutate)

    def remember_once(
        self,
        key: str,
        category: str,
        content: str,
        confidence: str = "unverified",
        source: str = "",
        metadata: dict[str, Any] | None = None,
        ttl_days: int | None = None,
    ) -> MemoryRecord:
        merged = dict(metadata or {})
        merged["key"] = key

        def mutate(state):
            for existing in state.memory:
                if existing.metadata.get("key") == key:
                    return existing
            candidate = MemoryRecord(
                id=new_id("memory"),
                category=category,
                content=content.strip(),
                confidence=confidence,
                source=source.strip(),
                metadata=merged,
                expires_at=(
                    datetime.now(timezone.utc)
                    + timedelta(days=self.retention_days.get(category, 365) if ttl_days is None else max(1, int(ttl_days)))
                )
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
            )
            state.memory.append(candidate)
            return candidate

        return self.store.mutate(mutate)

    def update(
        self,
        record_id: str,
        content: str | None = None,
        confidence: str | None = None,
        metadata: dict[str, Any] | None = None,
        source: str | None = None,
    ) -> MemoryRecord:
        def mutate(state):
            for existing in state.memory:
                if existing.id != record_id:
                    continue
                if content is not None:
                    existing.content = content.strip()
                if confidence is not None:
                    existing.confidence = confidence
                if metadata is not None:
                    existing.metadata.update(copy.deepcopy(metadata))
                if source is not None:
                    existing.source = source.strip()
                existing.updated_at = utc_now()
                existing.version += 1
                return existing
            raise KeyError(record_id)

        return self.store.mutate(mutate)

    def search(
        self,
        query: str = "",
        category: str | None = None,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        if limit < 1:
            return []
        needle = query.casefold().strip()
        values = [
            record
            for record in self.store.load().memory
            if category is None or record.category == category
        ]
        if needle:
            values = [
                record
                for record in values
                if needle in record.content.casefold()
                or needle in record.source.casefold()
                or needle in str(record.metadata).casefold()
            ]
        values.sort(key=lambda item: item.updated_at, reverse=True)
        return values[:limit]

    def identity(self) -> list[MemoryRecord]:
        return self.search(category="identity", limit=100)

    def prune(self) -> int:
        now = datetime.now(timezone.utc)

        def mutate(state):
            keep: list[MemoryRecord] = []
            removed = 0
            for record in state.memory:
                expires = _parse_time(record.expires_at)
                if expires is not None and expires <= now:
                    removed += 1
                    continue
                keep.append(record)
            state.memory = keep
            return removed

        return self.store.mutate(mutate)

    def context(
        self,
        categories: Iterable[str] = ("identity", "goal", "long_term", "working"),
        limit_per_category: int = 12,
    ) -> str:
        sections: list[str] = []
        for category in categories:
            records = self.search(category=category, limit=limit_per_category)
            if not records:
                continue
            lines = [f"{category.upper()} MEMORY"]
            for record in records:
                lines.append(
                    f"- [{record.confidence}] {record.content} (source: {record.source or 'internal'})"
                )
            sections.append("\n".join(lines))
        return "\n\n".join(sections)
