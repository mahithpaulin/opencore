from __future__ import annotations

import copy
import ipaddress
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Sequence
from urllib.parse import urlsplit, urlunsplit

from agent.config import AppConfig
from agent.domain import Goal, MemoryRecord, new_id, utc_now
from agent.state import StateStore


@dataclass(slots=True)
class ResearchNote:
    id: str
    topic: str
    findings: str
    confidence: str
    sources: list[str] = field(default_factory=list)
    hypotheses: list[str] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def summary(self) -> str:
        return self.findings

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_source(source: str) -> str | None:
    if not isinstance(source, str):
        return None
    value = source.strip()
    if not value or any(character.isspace() or ord(character) < 32 for character in value):
        return None
    try:
        parsed = urlsplit(value)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        hostname = parsed.hostname
        if not hostname:
            return None
        port = parsed.port
    except ValueError:
        return None
    host = hostname.lower().rstrip(".")
    if not host:
        return None
    if ":" in host:
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            return None
        if not address.is_global:
            return None
        host = f"[{address.compressed}]"
    else:
        try:
            host = host.encode("idna").decode("ascii")
        except UnicodeError:
            return None
        if host == "localhost" or host.endswith((".localhost", ".local", ".internal")):
            return None
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            return None
    netloc = host
    if port is not None and not (scheme == "http" and port == 80) and not (scheme == "https" and port == 443):
        netloc = f"{host}:{port}"
    return urlunsplit((scheme, netloc, parsed.path, parsed.query, ""))


def normalize_sources(sources: Iterable[str] | str | None) -> list[str]:
    if sources is None:
        return []
    values = [sources] if isinstance(sources, str) else list(sources)
    result: list[str] = []
    seen: set[str] = set()
    for source in values:
        normalized = normalize_source(source)
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append(normalized)
    return result


class ResearchService:
    def __init__(
        self,
        config: AppConfig | None = None,
        state_store: StateStore | None = None,
        interests: Sequence[str] | None = None,
        goals: Sequence[Any] | None = None,
        max_items: int = 10,
        max_prompt_chars: int = 8000,
        min_verified_sources: int = 1,
    ) -> None:
        if config is not None and not isinstance(config, AppConfig):
            if state_store is not None and not hasattr(state_store, "mutate"):
                goals = state_store
                state_store = None
            interests = list(config)
            config = None
        self.config = config
        self.state_store = state_store
        configured_interests: list[str] = []
        if config is not None:
            for repository in config.repositories:
                configured_interests.extend(repository.interests)
        self.interests = self._clean_texts(interests if interests is not None else configured_interests)
        self.goals = list(goals) if goals is not None else []
        research_config = config.research if config is not None else {}
        self.max_items = self._bounded_int(research_config.get("max_items", max_items), 1, 50, max_items)
        self.max_prompt_chars = self._bounded_int(
            research_config.get("max_prompt_chars", max_prompt_chars),
            1,
            50000,
            max_prompt_chars,
        )
        self.min_verified_sources = self._bounded_int(
            research_config.get("min_verified_sources", min_verified_sources),
            1,
            10,
            min_verified_sources,
        )

    @staticmethod
    def _bounded_int(value: Any, minimum: int, maximum: int, default: int) -> int:
        try:
            number = int(value)
        except (TypeError, ValueError):
            number = default
        return max(minimum, min(maximum, number))

    @staticmethod
    def _clean_texts(values: Iterable[Any]) -> list[str]:
        result: list[str] = []
        seen: set[str] = set()
        for value in values:
            text = str(value).strip()
            if not text or text.casefold() in seen:
                continue
            seen.add(text.casefold())
            result.append(text[:500])
        return result

    @staticmethod
    def _goal_text(goal: Any) -> str:
        if isinstance(goal, str):
            return goal.strip()
        if isinstance(goal, Goal):
            return f"{goal.title}: {goal.description}".strip()
        if isinstance(goal, dict):
            title = str(goal.get("title", "")).strip()
            description = str(goal.get("description", "")).strip()
            return f"{title}: {description}".strip(": ") if title or description else ""
        title = str(getattr(goal, "title", "")).strip()
        description = str(getattr(goal, "description", "")).strip()
        return f"{title}: {description}".strip(": ") if title or description else ""

    def _stored_goals(self) -> list[str]:
        if self.goals:
            return self._clean_texts(self._goal_text(goal) for goal in self.goals)
        if self.state_store is None:
            return []
        try:
            state = self.state_store.load()
        except Exception:
            return []
        return self._clean_texts(self._goal_text(goal) for goal in state.goals.values())

    @staticmethod
    def _tokens(value: str) -> set[str]:
        return {
            token
            for token in re.findall(r"[a-z0-9]{3,}", value.casefold())
            if token not in {"the", "and", "for", "with", "that", "this"}
        }

    def _relevant(self, values: list[str], topic: str, limit: int) -> list[str]:
        if len(values) <= limit:
            return values
        topic_tokens = self._tokens(topic)
        if not topic_tokens:
            return values[:limit]
        matching = [value for value in values if topic_tokens & self._tokens(value)]
        remaining = [value for value in values if value not in matching]
        return (matching + remaining)[:limit]

    def build_prompt(
        self,
        interests: Sequence[str] | None = None,
        goals: Sequence[Any] | None = None,
        topic: str = "",
        question: str = "",
        max_chars: int | None = None,
    ) -> str:
        bound = self.max_prompt_chars
        if max_chars is not None:
            bound = min(bound, max(1, int(max_chars)))
        interest_values = self._clean_texts(interests) if interests is not None else self.interests
        goal_values = self._clean_texts(self._goal_text(goal) for goal in goals) if goals is not None else self._stored_goals()
        subject = topic.strip() or question.strip()
        relevant_interests = self._relevant(interest_values, subject, self.max_items)
        relevant_goals = self._relevant(goal_values, subject, self.max_items)
        lines = [
            "Research the following bounded topic.",
            f"Topic: {subject or 'Relevant to the listed interests and goals'}",
        ]
        if question.strip():
            lines.append(f"Question: {question.strip()[:1000]}")
        lines.append("Relevant interests:")
        if relevant_interests:
            lines.extend(f"- {value}" for value in relevant_interests)
        else:
            lines.append("- None supplied")
        lines.append("Relevant goals:")
        if relevant_goals:
            lines.extend(f"- {value}" for value in relevant_goals)
        else:
            lines.append("- None supplied")
        lines.extend(
            [
                "Keep findings separate from hypotheses.",
                "Cite only supplied http or https sources; never invent citations.",
                "Return a concise, independently checkable synthesis.",
            ]
        )
        prompt = "\n".join(lines)
        if len(prompt) <= bound:
            return prompt
        shortened = prompt[:bound].rstrip()
        if len(shortened) == bound and shortened:
            shortened = shortened[:-1] + "…"
        return shortened

    def build_research_prompt(
        self,
        interests: Sequence[str] | None = None,
        goals: Sequence[Any] | None = None,
        topic: str = "",
        question: str = "",
        max_chars: int | None = None,
    ) -> str:
        return self.build_prompt(interests, goals, topic, question, max_chars)

    def independently_checkable(self, sources: Sequence[str]) -> bool:
        normalized = normalize_sources(sources)
        if len(normalized) < self.min_verified_sources:
            return False
        hosts = {urlsplit(url).hostname for url in normalized}
        hosts.discard("")
        return len(hosts) >= self.min_verified_sources

    def record_note(
        self,
        topic: str,
        findings: str = "",
        sources: Iterable[str] | str | None = None,
        hypotheses: Iterable[str] | None = None,
        confidence: str = "unverified",
        metadata: dict[str, Any] | None = None,
        summary: str | None = None,
    ) -> ResearchNote:
        finding_text = findings.strip() if findings else ""
        if summary and not finding_text:
            finding_text = summary.strip()
        normalized_sources = normalize_sources(sources)
        hypothesis_values = self._clean_texts(hypotheses or [])
        requested = confidence.strip().lower()
        if requested == "verified":
            resolved = "verified" if self.independently_checkable(normalized_sources) else (
                "assumption" if finding_text else "unverified"
            )
        elif requested == "assumption":
            resolved = "assumption"
        else:
            resolved = "unverified"
        note_metadata = copy.deepcopy(metadata) if metadata else {}
        note_metadata.setdefault("sources", normalized_sources)
        note_metadata.setdefault("hypotheses", hypothesis_values)
        note = ResearchNote(
            id=new_id("research"),
            topic=topic.strip(),
            findings=finding_text,
            confidence=resolved,
            sources=normalized_sources,
            hypotheses=hypothesis_values,
            metadata=note_metadata,
        )
        if self.state_store is not None:
            record = MemoryRecord(
                id=note.id,
                category="knowledge",
                content=note.findings or note.topic,
                confidence=note.confidence,
                source="research",
                metadata={
                    "topic": note.topic,
                    "sources": note.sources,
                    "hypotheses": note.hypotheses,
                    "note_metadata": note.metadata,
                },
            )
            self.state_store.mutate(lambda state: state.memory.append(record))
        return note

    def record_research(
        self,
        topic: str,
        summary: str = "",
        sources: Iterable[str] | str | None = None,
        hypotheses: Iterable[str] | None = None,
        confidence: str = "unverified",
        metadata: dict[str, Any] | None = None,
    ) -> ResearchNote:
        return self.record_note(
            topic,
            findings=summary,
            sources=sources,
            hypotheses=hypotheses,
            confidence=confidence,
            metadata=metadata,
        )
