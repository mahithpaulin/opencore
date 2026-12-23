from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigurationError(ValueError):
    pass


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigurationError(f"configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle) or {}
    if not isinstance(value, dict):
        raise ConfigurationError(f"configuration root must be a mapping: {path}")
    return value


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass(slots=True)
class ScheduleWindow:
    id: int
    start: str
    end: str
    max_runtime_minutes: int = 360
    safety_margin_minutes: int = 15

    def start_minutes(self) -> int:
        return _clock_minutes(self.start)

    def end_minutes(self) -> int:
        return _clock_minutes(self.end)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "start": self.start,
            "end": self.end,
            "max_runtime_minutes": self.max_runtime_minutes,
            "safety_margin_minutes": self.safety_margin_minutes,
        }


@dataclass(slots=True)
class Schedule:
    timezone: str
    windows: list[ScheduleWindow]
    recovery_grace_minutes: int = 60

    def to_dict(self) -> dict[str, Any]:
        return {
            "timezone": self.timezone,
            "recovery_grace_minutes": self.recovery_grace_minutes,
            "windows": [window.to_dict() for window in self.windows],
        }


@dataclass(slots=True)
class Repository:
    slug: str
    enabled: bool = True
    base_branch: str = "main"
    interests: list[str] = field(default_factory=list)
    verification_commands: list[str] = field(default_factory=list)
    auto_pull_requests: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "enabled": self.enabled,
            "base_branch": self.base_branch,
            "interests": list(self.interests),
            "verification_commands": list(self.verification_commands),
            "auto_pull_requests": self.auto_pull_requests,
        }


@dataclass(slots=True)
class AppConfig:
    root: Path
    agent_id: str
    model_provider: str
    model_id: str
    model: str
    credential_env: str
    schedule: Schedule
    repositories: list[Repository]
    raw: dict[str, Any]

    @property
    def state(self) -> dict[str, Any]:
        return dict(self.raw.get("state", {}))

    @property
    def runtime(self) -> dict[str, Any]:
        return dict(self.raw.get("runtime", {}))

    @property
    def autonomy(self) -> dict[str, Any]:
        return dict(self.raw.get("autonomy", {}))

    @property
    def github(self) -> dict[str, Any]:
        return dict(self.raw.get("github", {}))

    @property
    def notifications(self) -> dict[str, Any]:
        return dict(self.raw.get("notifications", {}))

    @property
    def research(self) -> dict[str, Any]:
        return dict(self.raw.get("research", {}))

    @property
    def memory(self) -> dict[str, Any]:
        return dict(self.raw.get("memory", {}))

    @property
    def models(self) -> dict[str, Any]:
        return dict(self.raw.get("models", {}))


def _clock_minutes(value: str) -> int:
    try:
        hour_text, minute_text = value.split(":", 1)
        hour = int(hour_text)
        minute = int(minute_text)
    except (AttributeError, ValueError) as exc:
        raise ConfigurationError(f"invalid UTC clock value: {value}") from exc
    if not 0 <= hour <= 24 or not 0 <= minute <= 59 or hour == 24 and minute != 0:
        raise ConfigurationError(f"invalid UTC clock value: {value}")
    return hour * 60 + minute


def load_schedule(path: Path) -> Schedule:
    raw = _read_yaml(path)
    timezone = str(raw.get("timezone", "UTC"))
    if timezone != "UTC":
        raise ConfigurationError("OpenCore currently requires schedule timezone UTC")
    windows: list[ScheduleWindow] = []
    for item in raw.get("shifts", []):
        window = ScheduleWindow(
            id=int(item["id"]),
            start=str(item["start"]),
            end=str(item["end"]),
            max_runtime_minutes=int(item.get("max_runtime_minutes", 360)),
            safety_margin_minutes=int(item.get("safety_margin_minutes", 15)),
        )
        if window.start_minutes() >= window.end_minutes():
            raise ConfigurationError(f"invalid shift window: {window.id}")
        windows.append(window)
    if len(windows) != 4:
        raise ConfigurationError("exactly four shift windows are required")
    return Schedule(
        timezone=timezone,
        windows=sorted(windows, key=lambda item: item.start_minutes()),
        recovery_grace_minutes=int(raw.get("recovery_grace_minutes", 60)),
    )


def load_repositories(path: Path) -> list[Repository]:
    raw = _read_yaml(path)
    repositories: list[Repository] = []
    for item in raw.get("repositories", []):
        slug = str(item.get("slug", ""))
        if "/" not in slug:
            raise ConfigurationError(f"repository slug must be owner/name: {slug}")
        repositories.append(
            Repository(
                slug=slug,
                enabled=bool(item.get("enabled", True)),
                base_branch=str(item.get("base_branch", "main")),
                interests=[str(value) for value in item.get("interests", [])],
                verification_commands=[str(value) for value in item.get("verification_commands", [])],
                auto_pull_requests=bool(item.get("auto_pull_requests", False)),
            )
        )
    return repositories


def load_config(root: Path | str) -> AppConfig:
    project_root = Path(root).resolve()
    agent_raw = _read_yaml(project_root / "config" / "agent.yaml")
    schedule = load_schedule(project_root / "config" / "schedule.yaml")
    repositories = load_repositories(project_root / "config" / "repositories.yaml")
    identity = agent_raw.get("identity", {})
    model = agent_raw.get("model", {})
    provider = str(model.get("provider", "opencode"))
    model_id = str(model.get("id", "deepseek-v4.1-flash-free"))
    full_model = os.environ.get("OPENCORE_MODEL") or os.environ.get("OPENCODE_MODEL")
    full_model = full_model or f"{provider}/{model_id}"
    agent_id = str(identity.get("id", "opencore"))
    if not agent_id:
        raise ConfigurationError("agent identity id cannot be empty")
    merged = _merge(agent_raw, {"schedule": schedule.to_dict()})
    return AppConfig(
        root=project_root,
        agent_id=agent_id,
        model_provider=provider,
        model_id=model_id,
        model=full_model,
        credential_env=str(model.get("credential_env", "OPENCODE_API_KEY")),
        schedule=schedule,
        repositories=repositories,
        raw=merged,
    )
