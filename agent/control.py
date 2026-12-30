from __future__ import annotations

import hashlib
import os
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any

from agent.config import AppConfig
from agent.domain import utc_now
from agent.state import StateStore


CONTROL_PROFILE_KEY = "model_profile"
HANDLED_COMMANDS_KEY = "handled_commands"
HANDLED_COMMAND_LIMIT = 200
PENDING_REPLIES_KEY = "pending_replies"
PENDING_REPLY_LIMIT = 50
PENDING_REPLY_MAX_ATTEMPTS = 5
PENDING_REPLY_BACKOFF_BASE_SECONDS = 60
PENDING_REPLY_BACKOFF_MAX_SECONDS = 3600
HEALTH_TIMEOUT_SECONDS = 10.0
COMMAND_NAMES = {"model": "model", "models": "model", "use": "model", "status": "status", "help": "help"}


class ControlError(ValueError):
    pass


@dataclass(slots=True)
class ModelChoice:
    profile: str
    model: str
    credential_env: str
    label: str
    extra_env: tuple[str, ...] = field(default_factory=tuple)
    downgraded: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "model": self.model,
            "credential_env": self.credential_env,
            "label": self.label,
            "downgraded": self.downgraded,
            "reason": self.reason,
        }


@dataclass(slots=True)
class ModelPlan:
    primary: ModelChoice
    fallback: ModelChoice | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary": self.primary.to_dict(),
            "fallback": self.fallback.to_dict() if self.fallback else None,
        }


def parse_command(text: str) -> tuple[str, str] | None:
    """Parse a control command from phone-friendly text.

    Accepted forms start with a slash, e.g. ``/model colab``, ``/status``.
    Returns ``(command, argument)`` or ``None`` when the text is a normal task.
    """
    stripped = (text or "").strip()
    if not stripped.startswith("/"):
        return None
    first_line = stripped.splitlines()[0].strip()
    name_part, _, rest = first_line[1:].partition(" ")
    raw_name = name_part.strip().lower()
    command = COMMAND_NAMES.get(raw_name)
    if command is None:
        return None
    argument = rest.strip().lower()
    return command, argument


def issue_command_key(number: int, text: str) -> str:
    digest = hashlib.sha256((text or "").strip().encode("utf-8")).hexdigest()[:12]
    return f"issue-{number}:{digest}"


def _header_safe(value: str) -> str:
    return " ".join(str(value).split())[:300]


def _as_utc(value: Any) -> datetime:
    if isinstance(value, datetime):
        parsed = value
    else:
        text = str(value).strip() if value is not None else utc_now()
        try:
            parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            parsed = datetime.now(timezone.utc)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _iso(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


class ControlService:
    """Durable model-profile control shared by the inbox and the shift runner."""

    def __init__(self, store: StateStore, config: AppConfig) -> None:
        self.store = store
        self.config = config

    # -- profile definitions -------------------------------------------------
    def _models_config(self) -> dict[str, Any]:
        return dict(self.config.models or {})

    def default_profile(self) -> str:
        value = str(self._models_config().get("default_profile", "auto")).strip().lower()
        return value or "auto"

    def fallback_profile(self) -> str:
        value = str(self._models_config().get("fallback_profile", "deepseek")).strip().lower()
        return value or "deepseek"

    def profiles(self) -> dict[str, Any]:
        raw = self._models_config().get("profiles", {})
        return dict(raw) if isinstance(raw, dict) else {}

    def available_profiles(self) -> list[str]:
        return ["auto", *self.profiles().keys()]

    def _alias_map(self) -> dict[str, str]:
        mapping: dict[str, str] = {"auto": "auto"}
        for name, spec in self.profiles().items():
            mapping[name.lower()] = name
            if isinstance(spec, dict):
                for alias in spec.get("aliases", []) or []:
                    mapping[str(alias).strip().lower()] = name
        return mapping

    def normalize_profile(self, value: str) -> str | None:
        return self._alias_map().get((value or "").strip().lower())

    # -- state ---------------------------------------------------------------
    def current_profile(self) -> str:
        control = self.store.load().control or {}
        stored = str(control.get(CONTROL_PROFILE_KEY, "")).strip().lower()
        if stored and (stored == "auto" or stored in self.profiles()):
            return stored
        return self.default_profile()

    def set_profile(self, profile: str, *, by: str = "machine") -> str:
        canonical = self.normalize_profile(profile)
        if canonical is None:
            raise ControlError(f"unknown model profile: {profile}")
        timestamp = utc_now()

        def mutate(state):
            state.control[CONTROL_PROFILE_KEY] = canonical
            state.control["model_profile_updated_at"] = timestamp
            state.control["model_profile_updated_by"] = _header_safe(by)
            return canonical

        return self.store.mutate(mutate)

    def queue_reply(
        self,
        key: str,
        issue_number: int,
        body: str,
        *,
        repo: str = "",
    ) -> dict[str, Any]:
        """Persist an intended issue reply before any delivery attempt.

        Queueing is idempotent: an existing entry keeps its attempt count and
        backoff schedule so replaying a command cannot reset or duplicate it.
        """
        entry = {
            "key": key,
            "issue_number": int(issue_number),
            "repo": repo,
            "body": body[:4000],
            "created_at": utc_now(),
            "attempts": 0,
            "last_attempt_at": "",
            "next_attempt_at": "",
            "last_error": "",
        }

        def mutate(state):
            pending = dict(state.control.get(PENDING_REPLIES_KEY, {}) or {})
            existing = pending.get(key)
            if isinstance(existing, dict):
                return dict(existing)
            pending[key] = entry
            if len(pending) > PENDING_REPLY_LIMIT:
                ordered = sorted(
                    pending.items(),
                    key=lambda item: str(item[1].get("created_at", "")),
                )
                pending = dict(ordered[-PENDING_REPLY_LIMIT:])
            state.control[PENDING_REPLIES_KEY] = pending
            return dict(entry)

        return self.store.mutate(mutate)

    def pending_replies(self, repo: str = "") -> list[dict[str, Any]]:
        pending = self.store.load().control.get(PENDING_REPLIES_KEY, {}) or {}
        entries: list[dict[str, Any]] = []
        if isinstance(pending, dict):
            for value in pending.values():
                if not isinstance(value, dict):
                    continue
                item_repo = str(value.get("repo", ""))
                if repo and item_repo and item_repo != repo:
                    continue
                entries.append(dict(value))
        entries.sort(key=lambda item: str(item.get("created_at", "")))
        return entries

    def due_pending_replies(
        self,
        repo: str = "",
        *,
        now: Any = None,
    ) -> list[dict[str, Any]]:
        """Return pending replies whose backoff has elapsed and attempts remain."""
        current = _as_utc(now)
        due: list[dict[str, Any]] = []
        for entry in self.pending_replies(repo):
            attempts = int(entry.get("attempts", 0) or 0)
            if attempts >= PENDING_REPLY_MAX_ATTEMPTS:
                continue
            next_attempt_raw = str(entry.get("next_attempt_at", "") or "")
            if next_attempt_raw:
                try:
                    next_attempt = _as_utc(next_attempt_raw)
                except (ValueError, TypeError):
                    next_attempt = current
                if next_attempt > current:
                    continue
            due.append(entry)
        return due

    def mark_reply_delivered(self, key: str) -> None:
        """Remove a pending reply only after delivery was confirmed (HTTP 2xx)."""
        self.clear_reply(key)

    def mark_reply_failed(
        self,
        key: str,
        *,
        error: str = "",
        now: Any = None,
    ) -> dict[str, Any]:
        """Record a failed delivery attempt with bounded attempts and backoff."""
        current = _as_utc(now)

        def mutate(state):
            pending = dict(state.control.get(PENDING_REPLIES_KEY, {}) or {})
            entry = pending.get(key)
            if not isinstance(entry, dict):
                return {"key": key, "attempts": 0, "retained": False, "dropped": False}
            attempts = int(entry.get("attempts", 0) or 0) + 1
            if attempts >= PENDING_REPLY_MAX_ATTEMPTS:
                pending.pop(key, None)
                if pending:
                    state.control[PENDING_REPLIES_KEY] = pending
                else:
                    state.control.pop(PENDING_REPLIES_KEY, None)
                return {"key": key, "attempts": attempts, "retained": False, "dropped": True}
            delay = min(
                PENDING_REPLY_BACKOFF_MAX_SECONDS,
                PENDING_REPLY_BACKOFF_BASE_SECONDS * (2 ** max(0, attempts - 1)),
            )
            updated = dict(entry)
            updated["attempts"] = attempts
            updated["last_attempt_at"] = _iso(current)
            updated["next_attempt_at"] = _iso(current + timedelta(seconds=delay))
            updated["last_error"] = _header_safe(error)
            pending[key] = updated
            state.control[PENDING_REPLIES_KEY] = pending
            return {"key": key, "attempts": attempts, "retained": True, "dropped": False}

        return self.store.mutate(mutate)

    def clear_reply(self, key: str) -> None:
        def mutate(state):
            pending = dict(state.control.get(PENDING_REPLIES_KEY, {}) or {})
            pending.pop(key, None)
            if pending:
                state.control[PENDING_REPLIES_KEY] = pending
            else:
                state.control.pop(PENDING_REPLIES_KEY, None)

        self.store.mutate(mutate)

    # -- health --------------------------------------------------------------
    def probe(self, profile: str, timeout: float = HEALTH_TIMEOUT_SECONDS) -> tuple[bool, str]:
        spec = self.profiles().get(profile)
        if not isinstance(spec, dict):
            return False, f"profile {profile!r} is not configured"
        base_url_env = str(spec.get("base_url_env", "")).strip()
        credential_env = str(spec.get("credential_env", "")).strip()
        if not base_url_env:
            return True, "no health endpoint configured"
        base_url = os.environ.get(base_url_env, "").strip().rstrip("/")
        if not base_url:
            return False, f"{base_url_env} is not set"
        key = os.environ.get(credential_env, "").strip() if credential_env else ""
        health_path = str(spec.get("health_path", "/models")).strip() or "/models"
        if not health_path.startswith("/"):
            health_path = "/" + health_path
        request = urllib.request.Request(
            base_url + health_path,
            headers={"Authorization": f"Bearer {key}"},
            method="GET",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                status = int(getattr(response, "status", 0) or 0)
        except urllib.error.HTTPError as exc:
            return False, f"health check returned HTTP {exc.code}"
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            return False, f"health check failed: {type(exc).__name__}: {str(exc)[:160]}"
        if 200 <= status < 300:
            return True, "healthy"
        return False, f"health check returned HTTP {status}"

    # -- resolution ----------------------------------------------------------
    def _choice(self, profile: str, *, downgraded: bool = False, reason: str = "") -> ModelChoice:
        if profile == "auto":
            profile = self.default_profile()
            if profile == "auto":
                profile = self.fallback_profile()
        spec = self.profiles().get(profile)
        if not isinstance(spec, dict):
            raise ControlError(f"model profile {profile!r} is missing from config/agent.yaml")
        credential_env = str(spec.get("credential_env", self.config.credential_env)).strip()
        extra: list[str] = []
        base_url_env = str(spec.get("base_url_env", "")).strip()
        if base_url_env:
            extra.append(base_url_env)
        if credential_env:
            extra.append(credential_env)
        return ModelChoice(
            profile=profile,
            model=str(spec.get("model", self.config.model)).strip(),
            credential_env=credential_env or self.config.credential_env,
            label=str(spec.get("label", profile)),
            extra_env=tuple(dict.fromkeys(extra)),
            downgraded=downgraded,
            reason=reason,
        )

    def profile_choice(self, profile: str) -> ModelChoice:
        """Build a concrete choice for a configured profile without health downgrade."""
        name = (profile or "").strip().lower()
        if name == "auto":
            name = self.default_profile()
            if name == "auto":
                name = self.fallback_profile()
        if name not in self.profiles():
            raise ControlError(f"model profile {profile!r} is not configured")
        return self._choice(name)

    def request_colab_recovery(
        self,
        reason: str = "",
        *,
        cooldown_seconds: float = 600.0,
        by: str = "model-supervisor",
    ) -> bool:
        """Ask the laptop-side Colab controller to bring Qwen4 back up.

        The marker lives in durable control state so a local watcher can poll it
        without needing access to the Actions runner. Calls are coalesced by a
        cooldown so a down endpoint does not spam state revisions.
        """
        now = datetime.now(timezone.utc)
        current = self.store.load().control or {}
        previous = str(current.get("colab_recovery_requested_at", "") or "")
        if previous:
            try:
                parsed = datetime.fromisoformat(previous.replace("Z", "+00:00"))
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=timezone.utc)
                if (now - parsed).total_seconds() < max(0.0, cooldown_seconds):
                    return False
            except ValueError:
                pass
        timestamp = now.isoformat(timespec="seconds").replace("+00:00", "Z")

        def mutate(state):
            control = state.control
            control["colab_recovery_requested_at"] = timestamp
            control["colab_recovery_reason"] = _header_safe(reason)[:300]
            control["colab_recovery_by"] = _header_safe(by)
            control["colab_recovery_count"] = int(control.get("colab_recovery_count", 0) or 0) + 1
            return True

        return bool(self.store.mutate(mutate))

    def resolve(self, profile: str | None = None) -> ModelPlan:
        active = (profile or self.current_profile()).strip().lower()
        if active != "auto" and active not in self.profiles():
            active = self.default_profile()
        fallback_name = self.fallback_profile()
        colab_health: tuple[bool, str] | None = None

        def colab_ok() -> tuple[bool, str]:
            nonlocal colab_health
            if colab_health is None:
                colab_health = self.probe("colab")
            return colab_health

        if active == "auto":
            if "colab" in self.profiles():
                ok, reason = colab_ok()
                if ok:
                    primary = self._choice("colab")
                    fallback = (
                        self._choice(fallback_name)
                        if fallback_name in self.profiles() and fallback_name != "colab"
                        else None
                    )
                    return ModelPlan(primary=primary, fallback=fallback)
                if fallback_name in self.profiles():
                    return ModelPlan(
                        primary=self._choice(
                            fallback_name,
                            downgraded=True,
                            reason=f"colab unavailable: {reason}",
                        )
                    )
            return ModelPlan(primary=self._choice(self.default_profile()))

        if active == "colab":
            ok, reason = colab_ok()
            if ok:
                fallback = (
                    self._choice(fallback_name)
                    if fallback_name in self.profiles() and fallback_name != "colab"
                    else None
                )
                return ModelPlan(primary=self._choice("colab"), fallback=fallback)
            if fallback_name in self.profiles() and fallback_name != "colab":
                return ModelPlan(
                    primary=self._choice(
                        fallback_name,
                        downgraded=True,
                        reason=f"colab unavailable: {reason}",
                    )
                )
            return ModelPlan(primary=self._choice("colab"))

        primary = self._choice(active)
        if active != "colab" and "colab" in self.profiles():
            ok, _ = colab_ok()
            if ok:
                return ModelPlan(primary=primary, fallback=self._choice("colab"))
        return ModelPlan(primary=primary)

    # -- phone commands ------------------------------------------------------
    def status_text(self) -> str:
        active = self.current_profile()
        state = self.store.load()
        pending = [
            task
            for task in state.tasks.values()
            if task.status not in {"COMPLETED", "CANCELLED"}
        ]
        lines = [
            f"OpenCore model profile: `{active}`",
            f"Default profile: `{self.default_profile()}`",
            f"Pending tasks: {len(pending)}",
        ]
        if "colab" in self.profiles():
            ok, reason = self.probe("colab")
            lines.append(f"Colab endpoint: {'healthy' if ok else 'unavailable'} ({reason})")
        lines.append("")
        lines.append("Available profiles:")
        for name in self.available_profiles():
            if name == "auto":
                lines.append("- `auto` — use Colab when healthy, otherwise the fallback profile")
            else:
                spec = self.profiles().get(name, {})
                label = spec.get("label", name) if isinstance(spec, dict) else name
                model = spec.get("model", "") if isinstance(spec, dict) else ""
                lines.append(f"- `{name}` — {label} (`{model}`)")
        lines.append("")
        lines.append("Switch with `/model <profile>` (aliases work, e.g. `/model colab`, `/model free`).")
        return "\n".join(lines)

    def handle(self, text: str, *, by: str = "machine", dedupe_key: str | None = None) -> str | None:
        """Handle a slash command. Returns a reply, or ``None`` when unchanged/duplicate."""
        parsed = parse_command(text)
        if parsed is None:
            return None
        if dedupe_key and dedupe_key in (
            self.store.load().control.get(HANDLED_COMMANDS_KEY, []) or []
        ):
            return None
        command, argument = parsed
        timestamp = utc_now()
        reply: str
        if command == "model":
            if not argument or argument in {"status", "show", "?"}:
                reply = self.status_text()
            else:
                canonical = self.normalize_profile(argument)
                if canonical is None:
                    reply = f"Unknown model profile `{argument}`. Available: " + ", ".join(
                        f"`{name}`" for name in self.available_profiles()
                    )
                else:
                    self.set_profile(canonical, by=by)
                    lines = [f"Model profile set to `{canonical}`."]
                    if canonical == "colab":
                        ok, reason = self.probe("colab")
                        if ok:
                            lines.append("Colab endpoint is healthy; the next shift will use the local uncensored model.")
                        else:
                            lines.append(
                                f"Colab endpoint is currently unavailable ({reason}); "
                                f"shifts fall back to `{self.fallback_profile()}` until it is reachable."
                            )
                    elif canonical == "auto":
                        for name in self.profiles():
                            if name == "colab":
                                ok, reason = self.probe("colab")
                                lines.append(
                                    f"Colab is {'healthy' if ok else 'unavailable'} ({reason})."
                                )
                    lines.append("Takes effect on the next shift (an active shift keeps its current model).")
                    reply = "\n".join(lines)
        elif command == "status":
            reply = self.status_text()
        else:
            reply = (
                "OpenCore phone commands:\n"
                "- `/model` or `/model status` — show the active profile and health\n"
                "- `/model colab` — use the local uncensored Qwen4 Colab endpoint\n"
                "- `/model deepseek` (or `/model free`) — use the OpenCode free model\n"
                "- `/model auto` — Colab when healthy, otherwise DeepSeek\n"
                "- Any other text is queued as a task."
            )
        if dedupe_key:
            def remember(state):
                handled = list(state.control.get(HANDLED_COMMANDS_KEY, []) or [])
                if dedupe_key not in handled:
                    handled.append(dedupe_key)
                state.control[HANDLED_COMMANDS_KEY] = handled[-HANDLED_COMMAND_LIMIT:]

            self.store.mutate(remember)
        return reply
