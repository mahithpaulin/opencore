from __future__ import annotations

import copy
import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from agent.runtime.base import RuntimeRequest, RuntimeResult
from agent.security import redact_text


Runner = Callable[..., subprocess.CompletedProcess[str]]

_BASIC_ENV_NAMES = frozenset(
    {
        "PATH",
        "HOME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TMPDIR",
        "TMP",
        "TEMP",
        "TZ",
        "PWD",
        "OLDPWD",
        "SHELL",
        "TERM",
        "USER",
        "LOGNAME",
    }
)
_CREDENTIAL_NAME = re.compile(
    r"(?:^|_)(?:TOKEN|SECRET|PASSWORD|PASSWD|AUTH|CREDENTIALS?|API_?KEY|PRIVATE_?KEY|ACCESS_?KEY|SESSION_?KEY|SIGNING_?KEY|COOKIE|DATABASE_URL|DSN)(?:_|$)",
    re.IGNORECASE,
)
_TRANSIENT_ERROR = re.compile(
    r"(?:timed?\s*out|timeout|temporar|transient|rate.?limit|too many requests|\b429\b|\b500\b|\b502\b|\b503\b|\b504\b|connection (?:reset|refused|error)|network|overload|unavailable|try again)",
    re.IGNORECASE,
)
_NON_RETRYABLE_ERROR = re.compile(
    r"(?:free[-_ ]?limit|free usage limit|usage limit|quota|billing|payment|"
    r"insufficient|unauthorized|forbidden|invalid api key|authentication|"
    r"unknown model|model .*not found|subscription)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class _ParsedOutput:
    text: str = ""
    structured: dict[str, Any] | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    session_id: str | None = None
    error: str | None = None


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _is_credential_name(name: str, configured_name: str) -> bool:
    if name == configured_name:
        return False
    upper = name.upper()
    if upper.startswith(("GITHUB_", "GH_", "SUPABASE_")):
        return True
    return _CREDENTIAL_NAME.search(upper) is not None


def _join_chunks(chunks: list[str]) -> str:
    result = ""
    for chunk in chunks:
        if not chunk:
            continue
        if not result:
            result = chunk
        elif result[-1].isspace() or chunk[0].isspace():
            result += chunk
        else:
            result += "\n" + chunk
    return result.strip()


def _event_role(event: Any) -> str | None:
    if not isinstance(event, dict):
        return None
    stack: list[Any] = [event]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            role = item.get("role")
            if isinstance(role, str) and role.lower() in {"assistant", "user"}:
                return role.lower()
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return None


def _extract_event_texts(event: Any) -> list[str]:
    chunks: list[str] = []

    def visit(value: Any, assistant: bool = False) -> None:
        if isinstance(value, list):
            for item in value:
                visit(item, assistant)
            return
        if not isinstance(value, dict):
            return
        value_type = str(value.get("type", "")).lower()
        if value_type in {"reasoning", "thinking", "tool", "tool_use", "tool-call"}:
            return
        role = value.get("role")
        next_assistant = assistant
        if isinstance(role, str):
            if role.lower() == "assistant":
                next_assistant = True
            elif role.lower() == "user":
                next_assistant = False
        if "assistant" in value_type or value_type in {
            "text",
            "output_text",
            "result",
            "message.part.updated",
            "message.updated",
        }:
            next_assistant = True
        for key, item in value.items():
            normalized = key.lower()
            if normalized in {"text", "delta", "output_text"}:
                if next_assistant and isinstance(item, str):
                    chunks.append(item)
            elif normalized == "content":
                if isinstance(item, str):
                    if next_assistant:
                        chunks.append(item)
                else:
                    visit(item, next_assistant)
            elif normalized == "output":
                if next_assistant and isinstance(item, str):
                    chunks.append(item)
            elif normalized in {
                "message",
                "part",
                "parts",
                "response",
                "data",
                "properties",
                "info",
                "result",
            }:
                visit(item, next_assistant)

    visit(event, _event_role(event) == "assistant")
    return chunks


def _extract_structured(text: str, sentinel: str) -> tuple[dict[str, Any] | None, int]:
    marker = text.rfind(sentinel)
    if marker < 0:
        tail = text
    else:
        tail = text[marker + len(sentinel) :].lstrip()
    decoder = json.JSONDecoder()
    objects: list[dict[str, Any]] = []
    position = 0
    while position < len(tail):
        brace = tail.find("{", position)
        if brace < 0:
            break
        try:
            value, end = decoder.raw_decode(tail, brace)
        except json.JSONDecodeError:
            position = brace + 1
            continue
        if isinstance(value, dict):
            objects.append(value)
        position = end
    return (objects[-1] if objects else None), marker


def _extract_usage(event: Any) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    explicit: list[dict[str, Any]] = []
    tokens: list[dict[str, Any]] = []
    stack: list[Any] = [event]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                normalized = key.lower().replace("-", "_")
                if normalized == "usage" and isinstance(value, dict) and value:
                    explicit.append(dict(value))
                elif normalized == "tokens" and isinstance(value, dict) and value:
                    tokens.append(dict(value))
                stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    if explicit:
        return explicit[-1], None
    if tokens:
        return None, tokens[-1]
    return None, None


def _extract_session_id(event: Any) -> str | None:
    result: str | None = None
    stack: list[Any] = [event]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            for key, value in item.items():
                normalized = key.lower().replace("-", "").replace("_", "")
                if normalized == "sessionid" and isinstance(value, str) and value:
                    result = value
                stack.append(value)
        elif isinstance(item, list):
            stack.extend(item)
    return result


def _message_from_value(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, dict):
        for key in ("message", "error", "detail", "reason"):
            if key in value:
                message = _message_from_value(value[key])
                if message:
                    return message
    return None


def _describe_error_value(value: Any) -> str | None:
    message = _message_from_value(value)
    if not isinstance(value, dict):
        return message
    kind = value.get("type")
    kind_text = kind.strip() if isinstance(kind, str) and kind.strip() else ""
    status = value.get("status")
    status_text = ""
    if isinstance(status, (int, str)) and not isinstance(status, bool):
        candidate = str(status).strip()
        if candidate.isdigit():
            status_text = f"HTTP {candidate}"
    if kind_text and status_text:
        prefix = f"{kind_text} ({status_text})"
    else:
        prefix = kind_text or status_text
    if prefix and message:
        return f"{prefix}: {message}"
    return prefix or message


def _is_retryable_error(detail: str) -> bool:
    if _NON_RETRYABLE_ERROR.search(detail):
        return False
    return _TRANSIENT_ERROR.search(detail) is not None


def _is_tool_error(value: Any) -> bool:
    if not isinstance(value, dict):
        return False
    kind = value.get("type")
    return isinstance(kind, str) and kind.lower().startswith("tool.")


def _extract_error(event: Any) -> str | None:
    """Return the run-level error from an OpenCode JSON event.

    OpenCode reports recoverable tool failures (for example reading a missing
    file) inside tool events. The model sees those and can continue, so they
    must not fail an otherwise successful run. Only explicit error events and
    root/wrapper error fields count as run failures.
    """
    if isinstance(event, list):
        result: str | None = None
        for item in event:
            message = _extract_error(item)
            if message:
                result = message
        return result
    if not isinstance(event, dict):
        return None
    event_type = str(event.get("type", "")).lower()
    candidates: list[Any] = []
    if "error" in event_type:
        candidates.append(event.get("error"))
        candidates.append(event.get("message"))
    if "error" in event:
        candidates.append(event.get("error"))
    # Some events wrap payload fields under properties/data/info.
    for key in ("properties", "data", "info"):
        nested = event.get(key)
        if isinstance(nested, dict):
            nested_type = str(nested.get("type", "")).lower()
            if "error" in nested_type:
                candidates.append(nested.get("error"))
                candidates.append(nested.get("message"))
            if "error" in nested:
                candidates.append(nested.get("error"))
    result: str | None = None
    for candidate in candidates:
        if _is_tool_error(candidate):
            continue
        message = _describe_error_value(candidate)
        if message:
            result = message
    return result


def _parse_output(stdout: str, sentinel: str) -> _ParsedOutput:
    events: list[Any] = []
    plain_lines: list[str] = []
    for line in stdout.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped)
        except json.JSONDecodeError:
            plain_lines.append(stripped)
            continue
        if isinstance(value, list):
            events.extend(value)
        else:
            events.append(value)
    if not events and stdout.strip():
        try:
            value = json.loads(stdout)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, list):
            events.extend(value)
        elif isinstance(value, dict):
            events.append(value)
    chunks: list[str] = []
    usage: dict[str, Any] = {}
    session_id: str | None = None
    error: str | None = None
    for event in events:
        role = _event_role(event)
        if role != "user":
            chunks.extend(_extract_event_texts(event))
        explicit_usage, token_usage = _extract_usage(event)
        if explicit_usage is not None:
            usage = explicit_usage
        elif token_usage is not None and not usage:
            usage = token_usage
        session_id = _extract_session_id(event) or session_id
        error = _extract_error(event) or error
    plain_text = _join_chunks(plain_lines)
    assistant_text = _join_chunks(chunks)
    visible_text = assistant_text or plain_text
    structured, marker = _extract_structured(visible_text, sentinel)
    if structured is None and visible_text != plain_text:
        structured, marker = _extract_structured(plain_text, sentinel)
    if structured is not None and marker >= 0:
        visible_text = visible_text[:marker].rstrip()
    return _ParsedOutput(
        text=visible_text,
        structured=structured,
        usage=usage,
        session_id=session_id,
        error=error,
    )


class OpenCodeRuntime:
    def __init__(
        self,
        binary: str = "opencode",
        model: str | None = None,
        agent: str = "opencore",
        planner_agent: str = "",
        credential_env: str = "OPENCODE_API_KEY",
        retries: int = 3,
        backoff_seconds: float = 2,
        runner: Runner | None = None,
        final_json_sentinel: str = "FINAL_JSON",
        check_timeout_seconds: float = 5,
        sleep: Callable[[float], None] = time.sleep,
        extra_env: tuple[str, ...] | list[str] = (),
    ) -> None:
        if not binary.strip():
            raise ValueError("binary cannot be empty")
        if not model or not model.strip():
            raise ValueError("model cannot be empty")
        if not agent.strip():
            raise ValueError("agent cannot be empty")
        if planner_agent is None:
            planner_agent = ""
        if not isinstance(planner_agent, str):
            raise ValueError("planner_agent must be a string")
        if not credential_env.strip():
            raise ValueError("credential_env cannot be empty")
        if not final_json_sentinel:
            raise ValueError("final_json_sentinel cannot be empty")
        if retries < 0:
            raise ValueError("retries cannot be negative")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds cannot be negative")
        if check_timeout_seconds <= 0:
            raise ValueError("check_timeout_seconds must be positive")
        self.binary = binary
        self.model = model
        self.agent = agent
        self.planner_agent = planner_agent.strip()
        self.credential_env = credential_env
        self.retries = retries
        self.backoff_seconds = backoff_seconds
        self.runner: Runner = runner or subprocess.run
        self.final_json_sentinel = final_json_sentinel
        self.check_timeout_seconds = check_timeout_seconds
        self.sleep = sleep
        self.extra_env = tuple(str(name).strip() for name in extra_env if str(name).strip())
        self._supports_pure: bool | None = None
        self._supports_standalone: bool | None = None
        self._supports_title: bool | None = None

    def _environment(self) -> dict[str, str]:
        environment: dict[str, str] = {}
        allowed_names = {name.upper() for name in self.extra_env}
        for name, value in os.environ.items():
            upper = name.upper()
            allowed = (
                upper in _BASIC_ENV_NAMES
                or upper.startswith("XDG_")
                or upper.startswith("NODE_")
                or upper in allowed_names
            )
            if allowed and (
                upper in allowed_names
                or not _is_credential_name(upper, self.credential_env.upper())
            ):
                environment[name] = value
        credential = os.environ.get(self.credential_env)
        if credential is not None:
            environment[self.credential_env] = credential
        environment["OPENCODE_MODEL"] = self.model
        return environment

    def _invoke(self, command: list[str], timeout: float, cwd: str | None = None) -> subprocess.CompletedProcess[str]:
        return self.runner(
            command,
            cwd=cwd,
            env=self._environment(),
            timeout=timeout,
            capture_output=True,
            text=True,
            check=False,
        )

    def check(self) -> tuple[bool, str]:
        try:
            version_result = self._invoke([self.binary, "--version"], self.check_timeout_seconds)
            if int(version_result.returncode) != 0:
                return False, ""
            help_result = self._invoke([self.binary, "run", "--help"], self.check_timeout_seconds)
            if int(help_result.returncode) != 0:
                return False, ""
            self._supports_pure = "--pure" in _as_text(help_result.stdout)
            self._supports_standalone = "--standalone" in _as_text(help_result.stdout)
            self._supports_title = "--title" in _as_text(help_result.stdout)
        except (OSError, subprocess.SubprocessError, TypeError, ValueError):
            return False, ""
        version = _as_text(version_result.stdout).strip().splitlines()
        return True, (version[0].strip() if version else "")

    def _redact_error(self, value: str) -> str:
        secret = os.environ.get(self.credential_env, "")
        redacted = value.replace(secret, "[REDACTED]") if secret else value
        redacted = redact_text(redacted, (secret,) if secret else ())
        redacted = " ".join(redacted.split())
        if len(redacted) > 300:
            redacted = redacted[:297] + "..."
        return redacted

    def _process_error(self, result: subprocess.CompletedProcess[str]) -> str:
        code = int(result.returncode)
        stdout = _as_text(result.stdout)
        parsed = _parse_output(stdout, self.final_json_sentinel)
        detail = parsed.error or _as_text(result.stderr).strip()
        if not detail:
            if parsed.text:
                detail = parsed.text
            else:
                lines = [line.strip() for line in stdout.splitlines() if line.strip()]
                detail = lines[-1] if lines else ""
        if detail:
            return f"opencode exited with status {code}: {self._redact_error(detail)}"
        return f"opencode exited with status {code}"

    def run(self, request: RuntimeRequest) -> RuntimeResult:
        started = time.monotonic()
        if not request.prompt.strip():
            return RuntimeResult(success=False, error="prompt cannot be empty")
        if request.timeout_seconds <= 0:
            return RuntimeResult(success=False, error="timeout_seconds must be positive")
        attempts = max(1, self.retries)
        last_error = ""
        for attempt in range(attempts):
            if self._supports_pure is None:
                self.check()
            command = [
                self.binary,
                "run",
                "--format",
                "json",
            ]
            if self._supports_pure:
                command.append("--pure")
            if self._supports_standalone:
                command.append("--standalone")
            agent = (
                self.planner_agent
                if request.purpose == "planning" and self.planner_agent
                else self.agent
            )
            command.extend([
                "--model",
                self.model,
                "--agent",
                agent,
            ])
            if self._supports_title:
                title = "OpenCore planning" if request.purpose == "planning" else "OpenCore task"
                command.extend(["--title", title])
            command.append(request.prompt)
            retryable = False
            try:
                result = self._invoke(
                    command,
                    request.timeout_seconds,
                    cwd=request.workspace,
                )
            except subprocess.TimeoutExpired:
                last_error = f"opencode timed out after {request.timeout_seconds} seconds"
                retryable = True
            except (TimeoutError, ConnectionError) as exc:
                last_error = f"opencode transient failure: {self._redact_error(str(exc))}"
                retryable = True
            except (OSError, subprocess.SubprocessError) as exc:
                last_error = f"opencode could not start: {self._redact_error(str(exc))}"
                retryable = True
            else:
                code = int(result.returncode)
                if code != 0:
                    last_error = self._process_error(result)
                    retryable = _is_retryable_error(last_error)
                else:
                    parsed = _parse_output(
                        _as_text(result.stdout),
                        self.final_json_sentinel,
                    )
                    if parsed.error:
                        last_error = f"opencode model failure: {self._redact_error(parsed.error)}"
                        retryable = _is_retryable_error(parsed.error)
                    elif not parsed.text and parsed.structured is None:
                        last_error = "opencode returned no assistant response"
                    elif request.purpose == "planning" and parsed.structured is None:
                        snippet = " ".join((parsed.text or "").split())[:160]
                        last_error = "opencode planning returned no structured JSON plan"
                        if snippet:
                            last_error += f": {self._redact_error(snippet)}"
                    else:
                        return RuntimeResult(
                            success=True,
                            text=parsed.text,
                            structured=parsed.structured,
                            usage=parsed.usage,
                            session_id=parsed.session_id,
                            duration_seconds=time.monotonic() - started,
                        )
            if attempt + 1 < attempts and retryable:
                delay = self.backoff_seconds * (2**attempt)
                if delay:
                    self.sleep(delay)
                continue
            return RuntimeResult(
                success=False,
                error=last_error or "opencode runtime failed",
                duration_seconds=time.monotonic() - started,
            )
        return RuntimeResult(
            success=False,
            error=last_error or "opencode runtime failed",
            duration_seconds=time.monotonic() - started,
        )


class DryRunRuntime:
    def __init__(
        self,
        response: str | None = None,
        structured: dict[str, Any] | None = None,
        usage: dict[str, Any] | None = None,
        session_id: str = "dry-run",
    ) -> None:
        self.response = response
        self.structured = structured
        self.usage = usage or {}
        self.session_id = session_id

    def check(self) -> tuple[bool, str]:
        return True, "dry-run"

    def run(self, request: RuntimeRequest) -> RuntimeResult:
        return RuntimeResult(
            success=True,
            text=self.response if self.response is not None else request.prompt,
            structured=copy.deepcopy(self.structured),
            usage=dict(self.usage),
            session_id=self.session_id,
            duration_seconds=0.0,
        )
