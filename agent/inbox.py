from __future__ import annotations

import json
import re
import subprocess
import time
from dataclasses import dataclass
from typing import Any, Iterable

from agent.control import ControlService, issue_command_key, parse_command
from agent.tasks.service import TaskService


REQUEST_LABEL = "opencore-request"
DEFAULT_PRIORITY = 85
TRUSTED_ASSOCIATIONS = {"OWNER", "MEMBER", "COLLABORATOR"}
EXPECTED_RESULT = "Complete the requested work, run proportionate verification, and report the evidence."
TEXT_FIELDS = ("request", "text", "prompt", "message")
KEY_FIELDS = ("id", "request_id", "key", "idempotency_key")
TITLE_LIMIT = 100


@dataclass(slots=True)
class IncomingRequest:
    key: str
    title: str
    text: str
    source: str
    priority: int = DEFAULT_PRIORITY
    issue_number: int | None = None


def clean(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _first_value(payload: dict[str, Any], fields: Iterable[str]) -> str:
    for field in fields:
        value = clean(payload.get(field))
        if value:
            return value
    return ""


def first_line(text: str, limit: int = TITLE_LIMIT) -> str:
    for line in text.splitlines():
        stripped = line.strip()
        if stripped:
            return stripped[:limit]
    return "Machine request"


def clamp_priority(value: Any, default: int = DEFAULT_PRIORITY) -> int:
    try:
        return max(0, min(100, int(value)))
    except (TypeError, ValueError):
        return default


def _key_token(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._:-]+", "-", value.strip()).strip("-")
    return cleaned[:120]


def request_from_payload(
    payload: Any,
    *,
    source: str,
    fallback_token: str,
) -> IncomingRequest | None:
    if not isinstance(payload, dict):
        return None
    text = _first_value(payload, TEXT_FIELDS)
    if not text:
        return None
    explicit = _first_value(payload, KEY_FIELDS)
    token = _key_token(explicit or fallback_token)
    if not token:
        return None
    key = f"machine-request:{token}" if explicit else f"machine-request:dispatch-{token}"
    title = clean(payload.get("title")) or first_line(text)
    return IncomingRequest(
        key=key,
        title=title[:200],
        text=text,
        source=source,
        priority=clamp_priority(payload.get("priority")),
    )


def _label_names(issue: dict[str, Any]) -> set[str]:
    names: set[str] = set()
    for label in issue.get("labels") or []:
        if isinstance(label, dict):
            name = clean(label.get("name"))
        else:
            name = clean(label)
        if name:
            names.add(name)
    return names


def request_from_issue(issue: Any) -> IncomingRequest | None:
    if not isinstance(issue, dict):
        return None
    association = clean(str(issue.get("author_association", ""))).upper()
    if association and association not in TRUSTED_ASSOCIATIONS:
        return None
    title = clean(issue.get("title")) or "Machine request"
    body = clean(issue.get("body"))
    # A slash command in the title wins over any body text the mobile app adds.
    if parse_command(title) is not None:
        text = title
    else:
        text = body or title
    if not text:
        return None
    is_command = parse_command(text) is not None
    if REQUEST_LABEL not in _label_names(issue) and not is_command:
        return None
    try:
        number = int(issue.get("number"))
    except (TypeError, ValueError):
        return None
    title = clean(issue.get("title")) or first_line(text)
    return IncomingRequest(
        key=f"machine-request:issue-{number}",
        title=title[:200],
        text=text,
        source="github_issue",
        priority=DEFAULT_PRIORITY,
        issue_number=number,
    )


def collect_trigger_requests(
    event_name: str,
    event_payload: Any,
    *,
    fallback_token: str,
) -> list[IncomingRequest]:
    payload = event_payload if isinstance(event_payload, dict) else {}
    request: IncomingRequest | None = None
    if event_name == "repository_dispatch":
        request = request_from_payload(
            payload.get("client_payload"),
            source="repository_dispatch",
            fallback_token=fallback_token,
        )
    elif event_name == "workflow_dispatch":
        request = request_from_payload(
            payload.get("inputs"),
            source="workflow_dispatch",
            fallback_token=fallback_token,
        )
    elif event_name == "issues":
        request = request_from_issue(payload.get("issue"))
    return [request] if request else []


def enqueue_requests(
    tasks: TaskService,
    requests: Iterable[IncomingRequest],
) -> list[dict[str, Any]]:
    existing = {
        task.idempotency_key
        for task in tasks.store.load().tasks.values()
        if task.idempotency_key
    }
    results: list[dict[str, Any]] = []
    for request in requests:
        duplicate = request.key in existing
        task = tasks.create(
            title=request.title,
            description=request.text,
            priority=request.priority,
            goal_id=None,
            expected_result=EXPECTED_RESULT,
            tags=["machine-request", f"source:{request.source}"],
            idempotency_key=request.key,
            max_attempts=2,
        )
        existing.add(request.key)
        results.append(
            {
                "task_id": task.id,
                "key": request.key,
                "source": request.source,
                "priority": request.priority,
                "status": task.status,
                "duplicate": duplicate,
                "issue_number": request.issue_number,
            }
        )
    return results


def handle_control_commands(
    control: ControlService | None,
    requests: Iterable[IncomingRequest],
    *,
    repo: str = "",
) -> tuple[list[IncomingRequest], list[dict[str, Any]]]:
    """Split slash-command requests from tasks, apply them, and reply on issues.

    Returns ``(task_requests, command_results)``.
    """
    requests_list = list(requests)
    if control is None:
        return requests_list, []
    task_requests: list[IncomingRequest] = []
    results: list[dict[str, Any]] = []
    for request in requests_list:
        if parse_command(request.text) is None:
            task_requests.append(request)
            continue
        dedupe_key = (
            issue_command_key(request.issue_number, request.text)
            if request.issue_number
            else None
        )
        by = (
            f"github_issue:{request.issue_number}"
            if request.issue_number
            else f"{request.source}:{request.key}"
        )
        try:
            reply = control.handle(request.text, by=by, dedupe_key=dedupe_key)
        except Exception as exc:  # never let a bad command break the inbox
            reply = f"OpenCore command failed: {type(exc).__name__}: {exc}"
        responded = False
        queued_reply = False
        if reply and repo and request.issue_number:
            reply_key = dedupe_key or request.key
            number = int(request.issue_number)
            try:
                pending_keys = {
                    str(item.get("key", "")) for item in control.pending_replies()
                }
            except Exception:
                pending_keys = set()
            if reply_key in pending_keys:
                # A previous attempt already queued this reply; let the retry
                # path deliver it instead of sending a second comment now.
                queued_reply = True
            else:
                # Persist the intended comment before touching GitHub so a
                # transient failure or runner restart cannot lose the reply.
                try:
                    control.queue_reply(reply_key, number, reply, repo=repo)
                    queued_reply = True
                except Exception:
                    queued_reply = False
                try:
                    responded = bool(comment_on_issue(repo, number, reply))
                except Exception:
                    responded = False
                if responded:
                    try:
                        control.mark_reply_delivered(reply_key)
                        queued_reply = False
                    except Exception:
                        queued_reply = True
                else:
                    try:
                        outcome = control.mark_reply_failed(
                            reply_key, error="github comment delivery failed"
                        )
                        queued_reply = bool(outcome.get("retained"))
                    except Exception:
                        queued_reply = True
        results.append(
            {
                "command": True,
                "key": request.key,
                "source": request.source,
                "issue_number": request.issue_number,
                "handled": reply is not None,
                "replied": responded,
                "queued_reply": queued_reply,
                "reply": reply,
            }
        )
    return task_requests, results


def _run_gh(args: list[str], *, timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["gh", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def list_labeled_issues(repo: str, limit: int = 30) -> list[dict[str, Any]]:
    if not repo:
        return []
    try:
        result = _run_gh(
            [
                "api",
                f"repos/{repo}/issues?labels={REQUEST_LABEL}&state=open&per_page={limit}",
            ]
        )
    except (OSError, subprocess.SubprocessError):
        return []
    if result.returncode != 0:
        return []
    try:
        payload = json.loads(result.stdout or "[]")
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, list):
        return []
    return [
        item
        for item in payload
        if isinstance(item, dict) and "pull_request" not in item
    ]


def comment_on_issue(repo: str, number: int, body: str) -> bool:
    if not repo or not number:
        return False
    result = _run_gh(
        ["issue", "comment", str(number), "--repo", repo, "--body", body]
    )
    return result.returncode == 0


def dispatch_continuous_if_idle(repo: str, ref: str = "main") -> str:
    if not repo:
        return "no-repo"
    try:
        runs = _run_gh(
            [
                "api",
                f"repos/{repo}/actions/workflows/continuous.yml/runs?per_page=50",
                "--jq",
                '[.workflow_runs[] | select(.status == "queued" or .status == "in_progress" or .status == "waiting" or .status == "pending" or .status == "requested")] | length',
            ]
        )
        active = int((runs.stdout or "0").strip() or "0") if runs.returncode == 0 else 0
    except (OSError, subprocess.SubprocessError, ValueError):
        active = 0
    if active > 0:
        return "active"
    try:
        dispatched = _run_gh(
            ["workflow", "run", "continuous.yml", "--repo", repo, "--ref", ref]
        )
    except (OSError, subprocess.SubprocessError):
        return "dispatch-failed"
    return "dispatched" if dispatched.returncode == 0 else "dispatch-failed"


def renew_receiver(repo: str, ref: str = "main") -> bool:
    if not repo:
        return False
    try:
        result = _run_gh(
            [
                "workflow",
                "run",
                "request-inbox.yml",
                "--repo",
                repo,
                "--ref",
                ref,
                "-f",
                "watch=true",
            ]
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0


def flush_pending_replies(
    control: ControlService | None,
    repo: str,
    *,
    commenter: Any = None,
    now: Any = None,
) -> list[dict[str, Any]]:
    if control is None or not repo:
        return []
    post = commenter or comment_on_issue
    results: list[dict[str, Any]] = []
    for entry in control.due_pending_replies(repo, now=now):
        key = str(entry.get("key", ""))
        number = entry.get("issue_number")
        body = str(entry.get("body", ""))
        delivered = False
        error = ""
        if number and body:
            try:
                delivered = bool(post(repo, int(number), body))
            except Exception as exc:
                delivered = False
                error = f"{type(exc).__name__}: {exc}"
        else:
            error = "pending reply is missing issue number or body"
        if delivered:
            try:
                control.mark_reply_delivered(key)
            except Exception:
                pass
        else:
            try:
                control.mark_reply_failed(
                    key,
                    error=error or "github comment delivery failed",
                    now=now,
                )
            except Exception:
                pass
        results.append({"key": key, "issue_number": number, "replied": delivered})
    return results


def poll_requests(
    tasks: TaskService,
    repo: str,
    handled: set[str],
    *,
    allow_comment: bool = True,
    control: ControlService | None = None,
) -> list[dict[str, Any]]:
    if allow_comment and control is not None:
        flush_pending_replies(control, repo)
    requests = [
        request
        for request in (
            request_from_issue(issue) for issue in list_labeled_issues(repo)
        )
        if request is not None and request.key not in handled
    ]
    if not requests:
        return []
    command_keys = {
        request.key for request in requests if parse_command(request.text) is not None
    }
    requests, command_results = handle_control_commands(
        control,
        requests,
        repo=repo if allow_comment else "",
    )
    handled.update(command_keys)
    for item in command_results:
        if item.get("handled"):
            handled.add(str(item["key"]))
    if not requests:
        return []
    results = enqueue_requests(tasks, requests)
    handled.update(str(item["key"]) for item in results)
    if allow_comment and repo:
        for item in results:
            number = item.get("issue_number")
            if item.get("duplicate") or not number:
                continue
            try:
                comment_on_issue(
                    repo,
                    int(number),
                    f"Queued as OpenCore task `{item['task_id']}`.",
                )
            except (OSError, subprocess.SubprocessError, ValueError):
                pass
    return results


def watch_requests(
    tasks: TaskService,
    repo: str,
    *,
    duration_seconds: float,
    interval_seconds: float,
    ref: str = "main",
    emit=None,
    control: ControlService | None = None,
) -> bool:
    output = emit or print

    def log(payload: dict[str, Any]) -> None:
        output(json.dumps(payload))

    deadline = time.monotonic() + max(0.0, duration_seconds)
    interval = max(1.0, interval_seconds)
    handled: set[str] = set()
    log(
        {
            "event": "watch_started",
            "repo": repo,
            "duration_seconds": max(0.0, duration_seconds),
            "interval_seconds": interval,
        }
    )
    while True:
        try:
            results = poll_requests(tasks, repo, handled, control=control)
        except Exception as exc:
            log({"event": "watch_error", "error": f"{type(exc).__name__}: {exc}"})
            results = []
        if results:
            newly = sum(1 for item in results if not item["duplicate"])
            outcome = dispatch_continuous_if_idle(repo, ref) if newly else "not-needed"
            log(
                {
                    "event": "watch_requests",
                    "received": len(results),
                    "enqueued": newly,
                    "dispatcher": outcome,
                    "tasks": results,
                }
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(interval, remaining))
    renewed = renew_receiver(repo, ref)
    log({"event": "watch_renewed", "repo": repo, "renewed": renewed})
    return renewed or not repo
