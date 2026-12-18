from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from typing import Any, Iterable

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
    if REQUEST_LABEL not in _label_names(issue):
        return None
    association = clean(str(issue.get("author_association", ""))).upper()
    if association and association not in TRUSTED_ASSOCIATIONS:
        return None
    try:
        number = int(issue.get("number"))
    except (TypeError, ValueError):
        return None
    text = clean(issue.get("body")) or clean(issue.get("title"))
    if not text:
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
