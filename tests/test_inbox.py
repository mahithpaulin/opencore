from __future__ import annotations

from agent.inbox import (
    REQUEST_LABEL,
    collect_trigger_requests,
    enqueue_requests,
    request_from_issue,
    request_from_payload,
)
from agent.state import LocalStateStore
from agent.tasks.service import TaskService


def _tasks(tmp_path):
    return TaskService(LocalStateStore(tmp_path / "state.json", "opencore"))


def test_dispatch_payload_builds_unique_request():
    request = request_from_payload(
        {"request": "Fix the failing test", "priority": 120},
        source="repository_dispatch",
        fallback_token="dispatch-1",
    )
    assert request is not None
    assert request.title == "Fix the failing test"
    assert request.priority == 100
    assert request.key == "machine-request:dispatch-dispatch-1"


def test_payload_requires_text():
    assert request_from_payload({}, source="workflow_dispatch", fallback_token="1") is None


def test_issue_requires_label_and_trusted_author():
    issue = {
        "number": 7,
        "title": "Improve logs",
        "body": "Add structured logging.",
        "labels": [{"name": REQUEST_LABEL}],
        "author_association": "OWNER",
    }
    request = request_from_issue(issue)
    assert request is not None
    assert request.key == "machine-request:issue-7"
    assert request.issue_number == 7
    assert request_from_issue({**issue, "labels": []}) is None
    assert request_from_issue({**issue, "author_association": "NONE"}) is None


def test_collect_trigger_requests_sources():
    dispatch = collect_trigger_requests(
        "repository_dispatch",
        {"client_payload": {"text": "hello", "id": "abc"}},
        fallback_token="x",
    )
    assert [item.key for item in dispatch] == ["machine-request:abc"]
    manual = collect_trigger_requests(
        "workflow_dispatch",
        {"inputs": {"request": "run tests", "priority": "70"}},
        fallback_token="99",
    )
    assert manual[0].priority == 70
    assert manual[0].key == "machine-request:dispatch-99"
    assert collect_trigger_requests("push", {}, fallback_token="1") == []


def test_enqueue_dedupes_by_idempotency_key(tmp_path):
    tasks = _tasks(tmp_path)
    request = request_from_payload(
        {"request": "Do a thing", "id": "same"},
        source="repository_dispatch",
        fallback_token="1",
    )
    first = enqueue_requests(tasks, [request])
    second = enqueue_requests(tasks, [request])
    assert first[0]["duplicate"] is False
    assert second[0]["duplicate"] is True
    assert first[0]["task_id"] == second[0]["task_id"]
    stored = list(tasks.store.load().tasks.values())
    assert len(stored) == 1
    assert stored[0].tags == ["machine-request", "source:repository_dispatch"]


def test_cli_receive_writes_task_and_github_output(tmp_path, monkeypatch):
    import json
    import shutil

    from agent import cli
    from agent.config import load_config
    from agent.state import LocalStateStore
    from agent.storage import build_state_store

    root = tmp_path / "repo"
    root.mkdir()
    shutil.copytree("config", root / "config")
    event = tmp_path / "event.json"
    event.write_text(
        json.dumps({"inputs": {"request": "Add metrics", "priority": "90"}}),
        encoding="utf-8",
    )
    output = tmp_path / "github-output.txt"
    for name in (
        "GH_TOKEN",
        "GITHUB_TOKEN",
        "GITHUB_REPOSITORY",
        "SUPABASE_URL",
        "SUPABASE_SERVICE_ROLE_KEY",
        "SUPABASE_ANON_KEY",
        "GITHUB_ACTIONS",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event))
    monkeypatch.setenv("GITHUB_RUN_ID", "123")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))

    assert cli.main(["receive", "--root", str(root)]) == 0
    assert "enqueued=1" in output.read_text(encoding="utf-8")
    store = build_state_store(load_config(root))
    assert isinstance(store, LocalStateStore)
    tasks = list(store.load().tasks.values())
    assert len(tasks) == 1
    assert tasks[0].title == "Add metrics"
    assert tasks[0].priority == 90
    assert tasks[0].status == "PENDING"
    assert tasks[0].idempotency_key == "machine-request:dispatch-workflow_dispatch-123"


def test_dispatch_continuous_if_idle_and_renew(monkeypatch):
    import subprocess

    from agent import inbox

    calls = []

    def fake_gh(args, *, timeout=30):
        calls.append(args)
        if args[:1] == ["api"]:
            return subprocess.CompletedProcess(["gh"], 0, "0\n", "")
        return subprocess.CompletedProcess(["gh"], 0, "", "")

    monkeypatch.setattr(inbox, "_run_gh", fake_gh)
    assert inbox.dispatch_continuous_if_idle("owner/repo") == "dispatched"
    assert any("workflow" in call and "continuous.yml" in call for call in calls)
    assert inbox.renew_receiver("owner/repo") is True
    assert "-f" in calls[-1] and "watch=true" in calls[-1]


def test_poll_requests_polls_issues_and_dedupes(tmp_path, monkeypatch):
    from agent import inbox

    tasks = _tasks(tmp_path)
    issue = {
        "number": 12,
        "title": "Run checks",
        "body": "Run the verification suite.",
        "labels": [{"name": inbox.REQUEST_LABEL}],
        "author_association": "OWNER",
    }
    monkeypatch.setattr(inbox, "list_labeled_issues", lambda repo: [issue])
    monkeypatch.setattr(inbox, "comment_on_issue", lambda repo, number, body: True)
    handled: set[str] = set()
    first = inbox.poll_requests(tasks, "owner/repo", handled)
    second = inbox.poll_requests(tasks, "owner/repo", handled)
    assert len(first) == 1 and first[0]["duplicate"] is False
    assert second == []
    assert len(tasks.store.load().tasks) == 1
