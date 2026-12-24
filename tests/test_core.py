from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.config import load_config
from agent.domain import Notification
from agent.engine import ShiftEngine
from agent.github.service import GitHubError, GitHubService, PullRequestResult
from agent.memory.service import MemoryService
from agent.notifications.service import NotificationService
from agent.runtime.base import RuntimeResult
from agent.runtime.opencode import OpenCodeRuntime, _parse_output
from agent.scheduler.service import SchedulerService
from agent.security import contains_secret, redact
from agent.state import LocalStateStore
from agent.tasks.service import TaskService


ROOT = Path(__file__).resolve().parents[1]
NOW = datetime.now(timezone.utc)


class FakeRuntime:
    def __init__(self, responses=None):
        self.responses = list(responses or [])

    def check(self):
        return True, "fake"

    def run(self, request):
        if self.responses:
            value = self.responses.pop(0)
        else:
            value = {"status": "COMPLETED", "summary": "done"}
        if isinstance(value, RuntimeResult):
            return value
        return RuntimeResult(success=True, text=json.dumps(value), structured=value)


class FakeGitHub:
    def repository_snapshot(self, slug):
        return {"metadata": {"nameWithOwner": slug}, "open_issues": []}

    def prepare_pull_request(self, *args, **kwargs):
        raise AssertionError("pull requests are disabled in tests")


class PersistingGitHub(FakeGitHub):
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = []
        self.resets = 0

    def prepare_pull_request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result

    def reset_workspace(self, workspace):
        self.resets += 1


def local_store(tmp_path):
    return LocalStateStore(tmp_path / "state.json", "opencore")


def engine_config():
    config = load_config(ROOT)
    config.raw.setdefault("autonomy", {})["seed_bootstrap_task"] = False
    return config


def test_identity_loads(tmp_path):
    service = MemoryService(local_store(tmp_path))
    record = service.remember_once("identity", "identity", "I am OpenCore", "verified")
    assert service.identity()[0].id == record.id


def test_memory_survives_fresh_runner(tmp_path):
    path = tmp_path / "state.json"
    first = LocalStateStore(path, "opencore")
    MemoryService(first).remember("long_term", "durable fact", "verified", "test")
    second = LocalStateStore(path, "opencore")
    assert MemoryService(second).search("durable fact")[0].confidence == "verified"


def test_task_resumes_after_interruption(tmp_path):
    service = TaskService(local_store(tmp_path))
    task = service.create("resume", "work", 80)
    service.claim_next("dead-worker", lease_seconds=60)
    recovered = service.recover_expired(NOW + timedelta(minutes=2))
    assert recovered == [task.id]
    assert service.get(task.id).status == "PENDING"


def test_duplicate_shift_does_not_claim_same_task(tmp_path):
    store = local_store(tmp_path)
    service = TaskService(store)
    task = service.create("one", "work", 90)
    first = service.claim_next("worker-a")
    second = service.claim_next("worker-b")
    assert first.id == task.id
    assert second is None


def test_runner_handoff_recovers_in_progress_task(tmp_path):
    service = TaskService(local_store(tmp_path))
    task = service.create("handoff", "work")
    service.claim_next("previous-runner")
    recovered = service.recover_owners(["previous-runner"])
    assert recovered == [task.id]
    assert service.get(task.id).status == "PENDING"


def test_continuous_run_ids_are_unique_per_runner_attempt(tmp_path):
    config = engine_config()
    config.raw.setdefault("runtime", {}).update(
        continuous=True,
        run_attempt="runner-a",
    )
    engine = ShiftEngine(config, local_store(tmp_path), FakeRuntime(), github=FakeGitHub())
    context = engine.scheduler.resolve_shift(datetime.now(timezone.utc))
    first = engine._shift_run_id(context, datetime.now(timezone.utc))
    config.raw["runtime"]["run_attempt"] = "runner-b"
    second = engine._shift_run_id(context, datetime.now(timezone.utc))
    assert first != second
    assert first.endswith("-continuous-runner-a")


def test_checkpoint_is_recoverable(tmp_path):
    store = local_store(tmp_path)
    service = TaskService(store)
    task = service.create("checkpoint", "work")
    service.checkpoint(task.id, "analysis", {"finding": "kept"})
    assert store.load().checkpoints[task.id].data["finding"] == "kept"


def test_model_failure_is_handled(tmp_path):
    class FailingRuntime:
        def check(self):
            return True, "fake"

        def run(self, request):
            return RuntimeResult(success=False, error="provider unavailable")

    config = engine_config()
    engine = ShiftEngine(config, local_store(tmp_path), FailingRuntime(), github=FakeGitHub())
    report = engine.run(1)
    assert report["errors"]
    assert "provider unavailable" in " ".join(report["errors"])


def test_shift_terminates_and_reports(tmp_path):
    config = engine_config()
    engine = ShiftEngine(config, local_store(tmp_path), FakeRuntime(), github=FakeGitHub())
    report = engine.run(1)
    assert report["ended_at"]
    assert (ROOT / "reports" / f"{report['shift_run_id']}.json").exists()


def test_next_shift_resumes_unfinished_task(tmp_path):
    store = local_store(tmp_path)
    tasks = TaskService(store)
    task = tasks.create("resume next", "finish", 95)
    tasks.claim_next("interrupted", lease_seconds=60)
    tasks.recover_expired(datetime.now(timezone.utc) + timedelta(minutes=2))
    store.mutate(lambda state: setattr(state.tasks[task.id], "retry_at", None))
    config = engine_config()
    runtime = FakeRuntime([
        {"tasks": [], "next_shift_plan": ["resume"]},
        {"status": "COMPLETED", "summary": "resumed and completed"},
    ])
    engine = ShiftEngine(config, store, runtime, github=FakeGitHub())
    report = engine.run(2)
    assert tasks.get(task.id).status == "COMPLETED"
    assert task.id in report["tasks_completed"]


def _repo_task_engine(tmp_path, github):
    config = engine_config()
    repository = next(item for item in config.repositories if item.slug == "mahithpaulin/opencore")
    repository.auto_pull_requests = True
    repository.verification_commands = []
    store = local_store(tmp_path)
    task = TaskService(store).create(
        "persist task changes",
        "make a code change",
        priority=99,
        tags=["repo:mahithpaulin/opencore"],
    )
    runtime = FakeRuntime([
        {"tasks": [], "next_shift_plan": []},
        {"status": "COMPLETED", "summary": "implemented the change"},
    ])
    return ShiftEngine(config, store, runtime, github=github), store, task


def test_completed_task_changes_are_persisted_before_completion(tmp_path):
    result = PullRequestResult(
        branch="opencore/task-abc",
        url="https://github.com/mahithpaulin/opencore/pull/99",
        commit="deadbeef",
    )
    github = PersistingGitHub(result=result)
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "COMPLETED"
    assert github.calls
    assert report["github_changes"][0]["pull_request"] == result.url
    assert report["errors"] == []


def test_completed_task_is_not_marked_when_persistence_fails(tmp_path):
    github = PersistingGitHub(error=GitHubError("push denied"))
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "PENDING"
    assert "push denied" in saved.last_error
    assert any("push denied" in value for value in report["errors"])
    assert github.resets == 1


def test_completed_no_change_task_does_not_require_persisted_changes(tmp_path):
    github = PersistingGitHub(result=None)
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "COMPLETED"
    assert report["github_changes"] == []
    assert report["errors"] == []


def test_prepare_pull_request_returns_none_when_workspace_is_clean(tmp_path):
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    (tmp_path / "file.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    service = GitHubService()
    result = service.prepare_pull_request(
        "mahithpaulin/opencore",
        tmp_path,
        "task-clean",
        "no change task",
        "summary",
    )
    assert result is None


def test_notifications_are_generated(tmp_path):
    service = NotificationService(file_path=tmp_path / "notifications.jsonl")
    results = service.notify(
        kind="task_completed",
        severity="important",
        title="done",
        body="verified",
    )
    assert any(result.delivered for result in results)
    assert (tmp_path / "notifications.jsonl").exists()


def test_secrets_do_not_leak():
    secret = "sensitive-test-value-123456"
    text = f"token={secret}"
    assert secret not in json.dumps(redact({"token": secret, "body": text}))
    assert contains_secret(text)


def test_opencode_cli_check_uses_supported_interface():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="2.5.1\n", stderr="")

    runtime = OpenCodeRuntime(model="opencode/test", runner=runner)
    ready, version = runtime.check()
    assert ready and version == "2.5.1"
    assert calls[1][1:3] == ["run", "--help"]


def test_json_event_parser_accepts_trailing_json_without_sentinel():
    event = json.dumps({
        "type": "text",
        "part": {"type": "text", "text": json.dumps({"tasks": [], "next_shift_plan": []})},
    })
    parsed = _parse_output(event, "FINAL_JSON")
    assert parsed.structured == {"tasks": [], "next_shift_plan": []}


def test_scheduler_detects_and_bounds_shifts():
    config = load_config(ROOT)
    scheduler = SchedulerService(config)
    context = scheduler.resolve_shift(
        datetime(2026, 1, 1, 2, 0, tzinfo=timezone.utc),
        expected_shift=1,
    )
    assert context.expected_shift == 1
    assert context.actual_shift == 1
    assert context.deadline <= datetime(2026, 1, 1, 5, 45, tzinfo=timezone.utc)
