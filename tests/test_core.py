from __future__ import annotations

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.config import load_config
from agent.domain import Notification
from agent.engine import ShiftEngine
from agent.github.service import (
    GitHubError,
    GitHubRateLimitError,
    GitHubService,
    PullRequestResult,
)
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
        self.reset_calls = []
        self.checkouts = []

    def prepare_pull_request(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error is not None:
            raise self.error
        return self.result

    def reset_workspace(self, workspace, base_branch="main"):
        self.resets += 1
        self.reset_calls.append(base_branch)

    def checkout_branch(self, workspace, branch, base_branch="main"):
        self.checkouts.append((branch, base_branch))


def local_store(tmp_path):
    return LocalStateStore(tmp_path / "state.json", "opencore")


def engine_config():
    config = load_config(ROOT)
    config.raw.setdefault("autonomy", {})["seed_bootstrap_task"] = False
    return config


def shift_moment(shift: int) -> datetime:
    """Return a moment whose shift deadline is safely in the real future.

    Single-shift tests resolve a schedule window from the supplied moment but
    measure remaining time against the real wall clock. Pick a moment with at
    least 30 minutes of shift left so tests never hit the last-two-minutes
    skip during the end of a six-hour shift window.
    """
    now = datetime.now(timezone.utc)
    day_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
    shift_start = day_start + timedelta(hours=(shift - 1) * 6)
    deadline = shift_start + timedelta(hours=6, minutes=-15)
    candidate = shift_start + timedelta(hours=2)
    if deadline - now <= timedelta(minutes=30):
        candidate += timedelta(days=1)
    return candidate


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


def test_continuous_shift_recovers_abandoned_runner_records(tmp_path):
    from agent.domain import ShiftRun

    store = local_store(tmp_path)
    old_run_id = "shift-2026-12-24-1-continuous-old"
    store.mutate(
        lambda state: state.shift_runs.__setitem__(
            old_run_id,
            ShiftRun(
                id=old_run_id,
                expected_shift=1,
                actual_shift=1,
                status="RUNNING",
                started_at="2026-12-24T01:00:00Z",
            ),
        )
    )
    tasks = TaskService(store)
    task = tasks.create("handoff", "work")
    tasks.claim_next(old_run_id)
    config = engine_config()
    config.root = tmp_path
    config.raw.setdefault("runtime", {}).update(
        continuous=True,
        run_attempt="runner-b",
        continuous_max_cycles=2,
        continuous_idle_rounds=1,
        continuous_poll_seconds=1,
        continuous_observe_seconds=1,
        continuous_replan_minutes=1,
    )
    engine = ShiftEngine(
        config,
        store,
        FakeRuntime(),
        github=FakeGitHub(),
        now=shift_moment(1),
        sleep=lambda _: None,
    )
    engine.run(1)
    state = store.load()
    assert state.shift_runs[old_run_id].status == "RECOVERED"
    assert state.shift_runs[old_run_id].ended_at
    assert tasks.get(task.id).status == "COMPLETED"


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
    engine = ShiftEngine(
        config,
        local_store(tmp_path),
        FailingRuntime(),
        github=FakeGitHub(),
        now=shift_moment(1),
    )
    report = engine.run(1)
    assert report["errors"]
    assert "provider unavailable" in " ".join(report["errors"])


def test_shift_terminates_and_reports(tmp_path):
    config = engine_config()
    engine = ShiftEngine(
        config,
        local_store(tmp_path),
        FakeRuntime(),
        github=FakeGitHub(),
        now=shift_moment(1),
    )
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
    engine = ShiftEngine(
        config, store, runtime, github=FakeGitHub(), now=shift_moment(2)
    )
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
    return (
        ShiftEngine(config, store, runtime, github=github, now=shift_moment(1)),
        store,
        task,
    )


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
    assert saved.branch == result.branch
    assert saved.pull_request_url == result.url
    assert len(github.calls) == 1
    assert github.reset_calls == ["main"]
    assert report["github_changes"][0]["pull_request"] == result.url
    assert report["errors"] == []
    assert not any(
        event.get("event") == "no_changes" for event in saved.execution_history
    )


def test_completed_task_is_not_marked_when_persistence_fails(tmp_path):
    github = PersistingGitHub(error=GitHubError("push denied"))
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "PENDING"
    assert "push denied" in saved.last_error
    assert any("push denied" in value for value in report["errors"])
    assert github.resets == 1
    assert github.reset_calls == ["main"]


def test_failed_persistence_records_pushed_branch_for_retry(tmp_path):
    error = GitHubError("pull request create failed")
    setattr(error, "branch", "opencore/task-partial")
    setattr(error, "commit", "abc123")
    github = PersistingGitHub(error=error)
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "PENDING"
    assert saved.branch == "opencore/task-partial"
    assert "pull request create failed" in saved.last_error
    assert github.reset_calls == ["main"]
    assert report["errors"]


def test_repository_task_resumes_recorded_branch_and_persists_delivery(tmp_path):
    result = PullRequestResult(
        branch="opencore/task-abc",
        url="https://github.com/mahithpaulin/opencore/pull/99",
        commit="deadbeef",
    )
    github = PersistingGitHub(result=result)
    engine, store, task = _repo_task_engine(tmp_path, github)
    TaskService(store).record_delivery(task.id, branch="opencore/task-retry")
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "COMPLETED"
    assert github.checkouts == [("opencore/task-retry", "main")]
    assert github.calls[0][1].get("branch") == "opencore/task-retry"
    assert saved.branch == result.branch
    assert saved.pull_request_url == result.url
    assert report["errors"] == []


def test_completed_no_change_task_does_not_require_persisted_changes(tmp_path):
    github = PersistingGitHub(result=None)
    engine, store, task = _repo_task_engine(tmp_path, github)
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "COMPLETED"
    assert report["github_changes"] == []
    assert report["errors"] == []


def test_repository_task_fails_closed_when_repo_is_not_configured(tmp_path):
    config = engine_config()
    store = local_store(tmp_path)
    task = TaskService(store).create(
        "unknown repo task",
        "make a change",
        priority=99,
        tags=["repo:someone/unknown"],
    )
    runtime = FakeRuntime([
        {"tasks": [], "next_shift_plan": []},
        {"status": "COMPLETED", "summary": "implemented"},
    ])
    engine = ShiftEngine(
        config,
        store,
        runtime,
        github=PersistingGitHub(result=None),
        now=shift_moment(1),
    )
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "PENDING"
    assert "not configured" in saved.last_error
    assert any("verification failed" in value for value in report["errors"])


def test_repository_task_fails_closed_when_auto_pull_requests_disabled(tmp_path):
    config = engine_config()
    repository = next(
        item for item in config.repositories if item.slug == "mahithpaulin/opencore"
    )
    repository.auto_pull_requests = False
    repository.verification_commands = []
    store = local_store(tmp_path)
    task = TaskService(store).create(
        "disabled persistence task",
        "make a change",
        priority=99,
        tags=["repo:mahithpaulin/opencore"],
    )
    runtime = FakeRuntime([
        {"tasks": [], "next_shift_plan": []},
        {"status": "COMPLETED", "summary": "implemented"},
    ])
    github = PersistingGitHub(result=None)
    engine = ShiftEngine(
        config, store, runtime, github=github, now=shift_moment(1)
    )
    report = engine.run(1)
    saved = TaskService(store).get(task.id)
    assert saved.status == "PENDING"
    assert "auto_pull_requests is disabled" in saved.last_error
    assert github.calls == []
    assert report["errors"]


def test_planner_payload_is_validated_and_repository_allowlisted(tmp_path):
    config = engine_config()
    repository = next(
        item for item in config.repositories if item.slug == "mahithpaulin/opencore"
    )
    repository.verification_commands = []
    store = local_store(tmp_path)
    runtime = FakeRuntime([
        {
            "tasks": [
                {
                    "title": "Valid repo task",
                    "description": "Do the work",
                    "priority": "not-a-number",
                    "goal_id": ["invalid"],
                    "tags": "not-a-list",
                    "repository": "mahithpaulin/opencore",
                },
                {
                    "title": "Unknown repo task",
                    "description": "Do the work",
                    "priority": 120,
                    "tags": ["clean"],
                    "repository": "evil/repository",
                },
            ],
            "next_shift_plan": "not-a-list",
        },
        {"status": "COMPLETED", "summary": "done"},
        {"status": "COMPLETED", "summary": "done"},
    ])
    engine = ShiftEngine(
        config,
        store,
        runtime,
        github=PersistingGitHub(result=None),
        now=shift_moment(1),
    )
    report = engine.run(1)
    tasks = {
        task.title: task for task in store.load().tasks.values()
    }
    valid = tasks["Valid repo task"]
    assert valid.priority == 50
    assert valid.goal_id is None
    assert "repo:mahithpaulin/opencore" in valid.tags
    unknown = tasks["Unknown repo task"]
    assert unknown.priority == 100
    assert "repo:evil/repository" not in unknown.tags
    assert report["next_shift_plan"] == []
    assert report["errors"] == []


def test_planner_skips_tasks_that_duplicate_active_titles(tmp_path):
    config = engine_config()
    store = local_store(tmp_path)
    service = TaskService(store)
    existing = service.create("Keep this task unique", "existing work", priority=80)
    runtime = FakeRuntime([
        {
            "tasks": [
                {
                    "title": "  keep this task UNIQUE ",
                    "description": "duplicate of active task",
                },
                {
                    "title": "Fresh task",
                    "description": "new work",
                },
                {
                    "title": "fresh TASK",
                    "description": "duplicate within same plan",
                },
            ],
            "next_shift_plan": [],
        },
        {"status": "COMPLETED", "summary": "done"},
    ])
    engine = ShiftEngine(
        config,
        store,
        runtime,
        github=PersistingGitHub(result=None),
        now=shift_moment(1),
    )
    report = engine.run(1)
    titles = [task.title for task in store.load().tasks.values()]
    assert titles.count(existing.title) == 1
    assert titles.count("Fresh task") == 1
    assert service.get(existing.id).status == "COMPLETED"
    assert report["errors"] == []


def test_checkpoint_payload_is_bounded_in_durable_state(tmp_path):
    store = local_store(tmp_path)
    service = TaskService(store)
    task = service.create("large checkpoint", "work")
    service.checkpoint(
        task.id,
        "model-result",
        {
            "blob": "x" * 100_000,
            "items": ["y" * 5000 for _ in range(200)],
            "nested": {"deep": {"a": {"b": {"c": {"d": {"e": "z" * 5000}}}}}},
        },
    )
    stored = store.load().checkpoints[task.id]
    encoded = json.dumps(stored.data)
    assert len(encoded) <= 17_000
    assert len(json.dumps(store.load().to_dict())) < 60_000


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


def test_prepare_pull_request_retry_reuses_branch_after_pr_create_failure(tmp_path):
    import pytest

    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", str(work)], check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=work, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=work, check=True)
    (work / "file.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=work, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=work, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(origin)], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "-u", "origin", "main"], cwd=work, check=True)
    (work / "file.txt").write_text("changed\n", encoding="utf-8")
    state = {"fail": True}

    def runner(command, **kwargs):
        if command[0] == "gh":
            if command[1:3] == ["pr", "list"]:
                return subprocess.CompletedProcess(command, 0, "", "")
            if command[1:3] == ["pr", "create"]:
                if state["fail"]:
                    return subprocess.CompletedProcess(
                        command, 1, "", "API rate limit exceeded"
                    )
                return subprocess.CompletedProcess(
                    command,
                    0,
                    "https://github.com/mahithpaulin/opencore/pull/9\n",
                    "",
                )
        return subprocess.run(command, **kwargs)

    service = GitHubService(runner=runner)
    with pytest.raises(GitHubRateLimitError) as caught:
        service.prepare_pull_request(
            "mahithpaulin/opencore",
            work,
            "task-retry",
            "retry push",
            "summary",
        )
    branch = getattr(caught.value, "branch", None)
    assert branch and branch.startswith("opencore/task-task-retry-")
    commit = caught.value.commit
    assert commit
    branches = subprocess.run(
        ["git", "branch", "-r"], cwd=work, capture_output=True, text=True, check=True
    ).stdout
    assert branch in branches

    # The next task must not reuse the failed task's branch.
    service.reset_workspace(work, base_branch="main")
    current = subprocess.run(
        ["git", "rev-parse", "--abbrev-ref", "HEAD"],
        cwd=work,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert current == "main"
    (work / "file.txt").write_text("second task\n", encoding="utf-8")
    state["fail"] = False
    second = service.prepare_pull_request(
        "mahithpaulin/opencore",
        work,
        "task-second",
        "second task",
        "summary",
    )
    assert second is not None
    assert second.branch.startswith("opencore/task-task-second-")
    assert second.branch != branch

    # A retry after push but before PR creation resumes the recorded branch
    # with no staged changes and still creates the missing pull request.
    service.reset_workspace(work, base_branch="main")
    service.checkout_branch(work, branch, base_branch="main")
    retried = service.prepare_pull_request(
        "mahithpaulin/opencore",
        work,
        "task-retry",
        "retry push",
        "summary",
        branch=branch,
    )
    assert retried is not None
    assert retried.branch == branch
    assert retried.commit == commit
    assert retried.url == "https://github.com/mahithpaulin/opencore/pull/9"


def test_prepare_pull_request_commits_pushes_and_reuses_open_pr(tmp_path):
    origin = tmp_path / "origin.git"
    work = tmp_path / "work"
    subprocess.run(["git", "init", "--bare", "-q", str(origin)], check=True)
    subprocess.run(["git", "init", "-q", str(work)], check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=work, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=work, check=True)
    (work / "file.txt").write_text("hello\n", encoding="utf-8")
    subprocess.run(["git", "add", "file.txt"], cwd=work, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=work, check=True)
    subprocess.run(["git", "remote", "add", "origin", str(origin)], cwd=work, check=True)
    subprocess.run(["git", "push", "-q", "-u", "origin", "HEAD"], cwd=work, check=True)
    (work / "file.txt").write_text("changed\n", encoding="utf-8")

    gh_calls = []

    def runner(command, **kwargs):
        if command[0] == "gh":
            gh_calls.append(command)
            return subprocess.CompletedProcess(
                command,
                0,
                "https://github.com/mahithpaulin/opencore/pull/7\n",
                "",
            )
        return subprocess.run(command, **kwargs)

    service = GitHubService(runner=runner)
    result = service.prepare_pull_request(
        "mahithpaulin/opencore",
        work,
        "task-push",
        "push change",
        "summary",
    )
    assert result is not None
    assert result.branch.startswith("opencore/task-task-push-")
    assert result.commit
    assert result.url == "https://github.com/mahithpaulin/opencore/pull/7"
    branches = subprocess.run(
        ["git", "branch", "-r"], cwd=work, capture_output=True, text=True, check=True
    ).stdout
    assert result.branch in branches
    assert subprocess.run(
        ["git", "status", "--porcelain"], cwd=work, capture_output=True, text=True, check=True
    ).stdout.strip() == ""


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


def test_secret_patterns_ignore_benign_code_assignments():
    assert not contains_secret('token = environment.get("GH_TOKEN")')
    assert not contains_secret("fallback_token=fallback_token,")
    assert not contains_secret('token = (args.key or "").strip()')
    assert contains_secret('password = "hunter2hunter2"')
    assert contains_secret('"token": "abc12345"')


def _init_git_repo(path):
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=path, check=True)


def test_staged_scan_only_checks_added_lines(tmp_path):
    _init_git_repo(tmp_path)
    existing = 'token = environment.get("GH_TOKEN")\nfallback_token=fallback_token,\n'
    (tmp_path / "service.py").write_text(existing, encoding="utf-8")
    subprocess.run(["git", "add", "service.py"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    (tmp_path / "service.py").write_text(
        existing + 'print("safe change")\n', encoding="utf-8"
    )
    result = GitHubService().prepare_pull_request(
        "mahithpaulin/opencore",
        tmp_path,
        "task-safe-edit",
        "edit file with legacy token mentions",
        "summary",
        allow_push=False,
    )
    assert result is not None
    assert result.commit


def test_staged_diff_mentioning_rate_limit_is_not_a_github_error(tmp_path):
    import pytest

    _init_git_repo(tmp_path)
    (tmp_path / "notes.md").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "notes.md"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    (tmp_path / "notes.md").write_text(
        "Error handling notes: classify API rate limit exceeded responses.\n",
        encoding="utf-8",
    )
    result = GitHubService().prepare_pull_request(
        "mahithpaulin/opencore",
        tmp_path,
        "task-rate-limit-doc",
        "document rate limit errors",
        "summary",
        allow_push=False,
    )
    assert result is not None
    assert result.commit

    def failing_runner(command, **kwargs):
        return subprocess.CompletedProcess(
            command, 1, "", "API rate limit exceeded"
        )

    with pytest.raises(GitHubRateLimitError):
        GitHubService(runner=failing_runner).repository_snapshot(
            "mahithpaulin/opencore"
        )


def test_staged_scan_rejects_new_secret_in_added_lines(tmp_path):
    import pytest

    _init_git_repo(tmp_path)
    (tmp_path / "config.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "config.txt"], cwd=tmp_path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=tmp_path, check=True)
    synthetic = "token=" + "sensitive" + "-test-" + "value-" + "123456"
    (tmp_path / "config.txt").write_text("base\n" + synthetic + "\n", encoding="utf-8")
    with pytest.raises(GitHubError):
        GitHubService().prepare_pull_request(
            "mahithpaulin/opencore",
            tmp_path,
            "task-secret",
            "leak secret",
            "summary",
            allow_push=False,
        )


def test_opencode_cli_check_uses_supported_interface():
    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout="2.5.1\n", stderr="")

    runtime = OpenCodeRuntime(model="opencode/test", runner=runner)
    ready, version = runtime.check()
    assert ready and version == "2.5.1"
    assert calls[1][1:3] == ["run", "--help"]


def test_opencode_runtime_uses_standalone_when_supported():
    import subprocess

    from agent.runtime.base import RuntimeRequest

    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="2.6.4\n", stderr="")
        if command[1:3] == ["run", "--help"]:
            return subprocess.CompletedProcess(
                command, 0, stdout="--pure\n--standalone\n--title <title>\n", stderr=""
            )
        return subprocess.CompletedProcess(
            command,
            0,
            stdout='{"type":"text","part":{"type":"text","text":"FINAL_JSON\\n{}"}}',
            stderr="",
        )

    runtime = OpenCodeRuntime(model="opencode/test", runner=runner)
    result = runtime.run(
        RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30)
    )
    assert result.success
    run_calls = [command for command in calls if command[1:2] == ["run"] and "--help" not in command]
    assert "--standalone" in run_calls[0]
    assert "--pure" in run_calls[0]
    assert run_calls[0][run_calls[0].index("--title") + 1] == "OpenCore task"


def test_json_event_parser_accepts_trailing_json_without_sentinel():
    event = json.dumps({
        "type": "text",
        "part": {"type": "text", "text": json.dumps({"tasks": [], "next_shift_plan": []})},
    })
    parsed = _parse_output(event, "FINAL_JSON")
    assert parsed.structured == {"tasks": [], "next_shift_plan": []}


def test_json_event_parser_ignores_recoverable_tool_errors():
    events = "\n".join([
        json.dumps({
            "type": "tool_use",
            "part": {
                "type": "tool",
                "state": {
                    "status": "error",
                    "error": {"type": "tool.execution", "message": "File not found: memory.md"},
                },
            },
        }),
        json.dumps({
            "type": "text",
            "part": {
                "type": "text",
                "text": 'FINAL_JSON\n{"status":"COMPLETED","summary":"done"}',
            },
        }),
    ])
    parsed = _parse_output(events, "FINAL_JSON")
    assert parsed.error is None
    assert parsed.structured == {"status": "COMPLETED", "summary": "done"}


def test_opencode_runtime_succeeds_after_tool_error_event():
    import subprocess

    from agent.runtime.base import RuntimeRequest

    def runner(command, **kwargs):
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="2.6.4\n", stderr="")
        if command[1:3] == ["run", "--help"]:
            return subprocess.CompletedProcess(command, 0, stdout="--standalone\n", stderr="")
        payload = "\n".join([
            json.dumps({
                "type": "tool_use",
                "part": {
                    "type": "tool",
                    "state": {
                        "status": "error",
                        "error": {"type": "tool.execution", "message": "File not found: memory.md"},
                    },
                },
            }),
            json.dumps({
                "type": "text",
                "part": {
                    "type": "text",
                    "text": 'FINAL_JSON\n{"status":"COMPLETED","summary":"done"}',
                },
            }),
        ])
        return subprocess.CompletedProcess(command, 0, stdout=payload, stderr="")

    runtime = OpenCodeRuntime(model="opencode/test", runner=runner, retries=1)
    result = runtime.run(RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30))
    assert result.success is True
    assert result.structured == {"status": "COMPLETED", "summary": "done"}


def test_opencode_runtime_surfaces_json_error_event_on_nonzero_exit():
    import subprocess

    from agent.runtime.base import RuntimeRequest

    calls = []
    sleeps = []

    def runner(command, **kwargs):
        calls.append(command)
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="2.6.4\n", stderr="")
        if command[1:3] == ["run", "--help"]:
            return subprocess.CompletedProcess(command, 0, stdout="--standalone\n", stderr="")
        payload = "\n".join([
            json.dumps({"type": "step_start", "sessionID": "ses_test"}),
            json.dumps({
                "type": "error",
                "sessionID": "ses_test",
                "error": {
                    "type": "provider.free-limit",
                    "message": "Free usage limit reached. Subscribe or switch models.",
                    "status": 429,
                    "retryAfterMs": 60000,
                },
            }),
        ])
        return subprocess.CompletedProcess(command, 1, stdout=payload, stderr="")

    runtime = OpenCodeRuntime(
        model="opencode/test",
        runner=runner,
        retries=3,
        backoff_seconds=1,
        sleep=sleeps.append,
    )
    result = runtime.run(RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30))
    assert result.success is False
    assert "opencode exited with status 1" in result.error
    assert "provider.free-limit (HTTP 429)" in result.error
    assert "Free usage limit reached" in result.error
    assert "step_start" not in result.error
    run_calls = [command for command in calls if command[1] == "run" and "--format" in command]
    assert len(run_calls) == 1
    assert sleeps == []


def test_opencode_runtime_retries_transient_error_event_then_succeeds():
    import subprocess

    from agent.runtime.base import RuntimeRequest

    attempts = []
    sleeps = []

    def runner(command, **kwargs):
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="2.6.4\n", stderr="")
        if command[1:3] == ["run", "--help"]:
            return subprocess.CompletedProcess(command, 0, stdout="--standalone\n", stderr="")
        attempts.append(command)
        if len(attempts) == 1:
            payload = json.dumps({
                "type": "error",
                "error": {
                    "type": "provider.error",
                    "message": "connection reset by peer",
                    "status": 502,
                },
            })
            return subprocess.CompletedProcess(command, 1, stdout=payload, stderr="")
        payload = json.dumps({
            "type": "text",
            "part": {"type": "text", "text": "FINAL_JSON\n{}"},
        })
        return subprocess.CompletedProcess(command, 0, stdout=payload, stderr="")

    runtime = OpenCodeRuntime(
        model="opencode/test",
        runner=runner,
        retries=2,
        backoff_seconds=1,
        sleep=sleeps.append,
    )
    result = runtime.run(RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30))
    assert result.success is True
    assert result.structured == {}
    assert len(attempts) == 2
    assert sleeps == [1]


def test_opencode_runtime_requires_structured_plan_for_planning():
    import subprocess

    from agent.runtime.base import RuntimeRequest

    calls = []
    sleeps = []

    def runner(command, **kwargs):
        calls.append(command)
        if command[1] == "--version":
            return subprocess.CompletedProcess(command, 0, stdout="2.6.4\n", stderr="")
        if command[1:3] == ["run", "--help"]:
            return subprocess.CompletedProcess(command, 0, stdout="--standalone\n", stderr="")
        payload = json.dumps({
            "type": "text",
            "part": {"type": "text", "text": "I could not decide on any tasks."},
        })
        return subprocess.CompletedProcess(command, 0, stdout=payload, stderr="")

    runtime = OpenCodeRuntime(
        model="opencode/test",
        planner_agent="planner",
        runner=runner,
        retries=2,
        backoff_seconds=1,
        sleep=sleeps.append,
    )
    planning = runtime.run(
        RuntimeRequest(prompt="plan", workspace=".", timeout_seconds=30, purpose="planning")
    )
    assert planning.success is False
    assert "no structured JSON plan" in planning.error
    assert "I could not decide" in planning.error
    task = runtime.run(
        RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30, purpose="task")
    )
    assert task.success is True
    assert task.text == "I could not decide on any tasks."
    planner_calls = [
        command for command in calls
        if "--agent" in command and command[command.index("--agent") + 1] == "planner"
        and "--format" in command
    ]
    assert len(planner_calls) == 1
    assert sleeps == []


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
