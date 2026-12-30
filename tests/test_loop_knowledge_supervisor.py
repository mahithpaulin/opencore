from __future__ import annotations

import base64
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from agent.config import load_config
from agent.control import ControlService
from agent.engine import ShiftEngine
from agent.runtime.base import RuntimeRequest, RuntimeResult
from agent.runtime.endpoint import ColabEndpointWatcher
from agent.runtime.supervisor import ModelSupervisor
from agent.state import LocalStateStore
from agent.tasks.service import TaskService


ROOT = Path(__file__).resolve().parents[1]


class ScriptedRuntime:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests: list[RuntimeRequest] = []

    def check(self):
        return True, "scripted"

    def run(self, request):
        self.requests.append(request)
        value = self.responses.pop(0) if self.responses else {
            "status": "COMPLETED",
            "summary": "done",
        }
        if isinstance(value, RuntimeResult):
            return value
        return RuntimeResult(success=True, text=json.dumps(value), structured=value)


class FakeGitHub:
    def __init__(self, snapshot=None):
        self.snapshot = snapshot or {"metadata": {"nameWithOwner": "owner/repo"}, "open_issues": []}

    def repository_snapshot(self, slug):
        return self.snapshot


class StubRuntime:
    def __init__(self, result=None, healthy=True):
        self.result = result or RuntimeResult(success=True, text="ok", structured={"status": "COMPLETED"})
        self.healthy = healthy
        self.calls = 0

    def check(self):
        return self.healthy, "stub"

    def run(self, request):
        self.calls += 1
        return self.result


def _config(tmp_path, **runtime):
    config = load_config(ROOT)
    config.root = tmp_path
    config.raw.setdefault("autonomy", {})["seed_bootstrap_task"] = False
    config.raw.setdefault("runtime", {}).update(runtime)
    return config


def test_continuous_loop_scans_plans_executes_and_persists_knowledge(tmp_path):
    config = _config(
        tmp_path,
        continuous=True,
        run_attempt="loop-test",
        continuous_max_cycles=4,
        continuous_poll_seconds=1,
        continuous_observe_seconds=1,
        continuous_replan_minutes=1,
    )
    notes_dir = tmp_path / "knowledge" / "notes"
    notes_dir.mkdir(parents=True)
    (notes_dir / "finding.md").write_text("Useful durable finding from earlier run.", encoding="utf-8")
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    runtime = ScriptedRuntime(
        [
            # cycle 1 planner: creates a task from the scanned incomplete work
            {"tasks": [{"title": "Fix important bug", "description": "Repair it", "priority": 90}], "next_shift_plan": ["verify"]},
            # cycle 2 task execution
            {"status": "COMPLETED", "summary": "fixed"},
            # cycle 3 planner after completion: nothing else to do
            {"tasks": [], "next_shift_plan": ["idle"]},
        ]
    )
    engine = ShiftEngine(
        config,
        store,
        runtime,
        github=FakeGitHub(),
        sleep=lambda _: None,
    )
    report = engine.run(1)
    assert report["errors"] == []
    assert report["cycles"] == 4
    tasks = list(store.load().tasks.values())
    assert any(task.title == "Fix important bug" and task.status == "COMPLETED" for task in tasks)
    # Planner prompts carry the scanned incomplete work and run knowledge context.
    planner_prompts = [request.prompt for request in runtime.requests if request.purpose == "planning"]
    assert len(planner_prompts) >= 2
    assert "TRUSTED_INCOMPLETE_WORK" in planner_prompts[0]
    assert "RUN_KNOWLEDGE" in planner_prompts[0]
    task_prompts = [request.prompt for request in runtime.requests if request.purpose == "task"]
    assert task_prompts
    assert "knowledge/memory.md" in task_prompts[0]
    assert "Skip any of those files if missing" in task_prompts[0]
    # Knowledge folder exists inside the run workspace and records the loop.
    knowledge = tmp_path / "knowledge"
    for name in ("README.md", "memory.md", "open-work.md", "journal.md", "index.json"):
        assert (knowledge / name).exists(), name
    journal = (knowledge / "journal.md").read_text(encoding="utf-8")
    assert "cycle 1: scanned incomplete work" in journal
    assert "planner created 1 task" in journal
    assert "executed 1 task" in journal
    assert report["knowledge_dir"] == "knowledge"
    # Model-authored notes were ingested into durable memory.
    assert report["knowledge_updates"] >= 1
    memories = store.load().memory
    assert any(
        record.category == "knowledge" and "Useful durable finding" in record.content
        for record in memories
    )
    # Report is written to disk and includes loop metadata.
    report_json = tmp_path / "reports" / f"{report['shift_run_id']}.json"
    data = json.loads(report_json.read_text(encoding="utf-8"))
    assert data["cycles"] == 4
    assert data["knowledge_dir"] == "knowledge"


def test_scan_incomplete_work_reads_repository_signals(tmp_path):
    config = _config(tmp_path)
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    tasks = TaskService(store)
    pending = tasks.create("Resume me", "work", 80)
    failed = tasks.create("Broken task", "work", 70)
    tasks.fail(failed.id, "boom", retryable=False)
    engine = ShiftEngine(config, store, ScriptedRuntime([]), github=FakeGitHub())
    observations = {
        "owner/repo": {
            "metadata": {"nameWithOwner": "owner/repo"},
            "open_issues": [
                {"number": 7, "title": "Bug report", "labels": ["bug"], "is_pull_request": False, "created_at": "2026-01-01T00:00:00Z", "url": "u1"},
                {"number": 8, "title": "Open PR", "labels": [], "is_pull_request": True, "created_at": "2026-01-02T00:00:00Z", "url": "u2"},
            ],
            "workflow_runs": [
                {"name": "CI", "status": "completed", "conclusion": "failure", "created_at": "2026-01-03T00:00:00Z", "url": "u3"},
            ],
            "branches": [
                {"name": "main"},
                {"name": "opencore/fix-loop"},
            ],
        }
    }
    scan = engine._scan_incomplete_work(observations)
    assert [item["id"] for item in scan["tasks"]["pending_ready"]] == [pending.id]
    assert [item["id"] for item in scan["tasks"]["failed"]] == [failed.id]
    repos = scan["repositories"]
    assert repos["open_issues"][0]["number"] == 7
    assert repos["open_pull_requests"][0]["number"] == 8
    assert repos["failing_workflows"][0]["name"] == "CI"
    assert [branch["name"] for branch in repos["opencore_branches"]] == ["opencore/fix-loop"]


def test_model_supervisor_sticks_to_fallback_then_recovers_primary():
    now = [0.0]
    probe_state = {"ok": False}
    failures: list[tuple[str, str]] = []

    class Primary:
        def __init__(self):
            self.calls = 0

        def check(self):
            return True, "primary"

        def run(self, request):
            self.calls += 1
            return RuntimeResult(success=True, text="primary", structured={"status": "COMPLETED"})

    primary = Primary()
    fallback = StubRuntime()
    supervisor = ModelSupervisor(
        {"colab": primary, "deepseek": fallback},
        primary="colab",
        fallback="deepseek",
        probe=lambda name: (probe_state["ok"], "healthy" if probe_state["ok"] else "tunnel down"),
        on_primary_failure=lambda profile, reason: failures.append((profile, reason)),
        primary_retry_seconds=10,
        clock=lambda: now[0],
    )
    supervisor._mark_primary_down("tunnel reset", source="request")
    result = supervisor.run(RuntimeRequest(prompt="x", workspace=".", timeout_seconds=5, purpose="planning"))
    assert result.success
    assert primary.calls == 0
    assert fallback.calls == 1
    assert failures == [("colab", "tunnel reset")]
    status = supervisor.status()
    assert status["primary_healthy"] is False
    assert status["active"] == "deepseek"
    assert any(event["action"] == "fallback" for event in status["events"])

    # Still inside the retry window: keep using DeepSeek without calling Colab.
    now[0] = 5
    fallback.result = RuntimeResult(success=True, text="ok", structured={"status": "COMPLETED"})
    result = supervisor.run(RuntimeRequest(prompt="y", workspace=".", timeout_seconds=5, purpose="task"))
    assert result.success and primary.calls == 0 and fallback.calls == 2

    # Retry window elapsed but probe still fails: stay on DeepSeek.
    now[0] = 11
    supervisor.run(RuntimeRequest(prompt="z", workspace=".", timeout_seconds=5, purpose="task"))
    assert primary.calls == 0 and fallback.calls == 3

    # Background Colab recovers; next probe promotes Colab back to primary.
    probe_state["ok"] = True
    now[0] = 22
    result = supervisor.run(RuntimeRequest(prompt="w", workspace=".", timeout_seconds=5, purpose="task"))
    assert result.success and primary.calls == 1
    status = supervisor.status()
    assert status["primary_healthy"] is True
    assert status["active"] == "colab"
    assert any(event["action"] == "primary_recovered" for event in status["events"])


def test_supervisor_starts_on_fallback_when_primary_known_down():
    probe_calls = []
    primary = StubRuntime()
    fallback = StubRuntime()
    supervisor = ModelSupervisor(
        {"colab": primary, "deepseek": fallback},
        primary="colab",
        fallback="deepseek",
        probe=lambda name: probe_calls.append(name) or (False, "down"),
        primary_retry_seconds=30,
        clock=lambda: 0.0,
        initial_down_reason="colab unavailable",
    )
    result = supervisor.run(RuntimeRequest(prompt="x", workspace=".", timeout_seconds=5))
    assert result.success
    assert primary.calls == 0
    assert fallback.calls == 1
    assert probe_calls == []
    assert supervisor.status()["active"] == "deepseek"


def test_request_colab_recovery_is_coalesced(tmp_path):
    config = _config(tmp_path)
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    control = ControlService(store, config)
    assert control.request_colab_recovery("tunnel down", cooldown_seconds=600) is True
    assert control.request_colab_recovery("tunnel down again", cooldown_seconds=600) is False
    state = controller_state = store.load().control
    assert controller_state["colab_recovery_reason"] == "tunnel down"
    assert controller_state["colab_recovery_count"] == 1
    old = (datetime.now(timezone.utc) - timedelta(seconds=700)).isoformat(timespec="seconds").replace("+00:00", "Z")
    store.mutate(lambda s: s.control.__setitem__("colab_recovery_requested_at", old))
    assert control.request_colab_recovery("second outage", cooldown_seconds=600) is True
    assert store.load().control["colab_recovery_count"] == 2
    assert "colab_recovery_reason" in state


def test_knowledge_ingest_is_idempotent_and_does_not_rewrite_state(tmp_path):
    from agent.knowledge import KnowledgeBase
    from agent.memory.service import MemoryService

    config = _config(tmp_path)
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    memory = MemoryService(store)
    knowledge = KnowledgeBase(tmp_path, str(config.runtime.get("knowledge_dir", "knowledge")))
    note = tmp_path / "knowledge" / "notes" / "finding.md"
    note.parent.mkdir(parents=True)
    note.write_text("Durable finding worth keeping.", encoding="utf-8")
    assert knowledge.ingest_notes(memory) == 1
    first = store.load()
    assert len(first.memory) == 1
    # A second sync with the same note must not add a record or bump state.
    assert knowledge.ingest_notes(memory) == 0
    second = store.load()
    assert second.revision == first.revision
    assert len(second.memory) == 1
    assert second.memory[0].category == "knowledge"


def test_planner_repeating_completed_title_is_not_created_or_mutated(tmp_path):
    config = _config(tmp_path)
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    tasks = TaskService(store)
    engine = ShiftEngine(config, store, ScriptedRuntime([]), github=FakeGitHub())
    plan = {
        "tasks": [
            {
                "title": "Repeat me",
                "description": "Do the thing",
                "priority": 80,
            }
        ],
        "next_shift_plan": [],
    }
    created = engine._create_planned_tasks(plan, "run-1")
    assert len(created) == 1
    task_id = created[0]
    tasks.update_status(task_id, "COMPLETED", result_summary="done")
    before = store.load().revision
    # The planner suggesting the same terminal title again in the same run
    # must not count as a new task or write durable state.
    assert engine._create_planned_tasks(plan, "run-1") == []
    assert store.load().revision == before
    assert len(store.load().tasks) == 1


def test_continuous_loop_does_not_spin_when_planner_repeats_terminal_title(tmp_path):
    config = _config(
        tmp_path,
        continuous=True,
        run_attempt="repeat",
        continuous_max_cycles=5,
        continuous_poll_seconds=1,
        continuous_observe_seconds=1,
        continuous_replan_minutes=1,
    )
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    duplicate_plan = {
        "tasks": [{"title": "Repeat task", "description": "Do once", "priority": 80}],
        "next_shift_plan": [],
    }
    runtime = ScriptedRuntime(
        [
            duplicate_plan,
            {"status": "COMPLETED", "summary": "finished"},
            duplicate_plan,
        ]
    )
    engine = ShiftEngine(
        config,
        store,
        runtime,
        github=FakeGitHub(),
        sleep=lambda _: None,
    )
    report = engine.run(1)
    assert report["cycles"] == 5
    planner_calls = [r for r in runtime.requests if r.purpose == "planning"]
    assert len(planner_calls) == 2
    assert len(store.load().tasks) == 1


def test_idle_task_operations_do_not_mutate_state(tmp_path):
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    service = TaskService(store)
    task = service.create("only task", "work", 90)
    claimed = service.claim_next("worker")
    assert claimed.id == task.id
    revision = store.load().revision
    # Nothing expired yet, and nothing else is claimable.
    assert service.recover_expired(datetime.now(timezone.utc)) == []
    assert service.claim_next("worker-2") is None
    assert store.load().revision == revision
    # Creating an existing idempotency key is also a no-op.
    created = service.create("only task", "work", 90, idempotency_key="only-key")
    revision = store.load().revision
    again = service.create("different text", "work", 10, idempotency_key="only-key")
    assert again.id == created.id
    assert store.load().revision == revision


def test_colab_endpoint_watcher_updates_base_url_env(monkeypatch):
    monkeypatch.setenv("GH_TOKEN", "test-token")
    monkeypatch.setenv("OPENCORE_COLAB_BASE_URL", "https://old-tunnel.example/v1")
    payload = {
        "content": base64.b64encode(
            json.dumps({"base_url": "https://new-tunnel.example"}).encode("utf-8")
        ).decode("ascii")
    }

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return json.dumps(payload).encode("utf-8")

    seen = []

    def opener(request, timeout=10):
        seen.append(request.full_url)
        return Response()

    watcher = ColabEndpointWatcher(
        repo="mahithpaulin/opencore",
        branch="opencore-state",
        path="opencore/colab_endpoint.json",
        interval_seconds=0,
        opener=opener,
    )
    changed, note = watcher.refresh()
    assert changed is True
    assert "old-tunnel.example" in note and "new-tunnel.example" in note
    assert "opencore/colab_endpoint.json?ref=opencore-state" in seen[0]
    import os

    assert os.environ["OPENCORE_COLAB_BASE_URL"] == "https://new-tunnel.example/v1"
    # Same endpoint again is a no-op.
    changed, _ = watcher.refresh()
    assert changed is False
    # Invalid endpoint payloads never overwrite the env var.
    payload["content"] = base64.b64encode(json.dumps({"base_url": "http://insecure.example"}).encode()).decode()
    changed, _ = watcher.refresh()
    assert changed is False
    assert os.environ["OPENCORE_COLAB_BASE_URL"] == "https://new-tunnel.example/v1"
