from __future__ import annotations

import json
import subprocess

from agent.config import load_config
from agent.control import ControlService, issue_command_key, parse_command
from agent.inbox import (
    REQUEST_LABEL,
    flush_pending_replies,
    handle_control_commands,
    poll_requests,
    request_from_issue,
)
from agent.runtime.base import RuntimeRequest, RuntimeResult
from agent.runtime.fallback import FallbackRuntime
from agent.runtime.opencode import OpenCodeRuntime
from agent.state import LocalStateStore
from agent.tasks.service import TaskService

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _control(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENCORE_COLAB_BASE_URL", raising=False)
    monkeypatch.delenv("OPENCORE_COLAB_API_KEY", raising=False)
    store = LocalStateStore(tmp_path / "state.json", "opencore")
    control = ControlService(store, load_config(ROOT))
    return store, control


def test_parse_command_accepts_slash_commands_only():
    assert parse_command("/model colab") == ("model", "colab")
    assert parse_command("  /Status  ") == ("status", "")
    assert parse_command("/help") == ("help", "")
    assert parse_command("fix the /model parser") is None
    assert parse_command("/unknown thing") is None


def test_profile_is_persisted_and_resolved(tmp_path, monkeypatch):
    store, control = _control(tmp_path, monkeypatch)
    assert control.current_profile() == "auto"
    assert control.set_profile("qwen", by="phone") == "colab"
    assert control.current_profile() == "colab"
    assert store.load().control["model_profile_updated_by"] == "phone"
    # Without a configured endpoint, colab downgrades to the fallback profile.
    plan = control.resolve()
    assert plan.primary.profile == "deepseek"
    assert plan.primary.downgraded is True


def test_auto_prefers_healthy_colab_and_keeps_fallback(tmp_path, monkeypatch):
    _, control = _control(tmp_path, monkeypatch)
    monkeypatch.setattr(control, "probe", lambda profile, timeout=5.0: (True, "healthy"))
    plan = control.resolve()
    assert plan.primary.profile == "colab"
    assert plan.primary.model == "qwen4-colab/qwen4-35b-a3b-uncensored"
    assert plan.primary.credential_env == "OPENCORE_COLAB_API_KEY"
    assert "OPENCORE_COLAB_BASE_URL" in plan.primary.extra_env
    assert plan.fallback is not None and plan.fallback.profile == "deepseek"


def test_explicit_profile_uses_healthy_colab_as_fallback(tmp_path, monkeypatch):
    _, control = _control(tmp_path, monkeypatch)
    control.set_profile("deepseek")
    monkeypatch.setattr(control, "probe", lambda profile, timeout=5.0: (False, "tunnel down"))
    plan = control.resolve()
    assert plan.primary.profile == "deepseek"
    assert plan.fallback is None
    monkeypatch.setattr(control, "probe", lambda profile, timeout=5.0: (True, "healthy"))
    plan = control.resolve()
    assert plan.primary.profile == "deepseek"
    assert plan.fallback is not None and plan.fallback.profile == "colab"


def test_probe_requires_url_and_key(tmp_path, monkeypatch):
    _, control = _control(tmp_path, monkeypatch)
    ok, reason = control.probe("colab")
    assert ok is False
    assert "OPENCORE_COLAB_BASE_URL" in reason


def test_model_command_replies_and_dedupes(tmp_path, monkeypatch):
    store, control = _control(tmp_path, monkeypatch)
    monkeypatch.setattr(control, "probe", lambda profile, timeout=5.0: (False, "tunnel down"))
    key = issue_command_key(5, "/model colab")
    reply = control.handle("/model colab", by="github_issue:5", dedupe_key=key)
    assert reply is not None
    assert "set to `colab`" in reply
    assert "tunnel down" in reply
    assert store.load().control["model_profile"] == "colab"
    # Replaying the same issue command never repeats the reply or side effects.
    assert control.handle("/model colab", by="github_issue:5", dedupe_key=key) is None
    reply = control.handle("/model free", by="github_issue:5")
    assert "deepseek" in reply
    assert store.load().control["model_profile"] == "deepseek"
    status = control.handle("/status")
    assert "deepseek" in status


def test_unknown_profile_lists_available(tmp_path, monkeypatch):
    _, control = _control(tmp_path, monkeypatch)
    reply = control.handle("/model banana")
    assert "Unknown model profile" in reply
    assert "colab" in reply


def test_inbox_routes_commands_without_creating_tasks(tmp_path, monkeypatch):
    store, control = _control(tmp_path, monkeypatch)
    tasks = TaskService(store)
    issue = {
        "number": 9,
        "title": "/model colab",
        "body": "",
        "labels": [{"name": REQUEST_LABEL}],
        "author_association": "OWNER",
    }
    request = request_from_issue(issue)
    remaining, results = handle_control_commands(control, [request])
    assert remaining == []
    assert results[0]["command"] is True
    assert results[0]["issue_number"] == 9
    assert store.load().control["model_profile"] == "colab"
    assert list(store.load().tasks.values()) == []
    titled = request_from_issue(
        {**issue, "number": 11, "title": "/status", "body": "Phone status check"}
    )
    assert titled is not None and parse_command(titled.text) == ("status", "")
    normal = request_from_issue(
        {**issue, "number": 10, "title": "Normal task", "body": "Do the thing"}
    )
    remaining, results = handle_control_commands(control, [normal])
    assert len(remaining) == 1 and results == []


def test_failed_issue_command_reply_is_persisted_and_retried(tmp_path, monkeypatch):
    from agent import inbox

    store, control = _control(tmp_path, monkeypatch)
    tasks = TaskService(store)
    monkeypatch.setattr(control, "probe", lambda profile, timeout=10.0: (False, "tunnel down"))
    issue = {
        "number": 21,
        "title": "/model colab",
        "body": "",
        "labels": [{"name": REQUEST_LABEL}],
        "author_association": "OWNER",
    }
    request = request_from_issue(issue)
    calls = []

    def failing_comment(repo, number, body):
        calls.append((repo, number, body))
        return False

    monkeypatch.setattr(inbox, "comment_on_issue", failing_comment)
    remaining, results = handle_control_commands(control, [request], repo="owner/repo")
    assert remaining == []
    assert results[0]["replied"] is False
    assert results[0]["queued_reply"] is True
    pending = control.pending_replies("owner/repo")
    assert len(pending) == 1
    assert pending[0]["issue_number"] == 21
    assert "set to `colab`" in pending[0]["body"]
    # Replaying the same command must not overwrite the pending reply.
    _, replay = handle_control_commands(control, [request], repo="owner/repo")
    assert replay[0]["handled"] is False

    monkeypatch.setattr(inbox, "comment_on_issue", lambda repo, number, body: True)
    delivered = flush_pending_replies(control, "owner/repo")
    assert delivered == [{"key": pending[0]["key"], "issue_number": 21, "replied": True}]
    assert control.pending_replies("owner/repo") == []


def test_poll_requests_flushes_pending_replies_before_polling(tmp_path, monkeypatch):
    from agent import inbox

    store, control = _control(tmp_path, monkeypatch)
    control.queue_reply("issue-22:abc", 22, "Model profile set to `deepseek`.", repo="owner/repo")
    posted = []
    monkeypatch.setattr(
        inbox,
        "comment_on_issue",
        lambda repo, number, body: posted.append((repo, number, body)) or True,
    )
    monkeypatch.setattr(inbox, "list_labeled_issues", lambda repo: [])
    assert poll_requests(
        TaskService(store), "owner/repo", set(), control=control
    ) == []
    assert posted == [("owner/repo", 22, "Model profile set to `deepseek`.")]
    assert control.pending_replies("owner/repo") == []


def test_fallback_runtime_switches_on_failure():
    class Runtime:
        def __init__(self, result):
            self.result = result

        def check(self):
            return True, "fake"

        def run(self, request):
            return self.result

    primary = Runtime(RuntimeResult(success=False, error="tunnel down"))
    fallback = Runtime(RuntimeResult(success=True, text="ok", structured={"status": "COMPLETED"}))
    runtime = FallbackRuntime(primary, fallback, primary_name="colab", fallback_name="deepseek")
    result = runtime.run(RuntimeRequest(prompt="x", workspace=".", timeout_seconds=5))
    assert result.success is True
    assert result.usage["fallback"]["from"] == "colab"
    assert result.usage["fallback"]["to"] == "deepseek"
    assert runtime.fallback_events


def test_trim_state_bounds_snapshot_and_keeps_active_work():
    from agent.domain import AgentState, trim_state

    state = AgentState(agent_id="opencore")
    from agent.domain import Task, ShiftRun

    for index in range(80):
        state.tasks[f"t{index}"] = Task(
            id=f"t{index}",
            title=f"task {index}",
            description="d",
            priority=50,
            status="COMPLETED",
            created_at="2026-01-01T00:00:00Z",
            last_updated=f"2026-01-01T00:{index:02d}:00Z",
            goal_id=None,
            execution_history=[],
            checkpoint=None,
            expected_result="",
        )
    state.tasks["active"] = Task(
        id="active",
        title="active",
        description="d",
        priority=50,
        status="PENDING",
        created_at="2026-01-01T00:00:00Z",
        last_updated="2026-01-01T00:00:00Z",
        goal_id=None,
        execution_history=[],
        checkpoint=None,
        expected_result="",
    )
    for index in range(20):
        run_id = f"r{index}"
        state.shift_runs[run_id] = ShiftRun(
            id=run_id,
            expected_shift=1,
            actual_shift=1,
            status="RUNNING" if run_id == "r0" else "COMPLETED",
            started_at=f"2026-01-01T{index:02d}:00:00Z",
        )
    trim_state(state, max_terminal_tasks=5, max_shift_runs=3)
    assert len(state.tasks) == 6 and "active" in state.tasks
    assert "r0" in state.shift_runs
    assert len(state.shift_runs) <= 4


def test_opencode_runtime_uses_one_shot_planner_agent():
    import json
    import subprocess

    from agent.runtime.base import RuntimeRequest

    calls = []

    def runner(command, **kwargs):
        calls.append(command)
        payload = json.dumps(
            {
                "type": "text",
                "part": {
                    "type": "text",
                    "text": 'FINAL_JSON\n{"tasks": [], "next_shift_plan": []}',
                },
            }
        )
        return subprocess.CompletedProcess(command, 0, stdout=payload, stderr="")

    runtime = OpenCodeRuntime(
        model="qwen4-colab/qwen4",
        agent="opencore",
        planner_agent="planner",
        runner=runner,
    )
    planner = runtime.run(
        RuntimeRequest(
            prompt="plan",
            workspace=".",
            timeout_seconds=30,
            purpose="planning",
        )
    )
    task = runtime.run(
        RuntimeRequest(prompt="task", workspace=".", timeout_seconds=30, purpose="task")
    )
    assert planner.success and task.success
    runs = [command for command in calls if command[1:2] == ["run"] and command[2:4] == ["--format", "json"]]
    assert len(runs) == 2
    assert runs[0][runs[0].index("--agent") + 1] == "planner"
    assert runs[1][runs[1].index("--agent") + 1] == "opencore"


def test_opencode_runtime_passes_provider_env_only(monkeypatch):
    monkeypatch.setenv("OPENCORE_COLAB_BASE_URL", "https://example.invalid")
    monkeypatch.setenv("OPENCORE_COLAB_API_KEY", "colab-secret")
    monkeypatch.setenv("GITHUB_TOKEN", "github-secret")
    runtime = OpenCodeRuntime(
        model="qwen4-colab/qwen4",
        credential_env="OPENCORE_COLAB_API_KEY",
        extra_env=("OPENCORE_COLAB_BASE_URL", "OPENCORE_COLAB_API_KEY"),
    )
    env = runtime._environment()
    assert env["OPENCORE_COLAB_BASE_URL"] == "https://example.invalid"
    assert env["OPENCORE_COLAB_API_KEY"] == "colab-secret"
    assert env["OPENCODE_MODEL"] == "qwen4-colab/qwen4"
    assert "GITHUB_TOKEN" not in env
