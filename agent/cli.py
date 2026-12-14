from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from agent.config import ConfigurationError, load_config
from agent.engine import ShiftEngine
from agent.github.service import GitHubService
from agent.notifications.service import NotificationService
from agent.runtime.opencode import DryRunRuntime, OpenCodeRuntime
from agent.scheduler.service import SchedulerService
from agent.security import environment_secrets
from agent.storage import build_state_store


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="opencore")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="run one autonomous shift")
    run.add_argument("--shift", type=int, choices=(1, 2, 3, 4))
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--continuous", action="store_true")
    run.add_argument("--root", default=".")
    status = subparsers.add_parser("status", help="show persisted agent status")
    status.add_argument("--root", default=".")
    return parser


def _shift(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        shift = int(value)
    except ValueError as exc:
        raise ConfigurationError("OPENCORE_SHIFT must be an integer from 1 to 4") from exc
    if shift not in {1, 2, 3, 4}:
        raise ConfigurationError("OPENCORE_SHIFT must be from 1 to 4")
    return shift


def _run(args: argparse.Namespace) -> int:
    config = load_config(Path(args.root))
    continuous = args.continuous or os.environ.get("OPENCORE_CONTINUOUS", "").lower() == "true"
    if continuous:
        config.raw.setdefault("runtime", {})["continuous"] = True
        config.raw["runtime"]["run_attempt"] = os.environ.get("OPENCORE_RUN_ATTEMPT", "")
    store = build_state_store(config)
    if args.dry_run or os.environ.get("OPENCORE_DRY_RUN", "").lower() == "true":
        config.raw.setdefault("runtime", {})["dry_run"] = True
        runtime = DryRunRuntime(
            structured={
                "tasks": [],
                "next_shift_plan": ["Dry run completed without model or repository changes."],
            }
        )
    else:
        runtime = OpenCodeRuntime(
            binary=str(config.runtime.get("opencode_binary", "opencode")),
            model=config.model,
            agent=str(config.runtime.get("agent", "opencore")),
            credential_env=config.credential_env,
            retries=int(config.runtime.get("model_retries", 3)),
            backoff_seconds=float(config.runtime.get("model_backoff_seconds", 2)),
        )
        ready, version = runtime.check()
        if not ready:
            print("OpenCode runtime is unavailable", file=sys.stderr)
            return 2
        print(f"OpenCode runtime ready: {version}")
    known_secrets = environment_secrets(
        [
            config.credential_env,
            "GITHUB_TOKEN",
            "GH_TOKEN",
            "SUPABASE_SERVICE_ROLE_KEY",
            "SUPABASE_ANON_KEY",
        ]
    )
    github = GitHubService(known_secrets=known_secrets)
    notification_config = config.notifications
    allow_webhook = bool(
        notification_config.get("allow_external_communications", False)
        and notification_config.get("allow_webhook", False)
    )
    notifications = NotificationService(config, allow_webhook=allow_webhook)
    engine = ShiftEngine(
        config,
        store,
        runtime,
        SchedulerService(config),
        github,
        notifications,
    )
    expected = None if continuous else (
        args.shift if args.shift is not None else _shift(os.environ.get("OPENCORE_SHIFT"))
    )
    report = engine.run(expected)
    print(json.dumps({
        "status": report.get("status", "COMPLETED"),
        "shift_run_id": report.get("shift_run_id"),
        "errors": report.get("errors", []),
        "report_path": report.get("path"),
    }, indent=2))
    return 1 if report.get("errors") else 0


def _status(args: argparse.Namespace) -> int:
    config = load_config(Path(args.root))
    store = build_state_store(config)
    state = store.load()
    active_goals = [
        {"id": goal.id, "title": goal.title, "progress": goal.progress}
        for goal in state.goals.values()
        if goal.status == "ACTIVE"
    ]
    pending_tasks = [
        {"id": task.id, "title": task.title, "status": task.status, "priority": task.priority}
        for task in sorted(
            state.tasks.values(),
            key=lambda item: (-item.priority, item.created_at),
        )
        if task.status not in {"COMPLETED", "CANCELLED"}
    ]
    print(json.dumps({
        "agent_id": state.agent_id,
        "revision": state.revision,
        "updated_at": state.updated_at,
        "memory_records": len(state.memory),
        "active_goals": active_goals,
        "pending_tasks": pending_tasks,
        "shift_runs": len(state.shift_runs),
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "status":
            return _status(args)
    except (ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        print(f"opencore: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
