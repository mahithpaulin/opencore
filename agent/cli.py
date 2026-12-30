from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from agent.config import ConfigurationError, load_config
from agent.control import ControlService, ModelChoice
from agent.domain import new_id
from agent.engine import ShiftEngine
from agent.github.service import GitHubService
from agent.inbox import (
    IncomingRequest,
    clamp_priority,
    collect_trigger_requests,
    comment_on_issue,
    enqueue_requests,
    first_line,
    flush_pending_replies,
    handle_control_commands,
    list_labeled_issues,
    request_from_issue,
    watch_requests,
)
from agent.notifications.service import NotificationService
from agent.runtime.endpoint import ColabEndpointWatcher
from agent.runtime.opencode import DryRunRuntime, OpenCodeRuntime
from agent.runtime.supervisor import ModelSupervisor
from agent.scheduler.service import SchedulerService
from agent.security import environment_secrets
from agent.storage import build_state_store
from agent.tasks.service import TaskService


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
    receive = subparsers.add_parser("receive", help="enqueue requests from a GitHub event")
    receive.add_argument("--root", default=".")
    request = subparsers.add_parser("request", help="enqueue a machine request as a task")
    request.add_argument("--text", required=True)
    request.add_argument("--title")
    request.add_argument("--priority", default=85)
    request.add_argument("--source", default="cli")
    request.add_argument("--key")
    request.add_argument("--root", default=".")
    watch = subparsers.add_parser("watch", help="run the always-on request receiver")
    watch.add_argument("--root", default=".")
    watch.add_argument("--duration", type=float, default=20700)
    watch.add_argument("--interval", type=float, default=30)
    watch.add_argument("--ref", default="main")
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
        control = ControlService(store, config)
        plan = control.resolve()
        config.raw.setdefault("runtime", {})["model_plan"] = {
            "profile": control.current_profile(),
            **plan.to_dict(),
        }

        def build_runtime(choice: ModelChoice) -> OpenCodeRuntime:
            return OpenCodeRuntime(
                binary=str(config.runtime.get("opencode_binary", "opencode")),
                model=choice.model,
                agent=str(config.runtime.get("agent", "opencore")),
                planner_agent=str(config.runtime.get("planner_agent", "planner")),
                credential_env=choice.credential_env,
                retries=int(config.runtime.get("model_retries", 3)),
                backoff_seconds=float(config.runtime.get("model_backoff_seconds", 2)),
                extra_env=choice.extra_env,
            )

        active_profile = control.current_profile()
        profiles = control.profiles()
        fallback_name = control.fallback_profile()
        retry_seconds = float(config.runtime.get("model_primary_retry_seconds", 300))

        def request_recovery(profile_name: str, reason: str) -> None:
            if profile_name == "colab" and "colab" in profiles:
                try:
                    control.request_colab_recovery(
                        reason,
                        by=f"model-supervisor:{active_profile}",
                    )
                except Exception:
                    pass

        watcher: ColabEndpointWatcher | None = None
        if "colab" in profiles and bool(config.runtime.get("colab_endpoint_sync", True)):
            state_config = config.state
            state_path = str(state_config.get("path", "opencore/state.json"))
            base_path = state_path.rsplit("/", 1)[0] if "/" in state_path else ""
            endpoint_path = f"{base_path}/colab_endpoint.json" if base_path else "colab_endpoint.json"
            colab_spec = profiles.get("colab", {})
            base_url_env = (
                str(colab_spec.get("base_url_env", "OPENCORE_COLAB_BASE_URL")).strip()
                if isinstance(colab_spec, dict)
                else "OPENCORE_COLAB_BASE_URL"
            ) or "OPENCORE_COLAB_BASE_URL"
            watcher = ColabEndpointWatcher(
                repo=os.environ.get("GITHUB_REPOSITORY", "").strip()
                or str(state_config.get("repo", "")).strip(),
                branch=str(state_config.get("branch", "opencore-state")),
                path=endpoint_path,
                base_url_env=base_url_env,
            )

        def probe_profile(profile_name: str) -> tuple[bool, str]:
            if profile_name == "colab" and watcher is not None:
                changed, note = watcher.refresh()
                if changed:
                    print(f"Colab endpoint updated from durable state: {note}", flush=True)
            return control.probe(profile_name)

        # In auto/colab mode the supervisor always holds both runtimes so a dead
        # Colab can fail over to DeepSeek immediately and a later Colab recovery
        # (background restart + published endpoint) is picked up automatically.
        use_colab_supervisor = (
            active_profile in {"auto", "colab"}
            and "colab" in profiles
            and fallback_name in profiles
            and fallback_name != "colab"
        )
        primary_label = plan.primary.profile
        fallback_label = plan.fallback.profile if plan.fallback else None
        if use_colab_supervisor:
            colab_ok, colab_reason = control.probe("colab")
            if not colab_ok:
                try:
                    control.request_colab_recovery(colab_reason, by="shift-startup")
                except Exception:
                    pass
            runtime = ModelSupervisor(
                {
                    "colab": build_runtime(control.profile_choice("colab")),
                    fallback_name: build_runtime(control.profile_choice(fallback_name)),
                },
                primary="colab",
                fallback=fallback_name,
                probe=probe_profile,
                on_primary_failure=request_recovery,
                primary_retry_seconds=retry_seconds,
                initial_down_reason=None if colab_ok else colab_reason,
            )
            primary_label = "colab"
            fallback_label = fallback_name
        elif plan.fallback is not None:
            runtime = ModelSupervisor(
                {
                    plan.primary.profile: build_runtime(plan.primary),
                    plan.fallback.profile: build_runtime(plan.fallback),
                },
                primary=plan.primary.profile,
                fallback=plan.fallback.profile,
                probe=probe_profile,
                on_primary_failure=request_recovery,
                primary_retry_seconds=retry_seconds,
            )
        else:
            runtime = build_runtime(plan.primary)
        ready, version = runtime.check()
        if not ready:
            print("OpenCode runtime is unavailable", file=sys.stderr)
            return 2
        print(f"OpenCode runtime ready: {version}")
        primary_model = plan.primary.model
        if use_colab_supervisor:
            try:
                primary_model = control.profile_choice("colab").model
            except Exception:
                pass
        fallback_note = f", fallback={fallback_label}" if fallback_label else ""
        print(
            f"Model profile {active_profile}: "
            f"{primary_label} ({primary_model}){fallback_note}"
        )
        if plan.primary.downgraded:
            print(f"Model profile downgraded: {plan.primary.reason}")
    known_secrets = environment_secrets(
        [
            config.credential_env,
            "OPENCODE_API_KEY",
            "OPENCORE_COLAB_API_KEY",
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
    control = ControlService(store, config)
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
        "model_profile": control.current_profile(),
        "models": control.resolve().to_dict(),
    }, indent=2))
    return 0


def _receive(args: argparse.Namespace) -> int:
    config = load_config(Path(args.root))
    store = build_state_store(config)
    tasks = TaskService(store)
    event_name = os.environ.get("GITHUB_EVENT_NAME", "").strip()
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    run_id = os.environ.get("GITHUB_RUN_ID", "").strip()
    payload: object = {}
    event_path = os.environ.get("GITHUB_EVENT_PATH", "").strip()
    if event_path and Path(event_path).exists():
        try:
            payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
    if event_name == "schedule":
        requests = [
            request
            for request in (
                request_from_issue(issue) for issue in list_labeled_issues(repo)
            )
            if request is not None
        ]
    else:
        fallback_token = (
            f"{event_name or 'manual'}-{run_id}"
            if run_id
            else f"{event_name or 'manual'}-{new_id('event')}"
        )
        requests = collect_trigger_requests(
            event_name,
            payload,
            fallback_token=fallback_token,
        )
    control = ControlService(store, config)
    if repo:
        flush_pending_replies(control, repo)
    requests, command_results = handle_control_commands(control, requests, repo=repo)
    results = enqueue_requests(tasks, requests)
    if repo:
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
    summary = {
        "event": event_name or "manual",
        "received": len(requests) + len(command_results),
        "enqueued": sum(1 for item in results if not item["duplicate"]),
        "tasks": results,
        "commands": command_results,
    }
    print(json.dumps(summary, indent=2))
    output_path = os.environ.get("GITHUB_OUTPUT", "").strip()
    if output_path:
        with open(output_path, "a", encoding="utf-8") as handle:
            handle.write(f"received={summary['received']}\n")
            handle.write(f"enqueued={summary['enqueued']}\n")
    return 0


def _request(args: argparse.Namespace) -> int:
    config = load_config(Path(args.root))
    store = build_state_store(config)
    tasks = TaskService(store)
    text = args.text.strip()
    if not text:
        raise ValueError("request text cannot be empty")
    token = (args.key or "").strip() or f"manual-{new_id('req')}"
    key = token if token.startswith("machine-request:") else f"machine-request:{token}"
    request = IncomingRequest(
        key=key,
        title=(args.title or "").strip()[:200] or first_line(text),
        text=text,
        source=args.source,
        priority=clamp_priority(args.priority),
    )
    results = enqueue_requests(tasks, [request])
    print(json.dumps(results[0], indent=2))
    return 0


def _watch(args: argparse.Namespace) -> int:
    config = load_config(Path(args.root))
    store = build_state_store(config)
    tasks = TaskService(store)
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    ok = watch_requests(
        tasks,
        repo,
        duration_seconds=float(args.duration),
        interval_seconds=float(args.interval),
        ref=args.ref,
        emit=lambda payload: print(payload, flush=True),
        control=ControlService(store, config),
    )
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            return _run(args)
        if args.command == "status":
            return _status(args)
        if args.command == "receive":
            return _receive(args)
        if args.command == "request":
            return _request(args)
        if args.command == "watch":
            return _watch(args)
    except (ConfigurationError, RuntimeError, OSError, ValueError) as exc:
        print(f"opencore: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
