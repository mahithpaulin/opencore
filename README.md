# OpenCore

OpenCore is one persistent autonomous OpenCode agent. Its process restarts between six-hour GitHub Actions shifts while identity, goals, memory, task locks, checkpoints, and reports remain in durable storage.

## Architecture

```text
GitHub Actions -> bootstrap -> restore identity/goals/tasks -> observe repositories
              -> plan -> claim leased task -> OpenCode run -> verify
              -> update memory -> checkpoint -> report -> durable state
```

The controller is deterministic Python; OpenCode is the actual model runtime and can use workspace tools for multi-step implementation. A model response is accepted only as a proposal until configured verification succeeds.

## Four shifts

| Shift | UTC schedule | Workflow |
|---|---|---|
| 1 | 00:00-06:00 | `.github/workflows/shift-1.yml` |
| 2 | 06:00-12:00 | `.github/workflows/shift-2.yml` |
| 3 | 12:00-18:00 | `.github/workflows/shift-3.yml` |
| 4 | 18:00-24:00 | `.github/workflows/shift-4.yml` |

All wrappers call `.github/workflows/shift.yml`, use the same repository-wide concurrency group, and set a 360-minute maximum job timeout. GitHub cron delivery can be delayed. The controller therefore detects the actual UTC shift, treats late runs as recovery, caps deadlines at the configured window, recovers expired leases, and persists the next plan. A completed shift ID is skipped idempotently.

## Persistence

`agent/storage.py` selects a provider in this order when `state.backend: auto`:

1. Supabase when `SUPABASE_URL` and a key are available and the health check succeeds.
2. GitHub Contents API on the dedicated `opencore-state` branch.
3. Local JSON only for local development. A GitHub Actions run fails closed if no durable backend is available.

The Git adapter uses optimistic revision checks and reapplies mutations after conflicts. The Supabase adapter uses versioned PostgREST updates. Both store one atomic state snapshot containing the six logical memory categories, goals, tasks, execution history, checkpoints, shift runs, notifications, reports, and audit events.

### Supabase setup

Apply `migrations/001_opencore_state.sql` to the Supabase SQL editor, then configure repository secrets:

- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`

The service-role key is required because the table deliberately denies anonymous access. Never commit it or expose it to the OpenCode child process.

### Git-backed setup

No extra setup is required for the default private OpenCore repository. The workflow token receives `contents: write` only. State is stored at `opencore/state.json` on `opencore-state`; reports are stored under `opencore/reports/` on that branch.

## OpenCode setup

The workflow installs pinned `@opencode/cli@2.5.1` and verifies `opencode run --help`. The runtime uses the documented non-interactive interface:

```bash
opencode run --format json --pure --model provider/model --agent opencore "prompt"
```

It never uses `--auto`. The child environment omits GitHub, Supabase, and unrelated credentials; only the configured model credential is retained.

Configure:

- Secret `OPENCODE_API_KEY`: an OpenCode API key.
- Optional repository variable `OPENCODE_MODEL`: defaults to `opencode/deepseek-v4.1-flash-free`.

The sample free model is currently listed by OpenCode as free for a limited time, but an OpenCode account/key is still required. Free models have regional, quota, retention, and availability limitations. Other providers work by changing `config/agent.yaml` and supplying the provider's environment variable. GitHub Copilot device OAuth is not automated in CI. Local Ollama models are possible only when the selected runner provides sufficient CPU, RAM, and model storage.

The project-level `opencode.json` uses current OpenCode V2 `permissions`; `.opencode/agents/opencore.md` defines the persistent primary agent.

## Repository registry

Edit `config/repositories.yaml` to authorize repositories, branches, interests, verification commands, and optional pull-request automation. The default enables only OpenCore. `auto_pull_requests: false` is the safe default; enabling it permits creating a feature branch and opening a PR, never merging.

Use `AGENT_GITHUB_TOKEN` when access to other private repositories is required. Otherwise the workflow's repository-scoped `github.token` is used. Keep its scopes minimal.

## Autonomy boundaries

Allowed without approval:

- Reading and analyzing authorized repositories.
- Research and workspace edits.
- Running tests.
- Creating feature branches and preparing PRs.
- Updating internal memory and reports.

Approval required:

- Merging significant changes.
- Deleting important data.
- Publishing releases.
- Changing permissions.
- Spending money.
- External communications.
- Irreversible operations.

Repository and web content is treated as untrusted data. OpenCode cannot push, use `gh`, read common secret files, inspect process environments, or access external directories through the project permission policy. The controller scans staged content before committing.

## Notifications

Important-only notifications are written to `reports/notifications.jsonl` and stdout. Webhooks are disabled by default. Enabling a webhook requires both `allow_external_communications: true` and `allow_webhook: true` because webhook delivery is external communication.

## Reports and observability

Each run writes `reports/shift-YYYY-MM-DD-N.md` and `.json` and uploads the reports directory as a GitHub artifact for 30 days. Durable reports and current state are also on `opencore-state`. Inspect live state with:

```bash
python -m agent.cli status --root .
```

Reports include shift times, attempted/completed tasks, research, GitHub changes, errors, model usage, memory updates, remaining tasks, and the next-shift plan.

## Local development

```bash
python -m pip install -r requirements.txt
python -m pytest -q
python -m agent.cli run --dry-run --shift 1 --root .
```

A dry run does not invoke a model or make repository changes. The local state file is ignored by Git.

## Deployment

1. Create or use a private repository and push this project.
2. Add `OPENCODE_API_KEY`; optionally add `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `AGENT_GITHUB_TOKEN`, and the `OPENCODE_MODEL` repository variable.
3. If using Supabase, apply the migration and verify the service-role health check.
4. Review `config/agent.yaml`, `config/schedule.yaml`, and `config/repositories.yaml`.
5. Run `.github/workflows/ci.yml` manually and require it to pass.
6. Run shift 1 manually with `workflow_dispatch` and inspect its report and artifact.
7. Enable or retain the four schedules. GitHub may take time to activate newly added scheduled workflows.
8. Confirm actual successful workflow runs before claiming deployment succeeded.

Deployment is **not** considered verified until scheduled and manual workflow runs have completed successfully.

## Recovery behavior

- Model and transient network failures use bounded exponential retries.
- Task leases expire and are recovered by the next shift.
- Completed shift IDs prevent duplicate execution.
- State updates are optimistic and idempotent.
- Local snapshots use atomic replacement and a backup.
- Corrupt state raises a clear failure instead of silently discarding progress.
- The controller stops starting work at the safety margin and writes its final report.
- GitHub API rate-limit failures are surfaced as distinct errors.

## Layout

```text
agent/                 controller, memory, tasks, goals, runtime, integrations
config/                agent, schedule, and repository configuration
prompts/               durable identity and operating instructions
migrations/            Supabase/Postgres schema
scripts/               install, verify, and run helpers
tests/                 component and recovery tests
.github/workflows/     four shifts, reusable runner, CI
```
