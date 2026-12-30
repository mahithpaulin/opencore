# OpenCore

OpenCore is one persistent autonomous OpenCode agent. It runs continuously on GitHub-hosted runners; each runner attempt works for up to 345 minutes, then a supervisor waits two minutes and starts the next attempt while identity, goals, memory, task locks, checkpoints, and reports remain in durable storage.

## Architecture

```text
GitHub Actions -> bootstrap -> restore identity/goals/tasks -> observe repositories
              -> plan -> claim leased task -> OpenCode run -> verify
              -> update memory -> checkpoint -> report -> durable state
```

The controller is deterministic Python; OpenCode is the actual model runtime and can use workspace tools for multi-step implementation. A model response is accepted only as a proposal until configured verification succeeds.

## Continuous runner

`.github/workflows/continuous.yml` starts the reusable `.github/workflows/shift.yml` runner in continuous mode. Each attempt has a unique runner ID, a 345-minute work budget, a 360-minute GitHub job cap, and durable checkpoints. The controller detects the current UTC shift for reporting but does not stop the agent at the six-hour boundary.

`.github/workflows/continuous-supervisor.yml` starts two minutes after each runner completes and dispatches the next attempt. A 15-minute watchdog also checks for an active or queued runner, so the chain recovers from failed dispatches or transient GitHub interruptions. All continuous and manual shift workflows share the `opencore-global-shift` concurrency group, preventing overlapping agent executions. The four `shift-1.yml` through `shift-4.yml` wrappers remain available for manual six-hour runs.

## Codespaces runner (primary with laptop ON/OFF)

OpenCore can run primarily in a GitHub Codespace controlled from your laptop:

- `.devcontainer/devcontainer.json` installs Python dependencies, `@opencode/cli@2.6.4`, Node.js LTS, and `gh`, and runs `./scripts/codespace-agent.sh start-if-enabled` on startup.
- `scripts/codespace-agent.sh` checks durable `control.codespace_enabled` in `opencore/state.json` before starting a detached continuous loop (`~/.local/state/opencore/`, outside the git working tree), loads `OPENCORE_COLAB_BASE_URL` from `opencore/colab_endpoint.json`, and stops cleanly when `control.codespace_enabled` becomes `false`.
- `.github/workflows/continuous-supervisor.yml` skips dispatching `continuous.yml` whenever repository variable `OPENCORE_RUNNER_MODE` is `codespace`. The lightweight `request-inbox.yml` receiver remains on Actions so phone commands continue working while the Codespace is stopped.
- `scripts/windows/opencore_launcher.py` (`on`, `off`, `status`) flips `OPENCORE_RUNNER_MODE=codespace` and `control.codespace_enabled`, syncs `OPENCORE_COLAB_API_KEY` to Codespaces repo secrets, creates/starts or stops the Codespace (`basicLinux32gb`, 240-minute idle timeout), and launches/stops local Colab Qwen4 + the recovery watchdog in parallel.

One-time Codespaces secret: add `OPENCODE_API_KEY` under repository **Settings -> Secrets and variables -> Codespaces** so DeepSeek fallback works inside the Codespace when Colab is unavailable or booting.

Note: GitHub Codespaces auto-stops after `idle_timeout_minutes` (max `240` min / 4 hrs) with no interactive client attached and counts against monthly free core-hours (120 core-hours/month, i.e., ~60 hours on 2-core `basicLinux32gb`).

### OmniRoute gateway in Codespaces

- `scripts/install-omniroute.sh` installs `omniroute@3.8.56` globally during devcontainer creation.
- `scripts/codespace-agent.sh` starts OmniRoute detached on `http://127.0.0.1:20128` (logs/PID under `~/.local/state/omniroute/`, outside the repo) and exports `OMNIROUTE_BASE_URL=http://127.0.0.1:20128/v1` and `OMNIROUTE_API_KEY` (defaulting to `sk_omniroute` for keyless local routing).
- Port `20128` is forwarded by `.devcontainer/devcontainer.json` so you can open the OmniRoute dashboard from your browser to connect upstream providers.
- Switch OpenCore to OmniRoute anytime with `/model omniroute` (aliases `router`, `omni`, `gateway`).

## Machine requests (inbox)

`.github/workflows/request-inbox.yml` is the lightweight receiver for requests sent from your machine. It accepts three channels:

- `repository_dispatch` with event type `opencore-request` and a `client_payload` such as `{"request": "Fix the failing test", "id": "phone-1", "priority": 90}`.
- `workflow_dispatch` with a `request` input (plus optional `title` and `priority`).
- A GitHub issue labeled `opencore-request`. Only issues authored by the repository owner, a member, or a collaborator are accepted.

Each request becomes a durable PENDING task with a `machine-request` tag and an idempotency key, so duplicate deliveries are ignored. The fast-path `receive` job wakes `continuous.yml` when a request is newly enqueued and no runner is active. A second `watch` job is the always-on light receiver: it polls labeled issues every 30 seconds for up to 345 minutes, dispatches `continuous.yml` when it finds a new request, and dispatches a fresh `request-inbox.yml` run (`watch=true`) before exiting so the receiver renews itself continuously. `.github/workflows/request-inbox-watchdog.yml` runs on every request-inbox completion (including cancellation or crash) and on a 10-minute schedule backup; it starts a receiver only when no `workflow_dispatch` receiver is already active. The `watch` job itself can only be started through `workflow_dispatch` with `watch=true` (used by the watchdog and its self-renewal). The 10-minute schedule and 15-minute supervisor remain as backups. To send a request from the phone:

```bash
gh workflow run request-inbox.yml --repo mahithpaulin/opencore --ref main -f request="Fix the failing test" -f priority=90
gh api repos/mahithpaulin/opencore/dispatches -f event_type=opencore-request -f client_payload[request]="Fix the failing test" -f client_payload[id]="phone-1"
gh workflow run request-inbox.yml --repo mahithpaulin/opencore --ref main -f watch=true  # ensure the always-on receiver is running
```

Local enqueue works too: `python -m agent.cli request --text "Fix the failing test"`.

Completed tasks must persist their workspace changes before OpenCore marks them `COMPLETED`: with `auto_pull_requests: true` in `config/repositories.yaml`, changes are committed to an `opencore/...` branch, pushed, and tracked in one pull request per shift branch. If persistence fails (push/PR error), the task is retried instead of being marked complete, and failed task edits are discarded so they cannot leak into the next task. No-change tasks still complete without opening a pull request. Repository-tagged tasks fail closed when their repository is not configured or persistence is disabled.

## Phone control: model switching and messages

OpenCore is the control centre and the active model profile is durable state, so it can be changed from the phone at any time. The simplest way from the GitHub mobile app is to open an issue whose title starts with a slash command (no label is needed for owner-authored command issues; other issues still need the `opencore-request` label). The request inbox replies in a comment:

| Issue title / message | Effect |
| --- | --- |
| `/model` or `/model status` or `/status` | Show active profile, Colab endpoint health, pending tasks, available profiles |
| `/model colab` (aliases `qwen`, `qwen4`, `local`, `uncensored`) | Use the local uncensored Qwen4 model on Colab |
| `/model deepseek` (aliases `free`, `opencode`, `default`) | Use the OpenCode free model (`opencode/deepseek-v4.1-flash-free`) |
| `/model auto` | Default: use Colab when its endpoint is healthy, otherwise DeepSeek |
| `/help` | List commands |
| Any other text | Enqueue a normal OpenCore task |

Commands also work through `repository_dispatch` / `workflow_dispatch` by putting `/model colab` in the `request` field. Commands are deduplicated durably by issue number + text hash, so the always-on receiver never re-applies the same issue command or spams replies every time it restarts.

The profile is resolved at the start of every shift: `colab` is used only when a health probe against its `/models` endpoint (relative to the `/v1` base URL) succeeds; otherwise the shift automatically uses the fallback profile (`deepseek`) and says so in the reply and report log. When Colab is healthy, the shift also wraps it with a fallback runtime so a tunnel that dies mid-shift fails over to DeepSeek instead of ending the shift empty. Profile changes apply on the next shift (an active six-hour shift keeps the model it started with). Model profiles, aliases, labels, and env var names live in `config/agent.yaml` under `models:`.

Secrets/variables for the Colab profile:

- Repository secret `OPENCORE_COLAB_API_KEY`: the Bearer key of the Qwen4 Colab proxy.
- Repository variable `OPENCORE_COLAB_BASE_URL`: the current public tunnel base URL including `/v1` (for example `https://xxxxx.tunnelmole.net/v1`), matching the Colab proxy's OpenAI-compatible base.
- `OPENCODE_API_KEY`: still required for the DeepSeek free profile.

`opencode.json` declares the `qwen4-colab/qwen4-35b-a3b-uncensored` custom OpenAI-compatible provider using `{env:OPENCORE_COLAB_BASE_URL}` and `{env:OPENCORE_COLAB_API_KEY}`. Because the free Colab tunnel hostname rotates whenever the session restarts, keep `OPENCORE_COLAB_BASE_URL` updated (or point it at a stable gateway later); while it is stale or unset, `/model colab` safely downgrades to DeepSeek with the reason shown in `/status`.

Inbox summaries now include `commands` alongside `tasks`; slash commands are never enqueued as tasks. Issue command replies are posted as comments on the issue, so the phone shows the result immediately without waiting for a runner. Every reply comment is queued durably in control state before delivery is attempted and is only cleared after GitHub confirms success; undelivered replies are retried by the inbox and always-on receiver on later polls with exponential backoff and a bounded attempt count.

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

No extra setup is required for the public OpenCore repository. The workflow token receives `contents: write` only. State is stored at `opencore/state.json` on `opencore-state`; reports are stored under `opencore/reports/` on that branch. Do not add private repository observations or credentials to public state.

## OpenCode setup

The workflow installs pinned `@opencode/cli@2.6.4` and verifies `opencode run --help`. The runtime uses the documented non-interactive interface:

```bash
opencode run --format json --standalone --title "OpenCore task" --model provider/model --agent opencore "prompt"
```

The runtime adds `--pure` and `--standalone` only when the installed CLI advertises support for them. `--standalone` gives each task invocation a private server in the ephemeral runner instead of relying on a background service. It also supplies an explicit `--title` (when supported) so OpenCode does not spend an extra, unbounded model request generating a session title; reasoning models without a token cap otherwise keep generating a title until the server's full output limit and block the single-slot Colab backend. It never uses `--auto`. The child environment omits GitHub, Supabase, and unrelated credentials; only the configured model credential and provider URL are retained.

Configure:

- Secret `OPENCODE_API_KEY`: an OpenCode API key.
- Optional secret `OPENCORE_COLAB_API_KEY` and repository variable `OPENCORE_COLAB_BASE_URL` for the Colab profile (see Phone control above).
- `config/agent.yaml` `models:` block selects the default and fallback profiles (`auto` defaults to Colab when healthy, otherwise DeepSeek). The old `OPENCODE_MODEL` workflow override was removed so the phone-controlled durable profile is authoritative.

The sample free model is currently listed by OpenCode as free for a limited time, but an OpenCode account/key is still required. Free models have regional, quota, retention, and availability limitations. Other providers work by changing `config/agent.yaml` and supplying the provider's environment variable. GitHub Copilot device OAuth is not automated in CI. Local Ollama models are possible only when the selected runner provides sufficient CPU, RAM, and model storage.

The project-level `opencode.json` uses the OpenCode V2 `providers` schema with `@opencode/ai/providers/openai-compatible`, a bounded `8192`-token output limit for the slow local Colab model, and `reasoning_content` compatibility. It also uses current OpenCode V2 `permissions`; `.opencode/agents/opencore.md` defines the persistent primary agent, and `.opencode/agents/planner.md` is a one-shot, no-tools planner used for the shift planning request so slow local models do not spend their step budget exploring the repository.

## Repository registry

Edit `config/repositories.yaml` to authorize repositories, branches, interests, verification commands, and pull-request automation. The repository enables only OpenCore with `auto_pull_requests: true`, so completed task edits are pushed to a feature branch and opened as a PR, never merged. Keep other repositories at `auto_pull_requests: false` until you want their task edits persisted as PRs; repository-tagged tasks fail closed when persistence is disabled or the repository is not configured.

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

1. Create or use a public repository and push this project after auditing all tracked history and the state branch.
2. Add `OPENCODE_API_KEY`; optionally add `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `AGENT_GITHUB_TOKEN`, and the Colab profile settings (`OPENCORE_COLAB_API_KEY` secret and `OPENCORE_COLAB_BASE_URL` variable). The active model profile is controlled from the phone, not a repository variable.
3. If using Supabase, apply the migration and verify the service-role health check.
4. Review `config/agent.yaml`, `config/schedule.yaml`, and `config/repositories.yaml`.
5. Run `.github/workflows/ci.yml` manually and require it to pass.
6. Run `.github/workflows/continuous.yml` with `workflow_dispatch` and inspect its report and artifact.
7. Confirm that `continuous-supervisor.yml` starts the next runner after the two-minute handoff.
8. Confirm that the supervisor watchdog keeps the chain alive after a failed or cancelled attempt.

Deployment is **not** considered verified until the continuous runner and its supervisor handoff have completed successfully.

## Recovery behavior

- Model and transient network failures use bounded exponential retries.
- Task leases expire and are recovered by the next shift; interrupted continuous-runner tasks are released immediately during handoff.
- Manual shift IDs prevent duplicate execution, while continuous attempts use unique runner IDs.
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
.github/workflows/     continuous runner, supervisor, manual shifts, CI
```
