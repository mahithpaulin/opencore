from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

from agent.security import contains_secret


Runner = Callable[..., subprocess.CompletedProcess[str]]


class GitHubError(RuntimeError):
    pass


class GitHubRateLimitError(GitHubError):
    pass


@dataclass(slots=True)
class PullRequestResult:
    branch: str
    url: str | None
    commit: str | None


def _safe_text(value: Any, limit: int = 1000) -> str:
    text = "" if value is None else str(value)
    text = "".join(character for character in text if character == "\n" or ord(character) >= 32)
    return text[:limit]


class GitHubService:
    def __init__(
        self,
        executable: str = "gh",
        runner: Runner | None = None,
        timeout_seconds: int = 30,
        known_secrets: Iterable[str] = (),
    ) -> None:
        self.executable = executable
        self.runner = runner or subprocess.run
        self.timeout_seconds = timeout_seconds
        self.known_secrets = tuple(value for value in known_secrets if value)

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        token = environment.get("GH_TOKEN") or environment.get("GITHUB_TOKEN")
        if token:
            environment["GH_TOKEN"] = token
        environment.pop("GITHUB_TOKEN", None)
        return environment

    def _run(
        self,
        command: list[str],
        cwd: str | Path | None = None,
        check: bool = True,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = self.runner(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                env=self._environment(),
                timeout=timeout or self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise GitHubError(f"GitHub command failed to start: {type(exc).__name__}") from exc
        error = result.stderr.strip()
        combined = f"{result.stdout}\n{error}".lower()
        # Only inspect failed commands: successful git diffs or API responses
        # can legitimately contain the words "rate limit" (for example docs
        # describing error contracts) and must not be misclassified as a
        # GitHub API failure.
        if result.returncode != 0 and (
            "rate limit" in combined or "api rate limit exceeded" in combined
        ):
            raise GitHubRateLimitError("GitHub API rate limit exceeded")
        if check and result.returncode != 0:
            raise GitHubError(error or f"GitHub command exited with {result.returncode}")
        return result

    def _api(self, endpoint: str) -> Any:
        result = self._run([self.executable, "api", endpoint])
        try:
            return json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            raise GitHubError("GitHub API returned invalid JSON") from exc

    def repository_snapshot(self, repo_slug: str) -> dict[str, Any]:
        if "/" not in repo_slug:
            raise ValueError("repository slug must be owner/name")
        try:
            repo_data = self._api(f"repos/{repo_slug}")
            repo = {
                "nameWithOwner": repo_data.get("full_name"),
                "description": repo_data.get("description"),
                "defaultBranchRef": {
                    "name": repo_data.get("default_branch")
                },
                "updatedAt": repo_data.get("updated_at"),
                "isPrivate": repo_data.get("private"),
                "url": repo_data.get("html_url"),
            }
            branches = self._api(
                f"repos/{repo_slug}/branches?per_page=20"
            )
            issues = self._api(
                f"repos/{repo_slug}/issues?state=open&per_page=20"
            )
            commits = self._api(
                f"repos/{repo_slug}/commits?per_page=10"
            )
            workflows = self._api(
                f"repos/{repo_slug}/actions/runs?per_page=10"
            )
        except json.JSONDecodeError as exc:
            raise GitHubError("GitHub repository metadata is invalid") from exc
        safe_issues = []
        for issue in issues if isinstance(issues, list) else []:
            if not isinstance(issue, dict):
                continue
            safe_issues.append(
                {
                    "number": issue.get("number"),
                    "title": _safe_text(issue.get("title"), 300),
                    "body": _safe_text(issue.get("body"), 1200),
                    "labels": [
                        _safe_text(label.get("name"), 80)
                        for label in issue.get("labels", [])
                        if isinstance(label, dict)
                    ],
                    "is_pull_request": bool(issue.get("pull_request")),
                    "draft": bool(issue.get("draft", False)),
                    "created_at": issue.get("created_at"),
                    "url": issue.get("html_url"),
                }
            )
        safe_commits = []
        for commit in commits if isinstance(commits, list) else []:
            if not isinstance(commit, dict):
                continue
            commit_data = commit.get("commit", {})
            safe_commits.append(
                {
                    "sha": _safe_text(commit.get("sha"), 80),
                    "message": _safe_text(commit_data.get("message"), 500),
                    "author": _safe_text(commit_data.get("author", {}).get("name"), 120),
                    "date": commit_data.get("author", {}).get("date"),
                }
            )
        run_items = []
        for run in workflows.get("workflow_runs", []) if isinstance(workflows, dict) else []:
            if not isinstance(run, dict):
                continue
            run_items.append(
                {
                    "id": run.get("id"),
                    "name": _safe_text(run.get("name"), 200),
                    "event": run.get("event"),
                    "status": run.get("status"),
                    "conclusion": run.get("conclusion"),
                    "created_at": run.get("created_at"),
                    "url": run.get("html_url"),
                }
            )
        return {
            "metadata": repo,
            "branches": [
                {
                    "name": _safe_text(branch.get("name"), 200),
                    "protected": bool(branch.get("protected", False)),
                }
                for branch in branches
                if isinstance(branch, dict)
            ],
            "open_issues": safe_issues,
            "recent_commits": safe_commits,
            "workflow_runs": run_items,
        }

    def _git(
        self,
        arguments: list[str],
        workspace: Path,
        check: bool = True,
        timeout: int | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return self._run(
            ["git", *arguments],
            cwd=workspace,
            check=check,
            timeout=timeout or self.timeout_seconds,
        )

    def _scan_staged_files(self, workspace: Path) -> None:
        result = self._git(["diff", "--cached", "--name-only", "-z"], workspace)
        names = [value for value in result.stdout.split("\0") if value]
        for relative in names:
            path = workspace / relative
            if not path.is_file() or path.stat().st_size > 2_000_000:
                continue
            try:
                path.read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                continue
            # Scan only lines added by the staged diff. Scanning the whole file
            # flags pre-existing code patterns (for example `token = ...`
            # expressions or test fixtures) whenever a task edits that file.
            diff = self._git(
                ["diff", "--cached", "--unified=0", "--", relative],
                workspace,
            )
            added = [
                line[1:]
                for line in diff.stdout.splitlines()
                if line.startswith("+") and not line.startswith("+++")
            ]
            if added and contains_secret("\n".join(added), self.known_secrets):
                raise GitHubError(f"possible secret detected in staged file: {relative}")

    def reset_workspace(
        self, workspace: Path | str, base_branch: str = "main"
    ) -> None:
        """Discard task edits and return the workspace to the base branch.

        Task commits pushed to an ``opencore/...`` branch remain reachable via
        that branch; the working tree is reset so the next task starts from the
        configured base branch instead of inheriting a previous task branch.
        """
        root = Path(workspace).resolve()
        self._git(["reset", "--hard", "HEAD"], root)
        self._git(["clean", "-fd"], root)
        current = self._git(
            ["rev-parse", "--abbrev-ref", "HEAD"], root, check=False
        ).stdout.strip()
        if current == base_branch:
            return
        switched = self._git(["checkout", "-f", base_branch], root, check=False)
        if switched.returncode != 0:
            fetched = self._git(["fetch", "origin", base_branch], root, check=False)
            if fetched.returncode == 0:
                self._git(
                    ["checkout", "-f", "-B", base_branch, "FETCH_HEAD"], root
                )
            else:
                self._git(["checkout", "-f", base_branch], root)
        self._git(["reset", "--hard", "HEAD"], root)
        self._git(["clean", "-fd"], root)

    def checkout_branch(
        self,
        workspace: Path | str,
        branch: str,
        base_branch: str = "main",
    ) -> None:
        """Restore a previously recorded task branch for a retry."""
        root = Path(workspace).resolve()
        current = self._git(
            ["rev-parse", "--abbrev-ref", "HEAD"], root, check=False
        ).stdout.strip()
        if current == branch:
            return
        local = self._git(
            ["show-ref", "--verify", "--quiet", f"refs/heads/{branch}"],
            root,
            check=False,
        )
        if local.returncode == 0:
            self._git(["checkout", "-f", branch], root)
            return
        self._git(["fetch", "origin", branch], root, check=False)
        remote = self._git(
            ["show-ref", "--verify", "--quiet", f"refs/remotes/origin/{branch}"],
            root,
            check=False,
        )
        if remote.returncode == 0:
            self._git(["checkout", "-f", "-B", branch, f"origin/{branch}"], root)
            return
        self._git(["checkout", "-f", "-b", branch, base_branch], root)

    def _existing_pull_request_url(self, repo_slug: str, branch: str, root: Path) -> str | None:
        listed = self._run(
            [
                self.executable,
                "pr",
                "list",
                "--repo",
                repo_slug,
                "--head",
                branch,
                "--state",
                "open",
                "--json",
                "url",
                "--jq",
                ".[0].url // empty",
            ],
            cwd=root,
            check=False,
            timeout=60,
        )
        if listed.returncode == 0:
            lines = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
            if lines:
                return lines[0]
        return None

    def prepare_pull_request(
        self,
        repo_slug: str,
        workspace: Path | str,
        task_id: str,
        title: str,
        body: str,
        base_branch: str = "main",
        allow_push: bool = True,
        branch: str | None = None,
    ) -> PullRequestResult | None:
        root = Path(workspace).resolve()
        self._git(["add", "-A"], root)
        staged = self._git(["diff", "--cached", "--quiet"], root, check=False)
        current = self._git(["rev-parse", "--abbrev-ref", "HEAD"], root).stdout.strip()
        safe_task = re.sub(r"[^a-zA-Z0-9._-]+", "-", task_id).strip("-")[:60] or "task"
        preferred = branch if branch and branch.startswith("opencore/") else None
        selected = (
            current
            if current.startswith("opencore/")
            else (preferred or f"opencore/task-{safe_task}-{int(time.time())}")
        )
        if staged.returncode != 0:
            self._scan_staged_files(root)
            if current != selected:
                exists = self._git(
                    ["show-ref", "--verify", "--quiet", f"refs/heads/{selected}"],
                    root,
                    check=False,
                )
                if exists.returncode == 0:
                    self._git(["checkout", selected], root)
                else:
                    self._git(["checkout", "-b", selected], root)
            self._git(["commit", "-m", f"opencore: {title[:100]}"], root)
            commit = self._git(["rev-parse", "HEAD"], root).stdout.strip()
        else:
            # A retry after commit/push but a failed PR creation has no staged
            # changes. Reuse that task branch and create/reuse its pull request
            # instead of treating it as a no-op completion.
            if not current.startswith("opencore/"):
                return None
            ahead = self._git(
                ["rev-list", "--count", f"{base_branch}..HEAD"], root, check=False
            )
            if ahead.returncode != 0 or ahead.stdout.strip() in {"", "0"}:
                return None
            selected = current
            commit = self._git(["rev-parse", "HEAD"], root).stdout.strip()
        try:
            if allow_push:
                self._git(
                    ["push", "--set-upstream", "origin", selected],
                    root,
                    timeout=120,
                )
            else:
                return PullRequestResult(branch=selected, url=None, commit=commit)
            url = self._existing_pull_request_url(repo_slug, selected, root)
            if not url:
                created = self._run(
                    [
                        self.executable,
                        "pr",
                        "create",
                        "--repo",
                        repo_slug,
                        "--base",
                        base_branch,
                        "--head",
                        selected,
                        "--title",
                        title[:200],
                        "--body",
                        body[:6000],
                    ],
                    cwd=root,
                    timeout=60,
                )
                match = re.search(r"https://\S+/pull/\d+", created.stdout)
                if match:
                    url = match.group(0)
            return PullRequestResult(branch=selected, url=url, commit=commit)
        except GitHubError as exc:
            # Preserve the branch that already holds the committed and pushed
            # work so the engine can record it and resume the retry.
            setattr(exc, "branch", selected)
            setattr(exc, "commit", commit)
            raise
