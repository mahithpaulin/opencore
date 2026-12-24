from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, TypeVar

from agent.domain import AgentState, utc_now
from agent.state import CorruptStateError, StateStore, StateStoreUnavailable


T = TypeVar("T")
Runner = Callable[..., subprocess.CompletedProcess[str]]


@dataclass(slots=True)
class RemoteFile:
    content: bytes
    sha: str
    encoding: str = "base64"


class GitHubContentsAPI:
    def __init__(
        self,
        executable: str = "gh",
        runner: Runner | None = None,
        timeout_seconds: int = 30,
    ) -> None:
        self.executable = executable
        self.runner = runner or subprocess.run
        self.timeout_seconds = timeout_seconds

    def _environment(self) -> dict[str, str]:
        environment = dict(os.environ)
        token = environment.get("GH_TOKEN") or environment.get("GITHUB_TOKEN")
        if token:
            environment["GH_TOKEN"] = token
        environment.pop("GITHUB_TOKEN", None)
        return environment

    def _request(
        self,
        endpoint: str,
        method: str = "GET",
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any] | None, str]:
        command = [self.executable, "api", endpoint]
        if method != "GET":
            command.extend(["--method", method])
        if payload is not None:
            command.append("--input")
            command.append("-")
        try:
            result = self.runner(
                command,
                input=json.dumps(payload) if payload is not None else None,
                capture_output=True,
                text=True,
                env=self._environment(),
                timeout=self.timeout_seconds,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise StateStoreUnavailable(f"GitHub API request failed: {type(exc).__name__}") from exc
        parsed: dict[str, Any] | None = None
        if result.stdout.strip():
            try:
                value = json.loads(result.stdout)
                parsed = value if isinstance(value, dict) else None
            except json.JSONDecodeError:
                parsed = None
        return int(result.returncode), parsed, result.stderr.strip()

    def read(self, repo_slug: str, path: str, ref: str) -> RemoteFile | None:
        status, payload, error = self._request(
            f"repos/{repo_slug}/contents/{path}?ref={ref}"
        )
        if status == 404 or "HTTP 404" in error:
            return None
        if status != 0 or payload is None:
            raise StateStoreUnavailable(f"cannot read GitHub state: {error or status}")
        encoded = payload.get("content")
        encoding = str(payload.get("encoding", "base64"))
        if isinstance(encoded, str) and encoded.strip() and encoding != "none":
            try:
                content = base64.b64decode(encoded)
            except (ValueError, TypeError) as exc:
                raise CorruptStateError("GitHub state content is not valid base64") from exc
        else:
            # The JSON contents API omits content for files larger than 1 MB
            # (encoding "none"); fetch the raw bytes instead.
            download_url = payload.get("download_url")
            if not isinstance(download_url, str) or not download_url:
                raise CorruptStateError("GitHub state response has no content")
            content = self._download_raw(download_url)
        return RemoteFile(
            content=content,
            sha=str(payload.get("sha", "")),
            encoding=encoding,
        )

    def _download_raw(self, url: str) -> bytes:
        headers = {"User-Agent": "opencore-agent"}
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        if token:
            headers["Authorization"] = f"Bearer {token}"
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
                return response.read()
        except (OSError, ValueError) as exc:
            raise StateStoreUnavailable(
                f"cannot download large GitHub state: {type(exc).__name__}: {exc}"
            ) from exc

    def write(
        self,
        repo_slug: str,
        path: str,
        ref: str,
        content: bytes,
        message: str,
        sha: str | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "message": message,
            "content": base64.b64encode(content).decode("ascii"),
            "branch": ref,
        }
        if sha:
            payload["sha"] = sha
        status, _, error = self._request(
            f"repos/{repo_slug}/contents/{path}",
            method="PUT",
            payload=payload,
        )
        if status != 0:
            raise StateStoreUnavailable(f"cannot write GitHub state: {error or status}")
        return sha or ""

    def ensure_branch(self, repo_slug: str, branch: str, base_branch: str) -> None:
        status, _, error = self._request(f"repos/{repo_slug}/branches/{branch}")
        if status == 0:
            return
        if status != 0 and "HTTP 404" not in error:
            raise StateStoreUnavailable(f"cannot inspect GitHub state branch: {error or status}")
        status, payload, error = self._request(f"repos/{repo_slug}/git/ref/heads/{base_branch}")
        if status != 0 or payload is None:
            raise StateStoreUnavailable(f"cannot resolve GitHub base branch: {error or status}")
        sha = str(payload.get("object", {}).get("sha", ""))
        if not sha:
            raise StateStoreUnavailable("GitHub base branch has no commit SHA")
        status, _, error = self._request(
            f"repos/{repo_slug}/git/refs",
            method="POST",
            payload={"ref": f"refs/heads/{branch}", "sha": sha},
        )
        if status not in {0, 422}:
            raise StateStoreUnavailable(f"cannot create GitHub state branch: {error or status}")

    def write_text(
        self,
        repo_slug: str,
        path: str,
        ref: str,
        content: str,
        message: str,
    ) -> None:
        existing = self.read(repo_slug, path, ref)
        self.write(
            repo_slug,
            path,
            ref,
            content.encode("utf-8"),
            message,
            existing.sha if existing else None,
        )


class GitStateStore(StateStore):
    def __init__(
        self,
        repo_slug: str,
        agent_id: str = "opencore",
        branch: str = "opencore-state",
        path: str = "opencore/state.json",
        base_branch: str = "main",
        api: GitHubContentsAPI | None = None,
        retry_delay_seconds: float = 1.0,
    ) -> None:
        if "/" not in repo_slug:
            raise ValueError("repo_slug must be owner/name")
        self.repo_slug = repo_slug
        self.agent_id = agent_id
        self.branch = branch
        self.path = path
        self.base_branch = base_branch
        self.api = api or GitHubContentsAPI()
        self.retry_delay_seconds = retry_delay_seconds

    def _read(self) -> tuple[AgentState, str | None]:
        self.api.ensure_branch(self.repo_slug, self.branch, self.base_branch)
        remote = self.api.read(self.repo_slug, self.path, self.branch)
        if remote is None:
            return AgentState(agent_id=self.agent_id), None
        try:
            payload = json.loads(remote.content.decode("utf-8"))
            return AgentState.from_dict(payload), remote.sha
        except (UnicodeError, json.JSONDecodeError, ValueError, TypeError) as exc:
            raise CorruptStateError(f"GitHub state snapshot is corrupt: {exc}") from exc

    def load(self) -> AgentState:
        state, _ = self._read()
        return state

    def mutate(self, mutator: Callable[[AgentState], T], attempts: int = 5) -> T:
        last_error: Exception | None = None
        for attempt in range(max(1, attempts)):
            try:
                state, sha = self._read()
                result = mutator(state)
                state.revision += 1
                state.updated_at = utc_now()
                content = json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n"
                self.api.write(
                    self.repo_slug,
                    self.path,
                    self.branch,
                    content.encode("utf-8"),
                    f"opencore state revision {state.revision}",
                    sha,
                )
                return result
            except StateStoreUnavailable as exc:
                message = str(exc).lower()
                if "409" not in message and "already exists" not in message:
                    raise
                last_error = exc
            if attempt + 1 < max(1, attempts):
                time.sleep(self.retry_delay_seconds * (2**attempt))
        raise StateStoreUnavailable(f"GitHub state update conflicted repeatedly: {last_error}")

    def write_report(self, path: str, content: str) -> None:
        self.api.ensure_branch(self.repo_slug, self.branch, self.base_branch)
        self.api.write_text(
            self.repo_slug,
            path,
            self.branch,
            content,
            f"opencore report {path}",
        )
