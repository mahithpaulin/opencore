from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable


class ColabEndpointWatcher:
    """Pick up a rotated Colab tunnel endpoint while a shift is still running.

    A tunnel URL (for example Tunnelmole) changes whenever the background Colab
    controller restarts the session. The runner's job environment is fixed for
    the whole run, so the local controller publishes the new non-secret URL in
    ``opencore/colab_endpoint.json`` on the state branch (and also updates the
    repository variable for future runs). The API key stays in repository
    secrets and is reused across restarts, so refreshing the base URL env var is
    enough to restore the primary model.
    """

    def __init__(
        self,
        *,
        repo: str,
        branch: str = "opencore-state",
        path: str = "opencore/colab_endpoint.json",
        base_url_env: str = "OPENCORE_COLAB_BASE_URL",
        token_env: tuple[str, ...] = ("GH_TOKEN", "GITHUB_TOKEN"),
        interval_seconds: float = 30.0,
        timeout_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        self.repo = repo.strip()
        self.branch = branch.strip() or "opencore-state"
        self.path = path.strip().lstrip("/") or "opencore/colab_endpoint.json"
        self.base_url_env = base_url_env.strip() or "OPENCORE_COLAB_BASE_URL"
        self.token_env = tuple(token_env)
        self.interval_seconds = max(0.0, float(interval_seconds))
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self.clock = clock
        self.opener = opener
        self.last_error = ""
        self.last_switch = ""
        self._last_check = -1e12

    def _token(self) -> str:
        for name in self.token_env:
            value = os.environ.get(name, "").strip()
            if value:
                return value
        return ""

    def refresh(self, *, force: bool = False) -> tuple[bool, str]:
        now = self.clock()
        if not force and now - self._last_check < self.interval_seconds:
            return False, "throttled"
        self._last_check = now
        token = self._token()
        if not self.repo:
            self.last_error = "repository is not configured"
            return False, self.last_error
        if not token:
            self.last_error = "GitHub token is not available"
            return False, self.last_error
        url = (
            f"https://api.github.com/repos/{self.repo}/contents/"
            f"{urllib.parse.quote(self.path)}?ref={urllib.parse.quote(self.branch)}"
        )
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github+json",
                "User-Agent": "opencore-endpoint-watcher",
            },
            method="GET",
        )
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            self.last_error = f"endpoint lookup returned HTTP {exc.code}"
            return False, self.last_error
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"endpoint lookup failed: {type(exc).__name__}: {str(exc)[:160]}"
            return False, self.last_error
        content = payload.get("content") if isinstance(payload, dict) else None
        if not isinstance(content, str) or not content.strip():
            self.last_error = "endpoint file has no content"
            return False, self.last_error
        try:
            data = json.loads(base64.b64decode(content).decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"endpoint file is invalid JSON: {type(exc).__name__}"
            return False, self.last_error
        raw = data.get("base_url") if isinstance(data, dict) else None
        new_base = str(raw or "").strip().rstrip("/")
        if not new_base.startswith("https://") or len(new_base) <= len("https://"):
            self.last_error = "endpoint file contains an invalid base_url"
            return False, self.last_error
        if not new_base.endswith("/v1"):
            new_base = new_base + "/v1"
        current = os.environ.get(self.base_url_env, "").strip().rstrip("/")
        if current == new_base:
            self.last_error = ""
            return False, "unchanged"
        os.environ[self.base_url_env] = new_base
        self.last_error = ""
        self.last_switch = new_base
        return True, f"{current or '(unset)'} -> {new_base}"
