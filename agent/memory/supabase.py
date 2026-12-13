from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, TypeVar

from agent.domain import AgentState, utc_now
from agent.state import CorruptStateError, StateStore, StateStoreUnavailable


T = TypeVar("T")


class SupabaseStateStore(StateStore):
    def __init__(
        self,
        url: str,
        api_key: str,
        agent_id: str = "opencore",
        table: str = "opencore_agent_state",
        timeout_seconds: int = 20,
        retry_delay_seconds: float = 1.0,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if not url.startswith("https://"):
            raise ValueError("Supabase URL must use HTTPS")
        if not api_key:
            raise ValueError("Supabase API key cannot be empty")
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.agent_id = agent_id
        self.table = table
        self.timeout_seconds = timeout_seconds
        self.retry_delay_seconds = retry_delay_seconds
        self.opener = opener

    def _endpoint(self, query: str = "") -> str:
        base = f"{self.url}/rest/v1/{urllib.parse.quote(self.table, safe='')}"
        return f"{base}?{query}" if query else base

    def _headers(self, method: str = "GET") -> dict[str, str]:
        return {
            "apikey": self.api_key,
            "Authorization": f"Bearer {self.api_key}",
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Prefer": "return=representation" if method != "GET" else "return=minimal",
        }

    def _request(
        self,
        method: str,
        query: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        request = urllib.request.Request(
            self._endpoint(query),
            data=data,
            headers=self._headers(method),
            method=method,
        )
        try:
            with self.opener(request, timeout=self.timeout_seconds) as response:
                body = response.read().decode("utf-8")
                status = int(getattr(response, "status", response.getcode()))
        except urllib.error.HTTPError as exc:
            status = int(exc.code)
            body = exc.read().decode("utf-8", errors="replace")
        except (OSError, TimeoutError, urllib.error.URLError) as exc:
            raise StateStoreUnavailable(
                f"Supabase request failed: {type(exc).__name__}"
            ) from exc
        try:
            value = json.loads(body) if body else None
        except json.JSONDecodeError:
            value = None
        return status, value

    def _read(self) -> tuple[AgentState, int]:
        query = urllib.parse.urlencode(
            {"agent_id": f"eq.{self.agent_id}", "select": "version,snapshot"}
        )
        status, value = self._request("GET", query)
        if status != 200:
            raise StateStoreUnavailable(f"Supabase state read failed with status {status}")
        if not isinstance(value, list) or not value:
            return AgentState(agent_id=self.agent_id), 0
        row = value[0]
        if not isinstance(row, dict):
            raise CorruptStateError("Supabase state row is invalid")
        try:
            state = AgentState.from_dict(row["snapshot"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CorruptStateError(f"Supabase state snapshot is corrupt: {exc}") from exc
        return state, int(row.get("version", 0))

    def load(self) -> AgentState:
        state, _ = self._read()
        return state

    def mutate(self, mutator: Callable[[AgentState], T], attempts: int = 5) -> T:
        last_error: Exception | None = None
        for attempt in range(max(1, attempts)):
            state, version = self._read()
            result = mutator(state)
            state.revision += 1
            state.updated_at = utc_now()
            snapshot = state.to_dict()
            if version == 0:
                query = urllib.parse.urlencode({"agent_id": f"eq.{self.agent_id}"})
                status, _ = self._request(
                    "POST",
                    query,
                    {
                        "agent_id": self.agent_id,
                        "version": 1,
                        "snapshot": snapshot,
                        "updated_at": state.updated_at,
                    },
                )
                if status in {201, 409}:
                    last_error = StateStoreUnavailable("Supabase state creation conflicted")
                elif status not in {200, 201}:
                    raise StateStoreUnavailable(
                        f"Supabase state creation failed with status {status}"
                    )
                else:
                    return result
            else:
                query = urllib.parse.urlencode(
                    {
                        "agent_id": f"eq.{self.agent_id}",
                        "version": f"eq.{version}",
                    }
                )
                status, value = self._request(
                    "PATCH",
                    query,
                    {
                        "version": version + 1,
                        "snapshot": snapshot,
                        "updated_at": state.updated_at,
                    },
                )
                if status == 200 and isinstance(value, list) and value:
                    return result
                if status in {409, 412}:
                    last_error = StateStoreUnavailable("Supabase state update conflicted")
                else:
                    raise StateStoreUnavailable(
                        f"Supabase state update failed with status {status}"
                    )
            if attempt + 1 < max(1, attempts):
                time.sleep(self.retry_delay_seconds * (2**attempt))
        raise StateStoreUnavailable(f"Supabase state update conflicted repeatedly: {last_error}")

    def healthcheck(self) -> bool:
        try:
            status, _ = self._request("GET", urllib.parse.urlencode({"select": "agent_id", "limit": 1}))
        except StateStoreUnavailable:
            return False
        return status in {200, 204}
