from __future__ import annotations

import os
import shutil
from pathlib import Path

from agent.config import AppConfig
from agent.memory.git import GitStateStore
from agent.memory.supabase import SupabaseStateStore
from agent.state import LocalStateStore, StateStore


def _env_value(name: str, fallback: str = "") -> str:
    return os.environ.get(name, fallback).strip()


def build_state_store(config: AppConfig) -> StateStore:
    state_config = config.state
    backend = str(state_config.get("backend", "auto")).lower()
    local_path = Path(
        str(state_config.get("local_path", config.root / "state" / "opencore-state.json"))
    )
    if not local_path.is_absolute():
        local_path = config.root / local_path
    if backend == "local":
        return LocalStateStore(local_path, config.agent_id)

    supabase_url = _env_value(
        "SUPABASE_URL", str(state_config.get("supabase_url", ""))
    )
    supabase_key = _env_value(
        "SUPABASE_SERVICE_ROLE_KEY",
        _env_value("SUPABASE_ANON_KEY", str(state_config.get("supabase_key", ""))),
    )
    if backend == "supabase":
        if not supabase_url or not supabase_key:
            raise RuntimeError("Supabase state is selected but credentials are missing")
        return SupabaseStateStore(
            supabase_url,
            supabase_key,
            config.agent_id,
            str(state_config.get("supabase_table", "opencore_agent_state")),
        )

    repo_slug = _env_value(
        "GITHUB_REPOSITORY", str(state_config.get("repo", ""))
    )
    if backend == "git":
        if not repo_slug:
            raise RuntimeError("Git state is selected but no repository is configured")
        return GitStateStore(
            repo_slug,
            config.agent_id,
            str(state_config.get("branch", "opencore-state")),
            str(state_config.get("path", "opencore/state.json")),
            str(state_config.get("base_branch", "main")),
        )

    if backend != "auto":
        raise RuntimeError(f"unknown state backend: {backend}")

    if supabase_url and supabase_key:
        candidate = SupabaseStateStore(
            supabase_url,
            supabase_key,
            config.agent_id,
            str(state_config.get("supabase_table", "opencore_agent_state")),
        )
        if candidate.healthcheck():
            return candidate

    if repo_slug and shutil.which("gh") and (
        os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    ):
        return GitStateStore(
            repo_slug,
            config.agent_id,
            str(state_config.get("branch", "opencore-state")),
            str(state_config.get("path", "opencore/state.json")),
            str(state_config.get("base_branch", "main")),
        )

    if os.environ.get("GITHUB_ACTIONS") == "true":
        raise RuntimeError(
            "no durable state backend is available; configure Supabase or GitHub state"
        )
    return LocalStateStore(local_path, config.agent_id)
