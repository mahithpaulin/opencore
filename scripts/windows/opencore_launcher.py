"""One-click laptop controller for OpenCore on GitHub Codespaces + Colab.

Turns OpenCore ON or OFF from Windows:
  - ``on``:  switches ``OPENCORE_RUNNER_MODE=codespace``, sets durable
             ``control.codespace_enabled=true``, syncs the local Colab proxy
             API key to the Codespaces repository secret, creates or starts
             the OpenCore Codespace (2-core, 240m idle timeout), and kicks off
             local Colab Qwen4 + recovery watchdog in parallel so Colab runs
             as primary and DeepSeek as automatic fallback.
  - ``off``: sets ``control.codespace_enabled=false``, stops the Codespace,
             pauses the local Colab recovery watchdog, and stops the local
             Colab T4 runtime (unless ``--keep-colab`` is passed).
  - ``status``: displays Codespace, durable control, secrets presence, and
                local Colab / watchdog state.

Never prints or logs tokens or API keys.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

DEFAULT_REPO = "mahithpaulin/opencore"
DEFAULT_BRANCH = "main"
DEFAULT_STATE_BRANCH = "opencore-state"
DEFAULT_STATE_PATH = "opencore/state.json"
DEFAULT_MACHINE = "basicLinux32gb"
DEFAULT_IDLE_TIMEOUT = 240
DEFAULT_RETENTION_MINUTES = 43200
DEFAULT_DISPLAY_NAME = "OpenCore Agent"
RUNNER_MODE_VAR = "OPENCORE_RUNNER_MODE"
COLAB_SECRET_NAME = "OPENCORE_COLAB_API_KEY"
DEEPSEEK_SECRET_NAME = "OPENCODE_API_KEY"
USER_AGENT = "opencore-codespace-launcher/1"

HOME = pathlib.Path.home()
TEMP = pathlib.Path(os.environ.get("TEMP") or os.environ.get("TMP") or str(HOME))
QWEN_LOG_DIR = TEMP / "qwen4-start"
DEFAULT_OPENCODE_CONFIG = HOME / ".config" / "opencode" / "opencode.json"
DEFAULT_LAUNCHER_STATE = QWEN_LOG_DIR / "codespace_launcher_state.json"
DEFAULT_PAUSE_FLAG = QWEN_LOG_DIR / "paused.flag"
DEFAULT_COLAB_STATUS = QWEN_LOG_DIR / "status.json"
DEFAULT_WATCHDOG_PID = QWEN_LOG_DIR / "recovery_watchdog.pid"
DEFAULT_LOCAL_COLAB = HOME / "Documents" / "qwen4-colab" / "tools" / "local-colab.ps1"
DEFAULT_WATCHDOG_SCRIPT = HOME / "Documents" / "qwen4-colab" / "tools" / "colab_recovery_watchdog.py"
DEFAULT_PYTHON = r"C:\Users\Good\.local\python\python.exe"
DEFAULT_COLAB_EXE = r"C:\Users\Good\.local\bin\colab.exe"
DEFAULT_GH_EXE = r"C:\Users\Good\.local\gh\bin\gh.exe"
POWERSHELL = r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"


def redact(text: str) -> str:
    value = str(text)
    value = re.sub(r"sk-qwen4-[A-Za-z0-9_\-]+", "sk-qwen4-<redacted>", value)
    value = re.sub(r"gh[pousr]_[A-Za-z0-9_]+", "gh<redacted>", value)
    value = re.sub(r"github_pat_[A-Za-z0-9_]+", "github_pat_<redacted>", value)
    return value


def log(message: str) -> None:
    print(redact(message), flush=True)


def github_token() -> str:
    for name in ("GITHUB_PERSONAL_ACCESS_TOKEN", "OPENCORE_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        value = os.environ.get(name, "").strip()
        if value:
            return value
    if os.name == "nt":
        try:
            import winreg

            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
                for name in ("GITHUB_PERSONAL_ACCESS_TOKEN", "OPENCORE_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
                    try:
                        value, _ = winreg.QueryValueEx(key, name)
                    except OSError:
                        continue
                    if isinstance(value, str) and value.strip():
                        return value.strip()
        except Exception:  # noqa: BLE001
            pass
    return ""


def read_local_colab_key(config_path: pathlib.Path = DEFAULT_OPENCODE_CONFIG) -> str:
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    except Exception:  # noqa: BLE001
        return ""
    providers = cfg.get("providers") if isinstance(cfg, dict) else {}
    if not isinstance(providers, dict):
        return ""
    for name in ("qwen4", "qwen4-colab"):
        entry = providers.get(name)
        if isinstance(entry, dict):
            settings = entry.get("settings")
            if isinstance(settings, dict):
                key = str(settings.get("apiKey") or "").strip()
                if key and not key.startswith("{env:"):
                    return key
    return ""


def api(
    token: str,
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 25.0,
) -> tuple[int, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
        "User-Agent": USER_AGENT,
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", "replace")
            parsed = json.loads(body) if body.strip() else None
            return int(getattr(resp, "status", 200) or 200), parsed
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            pass
        try:
            parsed = json.loads(body) if body.strip() else None
        except ValueError:
            parsed = {"message": body[:300]}
        return int(exc.code), parsed
    except Exception as exc:  # noqa: BLE001
        return 0, {"message": f"{type(exc).__name__}: {str(exc)[:200]}"}


def read_branch_json(
    token: str,
    repo: str,
    branch: str,
    path: str,
) -> tuple[dict[str, Any] | None, str | None, int]:
    url = (
        f"https://api.github.com/repos/{repo}/contents/"
        f"{urllib.parse.quote(path)}?ref={urllib.parse.quote(branch)}"
    )
    status, meta = api(token, "GET", url)
    if status != 200 or not isinstance(meta, dict):
        return None, None, status
    sha = str(meta.get("sha") or "") or None
    content = meta.get("content")
    raw = ""
    if isinstance(content, str) and content.strip() and meta.get("encoding") == "base64":
        raw = base64.b64decode(content).decode("utf-8", "replace")
    elif sha:
        blob_url = f"https://api.github.com/repos/{repo}/git/blobs/{sha}"
        req = urllib.request.Request(
            blob_url,
            headers={
                "Authorization": f"Bearer {token}",
                "Accept": "application/vnd.github.raw+json",
                "User-Agent": USER_AGENT,
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method="GET",
        )
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                raw = resp.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001
            return None, sha, status
    else:
        download_url = str(meta.get("download_url") or "").strip()
        if download_url:
            req = urllib.request.Request(
                download_url,
                headers={"Authorization": f"Bearer {token}", "User-Agent": USER_AGENT},
                method="GET",
            )
            try:
                with urllib.request.urlopen(req, timeout=25) as resp:
                    raw = resp.read().decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                return None, sha, status
    if not raw:
        return None, sha, status
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None, sha, status
    return (parsed if isinstance(parsed, dict) else None), sha, status


def update_codespace_control(
    token: str,
    repo: str,
    state_branch: str,
    state_path: str,
    *,
    enabled: bool,
    by: str = "laptop-launcher",
) -> bool:
    for attempt in range(5):
        data, sha, status = read_branch_json(token, repo, state_branch, state_path)
        if data is None or not sha:
            log(f"could not read {state_path} (HTTP {status})")
            return False
        control = data.setdefault("control", {})
        if not isinstance(control, dict):
            control = {}
            data["control"] = control
        now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        changed = bool(control.get("codespace_enabled")) != bool(enabled)
        control["codespace_enabled"] = bool(enabled)
        control["codespace_updated_at"] = now_iso
        control["codespace_updated_by"] = by
        if enabled and not str(control.get("model_profile") or "").strip():
            control["model_profile"] = "auto"
            changed = True
        if not changed and attempt == 0:
            return True
        data["revision"] = int(data.get("revision", 0) or 0) + 1
        data["updated_at"] = now_iso
        encoded = base64.b64encode(
            (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ).decode("ascii")
        url = f"https://api.github.com/repos/{repo}/contents/{urllib.parse.quote(state_path)}"
        status_put, resp = api(
            token,
            "PUT",
            url,
            {
                "message": f"chore: set codespace_enabled={str(enabled).lower()}",
                "content": encoded,
                "branch": state_branch,
                "sha": sha,
            },
        )
        if status_put in (200, 201):
            return True
        if status_put not in (409, 422):
            log(f"failed to update {state_path}: HTTP {status_put} {str(resp)[:160]}")
            return False
        time.sleep(1 + attempt)
    log(f"failed to update {state_path} after retries")
    return False


def ensure_repo_variable(token: str, repo: str, name: str, value: str) -> bool:
    base = f"https://api.github.com/repos/{repo}/actions/variables"
    status, data = api(token, "GET", f"{base}/{name}")
    if status == 200 and isinstance(data, dict) and str(data.get("value", "")) == value:
        return True
    if status == 404:
        status2, data2 = api(token, "POST", base, {"name": name, "value": value})
    elif status == 200:
        status2, data2 = api(token, "PATCH", f"{base}/{name}", {"name": name, "value": value})
    else:
        log(f"variable lookup failed for {name}: HTTP {status} {str(data)[:160]}")
        return False
    if status2 not in (201, 204):
        log(f"variable update failed for {name}: HTTP {status2} {str(data2)[:160]}")
        return False
    return True


def list_codespace_secret_names(token: str, repo: str) -> set[str]:
    names: set[str] = set()
    for url in (
        f"https://api.github.com/repos/{repo}/codespaces/secrets",
        "https://api.github.com/user/codespaces/secrets",
    ):
        status, data = api(token, "GET", url)
        if status == 200 and isinstance(data, dict):
            for item in data.get("secrets", []) or []:
                if isinstance(item, dict) and item.get("name"):
                    names.add(str(item["name"]))
    return names


def sync_codespace_secret(
    token: str,
    repo: str,
    name: str,
    value: str,
    state: dict[str, Any],
) -> bool:
    if not value:
        return False
    fingerprint = hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]
    state_key = f"cs_secret_fp:{repo}:{name}"
    if state.get(state_key) == fingerprint:
        return True
    try:
        from nacl import public
    except Exception:  # noqa: BLE001
        log(f"skipping Codespaces secret sync for {name}: PyNaCl not installed")
        return False
    status, data = api(
        token,
        "GET",
        f"https://api.github.com/repos/{repo}/codespaces/secrets/public-key",
    )
    if status != 200 or not isinstance(data, dict):
        log(f"Codespaces public key lookup failed: HTTP {status} {str(data)[:160]}")
        return False
    key_id = str(data.get("key_id") or "")
    pub_key = str(data.get("key") or "")
    if not key_id or not pub_key:
        return False
    box = public.SealedBox(public.PublicKey(base64.b64decode(pub_key)))
    encrypted = base64.b64encode(box.encrypt(value.encode("utf-8"))).decode("ascii")
    status_put, resp = api(
        token,
        "PUT",
        f"https://api.github.com/repos/{repo}/codespaces/secrets/{name}",
        {"encrypted_value": encrypted, "key_id": key_id},
    )
    if status_put not in (201, 204):
        log(f"Codespaces secret update failed for {name}: HTTP {status_put} {str(resp)[:160]}")
        return False
    state[state_key] = fingerprint
    return True


def select_codespace(codespaces: list[dict[str, Any]], repo: str) -> dict[str, Any] | None:
    target = repo.strip().lower()
    matches = [
        item
        for item in codespaces
        if str((item.get("repository") or {}).get("full_name") or "").strip().lower() == target
    ]
    if not matches:
        return None
    for preferred in ("Available", "Starting", "Rebuilding", "Shutdown"):
        for item in matches:
            if item.get("state") == preferred:
                return item
    return matches[0]


def list_codespaces(token: str) -> list[dict[str, Any]]:
    status, data = api(token, "GET", "https://api.github.com/user/codespaces?per_page=50")
    if status != 200 or not isinstance(data, dict):
        log(f"codespaces list failed: HTTP {status} {str(data)[:160]}")
        return []
    return [item for item in (data.get("codespaces") or []) if isinstance(item, dict)]


def ensure_codespace_started(
    token: str,
    repo: str,
    *,
    branch: str = DEFAULT_BRANCH,
    machine: str = DEFAULT_MACHINE,
    idle_timeout_minutes: int = DEFAULT_IDLE_TIMEOUT,
    retention_period_minutes: int = DEFAULT_RETENTION_MINUTES,
    display_name: str = DEFAULT_DISPLAY_NAME,
    wait_seconds: int = 180,
) -> dict[str, Any] | None:
    cs = select_codespace(list_codespaces(token), repo)
    if cs is None:
        log(f"Creating Codespace for {repo} ({machine}, idle={idle_timeout_minutes}m)...")
        status, data = api(
            token,
            "POST",
            f"https://api.github.com/repos/{repo}/codespaces",
            {
                "ref": branch,
                "machine": machine,
                "idle_timeout_minutes": int(idle_timeout_minutes),
                "retention_period_minutes": int(retention_period_minutes),
                "display_name": display_name,
            },
        )
        if status not in (200, 201, 202) or not isinstance(data, dict):
            log(f"Failed to create Codespace: HTTP {status} {str(data)[:240]}")
            return None
        cs = data
    else:
        name = str(cs.get("name") or "")
        state = str(cs.get("state") or "")
        if state == "Available":
            log(f"Codespace '{name}' is already Available.")
            return cs
        if state in ("Starting", "Provisioning", "Rebuilding", "Queued"):
            log(f"Codespace '{name}' is already {state}.")
        else:
            log(f"Starting Codespace '{name}' (was {state})...")
            status, data = api(token, "POST", f"https://api.github.com/user/codespaces/{name}/start")
            if status not in (200, 201, 202):
                log(f"Failed to start Codespace '{name}': HTTP {status} {str(data)[:240]}")
                return None
            if isinstance(data, dict):
                cs = data

    name = str(cs.get("name") or "")
    if not name or wait_seconds <= 0:
        return cs
    deadline = time.time() + wait_seconds
    last_state = ""
    while time.time() < deadline:
        status, data = api(token, "GET", f"https://api.github.com/user/codespaces/{name}")
        if status == 200 and isinstance(data, dict):
            cs = data
            cur_state = str(cs.get("state") or "")
            if cur_state != last_state:
                log(f"Codespace '{name}': {cur_state}")
                last_state = cur_state
            if cur_state == "Available":
                return cs
            if cur_state in ("Failed", "Deleted", "Archived"):
                return cs
        time.sleep(5)
    return cs


def stop_codespace(token: str, repo: str) -> bool:
    cs = select_codespace(list_codespaces(token), repo)
    if cs is None:
        log(f"No Codespace exists for {repo}.")
        return True
    name = str(cs.get("name") or "")
    state = str(cs.get("state") or "")
    if state in ("Shutdown", "Stopped", "ShuttingDown", "Archived", "Deleted"):
        log(f"Codespace '{name}' is already {state}.")
        return True
    log(f"Stopping Codespace '{name}' (was {state})...")
    status, data = api(token, "POST", f"https://api.github.com/user/codespaces/{name}/stop")
    if status in (200, 202):
        log(f"Stop requested for Codespace '{name}'.")
        return True
    log(f"Failed to stop Codespace '{name}': HTTP {status} {str(data)[:240]}")
    return False


def find_gh() -> str | None:
    found = shutil.which("gh")
    if found:
        return found
    if pathlib.Path(DEFAULT_GH_EXE).exists():
        return DEFAULT_GH_EXE
    return None


def ensure_agent_running_via_ssh(token: str, codespace_name: str) -> bool:
    """Confirm the detached agent loop is running inside the Codespace.

    GitHub's ``devcontainer up`` can tear down background children spawned
    directly by ``postStartCommand``; kicking ``start-if-enabled`` inside a
    login shell over ``gh codespace ssh`` ensures the detached ``setsid`` loop
    survives with Codespaces secrets and ``GITHUB_TOKEN`` loaded.
    """
    gh = find_gh()
    if not gh or not codespace_name:
        return False
    remote_cmd = (
        "cd /workspaces/opencore && chmod +x scripts/codespace-agent.sh "
        "&& ./scripts/codespace-agent.sh start-if-enabled"
    )
    b64 = base64.b64encode(remote_cmd.encode("utf-8")).decode("ascii")
    env = dict(os.environ)
    env["GH_TOKEN"] = token
    try:
        res = subprocess.run(
            [
                gh,
                "codespace",
                "ssh",
                "-c",
                codespace_name,
                "--",
                f"echo {b64} | base64 -d | bash -l",
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
            check=False,
        )
    except Exception as exc:  # noqa: BLE001
        log(f"Could not verify Codespace agent over SSH: {type(exc).__name__}")
        return False
    out = (res.stdout or "").strip()
    if out:
        for line in out.splitlines()[-5:]:
            log(f"[codespace] {line}")
    if res.returncode != 0:
        err = (res.stderr or "").strip()
        if err:
            log(f"[codespace] ssh note: {err[:200]}")
        return False
    return True


def load_launcher_state(path: pathlib.Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def save_launcher_state(path: pathlib.Path, data: dict[str, Any]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def watchdog_running(pid_file: pathlib.Path = DEFAULT_WATCHDOG_PID) -> int | None:
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if os.name == "nt":
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        return pid if str(pid) in proc.stdout else None
    try:
        os.kill(pid, 0)
        return pid
    except OSError:
        return None


def start_local_colab_and_watchdog(api_key: str) -> None:
    if os.name != "nt":
        log("Skipping local Windows Colab launch on non-Windows host.")
        return
    DEFAULT_PAUSE_FLAG.unlink(missing_ok=True)
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if watchdog_running() is None and DEFAULT_WATCHDOG_SCRIPT.exists():
        log("Starting local Colab recovery watchdog...")
        subprocess.Popen(
            [DEFAULT_PYTHON, str(DEFAULT_WATCHDOG_SCRIPT)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
    else:
        pid = watchdog_running()
        if pid is not None:
            log(f"Local Colab recovery watchdog already running (pid={pid}).")

    if DEFAULT_LOCAL_COLAB.exists():
        log("Launching Colab Qwen4 T4 startup in background...")
        QWEN_LOG_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            POWERSHELL,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(DEFAULT_LOCAL_COLAB),
            "-Action",
            "start",
            "-Session",
            "qwen4",
            "-Gpu",
            "T4",
        ]
        if api_key:
            cmd += ["-ApiKey", api_key]
        out_path = QWEN_LOG_DIR / "launcher_colab.log"
        with open(out_path, "wb") as handle:
            subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=handle,
                stderr=subprocess.STDOUT,
                creationflags=flags,
            )
    else:
        log(f"local-colab.ps1 not found at {DEFAULT_LOCAL_COLAB}; skipping Colab boot.")


def stop_local_colab_and_pause_watchdog() -> None:
    if os.name != "nt":
        return
    QWEN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_PAUSE_FLAG.write_text(
        time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()) + "\n",
        encoding="utf-8",
    )
    pid = watchdog_running()
    if pid is not None:
        log(f"Stopping local Colab recovery watchdog (pid={pid})...")
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True, check=False)
        DEFAULT_WATCHDOG_PID.unlink(missing_ok=True)
    if DEFAULT_LOCAL_COLAB.exists():
        log("Stopping local Colab 'qwen4' session...")
        subprocess.run(
            [
                POWERSHELL,
                "-NoProfile",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(DEFAULT_LOCAL_COLAB),
                "-Action",
                "stop",
                "-Session",
                "qwen4",
            ],
            check=False,
        )


def active_actions_continuous_runs(token: str, repo: str) -> list[int]:
    status, data = api(
        token,
        "GET",
        f"https://api.github.com/repos/{repo}/actions/workflows/continuous.yml/runs?per_page=10",
    )
    if status != 200 or not isinstance(data, dict):
        return []
    ids: list[int] = []
    for run in data.get("workflow_runs") or []:
        if isinstance(run, dict) and run.get("status") in (
            "queued",
            "in_progress",
            "waiting",
            "pending",
            "requested",
        ):
            ids.append(int(run["id"]))
    return ids


def cmd_on(args: argparse.Namespace) -> int:
    token = github_token()
    if not token:
        log("ERROR: GITHUB_PERSONAL_ACCESS_TOKEN not found in environment.")
        return 2
    state = load_launcher_state(DEFAULT_LAUNCHER_STATE)
    colab_key = read_local_colab_key()

    log(f"=== OpenCore ON ({args.repo}) ===")
    ensure_repo_variable(token, args.repo, RUNNER_MODE_VAR, "codespace")
    if not update_codespace_control(
        token,
        args.repo,
        args.state_branch,
        args.state_path,
        enabled=True,
    ):
        return 1

    if colab_key:
        if sync_codespace_secret(token, args.repo, COLAB_SECRET_NAME, colab_key, state):
            save_launcher_state(DEFAULT_LAUNCHER_STATE, state)
            log(f"Synced Codespaces secret {COLAB_SECRET_NAME}.")
    else:
        log(f"Note: local Colab API key not found; skipped syncing {COLAB_SECRET_NAME}.")

    secret_names = list_codespace_secret_names(token, args.repo)
    if DEEPSEEK_SECRET_NAME not in secret_names:
        log(
            f"NOTE: Codespaces secret '{DEEPSEEK_SECRET_NAME}' is not set yet. "
            f"Add it once at https://github.com/{args.repo}/settings/secrets/codespaces "
            "so DeepSeek fallback works inside Codespaces."
        )

    if not args.no_colab:
        start_local_colab_and_watchdog(colab_key)

    cs = ensure_codespace_started(
        token,
        args.repo,
        branch=args.branch,
        machine=args.machine,
        idle_timeout_minutes=args.idle_timeout,
        retention_period_minutes=DEFAULT_RETENTION_MINUTES,
        wait_seconds=args.wait_seconds,
    )
    if cs is None:
        return 1

    running_actions = active_actions_continuous_runs(token, args.repo)
    if running_actions:
        log(f"Note: Actions continuous.yml run(s) still active: {running_actions}")

    log(f"Codespace ready: {cs.get('name')} [{cs.get('state')}]")
    if cs.get("state") == "Available" and cs.get("name"):
        if not ensure_agent_running_via_ssh(token, str(cs["name"])):
            log("Note: SSH verify skipped or failed; check postStartCommand in the Codespace if needed.")
    if cs.get("web_url"):
        log(f"Open in browser: {cs['web_url']}")
    log("Agent runs detached in Codespaces (Colab primary, DeepSeek fallback).")
    log("Colab status file: " + str(DEFAULT_COLAB_STATUS))
    return 0


def cmd_off(args: argparse.Namespace) -> int:
    token = github_token()
    if not token:
        log("ERROR: GITHUB_PERSONAL_ACCESS_TOKEN not found in environment.")
        return 2
    log(f"=== OpenCore OFF ({args.repo}) ===")
    update_codespace_control(
        token,
        args.repo,
        args.state_branch,
        args.state_path,
        enabled=False,
    )
    ok = stop_codespace(token, args.repo)
    if not args.keep_colab:
        stop_local_colab_and_pause_watchdog()
    return 0 if ok else 1


def cmd_status(args: argparse.Namespace) -> int:
    token = github_token()
    if not token:
        log("ERROR: GITHUB_PERSONAL_ACCESS_TOKEN not found in environment.")
        return 2
    log(f"=== OpenCore Status ({args.repo}) ===")
    st, var = api(token, "GET", f"https://api.github.com/repos/{args.repo}/actions/variables/{RUNNER_MODE_VAR}")
    mode = var.get("value") if st == 200 and isinstance(var, dict) else "(unset -> actions)"
    log(f"Runner mode: {mode}")

    data, _, code = read_branch_json(token, args.repo, args.state_branch, args.state_path)
    control = data.get("control", {}) if isinstance(data, dict) else {}
    log(f"State read: HTTP {code} | rev={data.get('revision') if isinstance(data, dict) else '?'}")
    log(f"control.codespace_enabled: {control.get('codespace_enabled')}")
    log(f"control.model_profile: {control.get('model_profile')}")

    secret_names = list_codespace_secret_names(token, args.repo)
    log(
        f"Codespaces secrets: {DEEPSEEK_SECRET_NAME}={'set' if DEEPSEEK_SECRET_NAME in secret_names else 'MISSING'}, "
        f"{COLAB_SECRET_NAME}={'set' if COLAB_SECRET_NAME in secret_names else 'MISSING'}"
    )

    cs = select_codespace(list_codespaces(token), args.repo)
    if cs:
        machine_info = cs.get("machine") if isinstance(cs.get("machine"), dict) else {}
        log(
            f"Codespace: {cs.get('name')} | state={cs.get('state')} | "
            f"machine={machine_info.get('name')} | idle={cs.get('idle_timeout_minutes')}m"
        )
        if cs.get("web_url"):
            log(f"URL: {cs['web_url']}")
    else:
        log("Codespace: (none created yet)")

    actions = active_actions_continuous_runs(token, args.repo)
    log(f"Active Actions continuous runs: {actions or 'none'}")

    pid = watchdog_running()
    paused = DEFAULT_PAUSE_FLAG.exists()
    log(f"Local Colab watchdog: {'pid=' + str(pid) if pid else 'stopped'} | paused={paused}")
    if DEFAULT_COLAB_STATUS.exists():
        try:
            cs_status = json.loads(DEFAULT_COLAB_STATUS.read_text(encoding="utf-8-sig"))
            log(
                f"Local Colab status: state={cs_status.get('state')} stage={cs_status.get('stage')} "
                f"msg={cs_status.get('message')}"
            )
        except Exception:  # noqa: BLE001
            pass
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("on", "off", "status"))
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--branch", default=DEFAULT_BRANCH)
    parser.add_argument("--state-branch", default=DEFAULT_STATE_BRANCH)
    parser.add_argument("--state-path", default=DEFAULT_STATE_PATH)
    parser.add_argument("--machine", default=DEFAULT_MACHINE)
    parser.add_argument("--idle-timeout", type=int, default=DEFAULT_IDLE_TIMEOUT)
    parser.add_argument("--wait-seconds", type=int, default=180)
    parser.add_argument("--no-colab", action="store_true")
    parser.add_argument("--keep-colab", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.action == "on":
        return cmd_on(args)
    if args.action == "off":
        return cmd_off(args)
    return cmd_status(args)


if __name__ == "__main__":
    raise SystemExit(main())
