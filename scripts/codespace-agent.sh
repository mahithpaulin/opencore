#!/usr/bin/env bash
set -euo pipefail

# Manage the persistent OpenCore continuous agent loop inside a GitHub Codespace.
# Runtime files (PID, lock, logs) live outside the git checkout so `git add -A`
# in pull-request preparation never stages them.

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/opencore"
PID_FILE="$STATE_DIR/agent.pid"
LOCK_FILE="$STATE_DIR/agent.lock"
LOG_FILE="$STATE_DIR/agent.log"
STOP_FILE="$STATE_DIR/stop.flag"
OMNI_DIR="${XDG_STATE_HOME:-$HOME/.local/state}/omniroute"
OMNI_PID_FILE="$OMNI_DIR/omniroute.pid"
OMNI_LOG_FILE="$OMNI_DIR/omniroute.log"
OMNI_PORT="${OMNIROUTE_PORT:-20128}"
STATE_BRANCH="${OPENCORE_STATE_BRANCH:-opencore-state}"
STATE_PATH="${OPENCORE_STATE_PATH:-opencore/state.json}"
ENDPOINT_PATH="${OPENCORE_ENDPOINT_PATH:-opencore/colab_endpoint.json}"
PYTHON_BIN="${PYTHON_BIN:-python}"

mkdir -p "$STATE_DIR" "$OMNI_DIR"

resolve_github_env() {
    if [ -z "${GH_TOKEN:-}" ]; then
        if [ -n "${GITHUB_TOKEN:-}" ]; then
            export GH_TOKEN="$GITHUB_TOKEN"
        elif command -v gh >/dev/null 2>&1; then
            local tok=""
            tok="$(gh auth token 2>/dev/null || true)"
            if [ -n "$tok" ]; then
                export GH_TOKEN="$tok"
            fi
        fi
    fi
    if [ -z "${GITHUB_REPOSITORY:-}" ]; then
        local remote=""
        remote="$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || true)"
        if [ -n "$remote" ]; then
            GITHUB_REPOSITORY="$(printf '%s' "$remote" | sed -E 's#^(https://github\.com/|git@github\.com:)##; s#\.git$##')"
        fi
    fi
    export GITHUB_REPOSITORY="${GITHUB_REPOSITORY:-mahithpaulin/opencore}"
}

codespace_enabled() {
    resolve_github_env
    "$PYTHON_BIN" - "$GITHUB_REPOSITORY" "$STATE_BRANCH" "$STATE_PATH" <<'PY'
import base64
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request

repo, branch, path = sys.argv[1:4]
token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
headers = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "opencore-codespace-agent",
}
if token:
    headers["Authorization"] = f"Bearer {token}"
url = (
    f"https://api.github.com/repos/{repo}/contents/"
    f"{urllib.parse.quote(path)}?ref={urllib.parse.quote(branch)}"
)
try:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=15) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
except Exception as exc:
    print(f"error:{type(exc).__name__}", file=sys.stderr)
    sys.exit(2)

raw = None
content = meta.get("content") if isinstance(meta, dict) else None
sha = str(meta.get("sha") or "").strip() if isinstance(meta, dict) else ""
if isinstance(content, str) and content.strip() and meta.get("encoding") == "base64":
    raw = base64.b64decode(content).decode("utf-8", "replace")
elif sha:
    blob_url = f"https://api.github.com/repos/{repo}/git/blobs/{sha}"
    blob_headers = dict(headers)
    blob_headers["Accept"] = "application/vnd.github.raw+json"
    req2 = urllib.request.Request(blob_url, headers=blob_headers, method="GET")
    with urllib.request.urlopen(req2, timeout=20) as resp2:
        raw = resp2.read().decode("utf-8", "replace")
else:
    download_url = str(meta.get("download_url") or "").strip() if isinstance(meta, dict) else ""
    if download_url:
        req2 = urllib.request.Request(download_url, headers=headers, method="GET")
        with urllib.request.urlopen(req2, timeout=20) as resp2:
            raw = resp2.read().decode("utf-8", "replace")

if not raw:
    sys.exit(1)

data = json.loads(raw)
control = data.get("control") if isinstance(data, dict) else {}
enabled = bool(control.get("codespace_enabled")) if isinstance(control, dict) else False
sys.exit(0 if enabled else 1)
PY
}

load_colab_endpoint() {
    if [ -n "${OPENCORE_COLAB_BASE_URL:-}" ]; then
        return 0
    fi
    resolve_github_env
    local resolved=""
    resolved="$("$PYTHON_BIN" - "$GITHUB_REPOSITORY" "$STATE_BRANCH" "$ENDPOINT_PATH" <<'PY' || true
import base64
import json
import os
import sys
import urllib.parse
import urllib.request

repo, branch, path = sys.argv[1:4]
token = (os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or "").strip()
headers = {
    "Accept": "application/vnd.github+json",
    "User-Agent": "opencore-codespace-agent",
}
if token:
    headers["Authorization"] = f"Bearer {token}"
url = (
    f"https://api.github.com/repos/{repo}/contents/"
    f"{urllib.parse.quote(path)}?ref={urllib.parse.quote(branch)}"
)
try:
    req = urllib.request.Request(url, headers=headers, method="GET")
    with urllib.request.urlopen(req, timeout=10) as resp:
        meta = json.loads(resp.read().decode("utf-8"))
    content = meta.get("content") if isinstance(meta, dict) else ""
    if not isinstance(content, str) or not content.strip():
        sys.exit(0)
    data = json.loads(base64.b64decode(content).decode("utf-8"))
    base = str(data.get("base_url") or "").strip().rstrip("/")
    if base.startswith("https://"):
        if not base.endswith("/v1"):
            base = base + "/v1"
        print(base)
except Exception:
    pass
PY
)"
    if [ -n "$resolved" ]; then
        export OPENCORE_COLAB_BASE_URL="$resolved"
    fi
}

is_running() {
    if [ ! -f "$PID_FILE" ]; then
        return 1
    fi
    local pid=""
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [ -z "$pid" ]; then
        return 1
    fi
    kill -0 "$pid" 2>/dev/null
}

configure_git() {
    if [ -z "$(git -C "$REPO_ROOT" config user.name 2>/dev/null || true)" ]; then
        git -C "$REPO_ROOT" config user.name "OpenCore Agent"
    fi
    if [ -z "$(git -C "$REPO_ROOT" config user.email 2>/dev/null || true)" ]; then
        git -C "$REPO_ROOT" config user.email "opencore@users.noreply.github.com"
    fi
    if command -v gh >/dev/null 2>&1; then
        gh auth setup-git >/dev/null 2>&1 || true
    fi
}

sync_main_if_clean() {
    local branch=""
    branch="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || true)"
    if [ "$branch" != "main" ]; then
        return 0
    fi
    if [ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]; then
        return 0
    fi
    git -C "$REPO_ROOT" fetch --quiet origin main || true
    git -C "$REPO_ROOT" merge --ff-only --quiet origin/main || true
}

is_omniroute_running() {
    if [ ! -f "$OMNI_PID_FILE" ]; then
        return 1
    fi
    local pid=""
    pid="$(cat "$OMNI_PID_FILE" 2>/dev/null || true)"
    [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}

start_omniroute() {
    if ! command -v omniroute >/dev/null 2>&1; then
        printf 'omniroute CLI not installed; skipping gateway startup.\n'
        return 0
    fi
    if is_omniroute_running; then
        printf 'OmniRoute is already running (pid=%s, port=%s).\n' "$(cat "$OMNI_PID_FILE")" "$OMNI_PORT"
    else
        export OMNIROUTE_BASE_URL="${OMNIROUTE_BASE_URL:-http://127.0.0.1:${OMNI_PORT}/v1}"
        export OMNIROUTE_API_KEY="${OMNIROUTE_API_KEY:-sk_omniroute}"
        if command -v setsid >/dev/null 2>&1; then
            OMNIROUTE_SERVER_HOST="${OMNIROUTE_SERVER_HOST:-127.0.0.1}" PORT="$OMNI_PORT" nohup setsid omniroute --port "$OMNI_PORT" </dev/null >>"$OMNI_LOG_FILE" 2>&1 &
        else
            OMNIROUTE_SERVER_HOST="${OMNIROUTE_SERVER_HOST:-127.0.0.1}" PORT="$OMNI_PORT" nohup omniroute --port "$OMNI_PORT" </dev/null >>"$OMNI_LOG_FILE" 2>&1 &
        fi
        local opid=$!
        printf '%s\n' "$opid" >"$OMNI_PID_FILE"
        printf 'Started OmniRoute gateway (pid=%s, port=%s, log=%s).\n' "$opid" "$OMNI_PORT" "$OMNI_LOG_FILE"
    fi
    export OMNIROUTE_BASE_URL="${OMNIROUTE_BASE_URL:-http://127.0.0.1:${OMNI_PORT}/v1}"
    export OMNIROUTE_API_KEY="${OMNIROUTE_API_KEY:-sk_omniroute}"
    ensure_omniroute_combo
}

ensure_omniroute_combo() {
    command -v omniroute >/dev/null 2>&1 || return 0
    for _ in $(seq 1 15); do
        if curl -fsS "http://127.0.0.1:${OMNI_PORT}/api/health" >/dev/null 2>&1; then
            break
        fi
        sleep 1
    done
    local has_default=""
    has_default="$(curl -fsS "http://127.0.0.1:${OMNI_PORT}/api/combos" 2>/dev/null | "$PYTHON_BIN" -c 'import json,sys; d=json.load(sys.stdin); print("yes" if any(c.get("name")=="default" for c in (d.get("combos") or [])) else "no")' 2>/dev/null || echo "")"
    if [ "$has_default" = "no" ]; then
        omniroute combo create default --strategy priority \
            --models "aihorde/koboldcpp/Llama-3.2-3B-Instruct,aihorde/koboldcpp/Apertus-v1.5-8B" \
            >/dev/null 2>&1 || true
    fi
}

stop_omniroute() {
    if ! is_omniroute_running; then
        rm -f "$OMNI_PID_FILE"
        printf 'OmniRoute is not running.\n'
        return 0
    fi
    local pid=""
    pid="$(cat "$OMNI_PID_FILE")"
    printf 'Stopping OmniRoute (pid=%s)...\n' "$pid"
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$OMNI_PID_FILE"
    printf 'OmniRoute stopped.\n'
}

start_loop() {
    start_omniroute
    if is_running; then
        printf 'OpenCore Codespace agent is already running (pid=%s).\n' "$(cat "$PID_FILE")"
        return 0
    fi
    rm -f "$STOP_FILE"
    if command -v setsid >/dev/null 2>&1; then
        nohup setsid "$0" _loop </dev/null >>"$LOG_FILE" 2>&1 &
    else
        nohup "$0" _loop </dev/null >>"$LOG_FILE" 2>&1 &
    fi
    local pid=$!
    printf '%s\n' "$pid" >"$PID_FILE"
    sleep 1
    if kill -0 "$pid" 2>/dev/null; then
        printf 'Started OpenCore Codespace agent (pid=%s, log=%s).\n' "$pid" "$LOG_FILE"
    else
        rm -f "$PID_FILE"
        printf 'OpenCore Codespace agent exited immediately; check %s.\n' "$LOG_FILE" >&2
        return 1
    fi
}

stop_loop() {
    touch "$STOP_FILE"
    if ! is_running; then
        rm -f "$PID_FILE"
        printf 'OpenCore Codespace agent is not running.\n'
        return 0
    fi
    local pid=""
    pid="$(cat "$PID_FILE")"
    printf 'Stopping OpenCore Codespace agent (pid=%s)...\n' "$pid"
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in $(seq 1 10); do
        if ! kill -0 "$pid" 2>/dev/null; then
            break
        fi
        sleep 1
    done
    if kill -0 "$pid" 2>/dev/null; then
        kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
    printf 'Stopped.\n'
    stop_omniroute
}

run_loop() {
    exec 9>"$LOCK_FILE"
    if command -v flock >/dev/null 2>&1 && ! flock -n 9; then
        printf '[%s] another codespace agent loop holds %s; exiting.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$LOCK_FILE"
        return 0
    fi
    trap 'touch "$STOP_FILE"' INT TERM
    printf '%s\n' "$$" >"$PID_FILE"
    cd "$REPO_ROOT"
    resolve_github_env
    configure_git
    export OMNIROUTE_BASE_URL="${OMNIROUTE_BASE_URL:-http://127.0.0.1:${OMNI_PORT}/v1}"
    export OMNIROUTE_API_KEY="${OMNIROUTE_API_KEY:-sk_omniroute}"

    if ! command -v opencode >/dev/null 2>&1; then
        printf '[%s] installing opencode CLI...\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
        ./scripts/install-opencode.sh
    fi

    while true; do
        if [ -f "$STOP_FILE" ]; then
            printf '[%s] stop flag detected; exiting loop.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            break
        fi
        if codespace_enabled; then
            :
        else
            rc=$?
            if [ "$rc" -eq 1 ]; then
                printf '[%s] control.codespace_enabled is false; exiting loop.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
                break
            fi
            printf '[%s] could not read control.codespace_enabled (rc=%s); retrying in 30s.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$rc"
            sleep 30
            continue
        fi
        resolve_github_env
        sync_main_if_clean
        load_colab_endpoint
        local attempt="codespace-$(hostname -s 2>/dev/null || hostname)-$(date -u +%Y%m%d%H%M%S)"
        printf '[%s] starting continuous shift attempt=%s repo=%s colab_url=%s\n' \
            "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
            "$attempt" \
            "$GITHUB_REPOSITORY" \
            "${OPENCORE_COLAB_BASE_URL:-(unset)}"
        OPENCORE_SHIFT=1 \
        OPENCORE_CONTINUOUS=true \
        OPENCORE_RUN_ATTEMPT="$attempt" \
        PYTHONUNBUFFERED=1 \
            "$PYTHON_BIN" -m agent.cli run --shift 1 --continuous || {
                rc=$?
                printf '[%s] shift attempt %s exited with status %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$attempt" "$rc"
            }
        if [ -f "$STOP_FILE" ]; then
            printf '[%s] stop flag detected after shift; exiting loop.\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
            break
        fi
        sleep 30
    done
    rm -f "$PID_FILE"
}

show_status() {
    if is_running; then
        printf 'running (pid=%s, log=%s)\n' "$(cat "$PID_FILE")" "$LOG_FILE"
    else
        printf 'stopped (log=%s)\n' "$LOG_FILE"
    fi
    if is_omniroute_running; then
        printf 'omniroute: running (pid=%s, port=%s, log=%s)\n' "$(cat "$OMNI_PID_FILE")" "$OMNI_PORT" "$OMNI_LOG_FILE"
    else
        printf 'omniroute: stopped (log=%s)\n' "$OMNI_LOG_FILE"
    fi
    if [ -f "$LOG_FILE" ]; then
        tail -n 15 "$LOG_FILE"
    fi
}

case "${1:-status}" in
    start-if-enabled)
        if codespace_enabled; then
            start_loop
        else
            rc=$?
            if [ "$rc" -eq 1 ]; then
                printf 'OpenCore Codespace agent is disabled (control.codespace_enabled != true); not starting.\n'
            else
                printf 'Could not verify control.codespace_enabled (rc=%s); not auto-starting.\n' "$rc" >&2
            fi
        fi
        ;;
    start)
        start_loop
        ;;
    stop)
        stop_loop
        ;;
    status)
        show_status
        ;;
    start-omniroute)
        start_omniroute
        ;;
    stop-omniroute)
        stop_omniroute
        ;;
    _loop)
        run_loop
        ;;
    *)
        printf 'Usage: %s {start-if-enabled|start|stop|status|start-omniroute|stop-omniroute}\n' "$0" >&2
        exit 2
        ;;
esac
