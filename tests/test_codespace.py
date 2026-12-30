from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_launcher():
    path = REPO_ROOT / "scripts" / "windows" / "opencore_launcher.py"
    spec = importlib.util.spec_from_file_location("opencore_launcher", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_devcontainer_json_is_valid_and_wires_codespace_agent():
    cfg = json.loads((REPO_ROOT / ".devcontainer" / "devcontainer.json").read_text(encoding="utf-8"))
    assert "postCreateCommand" in cfg
    assert "postStartCommand" in cfg
    assert "scripts/codespace-agent.sh start-if-enabled" in cfg["postStartCommand"]
    assert "scripts/install-omniroute.sh" in cfg["postCreateCommand"]
    assert 20128 in cfg.get("forwardPorts", [])
    assert "ghcr.io/devcontainers/features/node:1" in cfg["features"]
    assert "ghcr.io/devcontainers/features/github-cli:1" in cfg["features"]
    assert "ghcr.io/devcontainers/features/sshd:1" in cfg["features"]


def test_omniroute_provider_and_profile_are_configured():
    oc = json.loads((REPO_ROOT / "opencode.json").read_text(encoding="utf-8"))
    assert "omniroute" in oc["providers"]
    assert oc["providers"]["omniroute"]["settings"]["baseURL"] == "{env:OMNIROUTE_BASE_URL}"
    assert "default" in oc["providers"]["omniroute"]["models"]
    agent_cfg = yaml.safe_load((REPO_ROOT / "config" / "agent.yaml").read_text(encoding="utf-8"))
    assert "omniroute" in agent_cfg["models"]["profiles"]
    assert agent_cfg["models"]["profiles"]["omniroute"]["model"] == "omniroute/default"
    script = REPO_ROOT / "scripts" / "install-omniroute.sh"
    assert b"\r\n" not in script.read_bytes()
    bash = shutil.which("bash")
    if bash is not None:
        res = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr


def test_codespace_agent_script_uses_lf_and_valid_bash_syntax():
    script = REPO_ROOT / "scripts" / "codespace-agent.sh"
    raw = script.read_bytes()
    assert b"\r\n" not in raw, "codespace-agent.sh must use LF line endings"
    bash = shutil.which("bash")
    if bash is None:
        return
    res = subprocess.run([bash, "-n", str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_continuous_supervisor_skips_dispatch_in_codespace_mode():
    wf = yaml.safe_load(
        (REPO_ROOT / ".github" / "workflows" / "continuous-supervisor.yml").read_text(encoding="utf-8")
    )
    step = wf["jobs"]["handoff"]["steps"][-1]
    assert step["env"]["OPENCORE_RUNNER_MODE"] == "${{ vars.OPENCORE_RUNNER_MODE }}"
    assert 'OPENCORE_RUNNER_MODE:-actions' in step["run"]
    assert '"codespace"' in step["run"]


def test_launcher_select_codespace_prefers_available_matching_repo():
    launcher = _load_launcher()
    items = [
        {"name": "other", "state": "Available", "repository": {"full_name": "someone/else"}},
        {"name": "stopped-one", "state": "Shutdown", "repository": {"full_name": "mahithpaulin/opencore"}},
        {"name": "live-one", "state": "Available", "repository": {"full_name": "mahithpaulin/opencore"}},
    ]
    picked = launcher.select_codespace(items, "mahithpaulin/opencore")
    assert picked is not None
    assert picked["name"] == "live-one"
    assert launcher.select_codespace(items, "mahithpaulin/missing") is None


def test_launcher_read_local_colab_key_ignores_env_placeholders(tmp_path):
    launcher = _load_launcher()
    cfg_path = tmp_path / "opencode.json"
    cfg_path.write_text(
        json.dumps(
            {
                "providers": {
                    "qwen4-colab": {"settings": {"apiKey": "{env:OPENCORE_COLAB_API_KEY}"}},
                    "qwen4": {"settings": {"apiKey": "sk-qwen4-test123456"}},
                }
            }
        ),
        encoding="utf-8",
    )
    assert launcher.read_local_colab_key(cfg_path) == "sk-qwen4-test123456"
    assert "<redacted>" in launcher.redact("key=sk-qwen4-test123456")
