import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
HOOK = REPO / "scripts" / "hooks" / "protect_paths.py"


def run_hook(file_path, env_extra=None):
    payload = json.dumps({"tool_name": "Edit", "tool_input": {"file_path": file_path}})
    env = {"PATH": "/usr/bin:/bin"}
    if env_extra:
        env.update(env_extra)
    return subprocess.run(
        [sys.executable, str(HOOK)], input=payload, text=True,
        capture_output=True, cwd=REPO, env=env)


def test_blocks_monuments():
    r = run_hook(str(REPO / "docs/project/monuments/TENETS.md"))
    assert r.returncode == 2
    assert "protected" in r.stderr.lower()


def test_blocks_doxastele():
    r = run_hook(str(REPO / "docs/project/DOXASTELE.json"))
    assert r.returncode == 2


def test_blocks_archive():
    r = run_hook(str(REPO / "archive/reports-stash/anything.json"))
    assert r.returncode == 2


def test_blocks_protected_path_when_hook_runs_from_subdir():
    payload = json.dumps({
        "tool_name": "Edit",
        "tool_input": {
            "file_path": str(REPO / "docs/project/monuments/TENETS.md"),
        },
    })
    r = subprocess.run(
        [sys.executable, str(HOOK)],
        input=payload,
        text=True,
        capture_output=True,
        cwd=REPO / "docs",
        env={"PATH": "/usr/bin:/bin"},
    )
    assert r.returncode == 2
    assert "protected" in r.stderr.lower()


def test_allows_normal_paths():
    r = run_hook(str(REPO / "docs/project/product.md"))
    assert r.returncode == 0


def test_env_override_allows():
    r = run_hook(str(REPO / "docs/project/DOXASTELE.json"),
                 env_extra={"CMODELS_ALLOW_PROTECTED": "1"})
    assert r.returncode == 0


def test_garbage_input_allows():
    r = subprocess.run([sys.executable, str(HOOK)], input="not json", text=True,
                       capture_output=True, cwd=REPO, env={"PATH": "/usr/bin:/bin"})
    assert r.returncode == 0  # fail-open: a broken hook must not brick editing
