"""Synthetic startup controls, not a complete native/runtime seal."""

import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
import base64


@pytest.mark.parametrize("hook_name", ["sitecustomize", "json"])
def test_isolated_no_site_blocks_observable_startup_injection(tmp_path: Path, hook_name: str):
    marker = tmp_path / "site-hook-ran"
    hook = tmp_path / (hook_name + ".py")
    hook.write_text(
        "from pathlib import Path\nPath(" + repr(str(marker)) + ").write_text('ran')\n",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment.pop("PYTHONHOME", None)
    environment["PYTHONPATH"] = str(tmp_path)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    control = subprocess.run(
        [sys.executable, "-c", "import json"], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=15, check=True,
    )
    assert control.returncode == 0
    assert marker.read_text() == "ran"
    marker.unlink()
    environment["PYTHONHOME"] = str(tmp_path / "invalid-python-home")
    probe = (
        "import sys,json; print(json.dumps(dict(isolated=sys.flags.isolated,"
        "ignore_environment=sys.flags.ignore_environment,no_site=sys.flags.no_site,"
        "dont_write_bytecode=sys.flags.dont_write_bytecode,"
        "path=sys.path)))"
    )
    isolated = subprocess.run(
        [sys.executable, "-I", "-B", "-S", "-c", probe], cwd=tmp_path, env=environment,
        capture_output=True, text=True, timeout=15, check=True,
    )
    value = json.loads(isolated.stdout)
    assert not marker.exists()
    assert value["isolated"] == value["ignore_environment"] == value["no_site"] == 1
    assert value["dont_write_bytecode"] == 1
    assert "" not in value["path"]
    assert str(tmp_path) not in value["path"]
    assert all("site-packages" not in path for path in value["path"])


def test_cold_synthetic_replay_adds_no_modules_after_initialization():
    import cryptography
    assert int(cryptography.__version__.split(".", 1)[0]) >= 43, (
        "Cold replay requires the repository dependency floor cryptography>=43; "
        f"found {cryptography.__version__}. Run with the repository .venv and "
        "declared requirements. Do not warm up replay before the audit hook."
    )
    from test_english_judge_conversion_review_v2_synthetic_chain import _fixture
    packet = _fixture()
    encoded = {name: [base64.b64encode(item).decode() for item in value]
               if name == "findings_bytes" else base64.b64encode(value).decode()
               for name, value in packet.items()}
    # This child uses the existing venv, not a sealed dependency installation.
    # The explicit source-path setup models initialization only; it is not
    # claimed to be the approved Git-bound bootstrap.
    script = """
import sys,json,base64,ctypes
sys.path.insert(0, sys.argv[1])
from english_judge_conversion_review_v2_synthetic_chain import replay_synthetic_acceptance
encoded=json.load(sys.stdin)
packet={name: tuple(base64.b64decode(item) for item in value)
        if name == 'findings_bytes' else base64.b64decode(value)
        for name,value in encoded.items()}
precompiled=compile('pass','<synthetic-control>','exec')
before=set(sys.modules)
def deny_late_code(event,args):
 if event in ('import','compile','exec','ctypes.dlopen'):
  raise RuntimeError('late-code-event:'+event)
sys.addaudithook(deny_late_code)
receipt=replay_synthetic_acceptance(**packet)
added=sorted(set(sys.modules)-before)
blocked=[]
controls=(('import',lambda: __import__('cmodels_synthetic_unloaded_sentinel')),
 ('compile',lambda: compile('pass','<late-control>','exec')),
 ('exec',lambda: exec(precompiled)),('ctypes.dlopen',lambda: ctypes.CDLL(None)))
for event,action in controls:
 try:
  action()
 except RuntimeError as error:
  if str(error)=='late-code-event:'+event:
   blocked.append(event)
print(json.dumps(dict(added=added,transition=receipt['transition'],blocked=blocked)))
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(Path(__file__).resolve().parents[1])],
        input=json.dumps(encoded), capture_output=True, text=True, timeout=15, check=True,
    )
    observation = json.loads(result.stdout)
    assert observation["transition"] == "append"
    assert observation["added"] == []
    assert observation["blocked"] == ["import", "compile", "exec", "ctypes.dlopen"]
