"""Provisional source-boundary fixtures, not standalone installation acceptance."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[2]
RUNTIME_SOURCES = (
    "gem_pipeline/active_prefix_contract.py",
    "gem_pipeline/authority_json.py",
    "gem_pipeline/checkpoint_metadata.py",
    "gem_pipeline/checkpoint_model_loader.py",
    "gem_pipeline/main.py",
    "gem_pipeline/milestone1_observation.py",
    "gem_pipeline/normalized_metric.py",
    "gem_pipeline/reasoning_envelope.py",
    "gem_pipeline/src_root_loader.py",
    "gem_pipeline/tokenizer.py",
    "scripts/serve_strict_c_model.py",
    "scripts/strict_c_holdout_guard.py",
    "strict_c_pipeline/src/__init__.py",
    "strict_c_pipeline/src/verification/__init__.py",
    "strict_c_pipeline/src/verification/engine.py",
    "strict_c_pipeline/src/verification/spec_markers.py",
)

CHILD = r'''
import json
import os
from pathlib import Path
import socket
import subprocess
import sys

parent, stage = (Path(value).resolve() for value in sys.argv[1:3])
mode = sys.argv[3]
dependency_prefix = Path(sys.prefix).resolve()
denied = []
blocked_commands = []

def boundary(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen"}:
        if event == "subprocess.Popen":
            blocked_commands.append(tuple(args[1]) if isinstance(args[1], (list, tuple)) else (args[1],))
        denied.append(event)
        raise PermissionError("source fixture denies " + event)
    if event in {"open", "os.listdir", "os.scandir", "os.chdir"}:
        path = args[0]
        if isinstance(path, (str, bytes, os.PathLike)):
            resolved = Path(os.fsdecode(path)).resolve()
            if resolved.is_relative_to(parent) and not resolved.is_relative_to(dependency_prefix):
                denied.append("parent-source")
                raise PermissionError("source fixture denies parent checkout access")

sys.addaudithook(boundary)
# Prove the diagnostic controls are live before observing runtime behavior.
controls = (
    lambda: (parent / "gem_pipeline/main.py").read_bytes(),
    lambda: socket.getaddrinfo("example.invalid", 443),
    lambda: subprocess.run([sys.executable, "-c", "pass"], check=True),
)
for control in controls:
    try:
        control()
    except PermissionError:
        pass
    else:
        raise AssertionError("source boundary control did not reject")
assert denied == ["parent-source", "socket.getaddrinfo", "subprocess.Popen"]
denied.clear()
blocked_commands.clear()

def assert_runtime_boundary():
    # ctypes may probe for libdl during imports; these commands remain denied.
    optional_discovery = {("/sbin/ldconfig", "-p"), ("ld", "-t", "-o", "/dev/null", "-ldl")}
    assert all(event == "subprocess.Popen" for event in denied), denied
    assert set(blocked_commands).issubset(optional_discovery), blocked_commands

sys.path[:0] = [str(stage / "gem_pipeline"), str(stage / "scripts")]
assert sys.flags.isolated and not os.environ.get("OPENAI_API_KEY")
assets = stage / "assets"
checkpoint, tokenizer_path = assets / "fixture.pt", assets / "tokenizer.json"

if mode == "prepare":
    import torch
    from main import TinyLanguageModel
    from tokenizer import ReasoningTokenizer
    from checkpoint_metadata import save_metadata_sidecar, sha256_file

    assets.mkdir()
    tokenizer = ReasoningTokenizer.train(iter(["int f(void){return 0;}"] * 40), vocab_size=512)
    tokenizer.save(str(tokenizer_path))
    architecture = dict(d_model=32, num_heads=4, n_layers=1, n_kv_heads=4,
                        seq_len=64, rope_theta=10000.0, d_ff=128, use_mla=False,
                        use_moe=False, num_experts=0, moe_top_k=2, moe_aux_coef=0.01)
    torch.manual_seed(11)
    model = TinyLanguageModel(tokenizer.vocab_size, **architecture)
    torch.save(model.state_dict(), checkpoint)
    save_metadata_sidecar(checkpoint, {**architecture, "tokenizer_sha256": sha256_file(tokenizer_path)})
    assert_runtime_boundary()
    print(json.dumps({"prepared": True}))
else:
    import serve_strict_c_model as server
    args = server.build_parser().parse_args([
        "--checkpoint", str(checkpoint), "--tokenizer", str(tokenizer_path),
        "--cpu", "--max-new-tokens", "2",
    ])
    model = server.ModelServer(args)
    assert Path(server.REPO_ROOT) == stage
    assert model.verifier is not None and model.verifier.container_mode is True
    generated = model.generate("int f(void)", max_new_tokens=1)
    assert isinstance(generated["code"], str)
    verdict = model.verify("int f(void){return 0;}", "int main(void){return 0;}")
    assert verdict["success"] is False and verdict["execution_attempted"] is False
    assert verdict["errors"]
    assert_runtime_boundary()
    assert "evaluate_model" not in sys.modules
    source_paths = sorted({str(Path(module.__file__).resolve().relative_to(stage))
                           for module in list(sys.modules.values())
                           if getattr(module, "__file__", None)
                           and Path(module.__file__).is_absolute()
                           and Path(module.__file__).is_file()
                           and Path(module.__file__).resolve().is_relative_to(stage)})
    print(json.dumps({"generated": True, "oracle_refused": True, "sources": source_paths}))
'''


def _run_child(stage: Path, mode: str) -> subprocess.CompletedProcess[str]:
    environment = {
        "PATH": "",
        "HOME": str(stage / "home"),
        "TMPDIR": str(stage / "tmp"),
        "C_MODELS_DEVICE": "cpu",
        "STRICT_C_SANDBOX": "off",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "LC_ALL": "C.UTF-8",
    }
    return subprocess.run(
        [sys.executable, "-I", "-B", "-W", "error", "-c", CHILD, str(REPO), str(stage), mode],
        cwd=stage.parent, env=environment, capture_output=True, text=True, timeout=60,
    )


@pytest.fixture
def staged_runtime(tmp_path: Path) -> Path:
    stage = tmp_path / "runtime"
    for relative in RUNTIME_SOURCES:
        source = REPO / relative
        assert source.is_file() and not source.is_symlink()
        target = stage / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    (stage / "home").mkdir()
    (stage / "tmp").mkdir()
    result = _run_child(stage, "prepare")
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["prepared"] is True
    return stage


def test_standalone_source_runtime_generates_and_refuses_missing_sandbox(staged_runtime):
    result = _run_child(staged_runtime, "run")
    assert result.returncode == 0, result.stdout + result.stderr
    observed = json.loads(result.stdout)
    assert observed["generated"] and observed["oracle_refused"]
    assert set(observed["sources"]).issubset(RUNTIME_SOURCES)
    assert "strict_c_pipeline/src/verification/engine.py" in observed["sources"]


@pytest.mark.parametrize("missing", [
    "scripts/strict_c_holdout_guard.py", "assets/fixture.pt", "assets/tokenizer.json",
])
def test_standalone_source_runtime_rejects_missing_inputs(staged_runtime, missing):
    (staged_runtime / missing).unlink()
    result = _run_child(staged_runtime, "run")
    assert result.returncode != 0
    assert Path(missing).stem in result.stdout + result.stderr
    assert '"generated": true' not in result.stdout


def test_standalone_source_runtime_rejects_corrupt_tokenizer(staged_runtime):
    (staged_runtime / "assets/tokenizer.json").write_bytes(b"not a tokenizer")
    result = _run_child(staged_runtime, "run")
    assert result.returncode != 0
    assert "tokenizer" in result.stdout + result.stderr
    assert '"generated": true' not in result.stdout
