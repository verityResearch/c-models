from pathlib import Path
import subprocess


REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "gem_pipeline" / "quantize_serve.sh"


def test_quantize_serve_defaults_to_root_venv_then_python3():
    source = SCRIPT.read_text(encoding="utf-8")

    assert '$REPO/.venv/bin/python' in source
    assert "command -v python3" in source
    assert "strict_c_pipeline/.venv/bin/python" not in source


def test_quantize_serve_defaults_llama_tools_to_current_home():
    source = SCRIPT.read_text(encoding="utf-8")

    assert '${HOME:-/home/user}/llama.cpp/build-local/bin' in source
    assert '/home/user/llama.cpp/build-local/bin' not in source
    assert 'llama-quantize not executable' in source


def test_quantize_serve_without_iq2_outputs_exits_successfully(tmp_path):
    fake_python = tmp_path / "python"
    fake_python.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
printf '%s\n' "$@" > "$FAKE_PY_ARGS"
out=""
while [ "$#" -gt 0 ]; do
    if [ "$1" = "--out" ]; then
        out="$2"
        shift 2
    else
        shift
    fi
done
mkdir -p "$(dirname "$out")"
printf 'fake-gguf' > "$out"
""",
        encoding="utf-8",
    )
    fake_python.chmod(0o755)

    fake_llama = tmp_path / "llama-bin"
    fake_llama.mkdir()
    fake_quantize = fake_llama / "llama-quantize"
    fake_quantize.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
in="$1"
out="$2"
fmt="$3"
test -f "$in"
printf '%s\\n' "$fmt" > "$out"
""",
        encoding="utf-8",
    )
    fake_quantize.chmod(0o755)

    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_text("fake-checkpoint", encoding="utf-8")
    out_dir = tmp_path / "out"
    fake_python_args = tmp_path / "fake-python-args.txt"

    run = subprocess.run(
        [str(SCRIPT), str(checkpoint), str(out_dir), "2"],
        cwd=REPO,
        env={
            "PATH": "/usr/bin:/bin",
            "PY": str(fake_python),
            "FAKE_PY_ARGS": str(fake_python_args),
            "LLAMA_BIN": str(fake_llama),
        },
        capture_output=True,
        text=True,
    )

    assert run.returncode == 0, run.stdout + run.stderr
    assert (out_dir / "model-mxfp4.gguf").read_text(encoding="utf-8") == "MXFP4_MOE\n"
    assert (out_dir / "model-q8_0.gguf").read_text(encoding="utf-8") == "Q8_0\n"
    assert not (out_dir / "model-iq2s.gguf").exists()
    export_args = fake_python_args.read_text(encoding="utf-8").splitlines()
    target_pos = export_args.index("--target")
    assert export_args[target_pos + 1] == "llama.cpp"
