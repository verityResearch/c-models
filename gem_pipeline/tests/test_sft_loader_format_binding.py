"""Raw SFT loading must not erase incompatible explicit format declarations."""
import io
import json
from pathlib import Path
import subprocess
import sys

import pytest

from main import ReasoningModelTrainer
from reasoning_envelope import encode_lossless_reasoning_response


@pytest.mark.parametrize("declared", ["think-json-v1", "unknown", None, False, 1, [], {}])
def test_sft_loader_rejects_unsupported_declared_format(declared):
    row = {"instruction": "Explain this inference.",
           "response": encode_lossless_reasoning_response("P implies Q; P, therefore Q.", "Q"),
           "reasoning_format": declared}
    stream = io.StringIO(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="reasoning_format"):
        ReasoningModelTrainer._load_jsonl_sft_rows(stream, source_label="declared corpus")
    assert not stream.closed


@pytest.mark.parametrize("declared,tag", [("think-v1", "think"), ("thought-legacy", "thought")])
def test_sft_loader_preserves_matching_declared_format(declared, tag):
    response = f"<{tag}>P implies Q; P, therefore Q.</{tag}>\nQ"
    row = {"instruction": "Explain this inference.", "response": response,
           "reasoning_format": declared}
    assert ReasoningModelTrainer._load_jsonl_sft_rows(io.StringIO(json.dumps(row))) == [
        (f"Explain this inference.\n{response}", "Explain this inference.", None)]
    row["response"] = response.replace(tag, "thought" if tag == "think" else "think")
    with pytest.raises(ValueError, match="reasoning_format"):
        ReasoningModelTrainer._load_jsonl_sft_rows(io.StringIO(json.dumps(row)))


def test_sft_loader_unmarked_plain_text_remains_supported():
    row = {"instruction": "Explain this inference.", "response": "Q follows."}
    assert ReasoningModelTrainer._load_jsonl_sft_rows(io.StringIO(json.dumps(row))) == [
        ("Explain this inference.\nQ follows.", "Explain this inference.", None)]


@pytest.mark.parametrize("mode", ["file", "package"])
def test_file_path_adapter_loads_without_gem_on_sys_path(tmp_path, mode):
    source = Path(__file__).resolve().parents[1] / "main.py"
    code = '''
import importlib.util, io, json, sys
from pathlib import Path
if sys.argv[2] == "package":
    sys.path.insert(0, str(Path(sys.argv[1]).parent.parent))
    import gem_pipeline.main as module
else:
    spec = importlib.util.spec_from_file_location("adapter_gem", sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
for declared in (None, "think-v1", "thought-legacy", "think-json-v1"):
    tag = "thought" if declared == "thought-legacy" else "think"
    row = {"instruction": "Explain this inference.",
           "response": f"<{tag}>P implies Q; P, therefore Q.</{tag}>Q"}
    if declared is not None:
        row["reasoning_format"] = declared
    try:
        rows = module.ReasoningModelTrainer._load_jsonl_sft_rows(io.StringIO(json.dumps(row)))
    except ValueError:
        assert declared == "think-json-v1"
    else:
        assert declared != "think-json-v1" and len(rows) == 1
'''
    result = subprocess.run([sys.executable, "-I", "-c", code, str(source), mode],
                            cwd=tmp_path, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


def test_nested_reasoning_import_failure_is_not_hidden(monkeypatch):
    import builtins
    original = builtins.__import__
    def broken_import(name, *args, **kwargs):
        if name == "reasoning_envelope":
            raise ModuleNotFoundError("missing codec dependency", name="codec_dependency")
        return original(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", broken_import)
    with pytest.raises(ModuleNotFoundError, match="missing codec dependency"):
        ReasoningModelTrainer._load_jsonl_sft_rows(io.StringIO(""))
