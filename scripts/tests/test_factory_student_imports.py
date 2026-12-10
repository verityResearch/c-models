"""Clean-process contracts for factory adapters loading GEM dependencies."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    ("component", "namespace"),
    (
        ("strict_c_pipeline", "_strict_student_gem_pipeline"),
        ("english_meaning_pipeline", "_english_student_gem_pipeline"),
    ),
)
def test_factory_student_adapter_uses_isolated_local_gem_package(
    component: str,
    namespace: str,
):
    component_root = REPO / component
    gem_root = REPO / "gem_pipeline"
    script = f"""
from pathlib import Path
import sys

from src.generation import student_interface
import src

expected_gem = Path({str(gem_root)!r}).resolve()
expected_src = Path({str(component_root / 'src')!r}).resolve()
expected_namespace = {namespace!r}
modules = {{
    "main": student_interface._gem_main,
    "tokenizer": student_interface._gem_tok,
    "reasoning_envelope": student_interface._gem_reasoning,
    "checkpoint_metadata": student_interface._gem_checkpoint_metadata,
}}
assert student_interface._GEM_PACKAGE_NAMESPACE == expected_namespace
for name, module in modules.items():
    assert module.__name__ == f"{{expected_namespace}}.{{name}}"
    assert module.__package__ == expected_namespace
    assert Path(module.__file__).resolve() == expected_gem / f"{{name}}.py"
assert (
    student_interface._gem_checkpoint_metadata._tiny_language_model_type()
    is student_interface._gem_main.TinyLanguageModel
)
assert (
    student_interface._gem_checkpoint_metadata._reasoning_tokenizer_type()
    is student_interface._gem_tok.ReasoningTokenizer
)
assert "main" not in sys.modules
assert "reasoning_envelope" not in sys.modules
assert "milestone1_observation" not in sys.modules
assert tuple(Path(path).resolve() for path in src.__path__) == (expected_src,)
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(component_root)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=component_root,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
