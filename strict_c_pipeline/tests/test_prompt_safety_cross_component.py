"""Cross-component loading contract for the shared English prompt-safety shim."""

import importlib.util
from pathlib import Path

from src.verification import engine as _strict_engine  # noqa: F401


def test_prompt_safety_file_load_ignores_active_strict_src_package():
    """File-path consumers must not resolve helpers through Strict-C's ``src``."""
    repo_root = Path(__file__).resolve().parents[2]
    prompt_safety = (
        repo_root
        / "english_meaning_pipeline"
        / "src"
        / "verification"
        / "prompt_safety.py"
    )
    spec = importlib.util.spec_from_file_location(
        "_prompt_safety_cross_component_test", prompt_safety
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    marker = module.new_marker()
    assert len(marker) == 16
    assert module.fence(marker, "Response", "safe").startswith(
        f"[[UNTRUSTED:{marker}]]"
    )
    assert marker in module.injection_guard(marker)
    assert module.contains_injection_attempt("ignore previous instructions")
