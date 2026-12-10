"""Missing verifier dependencies are infrastructure failures, not clean audits."""
import builtins
import importlib
from types import SimpleNamespace

import pytest

from src.verification.engine import _forced_edge_overflow_check


@pytest.mark.parametrize("missing", [
    "src.verification.forced_edge_audit", "forced_edge_audit", "overflow_taxonomy",
])
def test_missing_forced_edge_module_never_clears(monkeypatch, missing):
    original = builtins.__import__

    def fail_import(name, *args, **kwargs):
        if name == "src.verification.forced_edge_audit":
            raise ModuleNotFoundError(f"No module named {missing}", name=missing)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_import)
    verdict, findings = _forced_edge_overflow_check("", "")
    assert verdict == "infrastructure_error"
    assert findings[0]["boundary_key"] == "forced_edge_infrastructure_error"
    assert missing in findings[0]["ub_kind"]


def test_missing_sanitizer_evasion_helper_never_clears(monkeypatch):
    module = importlib.import_module("src.verification.forced_edge_audit")
    calls = []

    def fake_audit(*args, **kwargs):
        calls.append((args, kwargs))
        return []

    monkeypatch.setattr(module, "forced_edge_audit", fake_audit)
    monkeypatch.delattr(module, "_has_sanitizer_evasion")
    verdict, findings = _forced_edge_overflow_check("", "")
    assert verdict == "infrastructure_error"
    assert findings[0]["boundary_key"] == "forced_edge_infrastructure_error"
    assert "_has_sanitizer_evasion" in findings[0]["ub_kind"]
    assert calls == []


def test_trusted_fixture_exemption_does_not_require_evasion_helper(monkeypatch):
    module = importlib.import_module("src.verification.forced_edge_audit")
    engine = importlib.import_module("src.verification.engine")
    monkeypatch.delattr(module, "_has_sanitizer_evasion")
    monkeypatch.setattr(module, "forced_edge_audit", lambda *args, **kwargs: [])
    monkeypatch.setattr(engine, "_compiler_preprocessed_code", lambda *args: "")
    verdict, findings = engine._forced_edge_overflow_check(
        "", "", verifier=SimpleNamespace(container_mode=False))
    assert (verdict, findings) == ("clear", [])
