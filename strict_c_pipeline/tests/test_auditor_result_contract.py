"""Offline verifier fixtures must not let malformed evidence inflate audit scores."""
from unittest.mock import Mock

import pytest

from src.audit.auditor import ModelAuditor


@pytest.mark.parametrize("result", [
    None, [], {}, {"success": "false"}, {"success": 1},
    {"success": True},
    {"success": True, "errors": [], "layers": {"static_analysis": True, "compilation": True, "execution": False}},
    {"success": True, "errors": [], "failure_kind": "infrastructure_error",
     "layers": {"static_analysis": True, "compilation": True, "execution": True}},
    {"success": False, "errors": [None]},
])
def test_auditor_rejects_malformed_verifier_evidence(result):
    model = Mock()
    model.generate.return_value = "int f(void){return 1;}"
    verifier = Mock()
    verifier.verify_c_code.return_value = result
    audit = ModelAuditor(model, verifier, verification_workers=1).run_audit([
        {"instruction": "Return one.", "testbench": "trusted inert fixture"}])
    assert audit["success_count"] == 0
    assert audit["accuracy"] == 0
    detail = audit["details"][0]
    assert detail["success"] is False
    assert detail["verification"]["failure_kind"] == "infrastructure_error"
    assert "Oracle result contract" in " ".join(detail["verification"]["errors"])


@pytest.mark.parametrize("passed", [False, True])
def test_auditor_preserves_valid_verifier_evidence(passed):
    result = {"success": passed, "errors": [] if passed else ["fixture rejection"],
              "layers": {"static_analysis": True, "compilation": True, "execution": passed}}
    model = Mock()
    model.generate.return_value = "int f(void){return 1;}"
    verifier = Mock()
    verifier.verify_c_code.return_value = result
    audit = ModelAuditor(model, verifier, verification_workers=1).run_audit([
        {"instruction": "Return one.", "testbench": "trusted inert fixture"}])
    assert audit["success_count"] == int(passed)
    assert audit["details"][0]["verification"] is result
