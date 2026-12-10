"""Malformed oracle output must stop admission before further probes."""
from unittest.mock import Mock, patch

import pytest

from src.verification.engine import admit_c_quad
from src.verification import engine


@pytest.mark.parametrize("result", [
    None, [], "passed", {}, {"success": "false"}, {"success": "true"},
    {"success": 1}, {"success": 0}, {"success": None},
])
def test_malformed_oracle_result_is_infrastructure_failure(result):
    verifier = Mock()
    verifier.verify_c_code.return_value = result
    answer = admit_c_quad(verifier, {"code": "", "testbench": ""})
    assert answer["admitted"] is False
    assert answer["verification"]["success"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None
    assert answer["reasoning"] is None
    assert answer["discrimination"] is None
    verifier.verify_testbench_discriminates.assert_not_called()
    verifier.verify_testbench_discriminates_trap.assert_not_called()


def test_boolean_rejection_preserves_oracle_evidence():
    result = {"success": False, "failure_kind": "compilation", "errors": ["fixture"]}
    verifier = Mock()
    verifier.verify_c_code.return_value = result
    answer = admit_c_quad(verifier, {"code": "", "testbench": ""})
    assert answer["admitted"] is False
    assert answer["verification"] is result


@pytest.mark.parametrize("passed", [False, True])
@pytest.mark.parametrize("field,value", [
    ("errors", None), ("errors", "unavailable"), ("errors", [None]),
    ("failure_kind", False), ("failure_kind", 1), ("failure_kind", []),
])
def test_malformed_oracle_diagnostics_are_infrastructure(passed, field, value):
    result = {"success": passed, "errors": [],
              "layers": {"static_analysis": True, "compilation": True, "execution": passed},
              field: value}
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None


@pytest.mark.parametrize("kind", ["infrastructure_error", "compilation", ""])
def test_success_cannot_carry_a_failure_kind(kind):
    result = {"success": True, "errors": [], "failure_kind": kind,
              "layers": {"static_analysis": True, "compilation": True, "execution": True}}
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"


@pytest.mark.parametrize("extra", [
    {"errors": ["execution failed"]},
    {"errors": [""]},
    {"layers": {"static_analysis": True, "compilation": True, "execution": True, "fuzzing": False}},
])
def test_success_cannot_contradict_diagnostics_or_evaluated_layers(extra):
    result = {"success": True, "errors": [],
              "layers": {"static_analysis": True, "compilation": True, "execution": True}, **extra}
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None


def test_compile_only_contract_preserves_unused_execution_layer():
    result = {"success": True, "errors": [], "failure_kind": None,
              "layers": {"static_analysis": True, "compilation": True,
                         "execution": False, "fuzzing": None}}
    assert engine._oracle_result_contract_error(result, link=False) is None
    assert engine._oracle_result_contract_error(result, link=True) is not None


@pytest.mark.parametrize("verdict", ["timeout", "unknown", "", False, True, {}, []])
def test_unknown_f6_verdict_cannot_admit(verdict):
    answer = _admit_with_f6(verdict)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "forced_edge_infrastructure_error"


@pytest.mark.parametrize("verdict", [None, "clear"])
def test_existing_clean_f6_forms_preserve_admission(verdict):
    assert _admit_with_f6(verdict)["admitted"] is True


_DEFAULT_PROBE = object()


def _admit_with_f6(verdict, *, oracle_result=None, disc=_DEFAULT_PROBE, trap=_DEFAULT_PROBE):
    verifier = Mock(require_distinct_outputs=False)
    verifier.verify_c_code.return_value = oracle_result if oracle_result is not None else {
        "success": True,
        "errors": [],
        "layers": {"static_analysis": True, "compilation": True, "execution": True},
    }
    probe = {"conclusive": True, "discriminates": True, "errors": []}
    verifier.verify_testbench_discriminates.return_value = probe if disc is _DEFAULT_PROBE else disc
    verifier.verify_testbench_discriminates_trap.return_value = probe if trap is _DEFAULT_PROBE else trap
    with patch.object(engine, "verify_testbench_adequacy", return_value={"passed": True}), \
            patch.object(engine, "verify_reasoning", return_value={"passed": True}), \
            patch.object(engine, "_forced_edge_overflow_check", return_value=(verdict, [])), \
            patch.object(engine, "_apply_thought_trace_gate", side_effect=lambda q, c, t, r: r), \
            patch.object(engine, "_apply_test_evolution_gate", side_effect=lambda q, c, t, r, v: r):
        return admit_c_quad(verifier, {"code": "", "testbench": ""})


@pytest.mark.parametrize("layer", ["static_analysis", "compilation", "execution"])
@pytest.mark.parametrize("value", [False, None, 0, 1, "false", "true"])
def test_success_cannot_override_failed_or_malformed_layer(layer, value):
    layers = {"static_analysis": True, "compilation": True, "execution": True}
    layers[layer] = value
    result = {"success": True, "errors": [], "layers": layers}
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None
    assert answer["discrimination"] is None
    assert answer["reasoning"] is None
    assert result["success"] is True


@pytest.mark.parametrize("missing", ["static_analysis", "compilation", "execution", "all"])
def test_success_requires_every_oracle_layer(missing):
    layers = {"static_analysis": True, "compilation": True, "execution": True}
    result = {"success": True, "errors": [], "layers": layers}
    if missing == "all":
        del result["layers"]
    else:
        del layers[missing]
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None


@pytest.mark.parametrize("success", [False, True])
@pytest.mark.parametrize("layers", [None, [], "passed", {"execution": "false"}])
def test_malformed_layer_container_is_not_candidate_failure(success, layers):
    answer = _admit_with_f6(
        "clear", oracle_result={"success": success, "layers": layers, "errors": []})
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["adequacy"] is None


def test_valid_success_with_unused_fuzz_layer_preserves_admission():
    result = {
        "success": True, "errors": [],
        "layers": {"static_analysis": True, "compilation": True,
                   "execution": True, "fuzzing": None},
    }
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is True
    assert answer["verification"] is result


@pytest.mark.parametrize("layers", [{}, {"compilation": False}, {
    "static_analysis": True, "compilation": True, "execution": False, "fuzzing": None,
}])
def test_valid_partial_rejection_preserves_evidence(layers):
    result = {"success": False, "failure_kind": "testbench_rejection",
              "layers": layers, "errors": ["fixture"]}
    answer = _admit_with_f6("clear", oracle_result=result)
    assert answer["admitted"] is False
    assert answer["verification"] is result
    assert answer["adequacy"] is None


@pytest.mark.parametrize("stage", ["disc", "trap"])
@pytest.mark.parametrize("probe", [
    None, [], "passed", {},
    {"conclusive": "false", "discriminates": False, "errors": []},
    {"conclusive": True, "discriminates": "false", "errors": []},
    {"conclusive": 0, "discriminates": True, "errors": []},
    {"conclusive": True, "discriminates": 1, "errors": []},
    {"conclusive": True, "discriminates": True},
    {"conclusive": True, "discriminates": True, "errors": None},
    {"conclusive": True, "discriminates": True, "errors": "broken"},
    {"conclusive": True, "discriminates": True, "errors": [None]},
    {"conclusive": True, "discriminates": True, "errors": [], "failure_kind": []},
    {"conclusive": True, "discriminates": True, "errors": [], "unprobeable_target": "false"},
])
def test_malformed_probe_is_infrastructure_not_admission_or_candidate_defect(stage, probe):
    answer = _admit_with_f6("clear", **{stage: probe})
    assert answer["admitted"] is False
    assert answer["verification"]["failure_kind"] == "infrastructure_error"
    assert answer["reasoning"] is None
    assert "Probe result contract" in " ".join(answer["verification"]["errors"])


@pytest.mark.parametrize("stage", ["disc", "trap"])
@pytest.mark.parametrize("conclusive,discriminates,admitted", [
    (True, True, True), (True, False, False),
    (False, True, True), (False, False, True),
])
def test_valid_probe_boolean_controls(stage, conclusive, discriminates, admitted):
    probe = {"conclusive": conclusive, "discriminates": discriminates, "errors": []}
    answer = _admit_with_f6("clear", **{stage: probe})
    assert answer["admitted"] is admitted
    if not admitted:
        assert answer["verification"]["failure_kind"] == "testbench_inadequate"
