"""Offline result-contract checks: never compile or execute candidate C."""
from unittest.mock import Mock, patch

import pytest

from src.verification import reward as module


def invoke(reward, path):
    if path == "strict":
        return reward.calculate_reward("", "fixture")
    if path == "shaped":
        return reward.calculate_shaped_reward("", "fixture")
    if path == "correctness":
        return reward.correctness_shaped_reward("", "fixture")
    if path == "floor":
        return reward.correctness_reward_corroborated("", [])
    return reward.correctness_reward_corroborated_checked("", [("fixture", True)])


@pytest.mark.parametrize("path", ["strict", "shaped", "correctness", "floor", "checked"])
@pytest.mark.parametrize("result", [
    None, {}, {"success": "false"}, {"success": 1},
    {"success": False, "layers": {"compilation": "false"}},
    {"success": False, "layers": []},
])
def test_malformed_result_never_becomes_numeric_reward(path, result):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = result
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])) as f6:
        with pytest.raises(RuntimeError, match="malformed verifier result"):
            invoke(module.VerificationReward(verifier), path)
        f6.assert_not_called()


@pytest.mark.parametrize("path,expected", [
    ("strict", 3.0), ("shaped", 3.0), ("correctness", 3.0), ("checked", 3.0),
    ("floor", 1.0),
])
def test_valid_result_preserves_reward_tiers(path, expected):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = {
        "success": True,
        "layers": {"static_analysis": True, "compilation": True, "execution": True},
    }
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])):
        assert invoke(module.VerificationReward(verifier), path) == expected


@pytest.mark.parametrize("path", ["correctness", "checked"])
def test_secondary_library_result_is_also_validated(path):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.side_effect = [
        {"success": False, "layers": {"compilation": False}},
        {"success": False, "layers": {"compilation": "false"}},
    ]
    with pytest.raises(RuntimeError, match="malformed verifier result"):
        invoke(module.VerificationReward(verifier), path)
    assert verifier.verify_c_code.call_count == 2


@pytest.mark.parametrize("path", ["correctness", "checked"])
@pytest.mark.parametrize("verdict", ["timeout", "unknown", "", False, True, {}, []])
def test_unknown_forced_edge_verdict_cannot_earn_reward(path, verdict):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = {
        "success": True,
        "layers": {"static_analysis": True, "compilation": True, "execution": True},
    }
    with patch.object(module, "_forced_edge_overflow_check", return_value=(verdict, [])):
        with pytest.raises(RuntimeError, match="malformed forced-edge verdict"):
            invoke(module.VerificationReward(verifier), path)


@pytest.mark.parametrize("path", ["strict", "shaped", "correctness", "floor", "checked"])
@pytest.mark.parametrize("layer", ["static_analysis", "compilation"])
@pytest.mark.parametrize("value", [False, None])
def test_success_cannot_override_required_layer_failure(path, layer, value):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = {"success": True, "layers": {layer: value}}
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])):
        with pytest.raises(RuntimeError, match="malformed verifier result"):
            invoke(module.VerificationReward(verifier), path)


@pytest.mark.parametrize("value", [False, None])
def test_compile_only_reward_does_not_require_execution(value):
    verifier = Mock()
    verifier.verify_c_code.return_value = {
        "success": True,
        "layers": {"static_analysis": True, "compilation": True, "execution": value},
    }
    assert module.VerificationReward(verifier).calculate_shaped_reward("", "") == 2.0


@pytest.mark.parametrize("path", ["strict", "shaped", "correctness", "checked"])
@pytest.mark.parametrize("value", [False, None])
def test_executable_reward_requires_reported_execution_pass(path, value):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = {"success": True, "layers": {"execution": value}}
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])):
        with pytest.raises(RuntimeError, match="malformed verifier result"):
            invoke(module.VerificationReward(verifier), path)


@pytest.mark.parametrize("path", ["strict", "shaped", "correctness", "floor", "checked"])
@pytest.mark.parametrize("missing", ["static_analysis", "compilation", "all"])
def test_success_requires_complete_mandatory_layers(path, missing):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    layers = {"static_analysis": True, "compilation": True, "execution": True}
    if missing == "all":
        layers.clear()
    else:
        del layers[missing]
    verifier.verify_c_code.return_value = {"success": True, "layers": layers}
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])):
        with pytest.raises(RuntimeError, match="malformed verifier result"):
            invoke(module.VerificationReward(verifier), path)


@pytest.mark.parametrize("path", ["strict", "shaped", "correctness", "checked"])
def test_executable_success_requires_execution_key(path):
    verifier = Mock(container_mode=True, require_distinct_outputs=True)
    verifier.verify_c_code.return_value = {
        "success": True, "layers": {"static_analysis": True, "compilation": True},
    }
    with patch.object(module, "_forced_edge_overflow_check", return_value=("clear", [])):
        with pytest.raises(RuntimeError, match="malformed verifier result"):
            invoke(module.VerificationReward(verifier), path)
