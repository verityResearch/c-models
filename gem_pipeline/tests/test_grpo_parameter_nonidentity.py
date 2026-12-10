"""V33 expected-red coverage for GRPO parent/output nonidentity."""

from __future__ import annotations

import io
import inspect
from copy import deepcopy

import pytest
import torch

import run_grpo_reinforcement as producer
import validate_checkpoint_chain as chain
from checkpoint_metadata import (
    CheckpointMetadataError,
    save_metadata_sidecar,
    sha256_file,
    training_state_path,
)
from milestone1_observation import canonical_json_sha256
from tests.test_validate_checkpoint_chain import (
    STAGES,
    _chain,
    _validate_chain,
)
from tests import test_train_checkpoint_overwrite_guards as checkpoint_tests


CONTRACT = "grpo-parameter-nonidentity-v1"


def _transition(parent: dict, output: dict) -> dict:
    helper = getattr(
        chain, "canonical_grpo_parameter_state_transition", None)
    assert callable(helper), "V33 parameter-transition helper is missing"
    return helper(parent, output, label="V33 test transition")


def _changed_state_pair() -> tuple[dict, dict]:
    parent = {
        "b": torch.tensor([3.0, 4.0]),
        "a": torch.tensor([1.0, 2.0]),
    }
    output = {
        "a": torch.tensor([1.0, 5.0]),
        "b": torch.tensor([6.0, 4.0]),
    }
    return parent, output


def _republish_changed_grpo(paths: dict[str, object]) -> None:
    grpo_path = paths["grpo"]
    state = dict(torch.load(
        grpo_path, map_location="cpu", weights_only=True))
    for name, tensor in state.items():
        if tensor.is_floating_point() and tensor.numel():
            changed = tensor.clone()
            changed.reshape(-1)[0].add_(1.0)
            state[name] = changed
            break
    else:  # pragma: no cover - the canonical fixture has floating parameters.
        raise AssertionError("fixture has no mutable floating parameter")
    torch.save(state, grpo_path)

    payload = torch.load(
        training_state_path(grpo_path),
        map_location="cpu",
        weights_only=True,
    )
    run_config = deepcopy(payload["run_config"])
    observation = deepcopy(run_config["grpo_stage_observation"])
    observation.pop("observation_sha256")
    observation["checkpoint_sha256"] = sha256_file(grpo_path)
    observation["observation_sha256"] = canonical_json_sha256(observation)
    run_config["grpo_stage_observation"] = observation
    run_config["grpo_stage_observation_sha256"] = observation[
        "observation_sha256"]
    save_metadata_sidecar(grpo_path, run_config)


def test_v33_transition_derives_exact_compact_counts():
    parent, output = _changed_state_pair()

    evidence = _transition(parent, output)

    assert evidence == {
        "contract": CONTRACT,
        "comparison_device": "cpu",
        "tensor_count": 2,
        "element_count": 4,
        "changed_tensor_count": 2,
        "changed_element_count": 2,
        "changed_tensor_names_sha256": canonical_json_sha256(["a", "b"]),
        "parent_output_numerically_identical": False,
        "parameter_deltas_attested": False,
        "training_process_attested": False,
        "causal_process_attested": False,
        "cross_device_parity_attested": False,
    }


def test_v33_transition_rejects_tensor_identical_states():
    state = {"weight": torch.tensor([1.0, 2.0])}

    with pytest.raises(ValueError, match="numerically identical"):
        _transition(state, {"weight": state["weight"].clone()})


def test_v33_transition_treats_signed_zero_as_numerically_identical():
    parent = {"weight": torch.tensor([0.0])}
    output = {"weight": torch.tensor([-0.0])}

    with pytest.raises(ValueError, match="numerically identical"):
        _transition(parent, output)


@pytest.mark.parametrize(
    ("parent", "output", "match"),
    [
        ({}, {"weight": torch.tensor([1.0])}, "parent state.*nonempty"),
        ({"weight": torch.tensor([1.0])}, {}, "output state.*nonempty"),
        ({7: torch.tensor([1.0])}, {7: torch.tensor([2.0])}, "keys.*strings"),
        ({"weight": [1.0]}, {"weight": torch.tensor([2.0])}, "parent.*tensor"),
        ({"weight": torch.tensor([1.0])}, {"weight": [2.0]}, "output.*tensor"),
    ],
)
def test_v33_transition_rejects_invalid_state_mappings(parent, output, match):
    with pytest.raises(ValueError, match=match):
        _transition(parent, output)


@pytest.mark.parametrize(
    ("output", "match"),
    [
        ({"other": torch.tensor([1.0])}, "keys"),
        ({"weight": torch.tensor([[1.0]])}, "shape"),
        ({"weight": torch.tensor([1.0], dtype=torch.float64)}, "dtype"),
        ({"weight": torch.tensor([float("inf")])}, "non-finite"),
    ],
)
def test_v33_transition_rejects_incompatible_or_nonfinite_output(
    output, match,
):
    parent = {"weight": torch.tensor([1.0])}

    with pytest.raises(ValueError, match=match):
        _transition(parent, output)


def test_v33_transition_rejects_nonfinite_parent():
    parent = {"weight": torch.tensor([float("nan")])}
    output = {"weight": torch.tensor([1.0])}

    with pytest.raises(ValueError, match="parent.*non-finite"):
        _transition(parent, output)


def test_v33_transition_rejects_noncontiguous_or_nonstrided_states():
    parent = {"weight": torch.arange(6.0).reshape(2, 3).t()}
    output = {"weight": parent["weight"].clone()}
    assert not parent["weight"].is_contiguous()

    with pytest.raises(ValueError, match="parent.*contiguous"):
        _transition(parent, output)

    parent_sparse = {"weight": torch.tensor([1.0]).to_sparse()}
    output_sparse = {"weight": torch.tensor([2.0]).to_sparse()}
    with pytest.raises(ValueError, match="layout must be torch.strided"):
        _transition(parent_sparse, output_sparse)


def test_v33_transition_counts_integer_change_after_chunk_boundary():
    element_count = 1024 * 1024 + 1
    parent = {"counter": torch.zeros(element_count, dtype=torch.int8)}
    output = {"counter": parent["counter"].clone()}
    output["counter"][-1] = 1

    evidence = _transition(parent, output)

    assert evidence["element_count"] == element_count
    assert evidence["changed_tensor_count"] == 1
    assert evidence["changed_element_count"] == 1


def test_v33_producer_guard_rejects_identical_output():
    guard = getattr(producer, "_require_grpo_parameter_nonidentity", None)
    assert callable(guard), "V33 producer nonidentity guard is missing"
    state = {"weight": torch.tensor([1.0])}

    with pytest.raises(ValueError, match="numerically identical"):
        guard(state, {"weight": state["weight"].clone()})


def _staged_checkpoint(payload: object) -> io.BytesIO:
    staged = io.BytesIO()
    torch.save(payload, staged)
    staged.seek(0)
    return staged


def test_v33_staged_producer_guard_accepts_exact_changed_serialization():
    parent = {"weight": torch.tensor([1.0])}

    evidence = producer._require_staged_grpo_parameter_nonidentity(
        parent,
        _staged_checkpoint({"weight": torch.tensor([2.0])}),
    )

    assert evidence["contract"] == CONTRACT
    assert evidence["changed_tensor_count"] == 1
    assert evidence["changed_element_count"] == 1


def test_v33_staged_producer_guard_rejects_identical_serialization():
    parent = {"weight": torch.tensor([1.0])}

    with pytest.raises(ValueError, match="numerically identical"):
        producer._require_staged_grpo_parameter_nonidentity(
            parent,
            _staged_checkpoint({"weight": torch.tensor([1.0])}),
        )


def test_v33_staged_producer_guard_rejects_malformed_or_nonmapping_bytes():
    parent = {"weight": torch.tensor([1.0])}

    with pytest.raises(ValueError, match="could not be loaded safely"):
        producer._require_staged_grpo_parameter_nonidentity(
            parent,
            io.BytesIO(b"not a torch checkpoint"),
        )

    with pytest.raises(ValueError, match="state-dict mapping"):
        producer._require_staged_grpo_parameter_nonidentity(
            parent,
            _staged_checkpoint([torch.tensor([2.0])]),
        )


def test_v33_producer_defers_guard_to_staged_checkpoint():
    source = inspect.getsource(producer.main)

    history_guard_position = source.find("if not history:")
    finite_guard_position = source.find("nonfinite =")
    normalize_position = source.find("_normalize_grpo_update_observations(")
    write_position = source.find("_atomic_torch_save_pair_with_sha256(")

    assert history_guard_position >= 0
    assert finite_guard_position >= 0
    assert normalize_position >= 0
    assert write_position >= 0
    assert (
        history_guard_position
        < finite_guard_position
        < normalize_position
        < write_position
    )
    assert "_require_grpo_parameter_nonidentity(" not in source[
        :normalize_position]
    assert "staged_validator=" in source[normalize_position:]


def test_v33_producer_rejects_post_guard_reversion_before_publication(
    tmp_path, monkeypatch,
):
    real_writer = checkpoint_tests._write_stub_checkpoint_pair_with_sha256

    def staged_writer(
            state, path, *, sidecar_writer, staged_validator=None,
            expected_stage=None, expected_reasoning_format=None,
            expected_tokenizer_sha256=None, expected_architecture=None,
            expected_vocab_size=None, expected_parent_lineage=None,
            expected_continuation_observation=None,
            expected_run_config=None, expected_sidecar_schema=None):
        assert expected_stage == "grpo"
        assert expected_reasoning_format == "think-v1"
        assert expected_sidecar_schema == "metadata-only-sidecar-v1"
        assert expected_tokenizer_sha256 == sha256_file(
            tmp_path / "tokenizer.json")
        state["weight"].fill_(1.0)
        return real_writer(
            state,
            path,
            sidecar_writer=sidecar_writer,
            staged_validator=staged_validator,
            expected_stage=expected_stage,
            expected_reasoning_format=expected_reasoning_format,
            expected_tokenizer_sha256=expected_tokenizer_sha256,
            expected_architecture=expected_architecture,
            expected_vocab_size=expected_vocab_size,
            expected_parent_lineage=expected_parent_lineage,
            expected_continuation_observation=(
                expected_continuation_observation),
            expected_run_config=expected_run_config,
            expected_sidecar_schema=expected_sidecar_schema,
        )

    monkeypatch.setattr(
        checkpoint_tests,
        "_write_stub_checkpoint_pair_with_sha256",
        staged_writer,
    )

    with pytest.raises(
        SystemExit,
        match="staged checkpoint.*numerically identical",
    ):
        checkpoint_tests.test_run_grpo_propagates_checkpoint_architecture_sidecar(
            tmp_path,
            monkeypatch,
        )

    assert (tmp_path / "grpo.pt").exists() is False


def test_chain_v33_rejects_grpo_state_identical_to_parent(tmp_path):
    tokenizer_path, paths = _chain(tmp_path, grpo_changes_state=False)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    with pytest.raises(
        CheckpointMetadataError,
        match="GRPO.*numerically identical.*parent",
    ):
        _validate_chain(prefix, tokenizer_path)


def test_chain_v33_accepts_changed_grpo_state_with_compact_evidence(tmp_path):
    tokenizer_path, paths = _chain(tmp_path, grpo_changes_state=False)
    _republish_changed_grpo(paths)
    prefix = {stage: paths[stage] for stage in STAGES[:2]}

    evidence = _validate_chain(prefix, tokenizer_path)

    assert evidence["schema"] == "sequential-checkpoint-chain-v35"
    transition = evidence["stages"][1]["parameter_state_transition"]
    assert transition["contract"] == CONTRACT
    assert transition["changed_tensor_count"] == 1
    assert transition["changed_element_count"] == 1
    assert transition["parent_output_numerically_identical"] is False
    assert transition["parameter_deltas_attested"] is False
    assert transition["training_process_attested"] is False
