import copy

import pytest
import torch

from main import TinyLanguageModel
from private_5b_profile import build_tuning_plan, load_profile, summarize_profile


def test_tuning_candidates_are_consistent_isolated_and_nonlaunching():
    from zero3_backend import _validate_config
    profile = load_profile()
    before = copy.deepcopy(profile)
    plan = build_tuning_plan(profile)
    assert plan == build_tuning_plan(profile)
    assert profile == before
    assert len(plan["candidates"]) == 9
    assert plan["launch_ready"] is False
    for candidate in plan["candidates"]:
        assert candidate["summary"]["parameters"] == 4966289408
        assert candidate["summary"]["launch_ready"] is False
        _validate_config(candidate["profile"]["deepspeed"])
    resident = plan["candidates"][1]["summary"]
    assert resident["gpu_model_state_estimate_bytes"] == 2 * 4966289408 + 4 * 32768 * 4096
    assert resident["host_model_state_estimate_with_buffer_bytes"] == 24 * 4966289408
    plan["candidates"][0]["profile"]["training"]["adam_betas"][0] = 0.1
    assert plan["candidates"][1]["profile"]["training"]["adam_betas"][0] == 0.9
    assert profile == before


def test_fine_buckets_reduce_padding_without_shortening_context():
    profile = load_profile()
    buckets = profile["training"]["seq_len_buckets"]
    assert buckets == list(range(128, 1153, 128))
    old = [384, 768, 1152]
    lengths = range(1, 1153)
    new_slots = sum(next(b for b in buckets if b >= n) for n in lengths)
    old_slots = sum(next(b for b in old if b >= n) for n in lengths)
    assert new_slots < old_slots
    assert all(next(b for b in buckets if b >= n) <= next(b for b in old if b >= n)
               for n in lengths)
    summary = summarize_profile(profile)
    assert summary["maximum_bucket_padding_tokens_per_row"] == 127
    assert summary["tokens_per_full_window_by_bucket"] == {
        str(b): 32 * b for b in buckets}
    assert summary["planned_tokens_per_update_upper_bound"] == 36864
    assert summary["throughput_measured"] is False


@pytest.mark.parametrize("buckets", [
    [], [128], [128, 768], [128, 1153], [384, 128, 1152],
    [128, 128, 1152], [True, 1152], [0, 1152], [128.0, 1152], None,
])
def test_invalid_length_bucket_plan_refused(buckets):
    profile = load_profile()
    profile["training"]["seq_len_buckets"] = buckets
    with pytest.raises(ValueError, match="bucket"):
        summarize_profile(profile)


def test_exact_parameter_budget_matches_meta_model():
    profile = load_profile()
    with torch.device("meta"):
        model = TinyLanguageModel(**profile["architecture"])
    count = sum(parameter.numel() for parameter in model.parameters())
    summary = summarize_profile(profile)
    assert count == 4_966_289_408 == summary["parameters"]
    assert all(parameter.device.type == "meta" for parameter in model.parameters())
    assert abs(count - 5_000_000_000) / 5_000_000_000 < 0.01
    assert summary["current_fp32_parameter_bytes"] == 4 * count
    assert summary["current_fp32_adamw_state_floor_bytes"] == 16 * count
    assert summary["bf16_parameter_bytes"] == 2 * count
    assert summary["launch_ready"] is False
    assert summary["current_trainer_weights_fit_primary_gpu"] is False
    assert summary["planned_tokens_per_update_upper_bound"] == 36_864
    assert summary["planning_target_admitted_tokens"] == 100_000_000_000
    assert summary["corpus_size_sufficiency_established"] is False
    assert summary["example_rows_if_1024_admitted_tokens_each"] == 97_656_250


def test_profile_preserves_dense_export_and_admission():
    profile = load_profile()
    arch = profile["architecture"]
    training = profile["training"]
    assert arch["use_mla"] is False and arch["use_moe"] is False
    assert arch["n_kv_heads"] == 8 and arch["num_heads"] == 32
    assert arch["seq_len"] == 1152
    assert training["micro_batch_size"] == 1
    assert training["gradient_accumulation_steps"] == 32
    assert training["allow_truncation"] is False
    assert training["require_verification"] is True
    assert profile["deepspeed"]["zero_optimization"]["stage"] == 3
    for key in ("offload_param", "offload_optimizer"):
        assert profile["deepspeed"]["zero_optimization"][key]["device"] == "cpu"
    assert profile["deepspeed"]["train_batch_size"] == 32
    assert profile["deepspeed"]["optimizer"]["type"] == "AdamW"
    assert "CPUAdam" in profile["integration"]["optimizer_requirement"]


@pytest.mark.parametrize("field,value", [
    ("d_model", True), ("num_heads", 0), ("n_kv_heads", 7),
    ("n_layers", -1), ("d_ff", 0), ("vocab_size", 1.5),
    ("use_moe", True), ("use_mla", True),
])
def test_bad_architecture_refused(field, value):
    profile = copy.deepcopy(load_profile())
    profile["architecture"][field] = value
    with pytest.raises(ValueError):
        summarize_profile(profile)


def test_mismatched_batch_config_refused():
    profile = load_profile()
    profile["deepspeed"]["train_batch_size"] = 64
    with pytest.raises(ValueError):
        summarize_profile(profile)


def test_profile_cannot_claim_launch_authority():
    profile = load_profile()
    profile["launch_ready"] = True
    with pytest.raises(ValueError):
        summarize_profile(profile)


def test_repeated_epochs_are_not_new_corpus_tokens():
    profile = load_profile()
    profile["data"]["count_repeated_epochs_as_new_data"] = True
    with pytest.raises(ValueError):
        summarize_profile(profile)


def test_profile_declares_full_window_update_contract():
    profile = load_profile()
    summary = summarize_profile(profile)
    assert profile["training"]["objective_window"] == "full_window_token_loss_replay"
    assert profile["training"]["backward_scale_wrt_gas"] is False
    assert profile["training"]["partial_window"] == "normalize_actual_window"
    assert profile["training"]["empty_window"] == "skip_without_optimizer_step"
    assert profile["deepspeed"]["managed_gradient_accumulation"] is False
    assert summary["optimizer_update_boundary"] == "caller_full_objective_window"
    assert summary["backward_scale_wrt_gas"] is False
    assert summary["optimizer_name"] == "DeepSpeedCPUAdam"
    assert summary["launch_ready"] is False


@pytest.mark.parametrize("path,value", [
    (("training", "objective_window"), "mean_of_microbatch_losses"),
    (("training", "backward_scale_wrt_gas"), True),
    (("training", "backward_scale_wrt_gas"), 0),
    (("training", "partial_window"), "divide_by_nominal_32"),
    (("training", "empty_window"), "optimizer_step"),
    (("training", "world_size"), 2),
    (("training", "micro_batch_size"), 2),
    (("deepspeed", "managed_gradient_accumulation"), True),
    (("deepspeed", "managed_gradient_accumulation"), 0),
    (("deepspeed", "train_micro_batch_size_per_gpu"), True),
    (("deepspeed", "gradient_accumulation_steps"), 32.0),
    (("deepspeed", "gradient_clipping"), 2.0),
    (("deepspeed", "optimizer", "type"), "Adam"),
    (("deepspeed", "optimizer", "params", "lr"), 0.002),
    (("deepspeed", "optimizer", "params", "betas"), [0.8, 0.999]),
    (("deepspeed", "optimizer", "params", "eps"), 1e-6),
    (("deepspeed", "optimizer", "params", "weight_decay"), 0.0),
    (("deepspeed", "optimizer", "params", "torch_adam"), True),
    (("deepspeed", "optimizer", "params", "torch_adam"), 0),
    (("deepspeed", "optimizer", "params", "fp32_optimizer_states"), False),
    (("deepspeed", "bf16", "bf16_optimizer_states"), True),
    (("deepspeed", "bf16", "bf16_master_weights_and_grads"), True),
    (("deepspeed", "zero_optimization", "stage"), 2),
    (("deepspeed", "zero_optimization", "overlap_comm"), True),
    (("deepspeed", "zero_optimization", "offload_optimizer", "device"), "none"),
    (("deepspeed", "zero_optimization", "offload_param", "device"), "nvme"),
    (("deepspeed", "zero_optimization", "stage3_gather_16bit_weights_on_model_save"), True),
])
def test_window_or_optimizer_plan_drift_refused(path, value):
    profile = load_profile()
    target = profile
    for key in path[:-1]:
        target = target.setdefault(key, {})
    target[path[-1]] = value
    with pytest.raises(ValueError):
        summarize_profile(profile)


@pytest.mark.parametrize("field,value", [
    ("learning_rate", float("nan")), ("learning_rate", 0.0),
    ("learning_rate", True), ("adam_epsilon", float("inf")),
    ("adam_epsilon", -1.0), ("weight_decay", -0.01),
    ("gradient_clip_norm", True), ("gradient_clip_norm", 0.0),
    ("adam_betas", [0.9]), ("adam_betas", [True, 0.999]),
    ("adam_betas", [0.9, 1.0]), ("adam_betas", [float("nan"), 0.999]),
])
def test_invalid_planned_optimizer_numbers_refused(field, value):
    profile = load_profile()
    profile["training"][field] = value
    with pytest.raises(ValueError):
        summarize_profile(profile)


def test_consistent_optimizer_changes_do_not_mutate_profile():
    profile = load_profile()
    training = profile["training"]
    params = profile["deepspeed"]["optimizer"]["params"]
    training.update(learning_rate=2e-4, weight_decay=0.0, adam_epsilon=1e-9,
                    adam_betas=[0.0, 0.99], gradient_clip_norm=2.0)
    params.update(lr=2e-4, weight_decay=0.0, eps=1e-9, betas=[0.0, 0.99])
    profile["deepspeed"]["gradient_clipping"] = 2.0
    original = copy.deepcopy(profile)
    assert summarize_profile(profile)["launch_ready"] is False
    assert profile == original


def test_unqualified_backend_version_refused():
    profile = load_profile()
    profile["integration"]["backend_version"] = "latest"
    with pytest.raises(ValueError, match="version"):
        summarize_profile(profile)


@pytest.mark.parametrize("row,mask", [(True, True), (1, False), (False, "yes"), (None, False)])
def test_incompatible_or_nonboolean_row_caches_refused(row, mask):
    profile = load_profile()
    profile["training"].update(row_token_cache=row, doxastele_mask_cache=mask)
    with pytest.raises(ValueError, match="caches"):
        summarize_profile(profile)


@pytest.mark.parametrize("key,value", [("foreach", True), ("fp32_optimizer_states", 1)])
def test_unplanned_optimizer_flag_refused(key, value):
    profile = load_profile()
    profile["deepspeed"]["optimizer"]["params"][key] = value
    with pytest.raises(ValueError, match="CPUAdam"):
        summarize_profile(profile)
