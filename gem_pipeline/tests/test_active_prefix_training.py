"""Runtime contract for dense CPU active-prefix training."""

import copy
import os
import subprocess
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import (  # noqa: E402
    ACTIVE_PREFIX_TRAINING_MODE,
    DPOLoss,
    IGNORE_INDEX,
    PreferenceBatch,
    ReasoningModelTrainer,
    SFTBatch,
    TinyLanguageModel,
    create_train_from_scratch_trainer,
    sequence_logprobs,
)
from train_scaled import (  # noqa: E402
    _assert_training_state_compatible,
    _run_config_for_state,
)


def test_main_file_path_import_preserves_active_prefix_contract(tmp_path):
    main_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "main.py",
    )
    code = (
        "import importlib.util, sys\n"
        f"path = {main_path!r}\n"
        "spec = importlib.util.spec_from_file_location("
        "'isolated_gem_main', path)\n"
        "assert spec is not None and spec.loader is not None\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules[spec.name] = module\n"
        "spec.loader.exec_module(module)\n"
        "assert module.ACTIVE_PREFIX_TRAINING_MODE == "
        "'dense-cpu-right-pad-v1'\n"
        "assert module.ACTIVE_PREFIX_TRAINING_QUANTUM == 128\n"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code],
        cwd=tmp_path,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "-1",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def _model(*, use_moe=False, use_mla=False):
    return TinyLanguageModel(
        vocab_size=64,
        d_model=16,
        num_heads=4,
        n_layers=1,
        seq_len=256,
        use_mla=use_mla,
        use_moe=use_moe,
        num_experts=4 if use_moe else 0,
        moe_top_k=2,
    )


def _sft_batch(width=256, lengths=(61, 97)):
    input_ids = torch.zeros(len(lengths), width, dtype=torch.long)
    attention_mask = torch.zeros_like(input_ids, dtype=torch.bool)
    for row, length in enumerate(lengths):
        input_ids[row, :length] = torch.randint(1, 64, (length,))
        attention_mask[row, :length] = True
    labels = input_ids.clone()
    labels[:, :7] = IGNORE_INDEX
    labels[~attention_mask] = IGNORE_INDEX
    return SFTBatch(input_ids, labels, attention_mask)


def _preference_arm(width, active):
    input_ids = torch.zeros(1, width, dtype=torch.long)
    input_ids[:, :active] = torch.randint(1, 64, (1, active))
    attention_mask = input_ids.ne(0)
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    labels[~attention_mask] = IGNORE_INDEX
    return input_ids, labels, attention_mask


def test_active_prefix_is_opt_in_outside_train_scaled():
    direct = ReasoningModelTrainer(_model(), device=torch.device("cpu"))
    factory = create_train_from_scratch_trainer(
        with_reference=False, device=torch.device("cpu")
    )
    batch = _sft_batch()

    assert direct.active_prefix_training is False
    assert factory.active_prefix_training is False
    assert direct._maybe_crop_sft_batch(batch) is batch


def test_sft_active_prefix_preserves_loss_logits_and_gradients():
    torch.manual_seed(123)
    initial = _model()
    baseline = ReasoningModelTrainer(
        copy.deepcopy(initial),
        device=torch.device("cpu"),
        active_prefix_training=False,
        active_prefix_quantum=64,
    )
    optimized = ReasoningModelTrainer(
        copy.deepcopy(initial),
        device=torch.device("cpu"),
        active_prefix_training=True,
        active_prefix_quantum=64,
    )
    batch = _sft_batch()
    full = baseline._move_sft_batch(batch)
    cropped = optimized._move_sft_batch(batch)

    assert full.input_ids.shape == (2, 256)
    assert cropped.input_ids.shape == (2, 128)
    full_logits = baseline.forward_logits(full.input_ids, None)
    cropped_logits = optimized.forward_logits(cropped.input_ids, None)
    torch.testing.assert_close(
        full_logits[:, :128], cropped_logits, rtol=1e-6, atol=2e-6
    )

    def loss(logits, labels):
        return torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
            ignore_index=IGNORE_INDEX,
        )

    full_loss = loss(full_logits, full.labels)
    cropped_loss = loss(cropped_logits, cropped.labels)
    assert torch.equal(full_loss, cropped_loss)
    full_loss.backward()
    cropped_loss.backward()
    for full_param, cropped_param in zip(
        baseline.model.parameters(), optimized.model.parameters()
    ):
        torch.testing.assert_close(
            full_param.grad, cropped_param.grad, rtol=1e-6, atol=2e-8
        )


def test_dpo_crops_chosen_and_rejected_independently_with_exact_parity():
    torch.manual_seed(321)
    initial = _model()
    reference = copy.deepcopy(initial)
    baseline = ReasoningModelTrainer(
        copy.deepcopy(initial),
        ref_model=copy.deepcopy(reference),
        device=torch.device("cpu"),
        active_prefix_training=False,
        active_prefix_quantum=16,
    )
    optimized = ReasoningModelTrainer(
        copy.deepcopy(initial),
        ref_model=copy.deepcopy(reference),
        device=torch.device("cpu"),
        active_prefix_training=True,
        active_prefix_quantum=16,
    )
    chosen = _preference_arm(64, 13)
    rejected = _preference_arm(64, 37)
    batch = PreferenceBatch(None, *chosen, *rejected)
    full = baseline._move_preference_batch(batch)
    cropped = optimized._move_preference_batch(batch)

    assert cropped.chosen_input_ids.shape == (1, 16)
    assert cropped.rejected_input_ids.shape == (1, 48)

    def dpo_forward(trainer, moved):
        chosen_logits = trainer.forward_logits(
            moved.chosen_input_ids, moved.chosen_attention_mask
        )[:, :-1]
        rejected_logits = trainer.forward_logits(
            moved.rejected_input_ids, moved.rejected_attention_mask
        )[:, :-1]
        with torch.no_grad():
            ref_chosen_logits = trainer.ref_model(
                moved.chosen_input_ids, moved.chosen_attention_mask
            )[:, :-1]
            ref_rejected_logits = trainer.ref_model(
                moved.rejected_input_ids, moved.rejected_attention_mask
            )[:, :-1]
        chosen_labels = moved.chosen_labels[:, 1:]
        rejected_labels = moved.rejected_labels[:, 1:]
        chosen_mask = moved.chosen_attention_mask[:, 1:]
        rejected_mask = moved.rejected_attention_mask[:, 1:]
        loss, _ = DPOLoss()(
            sequence_logprobs(chosen_logits, chosen_labels, chosen_mask),
            sequence_logprobs(rejected_logits, rejected_labels, rejected_mask),
            sequence_logprobs(ref_chosen_logits, chosen_labels, chosen_mask),
            sequence_logprobs(
                ref_rejected_logits, rejected_labels, rejected_mask
            ),
        )
        return loss, chosen_logits, rejected_logits

    full_loss, full_chosen, full_rejected = dpo_forward(baseline, full)
    crop_loss, crop_chosen, crop_rejected = dpo_forward(optimized, cropped)
    assert torch.equal(full_chosen[:, :15], crop_chosen)
    assert torch.equal(full_rejected[:, :47], crop_rejected)
    assert torch.equal(full_loss, crop_loss)
    full_loss.backward()
    crop_loss.backward()
    for full_param, cropped_param in zip(
        baseline.model.parameters(), optimized.model.parameters()
    ):
        assert torch.equal(full_param.grad, cropped_param.grad)


@pytest.mark.parametrize(
    "fallback",
    ["moe", "mla", "adapter", "dropout", "custom", "cuda", "mps"],
)
def test_active_prefix_falls_back_for_unmeasured_model_or_device_modes(fallback):
    model = _model(use_moe=fallback == "moe", use_mla=fallback == "mla")
    training_mode = "adapter" if fallback == "adapter" else "scratch"
    if fallback == "dropout":
        model.custom_dropout = torch.nn.Dropout(0.1)
    if fallback == "custom":
        model.blocks[0].ffn = copy.deepcopy(model.blocks[0].ffn)

        class CustomFFN(type(model.blocks[0].ffn)):
            pass

        custom = CustomFFN(model.d_model, model.d_ff)
        custom.load_state_dict(model.blocks[0].ffn.state_dict())
        model.blocks[0].ffn = custom
    trainer = ReasoningModelTrainer(
        model,
        device=torch.device("cpu"),
        training_mode=training_mode,
        active_prefix_training=True,
        active_prefix_quantum=64,
    )
    if fallback in {"cuda", "mps"}:
        # Eligibility is checked before any transfer, so no accelerator runtime needed.
        trainer.device = torch.device(fallback)
    batch = _sft_batch()
    assert trainer._maybe_crop_sft_batch(batch) is batch


@pytest.mark.parametrize(
    "hook_kind", ["forward", "forward_pre", "full_backward", "global_forward"]
)
def test_active_prefix_falls_back_for_registered_module_hooks(hook_kind):
    trainer = ReasoningModelTrainer(
        _model(), device=torch.device("cpu"), active_prefix_training=True,
        active_prefix_quantum=64
    )
    if hook_kind == "global_forward":
        handle = torch.nn.modules.module.register_module_forward_hook(
            lambda _module, _args, output: output
        )
    elif hook_kind == "forward":
        handle = trainer.model.register_forward_hook(
            lambda _module, _args, output: output
        )
    elif hook_kind == "forward_pre":
        handle = trainer.model.blocks[0].register_forward_pre_hook(
            lambda _module, args: args
        )
    else:
        handle = trainer.model.lm_head.register_full_backward_hook(
            lambda _module, grad_input, _grad_output: grad_input
        )
    try:
        batch = _sft_batch()
        assert trainer._maybe_crop_sft_batch(batch) is batch
    finally:
        handle.remove()


def test_active_prefix_falls_back_for_instance_forward_override():
    trainer = ReasoningModelTrainer(
        _model(), device=torch.device("cpu"), active_prefix_training=True,
        active_prefix_quantum=64
    )
    ffn = trainer.model.blocks[0].ffn
    ffn.forward = ffn.forward

    batch = _sft_batch()
    assert "forward" in vars(ffn)
    assert trainer._maybe_crop_sft_batch(batch) is batch


def test_active_prefix_falls_back_for_compiled_module_call_path():
    trainer = ReasoningModelTrainer(
        _model(), device=torch.device("cpu"), active_prefix_training=True,
        active_prefix_quantum=64
    )
    # ``nn.Module.compile()`` preserves the module's exact class and installs
    # this call implementation.  A sentinel pins the eligibility contract
    # without depending on a compiler backend in the test environment.
    trainer.model._compiled_call_impl = lambda *args, **kwargs: None

    batch = _sft_batch()
    assert trainer._maybe_crop_sft_batch(batch) is batch


def test_active_prefix_empty_batches_cleanly_fall_back():
    trainer = ReasoningModelTrainer(
        _model(), device=torch.device("cpu"), active_prefix_training=True,
        active_prefix_quantum=64
    )
    empty = _sft_batch(lengths=())
    assert empty.input_ids.shape == (0, 256)
    assert trainer._maybe_crop_sft_batch(empty) is empty

    preference = PreferenceBatch(
        None,
        empty.input_ids,
        empty.labels,
        empty.attention_mask,
        empty.input_ids,
        empty.labels,
        empty.attention_mask,
    )
    assert trainer._maybe_crop_preference_batch(preference) is preference


@pytest.mark.parametrize(
    "malformation",
    ["missing", "dtype", "shape", "hole", "pad", "label", "input_dtype"],
)
def test_active_prefix_malformed_masks_and_padding_fall_back(malformation):
    trainer = ReasoningModelTrainer(
        _model(), device=torch.device("cpu"), active_prefix_training=True,
        active_prefix_quantum=64
    )
    batch = _sft_batch()
    if malformation == "missing":
        batch.attention_mask = None
    elif malformation == "dtype":
        batch.attention_mask = batch.attention_mask.long()
    elif malformation == "shape":
        batch.attention_mask = batch.attention_mask[:, :-1]
    elif malformation == "hole":
        batch.attention_mask[0, 2] = False
        batch.input_ids[0, 2] = 0
        batch.labels[0, 2] = IGNORE_INDEX
    elif malformation == "pad":
        batch.input_ids[0, -1] = 9
    elif malformation == "input_dtype":
        batch.input_ids = batch.input_ids.float()
    else:
        batch.labels[0, -1] = 9
    assert trainer._maybe_crop_sft_batch(batch) is batch


def test_train_scaled_resume_binds_active_prefix_contract(tmp_path):
    jsonl = tmp_path / "data.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    jsonl.write_text('{"text":"sample"}\n', encoding="utf-8")
    tokenizer.write_text('{"model":"tokenizer"}', encoding="utf-8")
    config = _run_config_for_state(
        str(jsonl), str(tokenizer), 1, 2, 256, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        active_prefix_training=True,
        active_prefix_quantum=128,
    )
    assert config["active_prefix_training"] is True
    assert config["active_prefix_mode"] == ACTIVE_PREFIX_TRAINING_MODE
    assert config["active_prefix_quantum"] == 128

    for changed in (
        {"active_prefix_training": False},
        {"active_prefix_mode": "dense-cpu-right-pad-v2"},
        {"active_prefix_quantum": 64},
    ):
        with pytest.raises(RuntimeError, match="run_config mismatch"):
            _assert_training_state_compatible(
                {"run_config": {**config, **changed}},
                config,
                "model.train_state.pt",
            )


def test_legacy_resume_requires_explicitly_disabled_active_prefix(tmp_path):
    jsonl = tmp_path / "data.jsonl"
    tokenizer = tmp_path / "tokenizer.json"
    jsonl.write_text('{"text":"sample"}\n', encoding="utf-8")
    tokenizer.write_text('{"model":"tokenizer"}', encoding="utf-8")
    enabled = _run_config_for_state(
        str(jsonl), str(tokenizer), 1, 2, 256, 16, 4, 1, 0.1,
        False, 0, 2, False, True, 0.0, 7, "cpu",
        active_prefix_training=True,
        active_prefix_quantum=128,
    )
    legacy = dict(enabled)
    for key in (
        "active_prefix_training",
        "active_prefix_mode",
        "active_prefix_quantum",
    ):
        legacy.pop(key)

    with pytest.raises(RuntimeError, match="run_config mismatch"):
        _assert_training_state_compatible(
            {"run_config": legacy}, enabled, "model.train_state.pt"
        )

    disabled = {
        **enabled,
        "active_prefix_training": False,
        # Inert while disabled; legacy full-width behavior remains identical.
        "active_prefix_quantum": 64,
    }
    _assert_training_state_compatible(
        {"run_config": legacy}, disabled, "model.train_state.pt"
    )


@pytest.mark.parametrize("quantum", [0, -1, True, 1.5])
def test_active_prefix_quantum_validation(quantum):
    with pytest.raises(ValueError, match="positive integer"):
        ReasoningModelTrainer(
            _model(), device=torch.device("cpu"), active_prefix_quantum=quantum
        )
