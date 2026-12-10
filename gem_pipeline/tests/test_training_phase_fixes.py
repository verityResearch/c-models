"""Regression tests for the gem_pipeline training-phase correctness fixes.

Each test pins a previously-silent no-op so it cannot recur:
  * synthetic_sft_refinement_phase seq_len threading (DPO/ORPO response survives).
  * token-granular Doxastele (belief) up-weighting (dox_loss != standard_ce).
  * mixed_rl_generalization_phase context curriculum actually grows.
  * reasoning_rl_exploration_phase response-only masking + active GRPO clip/KL.
"""
import os
import sys
from unittest import mock

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # gem_pipeline/
import main as gem_main  # noqa: E402
from main import (  # noqa: E402
    IGNORE_INDEX,
    JudgeResult,
    PairwiseJudge,
    SFTGOLoss,
    TrainingRunConfig,
    _deterministically_shuffled,
    create_doxastele_mask,
    create_train_from_scratch_trainer,
)
from tokenizer import ReasoningTokenizer  # noqa: E402


def test_deterministic_shuffle_breaks_file_order_with_opt_out():
    rows = list(range(8))
    shuffled = _deterministically_shuffled(rows, 0)

    assert shuffled != rows
    assert shuffled == _deterministically_shuffled(rows, 0)
    assert sorted(shuffled) == rows
    assert _deterministically_shuffled(rows, None) == rows


def _trainer_with_tok(seq_len=64, *, with_reference=False):
    corpus = [
        "the answer is 4",
        "solve 2 + 2 expected 4",
        "the function is safe ISO C11 mandates it return the value",
        "int add int a int b return a plus b",
    ] * 30
    tok = ReasoningTokenizer.train(iter(corpus), vocab_size=512)
    cfg = TrainingRunConfig(mode="scratch", vocab_size=tok.vocab_size, d_model=32,
                            num_heads=4, seq_len=seq_len)
    return create_train_from_scratch_trainer(
        cfg, with_reference=with_reference, tokenizer=tok), tok


class _FixedScoreJudge(PairwiseJudge):
    """Distinct, deterministic per-candidate scores -> nonzero GRPO advantages."""

    def score(self, prompt, candidates):
        n = len(candidates)
        scores = [float((i + 1) / n) for i in range(n)]
        return JudgeResult(n - 1, 0, scores, "fixed")


# --- [1744] synthetic_sft_refinement_phase seq_len threading ------------------

_HARVESTED_INSTR = "Write a C function that adds two integers and returns the sum value."
_HARVESTED_ERROR = "error: expected ';' before '}' token at line 7 in the provided source file."
_HARVESTED_PROMPT = (
    f"Instruction: {_HARVESTED_INSTR}\n\nPrevious Attempt Failed with Error:\n"
    f"{_HARVESTED_ERROR}\n\nFix the error and provide the corrected response."
)
_HARVESTED_PAIR = {
    "prompt": _HARVESTED_PROMPT,
    "chosen": "int add(int a, int b){ return a + b; }",
    "rejected": "int add(int a, int b){ return a + b }",
}


def test_refinement_default_seq_len_keeps_response_tokens():
    trainer, _ = _trainer_with_tok(seq_len=64)
    # Old default (32) truncated the realistic prompt to its own span -> response
    # fully masked (documents the no-op the fix removes).
    degenerate = trainer.make_preference_batch(
        _HARVESTED_PROMPT, _HARVESTED_PAIR["chosen"], _HARVESTED_PAIR["rejected"], seq_len=32
    )
    assert not degenerate.chosen_labels.ne(IGNORE_INDEX).any()
    # New default (512) leaves response tokens unmasked for both chosen and rejected.
    full = trainer.make_preference_batch(
        _HARVESTED_PROMPT, _HARVESTED_PAIR["chosen"], _HARVESTED_PAIR["rejected"], seq_len=512
    )
    assert full.chosen_labels.ne(IGNORE_INDEX).any()
    assert full.rejected_labels.ne(IGNORE_INDEX).any()


def test_refinement_phase_updates_params_on_harvested_pair():
    trainer, _ = _trainer_with_tok(seq_len=64)
    before = [p.detach().clone() for p in trainer.model.parameters()]
    # No explicit seq_len -> must use the 512 default, not the old 32 no-op.
    history = trainer.synthetic_sft_refinement_phase([_HARVESTED_PAIR])
    assert len(history) == 1
    assert torch.isfinite(torch.tensor(float(history[0]["loss"])))
    after = list(trainer.model.parameters())
    assert any(not torch.equal(b, a) for b, a in zip(before, after)), \
        "refinement made no parameter update -> silent no-op recurred"


def test_refinement_phase_skips_prompt_that_fills_window():
    trainer, _ = _trainer_with_tok(seq_len=64)
    # A short window the long prompt cannot fit -> the pair is skipped, not a no-op step.
    history = trainer.synthetic_sft_refinement_phase([_HARVESTED_PAIR], seq_len=8)
    assert history == []


def test_refinement_phase_refuses_truncated_preference_response():
    trainer, _ = _trainer_with_tok(seq_len=64)
    pair = {
        "prompt": "solve",
        "chosen": " ".join(["the answer is 4"] * 80),
        "rejected": "bad",
    }

    try:
        trainer.synthetic_sft_refinement_phase([pair], seq_len=16)
    except RuntimeError as exc:
        assert "truncation REFUSED" in str(exc)
    else:
        raise AssertionError("truncated preference pair should fail closed")


def test_refinement_optimizer_settings_are_load_bearing():
    trainer, _ = _trainer_with_tok(seq_len=64)
    optimizers = trainer._build_refinement_optimizers(
        muon_learning_rate=0.004,
        muon_momentum=0.8,
        muon_nesterov=False,
        muon_ns_steps=2,
        muon_weight_decay=0.01,
        soap_learning_rate=0.0003,
        soap_betas=(0.7, 0.8),
        soap_eps=1e-07,
        soap_weight_decay=0.02,
        soap_precondition_freq=3,
        soap_max_precondition_dim=256,
    )
    by_name = {type(optimizer).__name__: optimizer for optimizer in optimizers}
    muon = by_name["MuonOptimizer"].param_groups[0]
    soap = by_name["SOAPOptimizer"].param_groups[0]
    assert {
        "lr": muon["lr"],
        "momentum": muon["momentum"],
        "nesterov": muon["nesterov"],
        "ns_steps": muon["ns_steps"],
        "weight_decay": muon["weight_decay"],
    } == {
        "lr": 0.004,
        "momentum": 0.8,
        "nesterov": False,
        "ns_steps": 2,
        "weight_decay": 0.01,
    }
    assert {
        "lr": soap["lr"],
        "betas": soap["betas"],
        "eps": soap["eps"],
        "weight_decay": soap["weight_decay"],
        "precondition_freq": soap["precondition_freq"],
        "max_precondition_dim": soap["max_precondition_dim"],
    } == {
        "lr": 0.0003,
        "betas": (0.7, 0.8),
        "eps": 1e-07,
        "weight_decay": 0.02,
        "precondition_freq": 3,
        "max_precondition_dim": 256,
    }


def test_refinement_dpo_and_clip_settings_are_load_bearing():
    trainer, _ = _trainer_with_tok(seq_len=64, with_reference=True)
    pair = {
        "prompt": "solve two plus two",
        "chosen": "the answer is 4",
        "rejected": "the answer is 5",
    }
    with mock.patch.object(
        gem_main, "DPOLoss", wraps=gem_main.DPOLoss
    ) as dpo_constructor, mock.patch.object(
        torch.nn.utils,
        "clip_grad_norm_",
        wraps=torch.nn.utils.clip_grad_norm_,
    ) as clip:
        history = trainer.synthetic_sft_refinement_phase(
            [pair],
            seq_len=64,
            dpo_beta=0.2,
            dpo_label_smoothing=0.1,
            gradient_clip_norm=0.75,
        )

    assert len(history) == 1
    assert history[0]["objective"] == "dpo"
    dpo_constructor.assert_called_once_with(beta=0.2, label_smoothing=0.1)
    assert clip.call_count == 1
    assert clip.call_args.args[1] == 0.75


# --- [91-102] token-granular Doxastele mask -----------------------------------

def test_doxastele_mask_is_token_granular_not_whole_row():
    trainer, tok = _trainer_with_tok(seq_len=64)
    text = "The function is safe. ISO C11 mandates it. Return the value now."
    ids, _ = trainer.encode_text(text, seq_len=64)
    ids = ids.unsqueeze(0)
    mask = create_doxastele_mask(ids, tok)
    n_flagged = int(mask.sum())
    n_real = int((ids != tok.pad_id).sum())
    assert n_flagged > 0, "citation present but no tokens flagged"
    assert n_flagged < n_real, "whole-row flagging recurred (no-op up-weighting)"


def test_doxastele_mask_empty_when_uncited():
    trainer, tok = _trainer_with_tok(seq_len=64)
    ids, _ = trainer.encode_text("just add two plain numbers and return the result", seq_len=64)
    mask = create_doxastele_mask(ids.unsqueeze(0), tok)
    assert int(mask.sum()) == 0


@pytest.mark.parametrize("tag", ("thought", "think"))
def test_doxastele_mask_marks_only_closed_reasoning_span(tag):
    trainer, tok = _trainer_with_tok(seq_len=64)
    prefix = "plain prefix "
    reasoning = "derive the bounded result carefully"
    suffix = " plain answer"
    text = f"{prefix}<{tag}>{reasoning}</{tag}>{suffix}"
    ids, attention = trainer.encode_text(text, seq_len=64)
    mask = create_doxastele_mask(
        ids.unsqueeze(0), tok, attention_mask=attention.unsqueeze(0))[0]
    pieces = [tok.decode([token_id]) for token_id in ids.tolist()]
    flagged = "".join(
        piece for piece, enabled in zip(pieces, mask.tolist()) if enabled)
    unflagged = "".join(
        piece for piece, enabled, active in zip(
            pieces, mask.tolist(), attention.tolist())
        if active and not enabled
    )

    assert f"<{tag}>" in flagged
    assert reasoning in flagged
    assert f"</{tag}>" in flagged
    assert "plain prefix" in unflagged
    assert "plain answer" in unflagged
    assert not bool((mask & ~attention).any())


def test_doxastele_mask_does_not_treat_unclosed_think_as_reasoning():
    trainer, tok = _trainer_with_tok(seq_len=64)
    ids, attention = trainer.encode_text(
        "plain <think>a b c d e f", seq_len=64)
    mask = create_doxastele_mask(
        ids.unsqueeze(0), tok, attention_mask=attention.unsqueeze(0))
    assert int(mask.sum()) == 0


def test_sft_reasoning_mask_binds_one_leading_supervised_envelope():
    trainer, tok = _trainer_with_tok(seq_len=128)
    prompt = "Explain the spelling <think>shown in the prompt</think>."
    response = (
        "<think>derive the result from the bounded inputs</think>\n"
        'const char *s = "<think>literal in C code</think>";\n'
        "return 0;"
    )
    batch = trainer.make_sft_batch(
        [f"{prompt}\n{response}"], seq_len=128, prompts=[prompt])
    pieces = [tok.decode([token_id]) for token_id in batch.input_ids[0].tolist()]
    flagged = "".join(
        piece for piece, enabled in zip(
            pieces, batch.doxastele_mask[0].tolist())
        if enabled
    )

    assert "derive the result" in flagged
    assert "shown in the prompt" not in flagged
    assert "literal in C code" not in flagged
    assert not bool(
        (batch.doxastele_mask & batch.labels.eq(IGNORE_INDEX)).any())


def test_sft_reasoning_mask_ignores_tag_literal_when_response_has_no_envelope():
    trainer, _ = _trainer_with_tok(seq_len=96)
    prompt = "Write C."
    response = 'const char *s = "<think>literal only</think>"; return 0;'
    batch = trainer.make_sft_batch(
        [f"{prompt}\n{response}"], seq_len=96, prompts=[prompt])
    assert int(batch.doxastele_mask.sum()) == 0


def test_sftgo_doxastele_branch_shifts_loss():
    torch.manual_seed(0)
    batch, length, vocab = 1, 10, 16
    logits = torch.randn(batch, length, vocab)
    labels = torch.randint(0, vocab, (batch, length))
    dox = torch.zeros(batch, length, dtype=torch.bool)
    dox[0, 3:6] = True  # a strict subset of tokens is "cited"
    # alpha=0 isolates the standard_ce/dox blend from the worst-group term.
    loss_fn = SFTGOLoss(alpha=0.0, doxastele_alpha=0.5)
    loss_with_dox, _ = loss_fn(logits, labels, doxastele_mask=dox)
    loss_plain, _ = loss_fn(logits, labels, doxastele_mask=None)
    # Token-granular mask -> dox_loss != standard_ce -> the blend moves the loss.
    # (With the old whole-row mask the subset == the full set and this was identical.)
    assert not torch.isclose(loss_with_dox, loss_plain)


# --- [1797] mixed_rl context curriculum grows ---------------------------------

def test_mixed_rl_context_curriculum_grows_with_capacity():
    trainer, _ = _trainer_with_tok(seq_len=128)
    history = trainer.mixed_rl_generalization_phase(
        ["Solve 2 + 2. Expected: 4"], context_curriculum=(64, 128)
    )
    effective = [int(rec["context_length"]) for rec in history]
    # The 128 stage must actually train past 64 now (was hard-capped at 64).
    assert max(effective) > 64
    assert set(int(rec["target_seq_len"]) for rec in history) == {64, 128}


# --- [1698-1707] response-only action mask ------------------------------------

def test_response_only_action_mask_excludes_prompt():
    trainer, _ = _trainer_with_tok(seq_len=64)
    prompt = "Solve the following arithmetic problem carefully and then explain each step."
    ids, mask = trainer.encode_text(f"{prompt}\nThe answer is 4.", seq_len=64)
    ids, mask = ids.unsqueeze(0), mask.unsqueeze(0)
    labels = trainer._response_only_labels(prompt, ids, mask)
    action_mask = labels[:, 1:].ne(IGNORE_INDEX)
    prompt_len = trainer._prompt_token_len(prompt)
    assert prompt_len > 1, "test needs a multi-token prompt to be meaningful"
    # No action token falls inside the prompt span (shift by one for the causal cut).
    assert not action_mask[0, : prompt_len - 1].any()
    # Response tokens remain active -> the mask is not degenerate.
    assert action_mask.any()


# --- [1688] GRPO clip(epsilon)/KL(beta) now active ----------------------------

def test_reasoning_rl_kl_term_is_active():
    trainer, _ = _trainer_with_tok(seq_len=64)
    trainer.judge = _FixedScoreJudge()  # guarantees nonzero advantages -> policy moves
    history = trainer.reasoning_rl_exploration_phase(
        ["Solve 2 + 2. Expected: 4"], group_size=4, num_inner_epochs=3
    )
    assert len(history) == 1
    record = history[0]
    assert torch.isfinite(torch.tensor(float(record["loss"])))
    # Ref-based KL is computed (beta path) and the snapshot diverged from the moved
    # policy across inner epochs, so it is strictly positive -- the single-step
    # on-policy path produced exactly 0 and never reached the beta*KL term.
    assert float(record["approx_kl"]) > 0.0
    assert torch.isfinite(torch.tensor(float(record["clip_fraction"])))


# --- consume_moe_aux device derivation under a LoRA-wrapped lm_head -------------
# (pre-existing crash exposed by the now-working DPO/ORPO refinement on the adapter
# path: lm_head wrapped in LoRALinear has no .weight -> AttributeError. Surfaced by
# the gem_pipeline/main.py end-to-end smoke; the device must come from any parameter.)

def test_consume_moe_aux_survives_lora_wrapped_lm_head():
    from main import LoRALinear
    trainer, _ = _trainer_with_tok()
    model = trainer.model
    model.lm_head = LoRALinear(model.lm_head)        # the adapter-retrain path does exactly this
    aux = model.consume_moe_aux()                    # must NOT raise AttributeError('weight')
    assert isinstance(aux, torch.Tensor) and aux.numel() == 1
    assert float(aux) == 0.0                          # dense model -> no accumulated aux
