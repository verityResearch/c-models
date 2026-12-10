"""Exact contract tests for experiment-only boundary-v1 weighting."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from main import IGNORE_INDEX, ReasoningModelTrainer, TinyLanguageModel
from tokenizer import ReasoningTokenizer

import reasoning_exit_boundary_loss as boundary


def _tokenizer() -> ReasoningTokenizer:
    corpus = [
        "Implement int fresh_target(int value).",
        "<think>Use the declared scalar contract.</think>  int fresh_target",
        "value return include braces semicolon whitespace answer",
    ] * 32
    return ReasoningTokenizer.train(corpus, vocab_size=512)


def _batch() -> tuple[ReasoningTokenizer, object]:
    tokenizer = _tokenizer()
    trainer = ReasoningModelTrainer(
        TinyLanguageModel(
            vocab_size=tokenizer.vocab_size,
            d_model=16,
            num_heads=4,
            n_layers=1,
            seq_len=96,
        ),
        tokenizer=tokenizer,
        device=torch.device("cpu"),
    )
    prompt = "Implement int fresh_target(int value)."
    response = (
        "<think>Use the declared scalar contract.</think>  "
        "int fresh_target(int value) { return value; }"
    )
    return tokenizer, trainer.make_sft_batch(
        [f"{prompt}\n{response}"],
        seq_len=96,
        prompts=[prompt],
    )


def _logits(batch: object, vocab_size: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(29)
    return torch.randn(
        (*batch.input_ids.shape, vocab_size),
        generator=generator,
        dtype=torch.float64,
        requires_grad=True,
    )


def test_default_off_is_exact_ordinary_response_only_sft() -> None:
    _tokenizer_value, batch = _batch()
    logits = _logits(batch, 512)
    actual = boundary.reasoning_exit_sft_loss(
        logits,
        batch.input_ids,
        batch.labels,
        attention_mask=batch.attention_mask,
    )
    shifted_logits = logits[:, :-1, :]
    shifted_labels = batch.labels[:, 1:]
    expected = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        ignore_index=IGNORE_INDEX,
    )
    assert torch.equal(actual, expected)


def test_multiplier_one_has_exact_loss_and_gradient_parity() -> None:
    tokenizer, batch = _batch()
    ordinary_logits = _logits(batch, tokenizer.vocab_size)
    identity_logits = ordinary_logits.detach().clone().requires_grad_(True)
    ordinary = boundary.reasoning_exit_sft_loss(
        ordinary_logits,
        batch.input_ids,
        batch.labels,
        attention_mask=batch.attention_mask,
    )
    identity = boundary.reasoning_exit_sft_loss(
        identity_logits,
        batch.input_ids,
        batch.labels,
        attention_mask=batch.attention_mask,
        tokenizer=tokenizer,
        boundary_multiplier=1.0,
    )
    assert torch.equal(identity, ordinary)
    ordinary.backward()
    identity.backward()
    assert torch.equal(identity_logits.grad, ordinary_logits.grad)


def test_boundary_v1_marks_only_close_first_answer_and_eos() -> None:
    tokenizer, batch = _batch()
    weights = boundary.boundary_v1_target_weights(
        batch.input_ids,
        batch.labels,
        tokenizer=tokenizer,
        multiplier=4.0,
        attention_mask=batch.attention_mask,
    )
    supervised = batch.labels.ne(IGNORE_INDEX) & batch.attention_mask
    emphasized = weights.eq(4.0)
    assert int(emphasized.sum()) == 3
    assert not bool((weights[~supervised] != 0).any())
    assert bool((weights[supervised & ~emphasized] == 1.0).all())

    close_id = tokenizer.encode("</think>")[0]
    close_positions = torch.nonzero(
        emphasized & batch.input_ids.eq(close_id), as_tuple=False
    )
    eos_positions = torch.nonzero(
        emphasized & batch.input_ids.eq(tokenizer.eos_id), as_tuple=False
    )
    assert close_positions.shape[0] == eos_positions.shape[0] == 1
    close_column = int(close_positions[0, 1])
    eos_column = int(eos_positions[0, 1])
    answer_columns = [
        int(column)
        for column in torch.nonzero(emphasized[0], as_tuple=False).flatten()
        if int(column) not in (close_column, eos_column)
    ]
    assert len(answer_columns) == 1
    answer_column = answer_columns[0]
    assert close_column < answer_column < eos_column
    assert tokenizer.decode([int(batch.input_ids[0, answer_column])]).strip()


def test_boundary_loss_is_exact_normalized_weighted_cross_entropy() -> None:
    tokenizer, batch = _batch()
    logits = _logits(batch, tokenizer.vocab_size)
    weights = boundary.boundary_v1_target_weights(
        batch.input_ids,
        batch.labels,
        tokenizer=tokenizer,
        multiplier=4.0,
        attention_mask=batch.attention_mask,
    )[:, 1:]
    shifted_logits = logits[:, :-1, :]
    shifted_labels = batch.labels[:, 1:]
    losses = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        shifted_labels.reshape(-1),
        reduction="none",
        ignore_index=IGNORE_INDEX,
    ).reshape_as(shifted_labels)
    expected = (losses * weights).sum() / weights.sum()
    actual = boundary.reasoning_exit_sft_loss(
        logits,
        batch.input_ids,
        batch.labels,
        attention_mask=batch.attention_mask,
        tokenizer=tokenizer,
        boundary_multiplier=4.0,
    )
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("multiplier", [True, 0, 0.5, 8.1, math.nan, math.inf])
def test_boundary_multiplier_fails_closed(multiplier: object) -> None:
    tokenizer, batch = _batch()
    with pytest.raises((TypeError, ValueError), match="multiplier"):
        boundary.boundary_v1_target_weights(
            batch.input_ids,
            batch.labels,
            tokenizer=tokenizer,
            multiplier=multiplier,
            attention_mask=batch.attention_mask,
        )


@pytest.mark.parametrize(
    "mutate,message",
    [
        (lambda tokenizer, batch: batch.input_ids.eq(tokenizer.encode("</think>")[0]), "exactly one"),
        (lambda tokenizer, batch: batch.input_ids.eq(tokenizer.encode("<think>")[0]), "exactly one"),
        (lambda tokenizer, batch: batch.input_ids.eq(tokenizer.eos_id), "exactly one EOS"),
    ],
)
def test_boundary_structure_fails_closed(mutate, message: str) -> None:
    tokenizer, batch = _batch()
    selected = mutate(tokenizer, batch) & batch.labels.ne(IGNORE_INDEX)
    batch.labels[selected] = IGNORE_INDEX
    with pytest.raises(ValueError, match=message):
        boundary.boundary_v1_target_weights(
            batch.input_ids,
            batch.labels,
            tokenizer=tokenizer,
            multiplier=4.0,
            attention_mask=batch.attention_mask,
        )


def test_default_off_does_not_require_or_inspect_a_tokenizer() -> None:
    _tokenizer_value, batch = _batch()
    logits = _logits(batch, 512)

    class ExplodingTokenizer:
        def __getattr__(self, name: str):
            raise AssertionError(f"default-off path inspected tokenizer attribute {name}")

    loss = boundary.reasoning_exit_sft_loss(
        logits,
        batch.input_ids,
        batch.labels,
        attention_mask=batch.attention_mask,
        tokenizer=ExplodingTokenizer(),
    )
    assert torch.isfinite(loss)
