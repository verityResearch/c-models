"""Deterministic treatment-source tests for the exit/interface experiment."""

from __future__ import annotations

from collections import Counter

import pytest

import reasoning_exit_interface_data as paired
import reasoning_exit_interface_source as source_builder
from tokenizer import ReasoningTokenizer


def _tokenizer() -> ReasoningTokenizer:
    corpus = [
        "Implement a fresh strict C scalar classification function.",
        "<think>Classify the bounded semantic feature.</think>",
        "bool size_t pointer count NUL output result threshold exact",
        "int long const char return assert include stddef stdbool",
    ] * 96
    return ReasoningTokenizer.train(corpus, vocab_size=768)


def test_treatment_source_is_deterministic_balanced_and_complete() -> None:
    tokenizer = _tokenizer()
    first = source_builder.build_treatment_semantic_source(
        tokenizer=tokenizer,
        seq_len=1152,
    )
    second = source_builder.build_treatment_semantic_source(
        tokenizer=tokenizer,
        seq_len=1152,
    )
    assert paired.canonical_document_bytes(first) == paired.canonical_document_bytes(
        second
    )
    assert paired.validate_semantic_source_document(first) == first
    assert first["source_id"] == "reasoning-exit-interface-treatment-v1"
    assert first["row_count"] == 24
    assert Counter(row["prototype_profile"] for row in first["rows"]) == {
        profile: 4 for profile in paired.PROTOTYPE_PROFILES
    }

    canonical, diverse = paired.materialized_rows(first)
    canonical_tokens = paired.experiment.shifted_supervised_token_count(
        canonical,
        tokenizer=tokenizer,
        seq_len=1152,
        label="treatment canonical",
    )
    diverse_tokens = paired.experiment.shifted_supervised_token_count(
        diverse,
        tokenizer=tokenizer,
        seq_len=1152,
        label="treatment diverse",
    )
    assert canonical_tokens == diverse_tokens
    assert all(len(row["hidden_vectors"]) == 4 for row in first["rows"])
    assert all(
        len({paired.canonical_sha256(vector["semantic_output"]) for vector in row["hidden_vectors"]})
        >= 2
        for row in first["rows"]
    )
    pointer_count = next(
        row for row in first["rows"]
        if row["pair_id"] == "rei-pair-pointer_plus_count-0"
    )
    assert "(void)values" in pointer_count["diverse_interface"]["code"]
    pointer_modular = next(
        row for row in first["rows"]
        if row["pair_id"] == "rei-pair-pointer_plus_count-3"
    )
    assert "size_t feature = count" in pointer_modular["diverse_interface"]["code"]
    assert "++feature" not in pointer_modular["diverse_interface"]["code"]
    nul_rows = {
        row["pair_id"]: row for row in first["rows"]
        if row["prototype_profile"] == "nul_string"
    }
    assert "98U" not in nul_rows["rei-pair-nul_string-1"]["canonical"]["code"]
    assert "109U" not in nul_rows["rei-pair-nul_string-3"]["canonical"]["code"]


def test_treatment_source_uses_fresh_nonpilot_identities() -> None:
    source = source_builder.build_treatment_semantic_source(
        tokenizer=_tokenizer(),
        seq_len=1152,
    )
    serialized = paired.canonical_document_bytes(source).decode("utf-8")
    assert "pilot" not in serialized.casefold()
    assert "HumanEval/" not in serialized
    symbols = {
        row[rendering]["function_symbol"]
        for row in source["rows"]
        for rendering in ("canonical", "diverse_interface")
    }
    assert len(symbols) == 48


@pytest.mark.parametrize("seq_len", [True, 0, 1, 64])
def test_treatment_source_rejects_invalid_or_too_small_context(seq_len: object) -> None:
    with pytest.raises((TypeError, ValueError), match="seq_len"):
        source_builder.build_treatment_semantic_source(
            tokenizer=_tokenizer(),
            seq_len=seq_len,
        )
