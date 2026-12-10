import copy
import json
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

import evaluate_axis_b_preferences as evaluator
from axis_b_phase5_ab import derive_grouped_artifacts
from evaluate_axis_b_preferences import (
    summarize_by_mode,
    summarize_margins,
    validate_holdout_manifest,
)
import validity_breadth_matrix as validity_matrix


class _Tokenizer:
    @staticmethod
    def encode(text):
        return list(text)


class _RepairTokenizer:
    has_native_think_tokens = True

    @staticmethod
    def encode(text):
        return text.split()


def _fixture():
    pairs = [{"prompt": "p", "chosen": "good", "rejected": "bad"}]
    pair_bytes = (json.dumps(pairs[0], sort_keys=True) + "\n").encode()
    import hashlib
    manifest = {
        "schema": "axis-b-phase5-holdout-v1",
        "output_sha256": hashlib.sha256(pair_bytes).hexdigest(),
        "pair_count": 1,
        "accepted_provenance": [
            {"topic": 1, "idx": 0, "tier": 0, "mode": "off_by_one"}],
        "token_budget_binding": {
            "tokenizer_sha256": "a" * 64,
            "max_tokens": 32,
            "max_accepted_tokens": 5,
        },
        "derivation": {"kind": "axis_b_phase5_grouped_split_v1"},
    }
    return pairs, pair_bytes, manifest


@pytest.fixture(scope="module")
def repair_ready_fixture():
    modes = validity_matrix.FAILURE_MODES
    group_modes = []
    for group in range(36):
        primary = modes[group // validity_matrix.REPAIRS_PER_MODE]
        secondary = modes[(modes.index(primary) + 1) % len(modes)]
        group_modes.append((primary, secondary))
    group_modes.append(tuple(modes[:4]))
    for group in range(37, 42):
        start = group % len(modes)
        group_modes.append(tuple(
            modes[(start + offset) % len(modes)] for offset in range(3)))
    for group in range(42, 48):
        group_modes.append((
            modes[group - 42], modes[(group - 41) % len(modes)]))

    pairs = []
    provenance = []
    for group, selected_modes in enumerate(group_modes):
        for mode_index, mode in enumerate(selected_modes):
            reference = f"int f_{group}(int x) {{ return x + {group + 1}; }}"
            rejected = f"int f_{group}(int x) {{ return x - {mode_index + 1}; }}"
            pairs.append({
                "prompt": f"Implement int f_{group}(int x).",
                "chosen": f"<think>valid</think>\n{reference}",
                "rejected": f"<think>invalid</think>\n{rejected}",
            })
            provenance.append({
                "topic": 100 + group,
                "idx": 0,
                "tier": 0,
                "mode": mode,
            })
    tokenizer = _RepairTokenizer()
    parent = {
        "output_sha256": "a" * 64,
        "accepted_provenance": provenance,
        "token_budget_binding": {
            "tokenizer": "tok.json",
            "tokenizer_sha256": "b" * 64,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": 3072,
            "headroom": 32,
            "max_tokens": 3040,
            "max_accepted_tokens": 10,
        },
        "source_bindings": {
            "files": {"generator.py": "c" * 64},
            "aggregate_sha256": "d" * 64,
        },
    }
    derived = derive_grouped_artifacts(
        pairs,
        parent,
        parent_manifest_sha256="e" * 64,
        tokenizer=tokenizer,
        fraction=0.2,
        seed=0,
        repair_ready=True,
        tokenizer_sha256="b" * 64,
        seq_len=3072,
    )
    return derived, tokenizer


@pytest.mark.parametrize(("raw", "message"), [
    (
        '{"prompt":"first","prompt":"last","chosen":"good",'
        '"rejected":"bad"}\n',
        "duplicate JSON key.*prompt",
    ),
    (
        '{"prompt":"p","chosen":"good","rejected":"bad",'
        '"future":NaN}\n',
        "non-finite JSON number.*NaN",
    ),
    (
        '{"prompt":"p","chosen":"good","rejected":"bad",'
        '"future":1e999}\n',
        "non-finite JSON number.*1e999",
    ),
])
def test_held_jsonl_rejects_ambiguous_json(raw, message):
    with pytest.raises(ValueError, match=message):
        evaluator._load_jsonl(raw.encode("utf-8"))


def test_evaluation_publication_rejects_nonfinite_output(tmp_path):
    output = tmp_path / "evaluation.json"

    with pytest.raises(ValueError, match="Out of range float values"):
        evaluator._publish_exclusive(output, {"margin": float("nan")})

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_holdout_manifest_replays_exact_budget_and_provenance():
    pairs, pair_bytes, manifest = _fixture()
    provenance = validate_holdout_manifest(
        manifest, pair_bytes=pair_bytes, pairs=pairs,
        tokenizer_sha256="a" * 64, tokenizer=_Tokenizer(), token_budget=32)
    assert provenance == manifest["accepted_provenance"]


def test_holdout_manifest_accepts_current_repair_ready_derivation(
        repair_ready_fixture):
    derived, tokenizer = repair_ready_fixture
    manifest = derived["holdout_manifest"]
    provenance = validate_holdout_manifest(
        manifest,
        pair_bytes=derived["holdout_bytes"],
        pairs=derived["holdout_pairs"],
        tokenizer_sha256="b" * 64,
        tokenizer=tokenizer,
        token_budget=3040,
    )
    assert provenance == manifest["accepted_provenance"]


@pytest.mark.parametrize(("path", "value", "message"), [
    (("derivation", "split", "schema"), "axis-b-grouped-split-v1",
     "split contract"),
    (("derivation", "split", "repair_selection", "tokenizer_sha256"),
     "f" * 64, "selection contract"),
    (("derivation", "split", "repair_selection", "selected_group_ids", 0),
     "f" * 64, "selected identities"),
    (("derivation", "split", "repair_selection", "selected_case_ids", 0),
     [], "selected identities are malformed"),
    (("derivation", "split", "repair_selection", "parent_pool_audit",
      "matrix_ready"), False, "readiness"),
])
def test_holdout_manifest_rejects_stale_repair_ready_bindings(
        repair_ready_fixture, path, value, message):
    derived, tokenizer = repair_ready_fixture
    manifest = copy.deepcopy(derived["holdout_manifest"])
    target = manifest
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(ValueError, match=message):
        validate_holdout_manifest(
            manifest,
            pair_bytes=derived["holdout_bytes"],
            pairs=derived["holdout_pairs"],
            tokenizer_sha256="b" * 64,
            tokenizer=tokenizer,
            token_budget=3040,
        )


def test_holdout_manifest_rejects_repair_ready_provenance_alias(
        repair_ready_fixture):
    derived, tokenizer = repair_ready_fixture
    manifest = copy.deepcopy(derived["holdout_manifest"])
    manifest["accepted_provenance"][1] = copy.deepcopy(
        manifest["accepted_provenance"][0])
    with pytest.raises(ValueError, match="provenance contains duplicates"):
        validate_holdout_manifest(
            manifest,
            pair_bytes=derived["holdout_bytes"],
            pairs=derived["holdout_pairs"],
            tokenizer_sha256="b" * 64,
            tokenizer=tokenizer,
            token_budget=3040,
        )


@pytest.mark.parametrize(("field", "value", "message"), [
    ("output_sha256", "0" * 64, "output digest"),
    ("pair_count", 2, "pair count"),
    ("accepted_provenance", [], "provenance"),
])
def test_holdout_manifest_rejects_stale_bindings(field, value, message):
    pairs, pair_bytes, manifest = _fixture()
    manifest[field] = value
    with pytest.raises(ValueError, match=message):
        validate_holdout_manifest(
            manifest, pair_bytes=pair_bytes, pairs=pairs,
            tokenizer_sha256="a" * 64, tokenizer=_Tokenizer(), token_budget=32)


def test_margin_summary_reports_accuracy_ties_and_extrema():
    summary = summarize_margins([
        {"margin": 0.5}, {"margin": -0.25}, {"margin": 0.0},
    ])
    assert summary == {
        "pairs": 3,
        "chosen_wins": 1,
        "ties": 1,
        "preference_accuracy": 1 / 3,
        "mean_margin": pytest.approx(1 / 12),
        "min_margin": -0.25,
        "max_margin": 0.5,
    }


def test_mode_summary_keeps_sparse_failure_classes_visible():
    summary = summarize_by_mode([
        {"margin": 0.5, "provenance": {"mode": "off_by_one"}},
        {"margin": -0.25, "provenance": {"mode": "signed_overflow"}},
        {"margin": 0.25, "provenance": {"mode": "off_by_one"}},
    ])
    assert list(summary) == ["off_by_one", "signed_overflow"]
    assert summary["off_by_one"]["pairs"] == 2
    assert summary["off_by_one"]["preference_accuracy"] == 1.0
    assert summary["signed_overflow"]["preference_accuracy"] == 0.0


def test_holdout_manifest_rejects_malformed_mode_provenance():
    pairs, pair_bytes, manifest = _fixture()
    manifest["accepted_provenance"][0]["mode"] = ""
    with pytest.raises(ValueError, match="provenance row 1"):
        validate_holdout_manifest(
            manifest, pair_bytes=pair_bytes, pairs=pairs,
            tokenizer_sha256="a" * 64, tokenizer=_Tokenizer(), token_budget=32)


def test_evaluator_requires_bound_cublas_environment(monkeypatch):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with pytest.raises(RuntimeError, match="CUBLAS_WORKSPACE_CONFIG=:4096:8"):
        evaluator.main([
            "--checkpoint", "checkpoint.pt", "--tokenizer", "tokenizer.json",
            "--pairs", "pairs.jsonl", "--manifest", "manifest.json",
            "--output", "report.json",
        ])
