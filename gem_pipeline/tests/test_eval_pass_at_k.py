"""Tests for the opt-in, non-authoritative sampled pass@k audit lane."""

import json
import math
import os
import sys

import pytest
import torch


HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))
sys.path.insert(0, GEM)

import evaluate_model  # noqa: E402
from evaluate_model import TrainedModelInterface  # noqa: E402
from pass_at_k import (  # noqa: E402
    build_supplemental_pass_at_k_report,
    estimate_pass_at_k,
)


@pytest.mark.parametrize(
    "n,c,k,expected",
    [
        (10, 0, 1, 0.0),
        (10, 10, 10, 1.0),
        (10, 2, 1, 0.2),
        (10, 2, 5, 1.0 - math.comb(8, 5) / math.comb(10, 5)),
        (4, 1, 2, 0.5),
    ],
)
def test_estimate_pass_at_k_matches_exact_combinatorics(n, c, k, expected):
    assert estimate_pass_at_k(n, c, k) == pytest.approx(expected)


@pytest.mark.parametrize(
    "n,c,k",
    [
        (True, 1, 1),
        (0, 0, 1),
        (3, -1, 1),
        (3, 4, 1),
        (3, 1, 0),
        (3, 1, 4),
    ],
)
def test_estimate_pass_at_k_rejects_malformed_domains(n, c, k):
    with pytest.raises(ValueError):
        estimate_pass_at_k(n, c, k)


def test_pass_at_k_cli_is_default_off_and_derives_standard_supported_k_values():
    parser = evaluate_model.build_arg_parser()

    assert evaluate_model.validate_pass_at_k_args(parser.parse_args([])) is None
    config = evaluate_model.validate_pass_at_k_args(parser.parse_args([
        "--pass-at-k-samples", "20",
    ]))

    assert config == {
        "samples_per_case": 20,
        "k_values": [1, 10],
        "temperature": 0.8,
        "top_k": None,
        "seed": 0,
    }


@pytest.mark.parametrize(
    "extra,match",
    [
        (["--pass-at-k", "1"], "requires --pass-at-k-samples"),
        (["--sample-temperature", "0.7"], "requires --pass-at-k-samples"),
        (["--pass-at-k-samples", "1"], "at least 2"),
        (["--pass-at-k-samples", "4", "--pass-at-k", "5"], "cannot exceed"),
        (["--pass-at-k-samples", "4", "--pass-at-k", "1", "1"], "unique"),
        (["--pass-at-k-samples", "4", "--sample-temperature", "nan"], "finite"),
        (["--pass-at-k-samples", "4", "--sample-top-k", "0"], "positive"),
        (["--pass-at-k-samples", "4", "--sample-seed", "-1"], "non-negative"),
    ],
)
def test_pass_at_k_cli_rejects_ambiguous_or_invalid_sampling(extra, match):
    args = evaluate_model.build_arg_parser().parse_args(extra)
    with pytest.raises(SystemExit, match=match):
        evaluate_model.validate_pass_at_k_args(args)


class _Tokenizer:
    eos_id = 2
    vocab_size = 8

    def encode(self, _text):
        return [1, 1]

    def decode(self, _ids):
        return "answer"


class _CapturingModel:
    def __init__(self):
        self.kwargs = None

    def eval(self):
        return None

    def parameters(self):
        yield torch.zeros(1)

    def generate(self, input_ids, **kwargs):
        self.kwargs = dict(kwargs)
        completion = torch.tensor([[3, 2]], dtype=torch.long)
        return torch.cat([input_ids, completion], dim=1)


def test_sampled_interface_forwards_explicit_decoding_without_changing_default_api():
    model = _CapturingModel()
    interface = TrainedModelInterface(
        model,
        _Tokenizer(),
        greedy=False,
        temperature=0.7,
        top_k=4,
    )

    interface.generate("solve")

    assert model.kwargs == {
        "max_new_tokens": evaluate_model.DEFAULT_MAX_NEW_TOKENS,
        "eos_id": 2,
        "greedy": False,
        "temperature": 0.7,
        "top_k": 4,
    }
    assert interface.truncation_flags == [False]


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"greedy": False, "temperature": float("inf")}, "finite"),
        ({"greedy": False, "temperature": 0.0}, "positive"),
        ({"greedy": False, "top_k": 9}, "vocabulary"),
        ({"greedy": True, "temperature": 0.8}, "greedy interface"),
    ],
)
def test_sampled_interface_rejects_invalid_or_ambiguous_decoding(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TrainedModelInterface(_CapturingModel(), _Tokenizer(), **kwargs)


def _detail(success, *, truncated=False, failure_kind="wrong_output"):
    return {
        "success": success,
        "auditable": True,
        "generated": True,
        "truncated": truncated,
        "model_response": "candidate",
        "verification": {
            "success": success,
            "failure_kind": None if success else failure_kind,
            "errors": [],
        },
    }


def test_sampled_report_groups_case_major_results_and_treats_truncation_as_failure():
    details = [
        _detail(True), _detail(False), _detail(False), _detail(False),
        _detail(True), _detail(True, truncated=True), _detail(True), _detail(False),
    ]
    report = build_supplemental_pass_at_k_report(
        {"total": 8, "details": details},
        [{"case_id": "c-1", "instruction": "one"},
         {"case_id": "c-2", "instruction": "two"}],
        samples_per_case=4,
        k_values=[1, 2],
        sampling={"seed": 7, "temperature": 0.8, "top_k": None},
    )

    assert report["promotion_authority"] is False
    assert report["primary_greedy_authority_unchanged"] is True
    assert report["metric_status"] == "complete"
    assert report["aggregate_pass_at_k"]["1"] == pytest.approx(0.375)
    assert report["aggregate_pass_at_k"]["2"] == pytest.approx(2 / 3)
    assert [row["correct_completions"] for row in report["case_results"]] == [1, 2]
    assert report["case_results"][1]["outcome_counts"]["truncation"] == 1
    assert [row["sample_index"] for row in report["case_results"][0]["details"]] == [
        0, 1, 2, 3,
    ]
    assert all(len(row["case_sha256"]) == 64 for row in report["case_results"])


def test_sampled_report_withholds_aggregate_on_verifier_infrastructure_failure():
    report = build_supplemental_pass_at_k_report(
        {"total": 2, "details": [
            _detail(True),
            _detail(False, failure_kind="sandbox_infrastructure_error"),
        ]},
        [{"case_id": "c-1", "instruction": "one"}],
        samples_per_case=2,
        k_values=[1],
        sampling={"seed": 3, "temperature": 0.8, "top_k": None},
    )

    assert report["metric_status"] == "withheld_incomplete_evidence"
    assert report["aggregate_pass_at_k"] == {}
    assert report["complete_case_count"] == 0
    assert report["case_results"][0]["pass_at_k"] == {}
    assert report["case_results"][0]["outcome_counts"]["verifier_infrastructure"] == 1


def test_sampled_report_rejects_lost_or_misordered_result_cardinality():
    with pytest.raises(ValueError, match="exactly 4 audit details"):
        build_supplemental_pass_at_k_report(
            {"total": 3, "details": [_detail(False)] * 3},
            [{"instruction": "one"}, {"instruction": "two"}],
            samples_per_case=2,
            k_values=[1],
            sampling={"seed": 0, "temperature": 0.8, "top_k": None},
        )


def test_sampled_truncation_binding_requires_every_generated_completion():
    results = {"details": [
        {"generated": True},
        {"generated": False},
        {"generated": True},
    ]}

    evaluate_model.attach_sampled_truncation_diagnostics(
        results, [True, False])

    assert [row["truncated"] for row in results["details"]] == [
        True, False, False,
    ]
    assert results["complete_truncation_evidence"] is True


@pytest.mark.parametrize("flags", [[], [False, False]])
def test_sampled_truncation_binding_rejects_missing_or_extra_flags(flags):
    results = {"details": [{"generated": True}]}

    with pytest.raises(RuntimeError, match="exactly one flag"):
        evaluate_model.attach_sampled_truncation_diagnostics(results, flags)


def test_main_keeps_primary_greedy_result_separate_from_sampled_pass_at_k(
    monkeypatch, tmp_path,
):
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"stub")
    output = tmp_path / "audit.json"
    cases = [
        {"case_id": "c-1", "instruction": "one", "testbench": "tb"},
        {"case_id": "c-2", "instruction": "two", "testbench": "tb"},
    ]
    interfaces = []
    audit_sizes = []
    sampled_seeds = []

    class FakeInterface:
        def __init__(self, _model, _tokenizer, **kwargs):
            self.greedy = kwargs.get("greedy", True)
            self.temperature = kwargs.get("temperature", 1.0)
            self.top_k = kwargs.get("top_k")
            self.device = torch.device("cpu")
            self.truncation_flags = []
            interfaces.append(self)

    class FakeAuditor:
        def __init__(self, model, _verifier):
            self.model = model

        def run_audit(self, rows):
            audit_sizes.append(len(rows))
            self.model.truncation_flags = [False] * len(rows)
            if self.model.greedy:
                details = [_detail(True), _detail(False)]
            else:
                details = [_detail(True), _detail(False), _detail(False), _detail(True)]
            successes = sum(row["success"] for row in details)
            return {
                "total": len(details),
                "auditable": len(details),
                "skipped_no_testbench": 0,
                "success_count": successes,
                "accuracy": successes / len(details),
                "details": details,
            }

    trainer = type("Trainer", (), {
        "model": type("Model", (), {"seq_len": 128})(),
        "reasoning_format": "thought-v1",
    })()
    tokenizer = type("Tokenizer", (), {"vocab_size": 16, "eos_id": 2})()
    monkeypatch.setattr(sys, "argv", [
        "evaluate_model.py",
        "--checkpoint", str(checkpoint),
        "--output", str(output),
        "--pass-at-k-samples", "2",
        "--pass-at-k", "1", "2",
        "--sample-temperature", "0.7",
        "--sample-top-k", "8",
        "--sample-seed", "11",
    ])
    monkeypatch.setattr(evaluate_model, "load_eval_model",
                        lambda *_args, **_kwargs: (trainer, tokenizer))
    monkeypatch.setattr(evaluate_model, "TrainedModelInterface", FakeInterface)
    monkeypatch.setattr(evaluate_model, "make_verifier", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(evaluate_model, "ModelAuditor", FakeAuditor)
    monkeypatch.setattr(evaluate_model, "load_verified_dataset", lambda _path: cases)
    monkeypatch.setattr(evaluate_model.os.path, "exists", lambda _path: True)
    monkeypatch.setattr(evaluate_model.torch, "manual_seed", sampled_seeds.append)

    evaluate_model.main()

    payload = json.loads(output.read_text(encoding="utf-8"))
    assert [interface.greedy for interface in interfaces] == [True, False]
    assert audit_sizes == [2, 4]
    assert sampled_seeds == [11]
    assert payload["success_count"] == 1
    assert payload["accuracy"] == 0.5
    assert payload["supplemental_pass_at_k"]["aggregate_pass_at_k"] == {
        "1": 0.5,
        "2": 1.0,
    }
    assert payload["supplemental_pass_at_k"]["sampling"]["seed"] == 11
