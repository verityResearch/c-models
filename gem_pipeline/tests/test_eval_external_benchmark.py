"""Evaluator integration tests for the external Strict-C diagnostic packet."""

from __future__ import annotations

import hashlib

import pytest

import evaluate_model


def _args(*extra):
    return evaluate_model.build_arg_parser().parse_args(list(extra))


def test_parser_exposes_external_packet_and_training_bindings():
    args = _args(
        "--external-strict-c-benchmark-certificate", "packet/certificate.json",
        "--external-training-corpus", "inputs/train-a.jsonl",
        "--external-training-corpus", "inputs/train-b.jsonl",
    )

    assert args.external_strict_c_benchmark_certificate == "packet/certificate.json"
    assert args.external_training_corpus == [
        "inputs/train-a.jsonl", "inputs/train-b.jsonl"]


@pytest.mark.parametrize(
    "extra,match",
    [
        ((), "requires --external-training-corpus"),
        (("--limit", "1", "--external-training-corpus", "train.jsonl"),
         "complete external packet"),
        (("--n-per-bucket", "1", "--external-training-corpus", "train.jsonl"),
         "complete external packet"),
        (("--stratified", "--external-training-corpus", "train.jsonl"),
         "complete external packet"),
        (("--unsafe-host-verifier", "--external-training-corpus", "train.jsonl"),
         "sandbox"),
        (("--capability-holdout-v2-manifest", "holdout.json",
          "--external-training-corpus", "train.jsonl"), "mutually exclusive"),
    ],
)
def test_external_mode_rejects_partial_or_competing_evaluation(extra, match):
    args = _args(
        "--external-strict-c-benchmark-certificate", "packet.json", *extra)

    with pytest.raises(SystemExit, match=match):
        evaluate_model.validate_capability_args(args)


def test_training_binding_without_external_packet_is_rejected():
    args = _args("--external-training-corpus", "train.jsonl")

    with pytest.raises(SystemExit, match="require an external benchmark"):
        evaluate_model.validate_capability_args(args)


def test_external_benchmark_wrapper_detaches_rows_and_preserves_non_authority(
    tmp_path, monkeypatch,
):
    certificate = tmp_path / "certificate.json"
    payload = b"external-v1-certificate"
    certificate.write_bytes(payload)
    monkeypatch.setattr(
        evaluate_model, "EXTERNAL_CERTIFICATE_BYTE_LENGTH", len(payload))
    monkeypatch.setattr(
        evaluate_model,
        "EXTERNAL_CERTIFICATE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )
    source_rows = [{
        "case_id": "external-humaneval-003-below-zero",
        "quadruplet": {
            "instruction": "Implement bool f(int x).",
            "code": "bool f(int x) { return x == 0; }",
            "testbench": "int main(void) { return 0; }",
        },
    }]
    evidence = {
        "benchmark_id": "humaneval-strict-c-v1",
        "promotion_authority": False,
        "complete_packet": True,
    }
    monkeypatch.setattr(
        evaluate_model,
        "load_external_strict_c_benchmark",
        lambda _certificate, _training, *, repo_root: (source_rows, evidence),
    )

    rows, descriptor = evaluate_model.load_external_benchmark(
        certificate, ["training.jsonl"], repo_root=tmp_path)

    source_rows[0]["case_id"] = "mutated"
    evidence["promotion_authority"] = True
    assert rows[0]["case_id"] == "external-humaneval-003-below-zero"
    assert descriptor["promotion_authority"] is False
    assert descriptor["complete_packet"] is True
