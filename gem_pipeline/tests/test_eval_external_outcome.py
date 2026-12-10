"""Evaluator integration tests for the sealed Strict-C outcome packet."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

import evaluate_model


def _args(*extra):
    return evaluate_model.build_arg_parser().parse_args(list(extra))


def test_parser_exposes_sealed_outcome_and_training_bindings():
    args = _args(
        "--external-strict-c-outcome-certificate", "packet/outcome.json",
        "--external-training-corpus", "inputs/legacy.jsonl",
    )

    assert args.external_strict_c_outcome_certificate == "packet/outcome.json"
    assert args.external_training_corpus == ["inputs/legacy.jsonl"]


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
        (("--pass-at-k-samples", "2", "--external-training-corpus", "train.jsonl"),
         "precommitted greedy result"),
        (("--external-strict-c-benchmark-certificate", "v1.json",
          "--external-training-corpus", "train.jsonl"), "mutually exclusive"),
        (("--capability-holdout-v2-manifest", "holdout.json",
          "--external-training-corpus", "train.jsonl"), "mutually exclusive"),
    ],
)
def test_outcome_mode_rejects_partial_competing_or_sampled_evaluation(extra, match):
    args = _args(
        "--external-strict-c-outcome-certificate", "outcome.json", *extra)

    with pytest.raises(SystemExit, match=match):
        evaluate_model.validate_capability_args(args)


def test_outcome_loader_binds_supplied_copy_and_detaches_rows(
    tmp_path, monkeypatch,
):
    certificate = tmp_path / "outcome.json"
    payload = b"sealed-outcome-certificate"
    certificate.write_bytes(payload)
    source_rows = [
        {
            "case_id": f"outcome-{index:02d}",
            "function": f"outcome_f_{index}",
            "prototype": f"int outcome_f_{index}(int value);",
            "quadruplet": {
                "instruction": f"Implement outcome_f_{index}.",
                "code": f"int outcome_f_{index}(int value) {{ return value; }}",
            },
        }
        for index in range(16)
    ]
    source_evidence = {"git_lineage": {"artifact_revision": "1" * 40}}
    calls = []

    monkeypatch.setattr(
        evaluate_model, "OUTCOME_CERTIFICATE_BYTE_LENGTH", len(payload))
    monkeypatch.setattr(
        evaluate_model,
        "OUTCOME_CERTIFICATE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )

    def fake_loader(training, *, repo_root):
        calls.append((list(training), repo_root))
        return source_rows, source_evidence

    monkeypatch.setattr(
        evaluate_model, "load_external_strict_c_outcome_packet", fake_loader)

    rows, descriptor = evaluate_model.load_external_outcome(
        certificate,
        ["legacy.jsonl"],
        repo_root=tmp_path,
    )

    assert calls == [(["legacy.jsonl"], tmp_path.resolve())]
    assert descriptor["certificate_sha256"] == hashlib.sha256(payload).hexdigest()
    assert descriptor["case_count"] == 16
    assert descriptor["complete_packet"] is True
    assert descriptor["diagnostic_only"] is True
    assert descriptor["capability_authority"] is False
    assert descriptor["promotion_authority"] is False
    assert descriptor["causal_process_credit"] is False
    rows[0]["quadruplet"]["instruction"] = "mutated"
    descriptor["release_replay"]["git_lineage"]["artifact_revision"] = "2" * 40
    assert source_rows[0]["quadruplet"]["instruction"] != "mutated"
    assert source_evidence["git_lineage"]["artifact_revision"] == "1" * 40


def test_outcome_loader_rejects_unpinned_or_incomplete_interfaces(
    tmp_path, monkeypatch,
):
    certificate = tmp_path / "outcome.json"
    certificate.write_bytes(b"wrong")
    with pytest.raises(RuntimeError, match="sealed byte pin"):
        evaluate_model.load_external_outcome(
            certificate, ["legacy.jsonl"], repo_root=tmp_path)

    payload = b"right"
    certificate.write_bytes(payload)
    monkeypatch.setattr(
        evaluate_model, "OUTCOME_CERTIFICATE_BYTE_LENGTH", len(payload))
    monkeypatch.setattr(
        evaluate_model,
        "OUTCOME_CERTIFICATE_SHA256",
        hashlib.sha256(payload).hexdigest(),
    )
    monkeypatch.setattr(
        evaluate_model,
        "load_external_strict_c_outcome_packet",
        lambda _training, *, repo_root: ([{
            "case_id": "only-one",
            "function": "f",
            "prototype": "int f(void);",
            "quadruplet": {"code": "int f(void) { return 0; }"},
        }], {}),
    )
    with pytest.raises(RuntimeError, match="every bound interface"):
        evaluate_model.load_external_outcome(
            certificate, ["legacy.jsonl"], repo_root=tmp_path)


def test_sealed_outcome_auditor_enforces_no_rescue_policy():
    class Model:
        pass

    class Verifier:
        pass

    auditor = evaluate_model.make_model_auditor(
        Model(), Verifier(), governed_interface=True)

    assert auditor.extract_later_code is False
    assert auditor.enforce_declared_interface is True
    with pytest.raises(TypeError, match="governed_interface must be a boolean"):
        evaluate_model.make_model_auditor(
            Model(), Verifier(), governed_interface=1)


def test_reference_interface_binding_uses_last_admitted_definition():
    rows = [{
        "case_id": "case-one",
        "quadruplet": {
            "code": (
                "static int helper(int x) { return x; }\n"
                "long target(int value) { return helper(value); }"
            ),
        },
    }]

    bound = evaluate_model.bind_expected_interfaces(rows, label="test packet")

    assert bound[0]["function"] == "target"
    assert bound[0]["prototype"] == "long target(int value);"
    assert "function" not in rows[0]
    hostile = [dict(bound[0])]
    hostile[0]["function"] = "other"
    with pytest.raises(RuntimeError, match="target symbol drifted"):
        evaluate_model.bind_expected_interfaces(hostile, label="test packet")


def test_protected_holdout_loader_binds_copy_and_is_non_authoritative(
    tmp_path, monkeypatch,
):
    certificate = tmp_path / "strict-c.cert.json"
    payload = b"protected-certificate"
    certificate.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    rows = [{
        "case_id": "protected-one",
        "quadruplet": {
            "instruction": "Implement int protected_f(int value).",
            "code": "int protected_f(int value) { return value; }",
            "testbench": "int main(void) { return 0; }",
        },
    }]
    catalog = SimpleNamespace(row_count=1)
    monkeypatch.setattr(
        evaluate_model, "PINNED_HOLDOUT_CERTIFICATE_SHA256", digest)
    monkeypatch.setattr(
        evaluate_model,
        "load_canonical_strict_c_holdout_rows",
        lambda: (rows, catalog),
    )

    loaded, descriptor = evaluate_model.load_protected_strict_c_holdout(
        certificate)

    assert loaded[0]["function"] == "protected_f"
    assert descriptor["certificate_sha256"] == digest
    assert descriptor["complete_holdout"] is True
    assert descriptor["hard_nonregression"] is True
    assert descriptor["capability_authority"] is False
    assert descriptor["promotion_authority"] is False


def test_protected_holdout_and_governed_v1_reject_shortcuts():
    protected = _args(
        "--protected-strict-c-holdout-certificate", "strict-c.cert.json",
        "--limit", "1",
    )
    with pytest.raises(SystemExit, match="complete 100-row lane"):
        evaluate_model.validate_capability_args(protected)

    governed_v1 = _args(
        "--external-strict-c-benchmark-certificate", "v1.json",
        "--external-training-corpus", "legacy.jsonl",
        "--reasoning-exit-interface-contract",
        "--pass-at-k-samples", "2",
    )
    with pytest.raises(SystemExit, match="precommitted greedy result"):
        evaluate_model.validate_capability_args(governed_v1)


def test_declared_interface_taxonomy_keeps_required_axes_separate():
    results = {"details": [
        {
            "reasoning_envelope": {
                "present": True, "valid": True, "closed": True,
                "status": "valid",
            },
            "answer_extraction": {"later_code_extraction": False},
            "declared_interface": {
                "declared_symbol_adheres": True,
                "prototype_adheres": True,
            },
        },
        {
            "reasoning_envelope": {
                "present": True, "valid": True, "closed": True,
                "status": "valid",
            },
            "answer_extraction": {"later_code_extraction": True},
            "declared_interface": {
                "declared_symbol_adheres": True,
                "prototype_adheres": False,
            },
        },
        {
            "reasoning_envelope": {
                "present": True, "valid": False, "closed": False,
                "status": "unclosed",
            },
        },
    ]}

    counts = evaluate_model.attach_declared_interface_taxonomy(results)

    assert counts == {
        "valid_envelope": 2,
        "invalid_envelope": 1,
        "declared_symbol_adheres": 2,
        "declared_symbol_mismatch": 1,
        "prototype_adheres": 1,
        "prototype_mismatch": 2,
        "forbidden_later_code_extraction": 1,
    }


def test_declared_interface_taxonomy_rejects_impossible_prototype_pass():
    results = {"details": [{
        "reasoning_envelope": {
            "present": True, "valid": True, "closed": True, "status": "valid",
        },
        "declared_interface": {
            "declared_symbol_adheres": False,
            "prototype_adheres": True,
        },
    }]}

    with pytest.raises(RuntimeError, match="cannot pass"):
        evaluate_model.attach_declared_interface_taxonomy(results)
