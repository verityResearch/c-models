from pathlib import Path

import pytest

from audits import validate_axis_b_chain as validator


def _patch_certificate_replay(monkeypatch, *, reconciliation):
    policy = {"profile": "test-reconciliation-policy"}
    context = {"schema": "test-context"}
    entries = {"axis-b-test": {"case_id": "axis-b-test"}}
    observed = {}

    monkeypatch.setattr(
        validator.repairs,
        "_certification_precommit",
        lambda rows, quads: {"aggregate_sha256": "a" * 64},
    )
    monkeypatch.setattr(
        validator.repairs,
        "_certification_reconciliation_policy",
        lambda digest: policy,
    )

    def certification_context(**kwargs):
        observed["context_kwargs"] = kwargs
        return context

    monkeypatch.setattr(
        validator.repairs, "_certification_context", certification_context)
    monkeypatch.setattr(
        validator.repairs,
        "_validate_certification_context",
        lambda certificate, expected: "b" * 64,
    )
    monkeypatch.setattr(
        validator.repairs,
        "_certificate_entries",
        lambda certificate, rows, quads, **kwargs: entries,
    )
    monkeypatch.setattr(
        validator.repairs,
        "_validate_certificate_reconciliation",
        reconciliation,
    )
    return policy, entries, observed


def test_repository_root_is_bound_to_validator_location():
    assert validator.ROOT == Path(__file__).resolve().parents[2]


def test_certificate_replay_binds_policy_and_opens_reconciliation(monkeypatch):
    opened = {}

    def open_reconciliation(value, rows, quads, entries, **kwargs):
        opened.update({
            "value": value,
            "rows": rows,
            "quads": quads,
            "entries": entries,
            "context_sha256": kwargs["certification_context_sha256"],
        })

    policy, expected_entries, observed = _patch_certificate_replay(
        monkeypatch, reconciliation=open_reconciliation)
    held_rows = [{"provenance": {"topic": 75, "idx": 0, "tier": 2}}]
    reconciliation = {"profile": "sealed-test-evidence"}
    certificate = {"infrastructure_reconciliation": reconciliation}

    groups, quads, context_sha256, entries = \
        validator.validate_certificate_evidence(
            certificate=certificate,
            held_rows=held_rows,
            parent_output_sha256="1" * 64,
            parent_manifest_sha256="2" * 64,
            holdout_sha256="3" * 64,
            holdout_manifest_sha256="4" * 64,
            implementation={},
            verifier={},
            reconstruct=lambda group: {"group": list(group)},
        )

    assert groups == [(75, 0, 2)]
    assert quads == {(75, 0, 2): {"group": [75, 0, 2]}}
    assert context_sha256 == "b" * 64
    assert entries is expected_entries
    assert observed["context_kwargs"]["reconciliation_policy"] is policy
    assert opened == {
        "value": reconciliation,
        "rows": held_rows,
        "quads": quads,
        "entries": expected_entries,
        "context_sha256": "b" * 64,
    }


def test_certificate_replay_fails_closed_on_reconciliation_rejection(
        monkeypatch):
    def reject_reconciliation(*args, **kwargs):
        raise ValueError("forged retry evidence")

    _patch_certificate_replay(
        monkeypatch, reconciliation=reject_reconciliation)

    with pytest.raises(ValueError, match="forged retry evidence"):
        validator.validate_certificate_evidence(
            certificate={"infrastructure_reconciliation": {}},
            held_rows=[{
                "provenance": {"topic": 75, "idx": 0, "tier": 2},
            }],
            parent_output_sha256="1" * 64,
            parent_manifest_sha256="2" * 64,
            holdout_sha256="3" * 64,
            holdout_manifest_sha256="4" * 64,
            implementation={},
            verifier={},
            reconstruct=lambda group: {"group": list(group)},
        )
