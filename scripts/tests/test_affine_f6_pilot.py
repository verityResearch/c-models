"""Behavioral pins for the authenticated affine Docker pilot."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
SCRIPTS = str(REPO / "scripts")
if SCRIPTS not in sys.path:
    sys.path.insert(0, SCRIPTS)

from audits import affine_f6_pilot as pilot  # noqa: E402


IMAGE = "sha256:" + "a" * 64
POLICY_SHA = "b" * 64
ENV_SHA = "c" * 64
SOURCE_SHA = "d" * 64
GIT_HEAD = "e" * 40


def _candidate(local_index: int, complexity: int) -> dict:
    value = {
        "instruction": f"Implement int f_{local_index}(int seed).",
        "reasoning": "ISO C11 6.5 arithmetic.",
        "code": f"int f_{local_index}(int seed) {{ return seed + {complexity}; }}",
        "testbench": "int main(void) { return 0; }",
        "topic": pilot.TOPIC,
        "candidate": True,
        "verified": False,
        "generation_provenance": {
            "schema": "strict-c-candidate-provenance-v1",
            "mode": "per_family",
            "family_index": pilot.FAMILY_INDEX,
            "local_index": local_index,
            "complexity": complexity,
        },
    }
    return value


def _scope_values():
    contract = {
        "schema": "strict-c-generation-request-v1",
        "family_index": 0,
        "family_module": pilot.FAMILY_MODULE,
        "family_name": pilot.FAMILY_NAME,
        "generation_source_sha256": "1" * 64,
        "per_file": 4,
        "configured_max_candidate_attempts": 0,
        "effective_attempt_stride": 400,
        "allow_structural_saturation": False,
        "auto_complexity": True,
        "starting_complexity": 0,
        "max_complexity": 3,
        "complexity_window": 100,
        "complexity_threshold": 0.02,
        "target_unique_skeletons": 0,
        "max_topic_fraction": 0.0,
        "external_dupe_roots": [],
        "external_skeletons_sha256": pilot.EMPTY_SHA256,
    }
    state = {
        "last_file_index": 1,
        "complexity": 3,
        "unique_skeletons": 4,
        "window": [1],
        "generation_contract_sha256": "2" * 64,
        "candidate_chain_sha256": "3" * 64,
        "structural_state_sha256": "4" * 64,
    }
    provenance = {
        "schema": "strict-c-generation-admission-root-v1",
        "generation_contract_sha256": "2" * 64,
        "generation_source_sha256": "1" * 64,
        "candidate_chain_sha256": "3" * 64,
        "structural_state_sha256": "4" * 64,
        "root_provenance_sha256": "5" * 64,
        "unique_skeletons": 4,
        "shards": [{"index": 1, "rows": 4}],
    }
    rows = []
    for ordinal, (local_index, complexity) in enumerate(pilot.EXPECTED_ROWS):
        candidate = _candidate(local_index, complexity)
        rows.append(
            pilot.RootRow(
                ordinal=ordinal,
                line_number=ordinal + 1,
                row_sha256=pilot._digest_value(candidate),
                candidate=candidate,
            )
        )
    return contract, state, provenance, tuple(rows)


def _fake_root(path: Path) -> pilot.RootSnapshot:
    contract, state, provenance, rows = _scope_values()
    return pilot.RootSnapshot(
        path=path,
        lease=object(),
        validated=object(),
        contract=contract,
        state=state,
        provenance=provenance,
        rows=rows,
        inventory=object(),
    )


class FakeVerifier:
    container_image = IMAGE
    certification_docker_authority = {"socket": "bound"}


def _install_runtime_fakes(monkeypatch, root: pilot.RootSnapshot, verdict):
    @contextlib.contextmanager
    def sealed(_path):
        try:
            yield root
        finally:
            pilot._assert_root_snapshot_current(root)

    monkeypatch.setattr(pilot, "_sealed_affine_root", sealed)
    monkeypatch.setattr(pilot, "_container_residue", lambda: ())
    monkeypatch.setattr(pilot, "_git_head", lambda: GIT_HEAD)
    monkeypatch.setattr(
        pilot.admission,
        "_build_composite_verifier",
        lambda args: (FakeVerifier(), {"policy": "bound"}, POLICY_SHA, ENV_SHA),
    )
    monkeypatch.setattr(
        pilot.admission, "_admission_source_sha256", lambda: SOURCE_SHA
    )
    monkeypatch.setattr(
        pilot.admission,
        "_pin_bound_local_docker_socket",
        lambda authority: os.open(os.devnull, os.O_RDONLY),
    )
    monkeypatch.setattr(pilot, "_capture_dispatch", lambda contract: ((), ()))
    monkeypatch.setattr(pilot, "_assert_runtime_current", lambda **kwargs: None)
    monkeypatch.setattr(pilot, "_assert_root_snapshot_current", lambda root: None)
    monkeypatch.setattr(pilot, "assert_within_budget", lambda quad, family: None)
    monkeypatch.setattr(pilot, "admit_c_quad", verdict)
    monkeypatch.setattr(
        pilot.admission, "_normalized_composite_verification", lambda *a, **k: None
    )
    monkeypatch.setattr(
        pilot.admission,
        "stamp_sample_with_difficulty",
        lambda sample: sample.update({"difficulty": {"alpha_diff": 0.0}}),
    )


def _success_verdict(verifier, quad, require_citation=False):
    assert require_citation is True
    return {
        "admitted": True,
        "verification": {
            "success": True,
            "failure_kind": None,
            "errors": [],
            "execution_attempted": True,
            "layers": {"compilation": True, "execution": True},
            "_completion_nonce": "f" * 32,
        },
        "reasoning": {"passed": True},
        "adequacy": {"passed": True},
        "discrimination": {"conclusive": True, "discriminates": True},
        "discrimination_strength": 4,
    }


def _paths(tmp_path: Path):
    root = tmp_path / "root"
    root.mkdir()
    generation_log = tmp_path / "generation.log"
    generation_log.write_text("generated four rows\n")
    return {
        "root_path": root,
        "generation_log_path": generation_log,
        "envelope_path": tmp_path / "envelope.json",
        "audit_path": tmp_path / "audit.jsonl",
        "report_path": tmp_path / "report.json",
        "container_image": "affine:test",
        "expected_image_id": IMAGE,
    }


def _assert_no_outputs(args):
    for key in ("envelope_path", "audit_path", "report_path"):
        assert not args[key].exists()


def test_exact_affine_scope_accepts_only_four_mapped_tiers():
    values = _scope_values()
    pilot._validate_affine_scope(*values)
    assert [
        (
            row.candidate["generation_provenance"]["local_index"],
            row.candidate["generation_provenance"]["complexity"],
        )
        for row in values[3]
    ] == list(pilot.EXPECTED_ROWS)


@pytest.mark.parametrize(
    ("surface", "mutation"),
    [
        ("contract", lambda value: value.update({"complexity_window": 99})),
        ("state", lambda value: value.update({"complexity": 2})),
        ("provenance", lambda value: value.update({"unique_skeletons": 3})),
        (
            "rows",
            lambda value: value[0].candidate["generation_provenance"].update(
                {"local_index": 401}
            ),
        ),
    ],
)
def test_affine_scope_rejects_contract_state_and_row_drift(surface, mutation):
    contract, state, provenance, rows = _scope_values()
    selected = {
        "contract": contract,
        "state": state,
        "provenance": provenance,
        "rows": list(rows),
    }[surface]
    mutation(selected)
    with pytest.raises(pilot.AffinePilotError):
        pilot._validate_affine_scope(contract, state, provenance, tuple(rows))


def test_self_hash_is_deterministic_and_detects_tampering():
    first = pilot._self_hashed({"schema": "x", "rows": [1, 2]}, "sha256")
    second = pilot._self_hashed({"rows": [1, 2], "schema": "x"}, "sha256")
    assert first == second
    tampered = {**first, "rows": [2, 1]}
    assert tampered["sha256"] != pilot._self_hashed(tampered, "sha256")["sha256"]


def test_atomic_writer_is_no_clobber(tmp_path):
    path = tmp_path / "result.json"
    artifact = pilot._atomic_write_new(path, b"one\n")
    with pytest.raises(FileExistsError):
        pilot._atomic_write_new(path, b"two\n")
    assert path.read_bytes() == b"one\n"
    pilot._assert_published_artifact_current(artifact)


def test_output_paths_must_be_disjoint(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    log = tmp_path / "generation.log"
    log.write_text("log\n")
    shared = tmp_path / "same.json"
    with pytest.raises(pilot.AffinePilotError, match="disjoint"):
        pilot._validate_paths(
            root=root,
            generation_log=log,
            envelope=shared,
            audit=shared,
            report=tmp_path / "report.json",
        )


def test_output_paths_must_stay_outside_generation_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    log = tmp_path / "generation.log"
    log.write_text("log\n")
    with pytest.raises(ValueError, match="outside"):
        pilot._validate_paths(
            root=root,
            generation_log=log,
            envelope=root / "envelope.json",
            audit=tmp_path / "audit.jsonl",
            report=tmp_path / "report.json",
        )


def test_runtime_attestation_rejects_admission_source_drift(monkeypatch):
    monkeypatch.setattr(
        pilot.admission, "_assert_composite_policy_current", lambda *a, **k: None
    )
    monkeypatch.setattr(
        pilot.admission, "_assert_verdict_environment_current", lambda value: None
    )
    monkeypatch.setattr(
        pilot.admission, "_admission_source_sha256", lambda: "9" * 64
    )
    with pytest.raises(pilot.AffinePilotError, match="admission source changed"):
        pilot._assert_runtime_current(
            verifier=FakeVerifier(),
            policy={},
            policy_sha256=POLICY_SHA,
            environment_sha256=ENV_SHA,
            admission_source_sha256=SOURCE_SHA,
            docker_authority={},
            docker_socket_fd=-1,
            git_head=GIT_HEAD,
            runner_sha256="1" * 64,
            registry=(),
            fallback=(),
            generation_source_sha256="2" * 64,
            full_policy=True,
            boundary="test",
        )


def test_preexisting_container_residue_publishes_nothing(monkeypatch, tmp_path):
    args = _paths(tmp_path)
    monkeypatch.setattr(pilot, "_container_residue", lambda: ("vrfc_stale",))
    with pytest.raises(pilot.AffinePilotError, match="residue"):
        pilot.run_pilot(**args)
    _assert_no_outputs(args)


def test_success_publishes_bound_envelope_audit_and_report(monkeypatch, tmp_path):
    args = _paths(tmp_path)
    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), _success_verdict)

    result = pilot.run_pilot(**args)

    report = result["report"]
    assert report["status"] == "complete"
    assert set(report) == {
        "schema",
        "status",
        "scope",
        "bindings",
        "artifacts",
        "summary",
        "rows",
        "report_sha256",
    }
    assert report["summary"]["admitted"] == 4
    assert len(report["rows"]) == 4
    assert report["report_sha256"] == pilot._self_hashed(
        report, "report_sha256"
    )["report_sha256"]
    loaded = pilot.load_verified_dataset(args["envelope_path"])
    assert len(loaded) == 4
    assert all(sample["verified"] is True for sample in loaded)
    audit = [json.loads(line) for line in args["audit_path"].read_text().splitlines()]
    assert len(audit) == 4
    assert [event["source_ordinal"] for event in audit] == [0, 1, 2, 3]
    assert pilot._sha256_file(args["audit_path"]) == result["audit_sha256"]
    assert pilot._sha256_file(args["report_path"]) == result["report_file_sha256"]
    assert pilot._sha256_file(args["envelope_path"]) == result[
        "envelope_file_sha256"
    ]

    with pytest.raises((ValueError, FileExistsError)):
        pilot.run_pilot(**args)


@pytest.mark.parametrize("surface", ["root", "generation_log"])
def test_late_input_drift_rolls_back_every_output(
    monkeypatch, tmp_path, surface
):
    args = _paths(tmp_path)
    root = _fake_root(args["root_path"])
    _install_runtime_fakes(monkeypatch, root, _success_verdict)
    calls = 0

    if surface == "root":
        def assert_current(_root):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise pilot.AffinePilotError("late root drift")

        monkeypatch.setattr(pilot, "_assert_root_snapshot_current", assert_current)
    else:
        def assert_current(_bound, *, label):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise pilot.AffinePilotError("late log drift")

        monkeypatch.setattr(pilot, "_assert_bound_file_current", assert_current)

    with pytest.raises(pilot.AffinePilotError, match="late .* drift"):
        pilot.run_pilot(**args)
    assert calls == 2
    _assert_no_outputs(args)


def test_silent_exit_tamper_cannot_return_a_canonical_set(monkeypatch, tmp_path):
    args = _paths(tmp_path)
    root = _fake_root(args["root_path"])
    _install_runtime_fakes(monkeypatch, root, _success_verdict)
    calls = 0

    def tamper_after_publication(_root):
        nonlocal calls
        calls += 1
        if calls == 2:
            args["envelope_path"].write_bytes(b"tampered\n")

    monkeypatch.setattr(
        pilot, "_assert_root_snapshot_current", tamper_after_publication
    )
    with pytest.raises(pilot.AffinePilotError, match="artifact .* changed"):
        pilot.run_pilot(**args)
    assert calls == 2
    _assert_no_outputs(args)


@pytest.mark.parametrize("failed_artifact", [1, 2])
def test_later_artifact_failure_rolls_back_every_output(
    monkeypatch, tmp_path, failed_artifact
):
    args = _paths(tmp_path)
    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), _success_verdict)
    original = pilot._atomic_write_new
    calls = 0

    def fail_selected(path, content):
        nonlocal calls
        calls += 1
        if calls == failed_artifact:
            raise OSError(f"artifact {failed_artifact} write failed")
        return original(path, content)

    monkeypatch.setattr(pilot, "_atomic_write_new", fail_selected)
    with pytest.raises(OSError, match="write failed"):
        pilot.run_pilot(**args)
    _assert_no_outputs(args)


def test_duplicate_output_key_publishes_nothing(monkeypatch, tmp_path):
    args = _paths(tmp_path)
    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), _success_verdict)
    original = pilot.admission._prepare_composite_candidate

    def duplicate_keys(candidate):
        quad, _source_key, _canonical_key, is_multi_test = original(candidate)
        return quad, "8" * 64, "9" * 64, is_multi_test

    monkeypatch.setattr(
        pilot.admission, "_prepare_composite_candidate", duplicate_keys
    )
    with pytest.raises(pilot.AffinePilotError, match="duplicates"):
        pilot.run_pilot(**args)
    _assert_no_outputs(args)


def test_verifier_exception_reports_residue_and_publishes_nothing(
    monkeypatch, tmp_path
):
    args = _paths(tmp_path)

    def explode(*_args, **_kwargs):
        raise RuntimeError("verifier exploded")

    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), explode)
    residue_checks = iter(((), ("vrfc_leaked",)))
    monkeypatch.setattr(pilot, "_container_residue", lambda: next(residue_checks))
    with pytest.raises(
        pilot.AffinePilotError, match="verifier-container residue remained"
    ) as captured:
        pilot.run_pilot(**args)
    assert isinstance(captured.value.__cause__, RuntimeError)
    assert "verifier exploded" in str(captured.value)
    _assert_no_outputs(args)


@pytest.mark.parametrize(
    "verdict",
    [
        lambda verifier, quad, require_citation=False: {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "forced_edge_infrastructure_error",
                "errors": ["rejected"],
            },
        },
        lambda verifier, quad, require_citation=False: {
            "admitted": True,
            "verification": {
                "success": False,
                "failure_kind": "contradictory",
                "errors": ["bad"],
            },
        },
    ],
)
def test_reject_or_contradictory_verdict_publishes_nothing(
    monkeypatch, tmp_path, verdict
):
    args = _paths(tmp_path)
    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), verdict)
    with pytest.raises((pilot.AffinePilotError, ValueError)):
        pilot.run_pilot(**args)
    _assert_no_outputs(args)


def test_mismatched_immutable_image_publishes_nothing(monkeypatch, tmp_path):
    args = _paths(tmp_path)
    _install_runtime_fakes(monkeypatch, _fake_root(args["root_path"]), _success_verdict)
    FakeVerifier.container_image = "sha256:" + "9" * 64
    try:
        with pytest.raises(pilot.AffinePilotError, match="image mismatch"):
            pilot.run_pilot(**args)
    finally:
        FakeVerifier.container_image = IMAGE
    _assert_no_outputs(args)


def test_parser_rejects_mutable_expected_image_reference():
    parser = pilot.build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            [
                "--generation-root",
                "root",
                "--generation-log",
                "generation.log",
                "--envelope",
                "envelope.json",
                "--audit",
                "audit.jsonl",
                "--report",
                "report.json",
                "--expect-image-id",
                "affine:latest",
            ]
        )
