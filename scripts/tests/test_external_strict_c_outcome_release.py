"""Post-seal byte and lineage tests for the external outcome certificate."""

from __future__ import annotations

from pathlib import Path

import external_strict_c_outcome_release as release
import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_tracked_certificate_bytes_evidence_and_lineage_are_pinned() -> None:
    certificate, evidence = release.load_sealed_certificate_artifact(REPO_ROOT)
    assert certificate["case_count"] == 16
    assert len(certificate["entries"]) == 16
    assert evidence["certificate"]["sha256"] == release.CERTIFICATE_SHA256
    assert evidence["git_lineage"] == {
        "artifact_revision": release.CERTIFICATE_ARTIFACT_REVISION,
        "parent_revision": release.CERTIFICATION_PARENT_REVISION,
        "isolated_addition": release.CERTIFICATE_RELATIVE_PATH,
        "source_files_replayed": 19,
        "treatment_artifacts_at_parent": 0,
    }
    assert all(
        entry["reference_admission"]["admitted"] is True
        and entry["negative_control"]["failure_kind"]
        == "testbench_rejection"
        for entry in certificate["entries"]
    )


def test_evaluation_interface_join_adds_sealed_prototype_without_aliasing() -> None:
    rows = [{
        "case_id": "outcome-one",
        "function": "outcome_f",
        "quadruplet": {"instruction": "Implement outcome_f."},
    }]
    translations = {"cases": [{
        "case_id": "outcome-one",
        "function": "outcome_f",
        "prototype": "int outcome_f(int value);",
    }]}

    joined = release._attach_evaluation_interfaces(rows, translations)

    assert joined[0]["prototype"] == "int outcome_f(int value);"
    joined[0]["quadruplet"]["instruction"] = "changed"
    assert rows[0]["quadruplet"]["instruction"] == "Implement outcome_f."


@pytest.mark.parametrize(
    "rows,translations,match",
    [
        ([], {"cases": [{"case_id": "x", "function": "f", "prototype": "int f(void);"}]},
         "cover every row"),
        ([{"case_id": "x", "function": "g"}],
         {"cases": [{"case_id": "x", "function": "f", "prototype": "int f(void);"}]},
         "function drifted"),
        ([{"case_id": "x", "function": "f"}, {"case_id": "x", "function": "f"}],
         {"cases": [
             {"case_id": "x", "function": "f", "prototype": "int f(void);"},
             {"case_id": "y", "function": "g", "prototype": "int g(void);"},
         ]}, "interface is unbound"),
    ],
)
def test_evaluation_interface_join_fails_closed(rows, translations, match) -> None:
    with pytest.raises(ValueError, match=match):
        release._attach_evaluation_interfaces(rows, translations)


def test_packet_replay_uses_authenticated_certificate_closure(
    tmp_path, monkeypatch,
) -> None:
    certificate = {
        "source_closure": {
            "aggregate_sha256": "a" * 64,
            "files": {"sealed.py": "b" * 64},
        },
    }
    translations = {
        "source": {"path": "source.json"},
        "selection_seal": {"path": "selection.json"},
        "cases": [{
            "case_id": "outcome-one",
            "function": "outcome_f",
            "prototype": "int outcome_f(void);",
        }],
    }
    captured = {}
    monkeypatch.setattr(
        release,
        "load_sealed_certificate_artifact",
        lambda _root: (certificate, {"certificate": {}, "git_lineage": {}}),
    )
    monkeypatch.setattr(
        release,
        "load_sealed_translation_artifacts",
        lambda _root: ({}, {}, translations, {}),
    )
    monkeypatch.setattr(
        release,
        "snapshot_repo_file",
        lambda path, root: {"path": str(path), "byte_length": 1, "sha256": "c" * 64},
    )
    monkeypatch.setattr(release, "read_json_file", lambda _path: {})
    monkeypatch.setattr(
        release,
        "read_training_corpus",
        lambda _path: ([], {"sha256": "d" * 64, "byte_length": 1, "row_count": 1}),
    )

    def fake_validate(_certificate, _source, _seal, _translations, **kwargs):
        captured["closure"] = kwargs["source_closure"]
        kwargs["source_closure"]["files"]["sealed.py"] = "changed"
        return ([{
            "case_id": "outcome-one",
            "function": "outcome_f",
            "quadruplet": {"code": "int outcome_f(void) { return 0; }"},
        }], {"complete": True})

    monkeypatch.setattr(release, "validate_certificate", fake_validate)

    rows, _evidence = release.load_external_strict_c_outcome_packet(
        [tmp_path / "training.jsonl"], repo_root=tmp_path)

    assert rows[0]["prototype"] == "int outcome_f(void);"
    assert captured["closure"]["aggregate_sha256"] == "a" * 64
    assert certificate["source_closure"]["files"]["sealed.py"] == "b" * 64
