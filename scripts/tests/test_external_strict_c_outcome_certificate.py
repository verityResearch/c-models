"""Contract tests for complete outcome packet certification."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from external_strict_c_benchmark import read_json_file, snapshot_repo_file
import external_strict_c_outcome as selection
import external_strict_c_outcome_certificate as certificate
import external_strict_c_outcome_packet as packet


REPO_ROOT = Path(__file__).resolve().parents[2]


def _admission(_verifier, _quad, *, require_citation=False):
    assert require_citation is False
    return {
        "admitted": True,
        "verification": {"success": True},
        "adequacy": {"passed": True},
        "discrimination": {"conclusive": True, "discriminates": True},
        "reasoning": {"passed": True},
    }


def _negative(_verifier, _code, _testbench):
    return {
        "success": False,
        "failure_kind": "testbench_rejection",
        "execution_attempted": True,
        "layers": {
            "static_analysis": True,
            "compilation": True,
            "execution": False,
            "fuzzing": None,
        },
    }


def _inputs():
    source, seal, translations, _evidence = (
        packet.load_sealed_translation_artifacts(REPO_ROOT)
    )
    external_v1_path = (
        REPO_ROOT / selection.SEALED_EXTERNAL_V1_SNAPSHOT["path"]
    )
    external_v1 = read_json_file(external_v1_path)
    records = [
        {"instruction": f"unrelated instruction {index}", "response": "unrelated"}
        for index in range(7000)
    ]
    training = [(records, dict(selection.SEALED_TRAINING_CORPORA[0]))]
    snapshots = {
        "source_snapshot": snapshot_repo_file(
            REPO_ROOT / translations["source"]["path"], REPO_ROOT
        ),
        "selection_snapshot": snapshot_repo_file(
            REPO_ROOT / translations["selection_seal"]["path"], REPO_ROOT
        ),
        "translations_snapshot": snapshot_repo_file(
            REPO_ROOT / packet.SEALED_TRANSLATIONS_RELATIVE_PATH, REPO_ROOT
        ),
        "external_v1_snapshot": snapshot_repo_file(
            external_v1_path, REPO_ROOT
        ),
    }
    closure = certificate.outcome_source_closure(REPO_ROOT)
    descriptor = {
        "container_mode": True,
        "unsafe_host_verifier": False,
        "admission_contract": "admit_c_quad_current",
        "negative_control_contract": "compiling_known_bad_semantic_rejection",
        "image_id": "sha256:" + "a" * 64,
        "gcc_version": "gcc 13.3.0",
    }
    return (
        source,
        seal,
        translations,
        external_v1,
        training,
        snapshots,
        closure,
        descriptor,
    )


def test_certificate_build_and_replay_are_complete() -> None:
    (
        source,
        seal,
        translations,
        external_v1,
        training,
        snapshots,
        closure,
        descriptor,
    ) = _inputs()
    built = certificate.build_certificate(
        source,
        seal,
        translations,
        external_v1_certificate=external_v1,
        training_corpora=training,
        source_closure=closure,
        verifier_descriptor=descriptor,
        certification_parent_revision="b" * 40,
        verifier=object(),
        admission_fn=_admission,
        verification_fn=_negative,
        **snapshots,
    )
    rows, evidence = certificate.validate_certificate(
        built,
        source,
        seal,
        translations,
        external_v1_certificate=external_v1,
        training_corpora=training,
        source_closure=closure,
        **snapshots,
    )
    assert len(rows) == 16
    assert evidence["complete_packet"] is True
    assert built["sealed_before_treatment"] is True
    assert built["model_visible_fields"] == ["instruction"]
    assert all(
        entry["reference_admission"]["admitted"] is True
        and entry["negative_control"]["failure_kind"] == "testbench_rejection"
        for entry in built["entries"]
    )

    drifted = copy.deepcopy(built)
    drifted["entries"][0]["function"] = "wrong"
    with pytest.raises(ValueError, match="differs from replay"):
        certificate.validate_certificate(
            drifted,
            source,
            seal,
            translations,
            external_v1_certificate=external_v1,
            training_corpora=training,
            source_closure=closure,
            **snapshots,
        )


def test_certificate_rejects_noncontainer_descriptor() -> None:
    values = list(_inputs())
    descriptor = dict(values[-1])
    descriptor["container_mode"] = False
    values[-1] = descriptor
    (
        source,
        seal,
        translations,
        external_v1,
        training,
        snapshots,
        closure,
        descriptor,
    ) = values
    with pytest.raises(ValueError, match="GCC-13 Docker lane"):
        certificate.build_certificate(
            source,
            seal,
            translations,
            external_v1_certificate=external_v1,
            training_corpora=training,
            source_closure=closure,
            verifier_descriptor=descriptor,
            certification_parent_revision="b" * 40,
            verifier=object(),
            admission_fn=_admission,
            verification_fn=_negative,
            **snapshots,
        )
