"""Hostile tests for pre-treatment external outcome selection."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

import external_strict_c_outcome as outcome


def _test_source(stratum: str) -> str:
    assertions = {
        "one_int_to_int": "assert candidate(1) == 2\nassert candidate(3) == 4",
        "multi_int_to_int": (
            "assert candidate(1, 2) == 3\nassert candidate(4, 5, 6) == 15"
        ),
        "one_int_to_bool": (
            "assert candidate(1) == True\nassert candidate(2) == False"
        ),
        "one_str_to_bool": (
            "assert candidate('a') == True\nassert candidate('b') == False"
        ),
        "one_str_to_int": "assert candidate('a') == 1\nassert candidate('bb') == 2",
        "one_int_list_to_int": (
            "assert candidate([]) == 0\nassert candidate([1, 2]) == 3"
        ),
        "one_int_list_to_bool": (
            "assert candidate([]) == True\nassert candidate([2, 1]) == False"
        ),
        "one_str_to_str": (
            "assert candidate('a') == 'A'\nassert candidate('b') == 'B'"
        ),
    }[stratum]
    return f"def check(candidate):\n    {assertions.replace(chr(10), chr(10) + '    ')}\n"


def _upstream_rows() -> list[dict[str, str]]:
    rows = []
    task_index = 0
    for stratum in outcome.STRATA:
        for _ in range(outcome.CASES_PER_STRATUM):
            task_id = outcome.EXPECTED_SELECTED_TASK_IDS[task_index]
            rows.append({
                "task_id": task_id,
                "prompt": f"prompt for {task_id}",
                "entry_point": f"entry_{task_index}",
                "canonical_solution": f"return {task_index}",
                "test": _test_source(stratum),
            })
            task_index += 1
    return rows


def _v1_certificate() -> dict[str, object]:
    entries = []
    for index, task_id in enumerate(sorted(
        outcome.V1_TASK_IDS, key=lambda value: int(value.split("/")[1])
    )):
        marker = hashlib.sha256(f"v1-marker-{index}".encode()).hexdigest()
        entries.append({
            "upstream_task_id": task_id,
            "source_row_sha256": hashlib.sha256(
                f"v1-row-{index}".encode()
            ).hexdigest(),
            "source_vectors_sha256": hashlib.sha256(
                f"v1-vectors-{index}".encode()
            ).hexdigest(),
            "quadruplet": {
                "testbench": f"/* upstream-vector 000 {marker} */"
            },
        })
    return {
        "benchmark_id": "humaneval-strict-c-v1",
        "case_count": 16,
        "entries": entries,
    }


def _snapshot() -> dict[str, object]:
    return {
        "path": "docs/reports/external-v1.json",
        "byte_length": 10,
        "sha256": outcome.EXTERNAL_V1_CERTIFICATE_SHA256,
    }


def _training(
    rows: list[dict[str, object]] | None = None,
) -> list[tuple[list[dict[str, object]], dict[str, object]]]:
    records = [{"instruction": "unrelated", "response": "unrelated"}]
    if rows is not None:
        records = rows
    payload = repr(records).encode()
    return [(records, {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
        "row_count": len(records),
    })]


def _build(**overrides):
    values = {
        "upstream_rows": _upstream_rows(),
        "external_v1_certificate": _v1_certificate(),
        "external_v1_snapshot": _snapshot(),
        "training_corpora": _training(),
        "selection_parent_revision": "a" * 40,
        "source_relative_path": "docs/reports/outcome/source.json",
    }
    values.update(overrides)
    upstream = values.pop("upstream_rows")
    return outcome.build_selection_documents(upstream, **values)


def test_selection_is_exact_balanced_and_treatment_blind() -> None:
    source, seal = _build()
    assert [row["task_id"] for row in source["rows"]] == list(
        outcome.EXPECTED_SELECTED_TASK_IDS
    )
    assert [item["name"] for item in seal["strata"]] == list(outcome.STRATA)
    assert all(
        len(item["selected_task_ids"]) == outcome.CASES_PER_STRATUM
        for item in seal["strata"]
    )
    assert seal["case_count"] == 16
    assert seal["selected_before_treatment"] is True
    assert seal["model_outputs_used"] is False
    assert seal["treatment_artifacts_used"] is False
    assert seal["disjoint_from_external_v1"] is True
    assert seal["disjoint_from_training"] is True
    assert outcome.validate_source_projection(source) == source


@pytest.mark.parametrize(
    ("stratum", "vectors"),
    [
        ("one_int_to_int", [{"args": [1], "expected": 2}]),
        ("multi_int_to_int", [{"args": [1, 2], "expected": 3}]),
        ("one_int_to_bool", [{"args": [1], "expected": True}]),
        ("one_str_to_bool", [{"args": ["a"], "expected": True}]),
        ("one_str_to_int", [{"args": ["a"], "expected": 1}]),
        ("one_int_list_to_int", [{"args": [[1]], "expected": 1}]),
        ("one_int_list_to_bool", [{"args": [[1]], "expected": True}]),
        ("one_str_to_str", [{"args": ["a"], "expected": "A"}]),
    ],
)
def test_closed_vector_strata(stratum, vectors) -> None:
    assert outcome.vector_stratum(vectors) == stratum


def test_vector_stratum_rejects_mixed_or_extra_shapes() -> None:
    assert outcome.vector_stratum([]) is None
    assert outcome.vector_stratum([
        {"args": [1], "expected": 2},
        {"args": [1], "expected": True},
    ]) is None
    assert outcome.vector_stratum([
        {"args": [1], "expected": 2, "unbound": 3}
    ]) is None


def test_external_v1_vector_overlap_is_removed_before_ranking() -> None:
    rows = [
        {
            "task_id": "HumanEval/200",
            "entry_point": "first",
            "test": "def check(candidate):\n    assert candidate(1) == 2\n",
        },
        {
            "task_id": "HumanEval/201",
            "entry_point": "second",
            "test": "def check(candidate):\n    assert candidate(2) == 3\n",
        },
    ]
    first_vectors = outcome.extract_upstream_vectors(rows[0]["test"])
    forbidden = {outcome.canonical_sha256(first_vectors[0])}
    census, by_stratum, exclusions = outcome._candidate_census(
        rows, forbidden_vector_digests=forbidden
    )
    assert [item["task_id"] for item in census] == ["HumanEval/201"]
    assert [item["task_id"] for item in by_stratum["one_int_to_int"]] == [
        "HumanEval/201"
    ]
    assert exclusions == [{
        "task_id": "HumanEval/200",
        "stratum": "one_int_to_int",
        "source_vector_hit_count": 1,
        "source_vector_hits_sha256": outcome.canonical_sha256(
            sorted(forbidden)
        ),
    }]


def test_selection_rejects_training_contamination() -> None:
    with pytest.raises(ValueError, match="overlaps training"):
        _build(training_corpora=_training([
            {"instruction": "contains HumanEval/46", "response": "x"}
        ]))


def test_selection_rejects_preexisting_treatment_artifact() -> None:
    with pytest.raises(ValueError, match="already exist"):
        _build(tracked_treatment_artifacts=[
            "gem_pipeline/data/reasoning_exit_interface_repair_20260818/x.jsonl"
        ])


def test_selection_rejects_v1_inventory_drift() -> None:
    v1 = _v1_certificate()
    v1["entries"][0]["upstream_task_id"] = "HumanEval/46"
    with pytest.raises(ValueError, match="task inventory differs"):
        _build(external_v1_certificate=v1)


def test_source_projection_rejects_reordering_and_stratum_drift() -> None:
    source, _seal = _build()
    reordered = copy.deepcopy(source)
    reordered["rows"][0], reordered["rows"][1] = (
        reordered["rows"][1],
        reordered["rows"][0],
    )
    with pytest.raises(ValueError, match="task order"):
        outcome.validate_source_projection(reordered)
    drifted = copy.deepcopy(source)
    drifted["rows"][0]["test"] = _test_source("one_str_to_str")
    with pytest.raises(ValueError, match="stratum"):
        outcome.validate_source_projection(drifted)


def test_full_selection_replay_reconstructs_every_field() -> None:
    upstream = _upstream_rows()
    external_v1 = _v1_certificate()
    snapshot = _snapshot()
    training = _training()
    source, seal = outcome.build_selection_documents(
        upstream,
        external_v1_certificate=external_v1,
        external_v1_snapshot=snapshot,
        training_corpora=training,
        selection_parent_revision="a" * 40,
        source_relative_path="docs/reports/outcome/source.json",
    )
    evidence = outcome.validate_selection_documents(
        source,
        seal,
        upstream_rows=upstream,
        external_v1_certificate=external_v1,
        external_v1_snapshot=snapshot,
        training_corpora=training,
        selection_parent_revision="a" * 40,
        source_relative_path="docs/reports/outcome/source.json",
    )
    assert evidence["case_count"] == 16
    assert evidence["training_corpus_count"] == 1

    tampered = copy.deepcopy(seal)
    tampered["eligible_count"] += 1
    with pytest.raises(ValueError, match="seal differs"):
        outcome.validate_selection_documents(
            source,
            tampered,
            upstream_rows=upstream,
            external_v1_certificate=external_v1,
            external_v1_snapshot=snapshot,
            training_corpora=training,
            selection_parent_revision="a" * 40,
            source_relative_path="docs/reports/outcome/source.json",
        )


def test_tracked_selection_bytes_and_git_lineage_are_pinned() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    source, seal, evidence = outcome.load_sealed_selection_artifacts(repo_root)
    assert len(source["rows"]) == 16
    assert seal["selected_task_ids"] == list(outcome.EXPECTED_SELECTED_TASK_IDS)
    assert evidence["source"]["sha256"] == outcome.SEALED_SOURCE_SHA256
    assert (
        evidence["selection_seal"]["sha256"]
        == outcome.SEALED_SELECTION_SHA256
    )
    assert evidence["git_lineage"]["treatment_artifacts_at_parent"] == 0


def test_archive_reader_fails_closed_before_decompression(tmp_path: Path) -> None:
    archive = tmp_path / "HumanEval.jsonl.gz"
    archive.write_bytes(b"not the pinned archive")
    with pytest.raises(ValueError, match="byte length"):
        outcome.read_pinned_humaneval_archive(archive)


def test_publication_is_exact_exclusive_and_nonaliasing(tmp_path: Path) -> None:
    source, seal = _build()
    source_path = tmp_path / "source.json"
    seal_path = tmp_path / "seal.json"
    assert outcome.publish_selection_artifacts(
        source_path, seal_path, source, seal
    ) == (source_path, seal_path)
    assert source_path.read_bytes() == outcome.canonical_json_bytes(source)
    assert seal_path.read_bytes() == outcome.canonical_json_bytes(seal)
    with pytest.raises(FileExistsError, match="overwrite"):
        outcome.publish_selection_artifacts(
            source_path, tmp_path / "other.json", source, seal
        )
    with pytest.raises(ValueError, match="distinct"):
        outcome.publish_selection_artifacts(
            tmp_path / "same.json", tmp_path / "same.json", source, seal
        )
