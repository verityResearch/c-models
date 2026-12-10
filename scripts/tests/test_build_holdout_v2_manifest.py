"""Tests for deterministic holdout-v2 manifest binding."""

from __future__ import annotations

import json
import os
import hashlib

import pytest

import build_holdout_v2_manifest as builder


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _cases_sha(cases):
    encoded = json.dumps(
        cases, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_build_manifest_binds_paths_lengths_rows_and_authorities(tmp_path):
    c_data = tmp_path / "artifacts/c.json"
    e_data = tmp_path / "artifacts/e.json"
    c_training = tmp_path / "artifacts/c.training.json"
    e_training = tmp_path / "artifacts/e.training.jsonl"
    e_diagnostic = tmp_path / "artifacts/e.pilot.json"
    _write(c_data, [{"case_id": "c"}])
    _write(e_data, [{"case_id": "e"}])
    _write(c_training, [{"code": "int f(void) { return 0; }"}])
    e_training.parent.mkdir(parents=True, exist_ok=True)
    e_training.write_text(
        '{"instruction":"i"}\n{"instruction":"j"}\n', encoding="utf-8")
    diagnostic_cases = [{"source_fingerprint": "a" * 64}]
    _write(e_diagnostic, {
        "schema": "english-judge-diagnostic-pilot-v2",
        "non_authoritative": True,
        "cases_sha256": _cases_sha(diagnostic_cases),
        "cases": diagnostic_cases,
    })
    c_sha = hashlib.sha256(c_data.read_bytes()).hexdigest()
    e_sha = hashlib.sha256(e_data.read_bytes()).hexdigest()
    c_training_sha = hashlib.sha256(c_training.read_bytes()).hexdigest()
    e_training_sha = hashlib.sha256(e_training.read_bytes()).hexdigest()
    e_diagnostic_sha = hashlib.sha256(e_diagnostic.read_bytes()).hexdigest()
    c_cert = tmp_path / "artifacts/c.cert.json"
    e_cert = tmp_path / "artifacts/e.cert.json"
    _write(c_cert, {
        "dataset_sha256": c_sha,
        "mutation_catalog": ["a", "b", "c"],
        "training_corpora_sha256": [c_training_sha],
    })
    _write(e_cert, {
        "dataset_sha256": e_sha,
        "evaluation_judge_authority": "judge-authority",
        "training_corpora_sha256": [e_training_sha],
        "diagnostic_exclusions_sha256": [e_diagnostic_sha],
    })

    manifest = builder.build_manifest(
        tmp_path,
        strict_c_dataset=c_data,
        strict_c_certificate=c_cert,
        english_dataset=e_data,
        english_certificate=e_cert,
        strict_c_training_corpora=[c_training],
        english_training_corpora=[e_training],
        english_diagnostic_exclusions=[e_diagnostic],
    )

    assert manifest["strict_c"]["dataset"]["row_count"] == 1
    assert manifest["strict_c"]["dataset"]["byte_length"] == c_data.stat().st_size
    assert manifest["english"]["evaluation_judge_authority"] == "judge-authority"
    assert manifest["english"]["certificate"]["path"] == \
        "artifacts/e.cert.json"
    assert manifest["strict_c"]["training_corpora"][0]["sha256"] == c_training_sha
    assert manifest["english"]["training_corpora"][0]["path"] == \
        "artifacts/e.training.jsonl"
    assert manifest["english"]["diagnostic_exclusions"][0]["sha256"] == \
        e_diagnostic_sha


@pytest.mark.parametrize("reuse_coordinate", [False, True])
def test_build_manifest_binds_and_enforces_diagnostic_source_coordinates(
    tmp_path, reuse_coordinate,
):
    source = {
        "instruction": "Source instruction",
        "thought": "Source thought",
        "response": "Source response",
        "generation": {
            "family_name": "source-family",
            "global_index": 10,
            "complexity": 1,
        },
    }
    source_path = tmp_path / "artifacts/e.sources.json"
    _write(source_path, [source])
    source_sha = _file_sha(source_path)
    coordinate = builder.source_coordinate(source)
    assert coordinate is not None
    cases = [{
        "source_fingerprint": builder.candidate_fingerprint(source),
    }]
    pilot_path = tmp_path / "artifacts/e.pilot.json"
    _write(pilot_path, {
        "schema": "english-thought-judge-diagnostic-pilot-v2",
        "non_authoritative": True,
        "cases_sha256": _cases_sha(cases),
        "cases": cases,
    })
    pilot_sha = _file_sha(pilot_path)
    row_coordinate = coordinate if reuse_coordinate else (
        "holdout-family", 20, 0)
    e_data = tmp_path / "artifacts/e.json"
    _write(e_data, [{
        "case_id": "e",
        "generation": {
            "family_name": row_coordinate[0],
            "global_index": row_coordinate[1],
            "complexity": row_coordinate[2],
        },
        "generator_descriptor": {
            "excluded_diagnostic_source_corpora_sha256": [source_sha],
            "excluded_diagnostic_source_coordinates_sha256":
                builder.source_coordinates_sha256({coordinate}),
        },
    }])
    c_data = tmp_path / "artifacts/c.json"
    c_training = tmp_path / "artifacts/c.training.json"
    e_training = tmp_path / "artifacts/e.training.json"
    _write(c_data, [{"case_id": "c"}])
    _write(c_training, [{"code": "int f(void) { return 0; }"}])
    _write(e_training, [{"instruction": "training"}])
    c_cert = tmp_path / "artifacts/c.cert.json"
    e_cert = tmp_path / "artifacts/e.cert.json"
    _write(c_cert, {
        "dataset_sha256": _file_sha(c_data),
        "mutation_catalog": ["a", "b", "c"],
        "training_corpora_sha256": [_file_sha(c_training)],
    })
    _write(e_cert, {
        "dataset_sha256": _file_sha(e_data),
        "evaluation_judge_authority": "judge-authority",
        "training_corpora_sha256": [_file_sha(e_training)],
        "diagnostic_exclusions_sha256": [pilot_sha],
    })
    kwargs = {
        "strict_c_dataset": c_data,
        "strict_c_certificate": c_cert,
        "english_dataset": e_data,
        "english_certificate": e_cert,
        "strict_c_training_corpora": [c_training],
        "english_training_corpora": [e_training],
        "english_diagnostic_exclusions": [pilot_path],
        "english_diagnostic_source_corpora": [source_path],
    }

    if reuse_coordinate:
        with pytest.raises(ValueError, match="overlaps a diagnostic source coordinate"):
            builder.build_manifest(tmp_path, **kwargs)
    else:
        manifest = builder.build_manifest(tmp_path, **kwargs)
        assert manifest["english"]["diagnostic_source_corpora"][0][
            "sha256"] == source_sha


def test_build_manifest_rejects_stale_certificate(tmp_path):
    for name in ("c.json", "e.json"):
        _write(tmp_path / name, [])
    _write(tmp_path / "c.cert.json", {
        "dataset_sha256": "0" * 64,
        "mutation_catalog": ["a", "b", "c"],
    })
    _write(tmp_path / "e.cert.json", {
        "dataset_sha256": "0" * 64,
        "evaluation_judge_authority": "judge",
    })
    _write(tmp_path / "c.training.json", [{"code": "c"}])
    _write(tmp_path / "e.training.json", [{"instruction": "e"}])
    diagnostic_cases = [{"source_fingerprint": "a" * 64}]
    _write(tmp_path / "e.pilot.json", {
        "schema": "english-judge-diagnostic-pilot-v1",
        "non_authoritative": True,
        "cases_sha256": _cases_sha(diagnostic_cases),
        "cases": diagnostic_cases,
    })

    with pytest.raises(ValueError, match="strict-C certificate"):
        builder.build_manifest(
            tmp_path,
            strict_c_dataset=tmp_path / "c.json",
            strict_c_certificate=tmp_path / "c.cert.json",
            english_dataset=tmp_path / "e.json",
            english_certificate=tmp_path / "e.cert.json",
            strict_c_training_corpora=[tmp_path / "c.training.json"],
            english_training_corpora=[tmp_path / "e.training.json"],
            english_diagnostic_exclusions=[tmp_path / "e.pilot.json"],
        )


def test_build_manifest_rejects_unbound_training_corpus(tmp_path):
    for name in ("c.json", "e.json"):
        _write(tmp_path / name, [])
    _write(tmp_path / "c.training.json", [{"code": "c"}])
    _write(tmp_path / "e.training.json", [{"instruction": "e"}])
    diagnostic_cases = [{"source_fingerprint": "a" * 64}]
    _write(tmp_path / "e.pilot.json", {
        "schema": "english-judge-diagnostic-pilot-v1",
        "non_authoritative": True,
        "cases_sha256": _cases_sha(diagnostic_cases),
        "cases": diagnostic_cases,
    })
    c_sha = hashlib.sha256((tmp_path / "c.json").read_bytes()).hexdigest()
    e_sha = hashlib.sha256((tmp_path / "e.json").read_bytes()).hexdigest()
    e_training_sha = hashlib.sha256(
        (tmp_path / "e.training.json").read_bytes()).hexdigest()
    e_diagnostic_sha = hashlib.sha256(
        (tmp_path / "e.pilot.json").read_bytes()).hexdigest()
    _write(tmp_path / "c.cert.json", {
        "dataset_sha256": c_sha,
        "mutation_catalog": ["a", "b", "c"],
        "training_corpora_sha256": ["0" * 64],
    })
    _write(tmp_path / "e.cert.json", {
        "dataset_sha256": e_sha,
        "evaluation_judge_authority": "judge",
        "training_corpora_sha256": [e_training_sha],
        "diagnostic_exclusions_sha256": [e_diagnostic_sha],
    })

    with pytest.raises(ValueError, match="training corpora"):
        builder.build_manifest(
            tmp_path,
            strict_c_dataset=tmp_path / "c.json",
            strict_c_certificate=tmp_path / "c.cert.json",
            english_dataset=tmp_path / "e.json",
            english_certificate=tmp_path / "e.cert.json",
            strict_c_training_corpora=[tmp_path / "c.training.json"],
            english_training_corpora=[tmp_path / "e.training.json"],
            english_diagnostic_exclusions=[tmp_path / "e.pilot.json"],
        )


def test_build_manifest_rejects_hardlinked_input(tmp_path):
    dataset = tmp_path / "c.json"
    _write(dataset, [{"case_id": "c"}])
    os.link(dataset, tmp_path / "c.alias.json")

    with pytest.raises(ValueError, match="singly-linked"):
        builder.build_manifest(
            tmp_path,
            strict_c_dataset=dataset,
            strict_c_certificate=tmp_path / "missing-c-cert.json",
            english_dataset=tmp_path / "missing-e.json",
            english_certificate=tmp_path / "missing-e-cert.json",
            strict_c_training_corpora=[],
            english_training_corpora=[],
            english_diagnostic_exclusions=[],
        )


def test_builder_rejects_duplicate_json_and_jsonl_keys(tmp_path):
    duplicate_json = tmp_path / "duplicate.json"
    duplicate_json.write_text('{"case_id":"a","case_id":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: case_id"):
        builder.read_regular_json_binding(duplicate_json)

    duplicate_jsonl = tmp_path / "duplicate.jsonl"
    duplicate_jsonl.write_text(
        '{"instruction":"a","instruction":"b"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key: instruction"):
        builder.read_regular_records_binding(duplicate_jsonl)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e9999"])
def test_builder_rejects_nonfinite_json_numbers(tmp_path, number):
    artifact = tmp_path / "nonfinite.json"
    artifact.write_text(f'{{"value":{number}}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON number"):
        builder.read_regular_json_binding(artifact)

    corpus = tmp_path / "nonfinite.jsonl"
    corpus.write_text(f'{{"value":{number}}}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="non-finite JSON number"):
        builder.read_regular_records_binding(corpus)
