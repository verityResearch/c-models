"""Tests for diagnostic-pilot and stable-coordinate exclusion helpers."""

from __future__ import annotations

import builtins
import copy
import importlib.util
import json
import sys

import pytest

import english_diagnostic_exclusions as exclusions


def _pilot(schema: str = "english-judge-diagnostic-pilot-v1") -> dict:
    cases = [{"source_fingerprint": "a" * 64}]
    return {
        "schema": schema,
        "non_authoritative": True,
        "cases_sha256": exclusions.canonical_sha256(cases),
        "cases": cases,
    }


def _source(fingerprint: str, family: str, index: int, complexity: int) -> dict:
    return {
        "fingerprint_for_test": fingerprint,
        "generation": {
            "family_name": family,
            "global_index": index,
            "complexity": complexity,
        },
    }


@pytest.mark.parametrize("schema", sorted(
    exclusions.SUPPORTED_DIAGNOSTIC_PILOT_SCHEMAS))
def test_validate_diagnostic_pilot_accepts_supported_schemas(schema):
    assert exclusions.validate_diagnostic_pilot(
        _pilot(schema), "pilot") == {"a" * 64}


def test_validate_diagnostic_pilot_rejects_report_schema_and_digest_drift():
    report = _pilot("english-judge-diagnostic-pilot-report-v1")
    with pytest.raises(ValueError, match="schema is invalid"):
        exclusions.validate_diagnostic_pilot(report, "pilot")

    drifted = _pilot()
    drifted["cases"][0]["source_fingerprint"] = "b" * 64
    with pytest.raises(ValueError, match="cases digest mismatch"):
        exclusions.validate_diagnostic_pilot(drifted, "pilot")


def test_index_diagnostic_source_coordinates_requires_complete_coverage():
    with pytest.raises(ValueError, match="coverage is incomplete"):
        exclusions.index_diagnostic_source_coordinates(
            [[_source("a" * 64, "family-a", 1, 0)]],
            {"a" * 64, "b" * 64},
            lambda row: row["fingerprint_for_test"],
        )


def test_index_diagnostic_source_coordinates_allows_prompt_drift_at_same_coordinate():
    indexed = exclusions.index_diagnostic_source_coordinates(
        [[
            _source("a" * 64, "family-a", 1, 0),
            _source("b" * 64, "family-a", 1, 0),
        ]],
        {"a" * 64, "b" * 64},
        lambda row: row["fingerprint_for_test"],
    )

    assert set(indexed.values()) == {("family-a", 1, 0)}
    assert exclusions.canonical_source_coordinates(set(indexed.values())) == [{
        "family_name": "family-a",
        "global_index": 1,
        "complexity": 0,
    }]


def test_index_diagnostic_source_coordinates_rejects_conflicting_mapping():
    first = _source("a" * 64, "family-a", 1, 0)
    second = copy.deepcopy(first)
    second["generation"]["global_index"] = 2
    with pytest.raises(ValueError, match="conflicting coordinates"):
        exclusions.index_diagnostic_source_coordinates(
            [[first, second]],
            {"a" * 64},
            lambda row: row["fingerprint_for_test"],
        )


def test_load_diagnostic_exclusion_set_binds_files_and_coordinates(tmp_path):
    pilot_path = tmp_path / "pilot.json"
    source_path = tmp_path / "source.json"
    pilot_path.write_text(json.dumps(_pilot()), encoding="utf-8")
    source_path.write_text(json.dumps([
        _source("a" * 64, "family-a", 7, 2),
    ]), encoding="utf-8")

    result = exclusions.load_diagnostic_exclusion_set(
        [pilot_path],
        [source_path],
        lambda row: row["fingerprint_for_test"],
    )

    assert result.source_fingerprints == {"a" * 64}
    assert result.source_coordinates == {("family-a", 7, 2)}
    assert result.binding["source_fingerprint_count"] == 1
    assert result.binding["source_coordinate_count"] == 1
    assert result.binding_sha256 == exclusions.canonical_sha256(result.binding)
    assert result.input_paths == (pilot_path.resolve(), source_path.resolve())


def test_load_diagnostic_exclusion_set_requires_both_input_classes(tmp_path):
    pilot_path = tmp_path / "pilot.json"
    pilot_path.write_text(json.dumps(_pilot()), encoding="utf-8")

    with pytest.raises(ValueError, match="require both pilots"):
        exclusions.load_diagnostic_exclusion_set(
            [pilot_path],
            [],
            lambda row: row["fingerprint_for_test"],
        )


def test_file_path_load_does_not_import_scripts_only_binding_helpers(
    monkeypatch,
):
    original_import = builtins.__import__

    def guarded_import(name, *args, **kwargs):
        if name == "holdout_v2_builder_common":
            raise AssertionError("scripts-only binding helper imported eagerly")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    module_name = "_test_english_diagnostic_exclusions_file_load"
    spec = importlib.util.spec_from_file_location(module_name, exclusions.__file__)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(module_name, None)

    assert module.canonical_sha256({"file_path": "load"}) == \
        exclusions.canonical_sha256({"file_path": "load"})
