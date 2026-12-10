import copy

import pytest
from pydantic import ValidationError

from domain_contracts import (
    MODELS, EnglishCandidate, GemHandoff, StrictCCandidate, StrictCCatalog,
    validate_candidate_catalog,
)


def catalog():
    return {
        "schema_id": "c-models.strict_c.catalog", "schema_version": 1,
        "domain": "strict_c", "source_commit": "a" * 40,
        "registry_path": "scripts/all_families.py", "registry_sha256": "b" * 64,
        "topics": [{"id": "c11", "label": "C11", "parent_id": None}],
        "families": [{"id": "fixture", "registry_index": 0,
                      "source_path": "fixtures/family.py", "callable_name": "family",
                      "topic_ids": ["c11"], "complexity_min": 0, "complexity_max": 3}],
    }


def candidate():
    return {
        "schema_id": "c-models.strict_c.candidate", "schema_version": 1,
        "domain": "strict_c", "sample_id": "fixture-1", "family_id": "fixture",
        "topic_id": "c11", "complexity": 1, "status": "raw_unverified",
        "provenance": {"source_commit": "a" * 40, "catalog_sha256": "b" * 64,
                       "run_id": "fixture", "producer": "fixture",
                       "model_identity": "fixture-not-a-model", "prompt_sha256": "c" * 64},
        "payload": {"instruction": "Return one.", "thought": "One is representable.",
                    "code": "int f(void){return 1;}",
                    "testbench": "int main(void){return 0;}", "language_standard": "ISO_C11"},
    }


def test_all_contracts_export_versioned_closed_schemas():
    for model in MODELS.values():
        schema = model.model_json_schema()
        assert schema["additionalProperties"] is False
        assert "schema_version" in schema["required"]
        assert schema["properties"]["schema_version"]["const"] == 1


def test_candidate_catalog_and_round_trip():
    c = StrictCCandidate.model_validate(candidate())
    validate_candidate_catalog(c, StrictCCatalog.model_validate(catalog()))
    assert StrictCCandidate.model_validate_json(c.model_dump_json()) == c


@pytest.mark.parametrize("key,value", [
    ("schema_version", True), ("schema_version", 1.0), ("schema_version", "1"),
    ("schema_version", 2), ("domain", "english"), ("complexity", True),
    ("complexity", -1), ("status", "verified"), ("unknown", 1),
])
def test_invalid_candidate_refused(key, value):
    row = candidate()
    row[key] = value
    with pytest.raises(ValidationError):
        StrictCCandidate.model_validate(row)


@pytest.mark.parametrize("key", list(candidate()))
def test_missing_candidate_field_refused(key):
    row = candidate()
    del row[key]
    with pytest.raises(ValidationError):
        StrictCCandidate.model_validate(row)


@pytest.mark.parametrize("kind", ["topic_duplicate", "family_duplicate", "cycle", "unknown_parent", "unknown_topic", "range"])
def test_taxonomy_inconsistency_refused(kind):
    row = catalog()
    if kind == "topic_duplicate":
        row["topics"].append(copy.deepcopy(row["topics"][0]))
    elif kind == "family_duplicate":
        row["families"].append(copy.deepcopy(row["families"][0]))
    elif kind in ("cycle", "unknown_parent"):
        row["topics"][0]["parent_id"] = "c11" if kind == "cycle" else "missing"
    elif kind == "unknown_topic":
        row["families"][0]["topic_ids"] = ["missing"]
    else:
        row["families"][0]["complexity_max"] = -1
    with pytest.raises(ValidationError):
        StrictCCatalog.model_validate(row)


@pytest.mark.parametrize("key,value", [("family_id", "missing"), ("topic_id", "missing"), ("complexity", 4)])
def test_candidate_must_match_catalog(key, value):
    row = candidate()
    row[key] = value
    with pytest.raises(ValueError):
        validate_candidate_catalog(StrictCCandidate.model_validate(row), StrictCCatalog.model_validate(catalog()))


def test_english_route_requires_explicit_check_and_thought():
    row = candidate()
    row.update(schema_id="c-models.english.candidate", domain="english",
               payload={"instruction": "Is P true?", "thought": "P is a premise.",
                        "response": "Yes.", "supervision_route": "formal_oracle", "formal_check": None})
    with pytest.raises(ValidationError):
        EnglishCandidate.model_validate(row)
    row["payload"]["formal_check"] = {"kind": "boolean_eval", "claim": True}
    EnglishCandidate.model_validate(row)
    row["payload"]["supervision_route"] = "independent_judge"
    with pytest.raises(ValidationError):
        EnglishCandidate.model_validate(row)
    row["payload"]["formal_check"] = None
    EnglishCandidate.model_validate(row)


def test_gem_requires_both_domains_and_never_confers_acceptance():
    source = {"domain": "strict_c", "candidate_schema_version": 1,
              "catalog_sha256": "a" * 64, "admitted_corpus_sha256": "b" * 64,
              "admission_receipt_sha256": "c" * 64, "converted_jsonl_sha256": "d" * 64,
              "rows": 1}
    row = {"schema_id": "c-models.gem.training_handoff", "schema_version": 1,
           "source_commit": "a" * 40, "acceptance_scope": "strict_c_and_english",
           "tokenizer_sha256": "b" * 64, "tokenizer_vocab_size": 32768,
           "architecture_sha256": "c" * 64, "training_config_sha256": "d" * 64,
           "reasoning_format": "think_v1", "sources": [source, dict(source, domain="english")],
           "status": "pending_independent_acceptance"}
    GemHandoff.model_validate(row)
    row["sources"][1]["domain"] = "strict_c"
    with pytest.raises(ValidationError):
        GemHandoff.model_validate(row)
