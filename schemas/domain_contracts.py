"""Versioned opt-in pipeline handoff schemas; structural validation is not admission."""
from __future__ import annotations

import argparse
import json
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Name = Annotated[str, Field(min_length=1, max_length=256, pattern=r"\S")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Commit = Annotated[str, Field(pattern=r"^[0-9a-f]{40}$")]
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)

    @field_validator("schema_version", mode="before", check_fields=False)
    @classmethod
    def strict_version(cls, value):
        if type(value) is not int or value != 1:
            raise ValueError("schema_version must be integer 1")
        return value


class Topic(Contract):
    id: Name
    label: Name
    parent_id: Name | None


class Family(Contract):
    id: Name
    registry_index: Annotated[int, Field(ge=0)]
    source_path: Name
    callable_name: Name
    topic_ids: Annotated[list[Name], Field(min_length=1)]
    complexity_min: Annotated[int, Field(ge=0)]
    complexity_max: Annotated[int, Field(ge=0)]

    @model_validator(mode="after")
    def check_range(self):
        if self.complexity_max < self.complexity_min:
            raise ValueError("family complexity range is reversed")
        if len(set(self.topic_ids)) != len(self.topic_ids):
            raise ValueError("duplicate family topic")
        return self


class Catalog(Contract):
    schema_version: Literal[1]
    source_commit: Commit
    registry_path: Name
    registry_sha256: Digest
    topics: Annotated[list[Topic], Field(min_length=1)]
    families: Annotated[list[Family], Field(min_length=1)]

    @model_validator(mode="after")
    def check_taxonomy(self):
        topics = {topic.id: topic for topic in self.topics}
        if len(topics) != len(self.topics):
            raise ValueError("duplicate topic ID")
        if len({family.id for family in self.families}) != len(self.families):
            raise ValueError("duplicate family ID")
        if len({family.registry_index for family in self.families}) != len(self.families):
            raise ValueError("duplicate family registry index")
        for topic in self.topics:
            seen = {topic.id}
            parent = topic.parent_id
            while parent is not None:
                if parent not in topics or parent in seen:
                    raise ValueError("unknown or cyclic topic parent")
                seen.add(parent)
                parent = topics[parent].parent_id
        for family in self.families:
            if any(topic not in topics for topic in family.topic_ids):
                raise ValueError("family references unknown topic")
        return self


class StrictCCatalog(Catalog):
    schema_id: Literal["c-models.strict_c.catalog"]
    domain: Literal["strict_c"]
    registry_path: Literal["scripts/all_families.py"]


class EnglishCatalog(Catalog):
    schema_id: Literal["c-models.english.catalog"]
    domain: Literal["english"]
    registry_path: Literal["english_meaning_pipeline/scripts/english_families.py"]


class Provenance(Contract):
    source_commit: Commit
    catalog_sha256: Digest
    run_id: Name
    producer: Name
    model_identity: Name
    prompt_sha256: Digest


class Candidate(Contract):
    schema_version: Literal[1]
    sample_id: Name
    family_id: Name
    topic_id: Name
    complexity: Annotated[int, Field(ge=0)]
    provenance: Provenance
    status: Literal["raw_unverified"]


class StrictCPayload(Contract):
    instruction: Text
    thought: Text
    code: Text
    testbench: Text
    language_standard: Literal["ISO_C11"]


class EnglishPayload(Contract):
    instruction: Text
    thought: Text
    response: Text
    supervision_route: Literal["formal_oracle", "independent_judge"]
    formal_check: dict[str, object] | None

    @model_validator(mode="after")
    def check_route(self):
        if self.supervision_route == "formal_oracle" and not self.formal_check:
            raise ValueError("formal route requires existing oracle check record")
        if self.supervision_route == "independent_judge" and self.formal_check is not None:
            raise ValueError("judge route must not claim a formal check")
        return self


class StrictCCandidate(Candidate):
    schema_id: Literal["c-models.strict_c.candidate"]
    domain: Literal["strict_c"]
    payload: StrictCPayload


class EnglishCandidate(Candidate):
    schema_id: Literal["c-models.english.candidate"]
    domain: Literal["english"]
    payload: EnglishPayload


class GemSource(Contract):
    domain: Literal["strict_c", "english"]
    candidate_schema_version: Literal[1]
    catalog_sha256: Digest
    admitted_corpus_sha256: Digest
    admission_receipt_sha256: Digest
    converted_jsonl_sha256: Digest
    rows: Annotated[int, Field(gt=0)]


class GemHandoff(Contract):
    schema_id: Literal["c-models.gem.training_handoff"]
    schema_version: Literal[1]
    source_commit: Commit
    acceptance_scope: Literal["strict_c_and_english"]
    tokenizer_sha256: Digest
    tokenizer_vocab_size: Annotated[int, Field(gt=0)]
    architecture_sha256: Digest
    training_config_sha256: Digest
    reasoning_format: Name
    sources: Annotated[list[GemSource], Field(min_length=2, max_length=2)]
    status: Literal["pending_independent_acceptance"]

    @model_validator(mode="after")
    def check_domains(self):
        if {source.domain for source in self.sources} != {"strict_c", "english"}:
            raise ValueError("GEM combined handoff requires both distinct domains")
        return self


MODELS = {
    "strict_c_catalog": StrictCCatalog,
    "english_catalog": EnglishCatalog,
    "strict_c_candidate": StrictCCandidate,
    "english_candidate": EnglishCandidate,
    "gem_handoff": GemHandoff,
}


def validate_candidate_catalog(candidate: Candidate, catalog: Catalog) -> None:
    """Check declared taxonomy membership; caller must authenticate catalog bytes."""
    if getattr(candidate, "domain") != getattr(catalog, "domain"):
        raise ValueError("candidate/catalog domain mismatch")
    if candidate.provenance.source_commit != catalog.source_commit:
        raise ValueError("candidate/catalog source mismatch")
    family = next((family for family in catalog.families if family.id == candidate.family_id), None)
    if (family is None or candidate.topic_id not in family.topic_ids
            or not family.complexity_min <= candidate.complexity <= family.complexity_max):
        raise ValueError("candidate outside catalog family/topic/complexity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contract", choices=MODELS)
    args = parser.parse_args()
    schema = MODELS[args.contract].model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    print(json.dumps(schema, indent=2))


if __name__ == "__main__":
    main()
