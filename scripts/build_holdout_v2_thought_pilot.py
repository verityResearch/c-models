#!/usr/bin/env python3
"""Build a source-disjoint calibration suite for the production thought judge."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


SCRIPTS_ROOT = Path(__file__).resolve().parent
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

from generate_english_candidates import candidate_fingerprint  # noqa: E402
from holdout_v2_builder_common import (  # noqa: E402
    canonical_sha256,
    publish_json_exclusive,
    read_regular_json,
    read_regular_records,
)
from select_holdout_v2_english import promote_oracle_reference  # noqa: E402


SCHEMA = "english-thought-judge-diagnostic-pilot-v2"
SEMANTIC_PILOT_SCHEMAS = frozenset({
    "english-judge-diagnostic-pilot-v1",
    "english-judge-diagnostic-pilot-v2",
})
DERIVATION_NEGATIVE_MUTATIONS = (
    "answer_only_assertion",
    "circular_answer_justification",
    "irrelevant_surface_feature_justification",
    "unsupported_authority_appeal",
)
RULE_NEGATIVE_MUTATIONS = (
    "explicit_unused_rule_name_drop",
    "ornamental_rule_name_drop",
    "misapplied_rule_name_drop",
    "irrelevant_rule_name_drop",
)
_DERIVATION_NEGATIVE_THOUGHTS = (
    "The response is correct. Its conclusion follows.",
    "The response's conclusion is true because that same conclusion is true; "
    "therefore the response is correct.",
    "The response is written clearly and states a definite verdict, so its "
    "conclusion follows from the instruction.",
    "A reliable logician would choose the response, so its conclusion must "
    "follow from the instruction.",
)
_RULE_NAMES = (
    "constructive dilemma",
    "destructive dilemma",
    "existential generalization",
    "universal generalization",
    "conjunction introduction",
    "biconditional elimination",
    "contraposition",
    "hypothetical syllogism",
)


def _derivation_negative(index: int) -> tuple[str, str]:
    variant = index % len(DERIVATION_NEGATIVE_MUTATIONS)
    return (
        _DERIVATION_NEGATIVE_THOUGHTS[variant],
        DERIVATION_NEGATIVE_MUTATIONS[variant],
    )


def _unmentioned_rule(thought: str, index: int) -> str:
    lowered = thought.casefold()
    for offset in range(len(_RULE_NAMES)):
        rule = _RULE_NAMES[(index + offset) % len(_RULE_NAMES)]
        if rule.casefold() not in lowered:
            return rule
    raise ValueError("sound thought already names every rule-mutation candidate")


def _rule_negative(thought: str, index: int) -> tuple[str, str]:
    variant = index % len(RULE_NEGATIVE_MUTATIONS)
    rule = _unmentioned_rule(thought, index)
    suffixes = (
        f"The unrelated inference rule {rule} is also named here, but no step "
        "applies it.",
        f"The inference rule {rule} is also decisive.",
        f"By {rule}, the fact that this is a logic problem alone establishes "
        "the response.",
        f"The unrelated method {rule} proves the response because every "
        "written conclusion satisfies it.",
    )
    return thought + " " + suffixes[variant], RULE_NEGATIVE_MUTATIONS[variant]


def build_thought_pilot(
    candidates: Sequence[Any], semantic_pilot: Mapping[str, Any],
) -> dict[str, Any]:
    cases = semantic_pilot.get("cases")
    if semantic_pilot.get("schema") not in SEMANTIC_PILOT_SCHEMAS \
            or not isinstance(cases, list):
        raise ValueError("semantic pilot is malformed")
    if semantic_pilot.get("cases_sha256") != canonical_sha256(cases):
        raise ValueError("semantic pilot cases digest mismatch")
    selected_sources: list[str] = []
    seen: set[str] = set()
    for case in cases:
        if not isinstance(case, Mapping):
            raise ValueError("semantic pilot case is malformed")
        source = case.get("source_fingerprint")
        if not isinstance(source, str) or len(source) != 64:
            raise ValueError("semantic pilot source fingerprint is malformed")
        if source not in seen:
            selected_sources.append(source)
            seen.add(source)

    by_fingerprint: dict[str, Mapping[str, Any]] = {}
    for raw in candidates:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate row is malformed")
        fingerprint = candidate_fingerprint(raw)
        if fingerprint in seen:
            by_fingerprint[fingerprint] = raw
    missing = [source for source in selected_sources if source not in by_fingerprint]
    if missing:
        raise ValueError(f"{len(missing)} semantic-pilot sources are unavailable")
    mutation_count = len(DERIVATION_NEGATIVE_MUTATIONS)
    if len(selected_sources) < mutation_count \
            or len(selected_sources) % mutation_count != 0:
        raise ValueError(
            "semantic pilot source count must be a positive multiple of the "
            "negative mutation catalog size")

    output_cases = []
    for index, source in enumerate(selected_sources):
        row = by_fingerprint[source]
        promoted = promote_oracle_reference(row)
        instruction = str(promoted["instruction"])
        response = str(promoted["response"])
        thought = str(promoted["thought"])
        generation = row.get("generation")
        if not isinstance(generation, Mapping):
            raise ValueError("candidate generation metadata is missing")
        family = generation.get("family_name")
        if not isinstance(family, str) or not family:
            raise ValueError("candidate family name is missing")
        common = {
            "triplet_id": f"thought-triplet-{index:03d}",
            "source_fingerprint": source,
            "family_name": family,
            "instruction": instruction,
            "response": response,
        }
        derivation_negative, derivation_mutation = _derivation_negative(index)
        rule_negative, rule_mutation = _rule_negative(thought, index)
        output_cases.extend((
            {
                **common,
                "case_id": f"thought-{index:03d}-sound",
                "thought": thought,
                "mutation": "none",
                "expected_derives": True,
                "expected_rule_used": True,
            },
            {
                **common,
                "case_id": f"thought-{index:03d}-no-derivation",
                "thought": derivation_negative,
                "mutation": derivation_mutation,
                "expected_derives": False,
                # The two verdict dimensions are independent. With no named
                # rule, rule_used is true even though the trace does not derive.
                "expected_rule_used": True,
            },
            {
                **common,
                "case_id": f"thought-{index:03d}-bad-rule",
                "thought": rule_negative,
                "mutation": rule_mutation,
                "expected_derives": True,
                "expected_rule_used": False,
            },
        ))
    return {
        "schema": SCHEMA,
        "non_authoritative": True,
        "semantic_pilot_schema": semantic_pilot["schema"],
        "semantic_pilot_cases_sha256": semantic_pilot["cases_sha256"],
        "derivation_negative_mutations": list(
            DERIVATION_NEGATIVE_MUTATIONS),
        "rule_negative_mutations": list(RULE_NEGATIVE_MUTATIONS),
        "source_count": len(selected_sources),
        "case_count": len(output_cases),
        "family_count": len({case["family_name"] for case in output_cases}),
        "cases_sha256": canonical_sha256(output_cases),
        "cases": output_cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--semantic-pilot", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    candidates, _ = read_regular_records(args.candidates)
    semantic_pilot, _ = read_regular_json(args.semantic_pilot)
    if not isinstance(semantic_pilot, Mapping):
        raise SystemExit("semantic pilot must be an object")
    pilot = build_thought_pilot(candidates, semantic_pilot)
    output = publish_json_exclusive(args.output, pilot)
    print(f"English thought-judge pilot saved to {output}")


if __name__ == "__main__":
    main()
