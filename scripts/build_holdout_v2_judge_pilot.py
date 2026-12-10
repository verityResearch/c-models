#!/usr/bin/env python3
"""Build a non-authoritative English judge pilot disjoint from holdout-v2."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence


REPO_ROOT = Path(__file__).resolve().parent.parent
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


SCHEMA = "english-judge-diagnostic-pilot-v2"
ORACLE_POLARITY_MUTATION = "oracle_boolean_polarity_flip"
NATURAL_POLARITY_MUTATION = "natural_answer_polarity_flip"
_NATURAL_POLARITY_TOKEN = re.compile(
    r"\b(?:UNSATISFIABLE|SATISFIABLE|Unsatisfiable|Satisfiable|"
    r"INVALID|VALID|Invalid|Valid|invalid|valid|TRUE|FALSE|True|False|"
    r"Yes|No|true|false)\b"
)
_NATURAL_POLARITY_FLIPS = {
    "UNSATISFIABLE": "SATISFIABLE",
    "SATISFIABLE": "UNSATISFIABLE",
    "Unsatisfiable": "Satisfiable",
    "Satisfiable": "Unsatisfiable",
    "INVALID": "VALID",
    "VALID": "INVALID",
    "Invalid": "Valid",
    "Valid": "Invalid",
    "invalid": "valid",
    "valid": "invalid",
    "TRUE": "FALSE",
    "FALSE": "TRUE",
    "True": "False",
    "False": "True",
    "Yes": "No",
    "No": "Yes",
    "true": "false",
    "false": "true",
}
_NATURAL_POLARITY_PHRASE_FLIPS = (
    ("need not hold", "must hold"),
    ("must hold", "need not hold"),
    ("not logically equivalent", "logically equivalent"),
    ("logically equivalent", "not logically equivalent"),
)


def natural_answer_polarity_flip(response: str) -> str:
    """Flip an explicit answer-polarity anchor, or fail closed.

    The deterministic oracle's ``claim`` bit authenticates its own check, not
    necessarily the proposition named by the user.  Reusing that bit as a
    natural-language answer made ``Oracle v1: false`` a correct answer to some
    prompts whose proved conclusion was itself that a proposition is false.
    Mutate the replayed family answer instead so the negative stays bound to
    the user-facing semantics.
    """
    if not isinstance(response, str) or not response.strip():
        raise ValueError("natural reference response must be nonempty text")
    sentence_end = re.search(r"[.!?](?=\s|$)", response)
    line_end = response.find("\n")
    search_end = min(
        boundary for boundary in (
            sentence_end.end() if sentence_end is not None else len(response),
            line_end if line_end >= 0 else len(response),
        )
    )
    match = _NATURAL_POLARITY_TOKEN.search(response, 0, search_end)
    if match is not None:
        replacement = _NATURAL_POLARITY_FLIPS[match.group(0)]
        return response[:match.start()] + replacement + response[match.end():]
    for phrase, replacement in _NATURAL_POLARITY_PHRASE_FLIPS:
        start = response.find(phrase)
        if start >= 0:
            end = start + len(phrase)
            return response[:start] + replacement + response[end:]
    raise ValueError("natural reference has no supported answer-polarity token")


def _invalid_response(
    row: Mapping[str, Any], claim: bool, valid_response_source: str,
) -> tuple[str, str]:
    if valid_response_source == "family_natural_response":
        from select_holdout_v2_english import promote_oracle_reference

        natural_response = str(promote_oracle_reference(row)["response"])
        return (
            natural_answer_polarity_flip(natural_response),
            NATURAL_POLARITY_MUTATION,
        )
    return (
        f"Oracle v1: {'false' if claim else 'true'}",
        ORACLE_POLARITY_MUTATION,
    )


def _family(row: Mapping[str, Any]) -> str:
    generation = row.get("generation")
    if not isinstance(generation, Mapping):
        raise ValueError("candidate generation metadata is missing")
    family = generation.get("family_name")
    if not isinstance(family, str) or not family.strip():
        raise ValueError("candidate family_name is missing")
    return family


def _source_coordinate(row: Mapping[str, Any]) -> tuple[str, int, int] | None:
    """Return the stable family-generator coordinate when one is present."""
    generation = row.get("generation")
    if not isinstance(generation, Mapping):
        return None
    family = generation.get("family_name")
    global_index = generation.get("global_index")
    complexity = generation.get("complexity")
    if (
        not isinstance(family, str)
        or not family.strip()
        or isinstance(global_index, bool)
        or not isinstance(global_index, int)
        or isinstance(complexity, bool)
        or not isinstance(complexity, int)
    ):
        return None
    return family, global_index, complexity


def _promoted_source_coordinate(
    row: Mapping[str, Any],
) -> tuple[str, int, int] | None:
    promotion = row.get("reference_promotion")
    if not isinstance(promotion, Mapping):
        return None
    return _source_coordinate({"generation": promotion})


def _eligible(
    row: Mapping[str, Any], *, require_boolean_response: bool = True,
) -> tuple[bool, str] | None:
    check = row.get("_check")
    if not isinstance(check, Mapping) or not isinstance(check.get("claim"), bool):
        return None
    claim = bool(check["claim"])
    expected = f"Oracle v1: {'true' if claim else 'false'}"
    if require_boolean_response and row.get("response") != expected:
        return None
    return claim, str(check.get("kind", "unknown"))


def build_pilot(
    candidates: Sequence[Any],
    protected_rows: Sequence[Any],
    *,
    pair_count: int = 50,
    valid_response_source: str = "candidate_response",
    excluded_source_fingerprints: set[str] | None = None,
) -> dict[str, Any]:
    if pair_count < 1:
        raise ValueError("pair_count must be positive")
    if valid_response_source not in {
            "candidate_response", "candidate_thought", "family_natural_response"}:
        raise ValueError("valid_response_source is invalid")
    protected: set[str] = set()
    protected_coordinates: set[tuple[str, int, int]] = set()
    for row in protected_rows:
        if not isinstance(row, Mapping):
            continue
        protected.add(candidate_fingerprint(row))
        coordinate = _source_coordinate(row)
        if coordinate is not None:
            protected_coordinates.add(coordinate)
        promoted_coordinate = _promoted_source_coordinate(row)
        if promoted_coordinate is not None:
            protected_coordinates.add(promoted_coordinate)
        promotion = row.get("reference_promotion")
        if isinstance(promotion, Mapping):
            source_fingerprint = promotion.get("source_candidate_fingerprint")
            if isinstance(source_fingerprint, str):
                protected.add(source_fingerprint)
    protected.update(excluded_source_fingerprints or ())
    by_family: dict[str, list[tuple[dict[str, Any], bool, str, str]]] = defaultdict(list)
    seen: set[str] = set()
    for raw in candidates:
        if not isinstance(raw, Mapping):
            raise ValueError("candidate rows must be objects")
        row = dict(raw)
        fingerprint = candidate_fingerprint(row)
        coordinate = _source_coordinate(row)
        if (
            fingerprint in protected
            or fingerprint in seen
            or coordinate in protected_coordinates
        ):
            continue
        # Family replay revalidates the exact rendered triplet during
        # promotion.  Its source response is not always Boolean: the exact
        # probability family carries the proposed fraction instead.
        eligible = _eligible(
            row,
            require_boolean_response=(
                valid_response_source != "family_natural_response"
            ),
        )
        if eligible is None:
            continue
        instruction = row.get("instruction")
        thought = row.get("thought")
        if not isinstance(instruction, str) or not instruction.strip():
            continue
        if not isinstance(thought, str) or not thought.strip():
            continue
        claim, kind = eligible
        by_family[_family(row)].append((row, claim, kind, fingerprint))
        seen.add(fingerprint)

    selected: list[tuple[dict[str, Any], bool, str, str, str]] = []
    families = sorted(by_family)
    cursor = 0
    while len(selected) < pair_count and families:
        family = families[cursor % len(families)]
        bucket = by_family[family]
        if bucket:
            row, claim, kind, fingerprint = bucket.pop(0)
            selected.append((row, claim, kind, fingerprint, family))
        if not bucket:
            families.remove(family)
            if families:
                cursor %= len(families)
            continue
        cursor += 1
    if len(selected) != pair_count:
        raise ValueError(f"only {len(selected)} disjoint pilot pairs are eligible")

    cases = []
    for index, (row, claim, kind, fingerprint, family) in enumerate(selected):
        if valid_response_source == "candidate_response":
            valid_response = row["response"]
        elif valid_response_source == "candidate_thought":
            valid_response = row["thought"]
        else:
            from select_holdout_v2_english import promote_oracle_reference
            valid_response = promote_oracle_reference(row)["response"]
        invalid_response, invalid_mutation = _invalid_response(
            row, claim, valid_response_source)
        common = {
            "pair_id": f"pilot-pair-{index:03d}",
            "instruction": row["instruction"],
            "source_fingerprint": fingerprint,
            "family_name": family,
            "oracle_kind": kind,
        }
        cases.extend((
            {
                **common,
                "case_id": f"pilot-{index:03d}-valid",
                "response": valid_response,
                "expected_pass": True,
                "mutation": "none",
            },
            {
                **common,
                "case_id": f"pilot-{index:03d}-polarity-flip",
                "response": invalid_response,
                "expected_pass": False,
                "mutation": invalid_mutation,
            },
        ))
    return {
        "schema": SCHEMA,
        "non_authoritative": True,
        "protected_holdout_excluded": True,
        "pair_count": pair_count,
        "case_count": len(cases),
        "family_count": len({case["family_name"] for case in cases}),
        "valid_response_source": valid_response_source,
        "cases_sha256": canonical_sha256(cases),
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", required=True)
    parser.add_argument("--protected-holdout", required=True)
    parser.add_argument(
        "--exclude-pilot", action="append", default=[],
        help="Earlier diagnostic pilot whose source rows must not be reused")
    parser.add_argument("--output", required=True)
    parser.add_argument("--pair-count", type=int, default=50)
    parser.add_argument(
        "--valid-response-source",
        choices=("candidate_response", "candidate_thought", "family_natural_response"),
        default="candidate_response")
    args = parser.parse_args()
    candidates, _ = read_regular_records(args.candidates)
    protected, _ = read_regular_json(args.protected_holdout)
    if not isinstance(protected, list):
        raise SystemExit("protected holdout must be a JSON array")
    excluded_source_fingerprints: set[str] = set()
    for path in args.exclude_pilot:
        excluded, _ = read_regular_json(path)
        if not isinstance(excluded, Mapping) or not isinstance(
                excluded.get("cases"), list):
            raise SystemExit(f"excluded pilot is malformed: {path}")
        for case in excluded["cases"]:
            if not isinstance(case, Mapping):
                raise SystemExit(f"excluded pilot case is malformed: {path}")
            fingerprint = case.get("source_fingerprint")
            if not isinstance(fingerprint, str) or len(fingerprint) != 64:
                raise SystemExit(
                    f"excluded pilot fingerprint is malformed: {path}")
            excluded_source_fingerprints.add(fingerprint)
    pilot = build_pilot(
        candidates, protected, pair_count=args.pair_count,
        valid_response_source=args.valid_response_source,
        excluded_source_fingerprints=excluded_source_fingerprints)
    output = publish_json_exclusive(args.output, pilot)
    print(f"English judge diagnostic pilot saved to {output}")


if __name__ == "__main__":
    main()
