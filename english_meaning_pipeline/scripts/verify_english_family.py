#!/usr/bin/env python3
"""Verify a single English logic family against the deterministic gates.

Run from the repo root:
    python3 english_meaning_pipeline/scripts/verify_english_family.py <family_name> [idx ...]

For every (idx, complexity) it checks:
  1. structural: instruction / thought / response are non-empty strings;
  2. the deterministic CoT gate ``verify_thought(thought, require_citation=True)``
     (the same pre-filter the real pipeline applies on ingest); and
  3. if the triplet carries a ``_check`` record, the embedded conclusion is
     re-derived by ``logic_oracle`` and must match -- so the answer is a *provable
     truth*, not just judge-plausible.
It aggregates every requested index, reports row-level canonical structures and
formal/variant contents separately, and compares ordered per-tier content
vectors. Collisions are honest capacity telemetry, not failures: the
generator/admission structural deduper owns capacity, while this tool must not
manufacture diversity or reject useful secondary reasoning that the formal
record does not encode.

This is the offline gate families are forged against. The semantic LLM judge
(``verify_english_response``, needs an API key) is the additional confirmation run
at actual generation time, exactly as the strict-C gate runs gcc at generation time.
Exits 0 iff every (idx, tier) passes its actual verification gates.
"""
import importlib
import inspect
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ENG_ROOT = os.path.dirname(_HERE)            # english_meaning_pipeline/
_REPO_ROOT = os.path.dirname(_ENG_ROOT)
_SHARED_SCRIPTS = os.path.join(_REPO_ROOT, "scripts")
sys.path.insert(0, _HERE)                     # logic_oracle, english_families
sys.path.insert(0, _ENG_ROOT)                 # src.verification.thought_gate
if _SHARED_SCRIPTS not in sys.path:
    sys.path.append(_SHARED_SCRIPTS)

from src.verification.thought_gate import verify_thought  # noqa: E402
import logic_oracle  # noqa: E402
import family_contract  # noqa: E402
import generate_english_candidates as candidate_generator  # noqa: E402


def _structural_key(triplet, *, family_name, complexity):
    """Use the admission key; prose reskins are not structural evidence."""
    if "_check" in triplet:
        check = triplet["_check"]
        if not isinstance(check, dict):
            raise ValueError("present _check must be a JSON object")
        return candidate_generator.sample_skeleton({"_check": check})
    return candidate_generator.sample_skeleton({
        "source": "english_family_candidate_generator",
        "generation": {
            "family_name": family_name,
            "structure_variant": triplet.get("_structure_variant"),
            "complexity": complexity,
        },
    })


def _tier_content_key(triplet, *, family_name, complexity):
    """Return emitted formal/variant identity, never a prose or tier hash."""
    if "_check" in triplet:
        check = triplet["_check"]
        if not isinstance(check, dict):
            raise ValueError("present _check must be a JSON object")
        return logic_oracle._formal_check_json(check)
    variant = triplet.get("_structure_variant")
    if not isinstance(variant, str) or not variant:
        raise ValueError(
            "semantic family tier needs a stable _structure_variant"
        )
    return json.dumps(
        {
            "schema": "english-family-tier-content-v1",
            "family_name": family_name,
            "structure_variant": variant,
        },
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )


def _check_one(triplet):
    errors = []
    for key in ("instruction", "thought", "response"):
        val = triplet.get(key)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"missing/empty {key}")
    gate = verify_thought(triplet.get("thought", ""), require_citation=True)
    if not gate["passed"]:
        errors.append(f"verify_thought failed: {gate['errors']}")
    if "_check" in triplet:
        try:
            if not logic_oracle.check_record(triplet["_check"]):
                errors.append(f"logic oracle DISAGREES with stated answer: {triplet['_check']}")
            elif not family_contract.response_has_canonical_answer(
                    triplet.get("response"), triplet["_check"]):
                errors.append(
                    "response is missing or corrupts the canonical "
                    "machine-derived answer contract"
                )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"malformed _check: {exc}")
    return errors


def main():
    if len(sys.argv) < 2:
        print("usage: verify_english_family.py <family_name> [idx ...]", file=sys.stderr)
        return 2
    name = sys.argv[1]
    idxs = [int(x) for x in sys.argv[2:]] or [0, 1, 2, 7, 777]
    fam = getattr(importlib.import_module("english_topics." + name), name)
    accepts_cx = "complexity" in inspect.signature(fam).parameters
    cxs = [0, 1, 2, 3] if accepts_cx else [0]

    all_ok = True
    structure_by_tier = {cx: [] for cx in cxs}
    content_by_tier = {cx: [] for cx in cxs}
    for cx in cxs:
        for idx in idxs:
            raw = fam(idx, cx) if accepts_cx else fam(idx)
            triplet = raw
            if isinstance(raw, dict) and isinstance(raw.get("_check"), dict):
                rendered = family_contract.render_oracle_family_triplet(
                    raw,
                    family_name=name,
                    global_index=idx,
                    complexity=cx,
                )
                triplet = {**raw, **rendered}
            errors = _check_one(triplet)
            try:
                structural_key = _structural_key(
                    triplet, family_name=name, complexity=cx
                )
                content_key = _tier_content_key(
                    triplet, family_name=name, complexity=cx
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(
                    f"family structure/content identity failed: {exc}"
                )
            else:
                structure_by_tier[cx].append(structural_key)
                content_by_tier[cx].append(content_key)
            if errors:
                all_ok = False
                print(f"REJECT name={name} idx={idx} cx={cx} :: {errors}")
    row_structures = [
        key for cx in cxs for key in structure_by_tier[cx]
    ]
    row_contents = [key for cx in cxs for key in content_by_tier[cx]]
    content_vectors = [tuple(content_by_tier[cx]) for cx in cxs]
    distinct_content_vectors = len(set(content_vectors))
    content_vector_collisions = len(cxs) - distinct_content_vectors
    print(f"SUMMARY {name}: tiers={cxs} requested_indices={len(idxs)} "
          f"requested_rows={len(cxs) * len(idxs)} "
          f"classified_rows={len(row_structures)} "
          f"row_distinct_structures={len(set(row_structures))} "
          f"row_distinct_contents={len(set(row_contents))} "
          f"distinct_tier_content_vectors={distinct_content_vectors} "
          f"tier_content_vector_collisions={content_vector_collisions} "
          f"all_pass={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
