#!/usr/bin/env python3
"""Measure exact and structural duplicate pressure before judging candidates.

The case-study lane is deliberately read-only: it classifies rows and emits a
report, but never removes or promotes candidates.  Judging can consume the
representative IDs only after this report has been reviewed.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import re
from collections import Counter, defaultdict
from pathlib import Path

from dedupe_identity import candidate_exact_key


def exact_key(candidate: dict) -> str:
    """Backward-compatible unscoped helper for callers of this module."""
    return candidate_exact_key("candidate", candidate)


def _english_shingles(candidate: dict, width: int = 5) -> set[tuple[str, ...]]:
    text = " ".join(str(candidate.get(k, "")) for k in
                     ("instruction", "response", "thought"))
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    return {tuple(tokens[i:i + width]) for i in range(max(0, len(tokens) - width + 1))}


def classify(source: Path, *, shingle_width: int = 5,
             near_duplicate_threshold: float = 0.8,
             default_domain: str | None = None) -> dict:
    """Return duplicate measurements for a candidates SQLite database."""
    from gem_pipeline.src_root_loader import activate_src_root
    activate_src_root("strict_c_pipeline")
    from src.verification.structural_dedup import candidate_structural_key
    from frontier_acceptance import domain_content_key

    exact_seen: dict[str, str] = {}
    structural_seen: dict[str, str] = {}
    rows = 0
    exact_aliases = 0
    structural_aliases = 0
    structural_fallbacks = 0
    representatives = []
    alias_examples = []
    english_rows: list[tuple[str, set[tuple[str, ...]]]] = []
    rows_by_domain = Counter()
    aliases_by_domain = Counter()
    with sqlite3.connect(f"file:{source.resolve(strict=True)}?mode=ro", uri=True) as db:
        columns = {row[1] for row in db.execute("PRAGMA table_info(candidates)")}
        has_domain = "domain" in columns
        if not has_domain and default_domain not in ("english", "strict_c"):
            raise ValueError("candidates table must have a domain column; pass an explicit default_domain for legacy input")
        query = ("SELECT id,domain,candidate FROM candidates ORDER BY id"
                 if has_domain else "SELECT id,? AS domain,candidate FROM candidates ORDER BY id")
        query_args = () if has_domain else (default_domain,)
        for identity, domain, raw in db.execute(query, query_args):
            candidate = json.loads(raw)
            if not isinstance(identity, str) or not isinstance(candidate, dict):
                raise ValueError(f"malformed candidate row: {identity!r}")
            rows += 1
            domain_label = domain or "strict_c"
            rows_by_domain[domain_label] += 1
            # Exact identity is domain-scoped; the production catalog never
            # aliases an English row with a Strict-C row just because their
            # serialized payloads happen to match.
            ekey = (domain_label, candidate_exact_key(domain_label, candidate))
            if domain == "english":
                skey = domain_content_key({"domain": domain, "candidate": candidate})
                english_rows.append((identity, _english_shingles(candidate, shingle_width)))
            elif domain in (None, "strict_c"):
                skey = candidate_structural_key(candidate)
            else:
                raise ValueError(f"unsupported candidate domain: {domain!r}")
            if ekey in exact_seen:
                exact_aliases += 1
                aliases_by_domain[domain_label] += 1
                if len(alias_examples) < 100:
                    alias_examples.append({"kind": "exact", "domain": domain_label,
                                           "alias": identity, "representative": exact_seen[ekey]})
            else:
                exact_seen[ekey] = identity
            if skey in structural_seen:
                structural_aliases += 1
                if len(alias_examples) < 100:
                    alias_examples.append({"kind": "structural", "domain": domain_label,
                                           "alias": identity, "representative": structural_seen[skey]})
            else:
                structural_seen[skey] = identity
                representatives.append(identity)
            if skey == ekey:
                structural_fallbacks += 1
    return {
        "schema_version": 1,
        "rows": rows,
        "rows_by_domain": dict(sorted(rows_by_domain.items())),
        "exact_unique": len(exact_seen),
        "structural_unique": len(structural_seen),
        "exact_aliases": exact_aliases,
        "structural_aliases": structural_aliases,
        "structural_fallbacks": structural_fallbacks,
        "aliases_by_domain": {domain: aliases_by_domain[domain]
                              for domain in sorted(rows_by_domain)},
        "alias_examples": alias_examples,
        "near_duplicate_shingle_width": shingle_width,
        "near_duplicate_threshold": near_duplicate_threshold,
        "english_near_duplicate_pairs": _near_duplicate_pairs(
            english_rows, threshold=near_duplicate_threshold),
        "representative_ids": representatives,
        "judging_input_policy": "judge representatives only after report review",
    }


def _near_duplicate_pairs(rows, threshold: float = 0.8, limit: int = 100):
    # Candidate blocking avoids an O(n²) all-pairs scan on the historical
    # corpus.  A pair can only score above zero if it shares a shingle.
    inverted = defaultdict(set)
    for index, (_row_id, shingles) in enumerate(rows):
        for shingle in shingles:
            inverted[shingle].add(index)
    pairs = []
    seen = set()
    for index, (left_id, left) in enumerate(rows):
        candidates = set()
        for shingle in left:
            candidates.update(inverted[shingle])
        for right_index in sorted(candidates):
            if right_index <= index or (index, right_index) in seen:
                continue
            seen.add((index, right_index))
            right_id, right = rows[right_index]
            union = left | right
            score = len(left & right) / len(union) if union else 1.0
            if score >= threshold and left != right:
                pairs.append({"left": left_id, "right": right_id,
                              "jaccard": round(score, 6)})
                if len(pairs) >= limit:
                    return pairs
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--shingle-width", type=int, default=5)
    parser.add_argument("--near-duplicate-threshold", type=float, default=0.8)
    parser.add_argument("--default-domain", choices=("english", "strict_c"))
    args = parser.parse_args()
    if args.shingle_width < 1 or not 0.0 <= args.near_duplicate_threshold <= 1.0:
        parser.error("shingle width must be positive and threshold must be in [0, 1]")
    result = classify(args.source, shingle_width=args.shingle_width,
                      near_duplicate_threshold=args.near_duplicate_threshold,
                      default_domain=args.default_domain)
    args.report.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "representative_ids"},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
