"""Normalize externally authored family rows into the tier input layout (D-20261002-44).

Reads <src>/<family>/T<n>V<m>/strict-c-teacher/train.jsonl, keeps only the fields the tier pipeline reads, adds the ones it
requires (id from the chat, corpus_version from the directory, partition train, split group per family) and writes compact
JSON to <out>/T<n>V<m>/strict-c-teacher/train.jsonl. Nothing is judged or accepted here.

    python3 scripts/normalize_family_rows.py --src out --out normalized --families gcd clamp ...
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

JSON_ASKS = ("Return JSON with keys \"missing\" and \"next_action\".", "Answer in JSON with the keys missing and next_action.",
             "Respond only with JSON of the form {\"missing\": ..., \"next_action\": ...}.",
             "If something is missing, reply as JSON: missing and next_action.")
def structure_of(row: dict, family: str, tier_dir: str) -> str:
    """Structure id for the dataset builder's per-structure cap: the family, tier and behaviour plus the shape of the task
    text with its numbers blanked, so rows that differ only in constants or seeds share a structure and the cap limits
    near-duplicates instead of a whole family."""
    user = row["messages"][1]["content"]
    shape = re.sub(r"-?\d+", "0", user.split("\n\nWhat does")[0])
    return f"{family}:{tier_dir}:{row.get('behavior')}:" + hashlib.sha256(shape.encode()).hexdigest()[:12]


KEEP = ("behavior", "family", "messages", "target_turn_indices", "code", "testbench")


def clarification_variants(row: dict, family: str, tier_dir: str) -> list:
    """The family's clarification row answers in JSON without being asked. Contract (D-20261002-44): a prompt that asks for
    JSON gets exactly the compact {"missing","next_action"} object, and a prompt that does not gets plain text. Both
    variants are built from the same masked prompt."""
    answer = json.loads(row["messages"][2]["content"])
    if set(answer) != {"missing", "next_action"}:
        raise ValueError("unexpected clarification answer")
    user = row["messages"][1]["content"]
    ask = JSON_ASKS[int(hashlib.sha256(user.encode()).hexdigest(), 16) % len(JSON_ASKS)]
    as_json = json.loads(json.dumps(row))
    as_json["messages"][1]["content"] = user.rstrip() + " " + ask
    as_json["messages"][2]["content"] = json.dumps(answer, sort_keys=True, separators=(",", ":"))
    plain = json.loads(json.dumps(row))
    plain["messages"][2]["content"] = (f"I cannot finish: {answer['missing']} is not stated. "
                                       "Please provide it so I can continue.")
    return [normalize(as_json, family, tier_dir), normalize(plain, family, tier_dir)]


def normalize(row: dict, family: str, tier_dir: str) -> dict:
    out = {k: row[k] for k in KEEP if k in row}
    out.update(domain="strict_c", corpus_version=tier_dir, partition="train", split_group=f"v2-mwqwen-{family}",
               review_status="generated_computed", permitted_use=["development_train"], label_basis="computed_by_code")
    out["id"] = hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
    out["structure_id"] = structure_of(row, family, tier_dir)
    if out.get("behavior") != "direct":
        out.pop("code", None)
        out.pop("testbench", None)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", nargs="+", required=True)
    a = ap.parse_args(argv)
    groups, seen, dup = {}, set(), 0
    for family in a.families:
        for path in sorted((a.src / family).glob("T*V*/strict-c-teacher/train.jsonl")):
            tier_dir = path.parts[-3]
            if not re.fullmatch(r"T[1-9]V[0-9]+", tier_dir):
                raise SystemExit(f"unexpected tier directory {tier_dir}")
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                raw = json.loads(line)
                variants = (clarification_variants(raw, family, tier_dir) if raw.get("behavior") == "clarification"
                            else [normalize(raw, family, tier_dir)])
                for row in variants:
                    if row["id"] in seen:
                        dup += 1
                        continue
                    seen.add(row["id"])
                    groups.setdefault(tier_dir, []).append(row)
    for tier_dir, rows in sorted(groups.items()):
        path = a.out / tier_dir / "strict-c-teacher" / "train.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows))
    print(json.dumps({"tiers": {k: len(v) for k, v in sorted(groups.items())}, "duplicate_ids_dropped": dup}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
