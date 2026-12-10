#!/usr/bin/env python3
"""Structure-family dedupe for historic strict-C candidates (D-20261002-05).

``c-structure-v1`` key: sha256 over the code and testbench after removing
comments, collapsing whitespace, mapping numbered identifiers (``name_123``) to
``name_N`` and integer literals to ``K``. At most ``--per-structure`` rows per key
(lowest candidate id first) are kept for the analyzer; every other row becomes
an alias of the key. Nothing is deleted or rewritten, and aliases carry no
verdict.

    python3 scripts/c_structure_dedupe.py --inventory <inventory.sqlite3> \
        --ids <representatives.json> --out <dir> [--per-structure 5]
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sqlite3
from pathlib import Path

KEY_VERSION = "c-structure-v2"
V1 = "c-structure-v1"
_COMMENT = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)
_STRING = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_NUMBERED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*?)_\d+\b")
_INT = re.compile(r"\b(?:0[xX][0-9a-fA-F]+|\d+)[uUlL]*\b")
_SPACE = re.compile(r"\s+")


def normalize(source: str, version: str = KEY_VERSION) -> str:
    """Strip comments, keep string literals verbatim, abstract numbered names and integers.

    v1 numbered its literal placeholders with bare digits, so the integer pass rewrote them to ``K`` and every string or
    char literal collapsed to one token. v2 spells the placeholder with letters so literals really stay verbatim."""
    source = _COMMENT.sub(" ", source)
    strings = []
    v1 = version == V1

    def keep(match):
        strings.append(match.group(0))
        return f"\x00{len(strings) - 1}\x00" if v1 else f"\x00lit{len(strings) - 1}lit\x00"

    source = _STRING.sub(keep, source)
    source = _NUMBERED.sub(r"\1_N", source)
    source = _INT.sub("K", source)
    source = _SPACE.sub(" ", source).strip()
    if v1:
        return re.sub(r"\x00(\d+)\x00", lambda m: strings[int(m.group(1))], source)
    return re.sub(r"\x00lit(\d+)lit\x00", lambda m: strings[int(m.group(1))], source)


def structure_key(candidate: dict, version: str = KEY_VERSION) -> str:
    payload = json.dumps({"version": version, "code": normalize(candidate.get("code", ""), version),
                          "testbench": normalize(candidate.get("testbench", ""), version)}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True, help="JSON list or {key: id} map of candidate ids")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--per-structure", type=int, default=5)
    a = ap.parse_args(argv)
    if a.per_structure < 1:
        raise SystemExit("--per-structure must be >= 1")
    raw = json.loads(a.ids.read_text())
    wanted = set(raw.values() if isinstance(raw, dict) else raw)
    db = sqlite3.connect(f"file:{a.inventory}?mode=ro", uri=True)
    groups = collections.defaultdict(list)
    malformed = []
    for cid, domain, text in db.execute("SELECT id, domain, candidate FROM candidates WHERE domain='strict_c' ORDER BY id"):
        if cid not in wanted:
            continue
        try:
            groups[structure_key(json.loads(text))].append(cid)
        except (json.JSONDecodeError, TypeError, AttributeError):
            malformed.append(cid)
    a.out.mkdir(parents=True, exist_ok=True)
    keep = []
    with (a.out / "aliases.jsonl").open("w") as fh:
        for key, ids in sorted(groups.items()):
            keep.extend(ids[:a.per_structure])
            for cid in ids[a.per_structure:]:
                fh.write(json.dumps({"id": cid, "structure_key": key, "kept": ids[:a.per_structure],
                                     "reason": f"{KEY_VERSION} quota {a.per_structure}"}) + "\n")
    (a.out / "keep.json").write_text(json.dumps(sorted(keep)) + "\n")
    sizes = collections.Counter(len(v) for v in groups.values())
    summary = {"key_version": KEY_VERSION, "per_structure": a.per_structure, "input": len(wanted & {i for v in groups.values() for i in v}) + len(malformed),
               "structures": len(groups), "kept": len(keep), "aliased": sum(len(v) - min(len(v), a.per_structure) for v in groups.values()),
               "malformed": len(malformed), "largest_structures": sorted((len(v) for v in groups.values()), reverse=True)[:10],
               "singleton_structures": sizes.get(1, 0)}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
