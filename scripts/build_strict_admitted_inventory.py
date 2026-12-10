"""Inventory of analyzer-admitted historic strict-C samples for judge review (D-20261002-23).

Each admitted sample (verified by the pinned strict-C oracle in the historic re-run) is traced to its source
line through the run's audit log (sample_key), projected to the strict_c candidate, and recorded with the
source line's sha256 so the selector can re-derive it. Nothing here is accepted or training eligible.

    python3 scripts/build_strict_admitted_inventory.py --root <dir with sample/ rq-w2/ admitted/> --out inv.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from admit_output_candidates import item_quad, sample_key_from_quad  # noqa: E402
from c_structure_dedupe import KEY_VERSION as STRUCTURE_KEY_VERSION, structure_key  # noqa: E402
from cli_judge_receipt import digest  # noqa: E402
from prepare_frontier_history import project_candidate  # noqa: E402
from teacher_judge_domain import RECORDED_SOURCE, candidate_quad_sha256  # noqa: E402


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build(root: Path, out: Path) -> dict:
    # sample_key -> (hp source file, line), from the audit logs of every shard.
    where = {}
    # every group directory under root (the original sample and rq-w2, and one directory per re-shard generation or host)
    for group in sorted(g.name for g in root.iterdir() if g.is_dir() and g.name != "admitted"):
        for audit in sorted((root / group).glob("audit-*.jsonl")):
            for raw in audit.read_text().splitlines():
                entry = json.loads(raw)
                if entry.get("admitted") is True:
                    where.setdefault(entry["sample_key"], (root / group / Path(entry["path"]).name, entry["line"]))
    lines, hashes, rows, seen, dropped = {}, {}, [], {}, {"no_source": 0, "duplicate": 0, "unprojectable": 0, "quad_mismatch": 0}
    for path in sorted((root / "admitted").glob("*/admitted-*.json")):
        doc = json.loads(path.read_text())
        for sample in doc["samples"] if isinstance(doc, dict) and "samples" in doc else doc:
            quad = sample["quadruplet"]
            if sample.get("verified") is not True or (sample.get("verification") or {}).get("success") is not True:
                continue
            key = sample_key_from_quad(item_quad(quad))
            if key not in where:
                dropped["no_source"] += 1
                continue
            source, line = where[key]
            if source not in lines:
                data = source.read_bytes()
                lines[source], hashes[source] = data.splitlines(), _sha(data)
            raw = lines[source][line - 1]
            try:
                candidate, mapping = project_candidate("strict_c", json.loads(raw))
            except (ValueError, KeyError):
                dropped["unprojectable"] += 1
                continue
            analyzer_quad = {"instruction": quad.get("instruction"), "code": quad.get("code"),
                             "testbench": quad.get("testbench"), "reasoning": quad.get("reasoning")}
            try:
                mismatch = candidate_quad_sha256(candidate) != hashlib.sha256(json.dumps(
                    analyzer_quad, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            except KeyError:
                mismatch = True
            if mismatch:  # the recorded admission must be about exactly these bytes
                dropped["quad_mismatch"] += 1
                continue
            identity = digest({"domain": "strict_c", "candidate": candidate})
            if identity in seen:
                dropped["duplicate"] += 1
                continue
            seen[identity] = True
            rows.append({"id": identity, "domain": "strict_c", "kind": "strict_admitted", "candidate": candidate,
                         "sample_key": key, "structure_key": structure_key(candidate),
                         "origins": [{"source_file": str(source), "line": line, "row_sha256": _sha(raw),
                                      "file_sha256": hashes[source], "field_mapping": mapping}],
                         "oracle": {"attempts": sample.get("attempts"),
                                    "verification_success": (sample.get("verification") or {}).get("success")},
                         "admission": {"source": RECORDED_SOURCE, "sample_key": key,
                                       "quad_sha256": candidate_quad_sha256(candidate),
                                       "verification": sample["verification"], "attempts": sample.get("attempts"),
                                       "admitted_file_sha256": _sha(path.read_bytes())}})
    inv = {"kind": "strict_admitted_inventory", "structure_key_version": STRUCTURE_KEY_VERSION, "rows": rows, "dropped": dropped,
           "structures": len({r["structure_key"] for r in rows})}
    out.write_text(json.dumps(inv, sort_keys=True))
    return inv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    inv = build(a.root, a.out)
    print(json.dumps({"rows": len(inv["rows"]), "structures": inv["structures"], "dropped": inv["dropped"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
