"""Accepted-corpus dump of code-verified computed rows for cmSamples filing (D-20261002-36).

Each non-duplicate inventory row is re-bound to its source line (the line must still hash to the recorded value), the
source row is verified by the independent recomputation in verify_computed_rows, and the inventory candidate must be one
the source row projects to. Only rows that pass every check are written. The dump is then filed with the usual
clear-sign catalog tool; the status of these samples says they were code-verified, not judge-accepted.

    python3 scripts/file_computed_rows.py --inventory inv.json --out accepted.dump
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tier_acceptance import project_row  # noqa: E402
from cli_judge_receipt import digest  # noqa: E402
from verify_c_trace_rows import row_key  # noqa: E402
from verify_computed_rows import Reject, verify_row  # noqa: E402


def _source_line(path, line):
    with Path(path).open("rb") as stream:
        for number, raw in enumerate(stream, 1):
            if number == line:
                return raw.rstrip(b"\r\n")
    raise ValueError("source line missing")


def verify_any(row: dict, sandbox: dict | None) -> None:
    """Direct strict-C trace rows (they carry code and testbench) need an `ok` native sandbox result for exactly this
    row; every other computed row goes through the prompt-text recomputation."""
    if row.get("domain") == "strict_c" and row.get("behavior") == "direct" and isinstance(row.get("code"), str):
        if sandbox is None or sandbox.get(row_key(row)) != "ok":
            raise Reject("strict-C trace row without an ok native sandbox result")
        msgs = row["messages"]
        if (row.get("target_turn_indices") != [2] or [m["role"] for m in msgs] != ["system", "user", "assistant"]
                or not msgs[2]["content"].splitlines()[-1].startswith("Final:")
                or not msgs[2]["content"].startswith("Working:")):
            raise Reject("strict-C trace row layout")
        return
    if row.get("domain") == "strict_c" and row.get("behavior") == "repair" and isinstance(row.get("mutant_code"), str):
        # D-20261002-104: a strict-C repair row needs an `ok` result of verify_repair_rows (trace image) for exactly this row
        if sandbox is None or sandbox.get(row_key(row)) != "ok":
            raise Reject("strict-C repair row without an ok repair-verifier result")
        if (row.get("target_turn_indices") != [4]
                or [m["role"] for m in row["messages"]] != ["system", "user", "assistant", "user", "assistant"]
                or not row["messages"][4]["content"].splitlines()[-1].startswith("Final:")):
            raise Reject("strict-C repair row layout")
        return
    if (row.get("domain") == "english" and row.get("behavior") in ("direct", "repair")
            and str(row.get("family", "")).startswith(("prop_", "exact_probability"))):
        _verify_english_logic(row)
        return
    verify_row(row)


def _verify_english_logic(row: dict) -> None:
    """mwQwen's English families (D-20261002-68, -75): independent text recomputation of the prompt, never the generator."""
    import verify_prob_text
    import verify_prop_text
    msgs = row["messages"]
    final = lambda text: text.rsplit("Final:", 1)[-1].strip()
    family, behavior = row["family"], row.get("behavior")
    if behavior == "repair" and family.startswith("prop_"):
        ok = verify_prop_text.verify_repair(msgs) and row.get("target_turn_indices") == [4]
    elif behavior == "direct" and family.startswith("prop_"):
        ok = verify_prop_text.verify_text(msgs[1]["content"]) == final(msgs[2]["content"]) and row.get("target_turn_indices") == [2]
    elif behavior == "direct" and family.startswith("exact_probability"):
        ok = verify_prob_text.verify_row(row) and row.get("target_turn_indices") == [2]
    else:
        ok = False
    if not ok:
        raise Reject(f"english logic row {family}/{behavior} fails its independent text verifier")


def build(inventory: Path, out: Path, sandbox: dict | None = None):
    inv = json.loads(inventory.read_text())
    lines, rejected, skipped = [], {}, 0
    for r in inv["rows"]:
        if r.get("dedupe_of"):
            skipped += 1
            continue
        origin = r["origins"][0]
        try:
            raw = _source_line(origin["source_file"], origin["line"])
            if hashlib.sha256(raw).hexdigest() != origin["row_sha256"]:
                raise Reject("source row changed")
            row = json.loads(raw)
            verify_any(row, sandbox)
            if r["candidate"] not in [p["candidate"] for p in project_row(row, origin["source_file"], origin["line"])]:
                raise Reject("candidate does not match the source row")
        except (Reject, KeyError, ValueError, IndexError, TypeError) as error:
            rejected[str(error)[:70]] = rejected.get(str(error)[:70], 0) + 1
            continue
        sample = digest({"domain": r["domain"], "candidate": r["candidate"]})
        lines.append(json.dumps({
            "accepted": True, "acceptance": "code_verified", "candidate": r["candidate"], "domain": r["domain"],
            "id": r["id"], "binding": digest({"acceptance": "code_verified", "row_sha256": origin["row_sha256"],
                                               "candidate_sha256": sample}),
            "sample_sha256": sample,
            "task": {"domain": r["domain"], "historical_origins": [{
                "raw_json": raw.decode("utf-8"),
                "origin": {"host": "hp", "path": origin["source_file"], "line": origin["line"],
                           "row_sha256": origin["row_sha256"]}}]}}, sort_keys=True))
    head = "code-verified-" + hashlib.sha256("\n".join(lines).encode()).hexdigest()[:12]
    out.write_text(f"{head} {inventory.name}\n" + "\n".join(lines) + ("\n" if lines else ""))
    return {"written": len(lines), "skipped_duplicates": skipped, "rejected": rejected}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--inventory", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--sandbox-results", type=Path, help="verify_c_trace_rows.py / verify_repair_rows.py results for strict-C trace and repair rows")
    a = ap.parse_args(argv)
    result = build(a.inventory, a.out, json.loads(a.sandbox_results.read_text()) if a.sandbox_results else None)
    print(json.dumps(result))
    return 0 if not result["rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
