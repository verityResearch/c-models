#!/usr/bin/env python3
"""Independent re-execution check for trace-v2 smart_contract rows (D-20261002-133, cmDev lane).

For every theme dir (specs.jsonl + frozen train/eval.jsonl) it re-runs sc_trace_harness on the EXACT specs into a temp dir and
requires, per frozen row id: identical `trace_steps` (the intermediate states, not just the final answer) AND identical answer.
It then re-derives structural invariants from the row itself, independent of the generator:
  * the think's last two lines are `Result (decimal): N` and `Result (32-byte hex): 0x..` and N == int(hex);
  * the hex equals the answer; the target is `<think>\\n...\\n</think>\\nAnswer: <answer>`; total think <= 6500 chars;
  * every non-elided think line `note = value` appears, in order, in the stored trace_steps.
Any failure marks the row bad. Run with ~/sc-oracle/evm-venv/bin/python.

    sc_trace_recheck.py <root-glob-dir>...   prints per-dir totals; writes bad ids to <dir>/recheck_bad.json; exit 1 on any bad row."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HARNESS = Path(__file__).resolve().parents[1] / "generators" / "sc_trace_harness.py"
MAX_CHARS = 6500


def regen(specs: Path, family: str):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([sys.executable, str(HARNESS), "--specs", str(specs), "--family", family, "--outdir", tmp],
                       capture_output=True, text=True)
        out = {}
        for sp in ("train", "eval"):
            p = Path(tmp) / f"{sp}.jsonl"
            if p.exists():
                for line in p.read_text().splitlines():
                    if line.strip():
                        r = json.loads(line)
                        out[r["id"]] = r
    return out


def structural_ok(r) -> str | None:
    think, answer, target = r["think"], r["answer"], r["target"]
    if len(think) > MAX_CHARS:
        return "think over budget"
    if target != f"<think>\n{think}\n</think>\nAnswer: {answer}":
        return "target not think+answer"
    lines = think.split("\n")
    if len(lines) < 3:
        return "think too short"
    if answer == "reverts":
        return "reverting rows carry no trace"
    dec_line, hex_line = lines[-2], lines[-1]
    md = re.fullmatch(r"Result \(decimal\): (\d+)", dec_line)
    mh = re.fullmatch(r"Result \(32-byte hex\): (0x[0-9a-f]{64})", hex_line)
    if not md or not mh:
        return "missing decimal/hex result lines"
    if mh.group(1) != answer or int(md.group(1)) != int(answer, 16):
        return "result lines disagree with answer"
    steps = [f"{n} = {v}" for n, v in r["trace_steps"]]
    it = iter(steps)
    for ln in lines[:-2]:
        if re.fullmatch(r"\.\.\. \(\d+ steps elided\) \.\.\.", ln):
            continue
        if not any(ln == s for s in it):
            return "think line not found in trace_steps order"
    return None


def main(argv=None) -> int:
    dirs = [Path(a) for a in (argv or sys.argv[1:])]
    total = bad_total = 0
    for d in dirs:
        specs = d / "specs.jsonl"
        if not specs.exists():
            continue
        fam = re.sub(r"-s\d+$", "", d.name)
        fresh = regen(specs, fam)
        bad = []
        for sp in ("train", "eval"):
            f = d / f"{sp}.jsonl"
            if not f.exists():
                continue
            for line in f.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                total += 1
                g = fresh.get(r["id"])
                why = None
                if g is None:
                    why = "not reproduced by re-execution"
                elif g["trace_steps"] != r["trace_steps"]:
                    why = "trace_steps differ on re-execution"
                elif g["answer"] != r["answer"]:
                    why = "answer differs on re-execution"
                else:
                    why = structural_ok(r)
                if why:
                    bad.append({"id": r["id"], "why": why})
        (d / "recheck_bad.json").write_text(json.dumps(bad))
        bad_total += len(bad)
    print(f"sc_trace_recheck: {total - bad_total}/{total} rows pass, bad {bad_total}")
    return 1 if bad_total else 0


if __name__ == "__main__":
    sys.exit(main())
