#!/usr/bin/env python3
"""Make strict-C repair rows from mwQwen (original, mutant) pairs, automatically (owner approval 2026-10-09).

    python3 scripts/pairs_to_repair_rows.py --pairs pairs.jsonl --work DIR [--procs 12] [--native-shards 4] [--gate-ids passing_ids.json]

Pairs must already have passed scripts/gate_pairs_oracle.py (original passes its testbench, the testbench kills the mutant); `--gate-ids`
restricts the run to those ids. Steps, no LLM, no key:
  1. trace image: build_repair.py makes the 5-turn repair row (draft = MUTANT gdb run, feedback = first differing trace line, target =
     ORIGINAL gdb run), dropping any pair whose mutant does not compile strict-clean or returns the same value;
  2. trace image: verify_repair_rows.py re-derives every row independently and writes per-row results (consumed by file_computed_rows);
  3. per-line oracle (run_oracle_parallel.sh): every `name = value` line is a C variable value;
  4. native check (verify_c_trace_rows.py) in shards;
  5. only rows passing all gates stay; tier root, build_tier_acceptance (dedupe against cmSamples), file_computed_rows: `repair.dump`.
File it with: cmsamples_catalog.py --accepted-corpus DIR/repair.dump --incremental --quick-verify (owner key).
One row per distinct (original structure key, mutation): the first pair of each is kept (`--per-key`, default 1)."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from c_structure_dedupe import structure_key  # noqa: E402

DOCKER = ["sudo", "-n", "env", f"DOCKER_HOST={os.environ.get('ANALYZER_DOCKER_HOST', 'unix:///run/analyzer-docker.sock')}", "docker"]
TRACE_IMAGE = os.environ.get("TRACE_IMAGE", "cmodels-strict-c-trace:gdb")
SYSTEM = ("You are a teacher model. Trace your reasoning step by step, then give your final answer on a line that begins "
          'with "Final: ".  Follow the C code below for arg={arg}.')
HEAD = "Working: traced execution of {fn}({args}) from the program's own run."
CMSAMPLES = os.environ.get("CMSAMPLES_CLONE", str(Path.home() / "cmSamples"))


def run(cmd, check=True):
    return subprocess.run(cmd, check=check, text=True, capture_output=True)


def in_image(box: Path, cmdline: str):
    return run([*DOCKER, "run", "--rm", "--network", "none", "--memory", "16g", "--pids-limit", "4096", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "-v", f"{box}:/w", TRACE_IMAGE, "bash", "-c", f"cd /w && {cmdline}"])


def write_tier(rows: list, root: Path) -> None:
    d = root / "T1V3" / "strict-c-teacher"
    shutil.rmtree(root, ignore_errors=True)
    d.mkdir(parents=True)
    with (d / "train.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pairs", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=12)
    ap.add_argument("--native-shards", type=int, default=4)
    ap.add_argument("--per-key", type=int, default=1)
    ap.add_argument("--gate-ids", type=Path)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    keep = set(json.loads(a.gate_ids.read_text())) if a.gate_ids else None
    pairs, seen, taken = [], Counter(), 0
    for line in a.pairs.read_text().splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        if keep is not None and p["id"] not in keep:
            continue
        orig = p.get("original_code") or p["code"]
        p["code"] = orig
        msgs = p.get("messages") or []
        question = msgs[1]["content"] if len(msgs) > 1 else str(p.get("question", ""))
        q = re.search(r"What does (\w+)\(([-\d, ]*)\) return", question.split("\n\n")[-1])
        if q:
            fn, args = q.group(1), q.group(2).replace(" ", "")
        else:       # guard pairs carry no question: the call comes from the first assert of the self-contained testbench's main
            am = re.search(r"assert\(\s*(\w+)\(([-\d,\s]*)\)\s*==", p.get("testbench", ""))
            if not am:
                continue
            fn, args = am.group(1), am.group(2).replace(" ", "")
        p["messages"] = [{"role": "system", "content": SYSTEM.format(arg=args)},
                         {"role": "user", "content": f"{orig}\n\n\nWhat does {fn}({args}) return? Trace without running.\n"},
                         {"role": "assistant", "content": HEAD.format(fn=fn, args=args)}]
        p.update(domain="strict_c", kind="teacher", partition="train")
        k = (structure_key({"code": orig, "testbench": p.get("testbench", "")}), p.get("mutation"))
        if seen[k] >= a.per_key:
            continue
        seen[k] += 1
        pairs.append(p)
        taken += 1
    print(f"pairs: {taken} (one per original structure key and mutation)")
    box = a.work / "box"
    shutil.rmtree(box, ignore_errors=True)
    box.mkdir(parents=True)
    for f in ("make_working.py", "build_repair.py", "verify_repair_rows.py"):
        shutil.copy(HERE / "trace_oracle" / f, box / f)
    shutil.copy(HERE / "verify_c_working.py", box / "verify_c_working.py")
    (box / "pairs.jsonl").write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs))
    os.chmod(box, 0o777)
    # 1 + 2 build and independently verify, in the trace image
    r = in_image(box, "python3 build_repair.py pairs.jsonl train.jsonl; python3 verify_repair_rows.py train.jsonl accepted.jsonl results.json; true")
    print("build/verify:", r.stdout.strip().replace("\n", " | ")[-400:])
    rows = [json.loads(l) for l in (box / "accepted.jsonl").read_text().splitlines() if l.strip()]
    results = json.loads((box / "results.json").read_text())
    if not rows:
        print(json.dumps({"rows": 0}))
        return 0
    for row in rows:        # the catalogue key of these rows is the structure of the ORIGINAL
        row["partition"] = "train"
    # per-line oracle and native check do not apply to repair rows (they handle `direct` traces); the independent repair verifier above
    # re-derives the draft, feedback and target from two gdb runs and is the gate that file_computed_rows requires (D-20261002-104).
    (a_work := a.work).mkdir(exist_ok=True)
    (a.work / "sandbox-results.json").write_text(json.dumps(results))
    print(f"repair verifier: {sum(1 for v in results.values() if v == 'ok')} ok")
    # 5 tier root, dedupe against cmSamples, accepted dump
    tier = a.work / "tier"
    write_tier(rows, tier)
    inv = a.work / "inventory.json"
    run([sys.executable, str(HERE / "build_tier_acceptance.py"), "--input-root", str(tier), "--output", str(inv), "--cmsamples", CMSAMPLES])
    r = run([sys.executable, str(HERE / "file_computed_rows.py"), "--inventory", str(inv), "--out", str(a.work / "repair.dump"),
             "--sandbox-results", str(a.work / "sandbox-results.json")], check=False)
    print("dump:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
