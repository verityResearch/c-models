#!/usr/bin/env python3
"""Make coop-accepted `canned_prose` samples trainable, automatically (D-20261002-115).

    python3 scripts/coop_make_trainable.py --dump accepted.dump --work DIR [--procs 16] [--native-shards 8] [--per-sample 2]

One command, no LLM, no key. For the flagged accepts of a coop accepted-corpus dump (made by coop_accept.py):
  1. trace image (hp analyzer docker): coop_trace_rows.py reads every call the sample's own testbench asserts and writes a direct
     teacher row whose Working text comes from the program's OWN gdb run (the canned evidence is dropped);
  2. per-line oracle in the same sandbox (run_oracle_parallel.sh): every `name = value` line must be a C variable value;
  3. independent native Final check (verify_c_trace_rows.py, pinned verifier image on maple), in parallel shards;
  4. only rows that pass BOTH gates stay; the tier root is written canonically (sorted keys) with `partition: train`;
  5. build_tier_acceptance (dedupe against cmSamples) and file_computed_rows with the native results: `trainable.dump`.
File it with: cmsamples_catalog.py --accepted-corpus DIR/trainable.dump --incremental --quick-verify (owner key). The rows are
code-verified tier rows, training split `train`; the dedupe gate, exclusion lists and caps still apply to every build.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCKER = ["sudo", "-n", "env", f"DOCKER_HOST={os.environ.get('ANALYZER_DOCKER_HOST', 'unix:///run/analyzer-docker.sock')}", "docker"]
TRACE_IMAGE = os.environ.get("TRACE_IMAGE", "cmodels-strict-c-trace:gdb")
CMSAMPLES = os.environ.get("CMSAMPLES_CLONE", str(Path.home() / "cmSamples"))


def run(cmd, **kw):
    return subprocess.run(cmd, check=kw.pop("check", True), text=True, capture_output=True, **kw)


def trace_rows(dump: Path, work: Path, procs: int, per_sample: int) -> Path:
    box = work / "box"
    if box.exists():
        shutil.rmtree(box, ignore_errors=True)
    box.mkdir(parents=True)
    for f in ("make_working.py", "build_repair.py", "coop_trace_rows.py"):
        shutil.copy(HERE / "trace_oracle" / f, box / f)
    shutil.copy(HERE / "verify_c_working.py", box / "verify_c_working.py")
    shutil.copy(dump, box / "in.dump")
    os.chmod(box, 0o777)
    r = run([*DOCKER, "run", "--rm", "--network", "none", "--memory", "16g", "--pids-limit", "4096", "--cap-drop", "ALL",
             "--security-opt", "no-new-privileges", "-v", f"{box}:/w", TRACE_IMAGE, "bash", "-c",
             f"cd /w && python3 coop_trace_rows.py in.dump rows.jsonl --procs {procs} --per-sample {per_sample}"])
    print("trace:", r.stdout.strip().splitlines()[-1])
    return box / "rows.jsonl"


def write_tier(rows: list, root: Path) -> None:
    d = root / "T1V3" / "strict-c-teacher"
    shutil.rmtree(root, ignore_errors=True)
    d.mkdir(parents=True)
    with (d / "train.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dump", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--procs", type=int, default=16)
    ap.add_argument("--native-shards", type=int, default=8)
    ap.add_argument("--per-sample", type=int, default=2)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    rows_path = trace_rows(a.dump, a.work, a.procs, a.per_sample)
    rows = [json.loads(l) for l in rows_path.read_text().splitlines() if l.strip()]
    if not rows:
        print(json.dumps({"rows": 0}))
        return 0
    # 2 per-line oracle
    tier0 = a.work / "tier0"
    write_tier(rows, tier0)
    oracle = a.work / "oracle.json"
    env = {**os.environ, "DOCKER_HOST": "unix:///run/analyzer-docker.sock"}
    subprocess.run(["sudo", "-n", "env", f"DOCKER_HOST={env['DOCKER_HOST']}", "bash", str(HERE / "trace_oracle" / "run_oracle_parallel.sh"),
                    str(tier0), str(oracle), str(a.procs)], check=True, capture_output=True, text=True)
    ok_oracle = {k for k, v in json.loads(oracle.read_text()).items() if v == "ok"}
    rows = [r for r in rows if r["id"] in ok_oracle]
    print(f"oracle: {len(ok_oracle)} ok")
    # 3 native Final check in shards
    n = max(1, a.native_shards)
    shard_files = []
    for i in range(n):
        p = a.work / f"native-in-{i}.jsonl"
        p.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows[i::n]))
        shard_files.append(p)

    def native(i):
        out = a.work / f"native-{i}.json"
        run([sys.executable, str(HERE / "verify_c_trace_rows.py"), "--rows", str(shard_files[i]), "--out", str(out)], check=False)
        return json.loads(out.read_text()) if out.exists() else {}

    with ThreadPoolExecutor(max_workers=n) as pool:
        parts = list(pool.map(native, range(n)))
    native_res = {k: v for part in parts for k, v in part.items()}
    (a.work / "native.json").write_text(json.dumps(native_res))
    rows = [r for r in rows if native_res.get(r["id"]) == "ok"]
    print(f"native: {len(rows)} ok")
    # 4/5 tier root, inventory (dedupe against cmSamples), accepted dump
    tier = a.work / "tier"
    write_tier(rows, tier)
    inv = a.work / "inventory.json"
    run([sys.executable, str(HERE / "build_tier_acceptance.py"), "--input-root", str(tier), "--output", str(inv), "--cmsamples", CMSAMPLES])
    r = run([sys.executable, str(HERE / "file_computed_rows.py"), "--inventory", str(inv), "--out", str(a.work / "trainable.dump"),
             "--sandbox-results", str(a.work / "native.json")], check=False)
    print("dump:", r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-300:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
