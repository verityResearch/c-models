"""Independent native check of strict-C trace teacher rows (D-20261002-44).

A row asks "What does f_N(args) return? Trace without running." and answers with a derivation and `Final: <value>`.
This takes the C source and the call from the PROMPT TEXT only, compiles and runs exactly that call in the pinned
digest-bound sandbox image on Maple (no network, resource limits, strict warnings, ASan/UBSan), and compares the printed
value with the row's `Final:`. It also compiles the row's own code with its testbench and requires the asserts to pass.
The row generator's oracle is not consulted. Rows that do not compile, trip a sanitizer, time out, print something else
or disagree with their testbench are rejected.

    python3 scripts/verify_c_trace_rows.py --rows <normalized train.jsonl> [...] --out results.json
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import shlex
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

IMAGE = "cmodels-strict-c-verifier@sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "maple"]
ASK = re.compile(r"\n\nWhat does (f_\d+)\(([^)]*)\) return(?: for seed S=(-?\d+))?\? Trace without running\.\n?$")
FLAGS = "-std=c11 -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-sanitize-recover=all"

RUNNER = r'''#!/bin/bash
# Runs inside the sandbox: one directory per row, results written next to the sources.
one() {
  d=$1; cd "$d" || exit 0
  if ! gcc FLAGS prog.c -o prog 2> compile.err; then echo "COMPILE_ERROR" > result; return; fi
  out=$(timeout 10 ./prog 2> run.err); rc=$?
  if [ $rc -ne 0 ]; then echo "RUN_FAILED:$rc" > result; return; fi
  echo "OK:$out" > result
  if gcc FLAGS tbprog.c -o tbprog 2> tb.err && timeout 10 ./tbprog 2> tbrun.err; then echo OK > tbresult; else echo FAIL > tbresult; fi
}
export -f one
ls -d /job/r*/ | xargs -P 8 -I{} bash -c 'one {}'
'''.replace("FLAGS", FLAGS)


def parse_prompt(user: str):
    """(source, function, argument list) from the prompt text alone, or None."""
    m = ASK.search(user)
    if not m:
        return None
    source = user[:m.start()]
    function, raw_args, seed = m.group(1), m.group(2).strip(), m.group(3)
    if seed is not None:
        if raw_args != "S":
            return None
        args = [seed]
    else:
        args = [a.strip() for a in raw_args.split(",")]
    if not all(re.fullmatch(r"-?\d+", a) for a in args):
        return None
    return source, function, args


def final_of(assistant: str):
    lines = [l for l in assistant.splitlines() if l.startswith("Final:")]
    return lines[-1][len("Final:"):].strip() if len(lines) == 1 else None


def row_key(row: dict) -> str:
    return row["id"] if row.get("id") else hashlib.sha256(json.dumps(row, sort_keys=True).encode()).hexdigest()


def build_jobs(rows, root: Path):
    """Write one job directory per direct row; returns {dir name: (row key, expected final, parsed)}; rejects the rest."""
    jobs, rejected = {}, {}
    for number, row in enumerate(rows):
        key = row_key(row)
        if row.get("behavior") != "direct":
            continue
        parsed = parse_prompt(row["messages"][1]["content"])
        final = final_of(row["messages"][2]["content"])
        if parsed is None or final is None or not isinstance(row.get("code"), str) or not isinstance(row.get("testbench"), str):
            rejected[key] = "prompt, Final: line or code/testbench not usable"
            continue
        source, function, args = parsed
        directory = root / f"r{number:06d}"
        directory.mkdir(parents=True)
        call = f'{function}({", ".join(args)})'
        (directory / "prog.c").write_text('#include <stdio.h>\n' + source + f'\nint main(void) {{ printf("%d\\n", {call}); return 0; }}\n')
        (directory / "tbprog.c").write_text(row["code"] + "\n" + row["testbench"])
        jobs[directory.name] = (key, final)
    return jobs, rejected


def run_remote(root: Path, name: str) -> Path:
    """Ship the job directory to Maple, run it in the pinned image, bring the results back."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        tar.add(root, arcname="job")
    remote = f"/tmp/ctrace-{name}"
    subprocess.run(SSH + [f"rm -rf {remote} && mkdir -p {remote} && tar xz -C {remote} && chmod -R a+rwX {remote}/job"],
                   input=buffer.getvalue(), check=True, timeout=600)
    (root / "run.sh").write_text(RUNNER)
    subprocess.run(["scp", "-q", str(root / "run.sh"), f"maple:{remote}/run.sh"], check=True)
    docker = (f"docker run --rm --network none --memory 4g --pids-limit 512 --cap-drop ALL --security-opt no-new-privileges "
              f"-v {remote}/job:/job -v {remote}/run.sh:/run.sh:ro {IMAGE} bash /run.sh")
    subprocess.run(SSH + [docker], check=True, timeout=7200)
    out = subprocess.run(SSH + [f"cd {remote}/job && tar cz --exclude='*.c' --exclude=prog --exclude=tbprog $(ls -d r*/)"],
                         capture_output=True, check=True, timeout=1200).stdout
    result_dir = Path(tempfile.mkdtemp(prefix="ctrace-results-"))
    with tarfile.open(fileobj=io.BytesIO(out), mode="r:gz") as tar:
        tar.extractall(result_dir)
    subprocess.run(SSH + [f"rm -rf {remote}"], check=False)
    return result_dir


def judge(jobs: dict, results: Path) -> dict:
    out = {}
    for name, (key, final) in jobs.items():
        r = (results / name / "result")
        t = (results / name / "tbresult")
        printed = r.read_text().strip() if r.exists() else "NO_RESULT"
        tb = t.read_text().strip() if t.exists() else "NO_RESULT"
        if printed == f"OK:{final}" and tb == "OK":
            out[key] = "ok"
        elif not printed.startswith("OK:"):
            out[key] = f"native run: {printed}"
        elif printed != f"OK:{final}":
            out[key] = f"printed {printed[3:]!r} but Final is {final!r}"
        else:
            out[key] = f"testbench: {tb}"
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", type=Path, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rows = [json.loads(l) for p in a.rows for l in p.read_text().splitlines() if l.strip()]
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "job"
        root.mkdir()
        jobs, rejected = build_jobs(rows, root)
        results = judge(jobs, run_remote(root, hashlib.sha256(str(a.rows).encode()).hexdigest()[:10])) if jobs else {}
    results.update({k: f"rejected before run: {v}" for k, v in rejected.items()})
    a.out.write_text(json.dumps(results, indent=1, sort_keys=True))
    counts = {}
    for v in results.values():
        counts["ok" if v == "ok" else v.split(":")[0][:40]] = counts.get("ok" if v == "ok" else v.split(":")[0][:40], 0) + 1
    print(json.dumps({"direct_rows_checked": len(results), "outcomes": counts}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
