#!/usr/bin/env python3
"""Batch gate 3 (D-20261002-120): run the production admit gate `admit_c_quad` over a JSONL of quadruplets, in parallel.

    python3 admit_quads_batch.py <quads.jsonl> <out.jsonl> [--procs 8] [--workspace <pinned analyzer workspace>] [--docker-timeout 120]

Each input line: {"id", "code", "testbench", "instruction", "reasoning"}. Each output line: {"id", "admitted", "failure_kind", "seconds"}.
A row that raises is written with admitted=null and the error (an infrastructure result, never a verdict). The gate runs only in
the pinned verifier image (container_mode); launch it on an analyzer host with the lane pattern (sudo systemd-run --slice=analyzer.slice
-p User=... -p SupplementaryGroups=docker env DOCKER_HOST=unix:///run/analyzer-docker.sock ...). Measured (D-20261002-120): one
admit_c_quad call takes about 3.5 s on slate and about 7 s on maple under full analyzer load (early testbench rejects; a full
admission runs more adequacy checks), so keep the per-call timeout at 120 s or more and run several rows in parallel.
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

WS = os.environ.get("ANALYZER_WORKSPACE", os.path.expanduser("~/c-models-workspaces/historic-hr-971d1589"))


def main(argv):
    src, dst = argv[0], argv[1]
    procs = int(argv[argv.index("--procs") + 1]) if "--procs" in argv else 8
    dt = int(argv[argv.index("--docker-timeout") + 1]) if "--docker-timeout" in argv else 120
    ws = argv[argv.index("--workspace") + 1] if "--workspace" in argv else WS
    sys.path[:0] = [ws + "/strict_c_pipeline", ws + "/scripts"]
    os.chdir(ws)
    os.environ.setdefault("STRICT_C_COMPILE_EXEC", "1")   # D-20261002-122: one compile container per engine, parity-checked
    import mutation_library as ML
    eng = ML._activate_strict_engine()
    verifier = eng.VerificationEngine(container_mode=True, container_image="cmodels-strict-c-verifier:ubuntu24", docker_timeout=dt)
    rows = [json.loads(l) for l in open(src) if l.strip()]

    def one(r):
        t = time.time()
        try:
            out = eng.admit_c_quad(verifier, {"code": r["code"], "testbench": r.get("testbench", ""), "instruction": r.get("instruction", ""),
                                              "reasoning": r.get("reasoning", "")})
            return {"id": r.get("id"), "admitted": bool(out.get("admitted")),
                    "failure_kind": (out.get("verification") or {}).get("failure_kind"), "seconds": round(time.time() - t, 1)}
        except Exception as e:                     # infrastructure, not a verdict
            return {"id": r.get("id"), "admitted": None, "error": repr(e)[:200], "seconds": round(time.time() - t, 1)}

    with ThreadPoolExecutor(procs) as pool, open(dst, "w") as fh:
        n = adm = err = 0
        for res in pool.map(one, rows):
            fh.write(json.dumps(res) + "\n"); n += 1; adm += res["admitted"] is True; err += res["admitted"] is None
    verifier.close_compile_containers()
    print(json.dumps({"rows": n, "admitted": adm, "errors": err}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
