#!/usr/bin/env python3
"""Pair oracle gate for mwQwen strict-C repair pairs: the ORIGINAL must pass its testbench in the pinned verifier, the MUTANT must
fail it by the testbench (not by a compile or sanitizer fault). Usage on an analyzer host (see admit_quads_batch.py for the lane launch):

    python3 gate_pairs_oracle.py <pairs.jsonl> <out.jsonl> [--procs 8] [--workspace WS] [--docker-timeout 120]

Output per pair id: {id, mutation, orig_ok, mutant_ok, mutant_failure_kind, error}. A row that raises has orig_ok=null (infrastructure)."""
from __future__ import annotations
import json, os, sys, time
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
    v = eng.VerificationEngine(container_mode=True, container_image="cmodels-strict-c-verifier:ubuntu24", docker_timeout=dt)
    rows = [json.loads(l) for l in open(src) if l.strip()]
    cache = {}

    def run(code, tb):
        k = (code, tb)
        if k not in cache:
            cache[k] = v.verify_c_code(code, tb)
        return cache[k]

    def split_tb(orig, tb):
        # a self-contained testbench embeds the original function; replace it by prototypes so code and testbench link
        import re
        body = orig.strip()
        if body not in tb:
            return tb
        protos = "".join(m.group(1).strip() + ";\n" for m in re.finditer(r"^((?:static\s+)?[A-Za-z_][\w\s\*]*?\b\w+\s*\([^;{)]*\))\s*\{", body, re.M)
                         if not m.group(1).lstrip().startswith("static"))
        return tb.replace(body, protos)

    def one(r):
        try:
            orig = r.get("original_code") or r["code"]
            tb = split_tb(orig, r["testbench"])
            o = run(orig, tb)
            m = run(r["mutant_code"], tb)
            return {"id": r["id"], "mutation": r.get("mutation"), "orig_ok": bool(o.get("success")), "orig_kind": o.get("failure_kind"),
                    "mutant_ok": bool(m.get("success")), "mutant_failure_kind": m.get("failure_kind")}
        except Exception as e:
            return {"id": r.get("id"), "orig_ok": None, "error": repr(e)[:200]}

    with ThreadPoolExecutor(procs) as pool, open(dst, "w") as fh:
        for res in pool.map(one, rows):
            fh.write(json.dumps(res) + "\n")
    v.close_compile_containers()
    print("done", len(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
