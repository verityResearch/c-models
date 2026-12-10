#!/usr/bin/env python3
"""Strict-C cooperative-judge STAGE 1: a deterministic, oracle-grounded false-accept detector (no LLM, no tokens).

The GCC/sandbox oracle already decided admit/reject; it never rescues a reject and this never changes that. What it adds is an
adversarial testbench-discrimination probe BEYOND the admit gate's built-in one: for each analyzer-ADMITTED quad it generates a set
of semantics-changing, still-compiling mutants of the candidate code and re-runs the production admit gate (`admit_c_quad`, same
pinned sandbox) with the ORIGINAL testbench. If any mutant is still admitted, the testbench does not discriminate that change, so the
original admit is a false-accept candidate (the code could be wrong in that way and still pass). Output is reject-only: it flags /
demotes, never promotes, never admits anything the oracle rejected.

    python3 scripts/coop_judge_c.py <admitted_quads.jsonl> <out.jsonl> [--procs 8] [--mutants 6] [--workspace <pinned analyzer ws>]

Each input line: {"id", "code", "testbench", "instruction", "reasoning"} (an analyzer-admitted quad; `reasoning` = the candidate's
evidence field and is REQUIRED — admit_c_quad rejects a quad with no reasoning, so a prepare step must carry it). Each output line:
    {"id", "discriminating": bool, "surviving_mutants": [op...], "mutants_tried": n, "verdict": "pass"|"false_accept"|"infra"}
Runs only where the sandbox is available (Docker on the analyzer hosts); fails closed per row (verdict "infra") if the gate raises.
A mutant that does not compile is simply skipped (it is not evidence either way). STAGE 2 (the LLM quality team) reads only the rows
this stage passes; see the coop-judge-c workflow."""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ---- mutation operators: each returns a list of (op_name, mutated_code). Chosen to stay compilable and change behaviour, so a
# genuinely discriminating testbench must reject them. Regex-level (no parse) and conservative: only unambiguous single-site edits.
def _mask(code: str) -> str:
    """Return code with preprocessor-directive lines and string/char literals replaced by spaces (same length/offsets), so
    mutation-site regexes never match inside #include/#define or inside a literal. Edits are applied to the real code at the
    masked offsets."""
    out = list(code)
    i, n = 0, len(code)
    while i < n:
        ch = code[i]
        if ch == "#" and (i == 0 or code[i - 1] == "\n"):
            while i < n and code[i] != "\n":
                out[i] = " "; i += 1
            continue
        if ch in "\"'":
            q = ch; out[i] = " "; i += 1
            while i < n and code[i] != q:
                if code[i] == "\\" and i + 1 < n:
                    out[i] = " "; i += 1
                out[i] = " "; i += 1
            if i < n:
                out[i] = " "; i += 1
            continue
        i += 1
    return "".join(out)


_REL = [("<", "<="), ("<=", "<"), (">", ">="), (">=", ">"), ("==", "!="), ("!=", "==")]


def _rel_flips(code: str):
    out, mask = [], _mask(code)
    for a, b in _REL:
        pat = re.compile(r"(?<![<>=!*/+\-])" + re.escape(a) + r"(?![=<>])")
        m = pat.search(mask)
        if m:
            out.append((f"rel:{a}->{b}", code[:m.start()] + b + code[m.end():]))
    return out


def _const_bumps(code: str):
    out, mask = [], _mask(code)
    # bump an integer literal used in a comparison or return (an off-by-one that behaviour should notice)
    for m in re.finditer(r"(return\s+|[<>=!]=?\s*|\+\s*|-\s*)\b(\d+)\b", mask):
        lit = int(m.group(2))
        for delta, tag in ((1, "+1"), (-1, "-1") if lit > 0 else (1, "+1")):
            new = code[:m.start(2)] + str(lit + delta) + code[m.end(2):]
            out.append((f"const:{lit}{tag}", new))
        break  # one literal site is enough signal; more just multiplies oracle cost
    return out


def _stub_return(code: str):
    # replace the LAST function's body with a single constant return of a plausible type: the classic collapse trap. If a constant
    # passes the testbench, the testbench pins nothing. Only applied when the function returns int/long/unsigned-like scalars.
    mask = _mask(code)
    m = re.search(r"\b((?:unsigned\s+)?(?:int|long|short|char|size_t|int\d+_t|uint\d+_t))\s+(\w+)\s*\([^;{]*\)\s*\{", mask)
    if not m:
        return []
    start = m.end() - 1  # the '{'
    depth, i = 0, start
    while i < len(code):
        if code[i] == "{":
            depth += 1
        elif code[i] == "}":
            depth -= 1
            if depth == 0:
                break
        i += 1
    if depth != 0:
        return []
    stub = code[:start] + "{ return 0; }" + code[i + 1:]
    return [("stub:return0", stub)]


def mutants(code: str, limit: int):
    seen, out = {code}, []
    for gen in (_stub_return, _rel_flips, _const_bumps):
        for op, mut in gen(code):
            if mut not in seen:
                seen.add(mut)
                out.append((op, mut))
            if len(out) >= limit:
                return out
    return out




_ENTRY = re.compile(r"\b((?:unsigned\s+|signed\s+|long\s+|short\s+)*(?:int|long|short|char|size_t|int\d+_t|uint\d+_t|void\s*\*))\s+(\w+)\s*\(\s*int\s+\w+\s*\)")


def _differs_on_seeds(image, code_a, code_b, fname, seeds=48, timeout=20):
    """Compile code_a and code_b each with a driver that prints fname(seed) for seed in [0,seeds) and run both in the pinned
    sandbox; return True if their stdout differs (a genuine behavioural change), False if identical (an EQUIVALENT mutant), or
    None if either cannot be built/run (equivalence unknown). Sandboxed: --network none, memory/pid capped, wall timeout."""
    import subprocess, tempfile, os
    drv = '\nint main(void){for(int _s=0;_s<%d;_s++)printf("%%lld\\n",(long long)%s(_s));return 0;}\n' % (seeds, fname)
    outs = []
    for code in (code_a, code_b):
        src = ("#include <stdio.h>\n" + code + drv)
        with tempfile.TemporaryDirectory() as td:
            open(os.path.join(td, "m.c"), "w").write(src)
            try:
                r = subprocess.run(
                    ["docker", "run", "--rm", "--network", "none", "--memory", "512m", "--pids-limit", "128",
                     "-v", f"{td}:/w", "-w", "/w", image,
                     "sh", "-c", "gcc -std=c11 -O0 -w m.c -o m 2>/dev/null && timeout 5 ./m"],
                    capture_output=True, text=True, timeout=timeout)
            except Exception:
                return None
            if r.returncode != 0:
                return None   # did not compile or crashed: cannot establish difference, treat as unknown
            outs.append(r.stdout)
    return outs[0] != outs[1]


def _prep_and_admit(eng, verifier, base_quad, code):
    """Admit exactly as admit_output_candidates does: clean_candidate, merge any `tests` into the testbench, require_citation=True.
    `base_quad` carries the original tests/testbench/instruction/reasoning; `code` is the (possibly mutated) candidate code."""
    import admit_output_candidates as aoc  # noqa: E402
    quad = aoc.clean_candidate({k: v for k, v in base_quad.items() if k not in ("candidate", "verified")})
    quad["code"] = code
    tests = quad.get("tests")
    if isinstance(tests, list) and tests:
        from admit_merge import merge_tests_into_testbench
        quad = {**quad, "testbench": merge_tests_into_testbench(quad.get("testbench"), tests)}
    return eng.admit_c_quad(verifier, quad, require_citation=True)


def _load_gate(workspace, docker_timeout=120):
    """Load the production strict-C engine from the pinned analyzer workspace exactly as admit_quads_batch does (D-20261002-122):
    mutation_library activates the strict engine, VerificationEngine runs the pinned sandbox, fail-closed without Docker."""
    import os
    ws = str(Path(workspace)) if workspace else str(HERE.parent)
    sys.path[:0] = [ws + "/strict_c_pipeline", ws + "/scripts"]
    os.chdir(ws)
    os.environ.setdefault("STRICT_C_COMPILE_EXEC", "1")
    os.environ.setdefault("STRICT_C_STATE_PROOF", "1")   # match the production admit path (pool + historic rerun): without it the
    # forced-edge audit returns `unsupported` and admit_c_quad rejects quads the pool admitted under state-proof mode
    import mutation_library as ML  # noqa: E402
    eng = ML._activate_strict_engine()
    verifier = eng.VerificationEngine(container_mode=True, container_image="cmodels-strict-c-verifier:ubuntu24", docker_timeout=docker_timeout)
    return eng, verifier


def judge_row(eng, verifier, r, n_mut, equiv=True, image='cmodels-strict-c-verifier:ubuntu24'):
    try:
        # Guard: the input must be a genuinely admitted quad. Re-run the gate on the ORIGINAL code first; if it does not admit,
        # a zero survivor count is meaningless (mutants may reject for unrelated reasons), so report not_admitted, never "pass".
        base = _prep_and_admit(eng, verifier, r, r["code"])
        if base.get("admitted") is not True:
            return {"id": r.get("id"), "discriminating": None, "surviving_mutants": [], "mutants_tried": 0,
                    "verdict": "not_admitted", "base_failure_kind": (base.get("verification") or {}).get("failure_kind")}
        muts = mutants(r["code"], n_mut)
        surviving = []
        for op, code in muts:
            out = _prep_and_admit(eng, verifier, r, code)
            # a mutant that still ADMITS means the testbench accepted a changed program -> non-discriminating for that change.
            # A mutant that merely fails to compile is not evidence; admit_c_quad reports it as a (compilation) reject, which is
            # the discriminating outcome we want, so only admitted==True counts as a survivor.
            if out.get("admitted") is True:
                surviving.append((op, code))
        # equivalent-mutant filter: a mutant that still admits is only a real testbench gap if it actually BEHAVES differently
        # from the original; drop equivalent mutants (identical output on fuzzed seeds). Needs a parseable `T f(int seed)` entry.
        real, equivocal = [], []
        if surviving and equiv:
            m = _ENTRY.search(r["code"])
            if not m:
                equivocal = [op for op, _ in surviving]   # cannot fuzz this signature -> keep flagged but mark unverified
            else:
                fname = m.group(2)
                for op, mcode in surviving:
                    d = _differs_on_seeds(image, r["code"], mcode, fname)
                    if d is True:
                        real.append(op)
                    elif d is None:
                        equivocal.append(op)
                    # d is False -> equivalent mutant, dropped
        elif surviving:
            real = [op for op, _ in surviving]
        surv_ops = real if equiv else [op for op, _ in surviving]
        disc = not real and not equivocal
        return {"id": r.get("id"), "discriminating": disc, "surviving_mutants": real,
                "equivocal_mutants": equivocal, "mutants_tried": len(muts),
                "verdict": "pass" if disc else ("false_accept" if real else "review")}
    except Exception as e:  # infrastructure, never a verdict
        return {"id": r.get("id"), "discriminating": None, "surviving_mutants": [], "mutants_tried": 0,
                "verdict": "infra", "error": repr(e)[:200]}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("quads")
    ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--mutants", type=int, default=6)
    ap.add_argument("--workspace", default=None, help="pinned analyzer workspace (its src.verification.engine is used)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--no-equiv-check", action="store_true", help="skip the equivalent-mutant behavioural filter")
    ap.add_argument("--image", default="cmodels-strict-c-verifier:ubuntu24")
    a = ap.parse_args(argv)
    rows = [json.loads(l) for l in open(a.quads) if l.strip()]
    if a.limit:
        rows = rows[:a.limit]
    eng, verifier = _load_gate(a.workspace)   # chdir happens here; read rows first
    t0 = time.time()
    results = [None] * len(rows)
    with ThreadPoolExecutor(max_workers=a.procs) as pool:
        for i, res in zip(range(len(rows)), pool.map(lambda r: judge_row(eng, verifier, r, a.mutants, not a.no_equiv_check, a.image), rows)):
            results[i] = res
    with open(a.out, "w") as fh:
        for res in results:
            fh.write(json.dumps(res) + "\n")
    summ = {"rows": len(rows), "pass": sum(r["verdict"] == "pass" for r in results),
            "false_accept": sum(r["verdict"] == "false_accept" for r in results),
            "review": sum(r["verdict"] == "review" for r in results),
            "not_admitted": sum(r["verdict"] == "not_admitted" for r in results),
            "infra": sum(r["verdict"] == "infra" for r in results), "seconds": round(time.time() - t0, 1)}
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
