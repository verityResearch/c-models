#!/usr/bin/env python3
"""Edge-battery generator — the EDGE-PROBE layer (step 2 of the canonical-correctness pipeline:
domain-spec -> EDGE-PROBE -> cross-check+ref). agent's lane, per the dual-teacher division.

Generalizes the one-off edge_audit.c: for each task it enumerates BOUNDARY inputs (the edges a
happy-path teacher never probes), compiles the reference ONCE under UBSan, runs it per edge input,
and classifies each:
    ok    -> matches the canonical (big-int Python) oracle, no UB
    UB    -> UBSan fired (signed overflow / INT_MIN negation / etc.) — a latent (c)-class ref bug
    WRONG -> no UB but != oracle (e.g. result-overflow truncation: gcd(INT_MIN,INT_MIN))
    OOD   -> out-of-domain input the oracle leaves undefined (e.g. factorial(-5)) but the ref
             returns a silent value

This is the standing ref-audit that covers the dual-teacher cross-check's unprobed-edge blind spot.
Tasks mirror sanity_probe.py TASKS (code kept in sync) + add a Python oracle and an edge set.
"""
import subprocess, tempfile, os, math, itertools

IMIN, IMAX = -2**31, 2**31 - 1

# code: verbatim from sanity_probe.py TASKS  |  oracle: canonical big-int truth  |  edges: per-param probe set
TASKS = [
    {"name": "add", "call": "add", "params": 2, "ret": "int",
     "code": "int add(int a,int b){return a+b;}",
     "oracle": lambda a, b: a + b,
     "edges": [IMIN, -2, -1, 0, 1, 2, IMAX]},
    {"name": "max3", "call": "max3", "params": 3, "ret": "int",
     "code": "int max3(int a,int b,int c){int m=a>b?a:b;return m>c?m:c;}",
     "oracle": lambda a, b, c: max(a, b, c),
     "edges": [IMIN, -1, 0, 1, IMAX]},
    {"name": "factorial", "call": "factorial", "params": 1, "ret": "long",
     "code": "long factorial(int n){long r=1;for(int i=2;i<=n;i++)r*=i;return r;}",
     "oracle": lambda n: math.factorial(n) if n >= 0 else None,
     "edges": [-5, -1, 0, 1, 2, 5, 12, 20, 21, 25]},
    {"name": "gcd", "call": "gcd", "params": 2, "ret": "int",
     "code": ("int gcd(int a,int b){unsigned ua=a<0?-(unsigned)a:(unsigned)a;"
              "unsigned ub=b<0?-(unsigned)b:(unsigned)b;"
              "while(ub){unsigned t=ub;ub=ua%ub;ua=t;}return (int)ua;}"),
     "oracle": lambda a, b: math.gcd(a, b),
     "edges": [IMIN, -12, -1, 0, 1, 8, 48, IMAX]},
]


def build(task, workdir):
    """Compile the ref ONCE into an argv-driven harness; UB aborts (no recover) for per-input attribution."""
    fmt = "%ld" if task["ret"] == "long" else "%d"
    args = ", ".join(f"(int)atol(argv[{i+1}])" for i in range(task["params"]))
    src = (f'#include <stdio.h>\n#include <stdlib.h>\n{task["code"]}\n'
           f'int main(int argc,char**argv){{(void)argc;printf("{fmt}\\n",{task["call"]}({args}));return 0;}}')
    c = os.path.join(workdir, "h.c"); b = os.path.join(workdir, "h")
    with open(c, "w") as f:
        f.write(src)
    r = subprocess.run(["gcc", "-std=c11", "-fsanitize=undefined,signed-integer-overflow",
                        "-fno-sanitize-recover=all", "-O0", c, "-o", b],
                       capture_output=True, text=True)
    return (b, None) if r.returncode == 0 else (None, r.stderr[:200])


def classify(task, args, binpath):
    r = subprocess.run([binpath, *map(str, args)], capture_output=True, text=True)
    if r.returncode != 0 or "runtime error:" in r.stderr:      # UBSan aborted
        return "UB"
    got = int(r.stdout.strip())
    try:
        want = task["oracle"](*args)
    except (ValueError, OverflowError):
        want = None
    if want is None:
        return f"OOD(ref={got}, oracle undefined)"
    return "ok" if got == want else f"WRONG(got={got}, want={want})"


def main():
    print("=== EDGE-BATTERY (domain-boundary probe, UBSan + big-int oracle) ===")
    total_findings = 0
    with tempfile.TemporaryDirectory() as d:
        for task in TASKS:
            wd = os.path.join(d, task["name"]); os.mkdir(wd)
            binpath, err = build(task, wd)
            if err:
                print(f"\n== {task['name']} ==  COMPILE_FAIL: {err}"); continue
            combos = list(itertools.product(task["edges"], repeat=task["params"]))
            findings = [(a, v) for a in combos for v in [classify(task, a, binpath)] if v != "ok"]
            total_findings += len(findings)
            print(f"\n== {task['name']} ==  ({len(combos)} edge combos)")
            if not findings:
                print("  CLEAN on every boundary input")
            else:
                # collapse to category counts + show representative inputs
                cats = {}
                for a, v in findings:
                    key = v.split("(")[0]
                    cats.setdefault(key, []).append((a, v))
                for key, items in sorted(cats.items()):
                    a0, v0 = items[0]
                    print(f"  {key}: {len(items)} input(s) — e.g. {task['call']}{a0} -> {v0}")
    print(f"\n=== total non-clean boundary inputs: {total_findings} "
          f"(UB/WRONG = ref bug; OOD = needs domain-bound) ===")


if __name__ == "__main__":
    main()
