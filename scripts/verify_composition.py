#!/usr/bin/env python3
"""Soundness gate for the compositional generator (plan A3).

THE risk: if a primitive's Python oracle disagrees with its emitted C, the engine bakes
a wrong expected value into the testbench. The compiler oracle catches *disagreement*
(assert fails -> rejected) but NOT a common-mode bug shared by both. So before any
primitive may be trusted, this proves C == oracle EXHAUSTIVELY over the primitive's
bounded input domain (feasible precisely because every primitive reduces into a small
range). Also runs a composition-level differential check over a wide seed sweep.

Run from the repo root:
    python3 scripts/verify_composition.py
Exits 0 iff every primitive is parity-clean and sampled compositions match their oracle.
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # scripts/ -> composition package
# Make the strict-C pipeline root importable so this gate reuses the SAME real-GCC resolver
# as the production oracle (codex F3 / cross-platform fidelity): a local `which`-only probe
# accepts macOS's Apple-clang `gcc` shim (no real `-fanalyzer`, divergent diagnostics), which
# would let this gate pass parity on a toolchain the main gate rejects. `_resolve_gcc` runs
# `--version` and refuses any clang shim, so both gates agree on what "GCC" means everywhere.
_STRICT_C_ROOT = Path(__file__).resolve().parents[1] / "strict_c_pipeline"


def _activate_strict_c_src() -> None:
    """Make strict_c_pipeline/src win even in mixed-pipeline test processes."""
    strict_root = str(_STRICT_C_ROOT)
    sys.path[:] = [
        path
        for path in sys.path
        if os.path.abspath(path or ".") != os.path.abspath(strict_root)
    ]
    sys.path.insert(0, strict_root)
    strict_root_resolved = _STRICT_C_ROOT.resolve()
    for name, module in list(sys.modules.items()):
        if name != "src" and not name.startswith("src."):
            continue
        module_file = getattr(module, "__file__", None)
        if not module_file:
            del sys.modules[name]
            continue
        try:
            if not Path(module_file).resolve().is_relative_to(strict_root_resolved):
                del sys.modules[name]
        except OSError:
            del sys.modules[name]


_activate_strict_c_src()
from composition.primitives import load_full_pool  # noqa: E402
from composition.engine import compose, _settle  # noqa: E402
from src.verification.engine import _resolve_gcc  # noqa: E402


def _gcc():
    # Reuse the production oracle's strict resolver (rejects Apple-clang shims identically).
    # FAIL CLOSED when no real GCC is found (codex 10-pass F1): the prior `or "gcc"` last-resort
    # re-opened the very clang-shim drift the AUXLOW/F3 fix closed — on an Apple-clang-only host
    # `_resolve_gcc()` returns None and bare "gcc" IS the shim, so the parity gate would run under
    # a toolchain the production oracle (engine._resolve_gcc, which rejects clang) deliberately
    # refuses. Refuse instead of falling back, so this gate's verdict can never diverge from the
    # real gate's. On a normal Linux host with real gcc, `_resolve_gcc()` returns it → unchanged.
    gcc = _resolve_gcc()
    if gcc is None:
        raise SystemExit(
            "verify_composition: no real GCC available (Apple-clang shim refused) -- "
            "cannot run the C==oracle parity gate")
    return gcc


def _run_c(src: str, n: int):
    """Compile src (defines stage_fn(int)->int) + a printing main, return [f(0)..f(n-1)]."""
    full = (src +
            "\n#include <stdio.h>\n"
            "int main(void){ for (int s = 0; s < %d; ++s) printf(\"%%d\\n\", stage_fn(s)); return 0; }\n" % n)
    with tempfile.TemporaryDirectory() as d:
        cpath, bpath = os.path.join(d, "p.c"), os.path.join(d, "p")
        with open(cpath, "w") as f:
            f.write(full)
        r = subprocess.run([_gcc(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                            "-O1", cpath, "-o", bpath], capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError("compile failed: " + r.stderr[:400])
        out = subprocess.run([bpath], capture_output=True, text=True, timeout=20)
        return [int(x) for x in out.stdout.split()]


def parity_primitive(prim, idx=7, stage=0, n=3000):
    """Exhaustive-on-sweep parity: C stage_fn(s) must equal prim.oracle(s) for s in [0,n)."""
    params = prim.params_for(idx, stage)
    helpers, body = prim.emit_c(stage, "carry_0", "carry_1", params)
    src = (helpers +
           "int stage_fn(int carry_0) {\n"
           "    int carry_1 = 0;\n" + body +
           "    return carry_1;\n}\n")
    c_out = _run_c(src, n)
    mismatches = [(s, c_out[s], prim.oracle(s, params)) for s in range(n)
                  if c_out[s] != prim.oracle(s, params)]
    return mismatches


def parity_composition(idx, k, n=2000):
    """Differential: the WHOLE composed C must equal the composed oracle over a wide sweep.

    Uses the engine's own `_settle` (shared single source of truth) over the FULL pool, so
    the oracle matches exactly the chain `compose` emitted."""
    q = compose(idx, k)
    _chain, ref, _seeds, _exps = _settle(idx, k, load_full_pool())
    body = q["code"].replace("int f_%d(int seed)" % idx, "int stage_fn(int seed)")
    c_out = _run_c(body, n)
    return [(s, c_out[s], ref(s)) for s in range(n) if c_out[s] != ref(s)]


def main():
    ok = True
    pool = load_full_pool()
    print("=== per-primitive exhaustive parity (C == oracle over bounded domain), %d prims ===" % len(pool))
    for prim in pool:
        bad = []
        for idx in (1, 7, 42, 1000):
            bad += parity_primitive(prim, idx=idx)
        status = "OK" if not bad else "MISMATCH %s" % bad[:3]
        print("  %-14s %s" % (prim.name, status))
        ok = ok and not bad
    print("=== composition differential (whole program == composed oracle) ===")
    cbad = 0
    for idx in (3, 50, 777, 99999):
        for k in (2, 4, 7):
            m = parity_composition(idx, k)
            if m:
                cbad += 1
                print("  MISMATCH idx=%d k=%d %s" % (idx, k, m[:2]))
    print("  compositions parity: %s" % ("OK" if cbad == 0 else "%d MISMATCHES" % cbad))
    ok = ok and cbad == 0
    print("RESULT:", "ALL PARITY-CLEAN" if ok else "FAILURES ABOVE")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
