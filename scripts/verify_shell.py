#!/usr/bin/env python3
"""Execution-oracle gate for the shell domain (plan A7) -- the shell analog of admit_c_quad.

A shell quad {script, interpreter, seeds, expected, ...} is admitted iff:
  1. the script RUNS cleanly (exit 0) for every seed,
  2. its stdout EQUALS the Python oracle's expected value for every seed (parity),
  3. >=2 distinct expected values (discrimination -- a constant script fails),
  4. PORTABILITY: identical stdout under every available POSIX shell (sh, dash, and
     bash --posix) -- the cross-shell/cross-OS parity that mirrors the strict-C
     platform-divergence gate. POSIX-only scripts give the same bytes everywhere.

Generated scripts are deterministic POSIX sh (pure $(( )) arithmetic + echo, no fs/net),
so they run on the host. Run from the repo root:
    python3 scripts/verify_shell.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_composition import compose_shell  # noqa: E402


def _shells():
    found = []
    for name, argv in (("sh", ["sh"]), ("dash", ["dash"]), ("bash", ["bash", "--posix"])):
        path = shutil.which(argv[0])
        if path:
            found.append((name, [path] + argv[1:]))
    return found


def _run(argv_shell, script_path, seed):
    r = subprocess.run(argv_shell + [script_path, str(seed)],
                       capture_output=True, text=True, timeout=15)
    return r.returncode, r.stdout.strip()


def admit_shell(quad, shells=None):
    """Return (admitted, reason). Verifies parity + discrimination + cross-shell portability."""
    shells = shells or _shells()
    # codex F2 (fail-open): no shell backend => the cross-shell loop never runs, so
    # admitting here would mark a quad "verified" without ANY execution/parity check.
    # Fail CLOSED -- an unverifiable sample is rejected, never trusted.
    if not shells:
        return False, "no POSIX shell backend available (sh/dash/bash); cannot verify"
    seeds, expected = quad["seeds"], quad["expected"]
    if len(set(expected)) < 2:
        return False, "non-discriminating (<2 distinct expected)"
    with tempfile.TemporaryDirectory() as d:
        sp = os.path.join(d, "f.sh")
        with open(sp, "w") as f:
            f.write(quad["script"])
        ref_out = None
        for sname, argv in shells:
            outs = []
            for s, e in zip(seeds, expected):
                rc, out = _run(argv, sp, s)
                if rc != 0:
                    return False, f"{sname}: nonzero exit on seed {s}"
                if out != str(e):
                    return False, f"{sname}: parity fail seed {s}: got {out!r} want {e}"
                outs.append(out)
            if ref_out is None:
                ref_out = outs
            elif outs != ref_out:
                return False, f"portability: {sname} stdout differs from first shell"
    return True, "ok (%d shells: %s)" % (len(shells), ",".join(s for s, _ in shells))


def main():
    shells = _shells()
    print("shells available:", ", ".join(s for s, _ in shells) or "NONE")
    ok = tot = 0
    fails = []
    for k in (1, 2, 3, 5, 8, 12):
        for idx in (7, 42, 1000, 99999, 314159):
            tot += 1
            # Per sp T02:38Z 15th-pass CRITICAL #2: wrap in try/except so an
            # uncaught exception in compose_shell(idx, k) (e.g., overflow in
            # a shell primitive's params_for, missing key) doesn't crash the
            # verifier without diagnostic. CI gating tools must REPORT failures
            # (CRASH k=... idx=... exc=...), not crash on them silently.
            try:
                q = compose_shell(idx, k)
                admitted, reason = admit_shell(q, shells)
            except Exception as exc:
                fails.append((k, idx, f"CRASH {type(exc).__name__}: {exc}"))
                continue
            ok += admitted
            if not admitted:
                fails.append((k, idx, reason))
    print(f"SHELL ADMITTED {ok}/{tot} (depths 1,2,3,5,8,12 x 5 idx)")
    for f in fails[:10]:
        print("  FAIL k=%d idx=%d: %s" % f)
    return 0 if ok == tot else 1


if __name__ == "__main__":
    sys.exit(main())
