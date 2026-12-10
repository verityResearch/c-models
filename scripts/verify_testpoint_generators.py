#!/usr/bin/env python3
"""Soundness gate for rule-9 Option (b) spec-derived testpoint generators.

THE risk (sp's binding extension, 2026-06-28 thread d7c8afbf): (b) replaces
"teacher-LLM generates testpoints" with "per-family spec-derived testpoint
generator." If a family's spec-derived-testpoint generator is WRONG (computes the
wrong expected output for a given input), the multi-test suite admits candidates
that match the GENERATOR's wrong values — silent false-admit on the family. The
compiler oracle catches *disagreement* between code and testpoint (assert fails ->
rejected) but NOT a common-mode bug shared by both. So before any family's
testpoint generator may be trusted, this proves:

  1. Generator-vs-oracle agreement: testpoint generator's `expected` agrees with
     the family's deterministic Python oracle on every (input, expected) pair.
  2. Code-vs-testpoint agreement: the family's emitted C code agrees with each
     testpoint's expected value when compiled and run.

Both assertions are CHEAP at family-vet time (one-shot exhaustive sweep per
family, not per-sample) — sp's note: "amortizes across the family's idx-range."

Mirrors scripts/verify_composition.py — the framework for "prove a family is
sound before trusting it" already exists; this just extends it to "prove a
family's spec-derived testpoint generator is sound before trusting it."

Per feedback_document_vs_enforce.md: the verification IS the enforcement (state-3).
Without this gate, (b)'s testpoint generators become state-1 (trusted-but-unverified)
— the same anti-pattern the codebase already names elsewhere.

SAMPLING-LIMITATION (per sp's audit-vantage durability note 2026-06-28T13:58Z,
thread f4f0ece4):

  Production vet is SAMPLED, not exhaustive over the full idx range.
  ``verify_family_testpoint_generator(idx_range=...)`` checks the family's
  testpoint generator against the oracle + code on the SAMPLE of idxs passed
  by the caller — typically a stratified subset, not every possible idx.

  Mirrors scripts/certify_families.py's ``exhaustive=False`` discipline:
  sampled-cert is the cheap-fast vet; an exhaustive mode (full idx range)
  would set a stronger trust bit but at much higher cost. Future exhaustive
  mode here would parallel ``bulk_convert_certified.py``'s requirement that
  consumers needing strict trust must run with the exhaustive flag.

  Risk: a family's testpoint generator could pass sampled vet but fail in
  production on an idx outside the sample. Realistically bounded by the
  per-family oracle determinism (Pass-8 design: oracle is a pure deterministic
  Python function of (seed, complexity, idx); structural drift unlikely
  between sampled + unsampled idxs), but the sampling-shape-limitation is
  the same class as the existing certify_families.py limitation. Named
  here so the bound is explicit + future exhaustive mode has a clear hook.

Run from the repo root to vet ALL upgraded families:
    python3 scripts/verify_testpoint_generators.py
Reports parity failures without changing generation routing."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Reuse the production GCC resolver (rejects Apple-clang shims) so this gate's
# verdict can never diverge from the real admit gate's (same discipline as
# verify_composition.py — see its header for the codex F1 / cross-platform note).
_GEM_ROOT = Path(__file__).resolve().parents[1] / "gem_pipeline"
if str(_GEM_ROOT) not in sys.path:
    sys.path.insert(0, str(_GEM_ROOT))
from src_root_loader import activate_src_root  # noqa: E402

activate_src_root("strict_c_pipeline")
from src.verification.engine import _resolve_gcc  # noqa: E402

from sample_test_entry import TestEntry  # noqa: E402


# Fallback list lives in docs/reports/measurements with other generated gate records.


@dataclass(frozen=True)
class ParityResult:
    """Outcome of a single family's testpoint-generator vet."""
    family_name: str
    passed: bool
    samples: int
    failures: tuple[str, ...] = field(default_factory=tuple)

    def __test__(self):  # noqa: D401  -- pytest collection guard
        ...


def _gcc() -> str:
    """Same fail-closed resolver as verify_composition.py: no real GCC -> raise."""
    gcc = _resolve_gcc()
    if gcc is None:
        raise SystemExit(
            "verify_testpoint_generators: no real GCC available "
            "(Apple-clang shim refused) — cannot run the code-vs-testpoint "
            "parity gate."
        )
    return gcc


def _run_c_with_input(c_source: str, entry_fn: str, input_value: Any) -> int:
    """Compile a tiny driver that calls `entry_fn(input_value)` and prints the
    result as a decimal int. Returns the int. Raises CalledProcessError if the
    compile/run fails — caller treats that as a parity failure (code is broken).

    `entry_fn` is the family's emitted function name (typically `f_<idx>`).
    `input_value` is a scalar int (the common case for current families); future
    extension to tuple/struct inputs is a per-family marshaling concern."""
    if not isinstance(input_value, int):
        raise TypeError(
            f"verify_testpoint_generators: scalar-int inputs only at this commit; "
            f"got {type(input_value).__name__}={input_value!r}. Extension to "
            f"tuple/struct inputs lands per-family as families adopt richer signatures."
        )
    driver = (
        c_source
        + "\n#include <stdio.h>\n"
          f"int main(void) {{ printf(\"%d\\n\", {entry_fn}({input_value})); return 0; }}\n"
    )
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, "p.c")
        binp = os.path.join(d, "p")
        with open(src, "w") as f:
            f.write(driver)
        subprocess.run(
            [_gcc(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
             src, "-o", binp],
            check=True, capture_output=True, text=True
        )
        out = subprocess.run([binp], check=True, capture_output=True, text=True)
        return int(out.stdout.strip())


def verify_family_testpoint_generator(
    family_name: str,
    oracle: Callable[[Any], Any],
    build_quad: Callable[[int], dict],
    gen_tests: Callable[[int], Iterable[TestEntry]],
    idx_range: Iterable[int],
    entry_fn_name_for_idx: Callable[[int], str] = lambda idx: f"f_{idx}",
) -> ParityResult:
    """Sp's binding parity-check (one-shot, exhaustive over idx_range):

    For each idx:
      1. quad = build_quad(idx); tests = gen_tests(idx)
      2. For each (input, expected, ...) in tests:
         a. assert oracle(input) == expected           (generator-vs-oracle)
         b. assert run_c(quad.code, entry_fn, input) == expected (code-vs-testpoint)

    Aggregates failures with file:line-ish location so the family author can act.
    Returns ParityResult; failed families must be repaired, not downgraded."""
    failures: list[str] = []
    samples = 0

    for idx in idx_range:
        try:
            quad = build_quad(idx)
            tests = list(gen_tests(idx))
        except Exception as e:  # builder/gen failure -> parity-blocking
            failures.append(f"idx={idx}: build/gen raised {type(e).__name__}: {e}")
            continue

        entry_fn = entry_fn_name_for_idx(idx)
        for tp in tests:
            samples += 1
            # Generator-vs-oracle agreement (no C compile needed):
            try:
                oracle_value = oracle(tp.input)
            except Exception as e:
                failures.append(
                    f"idx={idx} input={tp.input!r}: oracle raised {type(e).__name__}: {e}"
                )
                continue
            if oracle_value != tp.expected:
                failures.append(
                    f"idx={idx} input={tp.input!r}: "
                    f"generator expected={tp.expected!r}, oracle={oracle_value!r} "
                    f"-- testpoint generator disagrees with family oracle"
                )
                continue  # skip the code check; the testpoint itself is unsound

            # Code-vs-testpoint agreement (compile + run):
            try:
                code_value = _run_c_with_input(quad["code"], entry_fn, tp.input)
            except subprocess.CalledProcessError as e:
                failures.append(
                    f"idx={idx} input={tp.input!r}: C compile/run failed -- "
                    f"{e.stderr[:200] if e.stderr else 'no stderr'}"
                )
                continue
            if code_value != tp.expected:
                failures.append(
                    f"idx={idx} input={tp.input!r}: "
                    f"code={code_value!r}, expected={tp.expected!r} "
                    f"-- family code disagrees with testpoint"
                )

    return ParityResult(
        family_name=family_name,
        passed=(len(failures) == 0),
        samples=samples,
        failures=tuple(failures),
    )


def main() -> int:
    """CLI: scan registered families for attached `gen_tests` attributes, run
    parity-check on each. Failures never change generation routing."""
    # Adoption pattern (per spec.md §5.1): each upgraded family file defines
    # both `family_X(idx)` and `gen_X_tests(idx)`, and attaches the latter to
    # the former: `family_X.gen_tests = gen_X_tests`. This main() will be wired
    # to iterate ALL_FAMILIES once any family adopts; until then, it's a no-op
    # smoke run.
    try:
        from all_families import ALL_FAMILIES  # noqa: F401  (smoke-import only here)
    except Exception as e:
        print(f"verify_testpoint_generators: can't import ALL_FAMILIES: {e}", file=sys.stderr)
        return 2

    upgraded = []
    for fam in ALL_FAMILIES:
        if hasattr(fam, "gen_tests"):
            upgraded.append(fam)

    if not upgraded:
        print("verify_testpoint_generators: no families have adopted gen_tests yet -- nothing to vet.")
        return 0

    # Per-family vet loop lands when the first family adopts gen_tests; until
    # then this branch is unreachable in production. Leaving the iteration
    # framework here so adoption is "add gen_tests to the family file" + no
    # rewiring of this script needed.
    print(f"verify_testpoint_generators: {len(upgraded)} upgraded famil(y/ies) -- vet not yet implemented per-family")
    return 1  # remind the operator to extend this main() per-family


if __name__ == "__main__":
    sys.exit(main())
