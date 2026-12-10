"""Mutation-kill-rate (sp track iter_3 Phase 7, Strategy 2 strong-form axis).

The STRONGLY-verifier-bounded difficulty signal: per-sample kill_rate = the fraction of
gate-fixed mutants the testbench REJECTS. Higher = more discriminating testbench = harder
difficulty bucket. The producer cannot author the gate-generated mutant set (the trap's
constant is derived from the candidate's OWN runtime output; the MUTATORS' transformations
are gate-side semantic perturbations), so kill_rate is producer-ungameable in a way the
middle-grade discrimination_strength (testbench-literal count) is not.

The combined kill_rate has two sources:

  trap:     verify_testbench_discriminates_trap's per-target collapse-trap. For each function
            called by the testbench, replace it with a constant of its first real output via
            ``--wrap``. If the testbench still PASSES against the constant, the testbench is
            single-output-weak on that target (survive); if it REJECTS, the testbench pins
            multiple distinct outputs on that target (kill).

  MUTATORS: scripts.mutation_library.MUTATORS (off_by_one, wrong_arithmetic_op). For each
            mutator, transform the entry function's code; compile + run the mutated code
            against the testbench. testbench_rejection -> kill; testbench survives -> survive.
            Compile-failed mutations (the mutator produced invalid C) are NOT counted -- a
            failed-to-compile mutation is an inconclusive trial, not a real measurement.

kill_rate = (trap_kills + mutator_kills) / (trap_attempts + mutators_applied)

Tactical note (sp 2026-06-30): the trap currently aggregates ALL targets into one
``_collapse_trap_passes`` call returning a single bool. To get per-target outcomes for
kill-rate, we call ``_collapse_trap_passes`` once per target. That's N compile cycles per
sample instead of 1 -- a known overhead (~3-10x trap target count) traded for per-target
resolution. Optimization to per-target trap-internal accounting is a v2 if re-stamp time
becomes binding.

MUTATORS applicability (sp 2026-06-30): the official ``applicable_to(ctx)`` predicate gates
on ``ctx.oracle is not None``, but ``mutate_code(ctx, original_code)`` only requires
``ctx.entry_fn`` (or falls back to file-wide). For the existing 6000-sample corpus we don't
have stored oracles -- so we bypass ``applicable_to`` and call ``mutate_code`` directly with
a minimal FamilyContext(entry_fn=extracted_from_testbench, original_code=code). The kill
measurement is testbench-rejection-based, not oracle-prediction-based, so the missing
oracle doesn't invalidate it.
"""
from __future__ import annotations

import os
import re
import sys
import tempfile
from typing import Any, Dict

from .engine import VerificationEngine, _strip_comments_and_strings

# scripts/ is a peer of strict_c_pipeline/, sibling to src/
_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from scripts.mutation_library import FamilyContext, OffByOneMutator, WrongArithmeticOpMutator  # noqa: E402


_SKIP_NAMES = {"assert", "main", "printf", "fprintf", "sprintf", "malloc", "free", "calloc",
               "realloc", "memcpy", "memset", "strlen", "strcmp", "strcpy", "strncpy", "sizeof",
               "exit", "abort", "if", "for", "while", "switch", "return", "include"}

# Start-of-assert matcher; balanced-paren walked to find the body. Same pattern as
# engine._ASSERT_START_RE (and could re-import it; kept local here to avoid a tight engine coupling).
_ASSERT_START_RE = re.compile(r"\bassert\s*\(")


def _innermost_assert_call(testbench: str) -> str:
    """The deepest-nested function call on the LHS of `==` inside any assert() in the testbench.

    For a single-fn testbench asserting f(x)==K: returns f (only call, depth 0 = innermost).
    For a K-chain composition asserting fK(s, f_{K-1}(s, ... f1(s)...)) == exp: returns f1 -- the
    deepest input function on the seed-path.

    Why innermost (the load-bearing-input-probe policy, sp iter_3 Phase 7 2026-06-30, codex HIGH 2
    fix): MUTATORS' role is to probe whether the testbench's composition CATCHES wrong behavior
    in the function chain. Mutating the OUTERMOST function (fK) is redundant with trap-on-fK
    (always killed by the admission-floor's distinct-asserted-finals + once-global-static --wrap
    mechanism). Mutating ALL K functions multiplies compute ~K-x for redundant signal (per-target
    trap already covers each fn). Mutating the INNERMOST (f1) is the load-bearing test: a mutated
    f1's wrong output propagates through the chain iff each subsequent stage DISTINGUISHES its
    inner argument -- the same distinguishing-distribution that's the strong-axis spread source.
    So mutator-on-f1 measures "does the chain propagate seed-input deviation to the final?",
    which is the right strong-axis question.

    Returns '' on no parseable assert -- MUTATORS' mutate_code then falls back to file-wide.
    Robust to prototype-declaration order (the prior _extract_entry_fn's accidental first-prototype
    target was the SAME f1 by coincidence; this makes the choice intentional + deterministic).
    """
    tb = _strip_comments_and_strings(testbench or "")
    deepest_name = ""
    deepest_depth = -1

    for assert_m in _ASSERT_START_RE.finditer(tb):
        # Walk balanced parens from after `assert(` to find the assert body
        depth = 1
        i = assert_m.end()
        body_start = i
        while i < len(tb) and depth > 0:
            c = tb[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            continue
        body = tb[body_start:i]

        # Find the LHS of `==` (the first `==` at the body's top level, i.e. depth 0)
        eq_idx = _find_top_level_eqeq(body)
        if eq_idx < 0:
            continue
        lhs = body[:eq_idx]

        # Walk LHS finding function calls; track the deepest by paren-depth at the `(` position.
        d = 0
        j = 0
        while j < len(lhs):
            ch = lhs[j]
            if ch == "(":
                # Identifier immediately before `(` is the call's name (skip optional whitespace)
                k = j - 1
                while k >= 0 and lhs[k].isspace():
                    k -= 1
                end = k + 1
                while k >= 0 and (lhs[k].isalnum() or lhs[k] == "_"):
                    k -= 1
                name = lhs[k + 1:end]
                if name and (name[0].isalpha() or name[0] == "_") and name not in _SKIP_NAMES:
                    if d > deepest_depth:
                        deepest_name = name
                        deepest_depth = d
                d += 1
            elif ch == ")":
                d -= 1
            j += 1
    return deepest_name


def _find_top_level_eqeq(text: str) -> int:
    """Index of the first `==` at top-level paren depth (depth 0). Returns -1 if none."""
    depth = 0
    i = 0
    while i < len(text) - 1:
        c = text[i]
        if c == "(":
            depth += 1
        elif c == ")":
            depth -= 1
        elif c == "=" and depth == 0 and text[i + 1] == "=":
            return i
        i += 1
    return -1


# Local re-export for callers (and tests) that imported the old name. Same behavior
# in single-fn testbenches; intentional + parse-based + robust to prototype order
# in multi-function (K-chain) testbenches.
def _extract_entry_fn(testbench: str) -> str:
    return _innermost_assert_call(testbench)




def compute_mutation_kill_rate(verifier: VerificationEngine, quad: Dict[str, Any]) -> Dict[str, Any]:
    """Compute the per-sample mutation kill_rate for a verified strict-C quad.

    Args:
        verifier: a VerificationEngine with a real verify_c_code (subclassed stubs return
                  inconclusive). For untrusted code, use container_mode=True.
        quad: a strict-C quad dict with 'code' and 'testbench'. Other fields are ignored.

    Returns:
        {
          "kill_rate": float in [0,1] or None,
          "conclusive": bool,
          "trap_kills": int, "trap_attempts": int, "trap_inconclusive": int,
          "mutator_kills": int, "mutators_applied": int,
          "mutator_compile_fails": int, "mutator_no_ops": int,
          "mutator_exceptions": int, "mutator_static_analysis_survivors": int,
          "errors": list[str],
        }

        conclusive=False (kill_rate=None or partial) when:
          - missing code or testbench
          - verifier toolchain unavailable
          - zero trap_attempts AND zero mutators_applied (no measurement made)
          - any trap target was inconclusive (build/exec error) [codex MED 3]
          - any mutator.mutate_code raised an exception [codex MED 2 @f33bf48]
          - any mutator hit an infrastructure error / testbench_incomplete / unknown failure_kind
    """
    code = quad.get("code", "")
    testbench = quad.get("testbench", "")
    out = {
        "kill_rate": None,
        "conclusive": False,
        "trap_kills": 0, "trap_attempts": 0, "trap_inconclusive": 0,
        "mutator_kills": 0, "mutators_applied": 0,
        "mutator_compile_fails": 0, "mutator_no_ops": 0,
        "mutator_exceptions": 0,
        # sp revisit-trigger (2f503b4d): count survivors that entered the denominator via the
        # static_analysis split, so the NEXT kill_rate gen MEASURES the SA-overlap rate rather than
        # assuming it rare. If it comes back material (>~1-2% of mutants), revisit re-verify-sans-analyzer
        # with a measured bias magnitude. Subset of mutators_applied (does not double-count).
        "mutator_static_analysis_survivors": 0,
        "errors": [],
        "mutation_outcomes": {
            "collapse_trap_all_targets": {
                "killed": False,
                "conclusive": False,
                "failure_kind": "not_measured",
            },
        },
    }
    if not code or not testbench:
        out["errors"].append("missing code or testbench")
        return out

    # Toolchain availability — fail closed if no real gcc/container path. Same pattern as
    # verify_testbench_discriminates_trap.
    if type(verifier).verify_c_code is not VerificationEngine.verify_c_code:
        out["errors"].append("verify_c_code subclassed/stubbed -- cannot measure")
        return out
    mode, host_cc = verifier._verdict_toolchain()
    if mode == "none":
        out["errors"].append("no verdict toolchain (gcc or container) available")
        return out
    in_container = (mode == "container")
    cc = "gcc" if in_container else host_cc

    # TRAP per-target: call _collapse_trap_passes once per target so we get per-target kill outcomes.
    # The existing aggregate path runs all targets in one --wrap link; we trade that for resolution.
    with tempfile.TemporaryDirectory() as tmpdir:
        targets = verifier._trap_targets(code, testbench, cc, in_container, tmpdir)
        for target in targets:
            passes = verifier._collapse_trap_passes(code, testbench, [target], cc, in_container, tmpdir)
            if passes is None or passes not in (True, False):
                out["trap_inconclusive"] += 1
                continue
            out["trap_attempts"] += 1
            if not passes:
                out["trap_kills"] += 1
        trap_outcome = out["mutation_outcomes"]["collapse_trap_all_targets"]
        trap_outcome["attempts"] = out["trap_attempts"]
        trap_outcome["kills"] = out["trap_kills"]
        trap_outcome["conclusive"] = bool(
            out["trap_attempts"] > 0 and out["trap_inconclusive"] == 0)
        trap_outcome["killed"] = bool(
            trap_outcome["conclusive"]
            and out["trap_kills"] == out["trap_attempts"])
        trap_outcome["failure_kind"] = (
            "testbench_rejection" if trap_outcome["killed"]
            else "mutant_survived" if trap_outcome["conclusive"]
            else "inconclusive")

    # MUTATORS: bypass applicable_to (which requires oracle); use mutate_code with a minimal
    # FamilyContext. Compile + run the mutated code against the testbench; testbench_rejection = kill.
    entry_fn = _extract_entry_fn(testbench)
    ctx = FamilyContext(entry_fn=entry_fn, original_code=code)
    for mutator in (OffByOneMutator(), WrongArithmeticOpMutator()):
        mutation_outcome = {
            "killed": False,
            "conclusive": False,
            "failure_kind": "not_measured",
        }
        out["mutation_outcomes"][mutator.failure_mode] = mutation_outcome
        try:
            mutated = mutator.mutate_code(ctx, code)
        except Exception as exc:                          # noqa: BLE001 — defensive: mutator transform may surprise
            # codex MED 2 @f33bf48: a crashed mutate_code is a MISSING measurement, not a no-op
            # or compile-fail. Count it explicitly so the conclusive gate catches it (the prior
            # errors-only path appended the exception text but didn't gate conclusive, so a
            # crashed mutator + a scored trap could return conclusive=True with a silent gap).
            out["mutator_exceptions"] += 1
            out["errors"].append(f"{mutator.failure_mode}.mutate_code raised: {exc!r}")
            mutation_outcome["failure_kind"] = "mutation_exception"
            continue
        if mutated == code:                                # no-op transform (e.g., no return / no arith op)
            out["mutator_no_ops"] += 1
            mutation_outcome["failure_kind"] = "mutation_not_applicable"
            continue
        v = verifier.verify_c_code(mutated, testbench)
        failure_kind = v.get("failure_kind")
        if v.get("success"):
            # mutation slipped past the testbench -- survive
            out["mutators_applied"] += 1
            mutation_outcome.update(
                conclusive=True, failure_kind="mutant_survived")
        elif failure_kind == "testbench_rejection":
            out["mutator_kills"] += 1
            out["mutators_applied"] += 1
            mutation_outcome.update(
                killed=True, conclusive=True,
                failure_kind="testbench_rejection")
        elif failure_kind == "compilation":
            # mutation produced invalid C -- the mutator's failure, not the sample's. Drop from the
            # denominator (not a kill measurement, not an attempt).
            out["mutator_compile_fails"] += 1
            mutation_outcome["failure_kind"] = "mutation_compilation"
        elif failure_kind == "static_analysis":
            # sp audit @eea8bca (2026-07-03): the mutant COMPILED (valid C) but tripped -fanalyzer, so the
            # gate stopped BEFORE the testbench ran. The sample's testbench did NOT produce this kill, so
            # crediting it (or dropping it as a compile-fail) over-states testbench strength and inflates
            # kill_rate. Count it as a SURVIVOR (mutators_applied, in the denominator, not a mutator_kill):
            # a bug the testbench-metric did not catch. Conservative for a producer-ungameable soundness
            # signal -- we never claim a testbench is stronger than proven. (An analyzer-caught bug is real,
            # but kill_rate measures testbench+trap discrimination, not -fanalyzer's.)
            out["mutators_applied"] += 1
            out["mutator_static_analysis_survivors"] += 1   # sp revisit-trigger instrument (2f503b4d)
            mutation_outcome.update(
                conclusive=True, failure_kind="static_analysis_survivor")
        elif failure_kind in ("infrastructure_timeout", "infrastructure_error",
                              "testbench_incomplete"):
            # infrastructure issue -- skip
            out["errors"].append(f"{mutator.failure_mode}: {failure_kind}")
            mutation_outcome["failure_kind"] = failure_kind
        else:
            # unknown failure_kind: be conservative, don't count as kill
            out["errors"].append(f"{mutator.failure_mode}: unknown failure_kind {failure_kind!r}")
            mutation_outcome["failure_kind"] = "unknown_verifier_failure"

    total_attempts = out["trap_attempts"] + out["mutators_applied"]
    if total_attempts == 0:
        out["errors"].append("zero trap_attempts and zero mutators_applied -- no measurement")
        return out

    out["kill_rate"] = (out["trap_kills"] + out["mutator_kills"]) / total_attempts
    # conclusive iff every target/mutator that should have measured DID measure. Partial
    # measurements (sp iter_3 Phase 7, 2026-06-30, codex MED 3 fix): if any trap target was
    # inconclusive (build/exec error), OR any mutator hit an infrastructure error / unknown
    # failure_kind, the kill_rate is a partial estimate, not a verdict -- don't promote it.
    # Compile-failed mutator transforms (mutator_compile_fails) are NOT-applicable rather than
    # partial-measurement, so they don't gate conclusive (the mutator produced invalid C; that's
    # the mutator's failure, not the sample's).
    _partial_signals = ("infrastructure", "incomplete", "unknown failure_kind")
    out["conclusive"] = (
        out["trap_inconclusive"] == 0
        and out["mutator_exceptions"] == 0
        and not any(any(s in e for s in _partial_signals) for e in out["errors"])
    )
    return out
