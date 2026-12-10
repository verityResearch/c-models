"""mutation_library — shared SSOT for axis-B (contrastive negatives) mutations.

Phase 1b (mutate_code seam-fix per lead's contract approval T16:30Z): each
Mutator now provides BOTH mutate_oracle (wrong expected value, used for
admit-False structural pre-check) AND mutate_code (buggy C source string,
used for the DPO `rejected` payload + the full admit_c_quad round-trip).

The 3 pre-emission gates (lead's load-bearing bindings):
  (1) STRUCTURAL pre-check (cheap): mutated oracle differs from correct
      on >=1 sample input. Phase 1a; still in.
  (2) ORACLE↔CODE PARITY (sp's by-construction binding made real): defined-
      output mutations compile and run with the exact mutated-oracle result.
      Per D-20260808-04, signed_overflow instead requires strict compilation
      plus fail-fast UBSan signed-overflow evidence on every emitted witness.
      Without this, a
      WrongArithmeticOp transform that happens to produce an off-by-one-
      looking result would be MISLABELED (and DPO would train wrong
      preference). LOUD-skip + count when gcc absent; never silent-pass.
  (3) FULL admit_c_quad round-trip: the mutated quad gets rejected by
      the production admit gate. The mislabeled-DPO-pair failure mode
      (rejected actually admits → trains the wrong preference) is the
      soundness-critical thing this prevents. LOUD-skip + count when
      strict_c env absent; never silent-pass.

Per c-models lead's iter-2 cadence Q4 redirect (2026-06-28T15:30Z):

  "The failure-mode taxonomy is a FIXED set, so implement each class's
  injection ONCE in a shared mutation library keyed by failure_mode — DRY,
  the single place sp audits the by-construction contract, and it guarantees
  'off_by_one' means the SAME thing across families (per-family re-impl
  drifts). Same SSOT discipline as carry_spec_markers / trace_renderer /
  overflow_taxonomy."

The FAMILY's role: declare WHICH modes apply + provide family-specific
context (signature + boundary values + oracle handle) the shared mutator
needs. NOT re-implement the mutation per-family.

Universal admit-False gate (sp's by-construction binding from Phase 1b):
every mutation emitted as a TestEntry must round-trip through admit_c_quad
with admitted=False BEFORE storage. The `_filter_admit_false` helper
enforces this at gen-time; structural pre-check ships in iter-2 POC,
full admit_c_quad round-trip is the production gate (depends on the
strict_c_pipeline env being present).

Mode taxonomy (iter-2 = 6 modes per lead's Q3):
  off_by_one              — return value off by ±1
  type_unsafe_cast        — int↔char↔short narrowing without bounds
  missing_bounds_check    — no clamp/range-guard on array index or boundary
  signed_overflow         — arithmetic on near-INT_MAX without F6 narrowing
  missing_input_validation — no NULL / non-negative / sentinel guard
  wrong_arithmetic_op     — used + where - is correct (or × where + is correct)

DEFERRED (lead's iter-2 cadence Q3): uninitialized_read /
integer_division_truncation / sign_confusion / inverse_predicate /
swapped_arg_order / early_termination / wrong_const — each needs a proven
deterministic generator + admit-False gate before adoption.
"""

from __future__ import annotations

import importlib
import os
import re
import shutil
import subprocess
import sys
import tempfile
import signal
import stat
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Tuple


# Lead's Q3 binding: every failure_mode must be (a) deterministically
# injectable AND (b) make admit_c_quad return False. The frozenset captures
# the iter-2 admitted set; mutations outside this set are rejected at
# registration time so the taxonomy doesn't drift.
ITER_2_FAILURE_MODES = frozenset({
    "off_by_one",
    "type_unsafe_cast",
    "missing_bounds_check",
    "signed_overflow",
    "missing_input_validation",
    "wrong_arithmetic_op",
})


# Family-side context the shared mutators consume. Each family declares
# which fields its applicable mutators need; the shared mutator uses them
# to produce a meaningful mutation for THAT family's signature.
@dataclass(frozen=True)
class FamilyContext:
    """Family-specific data the shared mutators need.

    All fields optional — individual mutators document which they require;
    family-side applicability declarations name only the modes the family's
    context can support.
    """
    signature: str = ""                    # e.g. "int f_42(int seed)"
    entry_fn: str = ""                     # e.g. "f_42"
    lo_boundary: Optional[int] = None      # for off_by_one on lower boundary
    hi_boundary: Optional[int] = None      # for off_by_one on upper boundary
    oracle: Optional[Callable] = None      # family's deterministic Python oracle
    sample_inputs: tuple = ()              # representative inputs for verifying mutation breaks
    parity_case_renderer: Optional[Callable] = None
    """OPTIONAL trusted structured-input renderer for check-(2).
    Called as ``renderer(input_value, entry_fn)`` and must return
    ``(setup_c, call_expression_c)``. Scalar and ordinary multi-int families
    leave this unset; array/pointer families use it to declare local fixtures
    and call the exact public signature without weakening arity checks."""
    # Phase 1b additions per lead's mutate_code contract T16:30Z:
    code_mutation_hooks: Mapping[str, Callable[[str], str]] = field(default_factory=dict)
    """OPTIONAL per-mode override of the shared Mutator.mutate_code.
    Maps failure_mode -> callable(original_code) -> mutated_code. Used when a
    family needs a sophisticated transform the shared mutator's heuristic
    misses (e.g., wrong_arithmetic_op on a family whose first operator isn't
    the operationally-meaningful one). Falls back to shared mutate_code when
    a mode lacks a hook here."""
    oracle_mutation_hooks: Mapping[str, Callable] = field(default_factory=dict)
    """OPTIONAL per-mode buggy oracle implementations.

    Modes whose semantics depend on family-specific validation or bounds use
    this mapping instead of a generic output transform. The code hook and
    oracle hook must describe the same defect; check-(2) proves that parity.
    """
    original_code: Optional[str] = None
    """OPTIONAL original C source code for the family's correct impl. Required
    when invoking mutate_code (gen_via_mutation_lib LOUD-skips if absent for
    any applicable mode). Pulled from the family's existing quad['code']
    field. Equivalent to positive_quad['code'] when positive_quad is provided."""
    positive_quad: Optional[Mapping] = None
    """OPTIONAL full positive family quad ({code, testbench, instruction,
    reasoning, topic}). Required for check-(3) full admit_c_quad round-trip
    (the mutated quad needs the family's REAL testbench to verify
    admit_c_quad rejects the mutated code). When absent, check-(3) LOUD-skips
    with reason 'ctx.positive_quad-required-for-check-3'."""


class Mutator(Protocol):
    """Shared mutator interface. Concrete implementations live below."""
    failure_mode: str

    def applicable_to(self, ctx: FamilyContext) -> bool:
        """True iff this mutator can produce a meaningful mutation for the
        given family context (e.g., off_by_one needs at least one boundary)."""
        ...

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        """Return a wrapped oracle that produces the BUGGY output for any
        given input. The wrapped oracle's outputs are what the negative's
        `expected` field carries — i.e. what the broken code WOULD return."""
        ...

    def mutate_output(self, input_value, correct_output):
        """Transform one already-snapshotted correct output when supported.

        Built-ins implement this fast path so generation does not call the
        family oracle again through ``mutate_oracle``. Legacy/custom mutators
        may omit it; generation then uses their callable oracle unchanged.
        """
        ...

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        """Phase 1b (seam-fix per lead T16:30Z): transform the family's
        CORRECT source code into a plausible BUGGY impl that, when compiled
        + run, produces the wrong outputs the mutated oracle predicts.

        Used for the negative TestEntry's `code` field + check-(2) oracle↔code
        parity gate + check-(3) full admit_c_quad round-trip gate. The mutated
        code must be a valid replacement for original_code (same signature,
        same entry function name); the mutation site is mode-specific."""
        ...


# --- Concrete mutators (iter-2 set; four fully implemented) -----------------


# Phase 1b regex: matches `return <expr>;` inside a C function. The expr
# may contain parens, function calls, ternary, arithmetic — anything except
# a `;` (statement terminator). DOTALL is OFF intentionally so `.` doesn't
# eat newlines; expressions spanning lines would need a more robust parser
# (acceptable trade for POC; family-side code_mutation_hooks override the
# heuristic when needed).
_RETURN_STMT_RE = re.compile(r"\breturn\s+([^;]+?);")


def _mask_c_lexical_text(source: str) -> str:
    """Replace C comments and literals with spaces, preserving offsets."""
    masked = list(source)
    state = "code"
    i = 0
    while i < len(source):
        c = source[i]
        following = source[i + 1] if i + 1 < len(source) else ""
        if state == "code":
            if c == "/" and following == "/":
                masked[i] = masked[i + 1] = " "
                state = "line-comment"
                i += 2
                continue
            if c == "/" and following == "*":
                masked[i] = masked[i + 1] = " "
                state = "block-comment"
                i += 2
                continue
            if c == '"':
                masked[i] = " "
                state = "string"
            elif c == "'":
                masked[i] = " "
                state = "char"
        elif state == "line-comment":
            if c == "\n":
                state = "code"
            else:
                masked[i] = " "
        elif state == "block-comment":
            masked[i] = " "
            if c == "*" and following == "/":
                masked[i + 1] = " "
                state = "code"
                i += 2
                continue
        elif state in {"string", "char"}:
            masked[i] = " "
            if c == "\\" and following:
                masked[i + 1] = " "
                i += 2
                continue
            if (state == "string" and c == '"') or (
                state == "char" and c == "'"
            ):
                state = "code"
        i += 1
    return "".join(masked)


def _offset_return_statements(text: str) -> str:
    """Add one to executable return expressions, preserving lexical text."""
    matches = tuple(_RETURN_STMT_RE.finditer(_mask_c_lexical_text(text)))
    for match in reversed(matches):
        expression = text[match.start(1):match.end(1)]
        replacement = f"return ({expression}) + 1;"
        text = text[:match.start()] + replacement + text[match.end():]
    return text


def scale_entry_return_expressions(source: str, entry_fn: str) -> str:
    """Double executable entry returns for a bounded arithmetic-op negative.

    Families opt in only when twice the result is meaningful and representable.
    Helper functions stay untouched, so code and ``oracle(input) * 2`` remain
    exactly aligned.
    """
    body_range = _extract_entry_function_body(source, entry_fn)
    if body_range is None:
        return source
    body_start, body_end = body_range
    body = source[body_start:body_end + 1]
    matches = tuple(_RETURN_STMT_RE.finditer(_mask_c_lexical_text(body)))
    for match in reversed(matches):
        expression = body[match.start(1):match.end(1)]
        replacement = f"return ({expression}) * 2;"
        body = body[:match.start()] + replacement + body[match.end():]
    return source[:body_start] + body + source[body_end + 1:]


def narrow_entry_return_expressions(source: str, entry_fn: str) -> str:
    """Narrow executable entry returns through ``unsigned char``.

    The conversion is defined modulo ``UCHAR_MAX + 1`` by ISO C, unlike a
    signed narrowing conversion whose out-of-range result is
    implementation-defined. Families opt in only when the resulting loss of
    high bits models the intended type-unsafe defect and protected witnesses
    distinguish it from the correct result.
    """
    body_range = _extract_entry_function_body(source, entry_fn)
    if body_range is None:
        return source
    body_start, body_end = body_range
    body = source[body_start:body_end + 1]
    matches = tuple(_RETURN_STMT_RE.finditer(_mask_c_lexical_text(body)))
    for match in reversed(matches):
        expression = body[match.start(1):match.end(1)]
        replacement = f"return (int)(unsigned char)({expression});"
        body = body[:match.start()] + replacement + body[match.end():]
    return source[:body_start] + body + source[body_end + 1:]


def remove_floor_mod_input_normalization(
    source: str,
    variable: str,
    modulus: int,
) -> str:
    """Remove one signed floor-mod normalization while retaining C remainder.

    This models accepting an unvalidated negative input directly: the signed
    remainder is converted by the surrounding family code instead of first
    being normalized into ``[0, modulus)``. Exact-one replacement prevents a
    broad lexical rewrite from mutating unrelated arithmetic.
    """
    needle = f"((({variable} % {modulus}) + {modulus}) % {modulus})"
    if source.count(needle) != 1:
        raise ValueError(
            "missing-input-validation hook requires exactly one floor-mod site")
    return source.replace(needle, f"({variable} % {modulus})", 1)


def _swap_first_arithmetic_operator(text: str) -> str:
    """Swap first executable spaced plus-or-times operator."""
    masked = _mask_c_lexical_text(text)
    for pattern, replacement in (
        (r"(?<=\s)\+(?=\s)", "*"),
        (r"(?<=\s)\*(?=\s)", "+"),
    ):
        match = re.search(pattern, masked)
        if match is not None:
            return text[:match.start()] + replacement + text[match.end():]
    return text


def _extract_entry_function_body(source: str, entry_fn: str) -> Optional[Tuple[int, int]]:
    """Locate the entry function's body by name + brace-match its open/close.

    Per c-models lead's entry-function-scope concession (T17:30Z) — empirical
    refutation by exercise on family_clamp showed that mutating ALL `return`
    statements (including helpers' returns) produces a NON-uniform off-by-N
    when the entry function does arithmetic over helper return values (e.g.,
    clamp_0 +1, summed × N, + entry +1 = +(N+1), vs the oracle's +1 → check-(2)
    LOUD-skips → zero negatives emit). Entry-function-scoping ensures the
    entry's OUTPUT is off by exactly +1, matching the mutated oracle.

    Returns (body_start, body_end) tuple where source[body_start] is the `{`
    of the entry function's body and source[body_end] is its matching `}`.
    Returns None if entry_fn signature not found (caller treats as
    "can't entry-scope" → check-(2) LOUD-skips on the mutation attempt).

    Braces inside string/char literals and comments are ignored so generated
    diagnostics or future hand-authored families cannot truncate scope.
    """
    sig_pattern = re.compile(
        r"\b(?:int|long|unsigned|short|char|size_t|ssize_t|float|double|void)"
        r"\s+" + re.escape(entry_fn) + r"\s*\([^)]*\)\s*\{"
    )
    masked_source = _mask_c_lexical_text(source)
    match = sig_pattern.search(masked_source)
    if not match:
        return None
    body_start = match.end() - 1  # index of the `{`
    depth = 0
    for i in range(body_start, len(masked_source)):
        c = masked_source[i]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return (body_start, i)
    return None  # unmatched braces; treat as can't-scope


class OffByOneMutator:
    """`off_by_one`: shift the oracle's output by ±1. Generic; works for
    any int-returning family. Family context can constrain direction via
    boundary fields (e.g., always +1 on lo, always -1 on hi)."""
    failure_mode = "off_by_one"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return ctx.oracle is not None

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        oracle = ctx.oracle
        def wrong(input_value):
            return oracle(input_value) + 1  # +1 mutation; consistent across families
        return wrong

    def mutate_output(self, input_value, correct_output):
        return correct_output + 1

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        """Apply `+1` to `return <expr>;` statements WITHIN THE ENTRY FUNCTION ONLY.

        Per c-models lead's empirical concession T17:30Z (superseding the
        T16:30Z "apply to ALL returns" framing): exercise on family_clamp
        showed that mutating helpers' returns propagates non-uniformly
        through the entry's arithmetic (helper +1 × N_calls → entry off
        by ~N, not +1) → check-(2) LOUD-skips → zero negatives emit.
        Entry-function-scoping ensures the entry OUTPUT is off by exactly
        +1, matching mutated_oracle.

        Without ctx.entry_fn, falls back to all-returns (older Phase 1a
        behavior; check-(2) will LOUD-skip when the family has helpers).
        """
        entry_fn = ctx.entry_fn
        if not entry_fn:
            return _offset_return_statements(original_code)
        body_range = _extract_entry_function_body(original_code, entry_fn)
        if body_range is None:
            # Entry signature not found; fall back to all-returns (rare; check-(2)
            # backstops). Caller's ctx.entry_fn likely mis-set.
            return _offset_return_statements(original_code)
        body_start, body_end = body_range
        head = original_code[:body_start]
        body = original_code[body_start:body_end + 1]
        tail = original_code[body_end + 1:]
        mutated_body = _offset_return_statements(body)
        return head + mutated_body + tail


class WrongArithmeticOpMutator:
    """`wrong_arithmetic_op`: produce output that an arithmetic-op-confusion
    would (e.g., `+` where `*` is correct → double the result, since `x + x ==
    2*x` for additive shapes). Generic heuristic across additive-fold families
    (sum, count, weighted-sum). Family.code_mutation_hooks overrides for
    families whose first operator isn't the operationally-meaningful one
    (e.g., min/max families would mark this mode N/A in applicable_modes)."""
    failure_mode = "wrong_arithmetic_op"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return ctx.oracle is not None

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        oracle = ctx.oracle
        def wrong(input_value):
            return oracle(input_value) * 2
        return wrong

    def mutate_output(self, input_value, correct_output):
        return correct_output * 2

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        """Swap the FIRST arithmetic operator inside the ENTRY FUNCTION BODY only.

        Per c-models lead's entry-function-scope concession T17:30Z (same shape
        as OffByOneMutator.mutate_code): swapping operators in HELPERS that
        the entry's arithmetic depends on propagates non-uniformly to the
        entry's output, so the mutated_oracle's prediction (`output * 2`)
        doesn't match → check-(2) LOUD-skips. Entry-scoping localizes the
        swap to the arithmetic the entry directly performs.

        Without ctx.entry_fn, falls back to file-wide first-op swap (older
        behavior; check-(2) will LOUD-skip when it doesn't produce uniform
        output-doubling).
        """
        entry_fn = ctx.entry_fn

        if not entry_fn:
            return _swap_first_arithmetic_operator(original_code)
        body_range = _extract_entry_function_body(original_code, entry_fn)
        if body_range is None:
            return _swap_first_arithmetic_operator(original_code)
        body_start, body_end = body_range
        head = original_code[:body_start]
        body = original_code[body_start:body_end + 1]
        tail = original_code[body_end + 1:]
        return head + _swap_first_arithmetic_operator(body) + tail


class MissingInputValidationMutator:
    """Use family-bound code/oracle hooks that omit one input-domain gate."""

    failure_mode = "missing_input_validation"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return (
            callable(ctx.oracle_mutation_hooks.get(self.failure_mode))
            and callable(ctx.code_mutation_hooks.get(self.failure_mode))
        )

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        hook = ctx.oracle_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("missing_input_validation requires an oracle hook")
        return hook

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        hook = ctx.code_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("missing_input_validation requires a code hook")
        return hook(original_code)

    def mutate_output(self, input_value, correct_output):
        raise NotImplementedError(
            "missing_input_validation uses its family-bound oracle hook")


class MissingBoundsCheckMutator:
    """Use paired family hooks that omit one range or boundary guard."""

    failure_mode = "missing_bounds_check"
    verification_kind = "missing_bounds_check_hybrid"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return (
            callable(ctx.oracle_mutation_hooks.get(self.failure_mode))
            and callable(ctx.code_mutation_hooks.get(self.failure_mode))
        )

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        hook = ctx.oracle_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("missing_bounds_check requires an oracle hook")
        return hook

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        hook = ctx.code_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("missing_bounds_check requires a code hook")
        return hook(original_code)

    def mutate_output(self, input_value, correct_output):
        raise NotImplementedError(
            "missing_bounds_check uses its family-bound oracle hook")


class TypeUnsafeCastMutator:
    """Narrow an integer result through ``unsigned char`` without a range gate."""

    failure_mode = "type_unsafe_cast"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return ctx.oracle is not None and bool(ctx.entry_fn)

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        oracle = ctx.oracle

        def wrong(input_value):
            return int(oracle(input_value)) & 0xFF

        return wrong

    def mutate_output(self, input_value, correct_output):
        return int(correct_output) & 0xFF

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        return narrow_entry_return_expressions(original_code, ctx.entry_fn)


class SignedOverflowMutator:
    """Use paired hooks whose emitted witnesses must trip fail-fast UBSan."""

    failure_mode = "signed_overflow"
    verification_kind = "signed_overflow_sanitizer"

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return (
            callable(ctx.oracle_mutation_hooks.get(self.failure_mode))
            and callable(ctx.code_mutation_hooks.get(self.failure_mode))
        )

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        hook = ctx.oracle_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("signed_overflow requires a witness-oracle hook")
        return hook

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        hook = ctx.code_mutation_hooks.get(self.failure_mode)
        if not callable(hook):
            raise ValueError("signed_overflow requires a code hook")
        return hook(original_code)


# Guard type retained for hostile registry tests. The binding iter-2 registry
# below now has concrete implementations for all six modes.
class _UnimplementedMutator:
    """Placeholder marking iter-2 modes whose concrete implementation
    hasn't landed yet. Marked applicable=False everywhere; family
    declarations citing the mode get filtered + counted; no silent
    emission of unimplemented mutations."""
    def __init__(self, failure_mode: str):
        self.failure_mode = failure_mode

    def applicable_to(self, ctx: FamilyContext) -> bool:
        return False  # never applicable until implementation lands

    def mutate_oracle(self, ctx: FamilyContext) -> Callable:
        raise NotImplementedError(
            f"mutator {self.failure_mode!r} is in the iter-2 taxonomy but not "
            f"yet implemented; family applicability declarations should not "
            f"cite it until the concrete mutator lands. This guard prevents "
            f"a 'declared but never injected' silent gap."
        )

    def mutate_code(self, ctx: FamilyContext, original_code: str) -> str:
        # Same guard as mutate_oracle: never silent-pass an unimplemented mode.
        raise NotImplementedError(
            f"mutator {self.failure_mode!r} mutate_code not implemented "
            f"(same gating as mutate_oracle)."
        )

    def mutate_output(self, input_value, correct_output):
        raise NotImplementedError(
            f"mutator {self.failure_mode!r} mutate_output not implemented"
        )


# Registry (sp's single audit point per the Q4 redirect): one place to see
# the full iter-2 mutation taxonomy + implementation status.
MUTATORS: Dict[str, Mutator] = {
    "off_by_one":              OffByOneMutator(),
    "wrong_arithmetic_op":     WrongArithmeticOpMutator(),
    "missing_input_validation": MissingInputValidationMutator(),
    "type_unsafe_cast":        TypeUnsafeCastMutator(),
    "missing_bounds_check":    MissingBoundsCheckMutator(),
    "signed_overflow":         SignedOverflowMutator(),
}


def is_implemented(failure_mode: str) -> bool:
    """True iff the mode's mutator is implemented (not a placeholder).
    Family-side gen_negatives uses this to filter applicable-but-not-yet-
    implemented modes silently (telemetry counts them, doesn't emit them)."""
    mut = MUTATORS.get(failure_mode)
    return mut is not None and not isinstance(mut, _UnimplementedMutator)


def _verify_admit_false_structural(
    correct_oracle: Callable,
    wrong_oracle: Callable,
    sample_inputs: tuple,
) -> bool:
    """Check (1) STRUCTURAL pre-check: mutated oracle differs from correct
    on at least one sample input. Cheap pre-filter; check (2) + (3) are the
    binding gates."""
    return any(
        correct_oracle(inp) != wrong_oracle(inp)
        for inp in sample_inputs
    )


def _exact_input_equal(left, right) -> bool:
    """Compare inputs without merging representation-distinct values."""
    if type(left) is not type(right):
        return False
    try:
        equal = left == right
    except Exception:
        return left is right
    return equal if isinstance(equal, bool) else False


def _exact_input_index(inputs: list, candidate) -> Optional[int]:
    for index, existing in enumerate(inputs):
        if _exact_input_equal(existing, candidate):
            return index
    return None


def _count_duplicate_inputs(inputs: tuple) -> int:
    unique = []
    duplicates = 0
    for candidate in inputs:
        if _exact_input_index(unique, candidate) is None:
            unique.append(candidate)
        else:
            duplicates += 1
    return duplicates


def _collapse_input_snapshots(
    inputs: tuple, oracle_outputs: tuple,
) -> Tuple[tuple, tuple, bool]:
    """Collapse exact duplicate inputs; flag inconsistent oracle snapshots."""
    unique_inputs = []
    unique_outputs = []
    for candidate, outputs in zip(inputs, oracle_outputs):
        index = _exact_input_index(unique_inputs, candidate)
        if index is None:
            unique_inputs.append(candidate)
            unique_outputs.append(outputs)
        elif unique_outputs[index] != outputs:
            return (tuple(unique_inputs), tuple(unique_outputs), True)
    return (tuple(unique_inputs), tuple(unique_outputs), False)


def _resolved_gcc() -> Optional[str]:
    """Return the image compiler name when the strict-C engine is importable.

    This is not daemon/image readiness or host compiler discovery. All mutation
    compiler calls use the pinned Docker transport and fail closed on failure.
    """
    try:
        _activate_strict_engine()
        return "gcc"
    except Exception:
        return None


def gcc_available() -> bool:
    """Compatibility probe for the image compiler interface, not native readiness."""
    return _resolved_gcc() is not None


def _signature_arity(signature: str, entry_fn: str) -> Optional[int]:
    """Return fixed parameter count, or None when it cannot be proven.

    Nested parentheses support function-pointer parameters. Variadic and
    old-style empty parameter lists deliberately remain unknown so GCC keeps
    authority over those call shapes.
    """
    if not signature or not entry_fn:
        return None
    match = re.search(r"\b" + re.escape(entry_fn) + r"\s*\(", signature)
    if match is None:
        return None
    start = match.end() - 1
    depth = 0
    commas = 0
    end = None
    for index in range(start, len(signature)):
        char = signature[index]
        if char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                end = index
                break
            if depth < 0:
                return None
        elif char == "," and depth == 1:
            commas += 1
    if end is None:
        return None
    parameters = signature[start + 1:end].strip()
    if parameters == "void":
        return 0
    if not parameters or "..." in parameters:
        return None
    return commas + 1


_REPO_ROOT = Path(__file__).resolve().parents[1]
_STRICT_C_ROOT = (_REPO_ROOT / "strict_c_pipeline").resolve()
_GEM_ROOT = (_REPO_ROOT / "gem_pipeline").resolve()


def _module_is_from_strict_c(module) -> bool:
    path = getattr(module, "__file__", None)
    if not path:
        return False
    try:
        Path(path).resolve().relative_to(_STRICT_C_ROOT)
    except (OSError, ValueError):
        return False
    return True


def _activate_strict_engine():
    """Return strict-C engine, evicting any cached English ``src`` package."""
    engine_module = sys.modules.get("src.verification.engine")
    src_module = sys.modules.get("src")
    if (
        _module_is_from_strict_c(engine_module)
        and _module_is_from_strict_c(src_module)
    ):
        return engine_module
    if str(_GEM_ROOT) not in sys.path:
        sys.path.insert(0, str(_GEM_ROOT))
    from src_root_loader import activate_src_root

    activate_src_root("strict_c_pipeline")
    return importlib.import_module("src.verification.engine")


def admit_c_quad_available() -> bool:
    """check-(3) env-presence: strict_c_pipeline's admit gate importable means
    we can run the full production round-trip on the mutated quad. Uses the
    same strict_c_pipeline-root-on-sys.path pattern as _resolved_gcc() so the
    detection works regardless of caller's sys.path (CLI vs pytest)."""
    try:
        engine_module = _activate_strict_engine()
        if not hasattr(engine_module, "VerificationEngine"):
            return False
        if not hasattr(engine_module, "admit_c_quad"):
            return False
        return True
    except Exception:
        return False


_MUTATION_IMAGE = "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"


class _MutationSandbox:
    """One isolated worker; trusted Python builds drivers, C stays in Docker.

    Only directories allocated here may be mounted. This is not a general
    subprocess replacement and must never be installed on the stdlib module.
    """
    FLAGS = ('-std=c11', '-O0', '-Wall', '-Wextra', '-Werror', '-pedantic',
             '-fsanitize=address,undefined', '-fno-sanitize-recover=all')
    SANITIZER_ENV = {'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1',
                     'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}

    def __init__(self, verifier, max_calls=256):
        if type(max_calls) is not int or not 1 <= max_calls <= 4096:
            raise ValueError('Invalid mutation sandbox call budget')
        if verifier.container_mode is not True or verifier.container_image != _MUTATION_IMAGE:
            raise ValueError('Pinned Docker verifier required')
        self.verifier = verifier
        self.remaining = max_calls
        self.roots = set()
        self.binaries = {}
        self.receipts = []

    @contextmanager
    def temporary_directory(self):
        # Native compiler chmods work0777; the enclosing directory stays0700.
        with tempfile.TemporaryDirectory(prefix='cmodels-mutation-') as parent:
            work = Path(parent) / 'work'
            work.mkdir()
            self.roots.add(work)
            try:
                yield str(work)
            finally:
                self.roots.remove(work)
                self.binaries.pop(work / 'a.out', None)

    def _file(self, path, root):
        path = Path(path)
        if path.parent != root or path.resolve() != path:
            raise ValueError('Mutation path outside private compile directory')
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 8 * 1024 * 1024:
            raise ValueError('Mutation input must be a bounded regular file')
        return info

    def run(self, argv, *, capture_output, timeout, text=False, env=None):
        if (not isinstance(argv, list) or not argv or capture_output is not True
                or type(text) is not bool):
            raise ValueError('Unsupported mutation subprocess contract')
        if self.remaining <= 0:
            raise OSError('Mutation sandbox call budget exhausted')
        self.remaining -= 1
        verifier = self.verifier
        if argv[0] == 'gcc':
            if (len(argv) != 12 or tuple(argv[1:9]) != self.FLAGS
                    or argv[10] != '-o' or timeout != 10 or env is not None):
                raise ValueError('Unsupported mutation compiler arguments')
            source, binary = Path(argv[9]), Path(argv[11])
            root = source.parent
            if root not in self.roots or source.name != 'drv.c' or binary != root / 'a.out':
                raise ValueError('Unowned mutation compile directory')
            self._file(source, root)
            self._file(root / 'mod.c', root)
            if binary.exists() or binary.is_symlink():
                raise ValueError('Mutation output already exists')
            command, name = verifier._compile_container(str(root),
                ['gcc', *self.FLAGS, 'drv.c', '-o', 'a.out'])
        else:
            if len(argv) != 2 or timeout != 5 or not isinstance(argv[1], str) or not argv[1].isdigit():
                raise ValueError('Unsupported mutation execution arguments')
            binary = Path(argv[0])
            if binary.parent not in self.roots or binary not in self.binaries:
                raise ValueError('Unowned mutation executable')
            info = self._file(binary, binary.parent)
            if (info.st_dev, info.st_ino) != self.binaries[binary]:
                raise ValueError('Mutation executable replaced')
            if env is not None and any(env.get(k) != v for k, v in self.SANITIZER_ENV.items()):
                raise ValueError('Unsupported sanitizer environment')
            name = 'lamut_' + uuid.uuid4().hex
            command = (['docker', 'run', '--name', name, '--rm', '--pull=never']
                + verifier._docker_owner_args() + verifier._HARDENED_ISOLATION_FLAGS
                + ['--memory=512m', '--cpus=1', '--pids-limit=128'])
            if env is not None:
                for key, value in self.SANITIZER_ENV.items():
                    command += ['-e', key + '=' + value]
            command += ['-v', str(binary) + ':/sbx/app:ro', _MUTATION_IMAGE,
                        'timeout', '-s', 'KILL', '5', '/sbx/app', argv[1]]
        try:
            with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, start_new_session=True,
                                  env={'PATH': '/usr/bin:/bin'}) as process:
                try:
                    stdout, stderr, timed_out, oversized = verifier._communicate_capped(process, timeout)
                    rc = process.returncode
                except BaseException:
                    # Never let Popen.__exit__ wait on a still-running client.
                    if process.poll() is None:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=5)
                    raise
            self.receipts.append({'phase': 'compile' if argv[0] == 'gcc' else 'execute',
                                  'returncode': rc, 'timed_out': timed_out, 'oversized': oversized})
            if timed_out:
                raise subprocess.TimeoutExpired(argv, timeout)
            if oversized or rc is None or rc < 0 or rc in (125, 126, 127, 137):
                raise OSError('Mutation sandbox execution incomplete')
            if argv[0] == 'gcc' and rc == 0:
                info = self._file(binary, binary.parent)
                self.binaries[binary] = (info.st_dev, info.st_ino)
            return subprocess.CompletedProcess(argv, rc, stdout if text else stdout.encode(),
                                               stderr if text else stderr.encode())
        finally:
            verifier._docker_kill(name, timeout=15)



def _mutation_sandbox():
    return _MutationSandbox(_mutation_verifier(_activate_strict_engine()))


def _mutation_verifier(engine_module):
    engine = engine_module.VerificationEngine(
        container_mode=True, container_image=_MUTATION_IMAGE,
        exec_timeout=5, docker_timeout=60, exec_cpus="1", exec_memory="512m")
    engine.exec_cpus = "1"
    engine.exec_memory = "512m"
    return engine

def _compile_and_run_many(
    c_source: str,
    input_values: tuple,
    entry_fn: str,
    *,
    gcc_bin: str,
    expected_arity: Optional[int] = None,
    case_renderer: Optional[Callable] = None,
    _allow_isolated_fallback: bool = True,
    _sandbox=None,
) -> List[Optional[int]]:
    """Compile once, then evaluate each parity input in a fresh process.

    Each trusted input remains an exact C literal in its own switch case, so
    this preserves the old driver semantics while avoiding one identical GCC
    compile per sample. Integer scalar results travel through ``long long`` so
    int- and long-returning families remain warning-clean. Compile, runtime,
    and non-integer failures remain None and can never satisfy parity.
    """
    if not input_values:
        return []
    cases = []
    valid_indices = []
    for index, input_value in enumerate(input_values):
        try:
            if case_renderer is not None:
                rendered = case_renderer(input_value, entry_fn)
                if (
                    not isinstance(rendered, tuple)
                    or len(rendered) != 2
                    or not all(isinstance(part, str) for part in rendered)
                ):
                    continue
                setup, call_expression = rendered
                if not call_expression.strip():
                    continue
                valid_indices.append(index)
                cases.append(
                    f"    case {index}: {{\n{setup}"
                    f'        printf("%lld\\n", (long long)('
                    f"{call_expression})); return 0;\n"
                    "    }\n"
                )
                continue
            if isinstance(input_value, (list, tuple)):
                arguments = tuple(input_value)
            else:
                arguments = (input_value,)
            if expected_arity is not None and len(arguments) != expected_arity:
                continue
            arglist = ", ".join(str(int(x)) for x in arguments)
        except (TypeError, ValueError, OverflowError):
            continue
        valid_indices.append(index)
        cases.append(
            f'    case {index}: printf("%lld\\n", (long long)('
            f'{entry_fn}({arglist}))); return 0;\n'
        )
    if not valid_indices:
        return [None] * len(input_values)
    driver = (
        '#include "mod.c"\n'
        '#include <stdio.h>\n'
        '#include <stdlib.h>\n'
        'int main(int argc, char **argv) {\n'
        '    char *end = NULL;\n'
        '    if (argc != 2) return 2;\n'
        '    long choice = strtol(argv[1], &end, 10);\n'
        "    if (end == argv[1] || *end != '\\0') return 2;\n"
        '    switch (choice) {\n'
        + "".join(cases)
        + '    default: return 2;\n'
        '    }\n'
        '}\n'
    )
    sandbox = _sandbox if _sandbox is not None else _mutation_sandbox()
    with sandbox.temporary_directory() as td:
        src_path = os.path.join(td, "mod.c")
        drv_path = os.path.join(td, "drv.c")
        bin_path = os.path.join(td, "a.out")
        with open(src_path, "w") as f:
            f.write(c_source)
        with open(drv_path, "w") as f:
            f.write(driver)
        try:
            r = sandbox.run(
                [
                    "gcc",
                    "-std=c11",
                    "-O0",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    "-pedantic",
                    "-fsanitize=address,undefined",
                    "-fno-sanitize-recover=all",
                    drv_path,
                    "-o",
                    bin_path,
                ],
                capture_output=True, timeout=10,
            )
            if r.returncode != 0:
                if _allow_isolated_fallback and len(valid_indices) > 1:
                    outputs: List[Optional[int]] = [None] * len(input_values)
                    for index in valid_indices:
                        outputs[index] = _compile_and_run_many(
                            c_source,
                            (input_values[index],),
                            entry_fn,
                            gcc_bin=gcc_bin,
                            expected_arity=expected_arity,
                            case_renderer=case_renderer,
                            _allow_isolated_fallback=False,
                            _sandbox=sandbox,
                        )[0]
                    return outputs
                return [None] * len(input_values)
            outputs: List[Optional[int]] = [None] * len(input_values)
            for index in valid_indices:
                try:
                    r = sandbox.run(
                        [bin_path, str(index)],
                        capture_output=True,
                        timeout=5,
                        text=True,
                    )
                    outputs[index] = (
                        int(r.stdout.strip()) if r.returncode == 0 else None
                    )
                except (subprocess.TimeoutExpired, ValueError, OSError):
                    pass
            return outputs
        except (subprocess.TimeoutExpired, OSError):
            return [None] * len(input_values)


def _compile_and_run(c_source: str, input_value, entry_fn: str) -> Optional[int]:
    """Backward-compatible one-input wrapper for check-(2) helpers."""
    gcc_bin = _resolved_gcc()
    if gcc_bin is None:
        return None
    return _compile_and_run_many(
        c_source,
        (input_value,),
        entry_fn,
        gcc_bin=gcc_bin,
    )[0]


def _verify_oracle_code_parity(
    correct_oracle: Callable,
    wrong_oracle: Optional[Callable],
    mutated_code: str,
    sample_inputs: tuple,
    entry_fn: str,
    *,
    signature: str = "",
    oracle_outputs: Optional[tuple] = None,
    case_renderer: Optional[Callable] = None,
) -> Tuple[bool, str]:
    """Check (2) ORACLE↔CODE PARITY: the mutated code, when compiled + run on
    >=1 sample input, produces the output the mutated oracle predicts.

    Returns (passed, reason). passed=True iff at least one sample input differs
    from the correct oracle and every such differentiating sample produces the
    mutated oracle's output. This prevents one good witness from authorizing
    mislabeled negatives at other sampled inputs.

    LOUD-skip via reason='env-absent:gcc' when gcc unavailable (caller
    counts this in skipped_modes per never-silent discipline).
    """
    gcc_bin = _resolved_gcc()
    if gcc_bin is None:
        return (False, "env-absent:gcc")
    if not entry_fn:
        return (False, "ctx.entry_fn empty (can't build driver)")
    if oracle_outputs is None:
        if wrong_oracle is None:
            return (False, "wrong-oracle-required-without-output-snapshot")
        oracle_outputs = tuple(
            (correct_oracle(inp), wrong_oracle(inp))
            for inp in sample_inputs
        )
    if len(oracle_outputs) != len(sample_inputs):
        return (False, "oracle-output-count-mismatch")
    differentiating = []
    for inp, (correct_expected, oracle_predicted) in zip(
        sample_inputs, oracle_outputs,
    ):
        if oracle_predicted != correct_expected:
            differentiating.append((inp, oracle_predicted))
    if not differentiating:
        return (
            False,
            "no-parity-input-found (no sample differs from correct oracle)",
        )
    code_outputs = _compile_and_run_many(
        mutated_code,
        tuple(inp for inp, _ in differentiating),
        entry_fn,
        gcc_bin=gcc_bin,
        expected_arity=_signature_arity(signature, entry_fn),
        case_renderer=case_renderer,
    )
    witness = None
    for (inp, oracle_predicted), code_actual in zip(
        differentiating, code_outputs,
    ):
        if code_actual != oracle_predicted:
            return (
                False,
                f"parity-mismatch:input={inp}_code={code_actual}_"
                f"oracle={oracle_predicted}",
            )
        if witness is None:
            witness = (inp, code_actual)
    if witness is not None:
        return (True, f"parity-ok:input={witness[0]}_out={witness[1]}")
    return (False, "no-parity-input-found (no executable differing sample)")


def _verify_sanitizer_evidence(
    mutated_code: str,
    sample_inputs: tuple,
    entry_fn: str,
    *,
    signature: str = "",
    diagnostic_fragments: tuple[str, ...],
    evidence_label: str,
    success_label: str | None = None,
    _sandbox=None,
) -> Tuple[bool, str]:
    """Require fail-fast sanitizer evidence for every structured witness.

    Inputs must fit the ordinary fixed-arity integer driver; structured
    families need a later explicitly bound renderer path.
    """
    gcc_bin = _resolved_gcc()
    if gcc_bin is None:
        return (False, "env-absent:gcc")
    if not entry_fn:
        return (False, "ctx.entry_fn empty (can't build driver)")
    if not sample_inputs:
        return (False, f"no-{evidence_label}-witness")
    expected_arity = _signature_arity(signature, entry_fn)
    cases = []
    for index, input_value in enumerate(sample_inputs):
        arguments = input_value if isinstance(input_value, tuple) else (input_value,)
        if expected_arity is not None and len(arguments) != expected_arity:
            return (False, f"invalid-witness-arity:input={input_value}")
        try:
            arglist = ", ".join(str(int(value)) for value in arguments)
        except (TypeError, ValueError, OverflowError):
            return (False, f"invalid-witness-input:{input_value}")
        cases.append(
            f"    case {index}: {{ volatile long long observed = "
            f"(long long){entry_fn}({arglist}); (void)observed; return 0; }}\n")
    driver = (
        '#include "mod.c"\n'
        '#include <stdlib.h>\n'
        'int main(int argc, char **argv) {\n'
        '    if (argc != 2) return 2;\n'
        '    switch ((int)strtol(argv[1], NULL, 10)) {\n'
        + "".join(cases)
        + '    default: return 2;\n'
        '    }\n'
        '}\n'
    )
    sandbox = _sandbox if _sandbox is not None else _mutation_sandbox()
    with sandbox.temporary_directory() as td:
        src_path = os.path.join(td, "mod.c")
        drv_path = os.path.join(td, "drv.c")
        bin_path = os.path.join(td, "a.out")
        with open(src_path, "w") as handle:
            handle.write(mutated_code)
        with open(drv_path, "w") as handle:
            handle.write(driver)
        try:
            compiled = sandbox.run(
                ["gcc", "-std=c11", "-O0", "-Wall", "-Wextra", "-Werror",
                 "-pedantic", "-fsanitize=address,undefined",
                 "-fno-sanitize-recover=all", drv_path, "-o", bin_path],
                capture_output=True, text=True, timeout=10,
            )
        except (OSError, subprocess.TimeoutExpired):
            return (False, "compile-failed")
        if compiled.returncode != 0:
            return (False, "compile-failed")
        for index, input_value in enumerate(sample_inputs):
            try:
                executed = sandbox.run(
                    [bin_path, str(index)], capture_output=True, text=True,
                    timeout=5,
                    env={**os.environ,
                         "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                         "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1"},
                )
            except (OSError, subprocess.TimeoutExpired):
                return (False, f"runtime-failed:input={input_value}")
            if executed.returncode == 0 or not any(
                diagnostic in executed.stderr
                for diagnostic in diagnostic_fragments
            ):
                return (
                    False,
                    f"{evidence_label}-diagnostic-missing:input={input_value}"
                    f"_rc={executed.returncode}",
                )
    return (
        True,
        f"{success_label or evidence_label + '-sanitizer'}-ok:"
        f"witnesses={len(sample_inputs)}",
    )


def _verify_signed_overflow_evidence(
    mutated_code: str,
    sample_inputs: tuple,
    entry_fn: str,
    *,
    signature: str = "",
) -> Tuple[bool, str]:
    """Require D-20260808-04 fail-fast UBSan evidence for every witness."""
    return _verify_sanitizer_evidence(
        mutated_code, sample_inputs, entry_fn, signature=signature,
        diagnostic_fragments=("runtime error: signed integer overflow:",),
        evidence_label="signed-overflow",
        success_label="signed-overflow-ubsan",
    )


def _verify_missing_bounds_evidence(
    mutated_code: str,
    sample_inputs: tuple,
    entry_fn: str,
    *,
    signature: str = "",
) -> Tuple[bool, str]:
    """Require fail-fast ASan or exact UBSan bounds evidence per witness."""
    return _verify_sanitizer_evidence(
        mutated_code, sample_inputs, entry_fn, signature=signature,
        diagnostic_fragments=(
            "ERROR: AddressSanitizer: stack-buffer-overflow",
            "ERROR: AddressSanitizer: heap-buffer-overflow",
            "runtime error: index ",
            "runtime error: shift exponent ",
        ),
        evidence_label="missing-bounds-check",
    )


_MUTATION_REJECTION_KINDS = frozenset({
    "static_analysis", "compilation", "testbench_rejection",
    "testbench_inadequate", "testbench_incomplete", "testbench_tampering",
    "reasoning_rejected", "spec_overclaim_overflow",
    "test_evolution_discriminated", "thought_trace_rejected",
})


def _verify_admit_c_quad_rejects(
    mutated_quad: dict,
) -> Tuple[bool, str]:
    """Check (3) FULL admit_c_quad ROUND-TRIP: the mutated quad gets REJECTED
    by the production admit gate. The soundness-critical binding — a "rejected"
    that actually admits → mislabeled DPO pair → trains the wrong preference.

    Returns (passed, reason). passed=True iff admit_c_quad returns
    admitted=False with a recognized non-infrastructure verification failure.

    LOUD-skip via reason='env-absent:admit_c_quad' when the strict_c engine
    isn't importable. Caller counts this per never-silent discipline.
    """
    if not admit_c_quad_available():
        return (False, "env-absent:admit_c_quad")
    try:
        # admit_c_quad_available() already ensured strict_c_pipeline is on
        # sys.path; import via the now-resolvable `src.X` path. admit_c_quad
        # is a MODULE-LEVEL function (engine.py:786), not a method on
        # VerificationEngine — takes (verifier, quad, require_citation=False)
        # and returns {admitted, verification, reasoning, adequacy, discrimination}.
        engine_module = _activate_strict_engine()
        engine = _mutation_verifier(engine_module)
        result = engine_module.admit_c_quad(engine, mutated_quad)
        # admit_c_quad return shape varies (bool, dict, namedtuple per legacy
        # contract). Handle the common shapes; treat anything unparseable as
        # LOUD-skip rather than silent-pass.
        # codex sample-gen audit (HIGH net-new, high-effort rerun): require an EXPLICIT boolean `admitted`.
        # `result.get("admitted", False)` / `getattr(..., False)` made a dict MISSING the key (or a non-dict
        # without the attr) default to False -> "rejected-as-expected", emitting a negative TestEntry stamped
        # verified_admitted=False even though the production reject proof was NEVER parsed. A malformed verdict
        # must LOUD-skip, not silently pass as a proven rejection.
        if isinstance(result, bool):
            admitted = result
        elif isinstance(result, dict) and isinstance(result.get("admitted"), bool):
            admitted = result["admitted"]
        elif not isinstance(result, (bool, dict)) and isinstance(getattr(result, "admitted", None), bool):
            admitted = result.admitted
        else:
            _shape = type(result).__name__ if not isinstance(result, dict) else "dict-missing-bool-admitted"
            return (False, f"malformed-admit-result:{_shape}")
        if admitted:
            # admit_c_quad ADMITTED a "negative" — soundness violation.
            return (False, "ADMIT-VIOLATION:mutated_quad_was_admitted")
        # A refusal to execute is not evidence that the mutation is incorrect.
        verification = result.get("verification") if isinstance(result, dict) else None
        if not isinstance(verification, dict) or verification.get("success") is not False:
            return (False, "unproven-admit-rejection")
        kind = verification.get("failure_kind")
        if not isinstance(kind, str) or kind not in _MUTATION_REJECTION_KINDS:
            detail = kind if isinstance(kind, str) else "missing-kind"
            return (False, f"unproven-admit-rejection:{detail}")
        error = engine_module._oracle_result_contract_error(verification)
        if error is not None:
            return (False, f"unproven-admit-rejection:malformed-evidence:{error}")
        return (True, "rejected-as-expected")
    except Exception as exc:
        return (False, f"admit_c_quad-error:{type(exc).__name__}:{exc}")


@dataclass
class GenTelemetry:
    """LOUD-counted skip telemetry per lead's Q1 refinement T16:00Z: silent
    skips of placeholder-mode declarations / parity-check failures /
    env-absent admit_c_quad would hide family misconfig. Each skip is
    counted by (mode, reason) so sp's audit can spot drift."""
    emitted_by_mode: Dict[str, int] = field(default_factory=dict)
    skipped_by_mode_and_reason: Dict[Tuple[str, str], int] = field(default_factory=dict)

    def emit(self, mode: str) -> None:
        self.emitted_by_mode[mode] = self.emitted_by_mode.get(mode, 0) + 1

    def skip(self, mode: str, reason: str) -> None:
        key = (mode, reason)
        self.skipped_by_mode_and_reason[key] = self.skipped_by_mode_and_reason.get(key, 0) + 1

    def summary(self) -> str:
        """Human-readable summary for stderr/log emission. Each non-zero
        emit/skip line is shown so the LOUD discipline is auditable."""
        lines = ["gen_via_mutation_lib telemetry:"]
        if self.emitted_by_mode:
            lines.append("  emitted:")
            for mode, n in sorted(self.emitted_by_mode.items()):
                lines.append(f"    {mode}: {n}")
        if self.skipped_by_mode_and_reason:
            lines.append("  skipped (LOUD, never silent):")
            for (mode, reason), n in sorted(self.skipped_by_mode_and_reason.items()):
                lines.append(f"    {mode} | {reason}: {n}")
        return "\n".join(lines)


def gen_via_mutation_lib(
    *,
    ctx: FamilyContext,
    applicable_modes: List[str],
    test_inputs: tuple,
    require_admit_c_quad: bool = False,
    telemetry: Optional[GenTelemetry] = None,
) -> List[dict]:
    """Generate negative TestEntries for `ctx` via the shared mutation library.

    Args:
      ctx: family-side declaration of signature + oracle + boundaries +
        original_code + code_mutation_hooks
      applicable_modes: list of failure_mode tags this family declares
        meaningful for its shape
      test_inputs: spec-derived seed list to evaluate the mutation on
      require_admit_c_quad: when True, REQUIRE check-(3) to actually run
        (env-absent → raise rather than LOUD-skip). Use this gate before
        Phase-4 fan-out or before any negative reaches training. Default
        False allows POC + dev workflows; production callers set True.
      telemetry: optional GenTelemetry to collect LOUD-counted emit/skip
        counts. Created internally if None; not exposed to caller in that
        case. Pass in a shared one across calls to aggregate across families.

    Returns: list of TestEntry dicts (polarity='negative') that PASSED all
    3 gates: (1) structural pre-check + (2) oracle↔code parity + (3) full
    admit_c_quad round-trip. Each carries the buggy `code` as the DPO
    `rejected` payload. Skipped negatives are LOUD-counted in telemetry,
    never silently dropped.

    Phase 1b binding per c-models lead's contract approval T16:30Z.
    """
    from sample_test_entry import TestEntry

    correct = ctx.oracle
    if correct is None:
        raise ValueError(
            "gen_via_mutation_lib: ctx.oracle is required (the family's "
            "deterministic Python oracle that the mutator wraps)"
        )

    if telemetry is None:
        telemetry = GenTelemetry()

    out: List[dict] = []
    seen_modes = set()
    positive_quad_snapshot: Optional[dict] = None
    positive_quad: Optional[dict] = None
    positive_quad_snapshot_error: Optional[str] = None
    positive_quad_snapshot_attempted = False
    builtin_correct_outputs: Optional[tuple] = None
    builtin_correct_outputs_error: Optional[str] = None
    builtin_correct_outputs_attempted = False
    for mode in applicable_modes:
        if mode not in MUTATORS:
            raise ValueError(
                f"gen_via_mutation_lib: failure_mode {mode!r} is not in the "
                f"iter-2 taxonomy ({sorted(ITER_2_FAILURE_MODES)}). Adding "
                f"a new mode requires a Mutator implementation + sp's audit; "
                f"don't silently pass an unknown mode."
            )
        if mode in seen_modes:
            telemetry.skip(mode, "duplicate-mode")
            continue
        seen_modes.add(mode)
        if not is_implemented(mode):
            # Lead's Q1 refinement: LOUD-count the skip; don't silently drop.
            # A family declaring an unimplemented mode is likely a misconfig.
            telemetry.skip(mode, "unimplemented-placeholder")
            continue
        mutator = MUTATORS[mode]
        try:
            applicable = mutator.applicable_to(ctx)
        except Exception as exc:
            telemetry.skip(
                mode, f"applicable-to-error:{type(exc).__name__}",
            )
            continue
        if not applicable:
            telemetry.skip(mode, "applicable_to-False")
            continue

        # When source exists, bind check-(3)'s positive artifact before any
        # oracle evaluation or mutation extension work. A missing, malformed,
        # or stale positive quad can never authorize emission, so later work
        # would be both wasted and capable of masking the binding failure.
        if ctx.original_code is not None:
            if ctx.positive_quad is None:
                telemetry.skip(mode, "ctx.positive_quad-required-for-check-3")
                continue
            if not positive_quad_snapshot_attempted:
                positive_quad_snapshot_attempted = True
                try:
                    positive_quad_snapshot = dict(ctx.positive_quad)
                except Exception as exc:
                    positive_quad_snapshot_error = type(exc).__name__
            if positive_quad_snapshot_error is not None:
                telemetry.skip(
                    mode,
                    f"positive-quad-snapshot-error:{positive_quad_snapshot_error}",
                )
                continue
            assert positive_quad_snapshot is not None
            positive_quad = positive_quad_snapshot
            try:
                positive_code = positive_quad["code"]
            except KeyError:
                telemetry.skip(mode, "positive-quad-code-error:KeyError")
                continue
            if positive_code != ctx.original_code:
                telemetry.skip(mode, "positive-quad-code-mismatch")
                continue

        parity_inputs = (
            ctx.sample_inputs
            if test_inputs == ctx.sample_inputs
            else ctx.sample_inputs + test_inputs
        )
        try:
            oracle_hook = ctx.oracle_mutation_hooks.get(mode)
        except Exception as exc:
            telemetry.skip(
                mode,
                f"oracle-hook-lookup-error:{type(exc).__name__}",
            )
            continue
        if oracle_hook is not None and not callable(oracle_hook):
            telemetry.skip(mode, "oracle-hook-not-callable")
            continue
        try:
            mutate_output = (
                None if oracle_hook is not None
                else getattr(mutator, "mutate_output", None)
            )
        except Exception as exc:
            telemetry.skip(
                mode,
                f"mutate-output-lookup-error:{type(exc).__name__}",
            )
            continue
        # Output-transform mutators consume the immutable correct-output
        # snapshot directly. Do not construct their redundant wrapped oracle:
        # that repeats extension work and lets an unused constructor suppress
        # an otherwise valid mode. Legacy mutators still use mutate_oracle.
        if oracle_hook is not None:
            wrong_oracle = oracle_hook
        elif callable(mutate_output):
            wrong_oracle = None
        else:
            try:
                wrong_oracle = mutator.mutate_oracle(ctx)
            except Exception as exc:
                telemetry.skip(
                    mode, f"mutate-oracle-error:{type(exc).__name__}",
                )
                continue
        if callable(mutate_output) and not builtin_correct_outputs_attempted:
            builtin_correct_outputs_attempted = True
            try:
                builtin_correct_outputs = tuple(
                    correct(inp) for inp in parity_inputs
                )
            except Exception as exc:
                builtin_correct_outputs_error = type(exc).__name__
        if callable(mutate_output) and builtin_correct_outputs_error is not None:
            telemetry.skip(
                mode,
                f"oracle-evaluation-error:{builtin_correct_outputs_error}",
            )
            continue
        try:
            if callable(mutate_output):
                assert builtin_correct_outputs is not None
                oracle_outputs = tuple(
                    (
                        correct_output,
                        mutate_output(inp, correct_output),
                    )
                    for inp, correct_output in zip(
                        parity_inputs, builtin_correct_outputs,
                    )
                )
            else:
                oracle_outputs = tuple(
                    (correct(inp), wrong_oracle(inp))
                    for inp in parity_inputs
                )
        except Exception as exc:
            telemetry.skip(
                mode, f"oracle-evaluation-error:{type(exc).__name__}",
            )
            continue

        for _ in range(_count_duplicate_inputs(ctx.sample_inputs)):
            telemetry.skip(mode, "duplicate-sample-input")
        for _ in range(_count_duplicate_inputs(test_inputs)):
            telemetry.skip(mode, "duplicate-test-input")
        unique_parity_inputs, unique_oracle_outputs, duplicate_drift = (
            _collapse_input_snapshots(parity_inputs, oracle_outputs)
        )
        if duplicate_drift:
            telemetry.skip(mode, "duplicate-input-oracle-drift")
            continue

        # Check (1) STRUCTURAL: cheap pre-filter
        sample_outputs = oracle_outputs[:len(ctx.sample_inputs)]
        if not any(
            correct_out != wrong_out
            for correct_out, wrong_out in sample_outputs
        ):
            telemetry.skip(mode, "check-1-structural-no-differ")
            continue

        # Phase 1b: produce mutated code for this mode
        if ctx.original_code is None:
            # Original code is required for mutate_code. Without it we'd be
            # at Phase-1a parity (oracle-only mutation); LOUD-skip rather
            # than silently emit oracle-only negatives.
            telemetry.skip(mode, "ctx.original_code-required-for-mutate_code")
            continue

        # Family-side code_mutation_hooks override the shared mutator's
        # mutate_code when present (per FamilyContext.code_mutation_hooks
        # contract). Falls through to shared mutator otherwise.
        try:
            hook = ctx.code_mutation_hooks.get(mode)
            if hook is not None:
                mutated_code = hook(ctx.original_code)
            else:
                mutated_code = mutator.mutate_code(ctx, ctx.original_code)
        except Exception as exc:
            telemetry.skip(mode, f"mutate-code-error:{type(exc).__name__}")
            continue

        # Hooks are extension points, so enforce their runtime contract before
        # paying for compilation.  Empty/non-string results would otherwise
        # crash inside the parity runner; unchanged source is not a mutation.
        if not isinstance(mutated_code, str) or not mutated_code.strip():
            telemetry.skip(mode, "mutate-code-invalid")
            continue
        if mutated_code == ctx.original_code:
            telemetry.skip(mode, "mutate-code-no-change")
            continue

        assert positive_quad is not None

        # Check (2) ORACLE↔CODE PARITY: the binding sp's by-construction
        # contract makes real at the code level. Without this, a WrongArith
        # transform producing off-by-one-looking output would be MISLABELED.
        differentiating_inputs = tuple(
            inp for inp, (correct_out, wrong_out) in zip(
                unique_parity_inputs, unique_oracle_outputs)
            if correct_out != wrong_out)
        verification_kind = getattr(mutator, "verification_kind", None)
        if verification_kind == "signed_overflow_sanitizer":
            passed_2, reason_2 = _verify_signed_overflow_evidence(
                mutated_code, differentiating_inputs, ctx.entry_fn,
                signature=ctx.signature)
        elif verification_kind == "missing_bounds_check_hybrid" and all(
            isinstance(wrong_out, dict)
            and wrong_out == {"failure_kind": "missing_bounds_check"}
            for correct_out, wrong_out in unique_oracle_outputs
            if correct_out != wrong_out
        ):
            passed_2, reason_2 = _verify_missing_bounds_evidence(
                mutated_code, differentiating_inputs, ctx.entry_fn,
                signature=ctx.signature)
        else:
            passed_2, reason_2 = _verify_oracle_code_parity(
                correct, wrong_oracle, mutated_code, unique_parity_inputs,
                ctx.entry_fn,
                signature=ctx.signature,
                oracle_outputs=unique_oracle_outputs,
                case_renderer=ctx.parity_case_renderer,
            )
        if not passed_2:
            telemetry.skip(mode, f"check-2-parity:{reason_2}")
            continue

        # Check (3) FULL admit_c_quad ROUND-TRIP: the soundness-critical gate.
        # Build the mutated quad by replacing only `code` in the real positive
        # quad — the testbench (which carries the discriminating assertions)
        # must be the family's actual testbench, not an empty one.
        mutated_quad = {**positive_quad, "code": mutated_code}
        passed_3, reason_3 = _verify_admit_c_quad_rejects(mutated_quad)
        if not passed_3:
            if require_admit_c_quad and reason_3.startswith("env-absent"):
                raise RuntimeError(
                    f"gen_via_mutation_lib: require_admit_c_quad=True but "
                    f"check-(3) reports {reason_3!r}; cannot emit negatives "
                    f"without the production gate when production-required."
                )
            telemetry.skip(mode, f"check-3-admit:{reason_3}")
            continue

        # All 3 gates passed: emit negative TestEntries per differentiating input
        emitted_any = False
        test_outputs = (
            oracle_outputs
            if test_inputs == ctx.sample_inputs
            else oracle_outputs[len(ctx.sample_inputs):]
        )
        emitted_inputs = []
        for inp, (correct_out, wrong_out) in zip(test_inputs, test_outputs):
            if _exact_input_index(emitted_inputs, inp) is not None:
                continue
            emitted_inputs.append(inp)
            if wrong_out == correct_out:
                continue  # input doesn't differentiate; skip
            entry = TestEntry(
                input=inp,
                expected=wrong_out,
                discriminates_because=f"{mode}:input={inp}_correct={correct_out}_wrong={wrong_out}",
                polarity="negative",
                spec_failure_mode=mode,
                code=mutated_code,        # Phase 1b: buggy code as DPO rejected payload
                verified_admitted=False,  # passed check-(3) admit-False round-trip
            )
            out.append(entry.to_dict())
            emitted_any = True
        if emitted_any:
            telemetry.emit(mode)
        else:
            telemetry.skip(mode, "no-differentiating-test-input")
    return out
