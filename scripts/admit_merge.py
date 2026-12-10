"""admit_merge — Phase 1c routing helper: merge axis-A tests[] into the
family's testbench BEFORE admit_c_quad sees it.

Per gen-PR iter-1 spec.md §2.2 + the joint c-strict + sp Phase 1c sign-off
(thread 59335d43 / 48298416, 2026-06-28):

  Option A — merged-testbench, engine.py UNCHANGED. The admit pipeline assembles
  one testbench from the family's existing asserts + the axis-A tests[] entries
  and hands it to admit_c_quad exactly as today. No new admit path; sp's 3
  tightenings preserved by construction; bucket-3 fail-closed conservative.

C-strict's binding caveat (BIND): the merged testbench MUST be -Werror-clean.
Three sub-requirements:

  1. NO identifier collision/shadow/redefinition/unused-variable when N testpoint
     bodies share one main()'s scope. We satisfy this by construction: the merge
     only adds `assert(f_<fn>(args...) == expected);` lines — pure expression
     asserts, NO local variable declarations, so no scope conflict is possible.
  2. Cumulative per-assert runtime << exec_timeout (5s default). Cheap asserts
     are fine; expensive setup would saturate. Per-test discrimination is the
     family-author's responsibility — they pick spec-derived testpoints, and
     the testpoint generator parity-check (verify_testpoint_generators) flags
     any family whose oracle is too expensive to run at vet time.
  3. Exactly ONE main(). We INJECT into the existing main() (before its closing
     brace), never append a second one. Engine has duplicate-main protection;
     this respects it by construction.

Argument support (gen-PR iter-1):
  - Single-arg `int f_<idx>(int seed);` — scalar-int input
  - Multi-arg `int f_<idx>(int a, int b, int c, ...);` — list/tuple of ints,
    arity must match the function's declared parameter count or the merge
    raises (fail-loud > silent malformation)

Tuple/struct ARG TYPES other than `int` are still not supported — when families
adopt richer parameter types (struct *, char *, etc.) the call-convention
marshaling lands per-family. The current limitation is INT-ARGS-ONLY-OF-ANY-ARITY,
which covers all phase-1/phase-2 single-int and multi-int families."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, Tuple


# Match the family's entry-function declaration in the testbench's prelude.
# Accepts ANY number of `int <name>` parameters (1 or more). Multi-arg
# signatures supported: `int f_<idx>(int a, int b, int c);`.
# The `args` capture group holds the full `int a, int b, int c` interior.
_FN_DECL_RE = re.compile(
    r"^\s*int\s+(?P<fn>f_\d+)\s*\(\s*(?P<args>int\s+\w+(?:\s*,\s*int\s+\w+)*)\s*\)\s*;\s*$",
    re.MULTILINE,
)
# Parses one `int <name>` from the args capture; used to count parameters.
_PARAM_RE = re.compile(r"int\s+(\w+)")


def _count_params(args_text: str) -> int:
    """Count `int <name>` parameters in the function-declaration args text."""
    return len(_PARAM_RE.findall(args_text or ""))


def extract_fn_name(testbench: str) -> Optional[str]:
    """Return the entry function name from the testbench's prelude declaration,
    or None if no canonical declaration matches. Accepts both single-arg
    `int f_N(int x);` and multi-arg `int f_N(int a, int b, ...);` shapes."""
    m = _FN_DECL_RE.search(testbench or "")
    return m.group("fn") if m else None


def extract_fn_signature(testbench: str) -> Optional[Tuple[str, int]]:
    """Return (fn_name, n_params) from the testbench's declaration, or None if
    no canonical declaration is found. Multi-arg merge needs the arity so the
    test-entry's input list can be validated before formatting."""
    m = _FN_DECL_RE.search(testbench or "")
    if not m:
        return None
    return (m.group("fn"), _count_params(m.group("args")))


def _normalize_args(inp: Any) -> List[int]:
    """Coerce an input value into a list of ints. Accepts:
      - scalar int  → [int]
      - list / tuple of ints → list[int]
    Raises TypeError on anything else (bool is excluded — Python's bool is a
    subclass of int but unwanted as a C numeric arg)."""
    if isinstance(inp, bool):
        raise TypeError(
            f"admit_merge: bool input is not a C numeric (got {inp!r}); "
            f"axis-A test inputs must be int or list/tuple of ints."
        )
    if isinstance(inp, int):
        return [inp]
    if isinstance(inp, (list, tuple)):
        out = []
        for i, x in enumerate(inp):
            if isinstance(x, bool) or not isinstance(x, int):
                raise TypeError(
                    f"admit_merge: input element [{i}] is not an int "
                    f"(got {x!r}, type {type(x).__name__}); each element of "
                    f"a multi-arg input must be a plain int."
                )
            out.append(x)
        return out
    raise TypeError(
        f"admit_merge: unsupported input type {type(inp).__name__} (got {inp!r}); "
        f"axis-A test inputs must be int (single-arg) or list/tuple of ints "
        f"(multi-arg). Richer parameter types (struct, char*, etc.) require "
        f"per-family marshaling extensions."
    )


def _format_assert(fn: str, test_entry: dict, expected_n_args: Optional[int] = None) -> str:
    """Build one `assert(f_<idx>(args...) == expected);` line. Validates input
    arity against the function's declared parameter count when provided.

    Raises TypeError on non-int input/expected; ValueError on arity mismatch."""
    inp = test_entry.get("input")
    arg_list = _normalize_args(inp)
    if expected_n_args is not None and len(arg_list) != expected_n_args:
        raise ValueError(
            f"admit_merge: arity mismatch for {fn} — test input has "
            f"{len(arg_list)} arg(s) but function declares {expected_n_args}. "
            f"Input={inp!r}. The merge would emit a malformed call the engine "
            f"rejects at compile time; surfacing here so the family-author can "
            f"see which test-entry is wrong."
        )
    exp = test_entry.get("expected")
    if isinstance(exp, bool) or not isinstance(exp, int):
        raise TypeError(
            f"admit_merge: expected must be a plain int (got expected={exp!r}, "
            f"type {type(exp).__name__})."
        )
    args_str = ", ".join(str(a) for a in arg_list)
    return f"    assert({fn}({args_str}) == {exp});"


def merge_tests_into_testbench(
    testbench: str,
    tests: Sequence[dict],
    *,
    fn_name: Optional[str] = None,
    n_args: Optional[int] = None,
) -> str:
    """Return a new testbench with the axis-A tests[] entries appended as
    additional asserts inside the existing main(). Preserves -Werror-cleanliness
    by construction (only `assert(...)` lines are added; no local declarations).

    If ``tests`` is empty or None, returns ``testbench`` unchanged (no rewrite).

    If ``fn_name`` is None, parses (fn, n_args) from the testbench's
    declaration (multi-arg-aware). If the declaration can't be parsed, raises
    ValueError — better to surface the mismatch than emit a malformed merged
    testbench. The caller can also override n_args explicitly (escape hatch for
    family-side calls that know the arity from another source).

    Negative-polarity entries (polarity='negative', iter-2 axis B) are SKIPPED
    here — those land in preference_pairs.jsonl per sp's storage-gate contract,
    not in dataset.json's testbench."""
    if not tests:
        return testbench

    if fn_name is None or n_args is None:
        sig = extract_fn_signature(testbench)
        if sig is None:
            raise ValueError(
                "admit_merge: could not extract entry function signature from "
                "testbench prelude (expected `int f_<N>(int <param>[, int "
                "<param>...]);` declaration). The family's testbench format is "
                "non-canonical; cannot safely merge axis-A tests."
            )
        parsed_fn, parsed_n = sig
        fn = fn_name or parsed_fn
        arity = n_args if n_args is not None else parsed_n
    else:
        fn = fn_name
        arity = n_args

    # Filter to positive-polarity only (axis-A scope; B's negatives use a
    # different storage path per sp's contract).
    positive = [t for t in tests if t.get("polarity", "positive") == "positive"]
    if not positive:
        return testbench

    new_asserts = [_format_assert(fn, t, expected_n_args=arity) for t in positive]

    # Inject the new asserts BEFORE the existing main's closing brace + return.
    # Locate the last `return 0;` line in the testbench; insert before it.
    # Conservative: if `return 0;` isn't present (e.g. family uses bare `return;`),
    # fall back to the last `}` brace.
    lines = testbench.split("\n")
    insert_idx = None
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if stripped == "return 0;":
            insert_idx = i
            break
    if insert_idx is None:
        # Fallback: insert before the last closing brace
        for i in range(len(lines) - 1, -1, -1):
            if lines[i].strip() == "}":
                insert_idx = i
                break
    if insert_idx is None:
        raise ValueError(
            "admit_merge: testbench has no `return 0;` or closing brace `}` — "
            "cannot find insertion point. Family's _pack() must produce a "
            "well-formed main() per the existing convention."
        )

    merged_lines = lines[:insert_idx] + new_asserts + lines[insert_idx:]
    return "\n".join(merged_lines)


def merged_assert_count(testbench_before: str, testbench_after: str) -> int:
    """Count the number of NEW assert lines the merge added. Useful for
    bucket_counters telemetry + post-hoc audit (verify the merge actually
    injected the expected number of asserts)."""
    def _count_asserts(tb: str) -> int:
        return sum(1 for line in tb.split("\n") if line.strip().startswith("assert("))
    return max(0, _count_asserts(testbench_after) - _count_asserts(testbench_before))
