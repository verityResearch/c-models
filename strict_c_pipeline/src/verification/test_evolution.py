"""Deterministic input-battery evolution for execution-conditioned test hardening.

Phase 1 of track evolvecoder_test_evolution_20260702 (EvolveCoder, arxiv 2603.12698):
a single-turn teacher testbench pins only the points its author thought of, so a
param-ignoring or domain-narrowed candidate can satisfy it. This module EVOLVES the
input battery across rounds, so later rounds probe progressively harder domain-boundary
inputs the original bench never exercised.

Design invariants (this file is the pure INPUT source; Phase 2 wires it to the F6 probe):
- **S9 no-drift:** every magnitude comes from `overflow_taxonomy` (the shared table the
  F6 gate + teacher rule-9 already single-source) or from literals parsed out of the
  sample's own testbench. NO forked/hard-coded overflow magnitudes live here.
- **Fully deterministic:** no wall-clock, no RNG, no network, no per-OS branch. The whole
  round sequence is reproducible from `(seed_inputs, signature, round_idx)` +
  the taxonomy version alone, so a candidate gets an identical verdict on every host
  (the BLOCKING platform-divergence policy).
- **Reject-only evolution:** rounds only ADD harder inputs; an earlier round's battery is
  always a subset of a later round's (monotone), so the loop can early-return on the first
  discriminating input (Phase 2) without losing coverage.
"""

import ast
import re
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.generation.overflow_taxonomy import (
    INT_MAX,
    INT_MIN,
    LONG_MAX,
    LONG_MIN,
    candidate_boundary_set,
    negative_edge_set,
)

# The "caller's responsibility" extreme edges: a function that overflows ONLY at a near-MAX
# input is NOT defective (per F6's magnitude rule -- e.g. `a + b` overflows only near INT_MAX,
# which F6 ADMITS). Probing these would false-reject legitimate additive code, so the evolved
# battery excludes them; only MODERATE-input overflow (a defect on normal-looking data) counts.
# Names imported from the taxonomy (S9) -- never spelled as literals here.
_EXTREME_EDGES = frozenset({
    INT_MAX,
    INT_MAX - 1,
    LONG_MAX,
    LONG_MAX - 1,
})

# Reuse the F6 signature-parse + probe so arity/type reading AND the UBSan-trap verdict
# cannot drift from the gate's (same cross-platform `runtime error:` signal, same
# suppression-proof log_path capture, same SIGABRT handling).
from src.verification.forced_edge_audit import (
    _MAX_DIVISION_PAIR_CASES,
    _PROBE_MANY_BATCH_SIZE,
    _PROBE_MANY_DEADLINE_SECONDS,
    _SIMPLE_INTEGER_CAST_RE,
    _consume,
    _division_edge_tuples,
    _division_priority_pairs,
    _division_value_profiles,
    _exact_boundary_literal,
    _find_function_definition,
    _has_signed_division_surface,
    _is_signed_division_overflow_ubsan,
    _is_long_scalar,
    _is_scalar_int,
    _left_operand_fragment,
    _parse_sig,
    _probe_many,
    _process_topology_surface,
    _render_division_input,
    _resolve_division_param_types,
    _right_operand_fragment,
    _signed_division_profile,
    _signed_negation_overflow_key,
)


Battery = List[Tuple[int, ...]]

_MAX_EVOLUTION_SEED_LITERALS = 256
_MAX_EVOLUTION_INPUTS_PER_ROUND = 512
_MAX_EVOLUTION_ROUNDS = 4

_FIXED_WIDTH_INTEGER_TYPE = re.compile(
    r"\b(?:u?int(?:32|64)_t|intmax_t|uintmax_t|intptr_t|uintptr_t|"
    r"ptrdiff_t|ssize_t)\b"
)
_NARROW_INTEGER_TYPE = re.compile(
    r"\b(?:char|short|_Bool|u?int(?:8|16)_t|"
    r"u?int_(?:least|fast)\d+_t)\b"
)
_NONINTEGER_SCALAR_TYPE = re.compile(
    r"\b(?:float|double|_Complex|_Imaginary)\b"
)
_UNSUPPORTED_GENERIC_SIGNATURE = "unsupported_generic_signature"
_UNRESOLVED_TARGET_SIGNATURE = "unresolved_target_signature"
_WIDE_INTEGER_TYPE = re.compile(
    r"\b(?:u?int64_t|intmax_t|uintmax_t|intptr_t|uintptr_t|"
    r"ptrdiff_t|size_t|ssize_t)\b"
)
_SIGNED_MINIMUM_NAMES = {
    "INT_MIN": INT_MIN,
    "INT32_MIN": INT_MIN,
    "INT_LEAST32_MIN": INT_MIN,
    "LONG_MIN": LONG_MIN,
    "LLONG_MIN": LONG_MIN,
    "INT64_MIN": LONG_MIN,
    "INT_LEAST64_MIN": LONG_MIN,
    "INT_FAST32_MIN": LONG_MIN,
    "INT_FAST64_MIN": LONG_MIN,
    "INTMAX_MIN": LONG_MIN,
    "INTPTR_MIN": LONG_MIN,
    "PTRDIFF_MIN": LONG_MIN,
}


def inapplicable_marker(reason: str) -> Dict[str, Any]:
    """Return the canonical zero-probe fail-open marker for an unsupported row."""
    if reason not in {
        _UNSUPPORTED_GENERIC_SIGNATURE,
        _UNRESOLVED_TARGET_SIGNATURE,
    }:
        raise ValueError(f"unsupported test-evolution skip reason: {reason}")
    return {
        "applicable": False,
        "applicability_mode": None,
        "skip_reason": reason,
        "evidence_kind": None,
        "discriminated": False,
        "evolved_input": None,
        "ub_kind": None,
        "rounds_run": 0,
        "coverage_complete": False,
        "probe_telemetry": {
            "clear": 0,
            "findings": 0,
            "inconclusive": 0,
            "requested": 0,
            "unassessed": 0,
        },
    }


def is_conclusive_discrimination(marker: Any) -> bool:
    """Validate verdict-bearing evidence before the live gate may reject.

    Test evolution is additive and fail-open on its own faults.  A malformed or
    contradictory helper result is therefore diagnostic metadata, never enough
    to overturn an oracle admit.  Corpus audits revalidate the richer coverage
    accounting independently; this predicate is the live minimum proof.
    """
    if not isinstance(marker, dict):
        return False
    if (
        marker.get("applicable") is not True
        or marker.get("skip_reason") is not None
        or marker.get("discriminated") is not True
        or marker.get("coverage_complete") is not True
    ):
        return False
    evolved_input = marker.get("evolved_input")
    if (
        not isinstance(evolved_input, (list, tuple))
        or not evolved_input
        or any(
            isinstance(value, bool) or not isinstance(value, int)
            for value in evolved_input
        )
    ):
        return False
    ub_kind = marker.get("ub_kind")
    if not isinstance(ub_kind, str) or not ub_kind.strip():
        return False
    mode = marker.get("applicability_mode")
    evidence_kind = marker.get("evidence_kind")
    if evidence_kind == "generic_ubsan":
        if mode != "generic_numeric":
            return False
    elif evidence_kind == "signed_division_overflow":
        if mode not in {"generic_numeric", "signed_division_only"}:
            return False
        if not _is_signed_division_overflow_ubsan(ub_kind):
            return False
    elif evidence_kind == "signed_negation_overflow":
        if mode not in {"generic_numeric", "signed_division_only"}:
            return False
        if _signed_negation_overflow_key(ub_kind) is None:
            return False
    else:
        return False
    telemetry = marker.get("probe_telemetry")
    if not isinstance(telemetry, dict):
        return False
    counts = []
    for key in ("requested", "clear", "findings", "inconclusive", "unassessed"):
        value = telemetry.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            return False
        counts.append(value)
    requested, _clear, findings, _inconclusive, _unassessed = counts
    if requested < 1 or sum(counts[1:]) != requested or findings < 1:
        return False
    coverage_gaps = telemetry.get("coverage_gaps", 0)
    if (
        isinstance(coverage_gaps, bool)
        or not isinstance(coverage_gaps, int)
        or coverage_gaps != 0
    ):
        return False
    rounds_run = marker.get("rounds_run")
    if isinstance(rounds_run, bool) or not isinstance(rounds_run, int):
        return False
    if mode == "signed_division_only" and rounds_run != 0:
        return False
    if mode == "generic_numeric" and rounds_run < 1:
        return False
    return telemetry.get("stopped_conclusively") is True


def _supports_generic_numeric_evolution(param_types: Sequence[str]) -> bool:
    """Return whether bare integer literals are type-correct for every argument.

    The generic battery renders each argument as an integer literal.  It therefore
    cannot safely exercise pointers, arrays, function declarators, floating types,
    or aggregates.  Target-visible scalar typedefs are resolved by the caller before
    this check; fixed-width integer typedefs supplied by system headers are recognized
    here because they are not visible to that source-local resolver.
    """
    if not param_types:
        return False
    for param_type in param_types:
        text = (param_type or "").strip()
        if not text or "*" in text or "[" in text or "(" in text or ")" in text:
            return False
        if (
            _NARROW_INTEGER_TYPE.search(text)
            or _NONINTEGER_SCALAR_TYPE.search(text)
        ):
            return False
        if not (_is_scalar_int(text) or _FIXED_WIDTH_INTEGER_TYPE.search(text)):
            return False
    return True


def _is_wide_integer_scalar(param_type: str) -> bool:
    text = (param_type or "").strip()
    return bool(_is_long_scalar(text) or _WIDE_INTEGER_TYPE.search(text))


def _resolved_type_requirements(
    param_types: Sequence[str],
) -> set[Tuple[int, ...]]:
    """Required wide rows whose absence makes coverage explicitly incomplete."""
    if not param_types or not all(_is_wide_integer_scalar(t) for t in param_types):
        return set()
    arity = len(param_types)
    values = {
        value for value in candidate_boundary_set()
        if INT_MAX < value <= LONG_MAX and value not in _EXTREME_EDGES
    }
    return set(_tuples_for_arity(sorted(values), arity))


def _evolution_division_type(param_type: str) -> str:
    """Apply the calibrated GCC plain-``char`` signedness for division rows.

    The authoritative strict-C oracle is GCC with its default signed plain
    ``char``.  F6's portable classifier intentionally leaves plain ``char``
    undecided, but this Linux-calibrated evolution lane must still reach -1
    when plain ``char`` is the denominator.  Keep every other type on the
    shared classifier unchanged.
    """
    text = param_type or ""
    tokens = {token.casefold() for token in re.findall(r"[A-Za-z_]\w*", text)}
    if (
        "char" in tokens
        and not tokens.intersection({"signed", "unsigned"})
        and "*" not in text
        and "[" not in text
    ):
        return re.sub(r"\bchar\b", "signed char", text, count=1)
    return text


def _evolution_division_profile(param_type: str):
    return _signed_division_profile(_evolution_division_type(param_type))


def _evolution_division_edge_tuples(
    param_types, priorities=(), *, include_constant_fallback=False,
    include_role_metadata=False,
):
    return _division_edge_tuples(
        [_evolution_division_type(param_type) for param_type in param_types],
        priorities,
        include_constant_fallback=include_constant_fallback,
        include_role_metadata=include_role_metadata,
    )


def _division_rows_for_signature(signature: str, code: str = ""):
    """Return typed ordered-pair rows with their boundary keys."""
    fn = _fn_name(signature)
    parsed = _parse_sig((signature or "") + " { }", fn)
    if not parsed:
        return []
    _ret, params = parsed
    return sorted(
        _evolution_division_edge_tuples(
            _resolve_division_param_types(code, params, fn) if code else [
                param_type for param_type, _name in params
            ],
            _division_priority_pairs(code, params, fn) if code else (),
            include_constant_fallback=bool(
                code and _has_signed_division_surface(code)
            ),
        ),
        key=lambda row: (row[1], row[0]),
    )


def _division_inputs_for_signature(signature: str) -> Battery:
    """Return typed ordered-pair inputs without their internal boundary keys."""
    return sorted({values for values, _key in _division_rows_for_signature(signature)})


def _seed_atoms(seed_inputs: Iterable[Sequence[int]]) -> List[int]:
    """The scalar literals carried in from the sample's own testbench (already parsed by
    the caller into arg tuples). These anchor the evolution to what the bench actually
    exercised, so an evolved battery is a superset of the author's intent."""
    atoms = set()
    for tup in seed_inputs or ():
        for value in tup:
            if isinstance(value, int) and not isinstance(value, bool):
                atoms.add(value)
    return sorted(atoms)


def _allows_long(signature: str) -> bool:
    """True only when every parameter can represent the long-range battery.

    Inputs are emitted as diagonal tuples, so one long parameter cannot authorize a long-range value for a
    neighboring int parameter. The return type is irrelevant to argument representability.
    """
    parsed = _parse_sig((signature or "") + " { }", _fn_name(signature))
    if not parsed:
        return False
    _ret, params = parsed
    return bool(params and all(_is_wide_integer_scalar(t) for t, _ in params))


def _base_atoms(
    seed_inputs: Iterable[Sequence[int]],
    arity: int,
    allows_long: bool,
) -> List[int]:
    """Round-0 scalar pool, arity-aware to mirror F6's magnitude discipline (so the loop
    rejects only MODERATE-input defects, never caller's-responsibility extreme-input overflow):

    - The taxonomy's forced-edge boundary superset MINUS the extreme edges (INT_MAX/INT_MAX-1)
      -- overflow only at a near-MAX input is admitted by F6, so probing it would false-reject
      legitimate additive code.
    - Signed minima never enter this generic atom lineage. They are executed once
      in a separate evidence-filtered unary probe, so perturbation cannot turn a
      caller-responsibility subtraction into generic evidence.
    - The bench's own seed literals (always -- what the author actually tested).

    All magnitudes are taxonomy-sourced or bench-parsed; none are written here (S9)."""
    atoms = set(candidate_boundary_set()) - _EXTREME_EDGES
    atoms.update(_seed_atoms(seed_inputs))
    domain_min, domain_max = (
        (LONG_MIN, LONG_MAX) if allows_long else (INT_MIN, INT_MAX)
    )
    excluded_edges = set(_EXTREME_EDGES)
    excluded_edges.update(negative_edge_set())
    # Testbench literals obey the same caller-responsibility magnitude rule as
    # taxonomy atoms.  Otherwise an expected result or an already-tested
    # near-MAX call can reintroduce exactly the additive false positive that F6
    # deliberately excludes.
    atoms = {
        value for value in atoms
        if domain_min <= value <= domain_max and value not in excluded_edges
    }
    if not allows_long:
        # F6 feeds the long-range boundaries (√LONG_MAX class) ONLY to a 64-bit `long`
        # signature; a value > INT_MAX passed to an `int` param wraps on conversion and
        # over-fires. Clamp to the int domain for a non-long signature (INT_MIN kept -- it is
        # the arity-1 negate/abs edge added above).
        atoms = {a for a in atoms if INT_MIN <= a <= INT_MAX}
    return sorted(atoms)


def _perturb(atoms: Iterable[int]) -> List[int]:
    """One evolution layer: the fixed, ordered, RNG-free transform set. For each atom add
    its off-by-one neighbours (a-1, a+1) and its sign flip (-a). Applied cumulatively per
    round; deterministic (sorted set), so re-running reproduces the battery byte-for-byte."""
    out = set(atoms)
    for a in list(atoms):
        out.update((a - 1, a + 1, -a))
    return sorted(out)


def _arity(signature: str) -> int:
    """Number of scalar args the signature takes (via the F6 parser). Falls back to 1 for an
    unparseable/degenerate signature so a single-scalar battery is still produced."""
    # _parse_sig matches a function DEFINITION (`... fn(...) {`), so append a synthetic
    # empty body to a bare prototype/signature before handing it to the gate's parser.
    parsed = _parse_sig((signature or "") + " { }", _fn_name(signature))
    if not parsed:
        return 1
    _ret, params = parsed
    return max(1, len(params))


def _fn_name(signature: str) -> str:
    """Best-effort function name for _parse_sig: the identifier just before the '('."""
    m = re.search(r"([A-Za-z_]\w*)\s*\(", signature or "")
    return m.group(1) if m else ""


def _tuples_for_arity(atoms: Sequence[int], arity: int) -> Battery:
    """Lift scalar atoms into arity-tuples. Arity 1 -> one atom per input. Arity >= 2 -> the
    DIAGONAL (a,a,...): a product/accumulation of equal moderate args overflows at a taxonomy
    boundary while a sum never does, matching F6's balanced-moderate multi-arg convention.
    Deterministic order (sorted)."""
    if arity <= 1:
        return sorted((a,) for a in atoms)
    return sorted(tuple([a] * arity) for a in atoms)


def evolve_inputs(
    seed_inputs: Iterable[Sequence[int]],
    signature: str,
    round_idx: int,
    *,
    resolved_param_types: Optional[Sequence[str]] = None,
) -> Battery:
    """Return the evolved input battery for `round_idx` (0-based).

    round 0 = the taxonomy+seed base pool; each subsequent round applies one more
    `_perturb` layer (off-by-one + sign-flip), so the battery is monotone in `round_idx`.
    Output is a sorted, deduped list of arity-tuples (arity from `signature`).
    """
    rounds = max(0, int(round_idx))
    param_types = list(resolved_param_types or ())
    if not param_types:
        parsed = _parse_sig((signature or "") + " { }", _fn_name(signature))
        if parsed:
            _ret, params = parsed
            param_types = [param_type for param_type, _name in params]
    arity = max(1, len(param_types)) if param_types else _arity(signature)
    allows_long = bool(
        param_types and all(_is_wide_integer_scalar(t) for t in param_types)
    )
    atoms = _base_atoms(
        seed_inputs,
        arity,
        allows_long,
    )
    domain_min, domain_max = (LONG_MIN, LONG_MAX) if allows_long else (INT_MIN, INT_MAX)
    excluded_edges = set(_EXTREME_EDGES) | set(negative_edge_set())
    for _ in range(rounds):
        # Perturbing a signed minimum produces two values outside that parameter's domain. Do not feed an
        # implementation-defined conversion to the oracle and mistake its downstream behavior for a defect.
        atoms = [
            a for a in _perturb(atoms)
            if domain_min <= a <= domain_max
            and a not in excluded_edges
        ]
    battery = set(_tuples_for_arity(atoms, arity))
    if param_types:
        battery.update(
            values for values, _key in _evolution_division_edge_tuples(param_types)
        )
    else:
        battery.update(_division_inputs_for_signature(signature))
    return sorted(battery)


def _input_literal(value: int) -> str:
    """Render taxonomy boundaries with the same exact signed-minimum spelling as F6."""
    return _exact_boundary_literal(value)


def _blank_c_noncode(source: str) -> str:
    """Length-preserving blank view of comments and string/character literals."""
    chars = list(source or "")
    index = 0
    state = "code"
    quote = ""
    while index < len(chars):
        char = chars[index]
        following = chars[index + 1] if index + 1 < len(chars) else ""
        if state == "code":
            if char == "/" and following == "/":
                chars[index] = chars[index + 1] = " "
                index += 2
                state = "line_comment"
                continue
            if char == "/" and following == "*":
                chars[index] = chars[index + 1] = " "
                index += 2
                state = "block_comment"
                continue
            if char in "\"'":
                quote = char
                chars[index] = " "
                index += 1
                state = "literal"
                continue
        elif state == "line_comment":
            if char in "\r\n":
                state = "code"
            else:
                chars[index] = " "
        elif state == "block_comment":
            if char == "*" and following == "/":
                chars[index] = chars[index + 1] = " "
                index += 2
                state = "code"
                continue
            if char not in "\r\n":
                chars[index] = " "
        else:
            if char == "\\" and following:
                if char not in "\r\n":
                    chars[index] = " "
                if following not in "\r\n":
                    chars[index + 1] = " "
                index += 2
                continue
            if char == quote:
                state = "code"
            if char not in "\r\n":
                chars[index] = " "
        index += 1
    return "".join(chars)


def _split_call_arguments(arguments: str) -> List[str]:
    parts = []
    start = 0
    parens = brackets = braces = 0
    for index, char in enumerate(arguments or ""):
        if char == "(":
            parens += 1
        elif char == ")":
            parens = max(0, parens - 1)
        elif char == "[":
            brackets += 1
        elif char == "]":
            brackets = max(0, brackets - 1)
        elif char == "{":
            braces += 1
        elif char == "}":
            braces = max(0, braces - 1)
        elif char == "," and not (parens or brackets or braces):
            parts.append(arguments[start:index])
            start = index + 1
    parts.append(arguments[start:])
    return parts


def _strip_balanced_outer_parens(expression: str) -> str:
    source = (expression or "").strip()
    while source.startswith("(") and source.endswith(")"):
        depth = 0
        closes_at_end = False
        for index, char in enumerate(source):
            depth += (char == "(") - (char == ")")
            if depth == 0:
                closes_at_end = index == len(source) - 1
                break
        if not closes_at_end:
            break
        source = source[1:-1].strip()
    return source


_DIRECT_INTEGER_LITERAL_RE = re.compile(
    r"([+-]?)\s*(0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)"
    r"(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?)?"
)


def _direct_integer_literal(expression: str) -> Optional[int]:
    source = _strip_balanced_outer_parens(expression)
    while True:
        without_cast = _SIMPLE_INTEGER_CAST_RE.sub("", source, count=1).strip()
        if without_cast == source:
            break
        source = _strip_balanced_outer_parens(without_cast)
    match = _DIRECT_INTEGER_LITERAL_RE.fullmatch(source)
    if match is None:
        return None
    sign, literal = match.groups()
    try:
        value = int(literal, 0)
    except ValueError:
        return None
    return -value if sign == "-" else value


def _bench_seed_inputs(
    testbench: str,
    fn: str,
    limit: Optional[int] = None,
) -> List[Tuple[int, ...]]:
    """Return literals used as direct arguments in calls to the target only.

    Expected results, unrelated comparisons, comments, strings, and calls to
    helpers are not target inputs.  Treating their decimal text as inputs can
    manufacture near-MAX additive UB that the magnitude policy excludes.
    """
    source = testbench or ""
    blanked = _blank_c_noncode(source)
    inputs: List[Tuple[int, ...]] = []
    call_start = re.compile(r"\b" + re.escape(fn) + r"\s*\(")
    for call in call_start.finditer(blanked):
        open_paren = blanked.find("(", call.start(), call.end())
        depth = 1
        index = open_paren + 1
        while index < len(blanked) and depth:
            depth += (blanked[index] == "(") - (blanked[index] == ")")
            index += 1
        if depth:
            continue
        for argument in _split_call_arguments(
            source[open_paren + 1:index - 1]
        ):
            value = _direct_integer_literal(argument)
            if value is None:
                continue
            inputs.append((value,))
            if limit is not None and len(inputs) >= limit:
                return inputs
    return inputs


def _normalized_signature_type(param_type: str) -> str:
    source = re.sub(
        r"\b(?:extern|static|inline|_Noreturn|register|auto)\b",
        " ",
        param_type or "",
    )
    source = re.sub(r"\s+", " ", source).strip()
    return source


def _target_definition_candidates(code: str, fn: str):
    """Return every raw target definition with absolute balanced spans."""
    candidates = []
    offset = 0
    while offset < len(code or ""):
        located = _find_function_definition((code or "")[offset:], fn)
        if located is None:
            break
        start = offset + located["match"].start()
        body_close = offset + located["body_close"]
        snippet = (code or "")[start:body_close + 1]
        parsed = _parse_sig(snippet, fn)
        candidates.append((start, body_close + 1, parsed))
        next_offset = body_close + 1
        if next_offset <= offset:
            break
        offset = next_offset
    return candidates


def _authoritative_target_source(
    code: str,
    fn: str,
    authoritative_ret: str,
    authoritative_params: Sequence[Tuple[str, Optional[str]]],
) -> Tuple[str, bool]:
    """Retain only raw definition matching compiler-supplied parameter types.

    Raw source still contains inactive conditional groups.  When one raw target
    definition uniquely matches the compiler's interface, blank all other target
    bodies before typedef/body/division analysis.  Ambiguity stays conservative:
    no raw target body is trusted.
    """
    candidates = _target_definition_candidates(code or "", fn)
    if not candidates:
        return code or "", False
    authoritative = [
        _normalized_signature_type(param_type)
        for param_type, _name in authoritative_params
    ]
    authoritative_return = _normalized_signature_type(authoritative_ret)
    matches = []
    for candidate in candidates:
        parsed = candidate[2]
        if parsed is None:
            continue
        candidate_ret, params = parsed
        candidate_types = [
            _normalized_signature_type(param_type)
            for param_type, _name in params
        ]
        if (
            _normalized_signature_type(candidate_ret) == authoritative_return
            and candidate_types == authoritative
        ):
            matches.append(candidate)
    if len(matches) == 1:
        selected = matches[0]
    elif len(candidates) == 1:
        # Compiler may canonicalize an array declarator or source-visible alias.
        selected = candidates[0]
    else:
        selected = None
    output = list(code or "")
    for start, end, _parsed in candidates:
        if selected is not None and (start, end) == selected[:2]:
            continue
        for index in range(start, end):
            if output[index] not in "\r\n":
                output[index] = " "
    return "".join(output), selected is not None


def _has_preprocessor_directive(source: str) -> bool:
    """Whether raw semantic inspection would need to model preprocessing."""
    blanked = _blank_c_noncode(source or "")
    return bool(re.search(r"(?m)^[ \t]*(?:#|%:|\?\?=)", blanked))


def _derive_compiler_active_code(code: str, verifier: Any) -> Optional[str]:
    """Reuse engine preprocessing without changing the executable probe payload."""
    try:
        from src.verification.engine import _compiler_preprocessed_code
        if not callable(getattr(verifier, "_verdict_toolchain", None)):
            return None
        if not callable(getattr(verifier, "_gcc_run", None)):
            return None
        active = _compiler_preprocessed_code(code or "", verifier)
    except Exception:
        return None
    return active if isinstance(active, str) and active.strip() else None


def _target_ret_name_and_signature(
        code: str, signature: Optional[str]) -> Optional[Tuple[str, str, str]]:
    """Resolve return type, function name, and a complete effective signature."""
    fn = _fn_name(signature or "")
    if not fn:
        m = re.search(r"\b([A-Za-z_]\w*)\s*\([^;{]*\)\s*\{", code or "")
        fn = m.group(1) if m else ""
    if not fn:
        return None
    # Gate-supplied signatures come from GCC's active translation-unit view.
    # Parse that authority before raw source, which can still contain inactive
    # conditional definitions with a different interface.
    parsed = _parse_sig((signature or "") + " { }", fn)
    if parsed is None:
        parsed = _parse_sig(code or "", fn)
    if not parsed:
        return None
    ret, params = parsed
    if signature and "(" in signature:
        effective_signature = signature
    else:
        rendered_params = ", ".join(
            f"{param_type} {name}" for param_type, name in params
        ) or "void"
        effective_signature = f"{ret} {fn}({rendered_params})"
    return ret, fn, effective_signature


def _strip_operand_edges(fragment: str) -> str:
    source = re.sub(r"^\s*return\b", "", fragment or "").strip()
    while source.startswith("("):
        source = source[1:].strip()
    while source.endswith(")"):
        source = source[:-1].strip()
    return source


def _exact_constant_value(fragment: str) -> Optional[int]:
    """Evaluate a deliberately small C integer-constant expression."""
    source = _strip_operand_edges(fragment)
    for name, value in sorted(
        _SIGNED_MINIMUM_NAMES.items(), key=lambda item: len(item[0]), reverse=True
    ):
        source = re.sub(r"\b" + re.escape(name) + r"\b", str(value), source)
    source = re.sub(
        r"(?<=\d)(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?)\b",
        "",
        source,
    )
    if not source or not re.fullmatch(r"[\dA-Fa-fxX()\s+\-~]+", source):
        return None
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError):
        return None

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return node.value
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.Invert):
                return ~value
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
        raise ValueError

    try:
        return evaluate(tree)
    except (ArithmeticError, ValueError, OverflowError):
        return None


def _direct_param_index(fragment: str, name_to_index: Dict[str, int]) -> Optional[int]:
    source = _strip_operand_edges(_SIMPLE_INTEGER_CAST_RE.sub("", fragment or ""))
    match = re.fullmatch(r"([A-Za-z_]\w*)", source)
    return name_to_index.get(match.group(1)) if match else None


def _division_roles_for_operands(
    left: str,
    right: str,
    name_to_index: Dict[str, int],
    *,
    key_hint=None,
):
    roles = []
    left_value = _exact_constant_value(left)
    right_value = _exact_constant_value(right)
    left_param = _direct_param_index(left, name_to_index)
    right_param = _direct_param_index(right, name_to_index)
    boundary_key = (
        ("int", "div") if left_value == INT_MIN
        else ("long", "div") if left_value == LONG_MIN
        else None
    )

    def add(role):
        if role not in roles:
            roles.append(role)

    if boundary_key is not None and right_value == -1:
        add((None, None, boundary_key))
    if left_param is not None and right_param is not None:
        add((left_param, right_param, key_hint))
    if boundary_key is not None and right_param is not None:
        add((None, right_param, boundary_key))
    if left_param is not None and right_value == -1:
        add((left_param, None, key_hint))
    return roles


def _target_body_source(code: str, fn: str) -> Optional[str]:
    """Return only selected target's non-code-blanked body."""
    located = _find_function_definition(code or "", fn)
    if located is None:
        return None
    return located["blanked"][
        located["body_open"] + 1:located["body_close"]
    ]


def _operand_is_explicitly_unsigned(fragment: str) -> bool:
    source = fragment or ""
    if re.search(
        r"\(\s*(?:const\s+|volatile\s+|restrict\s+)*"
        r"(?:unsigned\b|uint(?:8|16|32|64|max|ptr)_t\b)",
        source,
    ):
        return True
    return bool(re.search(
        r"(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)"
        r"[uU](?:ll|LL|l|L)?\b",
        source,
    ))


def _signed_int_cast_recovers_minus_one(
    fragment: str, param_type: str
) -> bool:
    """Whether GCC maps a passed ``-1`` back to signed int ``-1`` here.

    A declared unsigned denominator is not automatically irrelevant: in the
    calibrated GCC lane, ``(int)unsigned_value`` observes ``-1`` when the
    caller supplies ``-1`` to an unsigned type at least as wide as ``int``.
    Narrow unsigned types are excluded because their maxima promote to a
    positive int value instead.
    """
    cast = _SIMPLE_INTEGER_CAST_RE.search(fragment or "")
    if cast is None:
        return False
    prefix = (fragment or "")[:cast.start()]
    if re.sub(r"[\s()]", "", prefix):
        return False
    cast_tokens = {
        token.casefold()
        for token in re.findall(r"[A-Za-z_]\w*", cast.group(0))
        if token.casefold() not in {"const", "volatile", "restrict"}
    }
    if not cast_tokens or not cast_tokens <= {"signed", "int"}:
        return False
    tokens = {
        token.casefold()
        for token in re.findall(r"[A-Za-z_]\w*", param_type or "")
    }
    if "unsigned" in tokens:
        return not bool(tokens.intersection({"char", "short"}))
    return bool(tokens.intersection({
        "uint32_t", "uint64_t", "uint_least32_t", "uint_least64_t",
        "uint_fast32_t", "uint_fast64_t", "uintmax_t", "uintptr_t",
        "size_t",
    }))


def _immediate_left_param_index(
    fragment: str, name_to_index: Dict[str, int]
) -> Optional[int]:
    """Recover a direct left operand without treating grouped math as direct."""
    source = (fragment or "").rstrip()
    match = re.search(r"([A-Za-z_]\w*)\s*$", source)
    if match is not None:
        prefix = source[:match.start()].rstrip()
        if not prefix.endswith((".", "->")):
            return name_to_index.get(match.group(1))
        return None
    if not source.endswith(")"):
        return None
    depth = 0
    opening = None
    for index in range(len(source) - 1, -1, -1):
        if source[index] == ")":
            depth += 1
        elif source[index] == "(":
            depth -= 1
            if depth == 0:
                opening = index
                break
    if opening is None:
        return None
    direct = _direct_param_index(source[opening:], name_to_index)
    prefix = source[:opening].rstrip()
    if direct is None or (prefix and (prefix[-1].isalnum() or prefix[-1] in "_])")):
        return None
    return direct


def _exact_division_roles(code, params, fn):
    """Return roles plus metadata for every target division expression."""
    located = _find_function_definition(code or "", fn)
    if located is None:
        return [], []
    scan = located["blanked"][
        located["body_open"] + 1:located["body_close"]
    ]
    names = {
        name: index for index, (_param_type, name) in enumerate(params) if name
    }
    roles = []

    def add(role):
        if role not in roles:
            roles.append(role)

    expressions = []
    for token in re.finditer(r"(?<![/*])(?:/|%)(?:=)?", scan):
        # Share F6's balanced immediate-operand parser.  Delimiter slicing
        # turns nested ``((x % 63) + 63) % 63`` denominators into fragments
        # such as ``63) + 63) % 63`` and falsely leaves safe constant
        # remainders unresolved.
        left = _left_operand_fragment(scan, token.start())
        right = _right_operand_fragment(scan, token.end())
        local_roles = _division_roles_for_operands(
            left, right, names
        )
        immediate_left = _immediate_left_param_index(
            scan[:token.start()], names
        )
        direct_right = _direct_param_index(right, names)
        if immediate_left is not None and direct_right is not None:
            role = (immediate_left, direct_right, None)
            if role not in local_roles:
                local_roles.append(role)
        left_indexes = set()
        right_indexes = set()
        if immediate_left is not None:
            left_indexes.add(immediate_left)
        if direct_right is not None:
            right_indexes.add(direct_right)
        expressions.append({
            "roles": local_roles,
            "left": left,
            "right": right,
            "left_indexes": left_indexes,
            "right_indexes": right_indexes,
        })
        for role in local_roles:
            add(role)

    helper_start = re.compile(r"\b(div|ldiv|lldiv|imaxdiv)\s*\(")
    for helper in helper_start.finditer(scan):
        open_paren = scan.find("(", helper.start(), helper.end())
        depth = 1
        index = open_paren + 1
        while index < len(scan) and depth:
            depth += (scan[index] == "(") - (scan[index] == ")")
            index += 1
        arguments = (
            _split_call_arguments(scan[open_paren + 1:index - 1])
            if depth == 0 else []
        )
        key_hint = (
            ("int", "div") if helper.group(1) == "div"
            else ("long", "div")
        )
        local_roles = (
            _division_roles_for_operands(
                arguments[0], arguments[1], names, key_hint=key_hint
            )
            if len(arguments) == 2 else []
        )
        left = arguments[0] if len(arguments) == 2 else ""
        right = arguments[1] if len(arguments) == 2 else ""
        left_index = _direct_param_index(left, names)
        right_index = _direct_param_index(right, names)
        expressions.append({
            "roles": local_roles,
            "left": left,
            "right": right,
            "left_indexes": ({left_index} if left_index is not None else set()),
            "right_indexes": ({right_index} if right_index is not None else set()),
        })
        for role in local_roles:
            add(role)
    return roles, expressions


def _sound_division_roles(code, params, resolved_param_types, fn, priorities):
    """Return sound roles plus relevant/unresolved signed-MIN expressions."""
    exact_roles, expressions = _exact_division_roles(code, params, fn)
    candidates = list(exact_roles)
    for role in priorities:
        if not isinstance(role, (tuple, list)) or len(role) < 3:
            continue
        # The shared F6 analyzer maps source-reachable helper operands back to
        # the selected target. A direct helper role has no explicit witness or
        # key hint, but it is still source-observed rather than a generic guess.
        if role not in candidates:
            candidates.append(role)

    profiles = [
        _evolution_division_profile(param_type)
        for param_type in resolved_param_types
    ]
    signed_cast_denominators = {
        index
        for expression in expressions
        for index in expression["right_indexes"]
        if _signed_int_cast_recovers_minus_one(
            expression["right"], resolved_param_types[index]
        )
    }
    for index in signed_cast_denominators:
        minima, _can_denominator = profiles[index]
        profiles[index] = (minima, True)
    sound = []

    def role_is_sound(role):
        numerator_index, denominator_index, key_hint = role[:3]
        numerator_input = role[3] if len(role) >= 4 else None
        denominator_input = role[4] if len(role) >= 5 else None
        normalized_role = (numerator_index, denominator_index, key_hint)
        if numerator_index is None and denominator_index is None:
            role_ok = normalized_role in exact_roles
        else:
            role_ok = True
            if numerator_index is None:
                role_ok = key_hint is not None
            else:
                minima, _can_denominator = profiles[numerator_index]
                role_ok = bool(minima or numerator_input is not None) and (
                    key_hint is None
                    or numerator_input is not None
                    or any(key == key_hint for key, _minimum in minima)
                )
            if role_ok and denominator_index is None:
                role_ok = (
                    key_hint is not None
                    or any(
                        exact_role[:2] == (numerator_index, None)
                        for exact_role in exact_roles
                    )
                )
            elif role_ok:
                _minima, can_denominator = profiles[denominator_index]
                role_ok = can_denominator or denominator_input is not None
        return role_ok

    for role in candidates:
        if role_is_sound(role) and role not in sound:
            sound.append(role)
    def irrelevant_to_signed_min(expression):
        left = expression["left"]
        right = expression["right"]
        left_value = _exact_constant_value(left)
        right_value = _exact_constant_value(right)
        if right_value is not None:
            if right_value != -1 or _operand_is_explicitly_unsigned(right):
                return True
        if left_value is not None:
            if left_value not in {INT_MIN, LONG_MIN}:
                return True
            if _operand_is_explicitly_unsigned(left):
                return True
        left_indexes = expression["left_indexes"]
        if left_indexes and all(not profiles[index][0] for index in left_indexes):
            return True
        right_indexes = expression["right_indexes"]
        if right_indexes and all(
            not profiles[index][1] for index in right_indexes
        ):
            return True
        return False

    relevant = [
        expression for expression in expressions
        if not irrelevant_to_signed_min(expression)
    ]
    sound_roles = {tuple(role[:3]) for role in sound}
    unresolved = sum(
        not any(tuple(role[:3]) in sound_roles for role in expression["roles"])
        for expression in relevant
    )
    helper_expressions = max(
        0, int(getattr(priorities, "helper_expressions", 0))
    )
    helper_unresolved = max(
        0, int(getattr(priorities, "helper_unresolved", 0))
    )
    return (
        sound,
        unresolved + helper_unresolved,
        len(relevant) + helper_expressions,
        len(expressions) - len(relevant),
        signed_cast_denominators,
    )


def _unary_negative_rows(param_types: Sequence[str]) -> Battery:
    """Signed-minimum rows isolated from generic evolution and perturbation."""
    if len(param_types) != 1:
        return []
    minima, _can_denominator = _evolution_division_profile(param_types[0])
    return sorted({(minimum,) for _key, minimum in minima})


def evolve_and_discriminate(
    code: str,
    testbench: str,
    signature: Optional[str],
    *,
    rounds: int,
    verifier: Any,
    active_code: Optional[str] = None,
) -> Dict[str, Any]:
    """Evolve the input battery and probe `code` on each evolved input under UBSan, looking
    for a domain-boundary defect the sample's own testbench never exercised.

    Returns the verdict plus applicability and probe-coverage telemetry.
    ``coverage_complete`` is true only after a conclusive discrimination or when every
    requested clear row actually compiled, linked, and exited cleanly; compile/run
    failures remain fail-open but are visible to calibration tooling. Generic numeric
    rows apply only when every parameter can safely receive an integer literal. Mixed
    pointer/array/aggregate signatures may still use the type-correct signed-division
    fixture path; otherwise they return an explicit inapplicable marker without probing.
    ``active_code`` is an optional compiler-preprocessed semantic view; it never replaces
    ``code`` as the executable probe payload.
    Early-returns on the FIRST discriminating input (one fired boundary is sufficient,
    mirroring F6). Fails OPEN on any own-instrumentation fault: an unresolvable signature,
    or an evolved TU that will not compile / times out, yields ``discriminated=False``
    (never a false reject from the loop's own machinery) -- `_probe_many` already returns
    None for each row on compile-failure/timeout.
    """
    requested_rounds = max(0, int(rounds))
    effective_rounds = min(requested_rounds, _MAX_EVOLUTION_ROUNDS)
    probe_telemetry: Dict[str, Any] = {}
    pending_control_profile_gaps = 0
    pending_control_profiles_truncated = 0
    pending_unrendered_division_rows = 0
    pending_division_rows_truncated = 0
    if requested_rounds > effective_rounds:
        # The cap makes a fully-clear result incomplete because ``rounds_run``
        # cannot equal ``requested_rounds``.  Do not also record a probe gap:
        # an earlier conclusive finding makes unrun later rounds irrelevant and
        # must remain usable by the reject-only live gate.
        probe_telemetry["rounds_truncated"] = requested_rounds - effective_rounds

    def finish(
        discriminated,
        evolved_input,
        ub_kind,
        rounds_run,
        *,
        applicable=True,
        applicability_mode="generic_numeric",
        skip_reason=None,
        evidence_kind=None,
    ):
        if not discriminated and (
                pending_control_profile_gaps
                or pending_control_profiles_truncated
                or pending_unrendered_division_rows
                or pending_division_rows_truncated):
            pending_kinds = int(bool(pending_control_profile_gaps)) + int(
                bool(pending_control_profiles_truncated)
            ) + int(bool(pending_unrendered_division_rows)) + int(
                bool(pending_division_rows_truncated)
            )
            probe_telemetry["coverage_gaps"] = int(
                probe_telemetry.get("coverage_gaps", 0)
            ) + pending_kinds
            if pending_control_profile_gaps:
                probe_telemetry["unprofiled_division_controls"] = (
                    pending_control_profile_gaps
                )
            if pending_control_profiles_truncated:
                probe_telemetry["division_control_profiles_truncated"] = (
                    pending_control_profiles_truncated
                )
            if pending_unrendered_division_rows:
                probe_telemetry["unrendered_division_rows"] = (
                    pending_unrendered_division_rows
                )
            if pending_division_rows_truncated:
                probe_telemetry["division_rows_truncated"] = (
                    pending_division_rows_truncated
                )
        requested = int(probe_telemetry.get("requested", 0))
        inconclusive = int(probe_telemetry.get("inconclusive", 0))
        unassessed = int(probe_telemetry.get("unassessed", 0))
        conclusive = (
            int(probe_telemetry.get("clear", 0))
            + int(probe_telemetry.get("findings", 0))
        )
        round_coverage_complete = (
            rounds_run == requested_rounds
            if applicability_mode == "generic_numeric"
            else rounds_run == 0
        )
        coverage_complete = (
            bool(applicable)
            and int(probe_telemetry.get("coverage_gaps", 0)) == 0
            and (
                bool(discriminated) or bool(
                    requested_rounds > 0
                    and round_coverage_complete
                    and requested > 0
                    and inconclusive == 0
                    and unassessed == 0
                    and conclusive == requested
                )
            )
        )
        if not applicable:
            return inapplicable_marker(skip_reason)
        return {
            "applicable": bool(applicable),
            "applicability_mode": applicability_mode,
            "skip_reason": skip_reason,
            "evidence_kind": evidence_kind,
            "discriminated": bool(discriminated),
            "evolved_input": evolved_input,
            "ub_kind": ub_kind,
            "rounds_run": rounds_run,
            "coverage_complete": coverage_complete,
            "probe_telemetry": {
                key: probe_telemetry[key] for key in sorted(probe_telemetry)
            },
        }

    target = _target_ret_name_and_signature(code, signature)
    if target is None:
        return finish(
            False,
            None,
            None,
            0,
            applicable=False,
            applicability_mode=None,
            skip_reason=_UNRESOLVED_TARGET_SIGNATURE,
        )
    ret, fn, effective_signature = target
    if requested_rounds == 0:
        return finish(False, None, None, 0)
    # Compiler-derived signature is authoritative. Raw source can contain an
    # inactive same-name decoy with an incompatible interface.
    parsed = _parse_sig(effective_signature + " { }", fn)
    if parsed is None and signature is None:
        parsed = _parse_sig(code or "", fn)
    if not parsed:
        return finish(
            False,
            None,
            None,
            0,
            applicable=False,
            applicability_mode=None,
            skip_reason=_UNRESOLVED_TARGET_SIGNATURE,
        )
    _parsed_ret, params = parsed
    # ``code`` remains the exact candidate probed under UBSan. Semantic
    # inspection uses a compiler-active TU. Standalone callers with a real
    # verifier derive that view here; a derivation fault cannot fall back to raw
    # verdict-sensitive source. Raw inspection is allowed only for directive-free
    # trusted/unit fixtures that provide no compiler interface.
    if active_code is None:
        has_compiler = bool(
            callable(getattr(verifier, "_verdict_toolchain", None))
            and callable(getattr(verifier, "_gcc_run", None))
        )
        if has_compiler:
            active_code = _derive_compiler_active_code(code or "", verifier)
            if active_code is None:
                return finish(
                    False,
                    None,
                    None,
                    0,
                    applicable=False,
                    applicability_mode=None,
                    skip_reason=_UNRESOLVED_TARGET_SIGNATURE,
                )
        elif _has_preprocessor_directive(code or ""):
            return finish(
                False,
                None,
                None,
                0,
                applicable=False,
                applicability_mode=None,
                skip_reason=_UNRESOLVED_TARGET_SIGNATURE,
            )
    semantic_source = active_code if active_code is not None else code
    analysis_code, target_source_resolved = _authoritative_target_source(
        semantic_source or "", fn, _parsed_ret, params
    )
    if not target_source_resolved:
        return finish(
            False,
            None,
            None,
            0,
            applicable=False,
            applicability_mode=None,
            skip_reason=_UNRESOLVED_TARGET_SIGNATURE,
        )
    resolved_param_types = _resolve_division_param_types(
        analysis_code, params, fn
    )
    seed = _bench_seed_inputs(
        testbench,
        fn,
        _MAX_EVOLUTION_SEED_LITERALS + 1,
    )
    if len(seed) > _MAX_EVOLUTION_SEED_LITERALS:
        seed = seed[:_MAX_EVOLUTION_SEED_LITERALS]
        probe_telemetry["coverage_gaps"] = 1
        probe_telemetry["seed_literals_truncated"] = 1
    if signature and "(" in signature:
        supplied = _parse_sig(signature + " { }", fn)
        supplied_types = (
            _resolve_division_param_types(analysis_code, supplied[1], fn)
            if supplied is not None else []
        )
        def normalize_type(value):
            return re.sub(r"\s+", " ", value or "").strip()
        if (
            [normalize_type(value) for value in supplied_types]
            != [normalize_type(value) for value in resolved_param_types]
        ):
            probe_telemetry["coverage_gaps"] = int(
                probe_telemetry.get("coverage_gaps", 0)
            ) + 1
            probe_telemetry["signature_type_mismatch"] = 1
    generic_applicable = _supports_generic_numeric_evolution(
        resolved_param_types
    )
    priorities = _division_priority_pairs(analysis_code, params, fn)
    raw_division_surface = bool(
        getattr(priorities, "raw_reachable_expressions", 0)
    )
    process_topology = _process_topology_surface(analysis_code)
    if process_topology is not None:
        if not generic_applicable and not raw_division_surface:
            return finish(
                False,
                None,
                None,
                0,
                applicable=False,
                applicability_mode=None,
                skip_reason=_UNSUPPORTED_GENERIC_SIGNATURE,
            )
        probe_telemetry["coverage_gaps"] = int(
            probe_telemetry.get("coverage_gaps", 0)
        ) + 1
        probe_telemetry["process_topology_surface"] = process_topology
        return finish(
            False,
            None,
            None,
            0,
            applicability_mode=(
                "generic_numeric"
                if generic_applicable
                else "signed_division_only"
            ),
        )
    helper_edge_unresolved = max(
        0, int(getattr(priorities, "helper_edge_unresolved", 0))
    )
    if helper_edge_unresolved:
        probe_telemetry["coverage_gaps"] = int(
            probe_telemetry.get("coverage_gaps", 0)
        ) + 1
        probe_telemetry["unresolved_reachable_helper_edges"] = (
            helper_edge_unresolved
        )
    elif not raw_division_surface and getattr(priorities, "unresolved", ()):
        # A bounded call-graph/arity/recursive-analysis gap may be the only
        # evidence that a helper body was not reached. Do not classify the row
        # complete merely because no division token was reached before that
        # gap.
        probe_telemetry["coverage_gaps"] = int(
            probe_telemetry.get("coverage_gaps", 0)
        ) + 1
        probe_telemetry["unresolved_reachable_helper_profiles"] = len(
            priorities.unresolved
        )
    helper_legacy_inputs = [
        tuple(values)
        for values, _key in getattr(priorities, "legacy_inputs", ())
        if (isinstance(values, (tuple, list))
            and len(values) == len(params)
            and all(type(value) is int for value in values))
    ]
    (
        sound_division_roles,
        unresolved_division_expressions,
        relevant_division_expressions,
        ignored_division_expressions,
        signed_cast_denominators,
    ) = _sound_division_roles(
        analysis_code,
        params,
        resolved_param_types,
        fn,
        priorities,
    ) if raw_division_surface else ([], 0, 0, 0, set())
    if raw_division_surface and (
        relevant_division_expressions + ignored_division_expressions == 0
    ):
        unresolved_division_expressions = 1
        relevant_division_expressions = 1
    division_surface = relevant_division_expressions > 0
    if ignored_division_expressions:
        probe_telemetry["ignored_nonoverflow_division_expressions"] = (
            ignored_division_expressions
        )
    edge_param_types = [
        "int" if index in signed_cast_denominators else param_type
        for index, param_type in enumerate(resolved_param_types)
    ]
    all_division_rows = _evolution_division_edge_tuples(
        edge_param_types,
        sound_division_roles,
        include_constant_fallback=any(
            role[0] is None and role[1] is None
            for role in sound_division_roles
        ),
        include_role_metadata=True,
    )
    # Signature-only evolution includes pair tuples for deterministic taxonomy
    # coverage. When source has no division surface, mark them seen so the
    # legacy UBSan loop cannot reinterpret MIN/-1 as an additive boundary.
    division_inputs = {values for values, _key, _numerator, _denominator
                       in all_division_rows}
    division_rows = []
    division_rows_truncated = False
    source_role_indexes = {
        index
        for role in sound_division_roles
        if isinstance(role, (tuple, list)) and len(role) >= 2
        for index in role[:2]
        if isinstance(index, int) and 0 <= index < len(params)
    }
    if division_surface and sound_division_roles:
        for values, key, numerator_index, denominator_index in all_division_rows:
            profiles = _division_value_profiles(
                params,
                values,
                analysis_code,
                fn,
                protected_indexes=(
                    source_role_indexes
                    | {numerator_index, denominator_index}
                ),
                resolved_param_types=edge_param_types,
                has_division_surface=division_surface,
            )
            if profiles.truncated:
                pending_control_profiles_truncated += 1
            if (profiles.coverage_gaps
                    and not pending_control_profile_gaps):
                pending_control_profile_gaps = len(
                    profiles.coverage_gaps
                )
            for profiled_values in profiles:
                division_inputs.add(profiled_values)
                rendered = _render_division_input(
                    ret,
                    params,
                    fn,
                    profiled_values,
                    key,
                    source_code=analysis_code,
                    protected_indexes=(
                        source_role_indexes
                        | {numerator_index, denominator_index}
                    ),
                )
                if rendered is None:
                    pending_unrendered_division_rows += 1
                    continue
                _desc, block = rendered
                if len(division_rows) >= _MAX_DIVISION_PAIR_CASES:
                    division_rows_truncated = True
                    break
                division_rows.append((profiled_values, key, block))
            if len(division_rows) >= _MAX_DIVISION_PAIR_CASES:
                break
    if division_rows_truncated:
        pending_division_rows_truncated = 1

    if division_surface and unresolved_division_expressions:
        probe_telemetry["coverage_gaps"] = int(
            probe_telemetry.get("coverage_gaps", 0)
        ) + 1
        probe_telemetry["unresolved_division_operand_roles"] = (
            unresolved_division_expressions
        )
        probe_telemetry["unresolved_division_expressions"] = (
            unresolved_division_expressions
        )

    if not generic_applicable and not division_rows and not division_surface:
        return finish(
            False,
            None,
            None,
            0,
            applicable=False,
            applicability_mode=None,
            skip_reason=_UNSUPPORTED_GENERIC_SIGNATURE,
        )

    applicability_mode = (
        "generic_numeric" if generic_applicable else "signed_division_only"
    )

    if not generic_applicable and not division_rows:
        # Source contains signed division, but no type-correct specialized row
        # could be rendered. Keep this row eligible-but-incomplete so corpus
        # evidence cannot silently classify a fixture coverage gap as a benign
        # unsupported-signature skip.
        return finish(
            False,
            None,
            None,
            0,
            applicability_mode=applicability_mode,
        )
    deadline = time.monotonic() + _PROBE_MANY_DEADLINE_SECONDS

    def call_block(values):
        call = "%s(%s)" % (
            fn,
            ",".join(_input_literal(value) for value in values),
        )
        return "{ %s }" % _consume(ret, call)

    negative_rows = _unary_negative_rows(resolved_param_types)

    if division_rows:
        division_results = _probe_many(
            code,
            [block for _values, _key, block in division_rows],
            verifier=verifier,
            stop_when=lambda index, ub: bool(
                _is_signed_division_overflow_ubsan(ub)
                or _signed_negation_overflow_key(ub)
            ),
            deadline=deadline,
            allow_sigfpe_indices=range(len(division_rows)),
            telemetry=probe_telemetry,
        )
        for (values, _key, _block), ub in zip(division_rows, division_results):
            evidence_kind = (
                "signed_division_overflow"
                if _is_signed_division_overflow_ubsan(ub)
                else "signed_negation_overflow"
                if _signed_negation_overflow_key(ub)
                else None
            )
            if evidence_kind is not None:
                if (evidence_kind == "signed_division_overflow"
                        and probe_telemetry.pop(
                            "unresolved_division_operand_roles", None
                        ) is not None):
                    # Fired row is runtime proof for this expression. Keep
                    # unresolved-role accounting fail-closed only on a clear
                    # battery; it cannot invalidate bound sanitizer evidence.
                    probe_telemetry.pop(
                        "unresolved_division_expressions", None
                    )
                    remaining_gaps = max(
                        0,
                        int(probe_telemetry.get("coverage_gaps", 0)) - 1,
                    )
                    if remaining_gaps:
                        probe_telemetry["coverage_gaps"] = remaining_gaps
                    else:
                        probe_telemetry.pop("coverage_gaps", None)
                return finish(
                    True,
                    values,
                    ub,
                    1 if generic_applicable else 0,
                    applicability_mode=applicability_mode,
                    evidence_kind=evidence_kind,
                )

    if negative_rows:
        negative_results = _probe_many(
            code,
            [call_block(values) for values in negative_rows],
            verifier=verifier,
            stop_when=lambda _index, ub: bool(
                _signed_negation_overflow_key(ub)
            ),
            deadline=deadline,
            telemetry=probe_telemetry,
        )
        for values, ub in zip(negative_rows, negative_results):
            if _signed_negation_overflow_key(ub) is not None:
                return finish(
                    True,
                    values,
                    ub,
                    1,
                    applicability_mode=applicability_mode,
                    evidence_kind="signed_negation_overflow",
                )

    if not generic_applicable:
        return finish(
            False,
            None,
            None,
            0,
            applicability_mode=applicability_mode,
        )

    rounds_run = 0
    seen = set(division_inputs) | set(negative_rows)
    required_type_inputs = _resolved_type_requirements(resolved_param_types)
    for r in range(effective_rounds):
        if time.monotonic() >= deadline:
            break
        rounds_run = r + 1
        round_inputs = []
        round_incomplete = False
        new_inputs = 0
        evolved_inputs = evolve_inputs(
            seed,
            effective_signature,
            r,
            resolved_param_types=resolved_param_types,
        )
        if r == 0 and helper_legacy_inputs:
            evolved_inputs = list(dict.fromkeys(
                helper_legacy_inputs + list(evolved_inputs)
            ))
        if r == 0:
            missing_required = required_type_inputs - set(evolved_inputs)
            if missing_required:
                probe_telemetry["coverage_gaps"] = int(
                    probe_telemetry.get("coverage_gaps", 0)
                ) + 1
                probe_telemetry["required_type_inputs_missing"] = len(
                    missing_required
                )
        for tup in evolved_inputs:
            if tup in seen:                       # monotone rounds re-emit prior inputs; probe each once
                continue
            seen.add(tup)
            if time.monotonic() >= deadline:
                probe_telemetry["coverage_gaps"] = int(
                    probe_telemetry.get("coverage_gaps", 0)
                ) + 1
                probe_telemetry["round_materialization_deadline"] = True
                round_incomplete = True
                break
            if new_inputs >= _MAX_EVOLUTION_INPUTS_PER_ROUND:
                probe_telemetry["coverage_gaps"] = int(
                    probe_telemetry.get("coverage_gaps", 0)
                ) + 1
                probe_telemetry["round_inputs_truncated"] = int(
                    probe_telemetry.get("round_inputs_truncated", 0)
                ) + 1
                round_incomplete = True
                break
            new_inputs += 1
            round_inputs.append(tup)
            if len(round_inputs) < _PROBE_MANY_BATCH_SIZE:
                continue
            round_results = _probe_many(
                code,
                [call_block(value) for value in round_inputs],
                verifier=verifier,
                stop_when=lambda _index, ub: bool(ub),
                deadline=deadline,
                telemetry=probe_telemetry,
            )
            for value, ub in zip(round_inputs, round_results):
                if ub:
                    return finish(
                        True,
                        value,
                        ub,
                        rounds_run,
                        applicability_mode=applicability_mode,
                        evidence_kind="generic_ubsan",
                    )
            round_inputs = []
            if time.monotonic() >= deadline:
                probe_telemetry["coverage_gaps"] = int(
                    probe_telemetry.get("coverage_gaps", 0)
                ) + 1
                probe_telemetry["round_materialization_deadline"] = True
                round_incomplete = True
                break
        if round_inputs and round_incomplete:
            probe_telemetry["requested"] = int(
                probe_telemetry.get("requested", 0)
            ) + len(round_inputs)
            probe_telemetry["unassessed"] = int(
                probe_telemetry.get("unassessed", 0)
            ) + len(round_inputs)
        if round_inputs and not round_incomplete:
            round_results = _probe_many(
                code,
                [call_block(value) for value in round_inputs],
                verifier=verifier,
                stop_when=lambda _index, ub: bool(ub),
                deadline=deadline,
                telemetry=probe_telemetry,
            )
            for value, ub in zip(round_inputs, round_results):
                # Preserve the pre-division evolution contract: every located
                # UBSan finding on a legacy taxonomy/seed tuple discriminates.
                if ub:
                    return finish(
                        True,
                        value,
                        ub,
                        rounds_run,
                        applicability_mode=applicability_mode,
                        evidence_kind="generic_ubsan",
                    )
        if round_incomplete:
            break
    return finish(
        False,
        None,
        None,
        rounds_run,
        applicability_mode=applicability_mode,
    )
