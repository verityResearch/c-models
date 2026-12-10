"""forced_edge_audit (F6) — force RESULT-overflow boundary inputs under UBSan, independent of the sample's
own bench, so a signed-overflow the sample's weak bench never exercised is caught at the gate.

Imported by the admit_c_quad post-gate hook (cmodels, 0fef03c) as the OVERFLOW face of SPEC-REAL. Contract:
    forced_edge_audit(code: str, signature: str | None = None) -> list[Finding]
    Finding = {"fired": True, "input": str, "boundary_key": (rtype, op) | None, "ub_kind": str}
    empty list -> no forced-edge overflow -> admit unaffected (purely ADDITIVE: it only ADDS rejects).

Boundary inputs come from the single shared scalar, negative-edge, and signed-pair taxonomy so the GEN layer
(rule-9) and this GATE layer key off ONE definition and cannot drift. The audit probes at BALANCED-MODERATE
inputs (the magnitude rule, sp/cmodels 2026-06-09): it fires on overflow reachable at moderate inputs
(amplifying ops — mul/square/factorial/accumulate — a real defect that fails on normal data) and does NOT
probe the extreme near-MAX point, so a bare add()/sub() (overflow inherent at ~INT_MAX, the caller's
responsibility) is ADMITTED by construction. The ordered signed MIN/-1 rows are the separate division shape.

Harness coverage: single and multi scalar integers, the established int-array accumulation form, and signed
division roles in mixed signatures. Mixed pointer/array/aggregate parameters receive bounded type-correct or
aligned neutral fixtures; exotic declarators that cannot be rendered remain inconclusive rather than turning
an instrumentation fault into a rejection.

Scope: SIGNED-OVERFLOW (UBSan) face only. Narrowing explicit-casts (impl-defined, no trap -> a big-int oracle)
and memory leaks (ASan + a semantic trigger) are separate coverage that flows through the same Finding shape
as it is added (ub_kind distinguishes them); one hook, growing coverage.
"""
import subprocess
import tempfile
import glob
import os
import re
from collections import deque
import selectors
import signal
import stat
import ast
import errno
import itertools
import shutil
import shlex
import sys
import time
from functools import lru_cache

from src.generation.overflow_taxonomy import (
    INT_MAX,
    INT_MIN,
    LONG_MAX,
    LONG_MIN,
    NEGATIVE_EDGE_BOUNDARIES,
    RESULT_OVERFLOW_BOUNDARIES,
    SIGNED_DIVISION_OVERFLOW_PAIRS,
    candidate_boundary_set,
    negative_edge_set,
)

_CANDS = candidate_boundary_set()
_VAL2KEY = {v: k for k, v in RESULT_OVERFLOW_BOUNDARIES.items()}
# MODERATE amplifying boundaries only. The magnitude rule (sp/cmodels 2026-06-09): a function that overflows at
# a MODERATE input is a DEFECT (fails on normal data); one that overflows only at EXTREME near-MAX inputs is the
# type limit (the caller's responsibility -> admit). The largest legitimate amplifying point is √MAX (46341,
# where a 2-arg product just overflows); every higher-arity root is smaller. So keep candidates <= √MAX and drop
# the near-MAX extremes (filter by MAGNITUDE, not op-class — candidate_boundary_set() is a superset that holds
# near-MAX values like 2147483646 not keyed as 'add'). A bare add()/sub() then never sees an overflowing input
# -> admits by construction; amplifying ops (mul/factorial/cube/accumulate) overflow at their moderate point.
_SQRT_MAX = int(INT_MAX ** 0.5) + 1
_AMP = [b for b in _CANDS if 1 < b <= _SQRT_MAX]
# codex sample-gen audit (HIGH, 2026-07-02): the _AMP magnitude filter is keyed to √INT_MAX, so a boundary
# above it (the ('long','mul') point 3037000500 = √LONG_MAX+1) was DROPPED for every signature — including
# `long`-typed functions where that point is the MODERATE-input defect, not a near-MAX extreme (3.0e9 is
# tiny vs LONG_MAX≈9.2e18, exactly analogous to 46341 vs INT_MAX). rule-9 ADVERTISED the long boundary to
# the teacher while the gate never enforced it (a GEN/GATE drift), so a `long square_long(long n){return n*n;}`
# overclaiming full-domain safety passed if its own bench missed 3037000500. Fix: a long-typed amplifying set
# in (√INT_MAX, √LONG_MAX], fed ONLY when the signature is 64-bit `long` (below) so an `int` param is never
# handed an out-of-range literal. This makes the gate type-aware and closes the drift (it now probes exactly
# what the taxonomy the prompt cites already lists).
_SQRT_LONG_MAX = int(LONG_MAX ** 0.5) + 1
_AMP_LONG = [b for b in _CANDS if _SQRT_MAX < b <= _SQRT_LONG_MAX]   # long-moderate amplifying boundaries


# D-20260929-01 G2 extension switch (tests compare pre/post-G2 verdicts).
_G2_EXTENDED_LOOP_INTERVALS = True

def _is_long_scalar(t):
    """A 64-bit `long` scalar (no pointer/array) — the only signature that may legally take an _AMP_LONG feed."""
    if '*' in (t or '') or '[' in (t or ''):
        return False
    tokens = {
        token.casefold() for token in re.findall(r'[A-Za-z_]\w*', t or '')
    }
    return bool(
        'long' in tokens
        or tokens & {
            'int64_t', 'uint64_t', 'int_least64_t', 'uint_least64_t',
            'int_fast16_t', 'uint_fast16_t', 'int_fast32_t',
            'uint_fast32_t', 'int_fast64_t', 'uint_fast64_t',
            'intmax_t', 'uintmax_t', 'intptr_t', 'uintptr_t',
            'ptrdiff_t', 'ssize_t', 'size_t',
        }
    )


def _is_signed_long_scalar(t):
    """A signed 64-bit `long` scalar eligible for the LONG_MIN unary probe."""
    return bool(_is_long_scalar(t) and not re.search(r'\bunsigned\b', t or ''))


# Signed-minimum candidates are probed via a SEPARATE unary path (negate / abs), NOT the positive _AMP
# magnitude filter. They are naturally excluded from _AMP; this type-aware battery carries INT_MIN to every
# scalar-int signature and LONG_MIN only to a signed-long parameter.
_NEG_EDGES = negative_edge_set()
_NEG_VAL2KEY = {value: key for key, value in NEGATIVE_EDGE_BOUNDARIES.items()}


def _negative_edge_literal(value, key):
    """Render an exact, correctly typed C expression for a signed-minimum boundary.

    `-9223372036854775808L` is not a portable signed-long token: the positive token is outside LONG_MAX before
    unary minus is applied. Build LONG_MIN from two representable signed-long operations instead, deriving the
    magnitude from the shared taxonomy so the harness cannot drift from it.
    """
    if key[0] == 'long':
        return f'(-{abs(value) - 1}L - 1L)'
    if key[0] == 'int':
        return f'(-{abs(value) - 1} - 1)'
    return str(value)


def _exact_boundary_literal(value):
    """Render signed minima portably; ordinary in-range values stay compact."""
    if value == LONG_MIN:
        return _negative_edge_literal(value, ('long', 'neg'))
    if value == INT_MIN:
        return _negative_edge_literal(value, ('int', 'neg'))
    # The calibrated Linux GCC oracle uses 32-bit ``unsigned int`` and LP64
    # ``unsigned long``.  Keep wrap-to-minus-one control inputs visibly typed:
    # a bare decimal UINT_MAX is a signed long literal on LP64 and obscures the
    # implementation-defined conversion that the source performs explicitly.
    if value == _ULONG_MAX:
        return f'{value}UL'
    if value == _UINT_MAX:
        return f'{value}U'
    return str(value)


def _exact_input_literal(value, param_type):
    """Render one exact caller value with its resolved parameter width."""
    literal = _exact_boundary_literal(value)
    if (value not in {INT_MIN, LONG_MIN, _UINT_MAX, _ULONG_MAX}
            and _is_long_scalar(param_type)
            and not _type_is_unsigned_integer(param_type)
            and not INT_MIN <= value <= INT_MAX):
        return f'{value}L'
    return literal


_UINT_MAX = INT_MAX * 2 + 1
_ULONG_MAX = LONG_MAX * 2 + 1
_MAX_DIVISION_PARAMETERS = 64
_MAX_DIVISION_PAIR_CASES = 128
_MAX_DIVISION_SOURCE_ROLES = _MAX_DIVISION_PAIR_CASES
_MAX_DIVISION_PRIORITY_ROWS = _MAX_DIVISION_PAIR_CASES // 2
_MAX_DIVISION_VALUE_PROFILES = 16
_MAX_ADDITIVE_LEGACY_INPUTS = _MAX_DIVISION_PRIORITY_ROWS
_MAX_ADDITIVE_REMAINDER_EXPRESSIONS = 32
_MAX_ADDITIVE_CHAIN_OPS = 8
# Binary arithmetic, shifts, or unary negation of a non-literal.
_ADDITIVE_INNER_ARITHMETIC_RE = re.compile(
    r'(?<=[\w)\]])\s*[+\-*/%]|<<|>>|(?:^|[^\w)\]\s])\s*-\s*[A-Za-z_(]'
)
_MAX_ADDITIVE_HELPER_EDGES = 64


def _matching_paren_spans_all(text: str) -> bool:
    """Whether ``text`` is one parenthesized group ``( ... )``."""
    depth = 0
    for index, char in enumerate(text):
        if char == '(':
            depth += 1
        elif char == ')':
            depth -= 1
            if depth == 0:
                return index == len(text) - 1
    return False
_MAX_ADDITIVE_PROBE_DEPTH = 4
_PROBE_MANY_DEADLINE_SECONDS = 30.0
_PROBE_MANY_BATCH_SIZE = 32
_PROBE_DOCKER_CLEANUP_RESERVE_SECONDS = 1.0
_UNEVALUATED_PROJECTION_GAP_MARKER = '__F6_UNEVALUATED_PROJECTION_CAP__'


def _signed_factor_overflow_boundary(factor, width):
    """Return exact positive input overflowing signed ``input * factor``."""
    minimum, maximum = (
        (LONG_MIN, LONG_MAX) if width == 'long' else (INT_MIN, INT_MAX)
    )
    if (type(factor) is not int or factor in (-1, 0, 1)
            or not minimum <= factor <= maximum):
        return None
    if factor < 0:
        return abs(minimum) // abs(factor) + 1
    return maximum // factor + 1


class _DivisionPriorities(list):
    """List-compatible source roles carrying fail-closed analysis gaps."""

    def __init__(
            self, rows=(), unresolved=(), *, reachable_expressions=0,
            raw_reachable_expressions=0,
            helper_expressions=0, helper_unresolved=0, legacy_inputs=(),
            helper_edge_unresolved=0):
        super().__init__(rows)
        # Keep the optional complete state proof explicit on every result.
        # Callers inspect this object across both the state-proof fast path and
        # the legacy helper walk; leaving the attribute absent on the latter
        # turns a normal legacy result into an AttributeError.
        self.state_proof = None
        self.unresolved = tuple(unresolved)
        self.reachable_expressions = int(reachable_expressions)
        self.raw_reachable_expressions = int(raw_reachable_expressions)
        self.helper_expressions = int(helper_expressions)
        self.helper_unresolved = int(helper_unresolved)
        self.legacy_inputs = tuple(legacy_inputs)
        self.helper_edge_unresolved = int(helper_edge_unresolved)


class _DivisionValueProfiles(list):
    """Bounded control profiles plus whether distinct profiles were omitted."""

    def __init__(self, rows=(), *, truncated=False, coverage_gaps=()):
        super().__init__(rows)
        self.truncated = bool(truncated)
        self.coverage_gaps = tuple(dict.fromkeys(coverage_gaps))


class _GeneratedInputs(list):
    """Probe rows carrying fail-closed generation coverage gaps."""

    def __init__(self, rows=(), *, coverage_gaps=()):
        super().__init__(rows)
        self.coverage_gaps = tuple(dict.fromkeys(coverage_gaps))


_GCC_POISON_PRAGMA_RE = re.compile(
    r'^\s*#\s*pragma\s+GCC\s+poison\b[^\n]*(?:\n|$)', re.MULTILINE
)


def _candidate_preprocessed_with_harness(candidate_i, wrappers):
    """Append wrappers after candidate macro expansion with pragma reset."""
    candidate_i = _GCC_POISON_PRAGMA_RE.sub('', candidate_i or '')
    return (
        candidate_i
        + '\n#pragma pack()\n#pragma GCC reset_options\n'
        + '# 1 "f6_harness.c"\n'
        + wrappers
        + '\n'
    )


def _signed_division_profile(t):
    """Return ``(representable minima, can_hold_minus_one)`` for a scalar type.

    The numerator and denominator roles are deliberately separate. Integer
    promotions make ``signed char`` and ``short`` valid ``-1`` denominators,
    but neither can represent an overflowing taxonomy minimum. A ``long``
    numerator gets both INT_MIN and LONG_MIN: the former catches candidates
    that narrow before dividing, while the exact UBSan diagnostic filter keeps
    a direct, safe long division from being convicted. Plain ``char`` is
    signed on the calibrated GCC oracle (``CHAR_MIN < 0``), so it is a valid
    ``-1`` denominator role just like ``signed char``.
    """
    text = t or ''
    if '*' in text or '[' in text:
        return (), False
    tokens = {token.casefold() for token in re.findall(r'[A-Za-z_]\w*', text)}
    if tokens & {'unsigned', 'size_t', 'float', 'double', '_bool', 'bool'}:
        return (), False
    # Standard signed aliases used by the strict-C generator. Treat widths by
    # their guaranteed/calibrated LP64 range; unsigned aliases deliberately
    # match none of these sets. Narrow signed aliases can hold -1 and promote
    # to int, but cannot themselves hold a taxonomy minimum.
    wide_aliases = {
        'int64_t', 'int_least64_t', 'int_fast16_t', 'int_fast32_t',
        'int_fast64_t', 'intmax_t',
        'intptr_t', 'ptrdiff_t', 'ssize_t',
    }
    int_aliases = {'int32_t', 'int_least32_t'}
    narrow_aliases = {
        'int8_t', 'int16_t', 'int_least8_t', 'int_least16_t',
        'int_fast8_t',
    }
    if tokens & wide_aliases:
        return (
            (
                (('long', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('long', 'div')][0]),
                (('int', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('int', 'div')][0]),
            ),
            True,
        )
    if tokens & int_aliases:
        return (
            ((('int', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('int', 'div')][0]),),
            True,
        )
    if tokens & narrow_aliases:
        return (), True
    if 'char' in tokens:
        return (), True
    if 'short' in tokens:
        return (), True
    if 'long' in tokens:
        return (
            (
                (('long', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('long', 'div')][0]),
                (('int', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('int', 'div')][0]),
            ),
            True,
        )
    if 'int' in tokens or 'signed' in tokens:
        return (
            ((('int', 'div'), SIGNED_DIVISION_OVERFLOW_PAIRS[('int', 'div')][0]),),
            True,
        )
    return (), False


def _division_edge_tuples(
        types, priority_pairs=(), *, include_constant_fallback=False,
        include_role_metadata=False):
    """Return deterministic isolated MIN/-1 rows for supported operand roles.

    ``priority_pairs`` contains source-observed ``(numerator, denominator)``
    parameter indexes plus an optional boundary-key hint and optional exact
    caller inputs for transformed operands. Either index may be ``None`` when
    the other operand is a constant. Those rows lead the bounded battery.
    Remaining capacity is filled round-robin across operand roles, so a dense
    signature never loses all division coverage merely because its Cartesian
    product exceeds the cap. Non-participating values stay at the semantic
    neutral 1; F6 renders those values with type-correct fixtures.
    """
    profiles = [_signed_division_profile(t) for t in types]
    priorities = []
    for pair in priority_pairs or ():
        if not isinstance(pair, (tuple, list)) or len(pair) not in range(2, 6):
            continue
        numerator_index, denominator_index = pair[:2]
        key_hint = pair[2] if len(pair) >= 3 else None
        numerator_input = pair[3] if len(pair) >= 4 else None
        denominator_input = pair[4] if len(pair) >= 5 else None
        if key_hint not in SIGNED_DIVISION_OVERFLOW_PAIRS:
            key_hint = None
        if numerator_input is not None and type(numerator_input) is not int:
            continue
        if denominator_input is not None and type(denominator_input) is not int:
            continue
        if numerator_index is not None and not (
                isinstance(numerator_index, int)
                and 0 <= numerator_index < len(types)):
            continue
        if denominator_index is not None and not (
                isinstance(denominator_index, int)
                and 0 <= denominator_index < len(types)):
            continue
        if numerator_index == denominator_index:
            # ``(None, None, key)`` is the constant/constant role.  It calls
            # the target with neutral arguments so a zero-argument function,
            # or a function whose division operands are both constants, still
            # reaches the exact runtime oracle.
            if numerator_index is not None:
                continue
        normalized = (
            numerator_index,
            denominator_index,
            key_hint,
            numerator_input,
            denominator_input,
        )
        if normalized not in priorities:
            priorities.append(normalized)
    rows = []
    seen = set()

    def add(values, key, numerator_index, denominator_index, row_limit=None):
        limit = min(
            _MAX_DIVISION_PAIR_CASES,
            row_limit if row_limit is not None else _MAX_DIVISION_PAIR_CASES,
        )
        if len(rows) >= limit:
            return
        row = (tuple(values), key)
        if row not in seen:
            seen.add(row)
            rows.append((row, numerator_index, denominator_index))

    def add_role(
            numerator_index, denominator_index, key_hint=None, row_limit=None,
            numerator_input=None, denominator_input=None):
        """Add every width-compatible row for one observed operand role."""
        if numerator_index is None and denominator_index is None:
            for key in SIGNED_DIVISION_OVERFLOW_PAIRS:
                if key_hint is not None and key != key_hint:
                    continue
                add([1] * len(types), key, None, None, row_limit)
            return
        if numerator_index is None:
            _minima, can_denominator = profiles[denominator_index]
            if not can_denominator and denominator_input is None:
                return
            for key, (_numerator, denominator) in SIGNED_DIVISION_OVERFLOW_PAIRS.items():
                if key_hint is not None and key != key_hint:
                    continue
                args = [1] * len(types)
                args[denominator_index] = (
                    denominator if denominator_input is None
                    else denominator_input
                )
                add(args, key, None, denominator_index, row_limit)
            return

        minima, _can_denominator = profiles[numerator_index]
        if numerator_input is not None and not minima:
            # A compound operand can synthesize a signed minimum from an
            # unsigned control parameter. Runtime sanitizer evidence remains
            # verdict authority, so conservatively try every hinted width.
            minima = tuple(
                (key, pair[0])
                for key, pair in SIGNED_DIVISION_OVERFLOW_PAIRS.items()
                if key_hint is None or key == key_hint
            )
        if denominator_index is None:
            for key, numerator in minima:
                if key_hint is not None and key != key_hint:
                    continue
                args = [1] * len(types)
                args[numerator_index] = (
                    numerator if numerator_input is None else numerator_input
                )
                add(args, key, numerator_index, None, row_limit)
            return

        _other_minima, can_denominator = profiles[denominator_index]
        if not can_denominator and denominator_input is None:
            return
        for key, numerator in minima:
            if key_hint is not None and key != key_hint:
                continue
            denominator = SIGNED_DIVISION_OVERFLOW_PAIRS[key][1]
            args = [1] * len(types)
            args[numerator_index] = (
                numerator if numerator_input is None else numerator_input
            )
            args[denominator_index] = (
                denominator if denominator_input is None
                else denominator_input
            )
            add(args, key, numerator_index, denominator_index, row_limit)

    def fair_indexes(indexes, limit=_MAX_DIVISION_PARAMETERS):
        """Sample ordered indexes across the complete signature."""
        indexes = list(indexes)
        if len(indexes) <= limit:
            return indexes
        if limit <= 1:
            return indexes[:1]
        return [
            indexes[(slot * (len(indexes) - 1)) // (limit - 1)]
            for slot in range(limit)
        ]

    # Parameter/constant and constant/parameter rows are sound only when the
    # source actually contains that role. Emitting them for every signature
    # would make a value that is neutral for an unrelated parameter look like
    # half of a pair. It also wastes most of the bounded battery.
    for (numerator_index, denominator_index, key_hint, numerator_input,
         denominator_input) in priorities:
        exact_profile = (
            numerator_input is not None or denominator_input is not None
        )
        priority_limit = (
            _MAX_DIVISION_PAIR_CASES
            if exact_profile else _MAX_DIVISION_PRIORITY_ROWS
        )
        if len(rows) >= priority_limit:
            break
        add_role(
            numerator_index,
            denominator_index,
            key_hint,
            priority_limit,
            numerator_input,
            denominator_input,
        )

    numerator_indexes = fair_indexes(
        index for index, (minima, _can_denominator) in enumerate(profiles)
        if minima
    )
    denominator_indexes = fair_indexes(
        index for index, (_minima, can_denominator) in enumerate(profiles)
        if can_denominator
    )

    # Constant expressions have many equivalent spellings. When source tokens
    # contain signed division, add both constant-operand roles for every
    # supported parameter even if the narrow recognizer cannot parse the other
    # operand. Reserve half of remaining capacity for parameter pairs and
    # sample across the full signature instead of exhausting low indexes.
    # Native-width rows lead; secondary narrowing rows follow parameter pairs.
    # Runtime evidence remains authoritative.
    secondary_constant_roles = []
    if include_constant_fallback:
        # Runtime evidence makes a neutral constant/constant call safe to add
        # even when source-role recovery found no scalar operand.  This is the
        # only usable row for ``f(void) { return INT_MIN / -1; }`` and for
        # pointer/unsigned-only signatures with the same constant expression.
        add_role(None, None)
        can_form_parameter_pair = any(
            numerator != denominator
            for numerator in numerator_indexes
            for denominator in denominator_indexes
        )
        remaining = _MAX_DIVISION_PAIR_CASES - len(rows)
        constant_budget = remaining // 2 if can_form_parameter_pair else remaining
        eligible = [
            index for index, (minima, can_denominator) in enumerate(profiles)
            if minima or can_denominator
        ]
        role_slots = max(1, constant_budget // 2) if constant_budget else 0
        constant_indexes = fair_indexes(eligible, role_slots)
        constant_limit = len(rows) + constant_budget
        for index in constant_indexes:
            minima, can_denominator = profiles[index]
            if minima:
                add_role(index, None, minima[0][0])
                secondary_constant_roles.extend(
                    (index, None, key) for key, _numerator in minima[1:]
                )
            if can_denominator and len(rows) < constant_limit:
                denominator_keys = [key for key, _numerator in minima]
                if not denominator_keys:
                    denominator_keys = [('int', 'div')]
                add_role(None, index, denominator_keys[0])
                secondary_constant_roles.extend(
                    (None, index, key) for key in denominator_keys[1:]
                )
            if len(rows) >= constant_limit:
                break

    # Parameter/parameter forms cover both ordered operand positions.
    # Above the explicit arity ceiling, sample eligible numerator and
    # denominator indexes evenly across the whole signature. This bounds pair
    # construction without turning an unrecognized complex division surface
    # into zero coverage. Source-observed rows above always lead regardless of
    # whether their indexes fall in this fair fallback sample.
    # Rotate denominator order on every pass. This reaches every ordered pair
    # for small signatures and spreads a capped battery across every sampled
    # numerator instead of exhausting low indexes first. ``add`` enforces the
    # cap while source-priority rows above remain first.
    if denominator_indexes:
        for offset in range(len(denominator_indexes)):
            for numerator_position, numerator_index in enumerate(
                    numerator_indexes):
                denominator_index = denominator_indexes[
                    (numerator_position + offset) % len(denominator_indexes)
                ]
                if denominator_index != numerator_index:
                    add_role(numerator_index, denominator_index)
                if len(rows) >= _MAX_DIVISION_PAIR_CASES:
                    break
            if len(rows) >= _MAX_DIVISION_PAIR_CASES:
                break
    for numerator_index, denominator_index, key in secondary_constant_roles:
        add_role(numerator_index, denominator_index, key)
    if include_role_metadata:
        return [
            (row[0], row[1], numerator, denominator)
            for row, numerator, denominator in rows
        ]
    return [row for row, _numerator, _denominator in rows]


_INT_DIVISION_MIN_SOURCE = (
    r'(?:\(*\s*\b(?:INT_MIN|INT32_MIN|INT_LEAST32_MIN)\b\s*\)*'
    r'|\(+\s*-\s*2147483647\s*-\s*1\s*\)+)'
)
_LONG_DIVISION_MIN_SOURCE = (
    r'(?:\(*\s*\b(?:LONG_MIN|LLONG_MIN|INT64_MIN|INT_LEAST64_MIN|'
    r'INT_FAST16_MIN|INT_FAST32_MIN|INT_FAST64_MIN|INTMAX_MIN|INTPTR_MIN|'
    r'PTRDIFF_MIN)'
    r'\b\s*\)*|\(+\s*-\s*9223372036854775807(?:[Ll]{1,2})?\s*-\s*'
    r'1(?:[Ll]{1,2})?\s*\)+)'
)
_ANY_DIVISION_MIN_SOURCE = (
    f'(?:{_INT_DIVISION_MIN_SOURCE}|{_LONG_DIVISION_MIN_SOURCE})'
)
_SIMPLE_INTEGER_CAST_RE = re.compile(
    r'\(\s*(?:(?:const|volatile|restrict)\s+)*(?:'
    r'(?:signed|unsigned|short|long)(?:\s+(?:signed|unsigned|short|long))*'
    r'|(?:(?:signed|unsigned|short|long)\s+)*'
    r'(?:char|int|_Bool|u?int(?:_least|_fast)?\d+_t|intmax_t|uintmax_t|'
    r'intptr_t|uintptr_t|ptrdiff_t|size_t|ssize_t))\s*\)'
)


def _normalize_division_priority_source(source, names):
    """Erase simple integer casts/parens so direct parameter roles survive."""
    normalized = _SIMPLE_INTEGER_CAST_RE.sub('', source or '')
    alternatives = '|'.join(
        re.escape(name) for name in sorted(names, key=len, reverse=True) if name
    )
    if not alternatives:
        return normalized
    parenthesized_name = re.compile(r'\(\s*(' + alternatives + r')\s*\)')
    while True:
        collapsed = parenthesized_name.sub(r'\1', normalized)
        if collapsed == normalized:
            return normalized
        normalized = collapsed


def _affine_parameter_form(fragment, name_to_index):
    """Return coefficients, constant, and lexical deps for a small affine form."""
    source = re.sub(r'^\s*return\b', '', fragment or '').strip()
    assignments = list(re.finditer(r'(?<![=!<>])=(?!=)', source))
    if assignments:
        source = source[assignments[-1].end():].strip()
    source = re.sub(
        r'(?<=\d)(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?)\b',
        '',
        source,
    )
    try:
        tree = ast.parse(source, mode='eval')
    except (SyntaxError, ValueError):
        return None

    def combine(left, right, sign=1):
        coefficients = dict(left[0])
        for index, coefficient in right[0].items():
            coefficients[index] = coefficients.get(index, 0) + sign * coefficient
            if coefficients[index] == 0:
                coefficients.pop(index)
        return coefficients, left[1] + sign * right[1]

    def evaluate(node):
        if isinstance(node, ast.Expression):
            return evaluate(node.body)
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return {}, node.value
        if isinstance(node, ast.Name) and node.id in name_to_index:
            return {name_to_index[node.id]: 1}, 0
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return ({index: -coefficient
                         for index, coefficient in value[0].items()}, -value[1])
            raise ValueError
        if isinstance(node, ast.BinOp):
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Add):
                return combine(left, right)
            if isinstance(node.op, ast.Sub):
                return combine(left, right, -1)
            if isinstance(node.op, ast.Mult):
                if not left[0]:
                    factor = left[1]
                    return (
                        {index: factor * coefficient
                         for index, coefficient in right[0].items()
                         if factor * coefficient},
                        factor * right[1],
                    )
                if not right[0]:
                    factor = right[1]
                    return (
                        {index: factor * coefficient
                         for index, coefficient in left[0].items()
                         if factor * coefficient},
                        factor * left[1],
                    )
            raise ValueError
        raise ValueError

    try:
        coefficients, constant = evaluate(tree)
    except (ArithmeticError, ValueError):
        return None
    ordered = []
    for name in re.findall(r'\b[A-Za-z_]\w*\b', source):
        index = name_to_index.get(name)
        if index in coefficients and index not in ordered:
            ordered.append(index)
    return coefficients, constant, ordered


def _affine_parameter_dependencies(fragment, name_to_index):
    """Return exact nonzero dependencies for a small affine C expression."""
    form = _affine_parameter_form(fragment, name_to_index)
    return None if form is None else form[2]


def _single_parameter_affine_input(fragment, name_to_index, target):
    """Solve one exact affine operand for its caller-side control input."""
    form = _affine_parameter_form(fragment, name_to_index)
    if form is None:
        return None
    coefficients, constant, _ordered = form
    if len(coefficients) != 1:
        return None
    index, coefficient = next(iter(coefficients.items()))
    if coefficient == 0:
        return None
    delta = target - constant
    if delta % coefficient:
        return None
    return index, delta // coefficient


def _signed_integer_cast_key(cast_source):
    """Map a simple explicit signed cast to its calibrated division width."""
    tokens = {
        token.casefold()
        for token in re.findall(r'[A-Za-z_]\w*', cast_source or '')
    }
    tokens -= {'const', 'volatile', 'restrict'}
    if not tokens or tokens & {'unsigned', 'char', 'short', '_bool', 'bool'}:
        return None
    if tokens & {
            'long', 'int64_t', 'int_least64_t', 'int_fast16_t',
            'int_fast32_t', 'int_fast64_t', 'intmax_t', 'intptr_t',
            'ptrdiff_t', 'ssize_t'}:
        return ('long', 'div')
    if tokens <= {'signed', 'int'} or tokens & {'int32_t', 'int_least32_t'}:
        return ('int', 'div')
    return None


def _unsigned_wrap_input(param_type):
    """Return calibrated unsigned MAX that a signed cast maps to ``-1``."""
    text = param_type or ''
    if '*' in text or '[' in text:
        return None
    tokens = {
        token.casefold() for token in re.findall(r'[A-Za-z_]\w*', text)
    }
    unsigned_aliases = {
        'size_t', 'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t',
        'uint_least8_t', 'uint_least16_t', 'uint_least32_t',
        'uint_least64_t', 'uint_fast8_t', 'uint_fast16_t',
        'uint_fast32_t', 'uint_fast64_t', 'uintmax_t', 'uintptr_t',
    }
    if 'unsigned' not in tokens and not tokens & unsigned_aliases:
        return None
    narrow = {
        'char', 'short', 'uint8_t', 'uint16_t', 'uint_least8_t',
        'uint_least16_t',
    }
    if tokens & narrow:
        return None
    wide = {
        'long', 'uint64_t', 'uint_least64_t', 'uint_fast16_t',
        'uint_fast32_t', 'uint_fast64_t', 'uintmax_t', 'uintptr_t',
        'size_t',
    }
    if tokens & wide:
        return _ULONG_MAX
    if 'unsigned' in tokens or tokens & {'uint32_t', 'uint_least32_t'}:
        return _UINT_MAX
    return None


def _unsigned_cast_preimage(param_type, desired, cast_key):
    """Return an unsigned caller value that casts to one signed boundary."""
    maximum = _unsigned_wrap_input(param_type)
    pair = SIGNED_DIVISION_OVERFLOW_PAIRS.get(cast_key)
    if maximum is None or pair is None:
        return None
    minimum, _minus_one = pair
    modulus = abs(minimum) * 2
    candidate = desired % modulus
    return candidate if candidate <= maximum else None


def _comparison_controls(fragment, name_to_index):
    """Return bounded ``parameter == nonnegative integer`` trigger inputs."""
    controls = []
    suffix = r'(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?|ll|LL|l|L)?'
    for name, index in name_to_index.items():
        escaped = re.escape(name)
        patterns = (
            rf'\b{escaped}\b\s*==\s*(\d+){suffix}\b',
            rf'\b(\d+){suffix}\s*==\s*{escaped}\b',
        )
        for pattern in patterns:
            for match in re.finditer(pattern, fragment or ''):
                item = (index, int(match.group(1)), match.start())
                if item not in controls:
                    controls.append(item)
    return sorted(controls, key=lambda item: item[2])


def _division_minimum_key(fragment):
    """Recover an explicit signed-minimum result width from one operand."""
    if re.search(_LONG_DIVISION_MIN_SOURCE, fragment or ''):
        return ('long', 'div')
    if re.search(_INT_DIVISION_MIN_SOURCE, fragment or ''):
        return ('int', 'div')
    return None


def _is_direct_parameter_operand(fragment, name):
    source = re.sub(r'^\s*return\b', '', fragment or '').strip()
    while (source.startswith('(') and source.endswith(')')
           and source.count('(') == source.count(')')):
        source = source[1:-1].strip()
    return source == name


def _strip_operand_edges(fragment):
    """Remove harmless outer operand syntax for small constant proofs."""
    source = re.sub(r'^\s*return\b', '', fragment or '').strip()
    while source.startswith('(') and source.endswith(')'):
        depth = 0
        closes_at_end = False
        for index, char in enumerate(source):
            depth += (char == '(') - (char == ')')
            if depth == 0:
                closes_at_end = index == len(source) - 1
                break
        if not closes_at_end:
            break
        source = source[1:-1].strip()
    return source


def _exact_constant_value(fragment):
    """Evaluate a deliberately small C integer-constant expression."""
    source = _strip_operand_edges(fragment)
    # Do not erase unsigned semantics.  Python's unbounded arithmetic cannot
    # model C's usual conversions or modulo wrap (for example ``UINT_MAX+1U``
    # is zero, not 2**32).  Unsuffixed/signed-suffixed expressions below are
    # used only after a destination-width representability check.
    integer_literal = r'(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)'
    unsigned_suffix = (
        r'(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU])'
    )
    if re.search(integer_literal + unsigned_suffix + r'\b', source):
        return None
    for name, value in {
            'INT_MIN': INT_MIN,
            'INT_MAX': INT_MAX,
            'INT32_MIN': INT_MIN,
            'INT32_MAX': INT_MAX,
            'INT_LEAST32_MIN': INT_MIN,
            'INT_LEAST32_MAX': INT_MAX,
            'LONG_MIN': LONG_MIN,
            'LONG_MAX': LONG_MAX,
            'LLONG_MIN': LONG_MIN,
            'LLONG_MAX': LONG_MAX,
            'INT64_MIN': LONG_MIN,
            'INT64_MAX': LONG_MAX,
            'INT_LEAST64_MIN': LONG_MIN,
            'INT_LEAST64_MAX': LONG_MAX,
            'INTMAX_MIN': LONG_MIN,
            'INTMAX_MAX': LONG_MAX,
            'INTPTR_MIN': LONG_MIN,
            'INTPTR_MAX': LONG_MAX,
            'PTRDIFF_MIN': LONG_MIN,
            'PTRDIFF_MAX': LONG_MAX,
    }.items():
        source = re.sub(r'\b' + name + r'\b', str(value), source)
    source = re.sub(
        '(' + integer_literal + r')(?:ll|LL|l|L)\b', r'\1', source
    )
    if not source or not re.fullmatch(r'[\dA-Fa-fxX()\s+\-~]+', source):
        return None
    try:
        tree = ast.parse(source, mode='eval')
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


def _typed_integer_literal_value(fragment):
    """Parse one C integer literal without erasing its suffix semantics."""
    source = _strip_operand_edges(fragment)
    match = re.fullmatch(
        r'(?P<sign>[+\-]?)'
        r'(?P<number>0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)'
        r'(?P<suffix>[uUlL]*)',
        source,
    )
    if match is None:
        return None
    suffix = match.group('suffix').casefold()
    if suffix not in {'', 'u', 'l', 'ul', 'lu', 'll', 'ull', 'llu'}:
        return None
    literal = match.group('number')
    base = (
        16 if literal.casefold().startswith('0x')
        else 8 if len(literal) > 1 and literal.startswith('0') else 10
    )
    try:
        value = int(literal, base)
    except ValueError:
        return None
    # Unary ``-`` is evaluated in the literal's own type.  For an unsigned
    # literal this is modulo arithmetic, not mathematical negation.  The
    # calibrated GCC-13/LP64 lane uses 32-bit ``unsigned int`` and 64-bit
    # ``unsigned long``.  Select the first representable standard candidate.
    if 'u' in suffix:
        if value > _ULONG_MAX:
            return None
        unsigned = True
        rank = 4 if 'l' in suffix or value > _UINT_MAX else 3
    elif 'l' in suffix:
        if value <= LONG_MAX:
            unsigned, rank = False, 4
        elif base != 10 and value <= _ULONG_MAX:
            unsigned, rank = True, 4
        else:
            return None
    elif base == 10:
        if value <= INT_MAX:
            unsigned, rank = False, 3
        elif value <= LONG_MAX:
            unsigned, rank = False, 4
        else:
            return None
    elif value <= INT_MAX:
        unsigned, rank = False, 3
    elif value <= _UINT_MAX:
        unsigned, rank = True, 3
    elif value <= LONG_MAX:
        unsigned, rank = False, 4
    elif value <= _ULONG_MAX:
        unsigned, rank = True, 4
    else:
        return None
    if match.group('sign') != '-':
        return value
    if unsigned:
        modulus = (_ULONG_MAX + 1) if rank >= 4 else (_UINT_MAX + 1)
        return (-value) % modulus
    return -value


def _operand_is_explicitly_unsigned(fragment):
    source = _strip_operand_edges(fragment)
    if re.match(
            r'^\s*\(\s*(?:const\s+|volatile\s+|restrict\s+)*'
            r'(?:unsigned\b|size_t\b|uint(?:8|16|32|64|max|ptr)_t\b)',
            source):
        return True
    return bool(re.fullmatch(
        r'\s*'
        r'(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)'
        r'[uU](?:ll|LL|l|L)?\s*',
        source,
    ))


def _type_is_unsigned_integer(param_type):
    tokens = {
        token.casefold()
        for token in re.findall(r'[A-Za-z_]\w*', param_type or '')
    }
    return bool(
        'unsigned' in tokens
        or 'size_t' in tokens
        or 'uintptr_t' in tokens
        or 'uintmax_t' in tokens
        or any(token.startswith('uint') for token in tokens)
    )


def _type_is_nonintegral(param_type):
    tokens = {
        token.casefold()
        for token in re.findall(r'[A-Za-z_]\w*', param_type or '')
    }
    return bool(tokens & {'float', 'double'})


def _local_operand_types(body, params, resolved_types):
    """Return only unambiguous signed-division relevance categories.

    This lexical helper intentionally does not pretend to resolve C scopes.
    When a parameter or local name is shadowed by a type in another category,
    retain the operator for probing instead of letting one binding mask it.
    """
    bindings = {}
    for (_param_type, name), resolved_type in zip(params, resolved_types):
        if name:
            bindings.setdefault(name, []).append(resolved_type)
    type_source = (
        r'(?:(?:const|volatile|restrict|_Atomic)\s+)*'
        r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+double|long\s+long|long|short|int|char|float|double'
        r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
        r'|ptrdiff_t|size_t|ssize_t)'
    )
    for match in re.finditer(
            r'\b(?P<type>' + type_source + r')\s+'
            r'(?P<pointer>\*\s*)?(?P<name>[A-Za-z_]\w*)\b',
            body or ''):
        name = match.group('name')
        bindings.setdefault(name, []).append(
            match.group('type') + (' *' if match.group('pointer') else '')
        )

    types = {}
    for name, candidates in bindings.items():
        if candidates and all(_type_is_unsigned_integer(t) for t in candidates):
            types[name] = 'unsigned'
        elif candidates and all(_type_is_nonintegral(t) for t in candidates):
            types[name] = 'double'
        elif candidates and all(
                not _type_is_unsigned_integer(t)
                and not _type_is_nonintegral(t)
                for t in candidates):
            types[name] = candidates[0]
        else:
            types[name] = ''
    return types


def _immutable_local_integer_constants(body):
    """Prove bounded single-assignment local integer constants."""
    type_source = (
        r'(?:(?:const|volatile|restrict)\s+)*'
        r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+long|long|short|int|char'
        r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
        r'|ptrdiff_t|size_t|ssize_t)'
    )
    declarations = list(re.finditer(
        r'\b(?P<type>' + type_source + r')\s+'
        r'(?P<name>[A-Za-z_]\w*)\s*='
        r'\s*(?P<value>[^;{}]+);',
        body or '',
    ))
    by_name = {}
    for declaration in declarations:
        by_name.setdefault(declaration.group('name'), []).append(declaration)
    constants = {}
    for name, matches in by_name.items():
        if len(matches) != 1:
            continue
        declaration = matches[0]
        value = _exact_constant_value(declaration.group('value'))
        if value is None:
            continue
        if not _root_value_representable(declaration.group('type'), value):
            continue
        remainder = (
            (body or '')[:declaration.start()]
            + ' ' * (declaration.end() - declaration.start())
            + (body or '')[declaration.end():]
        )
        escaped = re.escape(name)
        if re.search(
                r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                r'[+\-*/%&|^]|<<|>>)?=(?!=)'
                r'|&\s*\b' + escaped + r'\b',
                remainder):
            continue
        constants[name] = value
    return constants


def _right_operand_fragment(source, start):
    """Return the immediate right operand after an arithmetic operator."""
    def cast_group(fragment):
        inner = fragment[1:-1].strip() if fragment.startswith('(') else ''
        return bool(
            _SIMPLE_INTEGER_CAST_RE.fullmatch(fragment)
            or re.fullmatch(
                r'(?:(?:const|volatile|restrict|_Atomic)\s+)*'
                r'[A-Za-z_]\w*',
                inner,
            )
        )

    index = start
    while index < len(source) and source[index].isspace():
        index += 1
    begin = index
    while index < len(source) and source[index] in '+-~!':
        index += 1
        while index < len(source) and source[index].isspace():
            index += 1
    if index < len(source) and source[index] == '(':
        depth = 0
        for end in range(index, len(source)):
            depth += (source[end] == '(') - (source[end] == ')')
            if depth == 0:
                group = source[index:end + 1]
                tail = _right_operand_fragment(source, end + 1)
                if cast_group(group) and tail:
                    return source[begin:index] + group + tail
                finish = end + 1
                while True:
                    cursor = finish
                    while cursor < len(source) and source[cursor].isspace():
                        cursor += 1
                    member = re.match(
                        r'(?:\.|->)\s*[A-Za-z_]\w*', source[cursor:]
                    )
                    if member is not None:
                        finish = cursor + member.end()
                        continue
                    if cursor < len(source) and source[cursor] == '[':
                        bracket_depth = 0
                        closed = None
                        for suffix_end in range(cursor, len(source)):
                            bracket_depth += (
                                (source[suffix_end] == '[')
                                - (source[suffix_end] == ']')
                            )
                            if bracket_depth == 0:
                                closed = suffix_end + 1
                                break
                        if closed is not None:
                            finish = closed
                            continue
                    break
                return source[begin:finish]
        return source[begin:]
    token = re.match(
        r'(?:[A-Za-z_]\w*|(?:0[xX][0-9A-Fa-f]+|\d+)(?:[uUlL]+)?)',
        source[index:],
    )
    if token is None:
        return source[begin:index]
    finish = index + token.end()
    while True:
        cursor = finish
        while cursor < len(source) and source[cursor].isspace():
            cursor += 1
        member = re.match(r'(?:\.|->)\s*[A-Za-z_]\w*', source[cursor:])
        if member is not None:
            finish = cursor + member.end()
            continue
        if cursor < len(source) and source[cursor] == '[':
            depth = 0
            closed = None
            for end in range(cursor, len(source)):
                depth += (source[end] == '[') - (source[end] == ']')
                if depth == 0:
                    closed = end + 1
                    break
            if closed is not None:
                finish = closed
                continue
        if cursor < len(source) and source[cursor] == '(':
            depth = 0
            closed = None
            for end in range(cursor, len(source)):
                depth += (source[end] == '(') - (source[end] == ')')
                if depth == 0:
                    closed = end + 1
                    break
            if closed is not None:
                finish = closed
                continue
        break
    return source[begin:finish]


def _left_operand_fragment(source, end):
    """Return the immediate left operand before an arithmetic operator."""
    def include_cast_prefix(start):
        current = start
        while current:
            prefix = source[:current]
            cast = re.search(
                r'\(\s*(?:(?:const|volatile|restrict|_Atomic)\s+)*'
                r'(?:signed|unsigned|short|long|char|int|float|double|'
                r'u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t|'
                r'ptrdiff_t|size_t|ssize_t)(?:\s+(?:long|int))?\s*\)\s*$',
                prefix,
            )
            if cast is None:
                cast = re.search(
                    r'\(\s*[A-Za-z_]\w*\s*\)\s*$', prefix
                )
            if cast is None or cast.start() == current:
                break
            current = cast.start()
        return current

    index = end
    while index and source[index - 1].isspace():
        index -= 1
    finish = index
    if not index:
        return ''
    postfix = re.search(
        r'(?P<operand>'
        r'(?:[A-Za-z_]\w*(?:\([^()]*\))?'
        r'|\((?:[^()]|\([^()]*\))*\))'
        r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)'
        r'|(?:\s*\[[^]]*\]))*)\s*$',
        source[:index],
    )
    if postfix is not None:
        begin = include_cast_prefix(postfix.start('operand'))
        return source[begin:finish]
    if source[index - 1] == ')':
        depth = 0
        for start in range(index - 1, -1, -1):
            depth += (source[start] == ')') - (source[start] == '(')
            if depth == 0:
                begin = start
                callee = re.search(
                    r'[A-Za-z_]\w*\s*$', source[:begin]
                )
                if callee is not None:
                    begin = callee.start()
                cursor = start
                while cursor:
                    before = cursor
                    while before and source[before - 1].isspace():
                        before -= 1
                    if not before or source[before - 1] != ')':
                        break
                    cast_depth = 0
                    cast_start = None
                    for candidate in range(before - 1, -1, -1):
                        cast_depth += (
                            (source[candidate] == ')')
                            - (source[candidate] == '(')
                        )
                        if cast_depth == 0:
                            cast_start = candidate
                            break
                    if cast_start is None:
                        break
                    group = source[cast_start:before]
                    if not (
                        _SIMPLE_INTEGER_CAST_RE.fullmatch(group)
                        or re.fullmatch(
                            r'\(\s*(?:(?:const|volatile|restrict|_Atomic)\s+)*'
                            r'[A-Za-z_]\w*\s*\)',
                            group,
                        )
                    ):
                        break
                    begin = cast_start
                    cursor = cast_start
                return source[begin:finish]
        return source[:finish]
    if source[index - 1] == ']':
        open_index = source.rfind('[', 0, index)
        if open_index >= 0:
            base = re.search(r'[A-Za-z_]\w*\s*$', source[:open_index])
            if base is not None:
                return source[base.start():finish]
    token = re.search(
        r'(?:[A-Za-z_]\w*|(?:0[xX][0-9A-Fa-f]+|\d+)(?:[uUlL]+)?)\s*$',
        source[:index],
    )
    if token is None:
        return ''
    start = token.start()
    # Recover a simple member base that the terminal identifier matcher saw
    # only as ``field``.
    member_prefix = re.search(
        r'(?:[A-Za-z_]\w*(?:\s*\[[^]]*\])?)\s*(?:\.|->)\s*$',
        source[:start],
    )
    if member_prefix is not None:
        start = member_prefix.start()
    start = include_cast_prefix(start)
    return source[start:finish]


def _immediate_left_operand_name(fragment):
    """Recover the base identifier of a simple left operand."""
    source = (fragment or '').rstrip()
    match = re.search(r'([A-Za-z_]\w*)\s*(?:\[[^]]*\])?\s*$', source)
    if match is None:
        return None
    prefix = source[:match.start()].rstrip()
    if prefix.endswith(('.', '->')):
        return None
    return match.group(1)


def _direct_operand_name(fragment):
    source = _strip_operand_edges(fragment)
    source = re.sub(r'^\+\s*', '', source)
    match = re.fullmatch(r'([A-Za-z_]\w*)', source)
    return match.group(1) if match is not None else None


def _has_binary_additive_operator(fragment):
    """Recognize evaluated binary ``+``/``-`` without guessing operands."""
    source = fragment or ''
    previous = None
    index = 0
    while index < len(source):
        char = source[index]
        if char in {'"', "'"}:
            quote = char
            index += 1
            escaped = False
            while index < len(source):
                current = source[index]
                if escaped:
                    escaped = False
                elif current == '\\':
                    escaped = True
                elif current == quote:
                    break
                index += 1
            if index >= len(source):
                return True
            previous = ')'
            index += 1
            continue
        if source.startswith('//', index):
            newline = source.find('\n', index + 2)
            index = len(source) if newline < 0 else newline + 1
            continue
        if source.startswith('/*', index):
            end = source.find('*/', index + 2)
            if end < 0:
                return True
            index = end + 2
            continue
        if char.isspace():
            index += 1
            continue
        if char in '+-':
            following = source[index + 1:index + 2]
            if following == char:
                # Preserve postfix expressions as a completed operand. Prefix
                # updates acquire their operand on the following iteration.
                if previous is not None:
                    previous = ')'
                index += 2
                continue
            if following == '=' or (char == '-' and following == '>'):
                previous = char
                index += 2
                continue
            if (previous is not None
                    and previous not in '([{=,:?;!~+-*/%&|^<>'):
                return True
        previous = char
        index += 1
    return False


def _update_operator_positions(fragment):
    """Return active ``++``, ``--``, ``+=``, and ``-=`` token offsets."""
    source = fragment or ''
    positions = []
    index = 0
    while index < len(source):
        char = source[index]
        if char in {'"', "'"}:
            quote = char
            index += 1
            escaped = False
            while index < len(source):
                current = source[index]
                if escaped:
                    escaped = False
                elif current == '\\':
                    escaped = True
                elif current == quote:
                    break
                index += 1
            if index >= len(source):
                return tuple(positions + [len(source)])
            index += 1
            continue
        if source.startswith('//', index):
            newline = source.find('\n', index + 2)
            index = len(source) if newline < 0 else newline + 1
            continue
        if source.startswith('/*', index):
            end = source.find('*/', index + 2)
            if end < 0:
                return tuple(positions + [len(source)])
            index = end + 2
            continue
        if source[index:index + 2] in {'++', '--', '+=', '-='}:
            positions.append(index)
            index += 2
            continue
        index += 1
    return tuple(positions)


def _outer_scalar_cast_type(fragment):
    """Return the immediate C scalar cast that determines operand type."""
    source = _strip_operand_edges(fragment)
    scalar_type = (
        r'(?:(?:const|volatile|restrict|_Atomic)\s+)*'
        r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+double|long\s+long|long|short|int|char|float|double'
        r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
        r'|ptrdiff_t|size_t|ssize_t)'
    )
    match = re.match(
        r'^\s*\(\s*(?P<type>' + scalar_type + r')\s*\)', source
    )
    return match.group('type') if match is not None else None


def _fragment_is_nonintegral(fragment):
    source = _strip_operand_edges(fragment)
    cast_type = _outer_scalar_cast_type(source)
    if cast_type is not None:
        return _type_is_nonintegral(cast_type)
    # Complex expressions without a parsed effective type stay visible to the
    # signed audit.  Only a direct floating literal is safe to classify here;
    # a nested float cast can itself sit beneath an outer signed cast.
    return bool(re.fullmatch(
        r'\s*[+\-]?(?:\d+\.\d*|\.\d+|\d+[eE][+\-]?\d+)'
        r'(?:[fFlL])?\s*',
        source,
    ))


def _mask_irrelevant_signed_divisions(
        body, params, resolved_types, *, type_scope=None):
    """Blank division operators proven irrelevant to signed MIN/-1 overflow."""
    if not body:
        return body or ''
    constants = _immutable_local_integer_constants(body)
    operand_types = _local_operand_types(
        type_scope if type_scope is not None else body,
        params,
        resolved_types,
    )
    masked = list(body)
    for operator in re.finditer(r'(?<![/*])(?:/|%)(?:=)?', body):
        immediate_left = _left_operand_fragment(body, operator.start())
        right = _right_operand_fragment(body, operator.end())
        substituted = right
        for name, value in constants.items():
            substituted = re.sub(
                r'\b' + re.escape(name) + r'\b', str(value), substituted
            )
        right_value = _exact_constant_value(substituted)
        irrelevant = right_value is not None and right_value not in {-1, 0}
        left_name = (
            _immediate_left_operand_name(immediate_left)
            or _direct_operand_name(immediate_left)
        )
        right_name = _direct_operand_name(right)
        left_cast_type = _outer_scalar_cast_type(immediate_left)
        right_cast_type = _outer_scalar_cast_type(right)
        left_effective_type = (
            left_cast_type
            if left_cast_type is not None
            else operand_types.get(left_name, '')
        )
        right_effective_type = (
            right_cast_type
            if right_cast_type is not None
            else operand_types.get(right_name, '')
        )
        if not irrelevant and (
                _fragment_is_nonintegral(immediate_left)
                or _fragment_is_nonintegral(right)
                or _type_is_nonintegral(left_effective_type)
                or _type_is_nonintegral(right_effective_type)):
            irrelevant = True
        if not irrelevant and (
                _operand_is_explicitly_unsigned(immediate_left)
                or _operand_is_explicitly_unsigned(right)
                or _type_is_unsigned_integer(left_effective_type)
                or _type_is_unsigned_integer(right_effective_type)):
            irrelevant = True
        if irrelevant:
            masked[operator.start():operator.end()] = ' ' * (
                operator.end() - operator.start()
            )
    return ''.join(masked)


def _local_division_priority_pairs(code, params, fn):
    """Return source-observed division operand roles in lexical order.

    This is intentionally a narrow tokenizer, not a C expression parser. It
    recognizes direct parameter operands for ``/``/``%`` and the standard
    quotient helpers. Missing a complex expression only affects priority; the
    deterministic fair battery still covers it when capacity permits.
    """
    names = [name for _param_type, name in params]
    name_to_index = {name: index for index, name in enumerate(names) if name}
    if not name_to_index:
        return _DivisionPriorities()
    located = _find_function_definition(code, fn)
    if located is not None:
        stripped = located['blanked'][
            located['body_open'] + 1:located['body_close']
        ]
    else:
        try:
            from src.verification.engine import blank_noncode
            stripped = blank_noncode(code or '')
        except Exception:
            stripped = code or ''
    resolved_types = _resolve_division_param_types(code, params, fn)
    stripped = _blank_unevaluated_expressions(
        stripped,
        typedefs=_simple_scalar_typedefs(code),
        identifier_types={
            name: resolved_type
            for (_param_type, name), resolved_type in zip(
                params, resolved_types
            ) if name
        },
    )
    if stripped == _UNEVALUATED_PROJECTION_GAP_MARKER:
        return _DivisionPriorities(
            unresolved=('unevaluated projection capacity exceeded',)
        )
    parameter_bounds = _evaluated_parameter_bound_expressions(params)
    if parameter_bounds:
        stripped = parameter_bounds + ';' + stripped
    stripped = _mask_irrelevant_signed_divisions(
        stripped, params, resolved_types
    )
    scan = _normalize_division_priority_source(stripped, name_to_index)

    ident = r'([A-Za-z_]\w*)'
    events = []
    unresolved = []
    sequence = 0

    # Track simple parameter-derived local/object roots.  A later signed
    # division through such a value needs an exact inverse mapping; treating
    # the local as an unrelated neutral control can miss ``d = g - 8`` at
    # ``g == 7``.  Keep unresolved flows fail-closed until that mapping exists.
    tainted_names = set(name_to_index)
    tainted_locals = set()
    assignments = list(re.finditer(
        r'(?<![=!<>])\b(?P<lhs>[A-Za-z_]\w*'
        r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|'
        r'(?:\s*\[[^]]*\]))*)\s*'
        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=)\s*'
        r'(?P<value>[^;]+);',
        stripped,
    ))
    for _round in range(min(32, len(assignments) + 1)):
        changed = False
        for assignment in assignments:
            value_names = set(re.findall(
                r'\b[A-Za-z_]\w*\b', assignment.group('value')
            ))
            if not value_names & tainted_names:
                continue
            base = re.match(
                r'[A-Za-z_]\w*', assignment.group('lhs')
            ).group(0)
            if base in name_to_index or base in tainted_names:
                continue
            tainted_names.add(base)
            tainted_locals.add(base)
            changed = True
        if not changed:
            break
    for operator in re.finditer(r'(?<![/*])(?:/|%)(?:=)?', scan):
        left_start = max(
            scan.rfind(delimiter, 0, operator.start())
            for delimiter in ';{}'
        ) + 1
        right_positions = [
            position for delimiter in ';{}'
            if (position := scan.find(delimiter, operator.end())) >= 0
        ]
        right_end = min(right_positions) if right_positions else len(scan)
        operands = (
            _left_operand_fragment(scan, operator.start())
            or scan[left_start:operator.start()],
            _right_operand_fragment(scan, operator.end())
            or scan[operator.end():right_end],
        )
        if any(
                any(re.search(r'\b' + re.escape(name) + r'\b', operand)
                    for name in tainted_locals)
                for operand in operands):
            unresolved.append(
                f'parameter-derived local division operand near offset '
                f'{operator.start()}'
            )

    def add_event(offset, rank, pair):
        nonlocal sequence
        events.append((offset, rank, sequence, pair))
        sequence += 1

    names_pattern = '|'.join(
        re.escape(name) for name in sorted(name_to_index, key=len, reverse=True)
    )

    # Explicit conversion from an unsigned caller value to a signed division
    # operand is not irrelevant merely because the declared parameter cannot
    # hold -1.  On the calibrated GCC oracle, passing UINT_MAX/ULONG_MAX makes
    # an explicit signed int/long cast produce -1. Keep that caller-side value
    # in the priority row; the exact sanitizer diagnostic still owns verdict.
    casted_denominator = re.compile(
        rf'\b(?P<left>{names_pattern})\b(?:\s*\))*\s*'
        rf'(?P<op>/|%)(?:=)?\s*(?:\(\s*)*'
        rf'\(\s*(?P<cast>[^()]+?)\s*\)\s*(?:\(\s*)*'
        rf'\b(?P<right>{names_pattern})\b'
    )
    for token in casted_denominator.finditer(stripped):
        left = name_to_index[token.group('left')]
        right = name_to_index[token.group('right')]
        key_hint = _signed_integer_cast_key(token.group('cast'))
        caller_input = _unsigned_cast_preimage(
            params[right][0], -1, key_hint
        )
        if key_hint is not None and caller_input is not None:
            add_event(
                token.start('op'),
                -3,
                (left, right, key_hint, None, caller_input),
            )

    casted_numerator = re.compile(
        rf'\(\s*(?P<cast>[^()]+?)\s*\)\s*(?:\(\s*)*'
        rf'\b(?P<left>{names_pattern})\b(?:\s*\))*\s*'
        rf'(?P<op>/|%)(?:=)?\s*(?:\(\s*)*'
        rf'\b(?P<right>{names_pattern})\b'
    )
    for token in casted_numerator.finditer(stripped):
        left = name_to_index[token.group('left')]
        right = name_to_index[token.group('right')]
        key_hint = _signed_integer_cast_key(token.group('cast'))
        minimum = (
            SIGNED_DIVISION_OVERFLOW_PAIRS[key_hint][0]
            if key_hint in SIGNED_DIVISION_OVERFLOW_PAIRS else None
        )
        caller_input = (
            _unsigned_cast_preimage(params[left][0], minimum, key_hint)
            if minimum is not None else None
        )
        if key_hint is not None and caller_input is not None:
            add_event(
                token.start('op'),
                -3,
                (left, right, key_hint, caller_input, None),
            )

    # Comparison-controlled operands need branch-trigger inputs, not the final
    # MIN/-1 values.  Scan the complete statement (without splitting at ?:)
    # and conservatively bind each comparison dependency to its side of the
    # division. False profiles cannot convict because isolated runtime evidence
    # is mandatory; ambiguous compound statements remain fail-closed below.
    for operator in re.finditer(r'(?<![/*])(?:/|%)(?:=)?', stripped):
        left_start = max(
            stripped.rfind(delimiter, 0, operator.start())
            for delimiter in ';{}'
        )
        right_positions = [
            position for delimiter in ';{}'
            if (position := stripped.find(delimiter, operator.end())) >= 0
        ]
        right_end = min(right_positions) if right_positions else len(stripped)
        left_source = stripped[left_start + 1:operator.start()]
        right_source = stripped[operator.end():right_end]
        # ``guard ? a / b : fallback`` wraps the division but does not
        # transform either operand. Isolate its true-branch operands before
        # collecting comparison controls; numerator conditionals instead have
        # both ``?`` and ``:`` before the division, denominator conditionals
        # have both after it.
        if '?' in left_source and ':' in right_source:
            left_source = left_source.rsplit('?', 1)[1]
            right_source = right_source.split(':', 1)[0]
        left_indexes = []
        right_indexes = []
        for name in re.findall(r'\b[A-Za-z_]\w*\b', left_source):
            index = name_to_index.get(name)
            if index is not None and index not in left_indexes:
                left_indexes.append(index)
        for name in re.findall(r'\b[A-Za-z_]\w*\b', right_source):
            index = name_to_index.get(name)
            if index is not None and index not in right_indexes:
                right_indexes.append(index)
        left_controls = _comparison_controls(left_source, name_to_index)
        right_controls = _comparison_controls(right_source, name_to_index)
        key_hint = _division_minimum_key(left_source)
        for left_index, trigger, _control_offset in left_controls:
            if right_indexes:
                for right_index in right_indexes:
                    add_event(
                        operator.start(), -2,
                        (left_index, right_index, key_hint, trigger, None),
                    )
            elif re.search(r'(?<!\w)-\s*1\b', right_source):
                add_event(
                    operator.start(), -2,
                    (left_index, None, key_hint, trigger, None),
                )
        for right_index, trigger, _control_offset in right_controls:
            if left_indexes:
                for left_index in left_indexes:
                    add_event(
                        operator.start(), -2,
                        (left_index, right_index, key_hint, None, trigger),
                    )
            elif key_hint is not None:
                add_event(
                    operator.start(), -2,
                    (None, right_index, key_hint, None, trigger),
                )
        for left_index, left_trigger, _left_offset in left_controls:
            for right_index, right_trigger, _right_offset in right_controls:
                add_event(
                    operator.start(), -3,
                    (left_index, right_index, key_hint,
                     left_trigger, right_trigger),
                )
        if (left_controls or right_controls or '?' in left_source
                or '?' in right_source
                or _SIMPLE_INTEGER_CAST_RE.search(left_source)
                or _SIMPLE_INTEGER_CAST_RE.search(right_source)):
            unresolved.append(f'compound division near offset {operator.start()}')

    for token in re.finditer(
            r'(?:\(\s*)?' + ident + r'\s*\)?\s*(?:/|%)\s*=?\s*'
            r'(?:\(\s*)?' + ident + r'\s*\)?', scan):
        left, right = token.groups()
        if left in name_to_index and right in name_to_index:
            operator = re.search(r'(?:/|%)', token.group(0))
            operator_offset = token.start() + (
                operator.start() if operator is not None else 0
            )
            add_event(
                operator_offset,
                1,
                (name_to_index[left], name_to_index[right], None),
            )
    # Conservative expression fallback: find parameter identities in the
    # immediate operands at each arithmetic operator. This prioritizes forms
    # such as ``(a + 0) / (b + 0)`` without
    # pretending to parse C. Ambiguous multi-parameter operands are ignored;
    # an extra priority row is harmless because runtime evidence is required.
    dependency_roles = 0
    for token in re.finditer(r'(?<![/*])(?:/|%)(?:=)?', scan):
        if dependency_roles >= _MAX_DIVISION_SOURCE_ROLES:
            continue
        def ordered_dependencies(fragment):
            affine = _affine_parameter_dependencies(fragment, name_to_index)
            if affine is not None:
                return affine
            # Constant-zero products carry no runtime dependency. Removing only
            # this algebraically exact form prevents dead tails from consuming
            # the bounded source-role budget while preserving repeated live uses.
            names_pattern = '|'.join(
                re.escape(name) for name in sorted(
                    name_to_index, key=len, reverse=True
                )
            )
            zero = r'(?:0[xX]0+|0+[uUlL]*)'
            fragment = re.sub(
                rf'\b{zero}\s*\*\s*\b(?:{names_pattern})\b',
                ' ',
                fragment,
            )
            fragment = re.sub(
                rf'\b(?:{names_pattern})\b\s*\*\s*\b{zero}\b',
                ' ',
                fragment,
            )
            dependencies = []
            for name in re.findall(r'\b[A-Za-z_]\w*\b', fragment):
                if name in name_to_index and name_to_index[name] not in dependencies:
                    dependencies.append(name_to_index[name])
            return dependencies

        # Bind roles to the operands at this operator, not the surrounding
        # additive statement. For ``1U + a / b`` the numerator is ``a``;
        # treating ``1U + a`` as one affine operand invents an impossible
        # MIN-1 caller witness and makes a real direct role look unresolved.
        left_fragment = _left_operand_fragment(scan, token.start())
        right_fragment = _right_operand_fragment(scan, token.end())
        left_names = ordered_dependencies(left_fragment)
        right_names = ordered_dependencies(right_fragment)
        left_form = _affine_parameter_form(left_fragment, name_to_index)
        right_form = _affine_parameter_form(right_fragment, name_to_index)

        # Solve exact single-parameter affine operands for the caller values
        # that produce MIN and -1. Feeding MIN/-1 directly to ``a-1``/``b-1``
        # exercises the wrong point and can falsely clear an unsafe function.
        right_solution = _single_parameter_affine_input(
            right_fragment, name_to_index, -1
        )
        right_is_minus_one = bool(
            right_form is not None
            and not right_form[0]
            and right_form[1] == -1
        )
        left_constant_key = _division_minimum_key(left_fragment)
        if right_solution is not None:
            right_index, right_input = right_solution
            if left_constant_key is not None and right_input != -1:
                add_event(
                    token.start(), -2,
                    (None, right_index, left_constant_key, None, right_input),
                )
            for left_index in left_names or ():
                for key, minimum in _signed_division_profile(
                        params[left_index][0])[0]:
                    left_solution = _single_parameter_affine_input(
                        left_fragment, name_to_index, minimum
                    )
                    if left_solution is None or left_solution[0] != left_index:
                        continue
                    left_input = left_solution[1]
                    if left_input != minimum or right_input != -1:
                        add_event(
                            token.start(), -2,
                            (left_index, right_index, key,
                             left_input, right_input),
                        )
        elif right_is_minus_one:
            for left_index in left_names or ():
                for key, minimum in _signed_division_profile(
                        params[left_index][0])[0]:
                    left_solution = _single_parameter_affine_input(
                        left_fragment, name_to_index, minimum
                    )
                    if left_solution is None or left_solution[0] != left_index:
                        continue
                    left_input = left_solution[1]
                    if left_input != minimum:
                        add_event(
                            token.start(), -2,
                            (left_index, None, key, left_input, None),
                        )

        # Any dependency not representable as one exact affine caller profile
        # stays relevant but unresolved. Direct parameters are the only
        # unsigned operands that type analysis may safely deem irrelevant.
        for fragment, dependencies, form in (
                (left_fragment, left_names, left_form),
                (right_fragment, right_names, right_form)):
            if not dependencies:
                continue
            if form is None or len(form[0]) != 1:
                unresolved.append(
                    f'unresolved division operand near offset {token.start()}'
                )
                continue
            index = next(iter(form[0]))
            if (_unsigned_wrap_input(params[index][0]) is not None
                    and not _is_direct_parameter_operand(
                        fragment, params[index][1])):
                unresolved.append(
                    f'compound unsigned division operand near offset {token.start()}'
                )
        # Every plausible dependency pair leads the generic fallback battery.
        # This is conservative by design: a dead term such as ``0*x0`` adds a
        # harmless row but cannot hide the live ``x11`` dependency behind the
        # global cap. The -1 sort offset puts these complete dependency events
        # ahead of the narrow direct-token recognizer at the same operator.
        if left_names and right_names:
            plausible = []

            def add_plausible(left, right):
                pair = (left, right)
                if left != right and pair not in plausible:
                    plausible.append(pair)

            # Cover both dependency tails before filling the Cartesian product.
            # This keeps a bounded ambiguous expression from degenerating into
            # low-index-only coverage.
            coverage = max(len(left_names), len(right_names))
            for position in range(coverage):
                add_plausible(
                    left_names[position % len(left_names)],
                    right_names[position % len(right_names)],
                )
            for left in left_names:
                for right in right_names:
                    add_plausible(left, right)
                    if len(plausible) >= _MAX_DIVISION_SOURCE_ROLES:
                        break
                if len(plausible) >= _MAX_DIVISION_SOURCE_ROLES:
                    break
            for left, right in plausible:
                add_event(token.start(), 0, (left, right, None))
                dependency_roles += 1
                if dependency_roles >= _MAX_DIVISION_SOURCE_ROLES:
                    break
        elif left_names:
            for left in left_names:
                add_event(token.start(), 0, (left, None, None))
                dependency_roles += 1
                if dependency_roles >= _MAX_DIVISION_SOURCE_ROLES:
                    break
        elif right_names:
            for right in right_names:
                add_event(token.start(), 0, (None, right, None))
                dependency_roles += 1
                if dependency_roles >= _MAX_DIVISION_SOURCE_ROLES:
                    break
    for helper_call in re.finditer(
            r'\b(?P<helper>div|ldiv|lldiv|imaxdiv)\s*\(', scan):
        open_paren = helper_call.end() - 1
        depth = 1
        end = open_paren + 1
        while end < len(scan) and depth:
            depth += (scan[end] == '(') - (scan[end] == ')')
            end += 1
        if depth:
            unresolved.append(
                f'unbalanced quotient helper near offset {helper_call.start()}'
            )
            continue
        arguments = _split_top_level_params(scan[open_paren + 1:end - 1])
        if len(arguments) != 2:
            unresolved.append(
                f'quotient helper arity unresolved near offset '
                f'{helper_call.start()}'
            )
            continue
        key_hint = (
            ('int', 'div')
            if helper_call.group('helper') == 'div' else ('long', 'div')
        )
        minimum = SIGNED_DIVISION_OVERFLOW_PAIRS[key_hint][0]
        numerator = _root_operand_witness(
            arguments[0], minimum, params, key_hint
        )
        denominator = _root_operand_witness(
            arguments[1], -1, params, key_hint
        )
        if numerator is None or denominator is None:
            unresolved.append(
                f'unresolved quotient helper operands near offset '
                f'{helper_call.start()}'
            )
            continue
        role = (
            numerator[0], denominator[0], key_hint,
            numerator[1], denominator[1],
        )
        if not any(value is not None for value in role[3:]):
            role = role[:3]
        add_event(helper_call.start(), -3, role)

    for token in re.finditer(
            r'\b(div|ldiv|lldiv|imaxdiv)\s*\(\s*' + ident
            + r'\s*,\s*' + ident + r'\s*\)', scan):
        helper, left, right = token.groups()
        if left in name_to_index and right in name_to_index:
            key_hint = ('int', 'div') if helper == 'div' else ('long', 'div')
            add_event(token.start(), 0, (
                name_to_index[left], name_to_index[right], key_hint,
            ))
    for name, index in name_to_index.items():
        escaped = re.escape(name)
        for token in re.finditer(
                r'\b(div|ldiv|lldiv|imaxdiv)\s*\(\s*(?:\(\s*)?'
                + escaped + r'\s*\)?\s*,\s*(?:\(\s*)?-\s*1\s*\)?\s*\)',
                scan):
            helper = token.group(1)
            key_hint = ('int', 'div') if helper == 'div' else ('long', 'div')
            add_event(token.start(), 0, (index, None, key_hint))
        for token in re.finditer(
                r'\b(div|ldiv|lldiv|imaxdiv)\s*\(\s*'
                + _ANY_DIVISION_MIN_SOURCE + r'\s*,\s*(?:\(\s*)?'
                + escaped + r'\s*\)?\s*\)', scan):
            helper = token.group(1)
            key_hint = ('int', 'div') if helper == 'div' else ('long', 'div')
            add_event(token.start(), 0, (None, index, key_hint))
    # Constant-operand forms. Exact literal spelling is deliberately broad;
    # false priority cannot create a false verdict because runtime evidence is
    # still required on an isolated pair.
    for name, index in name_to_index.items():
        escaped = re.escape(name)
        for token in re.finditer(
                r'(?:\(\s*)?\b' + escaped
                + r'\b\s*\)?\s*(?:/|%)\s*(?:\(\s*)?-\s*1\b\s*\)?', scan):
            add_event(token.start(), 0, (index, None, None))
        for key_hint, minimum_source in (
                (('int', 'div'), _INT_DIVISION_MIN_SOURCE),
                (('long', 'div'), _LONG_DIVISION_MIN_SOURCE)):
            for token in re.finditer(
                    minimum_source + r'\s*(?:/|%)\s*(?:\(\s*)?\b'
                    + escaped + r'\b\s*\)?', scan):
                add_event(token.start(), 0, (None, index, key_hint))
    ordered = []
    # Exact caller profiles lead generic role guesses even when cast removal
    # shifted later source offsets. This prevents a bounded priority budget
    # from spending every row at the wrong transformed-operand values.
    sorted_events = sorted(
        events,
        key=lambda event: (
            0 if len(event[3]) >= 4 else 1,
            event[0], event[1], event[2],
        ),
    )
    for _offset, _rank, _sequence, pair in sorted_events:
        if len(pair) >= 4:
            if pair not in ordered:
                ordered.append(pair)
            continue
        if pair[2] is not None:
            generic_index = next((
                index for index, existing in enumerate(ordered)
                if (len(existing) == 3 and existing[:2] == pair[:2]
                    and existing[2] is None)
            ), None)
            if generic_index is not None:
                ordered[generic_index] = pair
                continue
        elif any(
                len(existing) == 3 and existing[:2] == pair[:2]
                and existing[2] is not None
                for existing in ordered):
            continue
        if pair not in ordered:
            ordered.append(pair)
    if len(ordered) > _MAX_DIVISION_SOURCE_ROLES:
        unresolved.append(
            'division source roles exceeded bounded capacity '
            f'({_MAX_DIVISION_SOURCE_ROLES})'
        )
    return _DivisionPriorities(
        ordered[:_MAX_DIVISION_SOURCE_ROLES],
        dict.fromkeys(unresolved),
    )


def _local_has_signed_division_surface(code, fn=None):
    """Whether the selected target can perform division/remainder.

    C cannot synthesize ``/`` or ``%`` without those tokens appearing in the
    target body. Strip comments/strings so prose and diagnostics do not
    activate an O(n^2) pair battery. When no target is supplied, retain the
    historical whole-source query used by analysis helpers. Standard quotient
    helpers are included as a conservative surface even though their libc
    internals may be opaque to UBSan instrumentation.
    """
    source = code or ''
    params = ()
    if fn is not None:
        located = _find_function_definition(source, fn)
        if located is None:
            return False
        parsed = _parse_sig(source, fn)
        if parsed is None:
            return False
        params = parsed[1]
        source = located['blanked'][
            located['body_open'] + 1:located['body_close']
        ]
    try:
        from src.verification.engine import _strip_comments_and_strings
        stripped = _strip_comments_and_strings(source)
    except Exception:
        stripped = source
    stripped = re.sub(r'(?m)^\s*#\s*include\b[^\n]*', '', stripped)
    if fn is not None:
        stripped = _mask_irrelevant_signed_divisions(
            stripped,
            params,
            _resolve_division_param_types(code, params, fn),
        )
    return bool(re.search(
        r'(?<!/)/(?![/*])=?|%=?|\b(?:div|ldiv|lldiv|imaxdiv)\s*\(',
        stripped,
    ))
# Anchor to UBSan's source-location prefix (`file:line[:col]: runtime error: ...`) so a bare
# "runtime error:" the CANDIDATE itself writes to stderr (e.g. a defensive input-validation routine
# logging `fprintf(stderr, "runtime error: n out of range")`, or perror("runtime error")) cannot be
# mistaken for a fired sanitizer trap and falsely convict correct code as a spec-overclaim_overflow.
# Real GCC/Clang UBSan always prefixes the diagnostic with `:<line>:<col>:`; the `:<col>` is optional
# here only so the existing `p.c:1: runtime error:` test fixtures keep matching.
_UBSAN_RUNTIME_RE = re.compile(r':\d+:(?:\d+:)?\s*runtime error:\s*([^\n]+)')


_MAX_UBSAN_DIAGNOSTICS = 64
_MAX_UBSAN_DIAGNOSTIC_BYTES = 120
_MAX_UBSAN_SUMMARY_BYTES = 8192


def _ubsan_runtime_errors(stderr):
    """Return the last bounded set of located UBSan messages in emission order.

    Probe-log diagnostics are appended after captured candidate stderr. Keeping
    the tail prevents a candidate from masking the real sanitizer message with
    a bounded prefix flood of source-shaped decoys.
    """
    errors = deque(maxlen=_MAX_UBSAN_DIAGNOSTICS)
    for match in _UBSAN_RUNTIME_RE.finditer(stderr or ""):
        errors.append(match.group(1)[:_MAX_UBSAN_DIAGNOSTIC_BYTES])
    return tuple(errors)


def _ubsan_runtime_error(stderr):
    """Compatibility summary retaining all bounded located diagnostics."""
    errors = _ubsan_runtime_errors(stderr)
    if not errors:
        return None
    return " | ".join(errors)[:_MAX_UBSAN_SUMMARY_BYTES]


def _is_signed_division_overflow_ubsan(ub_kind):
    """Distinguish MIN/-1 overflow from an unrelated zero denominator."""
    text = (ub_kind or '').casefold()
    return (
        'division' in text
        and 'by -1' in text
        and 'cannot be represented' in text
    ) or (
        'signed min/-1' in text
        and (
            'sigfpe' in text
            or 'candidate execution timed out' in text
        )
    )


def _signed_division_overflow_key(ub_kind):
    """Recover the actual signed width from an exact UBSan diagnostic.

    Constant/constant fallback rows deliberately call the same function once
    per taxonomy width because their operands are not parameters.  The row key
    is therefore only a probe hint; the located runtime diagnostic owns the
    reported boundary identity.
    """
    if not _is_signed_division_overflow_ubsan(ub_kind):
        return None
    text = (ub_kind or '').casefold()
    if str(LONG_MIN) in text or "type 'long" in text:
        return ('long', 'div')
    if str(INT_MIN) in text or "type 'int'" in text:
        return ('int', 'div')
    return None


def _signed_negation_overflow_key(ub_kind):
    """Return the unary-negative boundary key for exact UBSan evidence.

    GCC describes ``-x``, ``abs(x)``, and ``0-x`` as a negation overflow, but
    describes the equivalent ``x * -1`` spelling as multiplication. Both are
    the same shared signed-minimum taxonomy class. Ordinary additive overflow
    (notably ``x - 1``) intentionally matches neither form.
    """
    text = (ub_kind or '').casefold()
    negation = (
        'negation of' in text and 'cannot be represented' in text
    )
    multiply_by_minus_one = (
        'signed integer overflow' in text
        and 'cannot be represented' in text
        and re.search(r'(?:\*\s*-1\b|\b-1\s*\*)', text) is not None
    )
    optimized_affine_negation = (
        'signed integer overflow' in text
        and 'cannot be represented' in text
        and (
            re.search(r'\b1\s*-\s*-2147483647\b', text) is not None
            or re.search(r'\b1\s*-\s*-9223372036854775807\b', text)
            is not None
        )
    )
    if not (negation or multiply_by_minus_one or optimized_affine_negation):
        return None
    if str(LONG_MIN) in text or "type 'long" in text:
        return ('long', 'neg')
    if str(INT_MIN) in text or "type 'int'" in text:
        return ('int', 'neg')
    return None


def _signed_additive_overflow_key(ub_kind):
    """Return the exact signed ``+``/``-`` UBSan boundary identity."""
    for diagnostic in str(ub_kind or '').split(' | '):
        if _signed_negation_overflow_key(diagnostic) is not None:
            continue
        text = diagnostic.casefold()
        if (not re.search(
                r'signed integer overflow:\s*[+\-]?\d+\s*[+\-]\s*'
                r'[+\-]?\d+\s+cannot be represented', text)):
            continue
        if "type 'long" in text:
            return ('long', 'add')
        if "type 'int'" in text:
            return ('int', 'add')
    return None


def _is_additive_profile_key(key):
    return bool(
        isinstance(key, tuple) and len(key) >= 2
        and key[0] in {'int', 'long'} and key[1] == 'pre_rem_add'
    )


def _additive_profile_overflow_key(ub_kind, key):
    """Authenticate additive evidence, including GCC's exact ``x+x`` fold."""
    expected = (
        (key[0], 'add') if _is_additive_profile_key(key) else None
    )
    direct_keys = {
        direct for diagnostic in str(ub_kind or '').split(' | ')
        if (direct := _signed_additive_overflow_key(diagnostic)) is not None
    }
    if direct_keys:
        return expected if expected in direct_keys else None
    if (not _is_additive_profile_key(key) or len(key) != 4
            or key[2] != 'double' or type(key[3]) is not int):
        return None
    value = re.escape(str(key[3]))
    for diagnostic in str(ub_kind or '').split(' | '):
        text = diagnostic.casefold()
        if re.search(
                r'signed integer overflow:\s*' + value + r'\s*\*\s*2\s+'
                r'cannot be represented', text) is None:
            continue
        if key[0] == 'long' and "type 'long" in text:
            return ('long', 'add')
        if key[0] == 'int' and "type 'int'" in text:
            return ('int', 'add')
    return None


# Sanitizer-evasion signature (sp residual HIGH, 2026-07-01; closure (A)). The container F6 probe's log_path
# backstop assumes the log SURVIVES to readback -- but the candidate shares uid 65534 with UBSan on a
# chmod-777 /sbxlog, so a SIGABRT handler can `unlink`/`truncate` its OWN UBSan log before `_exit(0)` and the
# host readback finds nothing -> the overflow is admitted again. NOTE the closure is the LOG-TAMPER screen,
# NOT a signal/freopen screen (those false-reject legit signal-handling samples, per sp): once the candidate
# cannot delete the log, the SIGABRT handler is HARMLESS -- UBSan wrote the diagnostic before aborting and it
# survives to readback. So screen only the source-visible tamper/derivation: any reference to the private
# probe mount (/sbxlog) or the sanitizer's option env (UBSAN_OPTIONS), or a file-op against the ubsan log. A
# benign computational sample has ZERO reason to name any of these. Heuristic defense-in-depth also decodes
# simple C byte-array strings so char-arithmetic spellings of /sbxlog or ubsan.* fail closed.
_SANITIZER_EVASION_MOUNT_RE = re.compile(r'/sbxlog\b|\bUBSAN_OPTIONS\b')
# The op-list covers two evasion mechanisms: DELETE/hide (unlink/truncate/rename/...) and DENY-READ
# (chmod/fchmod/chown/fchown -- sp closure-(A) follow-up 2026-07-03). The latter leaves the log ON DISK,
# so "cannot be deleted" holds, but a non-root worker's readback open() gets PermissionError -> empty ->
# fail-open admit. Same false-reject-free rationale: no legit sample chmod/chowns the sanitizer log.
_SANITIZER_EVASION_OPS = (
    r'unlink|unlinkat|remove|truncate|truncate64|rename|renameat|open|open64|openat|opendir|scandir|chdir'
    r'|chmod|fchmod|fchmodat|chown|fchown|lchown|fchownat')
_SANITIZER_EVASION_LOG_RE = re.compile(
    r'\b(?:' + _SANITIZER_EVASION_OPS + r')'
    r'\s*\([^;{}]*ubsan')
_SANITIZER_EVASION_FILEOP_RE = re.compile(
    r'\b(?:' + _SANITIZER_EVASION_OPS + r')\s*\(')


def _decoded_c_byte_strings(src):
    """Best-effort decode of simple C byte-array strings used to hide probe internals."""
    out = []
    for m in re.finditer(r'\{([^{};]{3,400})\}', src or ""):
        vals = []
        for tok in m.group(1).split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                if tok.startswith(("'", '"')):
                    v = ord(tok.strip("'\"")[0])
                else:
                    v = int(tok, 0)
            except (ValueError, IndexError):
                vals = []
                break
            if v == 0:
                break
            if not 0 <= v <= 255:
                vals = []
                break
            vals.append(v)
        if vals:
            try:
                out.append(bytes(vals).decode("latin1"))
            except ValueError:
                pass
    # Also recover the common statement-at-a-time spelling:
    # ``path[0]=47; path[1]=112; ...``. Keep this deliberately bounded and
    # literal-only; it is an integrity screen, not a C evaluator.
    indexed = {}
    assignment = re.compile(
        r'\b([A-Za-z_]\w*)\s*\[\s*(\d{1,3})\s*\]\s*=\s*'
        r'(0[xX][0-9A-Fa-f]+|[0-9]+|\'(?:[^\'\\]|\\.)\')\s*;'
    )
    for match in assignment.finditer(src or ''):
        name, index_text, value_text = match.groups()
        try:
            if value_text.startswith("'"):
                decoded_value = ast.literal_eval(value_text)
                value = ord(decoded_value)
            else:
                value = int(value_text, 0)
        except (SyntaxError, ValueError, TypeError):
            continue
        if 0 <= value <= 255:
            indexed.setdefault(name, {})[int(index_text)] = value
    for values in indexed.values():
        if 0 not in values:
            continue
        raw = []
        for index in range(min(400, max(values) + 1)):
            if index not in values or values[index] == 0:
                break
            raw.append(values[index])
        if len(raw) >= 3:
            out.append(bytes(raw).decode('latin1'))
    return out


def _collapse_adjacent_c_strings(src):
    """Join C adjacent string-literal concatenation so a split token rejoins (codex#14).

    ``"UB" "SAN_OPTIONS"`` -> ``"UBSAN_OPTIONS"``. Applied repeatedly to handle 3+ way splits.
    Best-effort source screen (not a full C tokenizer): only collapses simple `"..." "..."` runs
    separated by whitespace, which is the concrete evasion the audit named.
    """
    if not src:
        return ""
    pattern = re.compile(r'"([^"\\]*)"\s*"([^"\\]*)"')
    prev = None
    out = src
    # Iterate to a fixed point so a chain of N adjacent literals fully collapses.
    while out != prev:
        prev = out
        out = pattern.sub(r'"\1\2"', out)
    return out


def _has_sanitizer_evasion(code):
    """Return a short reason string if `code` shows the F6 sanitizer-log-tamper signature (references the
    private /sbxlog mount or UBSAN_OPTIONS, or a literal/computed file-op against the ubsan log), else None.
    Fail-CLOSED direction: a hit convicts the sample (a false hit only over-rejects an anomalous sample that
    names our private probe internals; it never admits a wrong one). Deliberately does NOT screen signal/freopen
    -- those are legitimate in real samples and, once the log can't be deleted, harmless to the probe."""
    src = code or ""
    decoded = "\n".join(_decoded_c_byte_strings(src))
    # codex#14: C adjacent string-literal concatenation ("UB" "SAN_OPTIONS") splits the sensitive
    # token across two literals so the regex misses it. Collapse adjacent literals (the compiler joins
    # them anyway) and add the result to the haystack so a split spelling rejoins before matching.
    joined = _collapse_adjacent_c_strings(src)
    haystack = src + "\n" + decoded + "\n" + joined
    if _SANITIZER_EVASION_MOUNT_RE.search(haystack):
        return "references the forced-edge probe internals (/sbxlog mount or UBSAN_OPTIONS env)"
    if _SANITIZER_EVASION_LOG_RE.search(haystack):
        return "tampers with the UBSan forced-edge log (unlink/truncate/open/chmod/chown of the sanitizer log)"
    if "ubsan" in decoded and _SANITIZER_EVASION_FILEOP_RE.search(src):
        return "tampers with the UBSan forced-edge log (computed sanitizer log path)"
    return None


def _split_top_level_params(text):
    """Split a C parameter list without breaking nested declarators/bounds."""
    parts = []
    start = 0
    parens = brackets = braces = 0
    quote = None
    escaped = False
    for index, char in enumerate(text):
        if quote is not None:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in "'\"":
            quote = char
        elif char == '(':
            parens += 1
        elif char == ')':
            parens = max(0, parens - 1)
        elif char == '[':
            brackets += 1
        elif char == ']':
            brackets = max(0, brackets - 1)
        elif char == '{':
            braces += 1
        elif char == '}':
            braces = max(0, braces - 1)
        elif char == ',' and not (parens or brackets or braces):
            parts.append(text[start:index])
            start = index + 1
    parts.append(text[start:])
    return parts


@lru_cache(maxsize=16)
def _blanked_code(code):
    try:
        from src.verification.engine import blank_noncode
        return blank_noncode(code or '')
    except Exception:
        return code or ''


@lru_cache(maxsize=2048)
def _find_function_definition(code, fn):
    """Locate one real function definition with balanced parameter/body spans."""
    blanked = _blanked_code(code or '')
    header = re.compile(
        r'([A-Za-z_][\w \t\*]*?)\s*\b' + re.escape(fn) + r'\s*\('
    )
    for candidate in header.finditer(blanked):
        open_paren = candidate.end() - 1
        depth = 1
        index = open_paren + 1
        while index < len(blanked) and depth:
            depth += (blanked[index] == '(') - (blanked[index] == ')')
            index += 1
        if depth:
            continue
        close_paren = index - 1
        after = index
        while after < len(blanked) and blanked[after].isspace():
            after += 1
        if after >= len(blanked) or blanked[after] != '{':
            continue
        body_open = after
        depth = 1
        index = body_open + 1
        while index < len(blanked) and depth:
            depth += (blanked[index] == '{') - (blanked[index] == '}')
            index += 1
        body_close = index - 1 if depth == 0 else len(blanked)
        return {
            'blanked': blanked,
            'match': candidate,
            'open_paren': open_paren,
            'close_paren': close_paren,
            'body_open': body_open,
            'body_close': body_close,
        }
    return None


@lru_cache(maxsize=2048)
def _parse_sig(code, fn):
    located = _find_function_definition(code, fn)
    if located is None:
        return None
    match = located['match']
    close = located['close_paren']
    ret = match.group(1).strip()
    param_text = code[match.end():close]
    raw = [
        p.strip() for p in _split_top_level_params(param_text)
        if p.strip() and p.strip() != 'void'
    ]
    params = []
    for p in raw:
        pointer_array = re.match(
            r'^(.*?)\(\s*\*\s*([A-Za-z_]\w*)\s*\)'
            r'(\s*(?:\[[^]]*\]\s*)+)$',
            p,
            re.S,
        )
        if pointer_array:
            prefix, name, suffix = pointer_array.groups()
            params.append((f'{prefix.strip()} (*){suffix.strip()}', name))
            continue
        function_pointer = re.match(
            r'^(.*?)\(\s*\*\s*([A-Za-z_]\w*)\s*\)(\s*\(.*\))$',
            p,
            re.S,
        )
        if function_pointer:
            prefix, name, suffix = function_pointer.groups()
            params.append((f'{prefix.strip()} (*){suffix.strip()}', name))
            continue
        array_pm = re.match(
            r'(.+?)\b([A-Za-z_]\w*)\s*((?:\[[^]]*\]\s*)+)$', p
        )
        if array_pm:
            base, name, dimensions = array_pm.groups()
            params.append((f'{base.strip()} {dimensions.strip()}', name))
            continue
        pm = re.match(r'(.*?[ \*])([A-Za-z_]\w*)\s*$', p)
        params.append((pm.group(1).strip(), pm.group(2)) if pm else (p, None))
    return ret, params


_MAX_REACHABLE_DIVISION_STATES = 64
_MAX_REACHABLE_MAPPING_EXPRESSION_BYTES = 4096
_MAX_REACHABLE_MAPPING_TOTAL_BYTES = 65536
_MAX_DEFINED_FUNCTIONS = 128


def _defined_function_names(code):
    """Return source-defined function names in first-definition order."""
    blanked = _blanked_code(code or '')
    parens = {}
    stack = []
    for index, char in enumerate(blanked):
        if char == '(':
            stack.append(index)
        elif char == ')' and stack:
            parens[stack.pop()] = index
    names = []
    for match in re.finditer(r'\b([A-Za-z_]\w*)\s*\(', blanked):
        name = match.group(1)
        if name in names or name in {
                'if', 'for', 'while', 'switch', 'sizeof', '_Alignof',
                '_Generic', '_Static_assert'}:
            continue
        open_paren = blanked.find('(', match.start())
        close_paren = parens.get(open_paren)
        if close_paren is None:
            continue
        after = close_paren + 1
        while after < len(blanked) and blanked[after].isspace():
            after += 1
        if after < len(blanked) and blanked[after] == '{':
            names.append(name)
    return tuple(names)


def _function_body(code, fn):
    located = _find_function_definition(code or '', fn)
    if located is None:
        return None
    return located['blanked'][
        located['body_open'] + 1:located['body_close']
    ]


def _simple_scalar_typedefs(code):
    """Return bounded file-scope scalar typedef spellings for syntax scans."""
    aliases = {}
    for match in re.finditer(
            r'\btypedef\s+(?P<base>[^;{}()*,=\[\]]+?)\s+'
            r'(?P<alias>[A-Za-z_]\w*)\s*;',
            code or ''):
        base = match.group('base').strip()
        expanded = base
        for token in set(re.findall(r'[A-Za-z_]\w*', expanded)):
            target = aliases.get(token)
            if target is not None:
                expanded = re.sub(
                    r'\b' + re.escape(token) + r'\b', target, expanded
                )
        if (_is_scalar_int(expanded) or _type_is_nonintegral(expanded)
                or re.fullmatch(
                    r'(?:(?:const|volatile)\s+)*'
                    r'(?:struct|union|enum)\s+[A-Za-z_]\w*', expanded
                )):
            aliases[match.group('alias')] = expanded
    for match in re.finditer(
            r'\btypedef\s+_Atomic\s*\(\s*(?P<base>[^;{}()]+)\s*\)'
            r'\s+(?P<alias>[A-Za-z_]\w*)\s*;', code or ''):
        aliases[match.group('alias')] = (
            '_Atomic(' + match.group('base').strip() + ')'
        )
    return aliases


def _blank_unevaluated_expressions(
        source, *, typedefs=None, identifier_types=None):
    """Blank nonexecuting C11 operands while retaining evaluated VLA bounds."""
    text = source or ''
    blanked = list(text)
    typedefs = dict(typedefs or {})
    identifier_types = dict(identifier_types or {})
    aliases = '|'.join(
        re.escape(name) for name in sorted(typedefs, key=len, reverse=True)
    )
    builtin = (
        r'void|char|short|int|long|signed|unsigned|float|double|_Bool'
        r'|struct\s+[A-Za-z_]\w*|union\s+[A-Za-z_]\w*'
        r'|enum\s+[A-Za-z_]\w*|u?int(?:_least|_fast)?\d+_t'
        r'|u?intmax_t|u?intptr_t|ptrdiff_t|size_t|ssize_t'
    )
    if aliases:
        builtin += '|' + aliases
    type_prefix = re.compile(
        r'^\s*(?:(?:const|volatile|restrict|_Atomic)\s+)*'
        r'(?:_Atomic\s*\(\s*(?:' + builtin + r')\s*\)'
        r'|(?:' + builtin + r')\b)'
    )

    paren_pairs = {}
    paren_stack = []
    excessive_nesting = False
    for index, char in enumerate(text):
        if char == '(':
            paren_stack.append(index)
            excessive_nesting |= len(paren_stack) > 256
        elif char == ')' and paren_stack:
            paren_pairs[paren_stack.pop()] = index + 1

    def matching_paren(open_paren):
        return paren_pairs.get(open_paren)

    def top_level_spans(fragment, delimiter=','):
        spans = []
        start = 0
        round_depth = square_depth = brace_depth = 0
        for index, char in enumerate(fragment):
            round_depth += (char == '(') - (char == ')')
            square_depth += (char == '[') - (char == ']')
            brace_depth += (char == '{') - (char == '}')
            if (char == delimiter and round_depth == 0
                    and square_depth == 0 and brace_depth == 0):
                spans.append((start, index))
                start = index + 1
        spans.append((start, len(fragment)))
        return spans

    def canonical_type(type_text):
        expanded = type_text or ''
        for alias, target in typedefs.items():
            expanded = re.sub(
                r'\b' + re.escape(alias) + r'\b', target, expanded
            )
        tokens = {
            token.casefold()
            for token in re.findall(r'[A-Za-z_]\w*', expanded)
        }
        if tokens == {'_bool'}:
            return '_Bool'
        if 'double' in tokens:
            return 'long double' if 'long' in tokens else 'double'
        if 'float' in tokens:
            return 'float'
        if not _is_scalar_int(expanded):
            return None
        unsigned = _type_is_unsigned_integer(expanded)
        long_count = len(re.findall(r'\blong\b', expanded))
        if long_count >= 2:
            return 'unsigned long long' if unsigned else 'long long'
        if tokens & {'int64_t', 'uint64_t', 'int_least64_t',
                     'uint_least64_t'}:
            return 'unsigned long' if unsigned else 'long'
        if _is_long_scalar(expanded):
            return 'unsigned long' if unsigned else 'long'
        if tokens & {'short', 'int16_t', 'uint16_t',
                     'int_least16_t', 'uint_least16_t'}:
            return 'unsigned short' if unsigned else 'short'
        if tokens & {'char', 'int8_t', 'uint8_t',
                     'int_least8_t', 'uint_least8_t',
                     'int_fast8_t', 'uint_fast8_t'}:
            if unsigned:
                return 'unsigned char'
            return 'signed char' if 'signed' in tokens or tokens & {
                'int8_t', 'int_least8_t', 'int_fast8_t'} else 'char'
        if tokens & {'int32_t', 'uint32_t', 'int_least32_t',
                     'uint_least32_t'}:
            return 'unsigned int' if unsigned else 'int'
        return 'unsigned int' if unsigned else 'int'

    def controlling_type(fragment):
        source_text = _strip_operand_edges(fragment)
        integer = re.fullmatch(
            r'(?P<sign>[+\-]?)(?P<value>0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
            r'(?P<suffix>[uUlL]*)', source_text,
        )
        if integer is not None:
            literal = integer.group('value')
            base = 16 if literal.casefold().startswith('0x') else (
                8 if len(literal) > 1 and literal.startswith('0') else 10
            )
            value = int(literal, base)
            suffix = integer.group('suffix').casefold()
            unsigned = 'u' in suffix
            long_count = suffix.count('l')
            if long_count >= 2:
                return 'unsigned long long' if unsigned else 'long long'
            if long_count == 1:
                return 'unsigned long' if unsigned else 'long'
            if unsigned:
                return 'unsigned int' if value <= _UINT_MAX else (
                    'unsigned long' if value <= _ULONG_MAX else None
                )
            if base == 10:
                return 'int' if value <= INT_MAX else (
                    'long' if value <= LONG_MAX else None
                )
            if value <= INT_MAX:
                return 'int'
            if value <= _UINT_MAX:
                return 'unsigned int'
            return 'long' if value <= LONG_MAX else (
                'unsigned long' if value <= _ULONG_MAX else None
            )
        if re.fullmatch(
                r'[+\-]?(?:\d+\.\d*|\.\d+|\d+[eE][+\-]?\d+)'
                r'(?:[fFlL])?', source_text):
            return 'float' if source_text.casefold().endswith('f') else (
                'long double' if source_text.casefold().endswith('l')
                else 'double'
            )
        whole_cast = re.fullmatch(
            r'\s*\(\s*(?P<type>[^()]+)\s*\)\s*'
            r'(?:[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+|\d+)'
            r'(?:[uUlL]+)?|\([^()]*\))\s*',
            source_text,
        )
        if whole_cast is not None:
            cast_type = typedefs.get(
                whole_cast.group('type').strip(), whole_cast.group('type')
            )
            canonical = canonical_type(cast_type)
            if canonical is not None:
                return canonical
        direct_match = re.fullmatch(r'[A-Za-z_]\w*', source_text)
        direct = direct_match.group(0) if direct_match is not None else None
        if direct in identifier_types:
            return canonical_type(identifier_types[direct])
        # Operator result typing needs a complete promotions/UAC model
        # (comparisons and logical operators always produce int).  Unknown
        # controllers retain every association expression fail-closed.
        return None

    constructs = []
    for keyword in re.finditer(
            r'\b(?P<name>sizeof|_Alignof|_Generic)\b\s*\(', text):
        open_paren = text.find('(', keyword.start())
        end = matching_paren(open_paren)
        if end is None:
            continue
        constructs.append((keyword, open_paren, end))

    # Excessive nesting/construct counts stay visible to downstream lexical
    # gates instead of consuming quadratic time or accidentally clearing code.
    if excessive_nesting or len(constructs) > 256:
        return _UNEVALUATED_PROJECTION_GAP_MARKER

    # Project inner constructs first.  An enclosing unevaluated context then
    # dominates them, while an evaluated VLA/selected arm preserves the
    # already-projected inner slice instead of restoring raw source text.
    for keyword, open_paren, end in reversed(constructs):
        inner_start = open_paren + 1
        inner = text[inner_start:end - 1]
        name = keyword.group('name')
        if name == '_Generic':
            parts = top_level_spans(inner)
            if len(parts) < 2:
                blanked[keyword.start():end] = ' ' * (end - keyword.start())
                continue
            selected = None
            default = None
            wanted = controlling_type(inner[parts[0][0]:parts[0][1]])
            alternatives = []
            for part_start, part_end in parts[1:]:
                part = inner[part_start:part_end]
                colon_spans = top_level_spans(part, ':')
                if len(colon_spans) != 2:
                    continue
                label_start, label_end = colon_spans[0]
                value_start, value_end = colon_spans[1]
                label = part[label_start:label_end].strip()
                absolute = (
                    inner_start + part_start + value_start,
                    inner_start + part_start + value_end,
                )
                alternatives.append(absolute)
                if label == 'default':
                    default = absolute
                elif wanted is not None and canonical_type(label) == wanted:
                    selected = absolute
            keep = (
                ((selected or default),)
                if wanted is not None and (selected or default) is not None
                else tuple(alternatives)
            )
            snapshots = [
                (keep_start, keep_end, blanked[keep_start:keep_end])
                for keep_start, keep_end in keep
            ]
            blanked[keyword.start():end] = ' ' * (end - keyword.start())
            for keep_start, keep_end, snapshot in snapshots:
                blanked[keep_start:keep_end] = snapshot
            continue

        embedded_type = re.search(
            r'\(\s*(?:_Atomic\s*\(\s*(?:' + builtin + r')\s*\)'
            r'|(?:' + builtin + r')\b)[^;{}]*\[',
            inner,
        )
        if (name != 'sizeof'
                or (type_prefix.match(inner) is None
                    and embedded_type is None)):
            blanked[keyword.start():end] = ' ' * (end - keyword.start())
            continue
        # Only VLA bound expressions are evaluated inside ``sizeof(type)``.
        keep = []
        stack = []
        for relative, char in enumerate(inner):
            if char == '[':
                stack.append(relative)
            elif char == ']' and stack:
                bracket = stack.pop()
                keep_start = inner_start + bracket + 1
                keep_end = inner_start + relative
                keep.append((keep_start, keep_end))
        snapshots = [
            (keep_start, keep_end, blanked[keep_start:keep_end])
            for keep_start, keep_end in keep
        ]
        blanked[keyword.start():end] = ' ' * (end - keyword.start())
        for keep_start, keep_end, snapshot in snapshots:
            blanked[keep_start:keep_end] = snapshot

    for keyword in re.finditer(r'\bsizeof\b(?!\s*\()', text):
        operand_start = keyword.end()
        while operand_start < len(text) and text[operand_start].isspace():
            operand_start += 1
        operand = _right_operand_fragment(text, operand_start)
        if operand:
            end = operand_start + len(operand)
            blanked[keyword.start():end] = ' ' * (end - keyword.start())
    return ''.join(blanked)


def _evaluated_function_body(code, fn, params=None):
    """Return a length-preserving projection of expressions C can execute."""
    body = _function_body(code, fn)
    if body is None:
        return None
    if params is None:
        parsed = _parse_sig(code, fn)
        params = parsed[1] if parsed is not None else ()
    resolved = _resolve_division_param_types(code, params, fn)
    return _blank_unevaluated_expressions(
        body,
        typedefs=_simple_scalar_typedefs(code),
        identifier_types={
            name: resolved_type
            for (_param_type, name), resolved_type in zip(params, resolved)
            if name
        },
    )


def _evaluated_parameter_bound_expressions(params):
    """Project VLA declarator bounds evaluated on function entry."""
    bounds = []
    for param_type, _name in params or ():
        for match in re.finditer(r'\[([^]]+)\]', param_type or ''):
            expression = match.group(1).strip()
            if expression and expression not in bounds:
                bounds.append(expression)
    return ';'.join(bounds)


def _finite_defined_function_targets(
        expression, defined_names, aliases=None):
    """Resolve a bounded direct/null/conditional function-pointer value."""
    aliases = aliases or {}
    source = _strip_operand_edges(expression or '')
    while True:
        stripped = re.sub(r'^\s*[&*]\s*', '', source, count=1)
        stripped = _strip_operand_edges(stripped)
        if stripped == source:
            break
        source = stripped
    direct = re.fullmatch(r'([A-Za-z_]\w*)', source)
    if direct is not None:
        name = direct.group(1)
        if name in aliases:
            return tuple(aliases[name])
        if name in defined_names:
            return (name,)
    if re.fullmatch(r'(?:0|NULL)', source):
        return ()
    conditional = re.fullmatch(
        r'[^?;]+\?(?P<true>[^:]+):(?P<false>[^?:]+)',
        source,
    )
    if conditional is not None:
        targets = []
        for arm in (conditional.group('true'), conditional.group('false')):
            resolved = _finite_defined_function_targets(
                arm, defined_names, aliases
            )
            if resolved is None:
                return None
            targets.extend(resolved)
        return tuple(dict.fromkeys(targets))
    aggregate = re.fullmatch(
        r'([A-Za-z_]\w*)'
        r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|(?:\s*\[[^]]*\]))+',
        source,
    )
    if aggregate is not None and aggregate.group(1) in aliases:
        return tuple(aliases[aggregate.group(1)])
    return None


def _local_defined_function_aliases(
        body, defined_names, relevant_names=None, scope=None):
    """Resolve finite called function-pointer bindings to defined helpers."""
    if not defined_names:
        return {}, ()
    relevant_names = (
        frozenset(defined_names)
        if relevant_names is None else frozenset(relevant_names)
    )
    assignment_scope = scope if scope is not None else body
    assignments = {}
    assignment_capacity_exceeded = False
    for statement_match in re.finditer(r'[^;]+;', assignment_scope or ''):
        statement = statement_match.group(0)
        assignment = re.search(
            r'(?<![=!<>])=(?!=)(?P<rhs>.*);', statement, re.S
        )
        if assignment is None:
            continue
        lhs = statement[:assignment.start()]
        explicit = re.search(r'\(\s*\*\s*([A-Za-z_]\w*)', lhs)
        if explicit is not None:
            name = explicit.group(1)
        else:
            member = re.search(
                r'([A-Za-z_]\w*)\s*(?:\.|->)\s*[A-Za-z_]\w*\s*$', lhs
            )
            indexed = re.search(r'([A-Za-z_]\w*)\s*\[[^]]*\]\s*$', lhs)
            if member is not None or indexed is not None:
                name = (member or indexed).group(1)
            else:
                identifiers = re.findall(r'\b([A-Za-z_]\w*)\b', lhs)
                if not identifiers:
                    continue
                name = identifiers[-1]
        assignments.setdefault(name, []).append(
            assignment.group('rhs').strip()
        )
        if len(assignments) > 128:
            assignment_capacity_exceeded = True
            break

    called = {
        name for name in re.findall(r'\b([A-Za-z_]\w*)\s*\(', body or '')
        if name not in {
            'if', 'for', 'while', 'switch', 'sizeof', '_Alignof', '_Generic',
            'return',
        }
    }
    for designator in re.finditer(
            r'\((?P<value>[^()]*)\)\s*\(', body or ''):
        called.update(re.findall(r'\b([A-Za-z_]\w*)\b',
                                 designator.group('value')))

    bindings = {}
    unresolved = set(assignments)
    for _round in range(min(128, len(assignments) + 1)):
        changed = False
        for name in tuple(unresolved):
            targets = []
            complete = True
            for expression in assignments[name]:
                resolved = _finite_defined_function_targets(
                    expression, defined_names, bindings
                )
                if resolved is None:
                    # Aggregate initializers are finite target lists even
                    # though braces are not scalar pointer syntax.
                    if expression.lstrip().startswith('{'):
                        referenced = [
                            item for item in re.findall(
                                r'\b([A-Za-z_]\w*)\b', expression
                            ) if item in defined_names or item in bindings
                        ]
                        if referenced:
                            for item in referenced:
                                targets.extend(bindings.get(item, (item,)))
                            continue
                    complete = False
                    break
                targets.extend(resolved)
            if complete and targets:
                bindings[name] = tuple(dict.fromkeys(targets))
                unresolved.remove(name)
                changed = True
        if not changed:
            break

    gaps = []
    if assignment_capacity_exceeded and called:
        gaps.append('function-pointer assignment capacity exceeded')
    for alias in sorted(called & set(assignments)):
        if alias in bindings:
            continue
        referenced = {
            name for expression in assignments[alias]
            for name in re.findall(r'\b([A-Za-z_]\w*)\b', expression)
        }
        if (referenced & relevant_names
                or any(name in bindings and set(bindings[name]) & relevant_names
                       for name in referenced)):
            gaps.append(
                f'unresolved function-pointer helper dispatch {alias}'
            )
    return bindings, tuple(dict.fromkeys(gaps))


def _direct_defined_calls(body, defined_names, aliases=None):
    """Yield balanced direct calls to source-defined functions."""
    calls = []
    aliases = aliases or {}
    seen = set()

    def append_call(offset, name, open_paren):
        depth = 1
        index = open_paren + 1
        while index < len(body) and depth:
            depth += (body[index] == '(') - (body[index] == ')')
            index += 1
        key = (offset, name, open_paren)
        if key in seen:
            return
        seen.add(key)
        if depth:
            calls.append((offset, name, None))
            return
        arguments = [
            argument.strip()
            for argument in _split_top_level_params(
                body[open_paren + 1:index - 1]
            )
        ]
        calls.append((offset, name, arguments))

    # Any balanced parenthesized finite designator is an ordinary call:
    # singleton wrappers, nested ``(*&h)``, finite conditionals, and resolved
    # aggregate/alias objects all retain the actual outer arguments.
    for call_open, char in enumerate(body or ''):
        if char != '(':
            continue
        cursor = call_open
        while cursor and body[cursor - 1].isspace():
            cursor -= 1
        if not cursor or body[cursor - 1] != ')':
            continue
        close = cursor - 1
        depth = 0
        designator_open = None
        for index in range(close, -1, -1):
            depth += (body[index] == ')') - (body[index] == '(')
            if depth == 0:
                designator_open = index
                break
        if designator_open is None:
            continue
        targets = _finite_defined_function_targets(
            body[designator_open:close + 1], defined_names, aliases
        )
        depth = 1
        after_call = call_open + 1
        while after_call < len(body) and depth:
            depth += (body[after_call] == '(') - (body[after_call] == ')')
            after_call += 1
        cursor = after_call
        while cursor < len(body) and body[cursor].isspace():
            cursor += 1
        if cursor < len(body) and body[cursor] == '=':
            continue
        for name in targets or ():
            append_call(designator_open, name, call_open)

    for match in re.finditer(r'\b([A-Za-z_]\w*)\s*\(', body or ''):
        called_name = match.group(1)
        resolved = aliases.get(called_name)
        if resolved is None:
            resolved = (called_name,) if called_name in defined_names else ()
        if isinstance(resolved, str):
            resolved = (resolved,)
        if not resolved:
            continue
        open_paren = match.end() - 1
        for name in resolved:
            append_call(match.start(), name, open_paren)
    return calls


def _file_scope_object_text(code, defined_names):
    """Blank function bodies while retaining file-scope object initializers."""
    try:
        from src.verification.engine import blank_noncode
        projected = list(blank_noncode(code or ''))
    except Exception:
        projected = list(code or '')
    for name in defined_names:
        located = _find_function_definition(code or '', name)
        if located is None:
            continue
        start = located['body_open'] + 1
        end = located['body_close']
        projected[start:end] = ' ' * (end - start)
    return ''.join(projected)


def _local_object_declaration(body, name):
    """Whether ``name`` is declared as an object in this function body."""
    escaped = re.escape(name)
    declaration = (
        r'(?:^|[;{}])\s*'
        r'(?!(?:break|case|continue|goto|return)\b)'
        r'(?:(?:auto|const|register|restrict|static|volatile|_Atomic)\s+)*'
        r'(?:(?:struct|union|enum)\s+[A-Za-z_]\w*|[A-Za-z_]\w*)'
        r'(?:\s+(?:const|restrict|volatile|_Atomic))*\s+'
        r'(?:\*\s*(?:const|restrict|volatile|_Atomic)?\s*)*'
        + escaped + r'\b(?:\s*\[[^;{}]*\])?\s*(?:[=;])'
    )
    direct_pointer = (
        r'(?:^|[;{}])\s*'
        r'(?!(?:break|case|continue|goto|return)\b)'
        r'(?:(?:auto|const|register|restrict|static|volatile|_Atomic)\s+)*'
        r'(?:(?:struct|union|enum)\s+[A-Za-z_]\w*|[A-Za-z_]\w*)'
        r'(?:\s+(?:const|restrict|volatile|_Atomic))*\s*'
        r'\(\s*\*\s*'
        r'(?:(?:const|restrict|volatile|_Atomic)\s+)*'
        + escaped + r'\b[^;{}]*\)\s*\([^;{}]*\)\s*(?:[=;])'
    )
    return bool(
        re.search(declaration, body or '', re.S)
        or re.search(direct_pointer, body or '', re.S)
    )


def _callback_value_dependencies(expression, function_pointer_members=()):
    """Identifiers whose value can remain a callback in one C expression."""
    source = _strip_operand_edges(expression or '')
    if (not source or re.match(
            r'^(?:sizeof|_Alignof)\b', source)):
        return set()
    generic = re.match(r'^_Generic\s*\(', source)
    if generic is not None:
        open_paren = source.find('(', generic.start())
        depth = 1
        close_paren = open_paren + 1
        while close_paren < len(source) and depth:
            depth += (source[close_paren] == '(') - (
                source[close_paren] == ')'
            )
            close_paren += 1
        if not depth:
            parts = _split_top_level_params(
                source[open_paren + 1:close_paren - 1]
            )
            dependencies = set()
            # The controlling expression is unevaluated.  Any association can
            # be selected from syntax alone, so retain callback values from
            # association expressions while excluding the control operand.
            for association in parts[1:]:
                nested = 0
                colon = None
                for index, char in enumerate(association):
                    if char in '([{':
                        nested += 1
                    elif char in ')]}':
                        nested = max(0, nested - 1)
                    elif char == ':' and not nested:
                        colon = index
                        break
                if colon is not None:
                    dependencies.update(_callback_value_dependencies(
                        association[colon + 1:], function_pointer_members
                    ))
            return dependencies
    terminal_member = re.search(
        r'(?:\.|->)\s*([A-Za-z_]\w*)\s*(?:\[[^]]*\]\s*)*$', source
    )
    if (terminal_member is not None
            and terminal_member.group(1) not in set(function_pointer_members)):
        return set()
    depth = 0
    question = None
    commas = []
    for index, char in enumerate(source):
        if char in '([{':
            depth += 1
        elif char in ')]}':
            depth = max(0, depth - 1)
        elif depth == 0 and char == '?' and question is None:
            question = index
        elif depth == 0 and char == ',':
            commas.append(index)
    if question is not None:
        depth = 0
        nested = 0
        colon = None
        for index in range(question + 1, len(source)):
            char = source[index]
            if char in '([{':
                depth += 1
            elif char in ')]}':
                depth = max(0, depth - 1)
            elif depth == 0 and char == '?':
                nested += 1
            elif depth == 0 and char == ':':
                if nested:
                    nested -= 1
                else:
                    colon = index
                    break
        if colon is not None:
            return (
                _callback_value_dependencies(
                    source[question + 1:colon], function_pointer_members
                )
                | _callback_value_dependencies(
                    source[colon + 1:], function_pointer_members
                )
            )
    if commas:
        return _callback_value_dependencies(
            source[commas[-1] + 1:], function_pointer_members
        )
    projected = []
    depth = 0
    for char in source:
        if char in '([{':
            depth += 1
            projected.append(' ')
        elif char in ')]}':
            projected.append(' ')
            depth = max(0, depth - 1)
        else:
            projected.append(char if depth == 0 else ' ')
    scalar_surface = ''.join(projected)
    if (re.search(r'(?:==|!=|<=|>=|&&|\|\|)', source)
            or re.match(r'^!\s*(?!=)', source)
            or re.search(
                r'[A-Za-z_0-9)\]]\s*'
                r'(?:\+(?!\+)|-(?![->])|\*(?!\*)|/|%|&(?!&)|'
                r'\|(?!\|)|\^|<<|>>|<(?![<=])|>(?!=))',
                scalar_surface,
            )):
        return set()
    return set(re.findall(r'\b[A-Za-z_]\w*\b', source))


def _call_designator_dependencies(body):
    """Return every identifier that can contribute to a call designator.

    Work from each candidate argument-list opener and reuse the balanced left
    operand parser.  This covers ordinary identifiers as well as casts,
    dereferences, conditionals, comma expressions, members, returned
    aggregates, and compound literals without maintaining a second set of
    call-shape regular expressions.
    """
    dependencies = set()
    source = body or ''
    ignored = {
        'if', 'for', 'while', 'switch', 'sizeof', '_Alignof', '_Generic',
        'return',
    }
    for call_open, char in enumerate(source):
        if char != '(':
            continue
        designator = _left_operand_fragment(source, call_open).strip()
        if not designator or designator in ignored:
            continue
        # The general left-operand parser intentionally keeps simple member
        # recovery cheap.  Recover a balanced parenthesized base here so
        # ``(&((struct V){fp}))->call(...)`` is treated like every other call
        # designator instead of collapsing to the terminal field name.
        if re.fullmatch(r'[A-Za-z_]\w*', designator):
            member = re.search(
                r'(?:\.|->)\s*' + re.escape(designator) + r'\s*$',
                source[:call_open],
            )
            if member is not None:
                base = _left_operand_fragment(source, member.start()).strip()
                if base:
                    designator = base + source[member.start():call_open]
        names = re.findall(r'\b[A-Za-z_]\w*\b', designator)
        if len(names) == 1 and names[0] in ignored:
            continue
        statement_start = max(
            source.rfind(';', 0, call_open),
            source.rfind('{', 0, call_open),
            source.rfind('}', 0, call_open),
        ) + 1
        statement_end = source.find(';', call_open)
        statement = source[
            statement_start:(len(source) if statement_end < 0
                             else statement_end + 1)
        ]
        # A function-pointer declarator has the same ``(*name)(...)`` token
        # shape as an indirect call.  It is not executable.  Calls made by a
        # previously declared local appear in a different statement and are
        # retained.
        if any(_local_object_declaration(statement, name) for name in names):
            continue
        dependencies.update(names)
    return dependencies


def _call_open_in_function_pointer_declaration(source, call_open):
    """Whether ``call_open`` is syntax inside a local fp declarator."""
    statement_start = max(
        source.rfind(';', 0, call_open),
        source.rfind('{', 0, call_open),
        source.rfind('}', 0, call_open),
    ) + 1
    statement_end = source.find(';', call_open)
    statement = source[
        statement_start:(len(source) if statement_end < 0
                         else statement_end + 1)
    ]
    relative_open = call_open - statement_start
    assignment = re.search(r'(?<![=!<>])=(?!=)', statement)
    if assignment is not None and relative_open > assignment.start():
        return False
    explicit = re.search(
        r'\(\s*\*\s*(?:(?:const|restrict|volatile|_Atomic)\s+)*'
        r'([A-Za-z_]\w*)',
        statement,
    )
    return bool(
        explicit is not None
        and _local_object_declaration(statement, explicit.group(1))
    )


def _top_level_statement_spans(source):
    """Yield semicolon-terminated file-scope statements with exact spans."""
    start = 0
    paren = bracket = brace = 0
    for index, char in enumerate(source or ''):
        if char == '(':
            paren += 1
        elif char == ')':
            paren = max(0, paren - 1)
        elif char == '[':
            bracket += 1
        elif char == ']':
            bracket = max(0, bracket - 1)
        elif char == '{':
            brace += 1
        elif char == '}':
            brace = max(0, brace - 1)
        elif char == ';' and not (paren or bracket or brace):
            yield start, index + 1, source[start:index + 1]
            start = index + 1


def _file_scope_function_binding_gaps(
        code, body, file_scope_objects, defined_names, *,
        returned_binding_is_dispatch=False, local_names=()):
    """Reject mutable file-scope dispatch bindings that are not immutable.

    A finite initializer is only a stable call-target proof when the object is
    ``const`` or has internal linkage and its binding never changes or escapes.
    Another translation unit may rewrite an external mutable object after the
    verifier has inferred its initializer, including array and struct members.
    """
    try:
        from src.verification.engine import blank_noncode
        visible_code = blank_noncode(code or '')
    except Exception:
        visible_code = code or ''
    function_pointer_typedefs = set(re.findall(
        r'\btypedef\b[^;{}]*\(\s*\*\s*([A-Za-z_]\w*)\s*\)'
        r'\s*\([^;{}]*\)\s*;',
        file_scope_objects or '', re.S,
    ))
    changed = True
    while changed:
        changed = False
        for base, alias in re.findall(
                r'\btypedef\s+([A-Za-z_]\w*)\s+([A-Za-z_]\w*)\s*;',
                file_scope_objects or ''):
            if base in function_pointer_typedefs and alias not in function_pointer_typedefs:
                function_pointer_typedefs.add(alias)
                changed = True
    data_pointer_typedefs = {}
    typedef_declarations = []
    for match in re.finditer(
            r'\btypedef\s+(?P<declaration>[^;{}]+)\s*;',
            file_scope_objects or '', re.S):
        declaration = match.group('declaration').strip()
        if '(*' in declaration:
            continue
        identifiers = list(re.finditer(r'\b[A-Za-z_]\w*\b', declaration))
        if not identifiers:
            continue
        alias_match = identifiers[-1]
        typedef_declarations.append((
            declaration[:alias_match.start()].strip(),
            alias_match.group(0),
        ))
    changed = True
    while changed:
        changed = False
        for source_type, alias in typedef_declarations:
            if alias in function_pointer_typedefs:
                continue
            pointer_levels = source_type.count('*')
            if pointer_levels:
                pointee_prefix = source_type[:source_type.rfind('*')]
                mutable = not (
                    pointer_levels == 1
                    and re.search(r'\bconst\b', pointee_prefix)
                )
            else:
                bases = re.findall(r'\b[A-Za-z_]\w*\b', source_type)
                inherited = next(
                    (data_pointer_typedefs[base] for base in bases
                     if base in data_pointer_typedefs),
                    None,
                )
                if inherited is None:
                    continue
                mutable = inherited
            if data_pointer_typedefs.get(alias) != mutable:
                data_pointer_typedefs[alias] = mutable
                changed = True
    const_object_typedefs = set()
    changed = True
    while changed:
        changed = False
        for source_type, alias in typedef_declarations:
            pointer_levels = source_type.count('*')
            if pointer_levels:
                top_qualifiers = source_type[source_type.rfind('*') + 1:]
                top_const = bool(re.search(r'\bconst\b', top_qualifiers))
            else:
                tokens = re.findall(r'\b[A-Za-z_]\w*\b', source_type)
                top_const = (
                    'const' in tokens
                    or any(token in const_object_typedefs for token in tokens)
                )
            if top_const and alias not in const_object_typedefs:
                const_object_typedefs.add(alias)
                changed = True
    aggregate_direct_callback_members = {}
    aggregate_member_types = {}
    aggregate_deep_mutable = set()
    aggregate_const_pointer_views = set()

    # Extract aggregate bodies with balanced braces.  A ``[^{}]*`` body loses
    # both the outer definition and its member path as soon as an anonymous
    # aggregate is nested inside it, which can make ``holder.inner.call`` look
    # like a scalar argument.  Keep anonymous definitions under stable local
    # keys so their containing field can point at them.
    aggregate_source = file_scope_objects or ''
    aggregate_entries = []
    aggregate_entry_by_open = {}
    aggregate_start_re = re.compile(
        r'\b(?P<kind>struct|union)\s*'
        r'(?P<name>[A-Za-z_]\w*)?\s*\{'
    )
    for aggregate_match in aggregate_start_re.finditer(aggregate_source):
        open_brace = aggregate_match.end() - 1
        depth = 1
        cursor = open_brace + 1
        while cursor < len(aggregate_source) and depth:
            depth += (aggregate_source[cursor] == '{') - (
                aggregate_source[cursor] == '}'
            )
            cursor += 1
        if depth:
            continue
        close_brace = cursor - 1
        aggregate_name = aggregate_match.group('name')
        aggregate_key = (
            aggregate_name
            if aggregate_name is not None
            else f'@anonymous:{open_brace}'
        )
        entry = {
            'key': aggregate_key,
            'name': aggregate_name,
            'start': aggregate_match.start(),
            'open': open_brace,
            'close': close_brace,
            'body': aggregate_source[open_brace + 1:close_brace],
        }
        aggregate_entries.append(entry)
        aggregate_entry_by_open[open_brace] = entry

    aggregate_typedefs = {}
    for entry in aggregate_entries:
        # The nearest field/statement delimiter distinguishes an outer typedef
        # from an anonymous member nested inside that typedef.
        prefix_start = max(
            aggregate_source.rfind(';', 0, entry['start']),
            aggregate_source.rfind('{', 0, entry['start']),
            aggregate_source.rfind('}', 0, entry['start']),
        ) + 1
        prefix = aggregate_source[prefix_start:entry['start']]
        alias = re.match(
            r'\s*([A-Za-z_]\w*)\s*;',
            aggregate_source[entry['close'] + 1:],
        )
        if re.search(r'\btypedef\b', prefix) and alias is not None:
            aggregate_typedefs[alias.group(1)] = entry['key']

    changed = True
    while changed:
        changed = False
        for source_type, alias in typedef_declarations:
            direct_aggregate = re.search(
                r'\b(?:struct|union)\s+([A-Za-z_]\w*)\b', source_type
            )
            if direct_aggregate is not None:
                aggregate_name = direct_aggregate.group(1)
            else:
                aggregate_name = next((
                    aggregate_typedefs[token]
                    for token in re.findall(r'\b[A-Za-z_]\w*\b', source_type)
                    if token in aggregate_typedefs
                ), None)
            if (aggregate_name is not None
                    and aggregate_typedefs.get(alias) != aggregate_name):
                aggregate_typedefs[alias] = aggregate_name
                changed = True

    def aggregate_fields(entry):
        """Return balanced top-level field slices with absolute offsets."""
        fields = []
        field_start = entry['open'] + 1
        parens = brackets = braces = 0
        for offset in range(entry['open'] + 1, entry['close']):
            char = aggregate_source[offset]
            if char == '(':
                parens += 1
            elif char == ')':
                parens = max(0, parens - 1)
            elif char == '[':
                brackets += 1
            elif char == ']':
                brackets = max(0, brackets - 1)
            elif char == '{':
                braces += 1
            elif char == '}':
                braces = max(0, braces - 1)
            elif char == ';' and not (parens or brackets or braces):
                fields.append((
                    aggregate_source[field_start:offset],
                    field_start,
                    offset,
                ))
                field_start = offset + 1
        return fields

    aggregate_field_sources = {}
    for entry in aggregate_entries:
        aggregate_name = entry['key']
        direct_members = set()
        member_types = {}
        fields = aggregate_fields(entry)
        aggregate_field_sources[aggregate_name] = fields
        for field, field_start, field_end in fields:
            nested_entry = None
            for nested_match in aggregate_start_re.finditer(field):
                candidate = aggregate_entry_by_open.get(
                    field_start + nested_match.end() - 1
                )
                if candidate is not None:
                    nested_entry = candidate
                    break
            if nested_entry is not None:
                nested_type = nested_entry['key']
                declarator = aggregate_source[
                    nested_entry['close'] + 1:field_end
                ]
            else:
                direct_aggregate = re.search(
                    r'\b(?:struct|union)\s+([A-Za-z_]\w*)\b', field
                )
                if direct_aggregate is not None:
                    nested_type = direct_aggregate.group(1)
                else:
                    nested_type = next((
                        aggregate_typedefs[token]
                        for token in re.findall(r'\b[A-Za-z_]\w*\b', field)
                        if token in aggregate_typedefs
                    ), None)
                declarator = field

            explicit_field = re.search(
                r'\(\s*\*\s*'
                r'(?:(?:const|restrict|volatile|_Atomic)\s+)*'
                r'([A-Za-z_]\w*)',
                declarator,
            )
            identifiers = re.findall(
                r'\b([A-Za-z_]\w*)\b', declarator
            )
            field_name = (
                explicit_field.group(1)
                if explicit_field is not None
                else (identifiers[-1] if identifiers else '')
            )
            if not field_name:
                continue
            field_prefix = declarator[:declarator.rfind(field_name)]
            # The star in ``int (*fn)(int)`` belongs to the callback value,
            # not to mutable storage reachable through the aggregate.
            pointer_levels = (
                0 if explicit_field is not None else field_prefix.count('*')
            )
            pointee_prefix = (
                field_prefix[:field_prefix.rfind('*')]
                if pointer_levels else ''
            )
            const_pointee = bool(
                pointer_levels == 1
                and re.search(r'\bconst\b', pointee_prefix)
            )
            field_tokens = set(re.findall(r'\b[A-Za-z_]\w*\b', field))
            function_pointer_types = field_tokens & function_pointer_typedefs
            data_pointer_types = {
                token for token in field_tokens
                if data_pointer_typedefs.get(token, False)
            }

            if nested_type is not None:
                member_types[field_name] = ('aggregate', nested_type)
            elif explicit_field is not None or (
                    function_pointer_types and not pointer_levels):
                direct_members.add(field_name)
                member_types[field_name] = ('callback', None)
            elif function_pointer_types:
                member_types[field_name] = ('callback_storage', None)
            else:
                member_types[field_name] = ('scalar', None)

            if data_pointer_types:
                aggregate_deep_mutable.add(aggregate_name)
            if pointer_levels:
                if const_pointee:
                    aggregate_const_pointer_views.add(aggregate_name)
                else:
                    aggregate_deep_mutable.add(aggregate_name)
        aggregate_direct_callback_members[aggregate_name] = direct_members
        aggregate_member_types[aggregate_name] = member_types

    function_pointer_members = {
        member for members in aggregate_direct_callback_members.values()
        for member in members
    }
    changed = True
    while changed:
        changed = False
        for aggregate_name, fields in aggregate_field_sources.items():
            for field_name, (_kind, nested_type) in (
                    aggregate_member_types.get(aggregate_name, {}).items()):
                del field_name
                if nested_type in aggregate_deep_mutable:
                    if aggregate_name not in aggregate_deep_mutable:
                        aggregate_deep_mutable.add(aggregate_name)
                        changed = True
                if nested_type in aggregate_const_pointer_views:
                    if aggregate_name not in aggregate_const_pointer_views:
                        aggregate_const_pointer_views.add(aggregate_name)
                        changed = True

    def aggregate_type_of(declaration_prefix):
        direct = re.search(
            r'\b(?:struct|union)\s+([A-Za-z_]\w*)\b', declaration_prefix
        )
        if direct is not None:
            return direct.group(1)
        return next((
            aggregate_typedefs[token]
            for token in re.findall(r'\b[A-Za-z_]\w*\b', declaration_prefix)
            if token in aggregate_typedefs
        ), None)

    def initializer_has_explicit_const_target(initializer):
        for compound in re.finditer(
                r'&\s*\(\s*(?P<type>[^(){}]+?)\s*\)\s*\{',
                initializer or ''):
            type_tokens = set(re.findall(
                r'\b[A-Za-z_]\w*\b', compound.group('type')
            ))
            if 'const' in type_tokens or type_tokens & const_object_typedefs:
                return True
        named = re.fullmatch(
            r'\s*&\s*(?:\(\s*)*([A-Za-z_]\w*)\b(?:\s*\))*\s*',
            initializer or '',
        )
        if named is not None:
            target = records.get(named.group(1))
            if (target is not None and target.get('const')
                    and not target.get('mutable_pointee')):
                return True
        return False
    records = {}
    for statement_match in re.finditer(r'[^;]+;', file_scope_objects or ''):
        statement = statement_match.group(0)
        assignment = re.search(
            r'(?<![=!<>])=(?!=)(?P<rhs>.*);', statement, re.S
        )
        if assignment is None:
            continue
        rhs = assignment.group('rhs')
        lhs = statement[:assignment.start()]
        declaration_offset = lhs.rfind('}') + 1
        declaration = lhs[declaration_offset:].strip()
        explicit = re.search(r'\(\s*\*\s*([A-Za-z_]\w*)', declaration)
        if explicit is not None:
            name = explicit.group(1)
        else:
            identifiers = re.findall(r'\b([A-Za-z_]\w*)\b', declaration)
            if not identifiers:
                continue
            name = identifiers[-1]
        direct = re.search(
            r'\(\s*\*\s*(?P<qualifiers>'
            r'(?:(?:const|restrict|volatile|_Atomic)\s+)*)'
            + re.escape(name) + r'\b', declaration,
        )
        if direct is not None:
            object_const = 'const' in re.findall(
                r'\b[A-Za-z_]\w*\b', direct.group('qualifiers')
            )
            mutable_pointee = False
            pointee_const_view = False
        else:
            name_offset = declaration.rfind(name)
            full_object_prefix = declaration[:name_offset]
            object_prefix = full_object_prefix
            # In ``const struct V *p`` the qualifier belongs to the pointee;
            # the binding is immutable only when its own pointer level is
            # qualified (``const struct V * const p``). Typedef and aggregate
            # objects without an explicit ``*`` retain ordinary C qualifier
            # semantics.
            if '*' in object_prefix:
                object_prefix = object_prefix[object_prefix.rfind('*') + 1:]
            object_const = bool(re.search(r'\bconst\b', object_prefix))
            object_const = object_const or bool(
                set(re.findall(r'\b[A-Za-z_]\w*\b', full_object_prefix))
                & const_object_typedefs
            )
            pointer_levels = full_object_prefix.count('*')
            pointee_prefix = (
                full_object_prefix[:full_object_prefix.rfind('*')]
                if pointer_levels else ''
            )
            mutable_pointee = bool(
                pointer_levels
                and not (
                    pointer_levels == 1
                    and re.search(r'\bconst\b', pointee_prefix)
                )
            )
            pointee_const_view = bool(
                pointer_levels == 1
                and re.search(r'\bconst\b', pointee_prefix)
            )
            if not pointer_levels:
                pointer_aliases = [
                    token for token in re.findall(
                        r'\b[A-Za-z_]\w*\b', full_object_prefix
                    ) if token in data_pointer_typedefs
                ]
                mutable_pointee = any(
                    data_pointer_typedefs[token] for token in pointer_aliases
                )
                pointee_const_view = any(
                    not data_pointer_typedefs[token]
                    for token in pointer_aliases
                )
            if (pointee_const_view
                    and not initializer_has_explicit_const_target(rhs)):
                mutable_pointee = True
        aggregate_type = aggregate_type_of(declaration)
        mutable_pointee = (
            mutable_pointee or aggregate_type in aggregate_deep_mutable
            or (
                aggregate_type in aggregate_const_pointer_views
                and not initializer_has_explicit_const_target(rhs)
            )
        )
        records[name] = {
            'const': object_const,
            'mutable_pointee': mutable_pointee,
            'aggregate_type': aggregate_type,
            'internal': bool(re.search(r'\bstatic\b', declaration)),
            'array': '[' in declaration[declaration.rfind(name) + len(name):],
            'function_pointer_typed': (
                explicit is not None
                or bool(set(re.findall(r'\b[A-Za-z_]\w*\b', declaration))
                        & function_pointer_typedefs)
            ),
            'rhs': rhs,
            'start': statement_match.start() + declaration_offset,
            'end': statement_match.end(),
        }
        declaration_base = (
            declaration[:explicit.start()].strip()
            if explicit is not None
            else declaration[:declaration.rfind(name)].split('*', 1)[0].strip()
        )
        declaration_base_tokens = set(re.findall(
            r'\b[A-Za-z_]\w*\b', declaration_base
        ))
        declaration_base_const = bool(
            'const' in declaration_base_tokens
            or declaration_base_tokens & const_object_typedefs
        )
        initializer_parts = _split_top_level_params(rhs)
        if initializer_parts:
            records[name]['rhs'] = initializer_parts[0]
        for initializer in initializer_parts[1:]:
            secondary = re.search(
                r'(?P<lhs>.+?)(?<![=!<>])=(?!=)(?P<rhs>.*)',
                initializer,
                re.S,
            )
            if secondary is None:
                continue
            secondary_lhs = secondary.group('lhs').strip()
            secondary_explicit = re.search(
                r'\(\s*\*\s*([A-Za-z_]\w*)', secondary_lhs
            )
            if secondary_explicit is not None:
                secondary_name = secondary_explicit.group(1)
            else:
                secondary_ids = re.findall(
                    r'\b([A-Za-z_]\w*)\b', secondary_lhs
                )
                if not secondary_ids:
                    continue
                secondary_name = secondary_ids[-1]
            secondary_name_offset = secondary_lhs.rfind(secondary_name)
            secondary_prefix = secondary_lhs[:secondary_name_offset]
            secondary_const = declaration_base_const
            secondary_mutable_pointee = False
            secondary_pointee_const_view = False
            if secondary_explicit is not None:
                pointer_prefix = secondary_prefix
                secondary_const = bool(re.search(
                    r'\*\s*const\b', pointer_prefix
                ))
            elif '*' in secondary_prefix:
                top_qualifiers = secondary_prefix[
                    secondary_prefix.rfind('*') + 1:
                ]
                secondary_const = bool(re.search(
                    r'\bconst\b', top_qualifiers
                ))
                secondary_pointer_levels = secondary_prefix.count('*')
                secondary_pointee_prefix = (
                    declaration_base + ' '
                    + secondary_prefix[:secondary_prefix.rfind('*')]
                )
                secondary_pointee_const_view = bool(
                    secondary_pointer_levels == 1
                    and (
                        re.search(
                            r'\bconst\b', secondary_pointee_prefix
                        )
                        or declaration_base_tokens & const_object_typedefs
                    )
                )
                secondary_mutable_pointee = not (
                    secondary_pointer_levels == 1
                    and secondary_pointee_const_view
                )
            else:
                pointer_aliases = [
                    token for token in declaration_base_tokens
                    if token in data_pointer_typedefs
                ]
                secondary_mutable_pointee = any(
                    data_pointer_typedefs[token] for token in pointer_aliases
                )
                secondary_pointee_const_view = any(
                    not data_pointer_typedefs[token]
                    for token in pointer_aliases
                )
            secondary_rhs = secondary.group('rhs').strip()
            if (secondary_pointee_const_view
                    and not initializer_has_explicit_const_target(
                        secondary_rhs
                    )):
                secondary_mutable_pointee = True
            secondary_aggregate_type = aggregate_type_of(declaration_base)
            secondary_mutable_pointee = bool(
                secondary_mutable_pointee
                or secondary_aggregate_type in aggregate_deep_mutable
                or (
                    secondary_aggregate_type in aggregate_const_pointer_views
                    and not initializer_has_explicit_const_target(
                        secondary_rhs
                    )
                )
            )
            records[secondary_name] = {
                'const': secondary_const,
                'mutable_pointee': secondary_mutable_pointee,
                'aggregate_type': secondary_aggregate_type,
                'internal': bool(re.search(r'\bstatic\b', declaration)),
                'array': '[' in secondary_lhs,
                'function_pointer_typed': (
                    secondary_explicit is not None
                    or bool(
                        declaration_base_tokens & function_pointer_typedefs
                    )
                ),
                'rhs': secondary_rhs,
                'start': statement_match.start() + declaration_offset,
                'end': statement_match.end(),
            }

    # The initializer-oriented pass above resolves finite target aliases.  It
    # must not make declaration existence depend on a non-null initializer:
    # tentative definitions and explicit null bindings are mutable objects too.
    for statement_start, statement_end, statement in _top_level_statement_spans(
            file_scope_objects or ''):
        declaration_offset = statement.rfind('}') + 1
        declaration = statement[declaration_offset:-1].strip()
        if (not declaration
                or re.match(
                    r'^(?:typedef\b|_Static_assert\b|#)', statement.lstrip()
                )):
            continue
        declarators = _split_top_level_params(declaration)
        if not declarators:
            continue
        declaration_tokens = set(re.findall(
            r'\b[A-Za-z_]\w*\b', declaration
        ))
        # Earlier function definitions can share this semicolon span because
        # their bodies contain no file-scope terminator.  Storage belongs to
        # the declaration text after the last closing brace only.
        inherited_internal = bool(re.search(r'\bstatic\b', declaration))
        for declarator in declarators:
            assignment = re.search(
                r'(?<![=!<>])=(?!=)(?P<rhs>.*)', declarator, re.S
            )
            lhs = (
                declarator[:assignment.start()]
                if assignment is not None else declarator
            ).strip()
            explicit = re.search(
                r'\(\s*\*\s*(?P<qualifiers>'
                r'(?:(?:const|restrict|volatile|_Atomic)\s+)*)'
                r'(?P<name>[A-Za-z_]\w*)',
                lhs,
            )
            if explicit is not None:
                name = explicit.group('name')
                object_const = 'const' in re.findall(
                    r'\b[A-Za-z_]\w*\b', explicit.group('qualifiers')
                )
                mutable_pointee = False
                pointee_const_view = False
            else:
                # Ordinary function prototypes are not objects.  A direct
                # function-pointer declarator was handled by ``explicit``.
                if re.search(r'\b[A-Za-z_]\w*\s*\([^()]*\)\s*$', lhs):
                    continue
                identifiers = re.findall(r'\b([A-Za-z_]\w*)\b', lhs)
                if not identifiers:
                    continue
                name = identifiers[-1]
                name_offset = lhs.rfind(name)
                full_object_prefix = lhs[:name_offset]
                object_prefix = full_object_prefix
                if '*' in object_prefix:
                    object_prefix = object_prefix[
                        object_prefix.rfind('*') + 1:
                    ]
                object_const = bool(re.search(
                    r'\bconst\b', object_prefix
                ))
                object_const = object_const or bool(
                    set(re.findall(
                        r'\b[A-Za-z_]\w*\b', full_object_prefix
                    )) & const_object_typedefs
                )
                pointer_levels = full_object_prefix.count('*')
                pointee_prefix = (
                    full_object_prefix[:full_object_prefix.rfind('*')]
                    if pointer_levels else ''
                )
                mutable_pointee = bool(
                    pointer_levels
                    and not (
                        pointer_levels == 1
                        and re.search(r'\bconst\b', pointee_prefix)
                    )
                )
                pointee_const_view = bool(
                    pointer_levels == 1
                    and re.search(r'\bconst\b', pointee_prefix)
                )
                if not pointer_levels:
                    pointer_aliases = [
                        token for token in re.findall(
                            r'\b[A-Za-z_]\w*\b', full_object_prefix
                        ) if token in data_pointer_typedefs
                    ]
                    mutable_pointee = any(
                        data_pointer_typedefs[token]
                        for token in pointer_aliases
                    )
                    pointee_const_view = any(
                        not data_pointer_typedefs[token]
                        for token in pointer_aliases
                    )
                initializer_rhs = (
                    assignment.group('rhs').strip()
                    if assignment is not None else ''
                )
                if (pointee_const_view
                        and not initializer_has_explicit_const_target(
                            initializer_rhs
                        )):
                    mutable_pointee = True
            aggregate_type = aggregate_type_of(declaration)
            initializer_rhs = (
                assignment.group('rhs').strip()
                if assignment is not None else ''
            )
            mutable_pointee = (
                mutable_pointee or aggregate_type in aggregate_deep_mutable
                or (
                    aggregate_type in aggregate_const_pointer_views
                    and not initializer_has_explicit_const_target(
                        initializer_rhs
                    )
                )
            )
            if name in records:
                continue
            records[name] = {
                'const': object_const,
                'mutable_pointee': mutable_pointee,
                'aggregate_type': aggregate_type,
                'internal': inherited_internal,
                'array': '[' in lhs[lhs.rfind(name) + len(name):],
                'function_pointer_typed': (
                    explicit is not None
                    or bool(declaration_tokens & function_pointer_typedefs)
                ),
                'rhs': (
                    initializer_rhs
                ),
                'start': statement_start + declaration_offset,
                'end': statement_end,
            }

    def contextual_callback_dependencies(expression):
        source = _strip_operand_edges(expression or '')
        member = re.fullmatch(
            r'(?P<base>[A-Za-z_]\w*)'
            r'(?P<path>(?:(?:\.|->)\s*[A-Za-z_]\w*'
            r'|\s*\[[^]]*\])+)\s*',
            source,
        )
        if member is not None:
            record = records.get(member.group('base'))
            aggregate_type = (
                record.get('aggregate_type') if record is not None else None
            )
            resolved_kind = None
            for field_name in re.findall(
                    r'(?:\.|->)\s*([A-Za-z_]\w*)',
                    member.group('path')):
                field_info = aggregate_member_types.get(
                    aggregate_type, {}
                ).get(field_name)
                if field_info is None:
                    resolved_kind = None
                    break
                resolved_kind, nested_type = field_info
                if resolved_kind == 'aggregate':
                    aggregate_type = nested_type
                    continue
                aggregate_type = None
            if resolved_kind == 'scalar':
                return set()
            if resolved_kind in {'callback', 'callback_storage'}:
                return set(re.findall(r'\b[A-Za-z_]\w*\b', source))
        return _callback_value_dependencies(
            source, function_pointer_members
        )

    # Include alias chains such as ``fp exposed = base``.  Any target-reachable
    # read of one of these objects can feed a direct call, local copy, helper
    # argument, or returned function pointer, even when the final call syntax
    # does not mention the file-scope name itself.
    function_bindings = {
        name for name, record in records.items()
        if any(
            re.search(r'\b' + re.escape(target) + r'\b', record['rhs'])
            for target in defined_names
        )
    }
    changed = True
    while changed:
        changed = False
        for name, record in records.items():
            if name in function_bindings:
                continue
            if any(
                    re.search(r'\b' + re.escape(target) + r'\b', record['rhs'])
                    for target in function_bindings):
                function_bindings.add(name)
                changed = True

    dependencies = {
        name: set(re.findall(r'\b[A-Za-z_]\w*\b', record['rhs']))
        for name, record in records.items()
    }
    for statement in re.finditer(r'[^;]+;', body or ''):
        assignment = re.search(
            r'(?<![=!<>])=(?!=)(?P<rhs>.*);', statement.group(0), re.S
        )
        if assignment is None:
            continue
        lhs = statement.group(0)[:assignment.start()]
        explicit = re.search(r'\(\s*\*\s*([A-Za-z_]\w*)', lhs)
        if explicit is not None:
            name = explicit.group(1)
        else:
            member = re.search(
                r'([A-Za-z_]\w*)\s*(?:\.|->)\s*[A-Za-z_]\w*\s*$', lhs
            )
            indexed = re.search(r'([A-Za-z_]\w*)\s*\[[^]]*\]\s*$', lhs)
            identifiers = re.findall(r'\b([A-Za-z_]\w*)\b', lhs)
            if member is not None or indexed is not None:
                name = (member or indexed).group(1)
            elif identifiers:
                name = identifiers[-1]
            else:
                continue
        dependencies.setdefault(name, set()).update(
            re.findall(r'\b[A-Za-z_]\w*\b', assignment.group('rhs'))
        )

    dispatch_dependencies = {
        match.group(1)
        for match in re.finditer(r'\b([A-Za-z_]\w*)\s*\(', body or '')
        if match.group(1) not in {
            'if', 'for', 'while', 'switch', 'sizeof', '_Alignof', '_Generic',
            'return',
        }
    }
    dispatch_dependencies.update(_call_designator_dependencies(body))
    if returned_binding_is_dispatch:
        for expression in re.findall(r'\breturn\s+([^;]+);', body or ''):
            dispatch_dependencies.update(
                re.findall(r'\b[A-Za-z_]\w*\b', expression)
            )
    proven_dispatch_dependencies = set(dispatch_dependencies)

    # Compute which parameters of each source-defined helper flow into an
    # indirect call. Seed direct designators, close through local assignments,
    # then propagate backwards through direct helper calls to a fixed point.
    # This distinguishes ``apply(global, ...)`` from a harmless comparison of
    # the same callback value and covers nested forwarding/local copies.
    helper_states = {}
    for helper_name in defined_names:
        helper_sig = _parse_sig(code, helper_name)
        helper_body = (
            _evaluated_function_body(code, helper_name)
            if helper_sig is not None else None
        )
        if helper_sig is None or helper_body is None:
            continue
        helper_dependencies = {}
        helper_escape_seeds = set()
        helper_param_names = {
            name for _param_type, name in helper_sig[1] if name
        }
        for statement in re.finditer(r'[^;]+;', helper_body):
            assignment = re.search(
                r'(?<![=!<>])=(?!=)(?P<rhs>.*);',
                statement.group(0), re.S,
            )
            if assignment is None:
                continue
            lhs = statement.group(0)[:assignment.start()]
            explicit_lhs = re.search(
                r'\(\s*\*\s*(?:(?:const|restrict|volatile|_Atomic)\s+)*'
                r'([A-Za-z_]\w*)',
                lhs,
            )
            lhs_ids = re.findall(
                r'\b([A-Za-z_]\w*)\b',
                lhs,
            )
            if lhs_ids:
                lhs_name = (
                    explicit_lhs.group(1) if explicit_lhs is not None
                    else lhs_ids[-1]
                )
                rhs_names = set(re.findall(
                    r'\b[A-Za-z_]\w*\b', assignment.group('rhs')
                ))
                helper_dependencies.setdefault(lhs_name, set()).update(
                    rhs_names
                )
                selector_store = bool(re.search(
                    r'^\s*\*|(?:(?:\.|->)\s*[A-Za-z_]\w*\s*'
                    r'|\[[^]]*\]\s*)$', lhs
                ))
                static_local = bool(re.search(
                    r'(?:^|[;{}])\s*static\b[^;{}]*\b'
                    + re.escape(lhs_name) + r'\b', helper_body
                ))
                local_auto = (
                    lhs_name in helper_param_names
                    or (_local_object_declaration(helper_body, lhs_name)
                        and not static_local)
                )
                if selector_store or not local_auto:
                    helper_escape_seeds.update(rhs_names)
        non_callback_builtins = {
            'va_start', 'va_arg', 'va_end', 'va_copy',
        }
        helper_seeds = {
            match.group(1)
            for match in re.finditer(
                r'\b([A-Za-z_]\w*)\s*\(', helper_body
            )
            if match.group(1) not in set(defined_names) | {
                'if', 'for', 'while', 'switch', 'sizeof', '_Alignof',
                '_Generic', 'return',
            } | non_callback_builtins
        }
        helper_seeds.update(helper_escape_seeds)
        for external_call in re.finditer(
                r'\b(?P<callee>[A-Za-z_]\w*)\s*\(', helper_body):
            if _call_open_in_function_pointer_declaration(
                    helper_body, external_call.end() - 1):
                continue
            if external_call.group('callee') in set(defined_names) | {
                    'if', 'for', 'while', 'switch', 'sizeof', '_Alignof',
                    '_Generic', 'return'} | non_callback_builtins:
                continue
            depth = 1
            cursor = external_call.end()
            while cursor < len(helper_body) and depth:
                depth += (helper_body[cursor] == '(') - (
                    helper_body[cursor] == ')'
                )
                cursor += 1
            if depth:
                continue
            for argument in _split_top_level_params(
                    helper_body[external_call.end():cursor - 1]):
                helper_seeds.update(contextual_callback_dependencies(argument))
        helper_seeds.update(
            name for name in _call_designator_dependencies(helper_body)
            if name not in defined_names
        )
        helper_states[helper_name] = (
            helper_sig[1], helper_body, helper_dependencies, helper_seeds,
            {
                name for expression in re.findall(
                    r'\breturn\s+([^;]+);', helper_body
                ) for name in re.findall(r'\b[A-Za-z_]\w*\b', expression)
            },
            {
                args[0].strip()
                for macro in re.finditer(
                    r'\b(?:va_start|va_arg|va_copy)\s*\(([^)]*)\)',
                    helper_body,
                )
                for args in [_split_top_level_params(macro.group(1))]
                if args and re.fullmatch(r'[A-Za-z_]\w*', args[0].strip())
            },
        )

    callback_indexes = {name: set() for name in helper_states}
    returned_indexes = {name: set() for name in helper_states}
    variadic_callback_helpers = set()

    def variadic_dependencies(callee, arguments):
        """Callback-valued arguments entering an untyped variadic tail."""
        state = helper_states.get(callee)
        if state is None or callee not in variadic_callback_helpers:
            return set()
        params = state[0]
        variadic_at = next(
            (index for index, (param_type, _name) in enumerate(params)
             if (param_type or '').strip() == '...'),
            None,
        )
        if variadic_at is None:
            return set()
        return {
            name
            for argument in arguments[variadic_at:]
            for name in contextual_callback_dependencies(argument)
        }

    for _round in range(len(helper_states) + 1):
        changed = False
        for helper_name, (
                helper_params, helper_body, helper_dependencies,
                helper_seeds, helper_returns,
                variadic_state_names) in helper_states.items():
            influenced = set(helper_seeds)
            for _offset, callee, arguments in _direct_defined_calls(
                    helper_body, defined_names):
                if arguments is None:
                    continue
                for index in callback_indexes.get(callee, ()):
                    if index < len(arguments):
                        influenced.update(re.findall(
                            r'\b[A-Za-z_]\w*\b', arguments[index]
                        ))
                influenced.update(variadic_dependencies(callee, arguments))
            pending_helper = list(influenced)
            while pending_helper:
                dependency = pending_helper.pop()
                for referenced in helper_dependencies.get(dependency, ()):
                    if referenced not in influenced:
                        influenced.add(referenced)
                        pending_helper.append(referenced)
            if (any((param_type or '').strip() == '...'
                    for param_type, _name in helper_params)
                    and variadic_state_names & influenced
                    and helper_name not in variadic_callback_helpers):
                variadic_callback_helpers.add(helper_name)
                changed = True
            indexes = {
                index for index, (_param_type, name) in enumerate(helper_params)
                if name in influenced
            }
            if not indexes <= callback_indexes[helper_name]:
                callback_indexes[helper_name].update(indexes)
                changed = True
            returned = set(helper_returns)
            for expression in re.findall(
                    r'\breturn\s+([^;]+);', helper_body):
                for _offset, callee, arguments in _direct_defined_calls(
                        expression, defined_names):
                    if arguments is None:
                        continue
                    for index in returned_indexes.get(callee, ()):
                        if index < len(arguments):
                            returned.update(re.findall(
                                r'\b[A-Za-z_]\w*\b', arguments[index]
                            ))
            pending_returned = list(returned)
            while pending_returned:
                dependency = pending_returned.pop()
                for referenced in helper_dependencies.get(dependency, ()):
                    if referenced not in returned:
                        returned.add(referenced)
                        pending_returned.append(referenced)
            return_params = {
                index for index, (_param_type, name) in enumerate(helper_params)
                if name in returned
            }
            if not return_params <= returned_indexes[helper_name]:
                returned_indexes[helper_name].update(return_params)
                changed = True
        if not changed:
            break

    for _offset, callee, arguments in _direct_defined_calls(
            body or '', defined_names):
        if arguments is None:
            continue
        for index in callback_indexes.get(callee, ()):
            if index < len(arguments):
                callback_dependencies = set(re.findall(
                    r'\b[A-Za-z_]\w*\b', arguments[index]
                ))
                dispatch_dependencies.update(callback_dependencies)
                proven_dispatch_dependencies.update(callback_dependencies)
        callback_dependencies = variadic_dependencies(callee, arguments)
        dispatch_dependencies.update(callback_dependencies)
        proven_dispatch_dependencies.update(callback_dependencies)
    # Unknown/library callees may invoke any callback value handed to them
    # (for example qsort). Treat those arguments as dispatch dependencies;
    # ordinary comparisons remain outside this path.
    for external_call in re.finditer(
            r'\b(?P<callee>[A-Za-z_]\w*)\s*\(', body or ''):
        if _call_open_in_function_pointer_declaration(
                body or '', external_call.end() - 1):
            continue
        callee = external_call.group('callee')
        if callee in set(defined_names) | {
                'if', 'for', 'while', 'switch', 'sizeof', '_Alignof',
                '_Generic', 'return'}:
            continue
        depth = 1
        cursor = external_call.end()
        while cursor < len(body or '') and depth:
            depth += ((body or '')[cursor] == '(') - (
                (body or '')[cursor] == ')'
            )
            cursor += 1
        if depth:
            continue
        for argument in _split_top_level_params(
                (body or '')[external_call.end():cursor - 1]):
            dispatch_dependencies.update(
                contextual_callback_dependencies(argument)
            )
    for provider_call in re.finditer(
            r'\b(?P<provider>[A-Za-z_]\w*)\s*'
            r'\((?P<arguments>[^()]*)\)\s*'
            r'(?:(?:(?:\.|->)\s*[A-Za-z_]\w*'
            r'|\s*\[[^]]+\])+\s*)?\(', body or ''):
        arguments = _split_top_level_params(provider_call.group('arguments'))
        for index in returned_indexes.get(provider_call.group('provider'), ()):
            if index < len(arguments):
                returned_dependencies = set(re.findall(
                    r'\b[A-Za-z_]\w*\b', arguments[index]
                ))
                dispatch_dependencies.update(returned_dependencies)
                proven_dispatch_dependencies.update(returned_dependencies)
    pending = list(dispatch_dependencies)
    while pending:
        dependency = pending.pop()
        for referenced in dependencies.get(dependency, ()):
            if referenced not in dispatch_dependencies:
                dispatch_dependencies.add(referenced)
                pending.append(referenced)
    pending = list(proven_dispatch_dependencies)
    while pending:
        dependency = pending.pop()
        for referenced in dependencies.get(dependency, ()):
            if referenced not in proven_dispatch_dependencies:
                proven_dispatch_dependencies.add(referenced)
                pending.append(referenced)

    records = {
        name: record for name, record in records.items()
        if (name in function_bindings
            or name in proven_dispatch_dependencies
            or record.get('function_pointer_typed', False))
        and name in dispatch_dependencies
        and name not in set(local_names)
        and not _local_object_declaration(body, name)
    }

    gaps = []
    for name, record in records.items():
        stable_null = re.fullmatch(
            r'\s*(?:0|NULL)\s*', record.get('rhs', '')
        )
        deep_dispatch = False
        for call_open, char in enumerate(body or ''):
            if char != '(':
                continue
            designator = _left_operand_fragment(body or '', call_open)
            if re.search(r'\b' + re.escape(name) + r'\b', designator) is None:
                continue
            indexed_pointer_member = any(
                member not in function_pointer_members
                for member in re.findall(
                    r'(?:\.|->)\s*([A-Za-z_]\w*)\s*\[', designator
                )
            )
            if ('->' in designator
                    or ('*' in designator
                        and not record.get('function_pointer_typed', False))
                    or indexed_pointer_member):
                deep_dispatch = True
                break
        effective_mutable_pointee = bool(
            record.get('mutable_pointee')
            or (
                deep_dispatch
                and not initializer_has_explicit_const_target(
                    record.get('rhs', '')
                )
            )
        )
        if (record['const']
                and (not effective_mutable_pointee or stable_null)):
            continue
        if not record['internal']:
            gaps.append(
                f'external mutable function-pointer binding {name}'
            )
            continue
        if effective_mutable_pointee:
            gaps.append(
                f'mutable callback storage reachable through {name}'
            )
            continue
        projected = list(visible_code)
        projected[record['start']:record['end']] = (
            ' ' * (record['end'] - record['start'])
        )
        remaining = ''.join(projected)
        escaped = re.escape(name)
        selector = r'(?:\s*(?:\[[^]]*\]|(?:\.|->)\s*[A-Za-z_]\w*))*'
        wrapped_name = (
            r'(?:\(\s*)*\b' + escaped + r'\b(?:\s*\))*'
        )
        mutation = re.search(
            wrapped_name + selector
            + r'\s*(?:(?:<<|>>|[+\-*/%&|^])?=)(?!=)',
            remaining,
        )
        balanced_mutation = False
        for assignment in re.finditer(
                r'(?<![=!<>])(?:(?:<<|>>|[+\-*/%&|^])?=)(?!=)',
                remaining):
            lvalue = _left_operand_fragment(remaining, assignment.start())
            if re.search(r'\b' + escaped + r'\b', lvalue):
                balanced_mutation = True
                break
        generic_mutation = re.search(
            r'\b_Generic\s*\([^;{}]*\b' + escaped
            + r'\b[^;{}]*\)\s*' + selector
            + r'\s*(?:(?:<<|>>|[+\-*/%&|^])?=)(?!=)',
            remaining,
        )
        address_escape = re.search(
            r'(?<!&)\&(?!&)\s*(?:\(\s*)*\b' + escaped
            + r'\b(?:\s*\))*',
            remaining,
        )
        generic_address_escape = re.search(
            r'(?<!&)\&(?!&)\s*(?:\(\s*)*'
            r'\b_Generic\s*\([^;{}]*\b' + escaped
            + r'\b[^;{}]*\)',
            remaining,
        )
        array_decay = record['array'] and re.search(
            r'(?:[=(,]\s*)\b' + escaped + r'\b(?!\s*\[)', remaining
        )
        if (mutation or balanced_mutation or generic_mutation
                or address_escape or generic_address_escape or array_decay):
            gaps.append(
                f'mutable function-pointer binding {name} may change or escape'
            )
    return tuple(dict.fromkeys(gaps))


def _substitute_parameter_expressions(fragment, mapping):
    """Simultaneously express one call argument in root-target parameters."""
    names = [name for name in mapping if name]
    if not names:
        return fragment or ''
    pattern = re.compile(
        r'\b(?:' + '|'.join(
            re.escape(name) for name in sorted(names, key=len, reverse=True)
        ) + r')\b'
    )
    return pattern.sub(
        lambda match: '(' + mapping[match.group(0)] + ')',
        fragment or '',
    )


def _natural_root_boundary(param_type, desired, key_hint):
    minima, can_denominator = _signed_division_profile(param_type)
    if desired == -1:
        return can_denominator
    return any(
        minimum == desired and (key_hint is None or key == key_hint)
        for key, minimum in minima
    )


def _root_value_representable(param_type, value):
    """Calibrated integer-domain check for an exact caller witness."""
    text = param_type or ''
    tokens = {
        token.casefold() for token in re.findall(r'[A-Za-z_]\w*', text)
    }
    if ('*' in text or '[' in text
            or tokens & {'float', 'double', '_bool', 'bool'}):
        return False
    if 'unsigned' in tokens or any(token.startswith('uint') for token in tokens):
        if tokens & {'char', 'uint8_t', 'uint_least8_t'}:
            maximum = 255
        elif tokens & {'short', 'uint16_t', 'uint_least16_t'}:
            maximum = 65535
        elif (
            'long' in tokens
            or tokens & {
                'uint64_t', 'uint_least64_t', 'uint_fast16_t',
                'uint_fast32_t', 'uint_fast64_t', 'uintmax_t', 'uintptr_t',
                'size_t'}
        ):
            maximum = _ULONG_MAX
        else:
            maximum = _UINT_MAX
        return 0 <= value <= maximum
    if tokens & {'char', 'int8_t', 'int_least8_t'}:
        return -128 <= value <= 127
    if tokens & {'short', 'int16_t', 'int_least16_t'}:
        return -32768 <= value <= 32767
    if _is_long_scalar(text) or tokens & {
            'int64_t', 'int_least64_t', 'int_fast16_t', 'int_fast32_t',
            'int_fast64_t', 'intmax_t', 'intptr_t', 'ptrdiff_t', 'ssize_t'}:
        return LONG_MIN <= value <= LONG_MAX
    return INT_MIN <= value <= INT_MAX


def _root_operand_witness(fragment, desired, root_params, key_hint):
    """Solve one helper call argument for an exact root-caller value.

    Returns ``(root_index_or_None, explicit_input_or_None)``. ``None`` means
    unresolved; ``(None, None)`` is a proven constant operand.
    """
    names = {
        name: index for index, (_param_type, name) in enumerate(root_params)
        if name
    }
    source = (fragment or '').strip()
    if not source:
        return None

    # A signed cast of an unsigned root parameter needs the exact modulo
    # preimage for the destination width, not a negative caller literal.
    if desired == -1 or desired in {INT_MIN, LONG_MIN}:
        cast_key = _signed_integer_cast_key(source)
        if cast_key is not None:
            normalized = _normalize_division_priority_source(source, names)
            direct = re.fullmatch(
                r'\s*\(*\s*([A-Za-z_]\w*)\s*\)*\s*', normalized
            )
            if direct is not None and direct.group(1) in names:
                index = names[direct.group(1)]
                wrapped = _unsigned_cast_preimage(
                    root_params[index][0], desired, cast_key
                )
                if wrapped is not None:
                    return index, wrapped

    normalized = _normalize_division_priority_source(source, names)
    typed_constant = _typed_integer_literal_value(
        _strip_operand_edges(normalized)
    )
    if typed_constant is not None:
        return (None, None) if typed_constant == desired else None
    bitwise_not = re.fullmatch(
        r'\s*~\s*\(*\s*(?P<name>[A-Za-z_]\w*)\s*\)*\s*',
        _strip_operand_edges(normalized),
    )
    if bitwise_not is not None and bitwise_not.group('name') in names:
        index = names[bitwise_not.group('name')]
        param_type = root_params[index][0]
        unsigned_maximum = _unsigned_wrap_input(param_type)
        caller_input = (
            unsigned_maximum - desired
            if unsigned_maximum is not None else -desired - 1
        )
        if _root_value_representable(param_type, caller_input):
            return index, caller_input

    form = _affine_parameter_form(normalized, names)
    if form is not None:
        coefficients, constant, _ordered = form
        if not coefficients:
            return (None, None) if constant == desired else None
        if len(coefficients) == 1:
            index, coefficient = next(iter(coefficients.items()))
            delta = desired - constant
            if coefficient and delta % coefficient == 0:
                caller_input = delta // coefficient
                if not _root_value_representable(
                        root_params[index][0], caller_input):
                    return None
                return (
                    index,
                    None if (
                        caller_input == desired
                        and _natural_root_boundary(
                            root_params[index][0], desired, key_hint
                        )
                    ) else caller_input,
                )

    # A narrow unsigned affine form is still exactly invertible at the
    # positive moderate boundaries used by multiplication.  Do not feed it
    # through the general constant evaluator: unsigned wrap there would need
    # a complete C integer model.  Instead prove that this one witness executes
    # without wrapping.
    unsigned_affine = re.fullmatch(
        r'\s*\(*\s*(?P<name>[A-Za-z_]\w*)\s*\)*\s*'
        r'(?P<op>[+\-])\s*'
        r'(?P<constant>(?:0[xX][0-9A-Fa-f]+|\d+))'
        r'[uU](?:ll|LL|l|L)?\s*',
        _strip_operand_edges(normalized),
    )
    if unsigned_affine is not None and unsigned_affine.group('name') in names:
        index = names[unsigned_affine.group('name')]
        constant_source = unsigned_affine.group('constant')
        constant = int(
            constant_source,
            16 if constant_source.casefold().startswith('0x') else 10,
        )
        caller_input = (
            desired - constant
            if unsigned_affine.group('op') == '+'
            else desired + constant
        )
        maximum = _unsigned_wrap_input(root_params[index][0])
        no_wrap = (
            maximum is not None
            and 0 <= caller_input <= maximum
            and (
                unsigned_affine.group('op') == '+'
                and caller_input <= maximum - constant
                or unsigned_affine.group('op') == '-'
                and caller_input >= constant
            )
        )
        if no_wrap:
            return index, caller_input

    # Prove a bounded simple conditional arm instead of treating a desired
    # literal anywhere in the expression as the value selected by its sole
    # comparison.  The latter confuses ``x==2 ? MIN+1 : MIN`` and can probe the
    # wrong branch while claiming exact coverage.
    conditional = _strip_operand_edges(normalized)
    ternary = re.fullmatch(
        r'(?P<condition>[^?]+)\?(?P<true>[^:]+):(?P<false>[^?:]+)',
        conditional,
    )
    if ternary is not None:
        condition = _strip_operand_edges(ternary.group('condition'))
        comparison = re.fullmatch(
            r'(?P<name>[A-Za-z_]\w*)\s*(?P<op>==|!=)\s*'
            r'(?P<trigger>[^\s]+)',
            condition,
        )
        if comparison is None:
            comparison = re.fullmatch(
                r'(?P<trigger>[^\s]+)\s*(?P<op>==|!=)\s*'
                r'(?P<name>[A-Za-z_]\w*)',
                condition,
            )
        if comparison is not None and comparison.group('name') in names:
            index = names[comparison.group('name')]
            trigger = _exact_constant_value(comparison.group('trigger'))
            true_value = _exact_constant_value(ternary.group('true'))
            false_value = _exact_constant_value(ternary.group('false'))
            if trigger is not None:
                wants_equal = (
                    true_value == desired
                    if comparison.group('op') == '=='
                    else false_value == desired
                )
                wants_unequal = (
                    false_value == desired
                    if comparison.group('op') == '=='
                    else true_value == desired
                )
                candidate = trigger if wants_equal else None
                if candidate is None and wants_unequal:
                    candidate = 0 if trigger != 0 else 1
                if (candidate is not None
                        and _root_value_representable(
                            root_params[index][0], candidate)):
                    return index, candidate
    return None


def _map_reachable_division_role(
        role, callee_params, mapped_arguments, root_params):
    """Map one callee-local division role back to target caller inputs."""
    if not isinstance(role, (tuple, list)) or len(role) < 3:
        return [], 'malformed helper division role'
    numerator_index, denominator_index, key_hint = role[:3]
    numerator_input = role[3] if len(role) >= 4 else None
    denominator_input = role[4] if len(role) >= 5 else None
    if numerator_index is not None and not (
            isinstance(numerator_index, int)
            and 0 <= numerator_index < len(callee_params)):
        return [], 'helper numerator role is out of range'
    if denominator_index is not None and not (
            isinstance(denominator_index, int)
            and 0 <= denominator_index < len(callee_params)):
        return [], 'helper denominator role is out of range'

    if key_hint is not None:
        keyed_minima = [
            (key_hint, SIGNED_DIVISION_OVERFLOW_PAIRS[key_hint][0])
        ] if key_hint in SIGNED_DIVISION_OVERFLOW_PAIRS else []
    elif numerator_index is not None:
        keyed_minima = list(_signed_division_profile(
            callee_params[numerator_index][0]
        )[0])
    else:
        keyed_minima = []
    if not keyed_minima:
        return [], 'helper division width could not be resolved'

    mapped = []
    for key, minimum in keyed_minima:
        if numerator_index is None:
            numerator = (None, None)
        else:
            desired = minimum if numerator_input is None else numerator_input
            numerator = _root_operand_witness(
                mapped_arguments[numerator_index], desired, root_params, key
            )
            if numerator is None:
                continue
        if denominator_index is None:
            denominator = (None, None)
        else:
            desired = -1 if denominator_input is None else denominator_input
            denominator = _root_operand_witness(
                mapped_arguments[denominator_index], desired, root_params, key
            )
            if denominator is None:
                continue
        mapped_role = (
            numerator[0], denominator[0], key,
            numerator[1], denominator[1],
        )
        if not any(value is not None for value in mapped_role[3:]):
            mapped_role = mapped_role[:3]
        if mapped_role not in mapped:
            mapped.append(mapped_role)
    if not mapped:
        return [], 'helper call operands could not be mapped to target inputs'
    return mapped, None


def _division_expression_count_in_body(body, params, resolved_types):
    body = _mask_irrelevant_signed_divisions(body, params, resolved_types)
    return len(re.findall(
        r'(?<!/)/(?![/*])=?|%=?|\b(?:div|ldiv|lldiv|imaxdiv)\s*\(',
        body,
    ))


def _local_division_expression_count(code, fn, params=None):
    if params is None:
        parsed = _parse_sig(code, fn)
        params = parsed[1] if parsed is not None else ()
    body = _evaluated_function_body(code, fn, params)
    if body is None:
        return 0
    parameter_bounds = _evaluated_parameter_bound_expressions(params)
    if parameter_bounds:
        body = parameter_bounds + ';' + body
    return _division_expression_count_in_body(
        body,
        params,
        _resolve_division_param_types(code, params, fn),
    )


def _local_helper_edge_witnesses(code, fn, params):
    """Return exact unary helper inputs for moderate multiply/negation edges."""
    body = _function_body(code, fn)
    if body is None:
        return [], False
    witnesses = []
    has_surface = False
    resolved_types = _resolve_division_param_types(code, params, fn)
    signed_names = [
        name
        for (_param_type, name), resolved_type in zip(params, resolved_types)
        if name and _is_scalar_int(resolved_type)
        and not _type_is_unsigned_integer(resolved_type)
    ]
    normalized_all = _normalize_division_priority_source(body, signed_names)
    for index, ((param_type, name), resolved_type) in enumerate(
            zip(params, resolved_types)):
        if (not name or not _is_scalar_int(resolved_type)
                or _type_is_unsigned_integer(resolved_type)):
            continue
        normalized = normalized_all
        operand = r'\(*\s*\b' + re.escape(name) + r'\b\s*\)*'
        if re.search(operand + r'\s*\*\s*' + operand, normalized):
            has_surface = True
            width = 'long' if _is_long_scalar(resolved_type) else 'int'
            key = (width, 'mul')
            boundary = RESULT_OVERFLOW_BOUNDARIES.get(key)
            if boundary is not None:
                witnesses.append((index, boundary, key))
        constant = (
            r'(?P<factor>[+\-~\s()]*'
            r'(?:0[xX][0-9A-Fa-f]+|\d+)(?:[uUlL]+)?\s*\)*)'
        )
        factor_matches = itertools.chain(
            re.finditer(operand + r'\s*\*\s*' + constant, normalized),
            re.finditer(constant + r'\s*\*\s*' + operand, normalized),
        )
        for factor_match in factor_matches:
            factor = _exact_constant_value(factor_match.group('factor'))
            if factor is None or factor in {-1, 0, 1}:
                continue
            width = 'long' if _is_long_scalar(resolved_type) else 'int'
            boundary = _signed_factor_overflow_boundary(factor, width)
            if boundary is None:
                has_surface = True
                continue
            has_surface = True
            item = (index, boundary, (width, 'mul'))
            if item not in witnesses:
                witnesses.append(item)
        if _has_unary_negative_edge_surface(code, params, fn):
            has_surface = True
            width = 'long' if _is_signed_long_scalar(resolved_type) else 'int'
            key = (width, 'neg')
            minimum = SIGNED_DIVISION_OVERFLOW_PAIRS[(width, 'div')][0]
            item = (index, minimum, key)
            if item not in witnesses:
                witnesses.append(item)

    # An unsigned or floating parameter can still feed signed multiplication
    # after an explicit conversion.  Classify the effective operand casts,
    # rather than the declared parameter type that no longer governs ``*``.
    cast_pattern = _SIMPLE_INTEGER_CAST_RE.pattern
    for index, (_param_type, name) in enumerate(params):
        if not name:
            continue
        casted = (
            r'(?P<left_cast>' + cast_pattern + r')\s*\(*\s*\b'
            + re.escape(name) + r'\b\s*\)*'
            r'\s*\*\s*'
            r'(?P<right_cast>' + cast_pattern + r')\s*\(*\s*\b'
            + re.escape(name) + r'\b\s*\)*'
        )
        for match in re.finditer(casted, body):
            left_key = _signed_integer_cast_key(match.group('left_cast'))
            right_key = _signed_integer_cast_key(match.group('right_cast'))
            if left_key is None or left_key != right_key:
                continue
            boundary = RESULT_OVERFLOW_BOUNDARIES.get(
                (left_key[0], 'mul')
            )
            if boundary is None:
                continue
            has_surface = True
            item = (index, boundary, (left_key[0], 'mul'))
            if item not in witnesses:
                witnesses.append(item)

    # Likewise, preserve a simple signed local copy's dependency on a caller
    # parameter.  Unknown/mutable initializers still mark the surface so the
    # caller fails closed if no exact witness can be rendered.
    local_type = (
        r'(?:(?:const|volatile|restrict)\s+)*'
        r'(?:signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+long|long|short|int|char'
        r'|int(?:_least|_fast)?\d+_t|intmax_t|intptr_t|ptrdiff_t|ssize_t)'
    )
    parameter_indexes = {
        name: index for index, (_param_type, name) in enumerate(params) if name
    }
    for declaration in re.finditer(
            r'\b(?P<type>' + local_type + r')\s+'
            r'(?P<name>[A-Za-z_]\w*)\s*=\s*(?P<value>[^;{}]+);',
            body):
        local_name = declaration.group('name')
        operand = r'\(*\s*\b' + re.escape(local_name) + r'\b\s*\)*'
        if re.search(operand + r'\s*\*\s*' + operand, body) is None:
            continue
        fixed = _exact_constant_value(declaration.group('value'))
        if (fixed is not None and _root_value_representable(
                declaration.group('type'), fixed)):
            continue
        key = _signed_integer_cast_key('(' + declaration.group('type') + ')')
        if key is None:
            continue
        has_surface = True
        normalized = _normalize_division_priority_source(
            declaration.group('value'), parameter_indexes
        )
        direct = re.fullmatch(
            r'\s*\(*\s*([A-Za-z_]\w*)\s*\)*\s*', normalized
        )
        if direct is None or direct.group(1) not in parameter_indexes:
            continue
        boundary = RESULT_OVERFLOW_BOUNDARIES.get((key[0], 'mul'))
        if boundary is None:
            continue
        item = (
            parameter_indexes[direct.group(1)],
            boundary,
            (key[0], 'mul'),
        )
        if item not in witnesses:
            witnesses.append(item)
    # Two signed scalar inputs can amplify one another at the moderate square
    # boundary. Keep transformed multi-input calls fail-closed, while pointer
    # declarators/dereferences and small constant factors remain out of scope.
    for left_index, left_name in enumerate(signed_names):
        left = r'\(*\s*\b' + re.escape(left_name) + r'\b\s*\)*'
        for right_name in signed_names[left_index + 1:]:
            right = r'\(*\s*\b' + re.escape(right_name) + r'\b\s*\)*'
            if (re.search(left + r'\s*\*\s*' + right, normalized_all)
                    or re.search(right + r'\s*\*\s*' + left,
                                 normalized_all)):
                has_surface = True
    return witnesses, has_surface


def _state_proof_enabled() -> bool:
    """``STRICT_C_STATE_PROOF`` opt-in; default-off until native qualification.

    Only a normalized affirmative value enables the source-derived state-proof
    shortcuts below. With the flag unset neither shortcut imports
    ``forced_edge_state``, so the probe selection this module performs is
    byte-identical to the pre-integration audit.
    """
    import os
    return os.getenv("STRICT_C_STATE_PROOF", "").strip().lower() in {"1", "true", "yes", "on"}


def _state_proof_entry():
    """Return ``prove_function_state``, raising if it or its parser is absent.

    ``_prove_function_state`` catches ``ImportError`` and answers ``None``, which
    is right for callers that treat "no proof" as ordinary. Here it is not: with
    the gate explicitly enabled, a missing module or parser must reach the F6
    ``infrastructure_error`` path rather than silently returning the candidate to
    unqualified analysis. Importing both eagerly is what makes that happen.
    """
    import pycparser  # noqa: F401  (absence must fail closed, not skip the proof)
    from .forced_edge_state import prove_function_state
    return prove_function_state


def _local_edge_profiles(
        code, fn, params, *, _additive_probe_depth=0):
    """Return exact local amplification inputs and unresolved surfaces.

    Profiles are ``(assignments, boundary_key, helper_scope_indexes)``.
    Assignments describe values at this function's call boundary; the
    reachable-call walker maps them back through each caller expression before
    adding probes. ``helper_scope_indexes`` marks only small-factor operands
    whose mapped target input must stay in the calibrated moderate range.
    """
    if (_state_proof_enabled()
            and (INT_MIN, INT_MAX) == (-(1 << 31), (1 << 31) - 1)
            and (LONG_MIN, LONG_MAX) == (-(1 << 63), (1 << 63) - 1)):
        if _state_proof_entry()(code, fn) is not None:
            # Complete code-derived proof of this function and its reachable
            # pure callees, for full int parameters; no individual gap is
            # whitelisted.
            return (), False, ()
    body = _function_body(code, fn)
    if body is None:
        return (), False, ('missing function body',)
    resolved_types = _resolve_division_param_types(code, params, fn)
    unblanked_body = body
    body = _blank_unevaluated_expressions(
        body,
        typedefs=_simple_scalar_typedefs(code),
        identifier_types={
            name: resolved_type
            for (_param_type, name), resolved_type in zip(
                params, resolved_types
            ) if name
        },
    )
    if body == _UNEVALUATED_PROJECTION_GAP_MARKER:
        return (), True, ('unevaluated projection capacity exceeded',)
    parameter_bounds = _evaluated_parameter_bound_expressions(params)
    if parameter_bounds:
        body = parameter_bounds + ';' + body
    analysis_params = [
        (resolved_type, name)
        for (_param_type, name), resolved_type in zip(params, resolved_types)
    ]
    parameter_indexes = {
        name: index for index, (_param_type, name) in enumerate(params) if name
    }
    parameter_types = {
        name: resolved_type
        for (_param_type, name), resolved_type in zip(params, resolved_types)
        if name
    }
    local_typedefs = _simple_scalar_typedefs(body)
    located = _find_function_definition(code, fn)
    file_typedefs = _simple_scalar_typedefs(
        code[:located['match'].start()] if located is not None else code
    )
    local_typedef_counts = {}
    nested_local_typedefs = set()
    for declaration in re.finditer(
            r'\btypedef\s+(?:_Atomic\s*\(\s*[^;{}()]+\s*\)'
            r'|[^;{}()]+?)\s+(?P<alias>[A-Za-z_]\w*)\s*;', body):
        alias = declaration.group('alias')
        local_typedef_counts[alias] = local_typedef_counts.get(alias, 0) + 1
        prefix = body[:declaration.start()]
        if prefix.count('{') != prefix.count('}'):
            nested_local_typedefs.add(alias)
    ambiguous_local_typedefs = {
        alias for alias, count in local_typedef_counts.items() if count != 1
    } | nested_local_typedefs | (set(local_typedefs) & set(file_typedefs))
    local_typedefs = {
        alias: target for alias, target in local_typedefs.items()
        if alias not in ambiguous_local_typedefs
    }
    local_bindings = {}
    local_types = {}
    ambiguous_shadowed_parameters = set()
    shadowed_parameter_declarations = {}
    unresolved = []
    profiles = []
    has_surface = False

    additive_remainders = tuple(re.finditer(r'%=?', body))
    if (len(additive_remainders)
            > _MAX_ADDITIVE_REMAINDER_EXPRESSIONS):
        additive_remainders = additive_remainders[
            :_MAX_ADDITIVE_REMAINDER_EXPRESSIONS
        ]
        has_surface = True
        unresolved.append(
            f'{fn}: pre-remainder additive expression scan capacity '
            'exceeded'
        )

    declaration_type = (
        r'(?:(?:const|volatile|restrict|static)\s+)*'
        r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+long|long|short|int|char|float|double'
        r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
        r'|ptrdiff_t|size_t|ssize_t'
        r'|(?:struct|union|enum)\s+[A-Za-z_]\w*|[A-Za-z_]\w*)'
    )
    file_prefix = code[:located['match'].start()] if located is not None else ''
    global_types = {}
    for declaration in re.finditer(
            r'(?:^|(?<=[;}]))\s*(?!(?:typedef)\b)'
            r'(?:(?:static|extern|const|volatile)\s+)*'
            r'(?P<type>' + declaration_type + r')\s+'
            r'(?P<pointers>(?:\*\s*)*)'
            r'(?P<name>[A-Za-z_]\w*)'
            r'(?P<arrays>(?:\s*\[[^]]*\])*)\s*'
            r'(?:=[^;]*)?;', file_prefix):
        prefix = file_prefix[:declaration.start()]
        if prefix.count('{') != prefix.count('}'):
            continue
        name = declaration.group('name')
        declared_type = (
            declaration.group('type') + ' ' + declaration.group('pointers')
            + declaration.group('arrays')
        ).strip()
        global_types[name] = _resolve_division_param_types(
            code, [(declared_type, name)], fn
        )[0]
    ambiguous_shadowed_globals = set()
    local_declaration_counts = {}
    loop_shadowed_names = set()
    syntax_only_star_offsets = set()
    for loop_declaration in re.finditer(
            r'\bfor\s*\(\s*(?P<type>' + declaration_type + r')\s+'
            r'(?P<pointers>(?:\*\s*)*)'
            r'(?P<name>[A-Za-z_]\w*)\b', body):
        syntax_only_star_offsets.update(
            loop_declaration.start('pointers') + star.start()
            for star in re.finditer(r'\*', loop_declaration.group('pointers'))
        )
        name = loop_declaration.group('name')
        if name in parameter_indexes or name in global_types:
            loop_shadowed_names.add(name)
            continue
        declared_type = (
            loop_declaration.group('type')
            + ' ' + loop_declaration.group('pointers')
        ).strip()
        local_types[name] = _resolve_division_param_types(
            code, [(declared_type, name)], fn
        )[0]
    local_initializers = {}
    local_initializer_ends = {}
    local_initializer_is_single_declarator = {}
    local_initializer_is_exact_scalar = {}
    local_declaration_ends = {}
    for statement in re.finditer(
            r'(?:^|(?<=[;{}]))\s*'
            r'(?!(?:return|if|for|while|switch|case|sizeof|_Generic)\b)'
            r'(?P<type>' + declaration_type + r')\s+'
            r'(?P<declarators>[^;]+);', body):
        base_type = statement.group('type').strip()
        declarator_text = statement.group('declarators')
        declarators = _split_top_level_params(declarator_text)
        declarator_cursor = 0
        for declarator in declarators:
            declarator_offset = declarator_text.find(
                declarator, declarator_cursor
            )
            if declarator_offset < 0:
                # The bounded splitter only trims whitespace, but keep a
                # missed offset fail-visible instead of guessing which stars
                # are declarator syntax.
                declarator_offset = None
            else:
                declarator_cursor = declarator_offset + len(declarator)
            declaration = re.fullmatch(
                r'\s*(?P<pointers>(?:\*\s*(?:const|volatile|restrict)?\s*)*)'
                r'(?P<name>[A-Za-z_]\w*)'
                r'(?P<arrays>(?:\s*\[[^]]*\])*)\s*'
                r'(?:=(?!=)\s*(?P<value>.*))?',
                declarator,
                re.S,
            )
            if declaration is None:
                continue
            if declarator_offset is not None:
                syntax_only_star_offsets.update(
                    statement.start('declarators') + declarator_offset
                    + declaration.start('pointers') + star.start()
                    for star in re.finditer(
                        r'\*', declaration.group('pointers')
                    )
                )
            name = declaration.group('name')
            local_declaration_counts[name] = (
                local_declaration_counts.get(name, 0) + 1
            )
            declared_type = (
                base_type + ' ' + declaration.group('pointers')
                + declaration.group('arrays')
            ).strip()
            if name in parameter_indexes:
                ambiguous_shadowed_parameters.add(name)
                shadowed_parameter_declarations.setdefault(name, []).append({
                    'type': _resolve_division_param_types(
                        code, [(declared_type, name)], fn
                    )[0],
                    'initializer': (
                        declaration.group('value').strip()
                        if declaration.group('value') is not None else None
                    ),
                    'start': statement.start('type'),
                    'end': statement.end(),
                    'depth': (
                        body[:statement.start('type')].count('{')
                        - body[:statement.start('type')].count('}')
                    ),
                })
                continue
            if name in global_types:
                ambiguous_shadowed_globals.add(name)
                continue
            local_types[name] = _resolve_division_param_types(
                code, [(declared_type, name)], fn
            )[0]
            local_declaration_ends[name] = statement.end()
            if declaration.group('value') is not None:
                local_initializers[name] = declaration.group('value').strip()
                local_initializer_ends[name] = statement.end()
                local_initializer_is_single_declarator[name] = (
                    len(declarators) == 1
                )
                local_initializer_is_exact_scalar[name] = bool(
                    declarator_offset is not None
                    and not declaration.group('pointers')
                    and not declaration.group('arrays')
                    and _is_scalar_int(local_types.get(name))
                )

    ambiguous_local_names = {
        name for name, count in local_declaration_counts.items() if count > 1
    }

    declarations = list(re.finditer(
        r'(?:^|(?<=[;{}]))\s*'
        r'(?!(?:return|if|for|while|switch|case|sizeof|_Generic)\b)'
        r'(?P<type>' + declaration_type + r')\s+'
        r'(?P<name>[A-Za-z_]\w*)\s*=(?!=)\s*(?P<value>[^;{}]+);',
        body,
    ))
    by_name = {}
    for declaration in declarations:
        by_name.setdefault(declaration.group('name'), []).append(declaration)
    for name, matches in by_name.items():
        if name in ambiguous_local_names:
            continue
        if name in parameter_indexes:
            ambiguous_shadowed_parameters.add(name)
            continue
        if name in global_types:
            ambiguous_shadowed_globals.add(name)
            continue
        if len(matches) != 1:
            continue
        declaration = matches[0]
        local_types[name] = _resolve_division_param_types(
            code, [(declaration.group('type'), name)], fn
        )[0]
        remainder = (
            body[:declaration.start()]
            + ' ' * (declaration.end() - declaration.start())
            + body[declaration.end():]
        )
        escaped = re.escape(name)
        if re.search(
                r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                r'[+\-*/%&|^]|<<|>>)?=(?!=)'
                r'|&\s*\b' + escaped + r'\b',
                remainder):
            continue
        local_bindings[name] = declaration.group('value').strip()

    # Pointer stars inside scalar casts/type names are syntax, not evaluated
    # multiplication.  Record only the pointer portion; any product in a cast
    # operand or declaration initializer remains in the central scan below.
    for cast in re.finditer(
            r'\(\s*(?P<type>' + declaration_type + r')\s*'
            r'(?P<pointers>(?:\*\s*(?:const|volatile|restrict)?\s*)+)\)',
            body):
        syntax_only_star_offsets.update(
            cast.start('pointers') + star.start()
            for star in re.finditer(r'\*', cast.group('pointers'))
        )

    # A block-scope enumerator is an ``int`` constant, regardless of the
    # compatible type later selected for the enum itself.  Resolve only
    # unique, top-level, explicit signed-literal definitions whose declaration
    # precedes every use.  Nested scopes, duplicate ordinary identifiers,
    # implicit/computed values, and values outside ``int`` remain fail-visible.
    enum_candidates = {}
    enum_counts = {}
    enum_declarations = list(re.finditer(
        r'\benum(?:\s+[A-Za-z_]\w*)?\s*\{(?P<items>[^{}]*)\}\s*;',
        body,
    ))
    for enum_declaration in enum_declarations:
        prefix = body[:enum_declaration.start()]
        top_level = prefix.count('{') == prefix.count('}')
        for item in _split_top_level_params(enum_declaration.group('items')):
            enumerator = re.fullmatch(
                r'\s*(?P<name>[A-Za-z_]\w*)\s*'
                r'(?:=\s*(?P<value>[+\-]?(?:0[xX][0-9A-Fa-f]+'
                r'|0[0-7]*|[1-9][0-9]*|0)(?:ll|LL|l|L)?))?\s*',
                item,
            )
            if enumerator is None:
                continue
            name = enumerator.group('name')
            enum_counts[name] = enum_counts.get(name, 0) + 1
            value_text = enumerator.group('value')
            value = (
                _exact_constant_value(value_text)
                if value_text is not None else None
            )
            if (top_level and value is not None
                    and INT_MIN <= value <= INT_MAX):
                enum_candidates[name] = (
                    value, enum_declaration.start(), enum_declaration.end()
                )
    for name, (value, declaration_start, declaration_end) in (
            enum_candidates.items()):
        if (enum_counts.get(name) != 1
                or name in parameter_indexes
                or name in global_types
                or name in local_types
                or name in local_declaration_counts
                or name in file_typedefs
                or name in local_typedefs):
            continue
        without_declaration = (
            body[:declaration_start]
            + ' ' * (declaration_end - declaration_start)
            + body[declaration_end:]
        )
        occurrences = list(re.finditer(
            r'\b' + re.escape(name) + r'\b', without_declaration
        ))
        if not occurrences or any(
                occurrence.start() < declaration_end
                for occurrence in occurrences):
            continue
        local_types[name] = 'int'
        local_bindings[name] = str(value)

    object_assignments = list(re.finditer(
        r'(?<![=!<>])\b(?P<lhs>[A-Za-z_]\w*'
        r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|(?:\s*\[[^]]*\]))*)'
        r'\s*(?:[+\-*/%&|^]|<<|>>)?=(?!=)\s*(?P<value>[^;]+);', body
    ))
    tainted_names = set(parameter_indexes)
    tainted_object_roots = set()
    for _round in range(len(object_assignments) + 1):
        changed = False
        for assignment in object_assignments:
            base_match = re.match(r'[A-Za-z_]\w*', assignment.group('lhs'))
            if base_match is None:
                continue
            base = base_match.group(0)
            value = assignment.group('value')
            for _binding_round in range(4):
                updated = _substitute_parameter_expressions(
                    value, local_bindings
                )
                if updated == value:
                    break
                value = updated
            if not any(
                    re.search(r'\b' + re.escape(name) + r'\b', value)
                    for name in tainted_names):
                continue
            if base not in tainted_names:
                tainted_names.add(base)
                changed = True
            if base not in local_types and base not in parameter_indexes:
                tainted_object_roots.add(base)
        if not changed:
            break

    def expand(fragment):
        expanded = fragment or ''
        for _round in range(4):
            updated = _substitute_parameter_expressions(
                expanded, local_bindings
            )
            if updated == expanded:
                break
            expanded = updated
        return expanded

    def outer_cast_type(fragment):
        source = _strip_operand_edges(fragment)
        direct = _outer_scalar_cast_type(source)
        if direct is not None:
            return direct
        alias = re.match(
            r'^\s*\(\s*(?P<type>[A-Za-z_]\w*)\s*\)', source
        )
        if alias is None:
            return None
        alias_name = alias.group('type')
        if alias_name in ambiguous_local_typedefs:
            return '__ambiguous_scalar_typedef__'
        if alias_name in local_typedefs:
            return local_typedefs[alias_name]
        resolved = _resolve_division_param_types(
            code, [(alias_name, '_value')], fn
        )[0]
        return resolved if resolved != alias_name else None

    def scalar_bounds(type_text):
        tokens = {
            token.casefold()
            for token in re.findall(r'[A-Za-z_]\w*', type_text or '')
        }
        if not _is_scalar_int(type_text):
            return None
        unsigned = _type_is_unsigned_integer(type_text)
        if tokens & {'_bool', 'bool'}:
            return (0, 1)
        if tokens & {'char', 'int8_t', 'uint8_t',
                     'int_least8_t', 'uint_least8_t',
                     'int_fast8_t', 'uint_fast8_t'}:
            return (0, 255) if unsigned else (-128, 127)
        if tokens & {'short', 'int16_t', 'uint16_t',
                     'int_least16_t', 'uint_least16_t'}:
            return (0, 65535) if unsigned else (-32768, 32767)
        if _is_long_scalar(type_text):
            return (0, _ULONG_MAX) if unsigned else (LONG_MIN, LONG_MAX)
        return (0, _UINT_MAX) if unsigned else (INT_MIN, INT_MAX)

    def member_scalar_type(source):
        """Resolve bounded recursive pointer/array/member lvalue types."""

        def remove_layer(type_text):
            pointer_array = re.sub(r'\(\s*\*\s*\)', '', type_text, count=1)
            if pointer_array != type_text:
                return pointer_array.strip()
            pointer = re.sub(r'\*\s*$', '', type_text, count=1)
            if pointer != type_text:
                return pointer.strip()
            array = re.sub(r'\s*\[[^]]*\]', '', type_text, count=1)
            return array.strip() if array != type_text else None

        def field_type(base_type, field_name):
            tag = re.search(r'\b(struct|union)\s+([A-Za-z_]\w*)', base_type)
            if tag is None:
                return None
            definitions = list(re.finditer(
                r'\b' + tag.group(1) + r'\s+' + re.escape(tag.group(2))
                + r'\s*\{(?P<body>[^{}]*)\}', code or '',
            ))
            # Reused tags can denote different types in nested C scopes. A
            # lexical resolver cannot choose one safely, so keep the product
            # visible to the fail-closed lvalue fallback.
            if len(definitions) != 1:
                return None
            definition = definitions[0]
            field = re.search(
                r'(?:^|;)\s*(?P<type>[^;{}]*?)\b'
                + re.escape(field_name)
                + r'\b(?P<arrays>(?:\s*\[[^]]*\])*)\s*(?:;|$)',
                definition.group('body'),
            )
            if field is None:
                return None
            return (field.group('type') + field.group('arrays')).strip()

        def resolve(fragment, depth=0):
            if depth > 8:
                return None
            compact = _strip_operand_edges(fragment)
            direct = re.fullmatch(r'([A-Za-z_]\w*)', compact)
            if direct is not None:
                return (
                    parameter_types.get(direct.group(1))
                    or local_types.get(direct.group(1))
                    or global_types.get(direct.group(1))
                )
            member = re.fullmatch(
                r'(?P<base>.+)(?P<op>->|\.)\s*'
                r'(?P<field>[A-Za-z_]\w*)', compact,
            )
            if member is not None:
                base_type = resolve(member.group('base'), depth + 1)
                if base_type is None:
                    return None
                if member.group('op') == '->':
                    base_type = remove_layer(base_type)
                    if base_type is None:
                        return None
                return field_type(base_type, member.group('field'))
            indexed = re.fullmatch(r'(?P<base>.+)\[[^][]*\]', compact)
            if indexed is not None:
                base_type = resolve(indexed.group('base'), depth + 1)
                return remove_layer(base_type) if base_type is not None else None
            dereference = re.fullmatch(r'\*\s*(?P<base>.+)', compact)
            if dereference is not None:
                base_type = resolve(dereference.group('base'), depth + 1)
                return remove_layer(base_type) if base_type is not None else None
            return None

        return resolve(source)

    def integer_model(type_text):
        """Return promoted GCC-13/LP64 integer kind, rank, and bounds."""
        if not _is_scalar_int(type_text):
            return None
        bounds = scalar_bounds(type_text)
        if bounds is None:
            return None
        tokens = {
            token.casefold()
            for token in re.findall(r'[A-Za-z_]\w*', type_text or '')
        }
        rank = 4 if _is_long_scalar(type_text) else (
            2 if tokens & {
                'short', 'int16_t', 'uint16_t',
                'int_least16_t', 'uint_least16_t',
            } else 1 if tokens & {
                'char', 'int8_t', 'uint8_t',
                'int_least8_t', 'uint_least8_t',
                'int_fast8_t', 'uint_fast8_t', '_bool',
            } else 3
        )
        unsigned = _type_is_unsigned_integer(type_text)
        # GCC-13 on the calibrated Linux lane promotes every supported
        # 8/16-bit integer spelling to signed int.
        if rank < 3 and bounds[1] <= INT_MAX:
            return ('signed', 3, INT_MIN, INT_MAX, 'int')
        width = 'long' if rank >= 4 else 'int'
        return (
            'unsigned' if unsigned else 'signed',
            rank,
            bounds[0],
            bounds[1],
            width,
        )

    def usual_model(left, right):
        """Apply the calibrated C11 usual arithmetic conversions."""
        if left is None or right is None:
            return None
        if left[0] == 'unknown' or right[0] == 'unknown':
            return None
        if left[0] == 'float' or right[0] == 'float':
            return ('float', max(left[1], right[1]), None, None, None)
        if left[0] == right[0]:
            return left if left[1] >= right[1] else right
        unsigned = left if left[0] == 'unsigned' else right
        signed = right if left[0] == 'unsigned' else left
        if unsigned[1] >= signed[1]:
            return unsigned
        if signed[3] >= unsigned[3]:
            return signed
        maximum = _ULONG_MAX if signed[1] >= 4 else _UINT_MAX
        return ('unsigned', signed[1], 0, maximum, signed[4])

    def fragment_model(fragment):
        """Infer the bounded effective scalar type of one operand."""
        original = _strip_operand_edges(fragment)
        if re.fullmatch(r'!\s*.+', original, re.S):
            return integer_model('int')
        bitwise_not = re.fullmatch(r'~\s*(?P<value>.+)', original, re.S)
        if bitwise_not is not None:
            return fragment_model(bitwise_not.group('value'))
        cast_type = outer_cast_type(original)
        if cast_type is not None:
            if cast_type == '__ambiguous_scalar_typedef__':
                return ('unknown', 0, None, None, None)
            if _type_is_nonintegral(cast_type):
                return ('float', 6 if 'long' in cast_type else 5,
                        None, None, None)
            return integer_model(cast_type)

        direct = _direct_operand_name(original)
        direct_type = local_types.get(direct) or parameter_types.get(direct)
        lvalue_type = member_scalar_type(original)
        if direct_type is not None or lvalue_type is not None:
            declared = direct_type or lvalue_type
            if _type_is_nonintegral(declared):
                return ('float', 6 if 'long' in declared else 5,
                        None, None, None)
            return integer_model(declared)

        source = expand(original)
        cast_type = outer_cast_type(source)
        if cast_type is not None:
            if cast_type == '__ambiguous_scalar_typedef__':
                return ('unknown', 0, None, None, None)
            if _type_is_nonintegral(cast_type):
                return ('float', 6 if 'long' in cast_type else 5,
                        None, None, None)
            return integer_model(cast_type)
        lvalue_type = member_scalar_type(source)
        if lvalue_type is not None:
            if _type_is_nonintegral(lvalue_type):
                return ('float', 5, None, None, None)
            return integer_model(lvalue_type)

        parts = _split_top_level_params(source)
        if len(parts) > 1:
            return fragment_model(parts[-1])

        depth = 0
        question = colon = None
        for index, char in enumerate(source):
            depth += (char == '(') - (char == ')')
            if depth == 0 and char == '?' and question is None:
                question = index
            elif depth == 0 and char == ':' and question is not None:
                colon = index
                break
        if question is not None and colon is not None:
            return usual_model(
                fragment_model(source[question + 1:colon]),
                fragment_model(source[colon + 1:]),
            )

        call = re.fullmatch(r'([A-Za-z_]\w*)\s*\((.*)\)', source, re.S)
        if call is not None:
            called = _parse_sig(code, call.group(1))
            if called is not None:
                return_type = called[0]
                if _type_is_nonintegral(return_type):
                    return ('float', 5, None, None, None)
                return integer_model(return_type)
            return ('unknown', 0, None, None, None)
        composite_call = re.fullmatch(
            r'\(\s*(?:[*&]\s*)?(?P<name>[A-Za-z_]\w*)\s*\)\s*'
            r'\((?P<arguments>.*)\)', source, re.S,
        )
        if composite_call is not None:
            called = _parse_sig(code, composite_call.group('name'))
            if called is not None:
                return_type = called[0]
                if _type_is_nonintegral(return_type):
                    return ('float', 5, None, None, None)
                return integer_model(return_type)
            return ('unknown', 0, None, None, None)
        if re.search(r'(?:\)|\]|\b[A-Za-z_]\w*)\s*\(', source):
            return ('unknown', 0, None, None, None)

        if (re.match(r'^\s*!', source)
                or re.search(r'(?:==|!=|<=|>=|&&|\|\||(?<!<)<(?!<)|(?<![-])(?<!>)>(?!>))',
                             source)):
            return ('signed', 3, INT_MIN, INT_MAX, 'int')
        if re.match(r'^\s*(?:sizeof\b|_Alignof\b)', source):
            return ('unsigned', 4, 0, _ULONG_MAX, 'long')

        literal = re.fullmatch(
            r'[+\-]?(?P<value>0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
            r'(?P<suffix>[uUlL]*)', source,
        )
        if literal is not None:
            token = literal.group('value')
            base = 16 if token.casefold().startswith('0x') else (
                8 if len(token) > 1 and token.startswith('0') else 10
            )
            value = int(token, base)
            suffix = literal.group('suffix').casefold()
            if suffix not in {
                    '', 'u', 'l', 'ul', 'lu', 'll', 'ull', 'llu'}:
                return None
            if 'u' in suffix:
                if value > _ULONG_MAX:
                    return None
                unsigned = True
                rank = 4 if 'l' in suffix or value > _UINT_MAX else 3
            elif 'l' in suffix:
                if value <= LONG_MAX:
                    unsigned, rank = False, 4
                elif base != 10 and value <= _ULONG_MAX:
                    unsigned, rank = True, 4
                else:
                    return None
            elif base == 10:
                if value <= INT_MAX:
                    unsigned, rank = False, 3
                elif value <= LONG_MAX:
                    unsigned, rank = False, 4
                else:
                    return None
            elif value <= INT_MAX:
                unsigned, rank = False, 3
            elif value <= _UINT_MAX:
                unsigned, rank = True, 3
            elif value <= LONG_MAX:
                unsigned, rank = False, 4
            elif value <= _ULONG_MAX:
                unsigned, rank = True, 4
            else:
                return None
            maximum = _ULONG_MAX if rank == 4 else _UINT_MAX
            minimum = 0 if unsigned else (LONG_MIN if rank == 4 else INT_MIN)
            signed_maximum = LONG_MAX if rank == 4 else INT_MAX
            return (
                'unsigned' if unsigned else 'signed', rank, minimum,
                maximum if unsigned else signed_maximum,
                'long' if rank == 4 else 'int',
            )
        if re.fullmatch(
                r'[+\-]?(?:\d+\.\d*|\.\d+|\d+[eE][+\-]?\d+)'
                r'(?:[fFlL])?', source):
            return ('float', 5, None, None, None)

        exact_constant = _exact_constant_value(source)
        if exact_constant is not None:
            long_spelling = bool(
                re.search(
                    r'\b(?:LONG_MIN|LLONG_MIN|INT64_MIN|INT_LEAST64_MIN'
                    r'|INTMAX_MIN|INTPTR_MIN|PTRDIFF_MIN)\b', source
                )
                or re.search(
                    r'(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)'
                    r'(?:ll|LL|l|L)\b', source,
                )
            )
            if not long_spelling and INT_MIN <= exact_constant <= INT_MAX:
                return integer_model('int')
            if LONG_MIN <= exact_constant <= LONG_MAX:
                return integer_model('long')

        dependencies = []
        for name in parameter_indexes:
            if re.search(r'\b' + re.escape(name) + r'\b', source):
                model = integer_model(parameter_types[name])
                if model is None:
                    if _type_is_nonintegral(parameter_types[name]):
                        model = ('float', 5, None, None, None)
                    else:
                        return None
                dependencies.append(model)
        if not dependencies:
            return None
        model = dependencies[0]
        for dependency in dependencies[1:]:
            model = usual_model(model, dependency)
        # An unsigned-suffixed literal participates in the expression type.
        if re.search(
                r'\b(?:0[xX][0-9A-Fa-f]+|\d+)[uU](?:ll|LL|l|L)?\b',
                source):
            literal = ('unsigned', 4, 0, _ULONG_MAX, 'long') if re.search(
                r'\b(?:0[xX][0-9A-Fa-f]+|\d+)[uU](?:ll|LL|l|L)\b',
                source,
            ) else ('unsigned', 3, 0, _UINT_MAX, 'int')
            model = usual_model(model, literal)
        if re.search(
                r'(?<![A-Za-z_]\w)(?:\d+\.\d*|\.\d+'
                r'|\d+[eE][+\-]?\d+)(?:[fFlL])?', source):
            model = usual_model(model, ('float', 5, None, None, None))
        return model

    def signed_width(fragment):
        model = fragment_model(fragment)
        return model[4] if model is not None and model[0] == 'signed' else None

    def identity_conditional_arm(fragment):
        """Collapse a side-effect-free conditional whose arms are identical."""
        source = _strip_operand_edges(fragment)
        ternary = re.fullmatch(
            r'(?P<condition>[^?:]+)\?(?P<true>[^?:]+):(?P<false>[^?:]+)',
            source,
        )
        if ternary is None:
            return None
        condition = _strip_operand_edges(ternary.group('condition'))
        condition_name = re.fullmatch(r'!?\s*([A-Za-z_]\w*)', condition)
        if (condition_name is None
                or condition_name.group(1) not in parameter_indexes
                or 'volatile' in parameter_types[condition_name.group(1)]):
            return None
        true_arm = _strip_operand_edges(ternary.group('true'))
        false_arm = _strip_operand_edges(ternary.group('false'))
        if re.sub(r'\s+', '', true_arm) != re.sub(r'\s+', '', false_arm):
            return None
        return true_arm

    def local_projection_initializer(fragment, offset):
        """Map one untouched single-slot local aggregate back to its input."""
        source = _strip_operand_edges(fragment)
        member = re.fullmatch(
            r'(?P<base>[A-Za-z_]\w*)\s*\.\s*'
            r'(?P<field>[A-Za-z_]\w*)',
            source,
        )
        indexed = re.fullmatch(
            r'(?P<base>[A-Za-z_]\w*)\s*\[\s*0\s*\]', source
        )
        projection = member or indexed
        if projection is None:
            return None
        base = projection.group('base')
        initializer = local_initializers.get(base)
        declaration_end = local_initializer_ends.get(base)
        if (initializer is None or declaration_end is None
                or not local_initializer_is_single_declarator.get(base, False)
                or base in ambiguous_local_names
                or declaration_end >= offset):
            return None

        # No earlier use means no hidden alias, mutation, or escape can have
        # changed this local aggregate before the product statement.
        statement_start = max(
            body.rfind(delimiter, 0, offset) for delimiter in ';{}'
        )
        operand_start = body.rfind(
            source, statement_start + 1, offset
        )
        if (statement_start + 1 < declaration_end
                or operand_start < 0
                or re.search(
                    r'\b' + re.escape(base) + r'\b',
                    body[declaration_end:statement_start + 1]
                    + body[statement_start + 1:operand_start],
                )):
            return None
        single = re.fullmatch(
            r'\{\s*(?P<value>[^,{}]+)\s*,?\s*\}', initializer, re.S
        )
        if single is None:
            return None

        if member is not None:
            base_type = local_types.get(base, '')
            tag = re.fullmatch(r'\s*(?:const\s+|volatile\s+)*'
                               r'(struct|union)\s+([A-Za-z_]\w*)\s*',
                               base_type)
            if tag is None:
                return None
            definitions = list(re.finditer(
                r'\b' + tag.group(1) + r'\s+' + re.escape(tag.group(2))
                + r'\s*\{(?P<body>[^{}]*)\}', code or '',
            ))
            if len(definitions) != 1:
                return None
            fields = [
                item.strip() for item in definitions[0].group('body').split(';')
                if item.strip()
            ]
            if (len(fields) != 1
                    or re.search(
                        r'\b' + re.escape(member.group('field'))
                        + r'\s*(?:\[[^]]*\])?\s*$', fields[0],
                    ) is None):
                return None
        elif '[' not in local_types.get(base, ''):
            return None

        value = _strip_operand_edges(single.group('value'))
        direct = _direct_operand_name(value)
        if direct not in parameter_indexes:
            return None
        escaped = re.escape(direct)
        if re.search(
                r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                r'[+\-*/%&|^]|<<|>>)?=(?!=)'
                r'|(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                body[declaration_end:offset]):
            return None
        projection_model = fragment_model(source)
        value_model = fragment_model(value)
        if (projection_model is None or value_model is None
                or projection_model != value_model):
            return None
        return value

    def fixed_projection_write_is_unconditional(
            segment, access_start, declaration_end):
        """Accept only a top-level assignment reached on every local path."""
        absolute_start = declaration_end + access_start
        declaration_depth = (
            body[:declaration_end].count('{')
            - body[:declaration_end].count('}')
        )
        assignment_depth = (
            body[:absolute_start].count('{')
            - body[:absolute_start].count('}')
        )
        if declaration_depth != assignment_depth:
            return False
        prefix = segment[:access_start]
        if (re.search(r'\bgoto\b', prefix)
                or re.search(
                    r'(?:^|[;{}])\s*[A-Za-z_]\w*\s*:', prefix, re.M
                )):
            return False
        statement_start = max(
            prefix.rfind(delimiter) for delimiter in ';{}'
        )
        statement_prefix = prefix[statement_start + 1:]
        return re.search(
            r'\b(?:if|else|for|while|switch|case|default|do)\b'
            r'|&&|\|\||\?', statement_prefix,
        ) is None

    def local_fixed_index_assignment(fragment, offset):
        """Map one untouched fixed-index local array slot to its assignment."""
        source = _strip_operand_edges(fragment)
        indexed = re.fullmatch(
            r'(?P<base>[A-Za-z_]\w*)\s*\[\s*'
            r'(?P<index>[^][;]+)\s*\]', source,
        )
        if indexed is None:
            return None
        base = indexed.group('base')
        declared_type = local_types.get(base)
        declaration_end = local_declaration_ends.get(base)
        if (declared_type is None or declaration_end is None
                or local_declaration_counts.get(base) != 1
                or base in ambiguous_local_names
                or base in parameter_indexes or base in global_types
                or base in local_initializers
                or 'volatile' in declared_type):
            return None
        array = re.fullmatch(
            r'(?P<element>[^][*]+?)\s*\[\s*(?P<extent>[^][;]+)\s*\]',
            declared_type,
        )
        if array is None:
            return None
        extent = _exact_constant_value(expand(array.group('extent')))
        target_index = _exact_constant_value(expand(indexed.group('index')))
        if (extent is None or target_index is None
                or extent <= 0 or not 0 <= target_index < extent):
            return None

        before = body.rfind(source, declaration_end, offset)
        after = body.find(source, offset)
        candidates = [position for position in (before, after)
                      if position >= declaration_end]
        if not candidates:
            return None
        operand_start = min(candidates, key=lambda position: abs(position - offset))
        segment = body[declaration_end:operand_start]
        access_pattern = re.compile(
            r'\b' + re.escape(base)
            + r'\s*\[\s*(?P<index>[^][;]+)\s*\]'
        )
        accesses = list(access_pattern.finditer(segment))
        if not accesses:
            return None
        masked = list(segment)
        assigned_indexes = set()
        target_assignment = None
        for access in accesses:
            index = _exact_constant_value(expand(access.group('index')))
            if index is None or not 0 <= index < extent:
                return None
            prefix = segment[:access.start()]
            suffix = segment[access.end():]
            if (re.search(r'(?:\+\+|--|(?<!&)&)\s*$', prefix)
                    or re.match(r'\s*(?:\+\+|--)', suffix)):
                return None
            assignment = re.match(
                r'\s*(?P<operator>(?:[+\-*/%&|^]|<<|>>)?=)(?!=)\s*',
                suffix,
            )
            for position in range(access.start(), access.end()):
                masked[position] = ' '
            if assignment is None:
                if index not in assigned_indexes:
                    return None
                continue
            if assignment.group('operator') != '=' or index in assigned_indexes:
                return None
            if (index == target_index
                    and not fixed_projection_write_is_unconditional(
                        segment, access.start(), declaration_end
                    )):
                return None
            rhs_start = access.end() + assignment.end()
            rhs_end = segment.find(';', rhs_start)
            if rhs_end < 0:
                return None
            rhs = segment[rhs_start:rhs_end].strip()
            if (not rhs or re.search(r'\b' + re.escape(base) + r'\b', rhs)
                    or re.search(r'(?:\+\+|--|(?<![=!<>])=(?!=)|'
                                 r'(?<!&)&(?!&))', rhs)
                    or (index == target_index and re.search(
                        r'\b[A-Za-z_]\w*\s*\(', rhs
                    ))):
                return None
            assigned_indexes.add(index)
            if index == target_index:
                target_assignment = (rhs, declaration_end + rhs_end + 1)
        if re.search(r'\b' + re.escape(base) + r'\b', ''.join(masked)):
            return None
        if target_assignment is None:
            return None
        assigned, assignment_end = target_assignment
        dependencies = set(re.findall(r'\b[A-Za-z_]\w*\b', assigned))
        tail = body[assignment_end:operand_start]
        for dependency in dependencies:
            if dependency not in parameter_types and dependency not in local_types:
                continue
            escaped_dependency = re.escape(dependency)
            if re.search(
                    r'(?:\+\+|--)\s*\b' + escaped_dependency + r'\b'
                    r'|\b' + escaped_dependency
                    + r'\b\s*(?:\+\+|--|'
                    r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                    r'|(?<!&)&(?!&)\s*(?:\(\s*)?'
                    + escaped_dependency + r'\b', tail):
                return None
        projection_model = fragment_model(source)
        assignment_model = fragment_model(assigned)
        if (projection_model is None or assignment_model is None
                or projection_model != assignment_model):
            return None
        return assigned

    def local_fixed_member_assignment(fragment, offset):
        """Map one untouched local struct field to its exact assignment."""
        source = _strip_operand_edges(fragment)
        member = re.fullmatch(
            r'(?P<base>[A-Za-z_]\w*)\s*\.\s*'
            r'(?P<field>[A-Za-z_]\w*)', source,
        )
        if member is None:
            return None
        base = member.group('base')
        declared_type = local_types.get(base)
        declaration_end = local_declaration_ends.get(base)
        if (declared_type is None or declaration_end is None
                or local_declaration_counts.get(base) != 1
                or base in ambiguous_local_names
                or base in parameter_indexes or base in global_types
                or base in local_initializers
                or 'volatile' in declared_type):
            return None
        tag = re.fullmatch(
            r'\s*(?:const\s+|volatile\s+)*struct\s+'
            r'(?P<name>[A-Za-z_]\w*)\s*', declared_type,
        )
        if tag is None or member_scalar_type(source) is None:
            return None

        before = body.rfind(source, declaration_end, offset)
        after = body.find(source, offset)
        candidates = [position for position in (before, after)
                      if position >= declaration_end]
        if not candidates:
            return None
        operand_start = min(
            candidates, key=lambda position: abs(position - offset)
        )
        segment = body[declaration_end:operand_start]
        access_pattern = re.compile(
            r'\b' + re.escape(base) + r'\s*\.\s*'
            + re.escape(member.group('field')) + r'\b'
        )
        accesses = list(access_pattern.finditer(segment))
        if not accesses:
            return None
        masked = list(segment)
        assigned = None
        assignment_end = None
        for access in accesses:
            prefix = segment[:access.start()]
            suffix = segment[access.end():]
            if (re.search(r'(?:\+\+|--|(?<!&)&)\s*$', prefix)
                    or re.match(r'\s*(?:\+\+|--)', suffix)):
                return None
            assignment = re.match(
                r'\s*(?P<operator>(?:[+\-*/%&|^]|<<|>>)?=)(?!=)\s*',
                suffix,
            )
            for position in range(access.start(), access.end()):
                masked[position] = ' '
            if assignment is None:
                if assigned is None:
                    return None
                continue
            if assignment.group('operator') != '=' or assigned is not None:
                return None
            if not fixed_projection_write_is_unconditional(
                    segment, access.start(), declaration_end):
                return None
            rhs_start = access.end() + assignment.end()
            rhs_end = segment.find(';', rhs_start)
            if rhs_end < 0:
                return None
            rhs = segment[rhs_start:rhs_end].strip()
            if (not rhs or re.search(r'\b' + re.escape(base) + r'\b', rhs)
                    or re.search(r'(?:\+\+|--|(?<![=!<>])=(?!=)|'
                                 r'(?<!&)&(?!&))', rhs)
                    or re.search(r'\b[A-Za-z_]\w*\s*\(', rhs)):
                return None
            assigned = rhs
            assignment_end = declaration_end + rhs_end + 1
        if re.search(r'\b' + re.escape(base) + r'\b', ''.join(masked)):
            return None
        if assigned is None or assignment_end is None:
            return None

        dependencies = set(re.findall(r'\b[A-Za-z_]\w*\b', assigned))
        tail = body[assignment_end:operand_start]
        for dependency in dependencies:
            if (dependency not in parameter_types
                    and dependency not in local_types):
                continue
            escaped_dependency = re.escape(dependency)
            if re.search(
                    r'(?:\+\+|--)\s*\b' + escaped_dependency + r'\b'
                    r'|\b' + escaped_dependency
                    + r'\b\s*(?:\+\+|--|'
                    r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                    r'|(?<!&)&(?!&)\s*(?:\(\s*)?'
                    + escaped_dependency + r'\b', tail):
                return None
        projection_model = fragment_model(source)
        assignment_model = fragment_model(assigned)
        if (projection_model is None or assignment_model is None
                or projection_model != assignment_model):
            return None
        return assigned

    def local_fixed_projection_assignment(fragment, offset):
        """Resolve one exact local array-slot or struct-field assignment."""
        indexed = local_fixed_index_assignment(fragment, offset)
        if indexed is not None:
            return indexed
        return local_fixed_member_assignment(fragment, offset)

    def safe_same_type_unsigned_shadow(name, left, right, offset):
        """Prove one active nested unsigned shadow cannot signed-overflow."""
        declarations = shadowed_parameter_declarations.get(name, ())
        if len(declarations) != 1:
            return False
        declaration = declarations[0]
        if (declaration['start'] >= offset or declaration['depth'] <= 0
                or _direct_operand_name(left) != name
                or _direct_operand_name(right) != name):
            return False
        initializer = _exact_constant_value(declaration['initializer'])
        if (initializer is None
                or not _root_value_representable(
                    declaration['type'], initializer
                )):
            return False
        outer_model = integer_model(parameter_types[name])
        inner_model = integer_model(declaration['type'])
        if (outer_model is None or inner_model != outer_model
                or inner_model[0] != 'unsigned'):
            return False
        depth = declaration['depth']
        current = depth
        for char in body[declaration['end']:offset]:
            current += (char == '{') - (char == '}')
            if current < depth:
                return False
        return True

    def expression_interval(fragment, width):
        source = expand(fragment)
        names = parameter_indexes
        normalized = _normalize_division_priority_source(source, names)
        form = _affine_parameter_form(normalized, names)
        if form is None:
            return None
        coefficients, constant, _ordered = form
        low = high = constant
        for index, coefficient in coefficients.items():
            bounds = scalar_bounds(analysis_params[index][0])
            if bounds is None:
                return None
            terms = (coefficient * bounds[0], coefficient * bounds[1])
            low += min(terms)
            high += max(terms)
        result_bounds = (
            (LONG_MIN, LONG_MAX) if width == 'long' else (INT_MIN, INT_MAX)
        )
        if low < result_bounds[0] or high > result_bounds[1]:
            return None
        return low, high

    def continuation_guard_interval(fragment, offset):
        """Return bounds proved by prior direct early-return guards."""
        source = _strip_operand_edges(expand(fragment))
        direct = re.fullmatch(r'([A-Za-z_]\w*)', source)
        if direct is None:
            cast_type = outer_cast_type(source)
            tail = source
            while re.match(r'^\s*\([^()]+\)', tail):
                tail = re.sub(r'^\s*\([^()]+\)\s*', '', tail, count=1)
            candidate = re.fullmatch(r'([A-Za-z_]\w*)', tail)
            candidate_type = (
                parameter_types.get(candidate.group(1))
                if candidate is not None else None
            )
            if (cast_type is not None and candidate_type is not None
                    and scalar_bounds(cast_type) == scalar_bounds(candidate_type)
                    and _type_is_unsigned_integer(cast_type)
                    == _type_is_unsigned_integer(candidate_type)):
                source = candidate.group(1)
                direct = candidate
        if direct is None:
            return None
        name = direct.group(1)
        declared_type = parameter_types.get(name)
        if (declared_type is None or name in local_types
                or 'volatile' in declared_type
                or re.search(r'\bgoto\b|^[ \t]*[A-Za-z_]\w*\s*:', body, re.M)
                or re.search(r'(?<!&)&(?!&)\s*(?:\(\s*)?'
                             + re.escape(name) + r'\b',
                             body[:offset])):
            return None
        bounds = scalar_bounds(declared_type)
        if bounds is None:
            return None
        escaped = re.escape(name)
        mutation = re.compile(
            r'(?:\+\+|--)\s*\b' + escaped + r'\b'
            r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
            r'[+\-*/%&|^]|<<|>>)?=(?!=)'
        )
        proved = False
        guard_patterns = (
            r'\bif\s*\((?P<condition>\([^()]*\)|[^()]*)\)\s*'
            r'(?:\{\s*)?return\b[^;]*;\s*(?:\})?',
            r'\bif\s*\(\s*(?P<condition>!\s*\([^()]*\))\s*\)\s*'
            r'(?:\{\s*)?return\b[^;]*;\s*(?:\})?',
        )
        guards = sorted(
            itertools.chain.from_iterable(
                re.finditer(pattern, body[:offset]) for pattern in guard_patterns
            ),
            key=lambda item: item.start(),
        )
        for guard in guards:
            # Only a top-level statement can dominate every later path in
            # this bounded lexical proof. Nested/braced guards and unbraced
            # `if`/loop bodies remain visible to fail-closed probing.
            prefix = body[:guard.start()]
            if prefix.count('{') != prefix.count('}'):
                continue
            prior_delimiter = max(
                prefix.rfind(';'), prefix.rfind('{'), prefix.rfind('}')
            )
            if prefix[prior_delimiter + 1:].strip():
                continue
            if mutation.search(body[guard.end():offset]):
                continue
            condition = _strip_operand_edges(guard.group('condition'))
            de_morgan = re.fullmatch(r'!\s*\((?P<inner>[^()]*)\)', condition)
            if de_morgan is not None and '&&' in de_morgan.group('inner'):
                inverses = {
                    '<': '>=', '<=': '>', '>': '<=', '>=': '<',
                }
                transformed = []
                for arm in de_morgan.group('inner').split('&&'):
                    comparison = re.fullmatch(
                        r'(?P<left>.*?)\s*(?P<op><=|>=|<|>)\s*'
                        r'(?P<right>.*?)', arm.strip(),
                    )
                    if comparison is None:
                        transformed = []
                        break
                    transformed.append(
                        comparison.group('left') + inverses[comparison.group('op')]
                        + comparison.group('right')
                    )
                condition = '||'.join(transformed) if transformed else condition
            arms = [arm.strip() for arm in condition.split('||')]
            if not arms or any(not arm for arm in arms):
                continue
            candidate = list(bounds)
            valid = True
            mentions_name = False
            for arm in arms:
                comparison = re.fullmatch(
                    r'(?P<left>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
                    r'|0[0-7]*|\d+)(?:[uUlL]+)?)\s*'
                    r'(?P<op><=|>=|<|>)\s*'
                    r'(?P<right>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
                    r'|0[0-7]*|\d+)(?:[uUlL]+)?)',
                    arm,
                )
                if comparison is None:
                    valid = False
                    break
                left, right = comparison.group('left'), comparison.group('right')
                operator = comparison.group('op')
                if left == name:
                    threshold = _exact_constant_value(right)
                elif right == name:
                    threshold = _exact_constant_value(left)
                    operator = {'<': '>', '<=': '>=', '>': '<', '>=': '<='}[
                        operator
                    ]
                else:
                    other_name = (
                        left if left in parameter_indexes
                        else right if right in parameter_indexes else None
                    )
                    other_value = (
                        _exact_constant_value(right)
                        if other_name == left else _exact_constant_value(left)
                    )
                    if other_name is not None and other_value is not None:
                        continue
                    valid = False
                    break
                if threshold is None:
                    valid = False
                    break
                mentions_name = True
                # The multiplication is reached only when every OR arm is
                # false, so intersect the complement of each comparison.
                if operator == '>':
                    candidate[1] = min(candidate[1], threshold)
                elif operator == '>=':
                    candidate[1] = min(candidate[1], threshold - 1)
                elif operator == '<':
                    candidate[0] = max(candidate[0], threshold)
                else:  # <=
                    candidate[0] = max(candidate[0], threshold + 1)
            if valid and mentions_name and candidate[0] <= candidate[1]:
                bounds = tuple(candidate)
                proved = True
        return bounds if proved else None

    def canonical_loop_interval(fragment, offset):
        # D-20260929-01 G2 must be monotone: the pre-G2 (braced loop,
        # literal-limit) result always wins; the extended brace-less /
        # const-local cases are consulted only where it found nothing.
        legacy = _canonical_loop_interval(fragment, offset, False)
        if legacy is not None or not _G2_EXTENDED_LOOP_INTERVALS:
            return legacy
        return _canonical_loop_interval(fragment, offset, True)

    def _canonical_loop_interval(fragment, offset, extended):
        """Prove bounds for an unmodified canonical block ``for`` index."""
        source = _strip_operand_edges(expand(fragment))
        modulus = None
        modulo = re.fullmatch(
            r'(?P<value>.+?)\s*%\s*(?P<modulus>'
            r'[+\-]?(?:0[xX][0-9A-Fa-f]+|0[0-7]*|[1-9][0-9]*|0)'
            r'(?:ll|LL|l|L)?)',
            source,
        )
        if modulo is not None:
            modulus = _exact_constant_value(modulo.group('modulus'))
            if modulus is None or modulus <= 0:
                return None
            source = _strip_operand_edges(modulo.group('value'))
        cast_intervals = []
        while True:
            cast = _SIMPLE_INTEGER_CAST_RE.match(source)
            if cast is None:
                break
            cast_type = cast.group(0)[1:-1].strip()
            bounds = scalar_bounds(cast_type)
            if bounds is None:
                return None
            cast_intervals.append(bounds)
            source = _strip_operand_edges(source[cast.end():])
        direct = re.fullmatch(r'([A-Za-z_]\w*)', source)
        if direct is None:
            return None
        name = direct.group(1)
        declared_type = local_types.get(name)
        if (declared_type is None or name in parameter_indexes
                or 'volatile' in declared_type):
            return None
        escaped = re.escape(name)

        def add_interval(low, high):
            if any(
                    low < cast_low or high > cast_high
                    for cast_low, cast_high in cast_intervals):
                return
            if modulus is not None:
                if low >= 0:
                    low, high = 0, min(high, modulus - 1)
                elif high <= 0:
                    low, high = max(low, -modulus + 1), 0
                else:
                    low, high = -modulus + 1, modulus - 1
            intervals.append((low, high))

        loop_pattern = re.compile(
            r'\bfor\s*\(\s*(?P<type>' + declaration_type + r')\s+'
            + escaped + r'\s*=\s*(?P<initial>[^;()]+)\s*;\s*'
            + escaped + r'\s*(?P<relation><=|>=|<|>)\s*'
            r'(?P<limit>[^;()]+)\s*;\s*'
            r'(?P<step>(?:\+\+|--)\s*' + escaped + r'|'
            + escaped + r'\s*(?:\+\+|--))\s*\)'
        )

        def braceless_statement_end(start):
            """End of one brace-less statement at ``start`` (G2).

            Nested brace-less ``for`` statements recurse; any other
            control statement or brace inside the body returns ``None``.
            """
            cursor = start
            while cursor < len(body) and body[cursor].isspace():
                cursor += 1
            head = body[cursor:]
            if re.match(r'(?:if|else|while|do|switch)\b',
                        head) or re.match(r'[A-Za-z_]\w*\s*:(?!:)', head):
                return None
            nested = re.match(r'for\s*\(', head)
            if nested is not None:
                depth = 0
                for position in range(cursor + nested.end() - 1, len(body)):
                    depth += (body[position] == '(') - (body[position] == ')')
                    if depth == 0:
                        tail = position + 1
                        while tail < len(body) and body[tail].isspace():
                            tail += 1
                        if tail < len(body) and body[tail] == '{':
                            return None
                        return braceless_statement_end(position + 1)
                return None
            depth = 0
            for position in range(cursor, len(body)):
                char = body[position]
                if char in '{}':
                    return None
                depth += (char == '(') - (char == ')')
                if depth < 0:
                    return None
                if char == ';' and depth == 0:
                    return position
            return None

        def const_local_limit(limit_text, loop_start):
            """Exact value of a never-written ``const`` integer local."""
            limit_name = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*', limit_text)
            if limit_name is None:
                return 'not-local'
            limit_name = limit_name.group(1)
            if (limit_name not in local_types
                    and limit_name not in local_declaration_counts):
                return 'not-local'
            limit_type = local_types.get(limit_name) or ''
            declaration_end = local_initializer_ends.get(limit_name)
            if (limit_name in parameter_indexes
                    or limit_name in ambiguous_local_names
                    or limit_name in loop_shadowed_names
                    or not re.search(r'\bconst\b', limit_type)
                    or 'volatile' in limit_type
                    or '*' in limit_type or '[' in limit_type
                    or declaration_end is None
                    or declaration_end > loop_start
                    or not local_initializer_is_single_declarator.get(
                        limit_name, False)
                    or not local_initializer_is_exact_scalar.get(
                        limit_name, False)):
                return None
            depth = 0
            for char in body[declaration_end:loop_start]:
                depth += (char == '{') - (char == '}')
                if depth < 0:
                    return None
            escaped_limit = re.escape(limit_name)
            if re.search(
                    r'(?:\+\+|--)\s*\b' + escaped_limit + r'\b'
                    r'|\b' + escaped_limit + r'\b\s*(?:\+\+|--|'
                    r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))',
                    body[declaration_end:]) or re.search(
                    r'(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped_limit + r'\b',
                    body):
                return None
            return _exact_constant_value(
                expand(local_initializers.get(limit_name))
            )

        intervals = []
        for loop in loop_pattern.finditer(body):
            after = loop.end()
            while after < len(body) and body[after].isspace():
                after += 1
            if after < len(body) and body[after] == '{':
                open_brace = after
                depth = 0
                close_brace = None
                for position in range(open_brace, len(body)):
                    depth += (body[position] == '{') - (body[position] == '}')
                    if depth == 0:
                        close_brace = position
                        break
            elif not extended:
                continue
            else:
                # Brace-less single statement: scope ends at its ';'.
                open_brace = loop.end() - 1
                close_brace = braceless_statement_end(loop.end())
                if (close_brace is None
                        and loop.end() <= offset
                        and not re.search(r'[;{}]', body[loop.end():offset])):
                    return None
            if (close_brace is None
                    or not open_brace < offset < close_brace):
                continue
            loop_prefix = body[open_brace + 1:offset]
            if (re.search(r'\bgoto\b|^[ \t]*[A-Za-z_]\w*\s*:',
                          body[open_brace + 1:close_brace], re.M)
                    or re.search(
                        r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                        r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                        r'|(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                        loop_prefix,
                    )
                    or re.search(
                        r'\b' + declaration_type + r'\s+(?:\*\s*)*'
                        + escaped + r'\b', loop_prefix,
                    )):
                continue
            initial = _exact_constant_value(expand(loop.group('initial')))
            limit = (const_local_limit(loop.group('limit'), loop.start())
                     if extended else 'not-local')
            if limit == 'not-local':
                limit = _exact_constant_value(expand(loop.group('limit')))
            scalar_interval = scalar_bounds(declared_type)
            if (initial is None or limit is None or scalar_interval is None
                    or not scalar_interval[0] <= initial <= scalar_interval[1]
                    or not scalar_interval[0] <= limit <= scalar_interval[1]):
                continue
            relation = loop.group('relation')
            increasing = '+' in loop.group('step')
            if increasing and relation in ('<', '<='):
                low = initial
                high = limit - (relation == '<')
                if relation == '<=' and high >= scalar_interval[1]:
                    continue
            elif not increasing and relation in ('>', '>='):
                low = limit + (relation == '>')
                high = initial
                if relation == '>=' and low <= scalar_interval[0]:
                    continue
            else:
                continue
            if low <= high:
                add_interval(low, high)
        while_pattern = re.compile(
            r'\bwhile\s*\(\s*' + escaped
            + r'\s*(?P<relation><=|>=|<|>)\s*'
            r'(?P<limit>[^()]+)\s*\)\s*\{'
        )
        for loop in while_pattern.finditer(body):
            declaration_end = local_initializer_ends.get(name)
            if (declaration_end is None
                    or not local_initializer_is_single_declarator.get(
                        name, False
                    )
                    or name in ambiguous_local_names
                    or declaration_end > loop.start()
                    or any(char in '{}'
                           for char in body[declaration_end:loop.start()])):
                continue
            escaped_name = re.escape(name)
            between = body[declaration_end:loop.start()]
            if re.search(
                    r'(?:\+\+|--)\s*\b' + escaped_name + r'\b'
                    r'|\b' + escaped_name + r'\b\s*(?:\+\+|--|'
                    r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                    r'|(?<!&)&(?!&)\s*(?:\(\s*)?'
                    + escaped_name + r'\b', between):
                continue
            open_brace = loop.end() - 1
            depth = 0
            close_brace = None
            for position in range(open_brace, len(body)):
                depth += (body[position] == '{') - (body[position] == '}')
                if depth == 0:
                    close_brace = position
                    break
            if (close_brace is None
                    or not open_brace < offset < close_brace):
                continue
            loop_body = body[open_brace + 1:close_brace]
            if (re.search(r'\bgoto\b|^[ \t]*[A-Za-z_]\w*\s*:',
                          loop_body, re.M)
                    or re.search(
                        r'\b' + declaration_type + r'\s+(?:\*\s*)*'
                        + escaped_name + r'\b', loop_body,
                    )
                    or re.search(
                        r'(?<!&)&(?!&)\s*(?:\(\s*)?'
                        + escaped_name + r'\b', loop_body,
                    )):
                continue
            mutations = list(re.finditer(
                r'(?:\+\+|--)\s*\b' + escaped_name + r'\b'
                r'|\b' + escaped_name + r'\b\s*(?:\+\+|--|'
                r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))',
                loop_body,
            ))
            if len(mutations) != 1:
                continue
            step = re.sub(r'\s+', '', mutations[0].group(0))
            increasing = step in {'++' + name, name + '++'}
            decreasing = step in {'--' + name, name + '--'}
            mutation_offset = open_brace + 1 + mutations[0].start()
            if (not increasing and not decreasing) or mutation_offset <= offset:
                continue
            initial = _exact_constant_value(
                expand(local_initializers.get(name))
            )
            limit = _exact_constant_value(expand(loop.group('limit')))
            scalar_interval = scalar_bounds(declared_type)
            if (initial is None or limit is None or scalar_interval is None
                    or not scalar_interval[0] <= initial <= scalar_interval[1]
                    or not scalar_interval[0] <= limit <= scalar_interval[1]):
                continue
            relation = loop.group('relation')
            if increasing and relation in ('<', '<='):
                low = initial
                high = limit - (relation == '<')
                if relation == '<=' and high >= scalar_interval[1]:
                    continue
            elif decreasing and relation in ('>', '>='):
                low = limit + (relation == '>')
                high = initial
                if relation == '>=' and low <= scalar_interval[0]:
                    continue
            else:
                continue
            if low <= high:
                add_interval(low, high)
        return intervals[0] if len(intervals) == 1 else None

    def bounded_value_interval(fragment, width, offset):
        identity_arm = identity_conditional_arm(fragment)
        if identity_arm is not None:
            return bounded_value_interval(identity_arm, width, offset)
        projected = local_projection_initializer(fragment, offset)
        if projected is not None:
            return bounded_value_interval(projected, width, offset)
        assigned = local_fixed_projection_assignment(fragment, offset)
        if assigned is not None:
            return bounded_value_interval(assigned, width, offset)
        loop_interval = canonical_loop_interval(fragment, offset)
        if loop_interval is not None:
            return loop_interval
        interval = expression_interval(fragment, width)
        if interval is not None:
            guarded = continuation_guard_interval(fragment, offset)
            if guarded is None:
                return interval
            return max(interval[0], guarded[0]), min(interval[1], guarded[1])
        guarded = continuation_guard_interval(fragment, offset)
        if guarded is not None:
            return guarded
        source = _strip_operand_edges(expand(fragment))
        if (re.match(r'^\s*!', source)
                or re.search(r'(?:==|!=|<=|>=|&&|\|\||(?<!<)<(?!<)|(?<![-])(?<!>)>(?!>))',
                             source)):
            return (0, 1)
        declared = member_scalar_type(source)
        if declared is not None:
            interval = scalar_bounds(declared)
            guarded = continuation_guard_interval(fragment, offset)
            if interval is not None and guarded is not None:
                return max(interval[0], guarded[0]), min(interval[1], guarded[1])
            return interval
        return None

    def edge_controls(offset):
        controls = {}

        def add_condition(condition):
            condition = _strip_operand_edges(condition)
            matches = _comparison_controls(condition, parameter_indexes)
            for index, trigger, _position in matches:
                controls[index] = trigger
            direct = re.fullmatch(r'\s*!?\s*([A-Za-z_]\w*)\s*', condition)
            if direct is not None and direct.group(1) in parameter_indexes:
                controls[parameter_indexes[direct.group(1)]] = (
                    0 if '!' in condition else 1
                )

        prefix = body[:offset]
        question = max(
            prefix.rfind('?'),
            offset if offset < len(body) and body[offset] == '?' else -1,
        )
        colon = prefix.rfind(':')
        if question > colon:
            start = max(
                body.rfind(delimiter, 0, question)
                for delimiter in ';{}'
            )
            add_condition(body[start + 1:question])
        if_matches = list(re.finditer(r'\bif\s*\(([^()]*)\)', prefix))
        if if_matches:
            candidate = if_matches[-1]
            tail = prefix[candidate.end():]
            if ';' not in tail and '}' not in tail:
                add_condition(candidate.group(1))
        controls.update(edge_exact_values(offset))
        return controls

    def edge_exact_values(offset):
        """Return parameter values fixed by the active equality branch."""
        controls = {}

        def add_condition(condition, *, truth=True):
            condition = _strip_operand_edges(condition)
            equality = re.fullmatch(
                r'(?P<left>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
                r'|0[0-7]*|\d+)(?:[uUlL]+)?)\s*(?P<op>==|!=)\s*'
                r'(?P<right>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
                r'|0[0-7]*|\d+)(?:[uUlL]+)?)',
                condition,
            )
            if equality is None:
                return
            if truth != (equality.group('op') == '=='):
                return
            left, right = equality.group('left'), equality.group('right')
            if left in parameter_indexes:
                index = parameter_indexes[left]
                value = _exact_constant_value(right)
            elif right in parameter_indexes:
                index = parameter_indexes[right]
                value = _exact_constant_value(left)
            else:
                return
            if value is not None:
                controls[index] = value

        prefix = body[:offset]
        question = max(
            prefix.rfind('?'),
            offset if offset < len(body) and body[offset] == '?' else -1,
        )
        colon = prefix.rfind(':')
        if question > colon:
            start = max(prefix.rfind(delimiter, 0, question) for delimiter in ';{}')
            add_condition(body[start + 1:question])
        elif question >= 0 and colon > question:
            start = max(prefix.rfind(delimiter, 0, question) for delimiter in ';{}')
            add_condition(body[start + 1:question], truth=False)
        if_matches = list(re.finditer(r'\bif\s*\(([^()]*)\)', prefix))
        if if_matches:
            candidate = if_matches[-1]
            tail = prefix[candidate.end():]
            if ';' not in tail and '}' not in tail:
                add_condition(candidate.group(1))
        # A top-level direct return makes its condition false on every later
        # path. In particular, `if (g != C) return;` pins `g == C` below it.
        for guard in re.finditer(
                r'\bif\s*\((?P<condition>\([^()]*\)|[^()]*)\)\s*'
                r'(?:\{\s*)?return\b[^;]*;\s*(?:\})?', prefix):
            before = body[:guard.start()]
            if before.count('{') != before.count('}'):
                continue
            prior_delimiter = max(
                before.rfind(';'), before.rfind('{'), before.rfind('}')
            )
            if before[prior_delimiter + 1:].strip():
                continue
            add_condition(guard.group('condition'), truth=False)
        for index in tuple(controls):
            name = analysis_params[index][1]
            escaped = re.escape(name)
            if (re.search(
                    r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                    r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                    r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))', prefix)
                    or re.search(
                        r'(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                        prefix)):
                del controls[index]
        return controls

    def branch_controlled_value(fragment, controls):
        value = _exact_constant_value(fragment)
        if value is not None:
            return value
        direct = _direct_operand_name(_strip_operand_edges(expand(fragment)))
        if direct is not None and direct in parameter_indexes:
            return controls.get(parameter_indexes[direct])
        normalized = _normalize_division_priority_source(
            expand(fragment), parameter_indexes
        )
        affine = _affine_parameter_form(normalized, parameter_indexes)
        if affine is None:
            return None
        coefficients, constant, _ordered = affine
        if any(index not in controls for index in coefficients):
            return None
        return constant + sum(
            coefficient * controls[index]
            for index, coefficient in coefficients.items()
        )

    def continuation_control_constraints(offset):
        """Model simple false-path constraints from dominating returns."""
        constraints = {}
        unsupported = False
        prefix = body[:offset]
        comparison_re = re.compile(
            r'(?P<left>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
            r'|0[0-7]*|\d+)(?:[uUlL]+)?)\s*'
            r'(?P<op>==|!=|<=|>=|<|>)\s*'
            r'(?P<right>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
            r'|0[0-7]*|\d+)(?:[uUlL]+)?)'
        )
        complement = {
            '==': '!=', '!=': '==', '<': '>=', '<=': '>',
            '>': '<=', '>=': '<',
        }
        reverse = {
            '==': '==', '!=': '!=', '<': '>', '<=': '>=',
            '>': '<', '>=': '<=',
        }

        for guard in re.finditer(
                r'\bif\s*\((?P<condition>\([^()]*\)|[^()]*)\)\s*'
                r'(?:\{\s*)?return\b[^;]*;\s*(?:\})?', prefix):
            before = body[:guard.start()]
            if before.count('{') != before.count('}'):
                continue
            prior_delimiter = max(
                before.rfind(';'), before.rfind('{'), before.rfind('}')
            )
            if before[prior_delimiter + 1:].strip():
                continue
            condition = _strip_operand_edges(guard.group('condition'))
            mentioned = {
                name for name in parameter_indexes
                if re.search(r'\b' + re.escape(name) + r'\b', condition)
            }
            if not mentioned:
                continue
            if '&&' in condition:
                unsupported = True
                continue
            arms = [arm.strip() for arm in condition.split('||')]
            parsed = []
            for arm in arms:
                direct = re.fullmatch(r'(!?)\s*([A-Za-z_]\w*)', arm)
                if direct is not None and direct.group(2) in parameter_indexes:
                    relation = '!=' if direct.group(1) else '=='
                    parsed.append((parameter_indexes[direct.group(2)], relation, 0))
                    continue
                comparison = comparison_re.fullmatch(arm)
                if comparison is None:
                    parsed = []
                    break
                left, right = comparison.group('left'), comparison.group('right')
                operator = comparison.group('op')
                if left in parameter_indexes:
                    index = parameter_indexes[left]
                    value = _exact_constant_value(right)
                elif right in parameter_indexes:
                    index = parameter_indexes[right]
                    value = _exact_constant_value(left)
                    operator = reverse[operator]
                else:
                    parsed = []
                    break
                if value is None:
                    parsed = []
                    break
                if (_type_is_unsigned_integer(analysis_params[index][0])
                        and value < 0):
                    parsed = []
                    break
                parsed.append((index, complement[operator], value))
            if not parsed:
                unsupported = True
                continue
            tail = body[guard.end():offset]
            for index, relation, value in parsed:
                name = analysis_params[index][1]
                escaped = re.escape(name)
                if (name in local_types
                        or re.search(r'(?<!&)&(?!&)\s*(?:\(\s*)?'
                                     + escaped + r'\b',
                                     body[:offset])
                        or re.search(
                            r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                            r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                            r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))', tail)):
                    unsupported = True
                    continue
                constraints.setdefault(index, []).append((relation, value))
        return constraints, unsupported

    def constraint_holds(value, relation, threshold):
        return {
            '==': value == threshold,
            '!=': value != threshold,
            '<': value < threshold,
            '<=': value <= threshold,
            '>': value > threshold,
            '>=': value >= threshold,
        }[relation]

    def active_additive_control_constraints(offset):
        """Model one direct comparison selecting a lazy expression arm."""
        statement_start = max(
            body.rfind(delimiter, 0, offset) for delimiter in ';{}'
        )
        prefix = body[statement_start + 1:offset]
        logicals = list(re.finditer(r'&&|\|\|', prefix))
        questions = [
            position for position, char in enumerate(prefix) if char == '?'
        ]
        if logicals and questions:
            return {}, True
        condition = None
        truth = True
        if logicals:
            if len(logicals) != 1:
                return {}, True
            logical = logicals[0]
            condition = prefix[:logical.start()]
            truth = logical.group() == '&&'
        elif questions:
            if len(questions) != 1:
                return {}, True
            question = questions[0]
            condition = prefix[:question]
            truth = prefix.rfind(':') < question
        else:
            return {}, False
        condition = re.sub(r'^\s*return\b', '', condition, count=1)
        condition = _strip_operand_edges(condition)
        comparison = re.fullmatch(
            r'(?P<left>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
            r'|0[0-7]*|\d+)(?:[uUlL]+)?|INT_MAX|INT_MIN|LONG_MAX|LONG_MIN)'
            r'\s*(?P<op>==|!=|<=|>=|<|>)\s*'
            r'(?P<right>[A-Za-z_]\w*|[+\-]?(?:0[xX][0-9A-Fa-f]+'
            r'|0[0-7]*|\d+)(?:[uUlL]+)?|INT_MAX|INT_MIN|LONG_MAX|LONG_MIN)',
            condition,
        )
        reverse = {
            '==': '==', '!=': '!=', '<': '>', '<=': '>=',
            '>': '<', '>=': '<=',
        }
        complement = {
            '==': '!=', '!=': '==', '<': '>=', '<=': '>',
            '>': '<=', '>=': '<',
        }
        if comparison is not None:
            left = comparison.group('left')
            right = comparison.group('right')
            relation = comparison.group('op')
            if left in parameter_indexes:
                index = parameter_indexes[left]
                threshold = _exact_constant_value(right)
            elif right in parameter_indexes:
                index = parameter_indexes[right]
                threshold = _exact_constant_value(left)
                relation = reverse[relation]
            else:
                return {}, True
            named_boundaries = {
                'INT_MAX': INT_MAX, 'INT_MIN': INT_MIN,
                'LONG_MAX': LONG_MAX, 'LONG_MIN': LONG_MIN,
            }
            if threshold is None:
                threshold = named_boundaries.get(
                    right if left in parameter_indexes else left
                )
            if threshold is None:
                return {}, True
            literal_token = right if left in parameter_indexes else left
            declared_type = analysis_params[index][0]
            declared_bounds = scalar_bounds(declared_type)
            if (declared_bounds is None
                    or threshold < declared_bounds[0]
                    or threshold > declared_bounds[1]
                    or ('u' in literal_token.casefold()
                        and not _type_is_unsigned_integer(declared_type))
                    or (_type_is_unsigned_integer(declared_type)
                        and threshold < 0)):
                return {}, True
            if not truth:
                relation = complement[relation]
            return {index: [(relation, threshold)]}, False
        direct = re.fullmatch(r'(!?)\s*([A-Za-z_]\w*)', condition)
        if direct is None or direct.group(2) not in parameter_indexes:
            return {}, True
        relation = '==' if bool(direct.group(1)) == truth else '!='
        return {
            parameter_indexes[direct.group(2)]: [(relation, 0)]
        }, False

    def additive_guard_uac_unsupported(offset):
        """Reject guard refinements whose C conversions change values."""
        prefix = body[:offset]
        literal = (
            r'[+\-]?(?:0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
            r'(?:[uUlL]+)?|INT_MAX|INT_MIN|LONG_MAX|LONG_MIN'
        )
        named = {
            'INT_MAX': INT_MAX, 'INT_MIN': INT_MIN,
            'LONG_MAX': LONG_MAX, 'LONG_MIN': LONG_MIN,
        }
        for name, index in parameter_indexes.items():
            patterns = (
                r'\b' + re.escape(name) + r'\b\s*'
                r'(?:==|!=|<=|>=|<|>)\s*(?P<literal>' + literal + r')',
                r'(?P<literal>' + literal + r')\s*'
                r'(?:==|!=|<=|>=|<|>)\s*\b' + re.escape(name) + r'\b',
            )
            for pattern in patterns:
                for comparison in re.finditer(pattern, prefix):
                    token = comparison.group('literal')
                    value = _exact_constant_value(token)
                    if value is None:
                        value = named.get(token)
                    bounds = scalar_bounds(analysis_params[index][0])
                    if (value is None or bounds is None
                            or value < bounds[0] or value > bounds[1]
                            or ('u' in token.casefold()
                                and not _type_is_unsigned_integer(
                                    analysis_params[index][0]
                                ))
                            or (_type_is_unsigned_integer(
                                analysis_params[index][0]
                            ) and value < 0)):
                        return True
        return False

    def active_control_unmapped(offset, *, allow_simple_expression=False):
        """Whether an active predicate lacks a target-input witness."""
        simple_active_constraints = {}
        simple_active_unsupported = False
        if allow_simple_expression:
            (simple_active_constraints,
             simple_active_unsupported) = (
                active_additive_control_constraints(offset)
            )
        statement_start = max(
            body.rfind(delimiter, 0, offset) for delimiter in ';{}'
        )
        statement = body[statement_start + 1:offset]
        if ('&&' in statement or '||' in statement) and any(
                re.search(r'\b' + re.escape(name) + r'\b', expand(statement))
                for name in parameter_indexes):
            if not allow_simple_expression:
                return True
            if (simple_active_unsupported
                    or not simple_active_constraints):
                return True
        if re.search(r'\b(?:while|for|switch)\s*\(', statement) and any(
                re.search(r'\b' + re.escape(name) + r'\b', expand(statement))
                for name in parameter_indexes):
            return True
        brace_stack = []
        for index, char in enumerate(body[:offset]):
            if char == '{':
                brace_stack.append(index)
            elif char == '}' and brace_stack:
                brace_stack.pop()
        for open_brace in brace_stack:
            header_start = max(
                body.rfind(delimiter, 0, open_brace) for delimiter in '{}'
            )
            header = expand(body[header_start + 1:open_brace])
            if re.search(r'\b(?:if|while|for|switch)\s*\(', header) and any(
                    re.search(r'\b' + re.escape(name) + r'\b', header)
                    for name in parameter_indexes):
                return True
        conditions = []
        if offset < len(body) and body[offset] == '?':
            start = max(
                body.rfind(delimiter, 0, offset)
                for delimiter in ';{}?:'
            )
            conditions.append(body[start + 1:offset])
        for question in (
                index for index, char in enumerate(statement) if char == '?'):
            start = max(
                statement.rfind(delimiter, 0, question)
                for delimiter in ';{}?:'
            )
            conditions.append(statement[start + 1:question])
        active_ifs = list(re.finditer(
            r'\bif\s*\((?P<condition>\([^()]*\)|[^()]*)\)', statement
        ))
        if active_ifs:
            conditions.append(active_ifs[-1].group('condition'))
        elif re.search(r'\bif\s*\(', statement):
            return any(
                re.search(r'\b' + re.escape(name) + r'\b', statement)
                for name in parameter_indexes
            )
        exact = set(edge_exact_values(offset))
        for condition in conditions:
            condition = _strip_operand_edges(expand(condition))
            if '&&' in condition or '||' in condition:
                return True
            identifiers = set(re.findall(r'\b[A-Za-z_]\w*\b', condition))
            if identifiers - set(parameter_indexes) - {
                    'return', 'INT_MAX', 'INT_MIN', 'LONG_MAX', 'LONG_MIN'}:
                return True
            mentioned = {
                parameter_indexes[name]
                for name in parameter_indexes
                if re.search(r'\b' + re.escape(name) + r'\b', condition)
            }
            modeled = exact | {
                index for index, _trigger, _position
                in _comparison_controls(condition, parameter_indexes)
            }
            modeled.update(simple_active_constraints)
            direct = re.fullmatch(r'\s*!?\s*([A-Za-z_]\w*)\s*', condition)
            if direct is not None and direct.group(1) in parameter_indexes:
                modeled.add(parameter_indexes[direct.group(1)])
            for index in mentioned:
                name = analysis_params[index][1]
                escaped = re.escape(name)
                if re.search(
                        r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                        r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))', body[:offset]):
                    return True
                if re.search(
                        r'(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                        body[:offset]):
                    return True
            if mentioned - modeled:
                return True
        return False

    def exact_value_assignments(
            expression_values, width, offset=None, operand_indexes=None,
            allow_simple_active_control=False):
        """Map distinct exact operand values to target-call assignments."""
        assignments = {}
        key_hint = (width, 'div')
        for expression, desired in expression_values:
            prepared = expand(expression)
            identity_arm = identity_conditional_arm(prepared)
            if identity_arm is not None:
                prepared = identity_arm
            projected = (
                local_projection_initializer(prepared, offset)
                if offset is not None else None
            )
            if projected is None and offset is not None:
                projected = local_fixed_projection_assignment(prepared, offset)
            if projected is not None:
                prepared = expand(projected)
            alias_cast = re.match(
                r'^\s*\(\s*(?P<type>[A-Za-z_]\w*)\s*\)',
                _strip_operand_edges(prepared),
            )
            if alias_cast is not None:
                alias_name = alias_cast.group('type')
                resolved_cast = local_typedefs.get(alias_name)
                if resolved_cast is None:
                    resolved_cast = _resolve_division_param_types(
                        code, [(alias_name, '_value')], fn
                    )[0]
                if (alias_name not in ambiguous_local_typedefs
                        and resolved_cast != alias_name
                        and _is_scalar_int(resolved_cast)):
                    prepared = _strip_operand_edges(prepared)[
                        alias_cast.end():
                    ]
            witness = _root_operand_witness(
                prepared, desired, analysis_params, key_hint
            )
            if witness is None:
                return None
            index, explicit = witness
            if index is None:
                continue
            caller_value = desired if explicit is None else explicit
            previous = assignments.get(index)
            if previous is not None and previous != caller_value:
                return None
            assignments[index] = caller_value
            if operand_indexes is not None:
                operand_indexes.add(index)
        if offset is not None:
            active_constraints, active_unsupported = (
                active_additive_control_constraints(offset)
                if allow_simple_active_control else ({}, False)
            )
            if ((allow_simple_active_control
                    and additive_guard_uac_unsupported(offset))
                    or active_unsupported or active_control_unmapped(
                        offset,
                        allow_simple_expression=allow_simple_active_control,
                    )):
                return None
            for index, value in edge_controls(offset).items():
                previous = assignments.get(index)
                if previous is not None and previous != value:
                    return None
                assignments[index] = value
            constraints, unsupported = continuation_control_constraints(offset)
            if unsupported:
                return None
            for index, predicates in active_constraints.items():
                constraints.setdefault(index, []).extend(predicates)
            for index, predicates in constraints.items():
                if index in assignments:
                    if not all(
                            constraint_holds(assignments[index], *predicate)
                            for predicate in predicates):
                        return None
                    continue
                bounds = scalar_bounds(analysis_params[index][0])
                if bounds is None:
                    return None
                thresholds = [value for _relation, value in predicates]
                candidates = thresholds + [
                    value + delta
                    for value in thresholds
                    for delta in (-1, 1)
                ] + [0, 1, -1, 2, -2]
                chosen = next((
                    value for value in candidates
                    if bounds[0] <= value <= bounds[1]
                    and all(
                        constraint_holds(value, *predicate)
                        for predicate in predicates
                    )
                ), None)
                if chosen is None:
                    return None
                assignments[index] = chosen
            statement_start = max(
                body.rfind(delimiter, 0, offset) for delimiter in ';{}'
            )
            if body[statement_start + 1:offset].count('?') > 1:
                return None
        return tuple(sorted(assignments.items())) if assignments else None

    def exact_assignments(
            expressions, desired, width, offset=None, operand_indexes=None):
        return exact_value_assignments(
            tuple((expression, desired) for expression in expressions),
            width,
            offset,
            operand_indexes,
        )

    def add_profile(assignments, key, helper_scope_indexes=()):
        item = (
            assignments,
            key,
            tuple(sorted(helper_scope_indexes)),
        )
        if assignments and item not in profiles:
            profiles.append(item)

    def dependency_mutated_before(expressions, offset):
        prefix = body[:offset]
        dependencies = {
            name
            for expression in expressions
            for name in parameter_indexes
            if re.search(
                r'\b' + re.escape(name) + r'\b', expand(expression)
            )
        }
        for name in dependencies:
            escaped = re.escape(name)
            if re.search(
                    r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                    r'|\b' + escaped + r'\b\s*(?:\+\+|--)'
                    r'|\b' + escaped + r'\b\s*(?:[+\-*/%&|^]|<<|>>)?'
                    r'=(?!=)',
                    prefix):
                return True
        return False

    def proven_zero(fragment):
        source = _strip_operand_edges(fragment)
        match = re.fullmatch(
            r'\(*\s*([A-Za-z_]\w*)\s*\)*\s*-\s*'
            r'\(*\s*([A-Za-z_]\w*)\s*\)*',
            source,
        )
        if match is None or match.group(1) != match.group(2):
            return False
        scalar_type = parameter_types.get(match.group(1)) or local_types.get(
            match.group(1)
        )
        return bool(
            scalar_type
            and _is_scalar_int(scalar_type)
            and 'volatile' not in scalar_type
        )

    def binary_additive_parts(fragment):
        """Return one top-level binary ``+``/``-`` and whether any exist."""
        source, candidates, any_binary = top_level_additive_candidates(
            fragment
        )
        if len(candidates) != 1:
            return None, any_binary
        position, operator = candidates[0]
        left = source[:position].strip()
        right = source[position + 1:].strip()
        if not left or not right:
            return None, any_binary
        return (left, operator, right), any_binary

    def additive_chain_parts(fragment, minimum_ops=2):
        """Split a 2..8 operator top-level ``+``/``-`` chain into leaves."""
        source, candidates, _any_binary = top_level_additive_candidates(
            fragment
        )
        if not minimum_ops <= len(candidates) <= _MAX_ADDITIVE_CHAIN_OPS:
            return None
        leaves = []
        operators = []
        start = 0
        for position, operator in candidates:
            leaves.append(source[start:position].strip())
            operators.append(operator)
            start = position + 1
        leaves.append(source[start:].strip())
        return leaves, operators

    def additive_chain_verdict(fragment, offset):
        """D-20260929-02 G3: classify a left-associative +/- chain.

        Returns ``'fits'`` when every leaf has a sound interval from
        ``additive_operand_info`` (the two-operand path's per-operand
        function), every partial is signed int/long under the usual
        arithmetic conversions and every intermediate partial fits;
        ``'legacy'`` when the fragment is not a 2..8 operator chain or any
        leaf is known unsigned (pre-G3 behaviour); ``'refuse'`` otherwise.
        """
        verdict, _interval = additive_fold_interval(fragment, offset, 2)
        return verdict

    def additive_fold_interval(fragment, offset, minimum_ops, seen=()):
        """Fold a signed +/- chain; return ``(verdict, interval)``."""
        chain = additive_chain_parts(fragment, minimum_ops)
        if chain is None:
            return 'legacy', None
        leaves, operators = chain
        if any(not leaf for leaf in leaves):
            return 'refuse', None
        models = [fragment_model(leaf) for leaf in leaves]
        if any(model is None or model[0] != 'signed' for model in models):
            # A known-unsigned leaf (defined wrap) or an unmodeled leaf keeps
            # the pre-G3 legacy handling; only all-signed chains are judged.
            return 'legacy', None
        accumulated_model = models[0]
        accumulated = None
        for step, operator in enumerate(operators, start=1):
            accumulated_model = usual_model(accumulated_model, models[step])
            if (accumulated_model is None
                    or accumulated_model[0] != 'signed'
                    or accumulated_model[4] not in {'int', 'long'}):
                return 'refuse', None
            width = accumulated_model[4]
            minimum, maximum = (
                (LONG_MIN, LONG_MAX) if width == 'long'
                else (INT_MIN, INT_MAX)
            )
            if accumulated is None:
                _origin, accumulated, error = additive_operand_info(
                    leaves[0], width, offset, seen
                )
                if error is not None or accumulated is None:
                    return 'refuse', None
            _origin, interval, error = additive_operand_info(
                leaves[step], width, offset, seen
            )
            if error is not None or interval is None:
                return 'refuse', None
            if operator == '+':
                accumulated = (
                    accumulated[0] + interval[0],
                    accumulated[1] + interval[1],
                )
            else:
                accumulated = (
                    accumulated[0] - interval[1],
                    accumulated[1] - interval[0],
                )
            if accumulated[0] < minimum or accumulated[1] > maximum:
                return 'refuse', None
        return 'fits', accumulated

    def top_level_additive_candidates(fragment):
        """Return stripped source, top-level binary +/- sites, any-binary."""
        source = _strip_operand_edges(fragment)
        depth = 0
        candidates = []
        any_binary = False
        previous = None
        for position, char in enumerate(source):
            if char in '([{':
                depth += 1
                previous = char
                continue
            if char in ')]}':
                depth = max(0, depth - 1)
                previous = char
                continue
            if char.isspace():
                continue
            if char in '+-':
                before = source[position - 1] if position else ''
                after = source[position + 1] if position + 1 < len(source) else ''
                binary = bool(
                    previous is not None
                    and previous not in '([{=,:?;!~+-*/%&|^<>'
                    and before != char
                    and after not in (char, '=')
                    and not (char == '-' and after == '>')
                )
                if binary:
                    any_binary = True
                    if depth == 0:
                        candidates.append((position, char))
            previous = char
        return source, candidates, any_binary

    def additive_name_changed(name, start, end):
        """Conservatively reject mutation, increment, and address escape."""
        escaped = re.escape(name)
        region_start = max(0, start)
        region_end = max(0, end)
        region = body[region_start:region_end]
        statement_start = max(
            body.rfind(delimiter, 0, region_end) for delimiter in ';{}'
        ) + 1
        pending_store = re.match(
            r'\s*\b' + escaped + r'\b\s*=(?!=)',
            body[statement_start:region_end],
        )
        if pending_store is not None:
            # The lhs store has not happened while its rhs is evaluated.
            # Mask only a plain statement-leading assignment; comma/sequence
            # assignments remain visible and fail closed.
            absolute_start = statement_start + pending_store.start()
            absolute_end = statement_start + pending_store.end()
            overlap_start = max(region_start, absolute_start)
            overlap_end = min(region_end, absolute_end)
            if overlap_start < overlap_end:
                relative_start = overlap_start - region_start
                relative_end = overlap_end - region_start
                region = (
                    region[:relative_start]
                    + ' ' * (relative_end - relative_start)
                    + region[relative_end:]
                )
        return bool(re.search(
            r'(?:\+\+|--)\s*\b' + escaped + r'\b'
            r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
            r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
            r'|(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
            region,
        ))

    def additive_update_before(name, offset):
        """Whether a prior additive update can itself have signed UB."""
        escaped = re.escape(name)
        declared = (
            parameter_types.get(name) or local_types.get(name)
            or global_types.get(name)
        )
        prefix = body[:offset]
        increments = tuple(re.finditer(
            r'(?:(?P<prefix>\+\+|--)\s*\b' + escaped + r'\b'
            r'|\b' + escaped + r'\b\s*(?P<postfix>\+\+|--))', prefix
        ))
        if len(increments) > 1 and not _type_is_unsigned_integer(declared):
            return True
        for increment in increments:
            model = integer_model(declared)
            interval = scalar_bounds(declared)
            if model is None or interval is None:
                return True
            if model[0] == 'unsigned':
                continue
            if name in parameter_indexes:
                interval = refine_additive_interval(
                    name, interval, increment.start()
                )
            if interval is None:
                continue
            operator = increment.group('prefix') or increment.group('postfix')
            delta = 1 if operator == '++' else -1
            if (interval[0] + delta < model[2]
                    or interval[1] + delta > model[3]):
                return True
        for update in re.finditer(
                r'\b' + escaped + r'\b\s*(?P<operator>\+=|-=)\s*'
                r'(?P<value>[^;]+);', prefix):
            right_source = _strip_operand_edges(update.group('value'))
            result_model = usual_model(
                fragment_model(name), fragment_model(right_source)
            )
            if result_model is None or result_model[0] == 'unknown':
                return True
            if result_model[0] != 'signed':
                continue
            right_value = _exact_constant_value(right_source)
            if right_value is None:
                right_value = _typed_integer_literal_value(right_source)
            left_bounds = scalar_bounds(declared)
            if right_value is None or left_bounds is None:
                return True
            results = (
                tuple(value + right_value for value in left_bounds)
                if update.group('operator') == '+='
                else tuple(value - right_value for value in left_bounds)
            )
            if (min(results) < result_model[2]
                    or max(results) > result_model[3]):
                return True
        return False

    def additive_address_escaped_before(name, offset):
        return re.search(
            r'(?<!&)&(?!&)\s*(?:\(\s*)?\b' + re.escape(name) + r'\b',
            body[:offset],
        ) is not None

    helper_global_additive_write_cache = {}

    def bounded_defined_calls(source):
        defined = frozenset(_defined_function_names(code))
        aliases, gaps = _local_defined_function_aliases(
            source, defined, defined, scope=source
        )
        calls = _direct_defined_calls(source, defined, aliases)
        if len(calls) > _MAX_ADDITIVE_HELPER_EDGES:
            return calls[:_MAX_ADDITIVE_HELPER_EDGES], ('call capacity',)
        return calls, gaps

    def bounded_external_calls(source):
        """Return direct non-local calls whose pointer effects are unknown."""
        defined = frozenset(_defined_function_names(code))
        ignored = {
            'if', 'for', 'while', 'switch', 'return', 'sizeof', '_Alignof',
            'typeof', '__typeof__', '_Generic', '_Static_assert',
        }
        calls = []
        for match in re.finditer(
                r'\b(?P<name>[A-Za-z_]\w*)\s*\(', source or ''):
            name = match.group('name')
            if name in defined or name in ignored:
                continue
            open_paren = source.find('(', match.start('name'))
            depth = 1
            cursor = open_paren + 1
            while cursor < len(source) and depth:
                depth += (source[cursor] == '(') - (source[cursor] == ')')
                cursor += 1
            arguments = None
            if not depth:
                arguments = [
                    argument.strip()
                    for argument in _split_top_level_params(
                        source[open_paren + 1:cursor - 1]
                    )
                ]
            calls.append((match.start(), name, arguments))
            if len(calls) >= _MAX_ADDITIVE_HELPER_EDGES:
                return tuple(calls), ('external call capacity',)
        return tuple(calls), ()

    def argument_mutably_targets(argument, name, declared_type=''):
        """Conservatively recognize an address/pointer passed to a call."""
        source = _strip_operand_edges(argument or '')
        compact = re.sub(r'\s+', '', source)
        escaped = re.escape(name)
        if re.search(
                r'&(?:\([^;{}]*\)|[^,;{}])*\b' + escaped + r'\b',
                source):
            return True
        if '*' not in (declared_type or '') and '[' not in (declared_type or ''):
            return False
        # Pointer/array objects decay to mutable addresses.  A dereference or
        # subscript is a scalar value and does not by itself expose storage.
        while re.match(r'^\([^()]+\)', compact):
            compact = re.sub(r'^\([^()]+\)', '', compact, count=1)
        return bool(re.match(
            r'^\(*' + escaped + r'\)*(?:$|[+\-])', compact
        ))

    def assignment_lvalue_tail(fragment):
        """Drop labels/control prefixes from a semicolon assignment lhs."""
        source = (fragment or '').strip()
        while source:
            returned = re.match(r'^return\b\s*', source)
            if returned is not None:
                source = source[returned.end():].lstrip()
                continue
            label = re.match(
                r'^(?:(?:case\b[^:]*|default)|[A-Za-z_]\w*)\s*:\s*',
                source,
            )
            if label is not None:
                source = source[label.end():].lstrip()
                continue
            control = re.match(r'^(?:if|for|while|switch)\s*\(', source)
            if control is None:
                break
            depth = 1
            cursor = control.end()
            while cursor < len(source) and depth:
                depth += (source[cursor] == '(') - (source[cursor] == ')')
                cursor += 1
            if depth:
                return source
            source = source[cursor:].lstrip()
        return source

    def broad_assignment_writes(source):
        return tuple(re.finditer(
            r'(?P<lhs>[^;{}]+?)\s*'
            r'(?P<operator>(?<![=!<>])[+\-]?=(?!=))\s*'
            r'(?P<value>[^;]+);',
            source or '',
        ))

    def broad_assignment_lvalue(source, write):
        exact = _left_operand_fragment(source, write.start('operator'))
        return exact or assignment_lvalue_tail(write.group('lhs'))

    def evaluated_nested_groups(source):
        """Yield evaluated outer grouping/index operands, skipping literals."""
        groups = []
        stack = []
        quote = None
        escaped = False
        line_comment = False
        block_comment = False
        index = 0
        while index < len(source):
            char = source[index]
            following = source[index + 1:index + 2]
            if line_comment:
                if char == '\n':
                    line_comment = False
                index += 1
                continue
            if block_comment:
                if char == '*' and following == '/':
                    block_comment = False
                    index += 2
                else:
                    index += 1
                continue
            if quote is not None:
                if escaped:
                    escaped = False
                elif char == '\\':
                    escaped = True
                elif char == quote:
                    quote = None
                index += 1
                continue
            if char in "'\"":
                quote = char
                index += 1
                continue
            if char == '/' and following == '/':
                line_comment = True
                index += 2
                continue
            if char == '/' and following == '*':
                block_comment = True
                index += 2
                continue
            if char in '([{':
                prefix = source[:index].rstrip()
                unevaluated = bool(
                    char == '('
                    and re.search(
                        r'\b(?:sizeof|_Alignof|typeof|__typeof__)\s*$',
                        prefix,
                    )
                )
                inherited = stack[-1][3] if stack else False
                stack.append((char, index, len(stack), inherited or unevaluated))
            elif char in ')]}' and stack:
                opener, start, level, unevaluated = stack.pop()
                pairs = {'(': ')', '[': ']', '{': '}'}
                if pairs.get(opener) != char:
                    return ()
                if level == 0 and not unevaluated:
                    groups.append(source[start + 1:index])
            index += 1
        return tuple(groups) if not stack else ()

    def transported_value_interval(fragment, depth=0):
        """Bound simple transported operands without inventing provenance."""
        if depth >= _MAX_ADDITIVE_PROBE_DEPTH:
            return None
        source = _strip_operand_edges(fragment)
        value = _typed_integer_literal_value(source)
        if value is None:
            value = _exact_constant_value(source)
        if value is not None:
            return value, value
        if re.fullmatch(r'!\s*.+', source, re.S) or re.search(
                r'(?:==|!=|<=|>=|<|>|&&|\|\|)', source):
            return 0, 1
        cast_type = outer_cast_type(source)
        if cast_type is not None:
            return scalar_bounds(cast_type)
        direct = _direct_operand_name(source)
        if direct is not None:
            return scalar_bounds(
                parameter_types.get(direct)
                or local_types.get(direct)
                or global_types.get(direct)
            )
        prior_remainder = re.fullmatch(
            r'(?P<value>.+)\s*%\s*(?P<modulus>'
            r'[+\-]?(?:0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
            r'(?:ll|LL|l|L|u|U)*)',
            source,
            re.S,
        )
        if prior_remainder is not None:
            modulus = _exact_constant_value(prior_remainder.group('modulus'))
            model = fragment_model(prior_remainder.group('value'))
            if modulus and model is not None:
                magnitude = abs(modulus)
                return (
                    (0, magnitude - 1) if model[0] == 'unsigned'
                    else (-magnitude + 1, magnitude - 1)
                )
        return None

    def transported_signed_additive_is_bounded(
            left, right, operator, result_model):
        if result_model is None or result_model[0] != 'signed':
            return False
        normalized_left = re.sub(
            r'\s+', '', _strip_operand_edges(left)
        )
        normalized_right = re.sub(
            r'\s+', '', _strip_operand_edges(right)
        )
        if operator == '-' and normalized_left == normalized_right:
            return True
        left_interval = transported_value_interval(left)
        right_interval = transported_value_interval(right)
        if left_interval is None or right_interval is None:
            return False
        if operator == '+':
            low = left_interval[0] + right_interval[0]
            high = left_interval[1] + right_interval[1]
        else:
            low = left_interval[0] - right_interval[1]
            high = left_interval[1] - right_interval[0]
        return result_model[2] <= low and high <= result_model[3]

    def transported_update_has_risk(source):
        """Classify update evaluation types before assignment conversion."""
        recognized_spans = []
        for update in re.finditer(
                r'(?:\+\+|--)\s*(?P<prefix>[A-Za-z_]\w*)'
                r'|(?P<postfix>[A-Za-z_]\w*)\s*(?:\+\+|--)', source):
            recognized_spans.append(update.span())
            name = update.group('prefix') or update.group('postfix')
            model = fragment_model(name)
            if model is None or model[0] != 'unsigned':
                return True
        for update in re.finditer(
                r'\b(?P<name>[A-Za-z_]\w*)\s*(?P<operator>\+=|-=)',
                source):
            recognized_spans.append(update.span())
            right = _right_operand_fragment(source, update.end())
            if not right:
                return True
            result_model = usual_model(
                fragment_model(update.group('name')),
                fragment_model(right),
            )
            if (result_model is None
                    or result_model[0] in {'signed', 'unknown'}):
                return True
        return any(
            not any(start <= position < end
                    for start, end in recognized_spans)
            for position in _update_operator_positions(source)
        )

    def transported_additive_risk(fragment, depth=0):
        """Keep signed ``+``/``-`` visible after helper-argument transport."""
        if depth >= _MAX_ADDITIVE_PROBE_DEPTH:
            message = (
                f'{fn}: helper write transport expression recursion '
                'capacity exceeded'
            )
            if message not in unresolved:
                unresolved.append(message)
            return True
        source = _strip_operand_edges(fragment)
        if (not source
                or len(source) > _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES):
            return True

        if transported_update_has_risk(source):
            return True

        positions = []
        nesting = 0
        previous = None
        for position, char in enumerate(source):
            if char in '([{':
                nesting += 1
                previous = char
                continue
            if char in ')]}':
                nesting = max(0, nesting - 1)
                previous = char
                continue
            if char.isspace():
                continue
            if char in '+-' and nesting == 0:
                before = source[position - 1] if position else ''
                after = (
                    source[position + 1]
                    if position + 1 < len(source) else ''
                )
                if (previous is not None
                        and previous not in '([{=,:?;!~+-*/%&|^<>'
                        and before != char
                        and after not in (char, '=')
                        and not (char == '-' and after == '>')):
                    positions.append(position)
            previous = char

        if positions:
            # C additive operators associate left-to-right.  Splitting at the
            # last top-level operator exposes the exact final conversion while
            # recursion checks every earlier intermediate operation too.
            position = positions[-1]
            left = source[:position].strip()
            right = source[position + 1:].strip()
            if not left or not right:
                return True
            left_model, left_risk = transported_additive_model(
                left, depth + 1
            )
            right_model, right_risk = transported_additive_model(
                right, depth + 1
            )
            result_model = usual_model(left_model, right_model)
            signed_risk = bool(
                result_model is not None
                and result_model[0] == 'signed'
                and not transported_signed_additive_is_bounded(
                    left, right, source[position], result_model
                )
            )
            return bool(
                left_risk or right_risk
                or result_model is None
                or result_model[0] == 'unknown'
                or signed_risk
            )

        cast_type = outer_cast_type(source)
        if cast_type is not None:
            cast = re.match(r'^\s*\([^)]*\)\s*', source)
            if cast is None or cast.end() >= len(source):
                return True
            return transported_additive_risk(
                source[cast.end():], depth + 1
            )

        call = re.fullmatch(
            r'(?P<callee>[A-Za-z_]\w*)\s*\((?P<arguments>.*)\)',
            source,
            re.S,
        )
        if call is not None:
            callee_risk = bool(
                _parse_sig(code, call.group('callee')) is not None
                and helper_return_additive_risk(call.group('callee'))
            )
            return callee_risk or any(
                transported_additive_risk(argument, depth + 1)
                for argument in _split_top_level_params(
                    call.group('arguments')
                ) if argument.strip()
            )
        return any(
            transported_additive_risk(group, depth + 1)
            for group in evaluated_nested_groups(source)
        )

    def transported_additive_model(fragment, depth=0):
        """Return an effective model plus nested signed-additive risk."""
        source = _strip_operand_edges(fragment)
        if depth >= _MAX_ADDITIVE_PROBE_DEPTH:
            message = (
                f'{fn}: helper write transport expression recursion '
                'capacity exceeded'
            )
            if message not in unresolved:
                unresolved.append(message)
            return None, True
        update_risk = transported_update_has_risk(source)

        positions = []
        nesting = 0
        previous = None
        for position, char in enumerate(source):
            if char in '([{':
                nesting += 1
                previous = char
                continue
            if char in ')]}':
                nesting = max(0, nesting - 1)
                previous = char
                continue
            if char.isspace():
                continue
            if char in '+-' and nesting == 0:
                before = source[position - 1] if position else ''
                after = (
                    source[position + 1]
                    if position + 1 < len(source) else ''
                )
                if (previous is not None
                        and previous not in '([{=,:?;!~+-*/%&|^<>'
                        and before != char
                        and after not in (char, '=')
                        and not (char == '-' and after == '>')):
                    positions.append(position)
            previous = char
        if positions:
            position = positions[-1]
            left_model, left_risk = transported_additive_model(
                source[:position], depth + 1
            )
            right_model, right_risk = transported_additive_model(
                source[position + 1:], depth + 1
            )
            result_model = usual_model(left_model, right_model)
            signed_risk = bool(
                result_model is not None
                and result_model[0] == 'signed'
                and not transported_signed_additive_is_bounded(
                    source[:position], source[position + 1:],
                    source[position], result_model,
                )
            )
            return result_model, bool(
                update_risk or left_risk or right_risk
                or result_model is None
                or result_model[0] == 'unknown'
                or signed_risk
            )

        cast_type = outer_cast_type(source)
        if cast_type is not None:
            cast = re.match(r'^\s*\([^)]*\)\s*', source)
            if cast is None or cast.end() >= len(source):
                return None, True
            operand_risk = transported_additive_risk(
                source[cast.end():], depth + 1
            )
            return integer_model(cast_type), update_risk or operand_risk

        call = re.fullmatch(
            r'(?P<callee>[A-Za-z_]\w*)\s*\((?P<arguments>.*)\)',
            source,
            re.S,
        )
        if call is not None:
            argument_risk = any(
                transported_additive_risk(argument, depth + 1)
                for argument in _split_top_level_params(
                    call.group('arguments')
                ) if argument.strip()
            )
            called = _parse_sig(code, call.group('callee'))
            callee_risk = bool(
                called is not None
                and helper_return_additive_risk(call.group('callee'))
            )
            return (
                integer_model(called[0]) if called is not None else None,
                update_risk or argument_risk or callee_risk or called is None,
            )
        nested_risk = any(
            transported_additive_risk(group, depth + 1)
            for group in evaluated_nested_groups(source)
        )
        return fragment_model(source), update_risk or nested_risk

    helper_global_write_templates_cache = {}
    helper_projection_write_templates_cache = {}

    def compose_write_templates(templates, callee_sig, arguments):
        if len(arguments) != len(callee_sig[1]):
            return (), ('write transport arity is unmapped',)
        resolved_types = _resolve_division_param_types(
            code, callee_sig[1]
        )
        mapping = {
            name: (
                '((' + re.sub(
                    r'\b(?:const|volatile|restrict|static|register)\b',
                    '', resolved_types[index],
                ).strip() + ')(' + arguments[index] + '))'
                if _is_scalar_int(resolved_types[index])
                else arguments[index]
            )
            for index, (_param_type, name) in enumerate(callee_sig[1])
            if name
        }
        composed = []
        gaps = []
        for template in templates:
            mapped = _substitute_parameter_expressions(template, mapping)
            if len(mapped) > _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES:
                gaps.append('write transport expression capacity exceeded')
                continue
            if mapped not in composed:
                composed.append(mapped)
            if len(composed) >= _MAX_ADDITIVE_HELPER_EDGES:
                gaps.append('write transport template capacity exceeded')
                break
        return tuple(composed), tuple(dict.fromkeys(gaps))

    def helper_global_write_templates(helper, name, seen=()):
        key = (helper, name)
        if key in helper_global_write_templates_cache:
            return helper_global_write_templates_cache[key]
        if key in seen:
            # A structural fixed-point revisit adds no new assignment syntax.
            return (), ()
        if len(seen) >= _MAX_ADDITIVE_PROBE_DEPTH:
            return (), ('global write transport recursion capacity exceeded',)
        helper_sig = _parse_sig(code, helper)
        helper_body = _evaluated_function_body(code, helper)
        if helper_sig is None or helper_body is None:
            return (), ('global write transport helper is unmapped',)

        templates = []
        gaps = []
        compact_sink = re.sub(r'\s+', '', name)
        sink_base = re.match(r'([A-Za-z_]\w*)', compact_sink)
        sink_base = sink_base.group(1) if sink_base is not None else None
        if (sink_base is None
                or any(param_name == sink_base
                       for _param_type, param_name in helper_sig[1])
                or _local_object_declaration(helper_body, sink_base)):
            return (), ('global write transport binding is shadowed',)
        sink_pattern = r'\s*'.join(
            re.escape(character) for character in compact_sink
        )
        recognized_write_offsets = set()
        for write in re.finditer(
                r'(?<![A-Za-z0-9_.>])(?P<lhs>' + sink_pattern + r')'
                r'(?!\s*(?:\[|\.|->))\s*'
                r'(?P<operator>[+\-]?=)(?!=)\s*'
                r'(?P<value>[^;]+);', helper_body):
            recognized_write_offsets.add(write.start('operator'))
            value = write.group('value').strip()
            if write.group('operator') == '+=':
                value = name + ' + (' + value + ')'
            elif write.group('operator') == '-=':
                value = name + ' - (' + value + ')'
            if value not in templates:
                templates.append(value)

        for write in broad_assignment_writes(helper_body):
            if write.start('operator') in recognized_write_offsets:
                continue
            lvalue = broad_assignment_lvalue(helper_body, write)
            if re.search(r'\b' + re.escape(sink_base) + r'\b', lvalue):
                gaps.append('global write transport lvalue is unmapped')
        external_calls, external_gaps = bounded_external_calls(helper_body)
        gaps.extend(external_gaps)
        sink_type = global_types.get(sink_base, '')
        if any(argument_mutably_targets(
                write.group('value'), sink_base, sink_type
        ) for write in broad_assignment_writes(helper_body)):
            gaps.append('global address alias transport is unmapped')
        if any(
                arguments is None or any(argument_mutably_targets(
                    argument, sink_base, sink_type
                ) for argument in arguments)
                for _offset, _callee, arguments in external_calls):
            gaps.append('global external mutation is unmapped')

        calls, call_gaps = bounded_defined_calls(helper_body)
        gaps.extend(call_gaps)
        for _offset, callee, arguments in calls:
            if arguments is None:
                gaps.append('global write transport call is unbalanced')
                continue
            child_templates, child_gaps = helper_global_write_templates(
                callee, name, seen + (key,)
            )
            gaps.extend(child_gaps)
            if not child_templates:
                continue
            callee_sig = _parse_sig(code, callee)
            if callee_sig is None:
                gaps.append('global write transport callee is unmapped')
                continue
            composed, compose_gaps = compose_write_templates(
                child_templates, callee_sig, arguments
            )
            gaps.extend(compose_gaps)
            for item in composed:
                if item not in templates:
                    templates.append(item)
                if len(templates) >= _MAX_ADDITIVE_HELPER_EDGES:
                    gaps.append(
                        'global write transport template capacity exceeded'
                    )
                    break

        result = (
            tuple(templates[:_MAX_ADDITIVE_HELPER_EDGES]),
            tuple(dict.fromkeys(gaps)),
        )
        helper_global_write_templates_cache[key] = result
        return result

    def helper_projection_write_templates(helper, sink_index, seen=()):
        key = (helper, sink_index)
        if key in helper_projection_write_templates_cache:
            return helper_projection_write_templates_cache[key]
        if key in seen:
            return (), ()
        if len(seen) >= _MAX_ADDITIVE_PROBE_DEPTH:
            return (), ('projection write transport recursion capacity exceeded',)
        helper_sig = _parse_sig(code, helper)
        helper_body = _evaluated_function_body(code, helper)
        if (helper_sig is None or helper_body is None
                or sink_index >= len(helper_sig[1])):
            return (), ('projection write transport helper is unmapped',)
        sink_type, sink_name = helper_sig[1][sink_index]
        if (not sink_name or '*' not in (sink_type or '')
                and '[' not in (sink_type or '')):
            return (), ()

        templates = []
        gaps = []
        escaped = re.escape(sink_name)

        def rooted_pointer_lvalue(fragment):
            compact = re.sub(r'\s+', '', fragment or '')
            suffix = r'(?:(?:\[[^]]*\])|(?:(?:->|\.)[A-Za-z_]\w*))*'
            return bool(
                re.fullmatch(r'\*+' + escaped + suffix, compact)
                or re.fullmatch(
                    r'\(\*+' + escaped + r'\)' + suffix, compact
                )
                or re.fullmatch(
                    r'\*+\([^()]*(?<![A-Za-z0-9_])' + escaped
                    + r'(?![A-Za-z0-9_])[^()]*\)' + suffix,
                    compact,
                )
                or re.fullmatch(escaped + r'(?:\[[^]]*\]|->'
                                r'[A-Za-z_]\w*|\.[A-Za-z_]\w*)+', compact)
            )

        recognized_write_offsets = set()
        for write in re.finditer(
                r'(?:^|(?<=[;{}]))\s*(?P<lhs>[^;{}=]+?)\s*'
                r'(?P<operator>[+\-]?=)(?!=)\s*'
                r'(?P<value>[^;]+);', helper_body):
            if not rooted_pointer_lvalue(write.group('lhs')):
                continue
            recognized_write_offsets.add(write.start('operator'))
            value = write.group('value').strip()
            if write.group('operator') == '+=':
                value = write.group('lhs') + ' + (' + value + ')'
            elif write.group('operator') == '-=':
                value = write.group('lhs') + ' - (' + value + ')'
            if value not in templates:
                templates.append(value)

        for write in broad_assignment_writes(helper_body):
            if write.start('operator') in recognized_write_offsets:
                continue
            lvalue = broad_assignment_lvalue(helper_body, write)
            if re.search(r'\b' + escaped + r'\b', lvalue):
                gaps.append('projection write transport lvalue is unmapped')
        external_calls, external_gaps = bounded_external_calls(helper_body)
        gaps.extend(external_gaps)
        if any(argument_mutably_targets(
                write.group('value'), sink_name, sink_type
        ) for write in broad_assignment_writes(helper_body)):
            gaps.append('projection pointer alias transport is unmapped')
        if any(
                arguments is None or any(argument_mutably_targets(
                    argument, sink_name, sink_type
                ) for argument in arguments)
                for _offset, _callee, arguments in external_calls):
            gaps.append('projection external mutation is unmapped')

        calls, call_gaps = bounded_defined_calls(helper_body)
        gaps.extend(call_gaps)
        for _offset, callee, arguments in calls:
            if arguments is None:
                gaps.append('projection write transport call is unbalanced')
                continue
            callee_sig = _parse_sig(code, callee)
            if callee_sig is None:
                gaps.append('projection write transport callee is unmapped')
                continue
            for child_index, argument in enumerate(arguments):
                if child_index >= len(callee_sig[1]):
                    continue
                child_type, child_name = callee_sig[1][child_index]
                argument_source = re.sub(
                    r'\s+', '', _strip_operand_edges(argument)
                )
                if (not child_name
                        or '*' not in (child_type or '')
                        and '[' not in (child_type or '')
                        or argument_source not in {
                            sink_name, '&*' + sink_name,
                        }):
                    continue
                child_templates, child_gaps = (
                    helper_projection_write_templates(
                        callee, child_index, seen + (key,)
                    )
                )
                gaps.extend(child_gaps)
                composed, compose_gaps = compose_write_templates(
                    child_templates, callee_sig, arguments
                )
                gaps.extend(compose_gaps)
                for item in composed:
                    if item not in templates:
                        templates.append(item)
                    if len(templates) >= _MAX_ADDITIVE_HELPER_EDGES:
                        gaps.append(
                            'projection write transport template capacity '
                            'exceeded'
                        )
                        break

        result = (
            tuple(templates[:_MAX_ADDITIVE_HELPER_EDGES]),
            tuple(dict.fromkeys(gaps)),
        )
        helper_projection_write_templates_cache[key] = result
        return result

    def helper_additively_writes_global(helper, name, seen=()):
        key = (helper, name)
        if key in helper_global_additive_write_cache:
            return helper_global_additive_write_cache[key]
        if helper in seen:
            return False
        helper_body = _evaluated_function_body(code, helper)
        if helper_body is None:
            return True
        escaped = re.escape(name)
        if re.search(
                r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                r'|\b' + escaped + r'\b\s*(?:\+\+|--|[+\-]=)',
                helper_body):
            helper_global_additive_write_cache[key] = True
            return True
        for assignment in re.finditer(
                r'(?<![=!<>])\b' + escaped
                + r'\b\s*=(?!=)\s*(?P<value>[^;]+);', helper_body):
            _parts, has_additive = binary_additive_parts(
                assignment.group('value')
            )
            rhs = _strip_operand_edges(assignment.group('value'))
            returned_call = re.fullmatch(
                r'(?P<callee>[A-Za-z_]\w*)\s*\([^;{}]*\)', rhs, re.S
            )
            if (has_additive or re.search(
                    r'(?:\+\+|--)\s*[A-Za-z_]\w*'
                    r'|[A-Za-z_]\w*\s*(?:\+\+|--|[+\-]=)', rhs)
                    or returned_call is not None
                    and helper_return_additive_risk(
                        returned_call.group('callee'), seen + (helper,)
                    )):
                helper_global_additive_write_cache[key] = True
                return True
        calls, call_gaps = bounded_defined_calls(helper_body)
        if any(
                any(re.fullmatch(
                    r'\s*&\s*' + re.escape(name) + r'\s*', argument
                ) for argument in (arguments or ()))
                and helper_additively_writes_projection(callee)
                for _offset, callee, arguments in calls):
            helper_global_additive_write_cache[key] = True
            return True
        result = any(
            helper_additively_writes_global(
                callee, name, seen + (helper,)
            )
            for _offset, callee, arguments in calls if arguments is not None
        )
        if call_gaps and any(
                helper_additively_writes_global(
                    candidate, name, seen + (helper,)
                ) for candidate in _defined_function_names(code)
                if candidate not in seen and candidate != helper):
            result = True
        helper_global_additive_write_cache[key] = result
        return result

    def global_additive_helper_write_before(name, offset):
        calls, call_gaps = bounded_defined_calls(body[:offset])
        for _call_offset, callee, arguments in calls:
            if arguments is None:
                continue
            helper_sig = _parse_sig(code, callee)
            if helper_sig is None:
                continue
            templates, transport_gaps = helper_global_write_templates(
                callee, name
            )
            composed, compose_gaps = compose_write_templates(
                templates, helper_sig, arguments
            )
            if any(transported_additive_risk(item) for item in composed):
                return True
            relevant_gaps = transport_gaps + compose_gaps
            if relevant_gaps:
                message = (
                    f'{fn}: helper global-write transport unmapped: '
                    + relevant_gaps[0]
                )
                if message not in unresolved:
                    unresolved.append(message)
                return True
            if (not templates
                    and helper_additively_writes_global(callee, name)):
                return True
        return bool(call_gaps and any(
            helper_additively_writes_global(candidate, name)
            for candidate in _defined_function_names(code)
        ))

    helper_projection_write_cache = {}

    def helper_additively_writes_projection(helper, seen=()):
        if helper in helper_projection_write_cache:
            return helper_projection_write_cache[helper]
        if helper in seen:
            return False
        helper_sig = _parse_sig(code, helper)
        helper_body = _evaluated_function_body(code, helper)
        if helper_sig is None or helper_body is None:
            return True
        for parameter_type, parameter_name in helper_sig[1]:
            if (not parameter_name or '*' not in (parameter_type or '')
                    and '[' not in (parameter_type or '')):
                continue
            escaped = re.escape(parameter_name)
            for write in re.finditer(
                    r'(?P<lhs>(?:\*\s*\(?\s*' + escaped
                    + r'\s*\)?|' + escaped
                    + r'\s*(?:\[[^]]*\]|->\s*[A-Za-z_]\w*)))\s*'
                    r'(?P<operator>[+\-]?=)(?!=)\s*'
                    r'(?P<value>[^;]+);', helper_body):
                _parts, has_additive = binary_additive_parts(
                    write.group('value')
                )
                if (write.group('operator') in {'+=', '-='}
                        or has_additive or re.search(
                            r'(?:\+\+|--)\s*[A-Za-z_]\w*'
                            r'|[A-Za-z_]\w*\s*(?:\+\+|--|[+\-]=)',
                            write.group('value'))):
                    helper_projection_write_cache[helper] = True
                    return True
        calls, call_gaps = bounded_defined_calls(helper_body)
        result = any(
            helper_additively_writes_projection(
                callee, seen + (helper,)
            ) for _offset, callee, arguments in calls
            if arguments is not None
        )
        if call_gaps and any(
                helper_additively_writes_projection(
                    candidate, seen + (helper,)
                ) for candidate in _defined_function_names(code)
                if candidate not in seen and candidate != helper):
            result = True
        helper_projection_write_cache[helper] = result
        return result

    def projected_additive_helper_write_before(fragment, offset):
        base = re.match(r'\s*([A-Za-z_]\w*)', fragment or '')
        if base is None:
            return False
        base_name = base.group(1)
        compact_fragment = re.sub(
            r'\s+', '', _strip_operand_edges(fragment)
        )
        calls, call_gaps = bounded_defined_calls(body[:offset])
        for _call_offset, helper, arguments in calls:
            helper_sig = _parse_sig(code, helper)
            helper_body = _evaluated_function_body(code, helper)
            if (arguments is None or helper_sig is None
                    or helper_body is None):
                continue
            for index, argument in enumerate(arguments):
                if index >= len(helper_sig[1]):
                    continue
                parameter_type, parameter_name = helper_sig[1][index]
                if (not parameter_name or base_name not in set(re.findall(
                        r'\b[A-Za-z_]\w*\b', argument))
                        or '*' not in (parameter_type or '')
                        and '[' not in (parameter_type or '')):
                    continue
                compact_argument = re.sub(
                    r'\s+', '', _strip_operand_edges(argument)
                )
                templates, transport_gaps = (
                    helper_projection_write_templates(helper, index)
                )
                exact_target = compact_argument in {
                    '&' + compact_fragment,
                    '&' + base_name,
                    base_name if '[' in compact_fragment else '',
                }
                if not exact_target:
                    if templates or transport_gaps:
                        message = (
                            f'{fn}: helper projection-write target alias '
                            'is unmapped'
                        )
                        if message not in unresolved:
                            unresolved.append(message)
                        return True
                    continue
                composed, compose_gaps = compose_write_templates(
                    templates, helper_sig, arguments
                )
                if any(
                        transported_additive_risk(item)
                        for item in composed):
                    return True
                relevant_gaps = transport_gaps + compose_gaps
                if relevant_gaps:
                    message = (
                        f'{fn}: helper projection-write transport unmapped: '
                        + relevant_gaps[0]
                    )
                    if message not in unresolved:
                        unresolved.append(message)
                    return True
                if (not templates
                        and helper_additively_writes_projection(helper)):
                    return True
        return bool(call_gaps and any(
            helper_additively_writes_projection(candidate)
            for candidate in _defined_function_names(code)
        ))

    def signed_root_dependencies(fragment, *, expand_aliases=True):
        source = expand(fragment) if expand_aliases else fragment
        return {
            name for name in parameter_indexes
            if '*' not in (parameter_types.get(name) or '')
            and '[' not in (parameter_types.get(name) or '')
            and _is_scalar_int(parameter_types.get(name))
            and not _type_is_unsigned_integer(parameter_types.get(name))
            and re.search(r'\b' + re.escape(name) + r'\b', source)
        }

    def rooted_mutated_local(fragment, offset):
        direct = _direct_operand_name(_strip_operand_edges(fragment))
        if direct is None or direct not in local_initializers:
            return False
        initializer = local_initializers.get(direct, '')
        return bool(
            signed_root_dependencies(initializer)
            and additive_update_before(direct, offset)
        )

    def additive_operand_error_is_relevant(fragment, offset):
        """Tie unresolved signed additions to boundary or escaped storage."""
        source = _strip_operand_edges(fragment)
        if any(re.search(r'\b' + re.escape(name) + r'\b', source)
               for name in parameter_indexes):
            return True
        direct = _direct_operand_name(source)
        if direct is None:
            return True
        if direct in global_types:
            return True
        declared = local_types.get(direct, '')
        if ('volatile' in declared
                or additive_address_escaped_before(direct, offset)):
            return True
        initializer = local_initializers.get(direct, '')
        if any(re.search(r'\b' + re.escape(name) + r'\b', expand(initializer))
               for name in parameter_indexes):
            return True
        for assignment in re.finditer(
                r'(?<![=!<>])\b' + re.escape(direct)
                + r'\b\s*=(?!=)\s*(?P<value>[^;]+);', body[:offset]):
            expanded = expand(assignment.group('value'))
            if any(re.search(r'\b' + re.escape(name) + r'\b', expanded)
                   for name in parameter_indexes):
                return True
        return False

    def refine_additive_interval(name, interval, offset):
        """Apply exact dominating-return constraints, including endpoints."""
        index = parameter_indexes.get(name)
        if index is None:
            return interval
        if (additive_guard_uac_unsupported(offset)
                or re.search(r'\bgoto\b|^[ \t]*[A-Za-z_]\w*\s*:',
                             body, re.M)):
            return interval
        constraints, unsupported = continuation_control_constraints(offset)
        if unsupported:
            return interval
        active_constraints, active_unsupported = (
            active_additive_control_constraints(offset)
        )
        if active_unsupported:
            return interval
        for active_index, predicates in active_constraints.items():
            constraints.setdefault(active_index, []).extend(predicates)
        low, high = interval
        excluded = set()
        for relation, threshold in constraints.get(index, ()):
            if relation == '==':
                low = max(low, threshold)
                high = min(high, threshold)
            elif relation == '!=':
                excluded.add(threshold)
            elif relation == '<':
                high = min(high, threshold - 1)
            elif relation == '<=':
                high = min(high, threshold)
            elif relation == '>':
                low = max(low, threshold + 1)
            else:
                low = max(low, threshold)
        while low in excluded and low <= high:
            low += 1
        while high in excluded and low <= high:
            high -= 1
        return (low, high) if low <= high else None

    # D-20260929-02 monotone architecture: 'legacy' reproduces 8e1b6efd
    # exactly; 'tight' adds only the four reject-only classes; 'new' is the
    # fallback (tight + chain/loop/product leaves) consulted only where the
    # legacy verdict already refused.
    additive_mode = {'value': 'legacy'}

    def additive_name_written_hard(name, end, allow_declaration=False):
        """Fail closed on any write/escape spelling, incl. ``(x)=``."""
        escaped = re.escape(name)
        region = body[:max(0, end)]
        if re.search(
                r'(?<!&)&(?!&)\s*(?:\(\s*)*' + escaped + r'\b'
                r'|(?:\+\+|--)\s*(?:\(\s*)*' + escaped + r'\b'
                r'|\b' + escaped + r'\s*(?:\)\s*)*(?:\+\+|--)'
                r'|\b' + escaped + r'\s*(?:\)\s*)+(?:[+\-*/%&|^]|<<|>>)?=(?!=)'
                r'|\b' + escaped + r'\s*(?:[+\-*/%&|^]|<<|>>)=',
                region):
            return True
        plain = [
            match for match in re.finditer(
                r'(?<![\w.>])' + escaped + r'\s*=(?!=)', region)
        ]
        if not allow_declaration:
            return bool(plain)
        declaration_end = local_initializer_ends.get(name)
        return (len(plain) > 1 or any(
            declaration_end is None or match.start() >= declaration_end
            for match in plain))

    def loop_index_written_in_body(fragment):
        source = _strip_operand_edges(fragment)
        while True:
            cast = _SIMPLE_INTEGER_CAST_RE.match(source)
            if cast is None:
                break
            source = _strip_operand_edges(source[cast.end():])
        direct = re.fullmatch(r'([A-Za-z_]\w*)', source)
        if direct is None:
            return True
        headers = re.sub(
            r'\bfor\s*\([^;{}]*;[^;{}]*;[^;{}]*?\)',
            lambda match: ' ' * len(match.group(0)),
            body,
        )
        escaped = re.escape(direct.group(1))
        return bool(re.search(
            r'(?<!&)&(?!&)\s*(?:\(\s*)*' + escaped + r'\b'
            r'|(?:\+\+|--)\s*(?:\(\s*)*' + escaped + r'\b'
            r'|\b' + escaped + r'\s*(?:\)\s*)*(?:\+\+|--|'
            r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))',
            headers,
        ))

    # D-20260929-03: reject-only tightening for pre-existing unsound clears.
    # Consulted only where the final pre-remainder additive verdict clears.
    # Each class replaces the interval of the unsoundly cleared leaf with a
    # sound over-approximation and refuses only when a left-associative
    # partial sum then leaves the destination range; every leaf reaches its
    # bound independently, so a concrete overflowing input exists.

    _D03_WRITE_RE = (
        r'(?<!&)&(?!&)\s*(?:\(\s*)*{n}\b'
        r'|(?:\+\+|--)\s*(?:\(\s*)*{n}\b'
        r'|\b{n}\s*(?:\)\s*)*(?:\+\+|--|(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
    )

    def d03_leaf_type(name):
        if name in parameter_indexes:
            return analysis_params[parameter_indexes[name]][0]
        return local_types.get(name)

    def d03_constant(text):
        """Literal/enum/macro constant or a never-written ``const`` local."""
        value = _exact_constant_value(expand(text))
        if value is not None:
            return value
        name = re.fullmatch(r'\s*([A-Za-z_]\w*)\s*', text or '')
        if name is None:
            return None
        name = name.group(1)
        declared = local_types.get(name) or ''
        if (name in parameter_indexes or name in ambiguous_local_names
                or not re.search(r'\bconst\b', declared)
                or 'volatile' in declared
                or not local_initializer_is_single_declarator.get(
                    name, False)
                or additive_name_written_hard(
                    name, len(body), allow_declaration=True)
                or re.search(r'(?<!&)&(?!&)\s*(?:\(\s*)*'
                             + re.escape(name) + r'\b', body)):
            return None
        return _exact_constant_value(expand(local_initializers.get(name)))

    def d03_mentions_variable(text):
        """True when ``text`` names a parameter, local or global object."""
        return any(
            name in parameter_indexes or name in local_types
            or name in global_types
            for name in re.findall(r'\b[A-Za-z_]\w*\b', expand(text or ''))
        )

    def d03_char_literal(leaf):
        literal = re.fullmatch(
            r"'([^'\\]|\\[0-7]{1,3}|\\x[0-9A-Fa-f]+|\\[abfnrtv'\"?\\])'",
            leaf)
        if literal is None:
            return None
        try:
            text = literal.group(1).encode().decode('unicode_escape')
        except (UnicodeDecodeError, ValueError):
            return None
        return ord(text) if len(text) == 1 and ord(text) < 128 else None

    def d03_enclosing_for(name, offset):
        """Innermost ``for`` initializing ``name`` whose body holds offset."""
        found = None
        for loop in re.finditer(r'\b(?:for|while)\s*\(', body):
            depth = 0
            close = None
            for position in range(loop.end() - 1, len(body)):
                depth += (body[position] == '(') - (body[position] == ')')
                if depth == 0:
                    close = position
                    break
            if close is None:
                continue
            parts = body[loop.end():close].split(';')
            if loop.group(0).startswith('while'):
                # ``while (cond)``: the index is declared before the loop;
                # its header has no initializer or step of its own.
                if (len(parts) != 1 or not re.search(
                        r'\b' + re.escape(name) + r'\b', parts[0])):
                    continue
                parts = [None, parts[0], None]
                init = None
            elif len(parts) != 3:
                continue
            else:
                init = re.fullmatch(
                    r'\s*(?:' + declaration_type + r'\s+)?' + re.escape(name)
                    + r'\s*=\s*(?P<value>[^,]+?)\s*', parts[0])
                if init is None:
                    continue
            start = close + 1
            while start < len(body) and body[start].isspace():
                start += 1
            end = None
            if start < len(body) and body[start] == '{':
                depth = 0
                for position in range(start, len(body)):
                    depth += (body[position] == '{') - (body[position] == '}')
                    if depth == 0:
                        end = position
                        break
            else:
                semicolon = body.find(';', start)
                end = None if semicolon < 0 else semicolon
            if end is None or not start <= offset <= end:
                continue
            found = (None if init is None else init.group('value'),
                     parts[1], parts[2], body[start:end + 1], start)
        return found

    _D03_FLIP = {'<': '>', '>': '<', '<=': '>=', '>=': '<=', '!=': '!='}

    def d03_relation(name, condition):
        """``(rel, limit)`` for ``name rel limit`` or ``limit rel name``."""
        escaped = re.escape(name)
        direct = re.fullmatch(
            r'\s*' + escaped + r'\s*(?P<rel><=|>=|<|>|!=)\s*(?P<lim>.+?)\s*',
            condition or '')
        if direct is not None:
            return direct.group('rel'), direct.group('lim')
        reverse = re.fullmatch(
            r'\s*(?P<lim>.+?)\s*(?P<rel><=|>=|<|>|!=)\s*' + escaped + r'\s*',
            condition or '')
        if reverse is not None:
            return _D03_FLIP[reverse.group('rel')], reverse.group('lim')
        return None

    def d03_condition_bound(name, condition, bounds):
        """Sound interval implied by the loop test alone."""
        relation = d03_relation(name, condition)
        if relation is None:
            return bounds
        rel, limit_text = relation
        limit = d03_constant(limit_text)
        if limit is None:
            if d03_mentions_variable(limit_text):
                limit = bounds[1] if rel in ('<', '<=') else bounds[0]
            else:
                return bounds
        low, high = bounds
        if rel == '<':
            high = min(high, limit - 1)
        elif rel == '<=':
            high = min(high, limit)
        elif rel == '>':
            low = max(low, limit + 1)
        elif rel == '>=':
            low = max(low, limit)
        return (low, high)

    def d03_index_interval(name, offset):
        """Classes 1/2: sound interval for a written or unbounded index."""
        declared = local_types.get(name) or ''
        bounds = scalar_bounds(declared)
        if (bounds is None or bounds[0] >= 0 or 'volatile' in declared
                or name in parameter_indexes):
            return None
        loop = d03_enclosing_for(name, offset)
        if loop is None:
            return None
        initial_text, condition, step, loop_body, body_start = loop
        escaped = re.escape(name)
        condition_bound = d03_condition_bound(name, condition, bounds)
        writes = [write.start() for write in re.finditer(
            _D03_WRITE_RE.format(n=escaped), loop_body)]
        if initial_text is None and writes and min(
                writes) > offset - body_start and not re.search(
                r'(?<!&)&(?!&)\s*(?:\(\s*)*' + escaped + r'\b', body
        ) and not re.search(r'\b(?:for|while|do|goto)\b', loop_body):
            # ``while`` index (base never modelled while loops, so clearing
            # here cannot widen a base refusal): every in-body write follows
            # the site and nothing re-enters the body without the header
            # test, so at the site only the condition constrains the index.
            # ``for`` loops keep the base refusal (D-20260929-03 reject-only).
            return condition_bound
        if initial_text is None:
            # ``while`` index: no header step to reason about; the condition
            # alone is sound only when no in-body write precedes the site.
            return bounds if writes else None
        initial = d03_constant(initial_text)
        stored = []
        for write in re.finditer(_D03_WRITE_RE.format(n=escaped), loop_body):
            plain = re.match(
                r'\b' + escaped + r'\s*(?:\)\s*)*=(?!=)\s*(?P<v>[^;,]+);',
                loop_body[write.start():])
            constant = (d03_constant(plain.group('v'))
                        if plain is not None else None)
            if constant is None:
                return bounds
            stored.append(constant)
        compact = re.sub(r'\s+', '', step)
        # ``i=i+c`` / ``i=c+i`` / ``i=i-c`` spell ``i+=c`` / ``i-=c``.
        rewritten = re.fullmatch(
            escaped + r'=' + escaped + r'(?P<op>[+-])(?P<c>.+)'
            r'|' + escaped + r'=(?P<c2>[^+]+)\+' + escaped, compact)
        if rewritten is not None:
            compact = (name + rewritten.group('op') + '=' + rewritten.group('c')
                       if rewritten.group('op') else
                       name + '+=' + rewritten.group('c2'))
        step_match = re.fullmatch(
            r'(?:\+\+|--)' + escaped + r'|' + escaped + r'(?:\+\+|--)'
            r'|' + escaped + r'[+-]=(?P<amount>.+)', compact)
        if step_match is None:
            return None
        if (step_match.group('amount') is not None
                and d03_constant(step_match.group('amount')) is None):
            return bounds
        increasing = '+' in compact
        relation = d03_relation(name, condition)
        low = high = None
        if relation is not None:
            rel, limit_text = relation
            limit = d03_constant(limit_text)
            if limit is None and not d03_mentions_variable(limit_text):
                # Enum/macro/other constant spelling: sound today.
                return bounds if stored else None
            if increasing and rel in ('<', '<=', '!=') and initial is not None:
                low = initial
                high = (bounds[1] - (rel != '<=') if limit is None
                        else limit - (rel != '<='))
            elif (not increasing and rel in ('>', '>=', '!=')
                    and (initial is not None
                         or d03_mentions_variable(initial_text))):
                low = (bounds[0] if limit is None
                       else limit + (rel != '>='))
                high = bounds[1] if initial is None else initial
        if high is None or low > high:
            return bounds if stored else None
        if stored:
            low = min([low] + stored)
            high = max([high] + stored)
        return (low, high)

    def d03_written_value_interval(name, offset, width):
        """Classes 4/5: ``(j)=``, ``j=m=`` and reassigned ``long`` leaves."""
        declared = local_types.get(name) or ''
        bounds = scalar_bounds(declared)
        if bounds is None or name in parameter_indexes:
            return None
        escaped = re.escape(name)
        region = body[:offset]
        values = []
        for write in re.finditer(
                r'(?:\(\s*)+' + escaped + r'\s*(?:\)\s*)+=(?!=)\s*(?P<v>[^;]+);'
                r'|(?<![\w.>])' + escaped
                + r'\s*=(?!=)\s*(?P<c>(?:[A-Za-z_]\w*\s*=(?!=)\s*)+[^;]+);',
                region):
            values.append(write.group('v') or write.group('c'))
        declaration_end = local_initializer_ends.get(name)
        if _is_long_scalar(declared) and declaration_end is not None:
            for write in re.finditer(
                    r'(?<![\w.>])' + escaped + r'\s*=(?!=)\s*(?P<v>[^;]+);',
                    region[declaration_end:]):
                values.append(write.group('v'))
            # Compound ``k op= e`` with a parameter-dependent ``e`` can
            # carry the leaf anywhere in its type.
            for write in re.finditer(
                    r'(?<![\w.>])(?:\(\s*)*' + escaped
                    + r'\s*(?:\)\s*)*(?:[+\-*/%&|^]|<<|>>)=(?!=)'
                    r'\s*(?P<v>[^;]+);',
                    region[declaration_end:]):
                values.append(('compound', write.group('v')))
        low = high = None
        for value in values:
            compound = isinstance(value, tuple)
            rhs = value[1] if compound else re.split(r'=(?!=)', value)[-1]
            if not any(re.search(r'\b' + re.escape(parameter) + r'\b',
                                 expand(rhs))
                       for parameter in parameter_indexes):
                continue
            interval = (bounds if compound
                        else expression_interval(rhs, width) or bounds)
            low = interval[0] if low is None else min(low, interval[0])
            high = interval[1] if high is None else max(high, interval[1])
        return None if low is None else (low, high)

    def d03_is_for_index(name, offset):
        return (name in local_types and name not in parameter_indexes
                and d03_enclosing_for(name, offset) is not None)

    def preexisting_tightening_error(fragment, offset):
        """Refusal reason for a cleared site in the five D03 classes."""
        numerator, evaluation_offset, alias_error = additive_numerator_source(
            fragment, offset
        )
        if alias_error is not None:
            return None
        chain = additive_chain_parts(numerator, 1)
        if chain is None:
            return None
        if any(not _strip_operand_edges(leaf)
               or _strip_operand_edges(leaf)[0] in '+-'
               for leaf in chain[0]):
            # A blanked operand is a character literal; recover it from the
            # raw (same-offset) function body.
            raw_body = (
                code[located['body_open'] + 1:located['body_close']]
                if located is not None else ''
            )
            position = body.rfind(numerator, 0, max(offset, evaluation_offset))
            if len(raw_body) != len(body) or position < 0:
                return None
            # A leading blanked literal was trimmed from the numerator;
            # extend back over the blanked (whitespace) span to recover it.
            start = position
            while start > 0 and body[start - 1].isspace():
                start -= 1
            chain = additive_chain_parts(
                raw_body[start:position + len(numerator)].strip(), 1)
            if chain is None:
                return None
        leaves, operators = chain
        sources = [_strip_operand_edges(leaf) for leaf in leaves]
        width = 'long' if (
            re.search(r'\b\d+[lL]\b', numerator)
            or any(_is_long_scalar(d03_leaf_type(source) or '')
                   for source in sources
                   if re.fullmatch(r'[A-Za-z_]\w*', source))
        ) else 'int'
        limits = (LONG_MIN, LONG_MAX) if width == 'long' else (INT_MIN, INT_MAX)
        intervals = []
        reason = None
        has_char = False
        has_index = False
        for source in sources:
            char_value = d03_char_literal(source)
            if char_value is not None:
                has_char = True
                intervals.append((char_value, char_value))
                continue
            # A written local is not its initializer (``int i=0;
            # while (i<n) {...; i++;}``): skip the constant binding.
            written_local = (
                source in local_types and source not in parameter_indexes
                and additive_name_written_hard(
                    source, len(body), allow_declaration=True))
            constant = (None if written_local
                        else _exact_constant_value(expand(source)))
            if constant is not None:
                intervals.append((constant, constant))
                continue
            if not re.fullmatch(r'[A-Za-z_]\w*', source):
                return None
            override = d03_index_interval(source, evaluation_offset)
            if override is not None:
                reason = reason or 'loop index is written or unbounded'
                intervals.append(override)
                continue
            override = d03_written_value_interval(
                source, evaluation_offset, width)
            if override is not None:
                reason = reason or 'additive leaf is reassigned'
                intervals.append(override)
                continue
            if re.search(r'\bchar\b', d03_leaf_type(source) or ''):
                has_char = True
            has_index = has_index or d03_is_for_index(
                source, evaluation_offset)
            _origin, interval, _error = additive_operand_info(
                source, width, evaluation_offset
            )
            if interval is None:
                return None
            intervals.append(interval)
        if reason is None and has_char:
            reason = 'char additive leaf'
        if reason is None and has_index:
            reason = 'loop index additive leaf'
        if reason is None:
            return None
        low, high = intervals[0]
        for operator, (right_low, right_high) in zip(operators, intervals[1:]):
            if operator == '+':
                low, high = low + right_low, high + right_high
            else:
                low, high = low - right_high, high - right_low
            if low < limits[0] or high > limits[1]:
                return f'{reason}: partial sum can overflow'
        return None

    _TIGHTENING_ERRORS = {
        'static additive origin may change',
        'global additive origin is ambiguous',
        'additive cast over unproven arithmetic',
        'unsigned-to-signed additive cast is unbounded',
    }

    def additive_chain_tightening_error(fragment, offset):
        """Reject-only tightening for a chain the legacy verdict cleared."""
        chain = additive_chain_parts(fragment, 2)
        if chain is None:
            return None
        leaves, _operators = chain
        for leaf in leaves:
            if not leaf:
                continue
            _origin, _interval, error = additive_operand_info(
                leaf, 'int', offset
            )
            if error in _TIGHTENING_ERRORS:
                return error
            direct = _direct_operand_name(_strip_operand_edges(leaf))
            if direct is None or direct in parameter_indexes:
                continue
            if direct in ambiguous_local_names and direct not in global_types:
                # Shadowed leaf: the evaluated declaration is unknown.
                return 'shadowed additive leaf'
            if (error == 'local additive dependency may change or escape'
                    and not local_write_is_sign_normalization(
                        direct, offset)):
                return error
        return None

    def local_write_is_sign_normalization(name, offset):
        """``v = e % M; ... if (v < 0) v += M;`` is the only later write."""
        declaration_end = local_initializer_ends.get(name)
        initializer = local_initializers.get(name)
        if declaration_end is None or initializer is None:
            return False
        modulo = re.fullmatch(
            r'.+%\s*(?P<modulus>[1-9]\d*)', _strip_operand_edges(initializer),
            re.S,
        )
        if modulo is None:
            return False
        escaped = re.escape(name)
        region = re.sub(
            r'\bif\s*\(\s*' + escaped + r'\s*<\s*0\s*\)\s*'
            + escaped + r'\s*\+=\s*' + modulo.group('modulus')
            + r'\s*;',
            lambda match: ' ' * len(match.group(0)),
            body[declaration_end:offset],
            count=1,
        )
        return not re.search(
            r'(?<!&)&(?!&)\s*(?:\(\s*)*' + escaped + r'\b'
            r'|(?:\+\+|--)\s*(?:\(\s*)*' + escaped + r'\b'
            r'|\b' + escaped + r'\s*(?:\)\s*)*(?:\+\+|--|'
            r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))',
            region,
        )

    def additive_local_has_static_storage(name):
        return bool(re.search(
            r'\bstatic\b[^;{}()=]*\b' + re.escape(name) + r'\b', body
        ))

    def additive_operand_info(fragment, width, offset, seen=()):
        """Resolve an exact immutable scalar origin or a proven interval."""
        source = _strip_operand_edges(fragment)
        expected = (
            (LONG_MIN, LONG_MAX) if width == 'long'
            else (INT_MIN, INT_MAX)
        )
        value = _exact_constant_value(source)
        if value is None:
            value = _typed_integer_literal_value(source)
        if value is not None:
            model = fragment_model(source)
            if (model is None or model[0] not in {'signed', 'unsigned'}
                    or value < expected[0] or value > expected[1]):
                return None, None, 'additive constant type is unsupported'
            return source, (value, value), None

        if re.fullmatch(r'!\s*.+', source, re.S):
            return None, (0, 1), None
        bitwise_not = re.fullmatch(r'~\s*(?P<value>.+)', source, re.S)
        if bitwise_not is not None:
            operand = bitwise_not.group('value')
            origin, interval, error = additive_operand_info(
                operand, width, offset, seen
            )
            model = fragment_model(operand)
            if (error is not None or interval is None or model is None
                    or model[0] not in {'signed', 'unsigned'}):
                return (
                    None, None,
                    error or 'bitwise additive type is ambiguous',
                )
            transformed = (
                (model[3] - interval[1], model[3] - interval[0])
                if model[0] == 'unsigned'
                else (-interval[1] - 1, -interval[0] - 1)
            )
            return source if origin is not None else None, transformed, None

        # D-20260929-02: an unmodified canonical ``for`` index (optionally
        # cast) has the existing proven loop interval.  Not an exact origin.
        loop_interval = (
            canonical_loop_interval(source, offset)
            if additive_mode['value'] == 'new'
            and not loop_index_written_in_body(source) else None
        )
        if (loop_interval is not None
                and expected[0] <= loop_interval[0]
                and loop_interval[1] <= expected[1]):
            return None, loop_interval, None

        # D-20260929-02: ``<operand> * <decimal constant>`` (either order) is
        # bounded only when the operand interval is proven and the product
        # fits its signed int/long result type.  Otherwise it is an error.
        product = (
            re.fullmatch(
                r'(?P<operand>(?:\(\s*[A-Za-z_][\w ]*\)\s*)?[A-Za-z_]\w*)'
                r'\s*\*\s*(?P<factor>\d+)',
                source,
            )
            or re.fullmatch(
                r'(?P<factor>\d+)\s*\*\s*'
                r'(?P<operand>(?:\(\s*[A-Za-z_][\w ]*\)\s*)?[A-Za-z_]\w*)',
                source,
            )
        )
        if product is not None and additive_mode['value'] == 'new':
            factor = _exact_constant_value(product.group('factor'))
            operand = product.group('operand')
            product_model = usual_model(
                fragment_model(operand), fragment_model(product.group('factor'))
            )
            _origin, operand_interval, operand_error = additive_operand_info(
                operand, width, offset, seen
            )
            if (factor is None or operand_error is not None
                    or operand_interval is None or product_model is None
                    or product_model[0] != 'signed'
                    or product_model[4] not in {'int', 'long'}):
                return None, None, 'additive product operand is unproven'
            ends = (operand_interval[0] * factor, operand_interval[1] * factor)
            interval = (min(ends), max(ends))
            if (interval[0] < max(product_model[2], expected[0])
                    or interval[1] > min(product_model[3], expected[1])):
                return None, None, 'additive product may overflow'
            return None, interval, None

        # A prior remainder is useful as a bounded safety proof.  It is not an
        # exact inverse witness, so a potentially overflowing outer add that
        # depends on it remains unresolved below.
        prior_remainder = re.fullmatch(
            r'(?P<value>.+)\s*%\s*(?P<modulus>'
            r'[+\-]?(?:0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
            r'(?:ll|LL|l|L)?)',
            source,
            re.S,
        )
        if prior_remainder is not None:
            modulus = _exact_constant_value(prior_remainder.group('modulus'))
            model = fragment_model(prior_remainder.group('value'))
            if (modulus is None or modulus == 0 or model is None
                    or model[0] not in {'signed', 'unsigned'}):
                return None, None, 'bounded remainder operand is ambiguous'
            magnitude = abs(modulus)
            interval = (
                (0, magnitude - 1) if model[0] == 'unsigned'
                else (-magnitude + 1, magnitude - 1)
            )
            return None, interval, None

        cast = _SIMPLE_INTEGER_CAST_RE.match(source)
        cast_type = (
            cast.group(0)[1:-1].strip() if cast is not None else None
        )
        cast_end = cast.end() if cast is not None else None
        if cast is None:
            alias_cast = re.match(
                r'^\s*\(\s*(?P<type>[A-Za-z_]\w*)\s*\)', source
            )
            resolved_cast = outer_cast_type(source)
            if (alias_cast is not None and resolved_cast is not None
                    and resolved_cast != '__ambiguous_scalar_typedef__'):
                cast_type = resolved_cast
                cast_end = alias_cast.end()
        if cast_type is not None and cast_end is not None:
            cast_bounds = scalar_bounds(cast_type)
            if cast_bounds is None:
                return None, None, 'additive cast is not an integer scalar'
            inner = _strip_operand_edges(source[cast_end:])
            inner_origin, inner_interval, inner_error = additive_operand_info(
                inner, width, offset, seen
            )
            if (inner_error is None and inner_interval is not None
                    and cast_bounds[0] <= inner_interval[0]
                    and inner_interval[1] <= cast_bounds[1]):
                return inner_origin, inner_interval, None
            cast_operand = source[cast_end:].strip()
            cast_is_primary = bool(
                re.fullmatch(r'[A-Za-z_]\w*|\d\w*', cast_operand)
                or (cast_operand.startswith('(')
                    and _strip_operand_edges(cast_operand) != cast_operand
                    and _matching_paren_spans_all(cast_operand))
            )
            if additive_mode['value'] == 'legacy' or not cast_is_primary:
                return None, cast_bounds, None
            # D-20260929-02 (reject-only): the cast cannot bound arithmetic
            # that may already have overflowed before the conversion.
            inner_arith_model = fragment_model(inner)
            if (inner_error is not None
                    and inner_arith_model is not None
                    and inner_arith_model[0] == 'signed'
                    and _ADDITIVE_INNER_ARITHMETIC_RE.search(inner)):
                saved_mode = additive_mode['value']
                additive_mode['value'] = 'new'
                try:
                    verdict, proven = additive_fold_interval(
                        inner, offset, 1, seen
                    )
                finally:
                    additive_mode['value'] = saved_mode
                if (verdict == 'fits' and proven is not None
                        and cast_bounds[0] <= proven[0]
                        and proven[1] <= cast_bounds[1]):
                    return None, proven, None
                return None, None, 'additive cast over unproven arithmetic'
            inner_model = fragment_model(inner)
            if (inner_model is not None and inner_model[0] == 'unsigned'
                    and cast_bounds[0] < 0
                    and (inner_error is not None or inner_interval is None
                         or inner_interval[1] > cast_bounds[1])):
                return (
                    None, None,
                    'unsigned-to-signed additive cast is unbounded',
                )
            return None, cast_bounds, None

        direct = _direct_operand_name(source)
        if direct is None:
            projected = local_fixed_projection_assignment(source, offset)
            if projected is not None:
                return additive_operand_info(projected, width, offset, seen)
            projected_type = member_scalar_type(source)
            projected_bounds = scalar_bounds(projected_type)
            if (projected_bounds is not None
                    and expected[0] <= projected_bounds[0]
                    and projected_bounds[1] <= expected[1]):
                return None, projected_bounds, None
            return None, None, 'additive operand is not a direct scalar origin'
        if direct in seen:
            return None, None, 'additive alias cycle is ambiguous'

        if direct in parameter_indexes:
            declared = parameter_types.get(direct)
            declared_bounds = scalar_bounds(declared)
            if (declared_bounds is None
                    or not expected[0] <= declared_bounds[0]
                    or not declared_bounds[1] <= expected[1]
                    or 'volatile' in (declared or '')):
                return None, None, 'root operand conversion is unsupported'
            if additive_name_changed(direct, 0, offset):
                return None, None, 'root additive dependency may change or escape'
            if (additive_mode['value'] == 'new'
                    and additive_name_written_hard(direct, offset)):
                return None, None, 'root additive dependency may change or escape'
            interval = (
                bounded_value_interval(direct, width, offset)
                if declared_bounds == expected else declared_bounds
            )
            interval = refine_additive_interval(
                direct, interval or declared_bounds, offset
            )
            if interval is None:
                return None, None, 'additive path is unreachable'
            return direct, interval, None

        if direct in global_types:
            if additive_mode['value'] == 'legacy':
                declared_bounds = scalar_bounds(global_types.get(direct))
                if (declared_bounds is not None
                        and expected[0] <= declared_bounds[0]
                        and declared_bounds[1] <= expected[1]):
                    return None, declared_bounds, None
            # D-20260929-02 (reject-only): a file-scope object is not an
            # exact or bounded additive origin.
            return None, None, 'global additive origin is ambiguous'

        initializer = local_initializers.get(direct)
        declaration_end = local_initializer_ends.get(direct)
        declared = local_types.get(direct)
        declared_bounds = scalar_bounds(declared)
        if (initializer is None or declaration_end is None
                or declaration_end >= offset
                or not local_initializer_is_exact_scalar.get(direct, False)
                or direct in ambiguous_local_names
                or declared_bounds is None
                or not expected[0] <= declared_bounds[0]
                or not declared_bounds[1] <= expected[1]
                or 'volatile' in (declared or '')):
            return None, None, 'local additive origin is ambiguous'
        if additive_name_changed(direct, declaration_end, offset):
            return None, None, 'local additive dependency may change or escape'
        if (additive_mode['value'] == 'new'
                and additive_name_written_hard(
                    direct, offset, allow_declaration=True)):
            return None, None, 'local additive dependency may change or escape'
        if (additive_mode['value'] != 'legacy'
                and additive_local_has_static_storage(direct)
                and additive_name_changed(direct, declaration_end, len(body))):
            # D-20260929-02 (reject-only): static storage persists across
            # calls, so a write anywhere in the function (even after the
            # remainder) changes a later call's origin.
            return None, None, 'static additive origin may change'
        origin, interval, error = additive_operand_info(
            initializer, width, offset, seen + (direct,)
        )
        if error is not None:
            return None, None, error
        if (interval is None or interval[0] < declared_bounds[0]
                or interval[1] > declared_bounds[1]):
            return None, declared_bounds, None
        return origin, interval, None

    def additive_numerator_source(fragment, offset):
        """Trace a whole immutable numerator alias to its evaluation point."""
        source = _strip_operand_edges(fragment)
        seen = set()
        while True:
            direct = _direct_operand_name(source)
            if direct is None:
                return source, offset, None
            if direct in seen:
                return source, offset, 'pre-remainder alias cycle is ambiguous'
            seen.add(direct)
            if direct not in local_initializers:
                assignments = list(re.finditer(
                    r'(?<![=!<>])\b' + re.escape(direct)
                    + r'\b\s*=(?!=)\s*(?P<value>[^;]+);',
                    body[:offset],
                ))
                if not assignments:
                    return source, offset, None
                if len(assignments) != 1:
                    return (
                        source, offset,
                        'pre-remainder assignment provenance is path-dependent',
                    )
                assignment = assignments[-1]
                if additive_name_changed(direct, assignment.end(), offset):
                    return (
                        assignment.group('value'), assignment.end(),
                        'pre-remainder assignment may change or escape',
                    )
                source = _strip_operand_edges(assignment.group('value'))
                offset = assignment.end()
                continue
            declaration_end = local_initializer_ends.get(direct)
            initializer = local_initializers.get(direct)
            if (initializer is None or declaration_end is None
                    or declaration_end >= offset
                    or not local_initializer_is_exact_scalar.get(
                        direct, False
                    )
                    or direct in ambiguous_local_names
                    or additive_name_changed(direct, declaration_end, offset)):
                return (
                    initializer or source,
                    declaration_end or offset,
                    'pre-remainder alias may change or escape',
                )
            source = _strip_operand_edges(initializer)
            offset = declaration_end

    def additive_overflow_candidates(operator, left_interval, right_interval,
                                     width):
        minimum, maximum = (
            (LONG_MIN, LONG_MAX) if width == 'long'
            else (INT_MIN, INT_MAX)
        )
        left_low, left_high = left_interval
        right_low, right_high = right_interval
        candidates = []

        def add(left_value, right_value):
            if (left_low <= left_value <= left_high
                    and right_low <= right_value <= right_high):
                result = (
                    left_value + right_value if operator == '+'
                    else left_value - right_value
                )
                item = (left_value, right_value)
                if ((result < minimum or result > maximum)
                        and item not in candidates):
                    candidates.append(item)

        for left_value, right_value in (
                (left_high, right_high), (left_high, right_low),
                (left_low, right_high), (left_low, right_low)):
            add(left_value, right_value)

        if operator == '+':
            add(left_high, maximum - left_high + 1)
            add(maximum - right_high + 1, right_high)
            add(left_low, minimum - left_low - 1)
            add(minimum - right_low - 1, right_low)
        else:
            add(left_high, left_high - maximum - 1)
            add(maximum + right_low + 1, right_low)
            add(left_low, left_low - minimum + 1)
            add(minimum + right_high - 1, right_high)
        return tuple(candidates)

    def helper_return_additive_risk(helper_name, seen=()):
        """Classify helper returns by reusing local remainder provenance."""
        if helper_name in seen:
            return False
        helper_sig = _parse_sig(code, helper_name)
        helper_body = _evaluated_function_body(code, helper_name)
        if helper_sig is None or helper_body is None:
            return True
        returned_matches = tuple(re.finditer(
            r'\breturn\s+([^;]+);', helper_body
        ))
        if not returned_matches:
            return False

        needs_body_probe = False
        argument_probes = []
        for return_index, returned in enumerate(returned_matches):
            expression = _strip_operand_edges(returned.group(1))
            call_source = expression
            for _cast_depth in range(4):
                cast = _SIMPLE_INTEGER_CAST_RE.match(call_source)
                cast_end = cast.end() if cast is not None else None
                cast_type = (
                    cast.group(0)[1:-1].strip()
                    if cast is not None else None
                )
                if cast is None:
                    alias_cast = re.match(
                        r'^\s*\(\s*(?P<type>[A-Za-z_]\w*)\s*\)',
                        call_source,
                    )
                    resolved_cast = outer_cast_type(call_source)
                    if (alias_cast is not None and resolved_cast is not None
                            and resolved_cast
                            != '__ambiguous_scalar_typedef__'):
                        cast_end = alias_cast.end()
                        cast_type = resolved_cast
                if (cast_end is None or not _is_scalar_int(cast_type)):
                    break
                call_source = _strip_operand_edges(call_source[cast_end:])
            call = re.fullmatch(
                r'(?P<callee>[A-Za-z_]\w*)\s*\((?P<args>[^;{}]*)\)',
                call_source,
                re.S,
            )
            callee_sig = (
                _parse_sig(code, call.group('callee'))
                if call is not None else None
            )
            if call is None or callee_sig is None:
                needs_body_probe = True
                continue
            if helper_return_additive_risk(
                    call.group('callee'), seen + (helper_name,)):
                return True
            arguments = (
                _split_top_level_params(call.group('args'))
                if call.group('args').strip() else []
            )
            if len(arguments) != len(callee_sig[1]):
                return True
            resolved_types = _resolve_division_param_types(
                code, callee_sig[1], call.group('callee')
            )
            for argument, resolved_type in zip(arguments, resolved_types):
                if _is_scalar_int(resolved_type):
                    argument_probes.append((return_index, argument))
                    continue
                if re.search(
                        r'(?:\b[A-Za-z_]\w*|\)|\])\s*[+\-]\s*'
                        r'(?:[+\-]?\s*(?:\b[A-Za-z_]\w*|\d|\())',
                        argument):
                    return True

        if not needs_body_probe and not argument_probes:
            return False
        if _additive_probe_depth >= _MAX_ADDITIVE_PROBE_DEPTH:
            message = (
                f'{fn}: additive synthetic probe recursion capacity exceeded'
            )
            if message not in unresolved:
                unresolved.append(message)
            return True
        declarations = []
        for param_type, param_name in helper_sig[1]:
            if (not param_name or '[' in (param_type or '')
                    or '(*' in re.sub(r'\s+', '', param_type or '')):
                return True
            declarations.append(f'{param_type} {param_name}')
        if len(argument_probes) > _MAX_ADDITIVE_HELPER_EDGES:
            message = f'{fn}: additive helper argument capacity exceeded'
            if message not in unresolved:
                unresolved.append(message)
            return True
        probe_name = '__f6_return_additive_probe'
        while re.search(r'\b' + re.escape(probe_name) + r'\b', code):
            probe_name += '_x'

        def probe_body(rewritten_body):
            probe_code = (
                code + '\nstatic long ' + probe_name + '('
                + (','.join(declarations) if declarations else 'void')
                + '){' + rewritten_body + '}\n'
            )
            probe_sig = _parse_sig(probe_code, probe_name)
            if probe_sig is None:
                return True
            _profiles, surface, profile_gaps = _local_edge_profiles(
                probe_code, probe_name, probe_sig[1],
                _additive_probe_depth=_additive_probe_depth + 1,
            )
            for gap in profile_gaps:
                if ('additive synthetic probe recursion capacity exceeded'
                        in gap and gap not in unresolved):
                    unresolved.append(gap)
            return bool(surface or profile_gaps)

        if needs_body_probe:
            rewritten_body = re.sub(
                r'\breturn\s+([^;]+);',
                lambda match: 'return ((' + match.group(1) + ') % 4);',
                helper_body,
            )
            if probe_body(rewritten_body):
                return True

        for target_index, argument in argument_probes:
            chunks = []
            cursor = 0
            for return_index, returned in enumerate(returned_matches):
                chunks.append(helper_body[cursor:returned.start()])
                if return_index == target_index:
                    chunks.append('return ((' + argument + ') % 4);')
                else:
                    chunks.append('return 0;')
                cursor = returned.end()
            chunks.append(helper_body[cursor:])
            if probe_body(''.join(chunks)):
                return True
        return False

    def unsupported_nested_defined_call_result(fragment):
        """Reject call-result wrappers lacking exact return provenance."""
        calls, call_gaps = bounded_defined_calls(fragment)
        if call_gaps:
            return True
        source = _strip_operand_edges(fragment)
        lexical_calls = [
            match
            for candidate in _defined_function_names(code)
            for match in re.finditer(
                r'\b' + re.escape(candidate) + r'\s*\(', source
            )
        ]
        if not calls and not lexical_calls:
            return False
        direct = re.fullmatch(
            r'(?P<callee>[A-Za-z_]\w*)\s*\([^;{}]*\)', source, re.S
        )
        return not (
            direct is not None
            and len(lexical_calls) == 1
            and (not calls or len(calls) == 1
                 and calls[0][1] == direct.group('callee')
                 and calls[0][2] is not None)
        )

    def storage_roots(fragment):
        """Return known objects participating in a projected expression."""
        known = set(parameter_types) | set(local_types) | set(global_types)
        return {
            name for name in re.findall(
                r'\b[A-Za-z_]\w*\b', fragment or ''
            ) if name in known
        }

    def storage_type(name):
        return (
            parameter_types.get(name)
            or local_types.get(name)
            or global_types.get(name)
            or ''
        )

    def projection_storage_roots(fragment):
        """Return only aggregate/array/pointer objects, never index scalars."""
        return {
            name for name in storage_roots(fragment)
            if ('*' in storage_type(name) or '[' in storage_type(name)
                or re.search(r'\b(?:struct|union)\b', storage_type(name)))
        }

    def external_object_mutation_before(fragment, offset):
        """Fail closed when an unknown call may write numerator storage."""
        roots = storage_roots(fragment)
        if not roots:
            return False
        calls, call_gaps = bounded_external_calls(body[:offset])
        if call_gaps:
            return True
        for _call_offset, _callee, arguments in calls:
            if arguments is None:
                return True
            if any(
                    argument_mutably_targets(
                        argument, root, storage_type(root)
                    )
                    for argument in arguments for root in roots):
                return True
        return False

    def derived_storage_additive_write_before(fragment, offset):
        """Catch equivalent lvalues outside the identifier-rooted parser."""
        roots = storage_roots(fragment)
        if not roots:
            return False
        for write in broad_assignment_writes(body[:offset]):
            lvalue = broad_assignment_lvalue(body[:offset], write)
            if not roots.intersection(storage_roots(lvalue)):
                continue
            compact_lvalue = re.sub(r'\s+', '', lvalue)
            modeled_lvalue = compact_lvalue.lstrip('(')
            if re.fullmatch(
                    r'[A-Za-z_]\w*(?:(?:\[[^]]*\])|'
                    r'(?:(?:->|\.)[A-Za-z_]\w*))*', modeled_lvalue):
                # Identifier-rooted writes are already modeled by the exact
                # assignment/update provenance paths.
                continue
            operator = write.group('operator')
            if operator in {'+=', '-='}:
                return True
            if transported_additive_risk(write.group('value')):
                return True
        return False

    def storage_root_additive_risk(root, offset, seen=()):
        """Propagate additive taint through aggregate copies and copiers."""
        if root in seen:
            return True
        initializer = local_initializers.get(root)
        initializer_end = local_initializer_ends.get(root)
        if (initializer is not None and initializer_end is not None
                and initializer_end <= offset
                and transported_additive_risk(initializer)):
            return True
        ancestry = seen + (root,)
        for assignment in object_assignments:
            if assignment.end() > offset or root not in projection_storage_roots(
                    assignment.group('lhs')):
                continue
            value = assignment.group('value')
            if transported_additive_risk(value):
                return True
            if any(storage_root_additive_risk(
                    source_root, assignment.start(), ancestry
            ) for source_root in projection_storage_roots(value)
                    if source_root != root):
                return True

        calls, call_gaps = bounded_defined_calls(body[:offset])
        if call_gaps:
            return True
        for call_offset, helper, arguments in calls:
            helper_sig = _parse_sig(code, helper)
            if arguments is None or helper_sig is None:
                continue
            for index, argument in enumerate(arguments):
                if index >= len(helper_sig[1]) or not argument_mutably_targets(
                        argument, root, storage_type(root)):
                    continue
                templates, transport_gaps = (
                    helper_projection_write_templates(helper, index)
                )
                composed, compose_gaps = compose_write_templates(
                    templates, helper_sig, arguments
                )
                if transport_gaps or compose_gaps:
                    return True
                for item in composed:
                    if transported_additive_risk(item):
                        return True
                    if any(storage_root_additive_risk(
                            source_root, call_offset, ancestry
                    ) for source_root in projection_storage_roots(item)
                            if source_root != root):
                        return True
        return False

    def projected_source_additive_risk(fragment, offset):
        """Keep aggregate initializer/assignment arithmetic fail-visible."""
        source = re.sub(r'\s+', '', _strip_operand_edges(fragment))
        roots = projection_storage_roots(source)
        if not roots or _direct_operand_name(source) is not None:
            return False
        if not re.search(r'\[[^]]*\]|(?:->|\.)[A-Za-z_]\w*', source):
            # Scalar arithmetic/aliases use the exact additive provenance
            # path. Aggregate copy taint is only relevant to a projection.
            return False
        if any(storage_root_additive_risk(root, offset) for root in roots):
            return True
        for root in roots:
            initializer = local_initializers.get(root)
            initializer_end = local_initializer_ends.get(root)
            if (initializer is not None and initializer_end is not None
                    and initializer_end < offset
                    and transported_additive_risk(initializer)):
                return True
        for assignment in object_assignments:
            if assignment.end() >= offset:
                continue
            if not roots.intersection(storage_roots(
                    assignment.group('lhs'))):
                continue
            if transported_additive_risk(assignment.group('value')):
                return True
        return False

    # Bare signed addition remains calibrated caller responsibility.  Only an
    # addition/subtraction evaluated as a remainder numerator gets an exact
    # extreme witness: reducing after the operation cannot make prior UB safe.
    for remainder in additive_remainders:
        numerator = _left_operand_fragment(body, remainder.start())
        if not numerator:
            continue
        raw_numerator = _strip_operand_edges(numerator)
        remainder_prefix = body[:remainder.start()].rstrip()
        if re.search(
                r'\*\s*' + re.escape(raw_numerator) + r'\s*$',
                remainder_prefix):
            has_surface = True
            unresolved.append(
                f'{fn}: dereferenced helper return before remainder is unmapped'
            )
            continue
        if _update_operator_positions(raw_numerator):
            has_surface = True
            unresolved.append(
                f'{fn}: updated pre-remainder projection is unmapped'
            )
            continue
        if unsupported_nested_defined_call_result(raw_numerator):
            has_surface = True
            unresolved.append(
                f'{fn}: projected helper return before remainder is unmapped'
            )
            continue
        if external_object_mutation_before(
                raw_numerator, remainder.start()):
            has_surface = True
            unresolved.append(
                f'{fn}: external pre-remainder mutation is unmapped'
            )
            continue
        if derived_storage_additive_write_before(
                raw_numerator, remainder.start()):
            has_surface = True
            unresolved.append(
                f'{fn}: derived pre-remainder write is unmapped'
            )
            continue
        if projected_source_additive_risk(
                raw_numerator, remainder.start()):
            has_surface = True
            unresolved.append(
                f'{fn}: aggregate pre-remainder additive source is unmapped'
            )
            continue
        raw_base_match = re.match(r'\s*([A-Za-z_]\w*)', raw_numerator)
        raw_global_base = (
            raw_base_match.group(1) if raw_base_match is not None else None
        )
        if (raw_global_base in global_types
                and global_additive_helper_write_before(
                    raw_numerator, remainder.start())):
            has_surface = True
            unresolved.append(
                f'{fn}: helper-written global remainder value is unmapped'
            )
            continue
        if projected_additive_helper_write_before(
                raw_numerator, remainder.start()):
            has_surface = True
            unresolved.append(
                f'{fn}: helper-written aggregate remainder value is unmapped'
            )
            continue
        mutated_roots = {
            name for name in signed_root_dependencies(raw_numerator)
            if (additive_update_before(name, remainder.start())
                or additive_address_escaped_before(name, remainder.start()))
        }
        if (mutated_roots or rooted_mutated_local(
                raw_numerator, remainder.start())
                or any(re.search(
                    r'(?:\+\+|--)\s*\b' + re.escape(name) + r'\b'
                    r'|\b' + re.escape(name) + r'\b\s*(?:\+\+|--)',
                    raw_numerator,
                ) for name in parameter_indexes)):
            has_surface = True
            unresolved.append(
                f'{fn}: mutated pre-remainder additive value is unmapped'
            )
            continue
        def additive_site_tail(numerator, remainder_start):
            result_surface = [False]
            result_unresolved = []
            result_profiles = []

            def run():
                    nonlocal numerator
                    numerator, evaluation_offset, alias_error = additive_numerator_source(
                        numerator, remainder_start
                    )
                    additive, any_additive = binary_additive_parts(numerator)
                    if additive is None:
                        if (additive_mode['value'] == 'tight' and any_additive
                                and alias_error is None):
                            tight_error = additive_chain_tightening_error(
                                numerator, evaluation_offset
                            )
                            if tight_error is not None:
                                result_surface[0] = True
                                result_unresolved.append(
                                    f'{fn}: pre-remainder additive expression '
                                    f'is ambiguous: {tight_error}'
                                )
                                return
                        dependencies = signed_root_dependencies(numerator)
                        helper_call = re.fullmatch(
                            r'(?P<callee>[A-Za-z_]\w*)\s*\([^;{}]*\)',
                            _strip_operand_edges(numerator),
                            re.S,
                        )
                        helper_additive = False
                        if helper_call is not None:
                            helper_additive = helper_return_additive_risk(
                                helper_call.group('callee')
                                )
                        chain_verdict = (
                            additive_chain_verdict(numerator, evaluation_offset)
                            if additive_mode['value'] == 'new' and any_additive and alias_error is None
                            and not helper_additive else 'legacy'
                        )
                        if chain_verdict == 'fits':
                            return
                        if (chain_verdict == 'refuse'
                                or (any_additive and dependencies)
                                or alias_error is not None or helper_additive):
                            result_surface[0] = True
                            result_unresolved.append(
                                f'{fn}: pre-remainder additive expression is ambiguous'
                                + (f': {alias_error}' if alias_error else '')
                            )
                        return
                    if alias_error is not None:
                        result_surface[0] = True
                        result_unresolved.append(
                            f'{fn}: pre-remainder additive provenance unmapped: '
                            + alias_error
                        )
                        return
                    left, operator, right = additive
                    left_model = fragment_model(left)
                    right_model = fragment_model(right)
                    result_model = usual_model(left_model, right_model)
                    if result_model is None or result_model[0] == 'unknown':
                        result_surface[0] = True
                        result_unresolved.append(
                            f'{fn}: pre-remainder additive effective type is unmapped'
                        )
                        return
                    if result_model[0] != 'signed':
                        return
                    if result_model[4] not in {'int', 'long'}:
                        result_surface[0] = True
                        result_unresolved.append(
                            f'{fn}: pre-remainder additive signed width is unmapped'
                        )
                        return
                    width = result_model[4]
                    left_origin, left_interval, left_error = additive_operand_info(
                        left, width, evaluation_offset
                    )
                    right_origin, right_interval, right_error = additive_operand_info(
                        right, width, evaluation_offset
                    )
                    if left_error is not None or right_error is not None:
                        if (additive_operand_error_is_relevant(left, evaluation_offset)
                                or additive_operand_error_is_relevant(
                                    right, evaluation_offset)):
                            result_surface[0] = True
                            result_unresolved.append(
                                f'{fn}: pre-remainder additive provenance unmapped: '
                                + (left_error or right_error)
                            )
                        return
                    minimum, maximum = (
                        (LONG_MIN, LONG_MAX) if width == 'long'
                        else (INT_MIN, INT_MAX)
                    )
                    if (operator == '-' and left_origin is not None
                            and left_origin == right_origin):
                        return
                    endpoint_results = [
                        (left_value + right_value if operator == '+'
                         else left_value - right_value)
                        for left_value in left_interval
                        for right_value in right_interval
                    ]
                    if (min(endpoint_results) >= minimum
                            and max(endpoint_results) <= maximum):
                        return
                    result_surface[0] = True
                    if left_origin is None or right_origin is None:
                        result_unresolved.append(
                            f'{fn}: pre-remainder additive inverse is unmapped'
                        )
                        return
                    assignments = None
                    profile_key = (width, 'pre_rem_add')
                    if (operator == '+' and left_origin == right_origin
                            and left_origin is not None):
                        for correlated in (maximum // 2 + 1, minimum // 2 - 1):
                            if not (left_interval[0] <= correlated <= left_interval[1]
                                    and right_interval[0] <= correlated
                                    <= right_interval[1]):
                                continue
                            assignments = exact_value_assignments(
                                ((left_origin, correlated),
                                 (right_origin, correlated)),
                                width,
                                evaluation_offset,
                                allow_simple_active_control=True,
                            )
                            if assignments is not None:
                                profile_key = (
                                    width, 'pre_rem_add', 'double', correlated
                                )
                                break
                    for left_value, right_value in additive_overflow_candidates(
                            operator, left_interval, right_interval, width):
                        if assignments is not None:
                            break
                        assignments = exact_value_assignments(
                            ((left_origin, left_value), (right_origin, right_value)),
                            width,
                            evaluation_offset,
                            allow_simple_active_control=True,
                        )
                        if assignments is not None:
                            break
                    if assignments is None:
                        result_unresolved.append(
                            f'{fn}: pre-remainder additive edge has no exact witness'
                        )
                    else:
                        result_profiles.append((assignments, profile_key))

            run()
            return result_surface[0], result_unresolved, result_profiles

        additive_mode['value'] = 'legacy'
        legacy = additive_site_tail(numerator, remainder.start())
        chosen = legacy
        if not legacy[1] and not legacy[2]:
            # Legacy clears: only the four tightening classes may refuse.
            additive_mode['value'] = 'tight'
            tightened = additive_site_tail(numerator, remainder.start())
            if tightened[1]:
                chosen = tightened
        elif legacy[1]:
            # Legacy refuses: consult the new chain/leaf path as a fallback.
            additive_mode['value'] = 'new'
            fallback = additive_site_tail(numerator, remainder.start())
            if not fallback[1] and not fallback[2]:
                chosen = fallback
        additive_mode['value'] = 'legacy'
        if not chosen[1]:
            d03_error = preexisting_tightening_error(
                numerator, remainder.start()
            )
            if d03_error is not None:
                chosen = (True, [
                    f'{fn}: pre-remainder additive expression is '
                    f'ambiguous: {d03_error}'
                ], [])
        if chosen[0]:
            has_surface = True
        unresolved.extend(chosen[1])
        for assignments, profile_key in chosen[2]:
            add_profile(assignments, profile_key)

    # Compound additive updates followed by ``%=`` evaluate the update before
    # reduction just like an explicit ``x % m`` spelling.
    for remainder_assignment in (
            item for item in additive_remainders if item.group() == '%='):
        numerator = _left_operand_fragment(
            body, remainder_assignment.start()
        )
        direct = _direct_operand_name(_strip_operand_edges(numerator or ''))
        if (direct is not None
                and (additive_update_before(direct,
                                            remainder_assignment.start())
                     or rooted_mutated_local(
                         direct, remainder_assignment.start()
                     ))):
            has_surface = True
            unresolved.append(
                f'{fn}: additive value before remainder assignment is unmapped'
            )

    # Signed multiplication.  Immediate operands keep declarator/dereference
    # stars out of the central operator scan.
    compound_literal = re.compile(
        r'(?P<operand>\(\s*(?P<type>[^(){}]+?)\s*\)\s*'
        r'\{(?P<initializer>(?:[^{}]|\{[^{}]*\})*)\}'
        r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|(?:\s*\[[^]]*\]))*)'
    )

    def relevant_compound_literal(match):
        if match is None:
            return False
        type_text = re.sub(r'\s*\[[^]]*\]', '', match.group('type')).strip()
        if _type_is_nonintegral(type_text):
            return False
        model = integer_model(type_text)
        bounds = scalar_bounds(type_text)
        if model is None or bounds is None:
            return True
        if model[0] != 'signed':
            return False
        result_bounds = (
            (LONG_MIN, LONG_MAX) if model[4] == 'long'
            else (INT_MIN, INT_MAX)
        )
        products = [
            left * right for left in bounds for right in bounds
        ]
        return min(products) < result_bounds[0] or max(products) > result_bounds[1]

    def has_unparsed_compound_literal(fragment):
        for marker in re.finditer(r'\)\s*\{', fragment):
            depth = 0
            open_paren = None
            for index in range(marker.start(), -1, -1):
                depth += (fragment[index] == ')') - (fragment[index] == '(')
                if depth == 0:
                    open_paren = index
                    break
            if open_paren is None:
                continue
            designator = re.search(r'([A-Za-z_]\w*)\s*$', fragment[:open_paren])
            if designator is not None and designator.group(1) in {
                    'if', 'for', 'while', 'switch'}:
                continue
            type_text = fragment[open_paren + 1:marker.start()].strip()
            tokens = set(re.findall(r'[A-Za-z_]\w*', type_text))
            if ('[' in type_text or tokens & {
                    'void', 'char', 'short', 'int', 'long', 'signed',
                    'unsigned', 'float', 'double', '_Bool', 'struct',
                    'union', 'enum',
                } or tokens & (
                    set(file_typedefs) | set(local_typedefs)
                )):
                return True
        return False

    for operator in re.finditer(r'(?<![/*])\*=?', body):
        if operator.group() == '*':
            if operator.start() in syntax_only_star_offsets:
                continue
            cursor = operator.start()
            while cursor and body[cursor - 1].isspace():
                cursor -= 1
            if (not cursor or body[cursor - 1] in '([{=,:?;!~+*/%&|^<>'
                    or re.search(r'\breturn\s*$', body[:cursor])
                    or re.search(
                        r'\b(?:sizeof|_Alignof)\s*$', body[:cursor]
                    )):
                continue
        left_compound = re.search(
            compound_literal.pattern + r'\s*$', body[:operator.start()]
        )
        right_compound = compound_literal.match(body, operator.end())
        statement_start = max(
            body.rfind(delimiter, 0, operator.start()) for delimiter in ';'
        )
        raw_compound = (
            (left_compound is None and has_unparsed_compound_literal(
                body[statement_start + 1:operator.start()]
            ))
            or (right_compound is None and has_unparsed_compound_literal(
                body[operator.end():]
            ))
        )
        if (relevant_compound_literal(left_compound)
                or relevant_compound_literal(right_compound)
                or raw_compound):
            has_surface = True
            unresolved.append(f'{fn}: compound-literal product unmapped')
            continue
        left = _left_operand_fragment(body, operator.start())
        right = _right_operand_fragment(body, operator.end())
        if not left or not right:
            continue
        shadowed_names = {
            name for name in (
                ambiguous_shadowed_parameters | ambiguous_shadowed_globals
                | ambiguous_local_names | loop_shadowed_names
            )
            if re.search(
                r'\b' + re.escape(name) + r'\b', left + ' ' + right
            )
        }
        safe_shadow = bool(shadowed_names) and all(
            name in ambiguous_shadowed_parameters
            and safe_same_type_unsigned_shadow(
                name, left, right, operator.start()
            )
            for name in shadowed_names
        )
        if shadowed_names and not safe_shadow:
            has_surface = True
            unresolved.append(f'{fn}: shadowed scalar product')
            continue
        if any(
                name not in global_types
                and re.search(r'\b' + re.escape(name) + r'\b',
                              left + ' ' + right)
                for name in tainted_object_roots):
            has_surface = True
            unresolved.append(f'{fn}: parameter-tainted object product')
            continue
        if proven_zero(left) or proven_zero(right):
            continue
        left_model = fragment_model(left)
        right_model = fragment_model(right)
        product_model = usual_model(left_model, right_model)
        product_width = (
            product_model[4]
            if product_model is not None and product_model[0] == 'signed'
            else None
        )
        left_width = signed_width(left)
        right_width = signed_width(right)
        left_value = _exact_constant_value(expand(left))
        right_value = _exact_constant_value(expand(right))

        if any(
                model is not None and model[0] == 'unknown'
                for model in (left_model, right_model)):
            has_surface = True
            unresolved.append(f'{fn}: ambiguous local typedef product')
            continue

        # Multiplication by the exact effective values zero or one cannot
        # overflow.  Keep minus one in the signed-minimum path below.
        if (product_model is not None
                and (left_value in (0, 1) or right_value in (0, 1))):
            continue

        exact_controls = edge_exact_values(operator.start())
        if product_width is not None and exact_controls:
            controlled_left = branch_controlled_value(left, exact_controls)
            controlled_right = branch_controlled_value(right, exact_controls)
            if controlled_left is not None and controlled_right is not None:
                result = controlled_left * controlled_right
                result_bounds = (
                    (LONG_MIN, LONG_MAX)
                    if product_width == 'long' else (INT_MIN, INT_MAX)
                )
                if result_bounds[0] <= result <= result_bounds[1]:
                    continue
                has_surface = True
                add_profile(
                    tuple(sorted(exact_controls.items())),
                    (product_width, 'mul'),
                )
                continue

        if product_width is not None:
            left_interval = bounded_value_interval(
                left, product_width, operator.start()
            )
            right_interval = bounded_value_interval(
                right, product_width, operator.start()
            )
            if left_interval is not None and right_interval is not None:
                products = [
                    left_bound * right_bound
                    for left_bound in left_interval
                    for right_bound in right_interval
                ]
                result_bounds = (
                    (LONG_MIN, LONG_MAX)
                    if product_width == 'long' else (INT_MIN, INT_MAX)
                )
                if (min(products) >= result_bounds[0]
                        and max(products) <= result_bounds[1]):
                    continue

        relevant_if_mutated = product_width is not None
        for operand_width, factor in (
                (left_width, right_value), (right_width, left_value)):
            if operand_width is None or factor in (None, 0, 1):
                continue
            if factor == -1:
                relevant_if_mutated = True
                continue
            maximum = LONG_MAX if operand_width == 'long' else INT_MAX
            cap = _SQRT_LONG_MAX if operand_width == 'long' else _SQRT_MAX
            if maximum // abs(factor) + 1 <= cap:
                relevant_if_mutated = True
        if (relevant_if_mutated
                and dependency_mutated_before((left, right), operator.start())):
            has_surface = True
            unresolved.append(f'{fn}: mutated multiplication dependency')
            continue

        # Multiplication by -1 is the signed-minimum negation boundary.
        if left_value == -1 and product_width is not None:
            width = product_width
            minimum = SIGNED_DIVISION_OVERFLOW_PAIRS[(width, 'div')][0]
            has_surface = True
            assignments = exact_assignments(
                (right,), minimum, width, operator.start()
            )
            if assignments is None:
                unresolved.append(f'{fn}: signed multiply-negation unmapped')
            else:
                add_profile(assignments, (width, 'neg'))
            continue
        if right_value == -1 and product_width is not None:
            width = product_width
            minimum = SIGNED_DIVISION_OVERFLOW_PAIRS[(width, 'div')][0]
            has_surface = True
            assignments = exact_assignments(
                (left,), minimum, width, operator.start()
            )
            if assignments is None:
                unresolved.append(f'{fn}: signed multiply-negation unmapped')
            else:
                add_profile(assignments, (width, 'neg'))
            continue

        if product_width is not None and right_value not in (None, -1, 0, 1):
            width = product_width
            boundary = _signed_factor_overflow_boundary(right_value, width)
            has_surface = True
            if boundary is None:
                unresolved.append(f'{fn}: signed factor value unmapped')
            else:
                cap = _SQRT_LONG_MAX if width == 'long' else _SQRT_MAX
                scoped_indexes = set()
                assignments = exact_assignments(
                    (left,), boundary, width, operator.start(),
                    operand_indexes=(
                        scoped_indexes if boundary > cap else None
                    ),
                )
                if assignments is None:
                    unresolved.append(f'{fn}: signed factor edge unmapped')
                else:
                    add_profile(
                        assignments, (width, 'mul'), scoped_indexes
                    )
            continue
        if product_width is not None and left_value not in (None, -1, 0, 1):
            width = product_width
            boundary = _signed_factor_overflow_boundary(left_value, width)
            has_surface = True
            if boundary is None:
                unresolved.append(f'{fn}: signed factor value unmapped')
            else:
                cap = _SQRT_LONG_MAX if width == 'long' else _SQRT_MAX
                scoped_indexes = set()
                assignments = exact_assignments(
                    (right,), boundary, width, operator.start(),
                    operand_indexes=(
                        scoped_indexes if boundary > cap else None
                    ),
                )
                if assignments is None:
                    unresolved.append(f'{fn}: signed factor edge unmapped')
                else:
                    add_profile(
                        assignments, (width, 'mul'), scoped_indexes
                    )
            continue

        if product_width is not None:
            width = product_width
            boundary = RESULT_OVERFLOW_BOUNDARIES[(width, 'mul')]
            has_surface = True
            assignments = exact_assignments(
                (left, right), boundary, width, operator.start()
            )
            if assignments is None:
                unresolved.append(f'{fn}: signed variable product unmapped')
            else:
                add_profile(assignments, (width, 'mul'))
            continue

        if product_model is None and any(
                re.search(r'\b[A-Za-z_]\w*\b', expand(fragment))
                for fragment in (left, right)):
            has_surface = True
            unresolved.append(f'{fn}: product effective type unmapped')
            continue

        # Proven parameter-rooted lvalue self-products are relevant even when
        # the current fixture cannot initialize the pointee/member safely.
        canonical_left = re.sub(r'\s+', '', expand(left))
        canonical_right = re.sub(r'\s+', '', expand(right))
        base = re.match(r'(?:\(\*)?([A-Za-z_]\w*)', canonical_left)
        rooted_local = False
        if base is not None:
            initializer = re.search(
                r'\b' + re.escape(base.group(1))
                + r'(?:\s*\[[^]]*\])?\s*=\s*([^;]+);',
                body,
            )
            rooted_local = bool(
                initializer is not None
                and any(
                    re.search(r'\b' + re.escape(name) + r'\b',
                              initializer.group(1))
                    for name in parameter_indexes
                )
            )
        if (canonical_left == canonical_right
                and any(marker in canonical_left for marker in ('*', '[', '.', '->'))
                and (product_model is None or product_model[0] == 'signed')
                and (rooted_local or any(
                    re.search(r'\b' + re.escape(name) + r'\b', canonical_left)
                    for name in parameter_indexes
                ))):
            has_surface = True
            unresolved.append(f'{fn}: parameter-rooted lvalue product unmapped')

    def record_negation(expression, width=None, offset=None):
        nonlocal has_surface
        resolved_width = width or signed_width(expression)
        if resolved_width is None:
            return
        if (offset is not None
                and dependency_mutated_before((expression,), offset)):
            has_surface = True
            unresolved.append(f'{fn}: mutated negation dependency')
            return
        minimum = SIGNED_DIVISION_OVERFLOW_PAIRS[(resolved_width, 'div')][0]
        exact_controls = edge_exact_values(offset) if offset is not None else {}
        controlled = branch_controlled_value(expression, exact_controls)
        if controlled is not None:
            if controlled != minimum:
                return
            has_surface = True
            add_profile(
                tuple(sorted(exact_controls.items())),
                (resolved_width, 'neg'),
            )
            return
        interval = expression_interval(expression, resolved_width)
        if interval is not None and not interval[0] <= minimum <= interval[1]:
            return
        has_surface = True
        assignments = exact_assignments(
            (expression,), minimum, resolved_width, offset
        )
        if assignments is None:
            unresolved.append(f'{fn}: signed negation edge unmapped')
        else:
            add_profile(assignments, (resolved_width, 'neg'))

    unary = re.compile(
        r'(?:^|\breturn\b|[({=,:?;!~+*/%&|^<>])\s*-(?!-)\s*',
        re.M,
    )
    for match in unary.finditer(body):
        expression = _right_operand_fragment(body, match.end())
        if expression:
            record_negation(expression, offset=match.start())

    for match in re.finditer(r'\b0(?:[uUlL]*)\s*-\s*', body):
        expression = _right_operand_fragment(body, match.end())
        if expression:
            record_negation(expression, offset=match.start())

    for call in re.finditer(
            r'\b(?P<name>(?:__builtin_)?(?:abs|labs|llabs)|imaxabs)\s*\(',
            body):
        open_paren = call.end() - 1
        depth = 1
        end = open_paren + 1
        while end < len(body) and depth:
            depth += (body[end] == '(') - (body[end] == ')')
            end += 1
        if depth:
            unresolved.append(f'{fn}: unbalanced signed absolute-value call')
            has_surface = True
            continue
        width = 'int' if call.group('name').endswith('abs') and not (
            call.group('name').endswith('labs')
            or call.group('name').endswith('llabs')
            or call.group('name') == 'imaxabs'
        ) else 'long'
        record_negation(
            body[open_paren + 1:end - 1], width, call.start()
        )

    return (
        tuple(profiles),
        has_surface,
        tuple(dict.fromkeys(unresolved)),
    )


def _composite_call_target_sets(body, defined_names):
    """Return source-defined names inside balanced indirect call designators."""
    defined = frozenset(defined_names)
    target_sets = []
    for call_open, char in enumerate(body or ''):
        if char != '(':
            continue
        cursor = call_open
        while cursor and (body or '')[cursor - 1].isspace():
            cursor -= 1
        if not cursor or (body or '')[cursor - 1] != ')':
            continue
        close = cursor - 1
        depth = 0
        designator_open = None
        for index in range(close, -1, -1):
            depth += ((body or '')[index] == ')') - ((body or '')[index] == '(')
            if depth == 0:
                designator_open = index
                break
        if designator_open is None:
            continue
        designator = (body or '')[designator_open:close + 1]
        if _finite_defined_function_targets(designator, defined) is not None:
            continue
        targets = frozenset(
            name for name in re.findall(r'\b([A-Za-z_]\w*)\b', designator)
            if name in defined
        )
        if targets and targets not in target_sets:
            target_sets.append(targets)
    return tuple(target_sets)


def _potential_defined_callees(body, defined_names):
    """Return bounded direct/alias/composite source-defined call targets."""
    defined = frozenset(defined_names)
    targets = {
        name for _offset, name, _arguments in _direct_defined_calls(
            body, defined
        )
    }
    targets.update(
        name
        for group in _composite_call_target_sets(body, defined)
        for name in group
    )
    called_names = set(re.findall(r'\b([A-Za-z_]\w*)\s*\(', body or ''))
    for alias in called_names - defined:
        for assignment in re.finditer(
                r'\b' + re.escape(alias) + r'\s*=\s*([^;{}]+);',
                body or ''):
            targets.update(
                name for name in re.findall(
                    r'\b([A-Za-z_]\w*)\b', assignment.group(1)
                ) if name in defined
            )
    return frozenset(targets)


def _relevant_defined_functions(code, defined_names):
    """Compute source functions that locally or transitively reach F6 work."""
    defined = tuple(defined_names)
    bodies = {
        name: _evaluated_function_body(code, name) or '' for name in defined
    }
    callees = {
        name: _potential_defined_callees(bodies[name], defined)
        for name in defined
    }
    relevant = set()
    for name in defined:
        parsed = _parse_sig(code, name)
        if parsed is None:
            continue
        params = parsed[1]
        _profiles, edge_surface, _edge_gaps = _local_edge_profiles(
            code, name, params
        )
        if _local_division_expression_count(code, name, params) or edge_surface:
            relevant.add(name)
    changed = True
    while changed:
        changed = False
        for name in defined:
            if name not in relevant and callees[name] & relevant:
                relevant.add(name)
                changed = True
    return frozenset(relevant)


def _direct_root_argument(fragment, root_params):
    names = {
        name: index for index, (_param_type, name) in enumerate(root_params)
        if name
    }
    normalized = _normalize_division_priority_source(fragment or '', names)
    match = re.fullmatch(r'\s*\(*\s*([A-Za-z_]\w*)\s*\)*\s*', normalized)
    return names.get(match.group(1)) if match is not None else None


def _macro_analysis_source(source):
    """Apply C line-splicing/comment phases before parsing ``#define``."""
    spliced = re.sub(r'\\\r?\n', '', source or '')
    normalized = re.sub(
        r'(?m)^([^\S\n]*)%:',
        r'\1# ',
        spliced,
    )
    try:
        from src.verification.engine import blank_noncode
        normalized = blank_noncode(normalized)
    except Exception:
        pass
    # A leading comment is replaced with spaces during phase 3, so a digraph
    # directive such as ``/**/ %:define`` only becomes line-leading here.
    return re.sub(
        r'(?m)^([^\S\n]*)%:',
        r'\1# ',
        normalized,
    )


def _macro_definition_records(source):
    """Return normalized source plus bounded lexical ``#define`` records."""
    normalized = _macro_analysis_source(source)
    records = []
    for definition in re.finditer(
            r'(?m)^[^\S\n]*#[^\S\n]*define[^\S\n]+'
            r'(?P<name>[^\W\d]\w*)(?P<tail>[^\n]*)',
            normalized):
        tail = definition.group('tail')
        formals = None
        replacement = tail.lstrip(' \t')
        if tail.startswith('('):
            close = tail.find(')')
            if close < 0:
                formals = tail
                replacement = ''
            else:
                formals = tail[:close + 1]
                replacement = tail[close + 1:].lstrip(' \t')
        records.append({
            'name': definition.group('name'),
            'formals': formals,
            'replacement': replacement,
            'start': definition.start(),
            'end': definition.end(),
        })
    return normalized, records


def _has_extended_call_identifier(source):
    """Whether a call designator uses an unmodeled C extended identifier."""
    return bool(re.search(
        r'(?:(?:\b\w*[^\x00-\x7f]\w*)|'
        r'(?:(?:[A-Za-z_]\w*)?'
        r'(?:\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}))+'
        r'(?:[A-Za-z_0-9]\w*)?))\s*\(',
        source or '',
    ))


_STANDARD_F6_HELPERS = frozenset({
    'div', 'ldiv', 'lldiv', 'imaxdiv',
    'abs', 'labs', 'llabs', 'imaxabs',
})


def _standard_f6_value_helpers(source):
    pattern = '|'.join(sorted(_STANDARD_F6_HELPERS, key=len, reverse=True))
    return tuple(dict.fromkeys(
        match.group('target') for match in re.finditer(
            r'\b(?P<target>' + pattern + r')\b(?!\s*\()',
            source or '',
        )
    ))


def _standard_f6_indirect_dispatches(source):
    """Return standard F6 helpers called through a local value flow."""
    helper_pattern = '|'.join(
        sorted(_STANDARD_F6_HELPERS, key=len, reverse=True)
    )
    value_uses = list(re.finditer(
        r'\b(?P<target>' + helper_pattern + r')\b(?!\s*\()',
        source or '',
    ))
    if not value_uses:
        return ()

    roots = {}

    def lhs_root(lhs):
        pointer = re.search(r'\(\s*\*\s*([A-Za-z_]\w*)\s*\)', lhs)
        if pointer is not None:
            return pointer.group(1)
        aggregate = re.search(
            r'\b(?:struct|union)\s+[A-Za-z_]\w*\s+'
            r'([A-Za-z_]\w*)\b', lhs
        )
        if aggregate is not None:
            return aggregate.group(1)
        array = re.search(r'\b([A-Za-z_]\w*)\s*\[[^]]*\]', lhs)
        if array is not None:
            return array.group(1)
        lvalue = re.search(
            r'\b([A-Za-z_]\w*)'
            r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|'
            r'(?:\s*\[[^]]*\]))*\s*$', lhs
        )
        if lvalue is not None:
            return lvalue.group(1)
        names = re.findall(r'\b([A-Za-z_]\w*)\b', lhs)
        return names[-1] if names else None

    for value_use in value_uses:
        statement_start = (source or '').rfind(';', 0, value_use.start()) + 1
        statement_end = (source or '').find(';', value_use.end())
        if statement_end < 0:
            statement_end = len(source or '')
        statement = (source or '')[statement_start:statement_end]
        relative_target = value_use.start() - statement_start
        equals = statement.rfind('=', 0, relative_target)
        if equals < 0:
            continue
        root = lhs_root(statement[:equals])
        if root is not None:
            previous = roots.get(root)
            item = (value_use.start(), {value_use.group('target')})
            if previous is None:
                roots[root] = item
            else:
                previous[1].add(value_use.group('target'))

    assignments = list(re.finditer(
        r'(?P<lhs>(?:^|(?<=[;{}]))[^;{}=]*?)'
        r'(?<![=!<>])=(?!=)\s*'
        r'(?P<value>[^;]+);',
        source or '', re.M,
    ))
    for _round in range(min(32, len(assignments) + 1)):
        changed = False
        for assignment in assignments:
            dependencies = [
                name for name in roots
                if re.search(
                    r'\b' + re.escape(name) + r'\b',
                    assignment.group('value'),
                )
            ]
            if not dependencies:
                continue
            root = lhs_root(assignment.group('lhs'))
            if root is None:
                continue
            if root in roots:
                continue
            targets = set().union(*(roots[name][1] for name in dependencies))
            roots[root] = (assignment.start('value'), targets)
            changed = True
        if not changed:
            break

    findings = []
    for root, (bound_at, targets) in roots.items():
        call_patterns = (
            r'\b' + re.escape(root) + r'\s*\(',
            r'\(\s*\*\s*' + re.escape(root) + r'\s*\)\s*\(',
            r'\b' + re.escape(root)
            + r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|'
            r'(?:\s*\[[^]]*\]))+\s*\(',
        )
        if any(
                any(match.start() > bound_at for match in re.finditer(
                    pattern, source or ''))
                for pattern in call_patterns):
            for target in sorted(targets):
                item = (root, target)
                if item not in findings:
                    findings.append(item)
    return tuple(findings)


def _standard_f6_parenthesized_calls(source):
    pattern = '|'.join(sorted(_STANDARD_F6_HELPERS, key=len, reverse=True))
    return tuple(dict.fromkeys(
        match.group('target') for match in re.finditer(
            r'\(\s*(?:\*\s*&?\s*)?'
            r'(?P<target>' + pattern + r')\s*\)\s*\(',
            source or '',
        )
    ))


def _standard_f6_higher_order_uses(source):
    """Return F6 helper values passed to a source-level call."""
    pattern = '|'.join(sorted(_STANDARD_F6_HELPERS, key=len, reverse=True))
    findings = []
    for call in re.finditer(
            r'\b[A-Za-z_]\w*\s*\((?P<arguments>[^;{}]*)\)',
            source or ''):
        for target in re.findall(
                r'\b(' + pattern + r')\b(?!\s*\()',
                call.group('arguments')):
            if target not in findings:
                findings.append(target)
    return tuple(findings)


def _standard_f6_provider_targets(body, scope, providers):
    """Resolve bounded standard-helper values returned by one provider."""
    source = (scope or '') + '\n' + (body or '')
    roots = {}

    def lhs_root(lhs):
        pointer = re.search(r'\(\s*\*\s*([A-Za-z_]\w*)\s*\)', lhs)
        if pointer is not None:
            return pointer.group(1)
        aggregate = re.search(
            r'\b(?:struct|union)\s+[A-Za-z_]\w*\s+'
            r'([A-Za-z_]\w*)\b', lhs
        )
        if aggregate is not None:
            return aggregate.group(1)
        array = re.search(r'\b([A-Za-z_]\w*)\s*\[[^]]*\]', lhs)
        if array is not None:
            return array.group(1)
        lvalue = re.search(
            r'\b([A-Za-z_]\w*)'
            r'(?:(?:\s*(?:\.|->)\s*[A-Za-z_]\w*)|'
            r'(?:\s*\[[^]]*\]))*\s*$', lhs
        )
        if lvalue is not None:
            return lvalue.group(1)
        names = re.findall(r'\b([A-Za-z_]\w*)\b', lhs)
        return names[-1] if names else None

    for target_use in re.finditer(
            r'\b(?P<target>'
            + '|'.join(sorted(_STANDARD_F6_HELPERS, key=len, reverse=True))
            + r')\b(?!\s*\()', source):
        start = source.rfind(';', 0, target_use.start()) + 1
        statement = source[start:target_use.start()]
        equals = statement.rfind('=')
        if equals < 0:
            continue
        root = lhs_root(statement[:equals])
        if root is not None:
            roots.setdefault(root, set()).add(target_use.group('target'))

    assignments = list(re.finditer(
        r'(?P<lhs>(?:^|(?<=[;{}]))[^;{}=]*?)'
        r'(?<![=!<>])=(?!=)\s*(?P<value>[^;]+);',
        source, re.M,
    ))
    for _round in range(min(32, len(assignments) + len(providers) + 1)):
        changed = False
        for assignment in assignments:
            targets = set()
            for name, values in roots.items():
                if re.search(
                        r'\b' + re.escape(name) + r'\b',
                        assignment.group('value')):
                    targets.update(values)
            for provider, values in providers.items():
                if re.search(
                        r'\b' + re.escape(provider) + r'\s*\(',
                        assignment.group('value')):
                    targets.update(values)
            if not targets:
                continue
            root = lhs_root(assignment.group('lhs'))
            if root is None:
                continue
            before = set(roots.get(root, ()))
            roots.setdefault(root, set()).update(targets)
            changed = changed or roots[root] != before
        if not changed:
            break

    returned_targets = []
    for returned in re.findall(r'\breturn\s+([^;]+);', body or ''):
        returned_targets.extend(_standard_f6_value_helpers(returned))
        for name, values in roots.items():
            if re.search(r'\b' + re.escape(name) + r'\b', returned):
                returned_targets.extend(values)
        for provider, values in providers.items():
            if re.search(
                    r'\b' + re.escape(provider) + r'\s*\(', returned):
                returned_targets.extend(values)
    return tuple(dict.fromkeys(returned_targets))


def _fragment_has_forced_edge_surface(
        fragment, params=None, resolved_types=None, *, type_scope=None):
    """Whether an expression fragment contains a relevant signed F6 edge."""
    if params is None or resolved_types is None:
        identifiers = {
            name for name in re.findall(r'\b[A-Za-z_]\w*\b', fragment or '')
            if name not in {
                'sizeof', '_Alignof', '_Generic', '_Bool', 'char', 'short',
                'int', 'long', 'signed', 'unsigned', 'float', 'double',
                'const', 'volatile', 'restrict', 'static', 'NULL',
            }
        }
        params = [('int', name) for name in sorted(identifiers)]
        resolved_types = ['int'] * len(params)
    operand_types = _local_operand_types(
        type_scope if type_scope is not None else fragment,
        params,
        resolved_types,
    )

    declared_bindings = {}
    for (_param_type, name), resolved_type in zip(params, resolved_types):
        if name:
            declared_bindings.setdefault(name, []).append(resolved_type)
    declaration_type = (
        r'(?:(?:const|volatile|restrict|_Atomic)\s+)*'
        r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
        r'|long\s+double|long\s+long|long|short|int|char|float|double'
        r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
        r'|ptrdiff_t|size_t|ssize_t)'
    )
    for declaration in re.finditer(
            r'\b(?P<type>' + declaration_type + r')\s+'
            r'(?P<pointer>\*\s*)?(?P<name>[A-Za-z_]\w*)\b',
            type_scope if type_scope is not None else fragment or ''):
        declared_bindings.setdefault(
            declaration.group('name'), []
        ).append(
            declaration.group('type')
            + (' *' if declaration.group('pointer') else '')
        )

    def declared_operand_type(operand):
        cast_type = _outer_scalar_cast_type(operand)
        if cast_type is not None:
            return cast_type
        name = _direct_operand_name(operand)
        candidates = declared_bindings.get(name, ())
        normalized = {
            re.sub(r'\s+', ' ', candidate.strip())
            for candidate in candidates
        }
        if len(normalized) == 1:
            return next(iter(normalized))
        source = _strip_operand_edges(operand)
        if re.fullmatch(
                r'(?:0[xX][0-9A-Fa-f]+|0[0-7]*|\d+)'
                r'[uU](?:ll|LL|l|L)?', source):
            return 'unsigned long' if re.search(r'[lL]', source) else 'unsigned'
        if _exact_constant_value(source) is not None:
            return 'int'
        if _fragment_is_nonintegral(source):
            return 'double'
        return None

    def promoted_integer_model(type_text):
        if type_text is None:
            return None
        if _type_is_nonintegral(type_text):
            return ('float', 5, None, None, None)
        if not _is_scalar_int(type_text):
            return None
        tokens = {
            token.casefold()
            for token in re.findall(r'[A-Za-z_]\w*', type_text)
        }
        rank = 4 if _is_long_scalar(type_text) else (
            2 if tokens & {
                'short', 'int16_t', 'uint16_t',
                'int_least16_t', 'uint_least16_t',
            } else 1 if tokens & {
                'char', 'int8_t', 'uint8_t',
                'int_least8_t', 'uint_least8_t',
                'int_fast8_t', 'uint_fast8_t', '_bool',
            } else 3
        )
        if rank < 3:
            return ('signed', 3, INT_MIN, INT_MAX, 'int')
        unsigned = _type_is_unsigned_integer(type_text)
        maximum = (
            _ULONG_MAX if rank >= 4 and unsigned
            else LONG_MAX if rank >= 4
            else _UINT_MAX if unsigned
            else INT_MAX
        )
        minimum = 0 if unsigned else (LONG_MIN if rank >= 4 else INT_MIN)
        return (
            'unsigned' if unsigned else 'signed',
            rank,
            minimum,
            maximum,
            'long' if rank >= 4 else 'int',
        )

    def usual_arithmetic_model(left, right):
        if left is None or right is None:
            return None
        if left[0] == 'float' or right[0] == 'float':
            return ('float', max(left[1], right[1]), None, None, None)
        if left[0] == right[0]:
            return left if left[1] >= right[1] else right
        unsigned = left if left[0] == 'unsigned' else right
        signed = right if left[0] == 'unsigned' else left
        if unsigned[1] >= signed[1]:
            return unsigned
        if signed[3] >= unsigned[3]:
            return signed
        maximum = _ULONG_MAX if signed[1] >= 4 else _UINT_MAX
        return ('unsigned', signed[1], 0, maximum, signed[4])

    masked = _mask_irrelevant_signed_divisions(
        fragment or '',
        params,
        resolved_types,
        type_scope=type_scope,
    )
    if re.search(
            r'(?<!/)/(?![/*])=?|%=?|'
            r'\b(?:div|ldiv|lldiv|imaxdiv)\s*\(',
            masked):
        return True
    for operator in re.finditer(r'\*', fragment or ''):
        left = _left_operand_fragment(fragment, operator.start())
        right = _right_operand_fragment(fragment, operator.end())
        if not left or not right:
            continue
        if (_exact_constant_value(left) in {0, 1}
                or _exact_constant_value(right) in {0, 1}):
            continue
        product_model = usual_arithmetic_model(
            promoted_integer_model(declared_operand_type(left)),
            promoted_integer_model(declared_operand_type(right)),
        )
        if product_model is not None and product_model[0] in {
                'unsigned', 'float'}:
            continue
        return True
    for negation in re.finditer(
            r'(?:^|\breturn\s+|[({=,:?;!~+*/%&|^<>])\s*-(?!-)\s*'
            r'(?:\(\s*)*(?P<name>[A-Za-z_]\w*)',
            fragment or ''):
        effective_type = operand_types.get(negation.group('name'), '')
        if (not _type_is_unsigned_integer(effective_type)
                and not _type_is_nonintegral(effective_type)):
            return True
    for absolute in re.finditer(
            r'\b(?:__builtin_)?(?:abs|labs|llabs|imaxabs)\s*\('
            r'\s*(?:\(\s*)*(?P<name>[A-Za-z_]\w*)',
            fragment or ''):
        effective_type = operand_types.get(absolute.group('name'), '')
        if (not _type_is_unsigned_integer(effective_type)
                and not _type_is_nonintegral(effective_type)):
            return True
    return False


def _reachable_division_priorities(code, root_params, root_fn):
    """Analyze target-reachable direct helpers under bounded call contexts."""
    parsed_root = _parse_sig(code, root_fn)
    if (_state_proof_enabled()
            and (INT_MIN, INT_MAX) == (-(1 << 31), (1 << 31) - 1)
            and (LONG_MIN, LONG_MAX) == (-(1 << 63), (1 << 63) - 1)
            and parsed_root is not None and parsed_root[1] == root_params):
        proof = _state_proof_entry()(code, root_fn)
        if proof is not None:
            # A complete call-context proof replaces unrestricted helper
            # obligations, not compiler, sandbox, or testbench outcomes.
            priorities = _DivisionPriorities()
            priorities.state_proof = proof
            return priorities
    defined_names = frozenset(_defined_function_names(code))
    if len(defined_names) > _MAX_DEFINED_FUNCTIONS:
        return _DivisionPriorities(
            (), ('defined-function analysis capacity exceeded',),
            helper_unresolved=1, helper_edge_unresolved=1,
        )
    relevant_functions = _relevant_defined_functions(code, defined_names)
    file_scope_objects = _file_scope_object_text(code, defined_names)
    standard_f6_providers = {}
    for _round in range(min(32, len(defined_names) + 1)):
        changed = False
        for defined_name in defined_names:
            defined_body = _evaluated_function_body(code, defined_name) or ''
            returned_targets = _standard_f6_provider_targets(
                defined_body, file_scope_objects, standard_f6_providers
            )
            if not returned_targets:
                continue
            previous = set(standard_f6_providers.get(defined_name, ()))
            combined = tuple(dict.fromkeys(
                tuple(previous) + tuple(returned_targets)
            ))
            if set(combined) != previous:
                standard_f6_providers[defined_name] = combined
                changed = True
        if not changed:
            break
    root_names = [name for _param_type, name in root_params]
    resolved_root_types = _resolve_division_param_types(
        code, root_params, root_fn
    )
    resolved_root_params = [
        (resolved_type, name)
        for (_param_type, name), resolved_type in zip(
            root_params, resolved_root_types
        )
    ]
    initial_mapping = tuple(name or '' for name in root_names)
    stack = [(root_fn, initial_mapping, (), True, ())]
    seen = set()
    rows = []
    gaps = []
    reachable_expressions = 0
    helper_expressions = 0
    helper_unresolved = 0
    raw_reachable_expressions = 0
    legacy_inputs = []
    additive_legacy_inputs = 0
    additive_expression_risk_cache = {}
    remainder_sink_cache = None
    helper_edge_unresolved = 0
    seen_mapping_bytes = 0

    def add_gap(message, *, helper=False):
        nonlocal helper_unresolved
        if message not in gaps:
            gaps.append(message)
            if helper:
                helper_unresolved += 1

    def add_edge_gap(message):
        nonlocal helper_edge_unresolved
        before = len(gaps)
        add_gap(message)
        if len(gaps) != before:
            helper_edge_unresolved += 1

    root_evaluated_body = _evaluated_function_body(
        code, root_fn, root_params
    ) or ''
    root_boundary_value_surface = bool(
        root_fn in relevant_functions
        or _fragment_has_forced_edge_surface(
            root_evaluated_body,
            root_params,
            resolved_root_types,
            type_scope=root_evaluated_body,
        )
    )

    macro_source, macro_definitions = _macro_definition_records(code)
    ucn_macro_names = tuple(dict.fromkeys(re.findall(
        r'(?m)^[^\S\n]*#[^\S\n]*define[^\S\n]+'
        r'(\\(?:u[0-9A-Fa-f]{4}|U[0-9A-Fa-f]{8}))',
        macro_source,
    )))
    macro_mapping = {
        macro['name']: macro['replacement']
        for macro in macro_definitions
    }
    macro_groups = {}
    for macro in macro_definitions:
        macro_groups.setdefault(macro['name'], []).append(macro)
    undefined_macros = set(re.findall(
        r'(?m)^[^\S\n]*#[^\S\n]*undef[^\S\n]+'
        r'([^\W\d]\w*)\b',
        macro_source,
    ))
    macro_type_params = []
    macro_resolved_types = []

    def discover_macro_uses():
        """Return target-reachable macro names under explicit work caps."""
        if not macro_definitions and not ucn_macro_names:
            return set(), '', '', None
        if (len(macro_groups) > 256
                or len(file_scope_objects)
                > _MAX_REACHABLE_MAPPING_TOTAL_BYTES):
            return (
                set(), '', '',
                'macro dependency analysis capacity exceeded',
            )

        macro_function_names = {root_fn}
        frontier = [root_fn]
        macro_function_bodies = []
        while frontier and len(macro_function_names) <= _MAX_DEFINED_FUNCTIONS:
            current = frontier.pop()
            current_body = _evaluated_function_body(code, current) or ''
            parsed_current = _parse_sig(code, current)
            if parsed_current is not None:
                current_resolved = _resolve_division_param_types(
                    code, parsed_current[1], current
                )
                macro_type_params.extend(parsed_current[1])
                macro_resolved_types.extend(current_resolved)
            parameter_bounds = (
                _evaluated_parameter_bound_expressions(parsed_current[1])
                if parsed_current is not None else ''
            )
            macro_function_bodies.append(_macro_analysis_source(
                parameter_bounds + ('\n' if parameter_bounds else '')
                + current_body
            ))
            for callee in _potential_defined_callees(
                    current_body, defined_names):
                if callee not in macro_function_names:
                    macro_function_names.add(callee)
                    frontier.append(callee)
        dependency_names = set(re.findall(
            r'\b[A-Za-z_]\w*\b', '\n'.join(macro_function_bodies)
        ))
        related_file_scope = []
        related_seen = set()
        for _round in range(32):
            changed = False
            if len(dependency_names) > 512 or len(related_file_scope) > 256:
                return (
                    set(), '', '',
                    'macro dependency analysis capacity exceeded',
                )
            for name in tuple(dependency_names):
                for occurrence in re.finditer(
                        r'\b' + re.escape(name) + r'\b',
                        file_scope_objects):
                    start = max(
                        file_scope_objects.rfind(
                            ';', 0, occurrence.start()
                        ),
                        file_scope_objects.rfind(
                            '}', 0, occurrence.start()
                        ),
                    ) + 1
                    end = file_scope_objects.find(';', occurrence.end())
                    if end < 0:
                        continue
                    statement = file_scope_objects[start:end + 1]
                    if statement in related_seen:
                        continue
                    related_seen.add(statement)
                    related_file_scope.append(statement)
                    before = len(dependency_names)
                    dependency_names.update(re.findall(
                        r'\b[A-Za-z_]\w*\b', statement
                    ))
                    changed = changed or len(dependency_names) != before
            if not changed:
                break
        else:
            return (
                set(), '', '',
                'macro dependency analysis capacity exceeded',
            )

        macro_use_source = '\n'.join(
            macro_function_bodies + related_file_scope
        )
        macro_use_source = re.sub(
            r'(?m)^[^\S\n]*#[^\n]*',
            lambda match: ' ' * len(match.group(0)),
            macro_use_source,
        )
        used = set()
        for _round in range(min(32, len(macro_groups) + 1)):
            projection = macro_use_source + '\n' + '\n'.join(
                definition['replacement']
                for name in used
                for definition in macro_groups.get(name, ())
            )
            additions = {
                name for name in macro_groups
                if name not in used and re.search(
                    r'\b' + re.escape(name) + r'\b', projection
                )
            }
            if not additions:
                return used, projection, macro_use_source, None
            used.update(additions)
        return (
            set(), '', '', 'macro dependency analysis capacity exceeded'
        )

    (used_macro_names, macro_use_projection, macro_use_source,
     macro_capacity_gap) = (
        discover_macro_uses()
    )
    if macro_capacity_gap is not None:
        add_edge_gap(macro_capacity_gap)
    for name in ucn_macro_names:
        if re.search(re.escape(name), macro_use_source):
            add_edge_gap(
                f'UCN macro identifier analysis unsupported: {name}'
            )
    if used_macro_names:
        file_scope_aliases, _file_scope_alias_gaps = (
            _local_defined_function_aliases(
                file_scope_objects,
                defined_names,
                relevant_functions,
                scope=file_scope_objects,
            )
        )
        local_macro_aliases, _local_macro_alias_gaps = (
            _local_defined_function_aliases(
                macro_use_source,
                defined_names,
                defined_names,
                scope=file_scope_objects + '\n' + macro_use_source,
            )
        )
        macro_invocation_aliases = dict(file_scope_aliases)
        for alias, targets in local_macro_aliases.items():
            macro_invocation_aliases[alias] = tuple(dict.fromkeys(
                tuple(macro_invocation_aliases.get(alias, ()))
                + tuple(targets)
            ))
    else:
        file_scope_aliases = {}
        macro_invocation_aliases = {}

    def bounded_substitute(fragment, mapping, limit):
        projected = len(fragment or '')
        for name, replacement in mapping.items():
            occurrences = len(re.findall(
                r'\b' + re.escape(name) + r'\b', fragment or ''
            ))
            projected += occurrences * (
                len(replacement) + 2 - len(name)
            )
            if projected > limit:
                return None
        return _substitute_parameter_expressions(fragment, mapping)

    def expanded_macro_replacement(name):
        replacement = macro_mapping.get(name, '')
        for _round in range(min(16, len(macro_mapping) + 1)):
            changed = False
            for alias, value in macro_mapping.items():
                if alias == name:
                    continue
                updated = re.sub(
                    r'\b' + re.escape(alias) + r'\b',
                    f'({value})',
                    replacement,
                )
                if len(updated) > _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES:
                    return None
                if updated != replacement:
                    replacement = updated
                    changed = True
            if not changed:
                break
        return replacement

    def macro_replacement_has_edge(replacement):
        if re.search(r'##|%:%:', replacement):
            return True
        return _fragment_has_forced_edge_surface(replacement)

    def macro_replacement_emits_boundary(replacement):
        """Whether a value macro can emit signed MIN or minus one."""
        if _division_minimum_key(replacement) is not None:
            return True
        if re.search(r'(?<![A-Za-z_0-9])\-\s*1(?:[lL]{0,2})?\b', replacement):
            return True
        for candidate in (replacement, *re.split(r'[?:,]', replacement)):
            if _exact_constant_value(candidate) in {
                    -1, INT_MIN, LONG_MIN}:
                return True
        return False

    def macro_formal_names(formals):
        if formals is None:
            return ()
        content = formals[1:-1] if formals.startswith('(') else formals
        names = []
        for item in _split_top_level_params(content):
            match = re.fullmatch(r'\s*([^\W\d]\w*)\s*', item)
            if match is not None:
                names.append(match.group(1))
            elif item.strip() not in {'', '...'}:
                return None
        return tuple(names)

    def matching_macro_call_close(source, open_paren):
        depth = 1
        index = open_paren + 1
        while index < len(source) and depth:
            depth += (source[index] == '(') - (source[index] == ')')
            index += 1
        return index - 1 if depth == 0 else None

    def macro_invocation_arguments(name, source):
        """Collect balanced concrete invocation argument text."""
        invocations = []
        for occurrence in re.finditer(
                r'\b' + re.escape(name) + r'\b', source):
            cursor = occurrence.end()
            while cursor < len(source) and source[cursor].isspace():
                cursor += 1
            if cursor >= len(source) or source[cursor] != '(':
                continue
            close = matching_macro_call_close(source, cursor)
            if close is None:
                invocations.append(None)
                continue
            invocations.append(source[cursor + 1:close])
        return invocations

    def returned_function_targets(expression):
        """Resolve one source-defined provider call returning finite targets."""
        source = _strip_operand_edges(expression or '')
        provider_call = re.fullmatch(
            r'(?P<provider>[A-Za-z_]\w*)\s*\([^;{}]*\)', source, re.S
        )
        if (provider_call is None
                or provider_call.group('provider') not in defined_names):
            return None
        provider = provider_call.group('provider')
        provider_body = _evaluated_function_body(code, provider)
        if provider_body is None:
            return None
        provider_aliases, provider_gaps = _local_defined_function_aliases(
            provider_body,
            defined_names,
            relevant_functions,
            scope=file_scope_objects + '\n' + provider_body,
        )
        if provider_gaps:
            return None
        returned = re.findall(r'\breturn\s+([^;]+);', provider_body)
        if not returned:
            return None
        targets = []
        for value in returned:
            resolved = _finite_defined_function_targets(
                value, defined_names, provider_aliases
            )
            if resolved is None:
                return None
            targets.extend(resolved)
        return tuple(dict.fromkeys(targets))

    def macro_use_context_has_edge(name, macro, replacement):
        """Detect an edge created when one reachable macro use is expanded."""
        source = macro_use_source
        formals = macro_formal_names(macro['formals'])
        for occurrence in re.finditer(r'\b' + re.escape(name) + r'\b', source):
            use_start = occurrence.start()
            use_end = occurrence.end()
            expanded = replacement
            cursor = use_end
            while cursor < len(source) and source[cursor].isspace():
                cursor += 1
            if macro['formals'] is not None:
                if cursor >= len(source) or source[cursor] != '(':
                    continue
                close = matching_macro_call_close(source, cursor)
                if close is None or formals is None:
                    return True
                arguments = _split_top_level_params(source[cursor + 1:close])
                if len(arguments) != len(formals):
                    return True
                expanded = bounded_substitute(
                    replacement,
                    dict(zip(formals, arguments)),
                    _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES,
                )
                if expanded is None:
                    return True
                use_end = close + 1

            context_start = max(
                source.rfind(delimiter, 0, use_start)
                for delimiter in ';{}'
            ) + 1
            context_ends = [
                position for position in (
                    source.find(delimiter, use_end)
                    for delimiter in ';{}'
                ) if position >= 0
            ]
            context_end = min(context_ends) if context_ends else len(source)
            context = source[context_start:context_end]
            relative_start = use_start - context_start
            relative_end = use_end - context_start
            projected = (
                context[:relative_start] + f'({expanded})'
                + context[relative_end:]
            )
            neutral = context[:relative_start] + '1' + context[relative_end:]
            signed_dependency = any(
                name and _is_scalar_int(resolved_type)
                and not _type_is_unsigned_integer(resolved_type)
                and re.search(r'\b' + re.escape(name) + r'\b', expanded)
                for (_param_type, name), resolved_type in zip(
                    macro_type_params, macro_resolved_types
                )
            )
            additive_replacement = re.search(
                r'(?:\b[A-Za-z_]\w*|\)|\])\s*[+\-]\s*'
                r'(?:[+\-]?\s*(?:\b[A-Za-z_]\w*|\d|\())',
                expanded,
            ) is not None
            remainder_or_sink = (
                re.search(r'%=?', projected) is not None
                or any(re.search(
                    r'\b' + re.escape(target) + r'\s*\(', projected
                ) for target in relevant_functions)
                or any(
                    re.search(
                        r'\b' + re.escape(target) + r'\s*\(', projected
                    ) is not None
                    and re.search(
                        r'%=?', _evaluated_function_body(code, target) or ''
                    ) is not None
                    for target in defined_names
                )
            )
            if (signed_dependency and additive_replacement
                    and remainder_or_sink):
                return True
            typed_arguments = (
                macro_type_params,
                macro_resolved_types,
            )
            expanded_has_edge = _fragment_has_forced_edge_surface(
                expanded,
                *typed_arguments,
                type_scope=source,
            )
            projected_has_edge = _fragment_has_forced_edge_surface(
                projected,
                *typed_arguments,
                type_scope=source,
            )
            neutral_has_edge = _fragment_has_forced_edge_surface(
                neutral,
                *typed_arguments,
                type_scope=source,
            )
            if (expanded_has_edge or projected_has_edge and (
                    not neutral_has_edge
                    or _division_minimum_key(expanded) is not None)):
                return True
        return False

    processed_macro_names = set()
    for macro in macro_definitions:
        name = macro['name']
        if name in processed_macro_names or name not in used_macro_names:
            continue
        processed_macro_names.add(name)
        definitions = macro_groups[name]
        if len(definitions) != 1 or name in undefined_macros:
            add_edge_gap(
                f'macro definition chronology unresolved: {name}'
            )
        replacement = expanded_macro_replacement(name)
        used_outside_definition = True
        if replacement is None:
            if used_outside_definition:
                add_edge_gap(
                    f'macro expansion capacity exceeded: {name}'
                )
            continue
        if _has_extended_call_identifier(replacement):
            add_edge_gap(
                f'macro extended-identifier dispatch unresolved: {name}'
            )
        relevant_in_replacement = any(
            re.search(r'\b' + re.escape(target) + r'\b', replacement)
            for target in relevant_functions
        )
        finite_targets = _finite_defined_function_targets(
            replacement, defined_names, file_scope_aliases
        )
        if finite_targets:
            relevant_in_replacement = bool(
                set(finite_targets) & set(relevant_functions)
            ) or relevant_in_replacement
        for call_open, char in enumerate(replacement):
            if char != '(':
                continue
            designator = _left_operand_fragment(
                replacement, call_open
            ).strip()
            call_targets = _finite_defined_function_targets(
                designator, defined_names, file_scope_aliases
            )
            if call_targets and set(call_targets) & set(relevant_functions):
                relevant_in_replacement = True
                break
        replacement_has_edge = macro_replacement_has_edge(replacement)
        context_has_edge = macro_use_context_has_edge(
            name, macro, replacement
        )
        boundary_value_taint = bool(
            root_boundary_value_surface
            and macro_replacement_emits_boundary(replacement)
        )
        invocations = macro_invocation_arguments(name, macro_use_projection)
        invocation_unbalanced = any(
            arguments is None for arguments in invocations
        )
        invocations = [
            arguments for arguments in invocations if arguments is not None
        ]
        relevant_in_invocation = any(
            any(re.search(r'\b' + re.escape(target) + r'\b', arguments)
                for target in relevant_functions)
            for arguments in invocations
        )
        formal_names = macro_formal_names(macro['formals'])
        call_designator_indexes = set()
        if formal_names is not None:
            for index, formal in enumerate(formal_names):
                if re.search(
                        r'\b' + re.escape(formal) + r'\b\s*\(',
                        replacement):
                    call_designator_indexes.add(index)
        unresolved_call_designator = False
        resolved_call_designators = 0
        for arguments in invocations:
            split_arguments = _split_top_level_params(arguments)
            for index, argument in enumerate(split_arguments):
                targets = _finite_defined_function_targets(
                    argument, defined_names, macro_invocation_aliases
                )
                if targets is None and index in call_designator_indexes:
                    targets = returned_function_targets(argument)
                    if targets is None:
                        unresolved_call_designator = True
                if index in call_designator_indexes and targets is not None:
                    resolved_call_designators += 1
                if targets and set(targets) & set(relevant_functions):
                    relevant_in_invocation = True
        expected_call_designators = (
            len(invocations) * len(call_designator_indexes)
        )
        all_call_designators_resolved = bool(
            expected_call_designators
            and resolved_call_designators == expected_call_designators
            and not invocation_unbalanced
        )
        invoked_as_call = bool(invocations)
        used_directly = re.search(
            r'\b' + re.escape(name) + r'\b', macro_use_source
        ) is not None
        if used_directly and not re.search(r'##|%:%:', replacement):
            # Concrete, evaluated uses carry the actual parameter/local types.
            # Prefer those expansions over treating every formal as signed int.
            replacement_has_edge = context_has_edge
        if invocation_unbalanced:
            replacement_has_edge = True
        if unresolved_call_designator:
            replacement_has_edge = True
        if invoked_as_call and _standard_f6_value_helpers(replacement):
            replacement_has_edge = True
        binding_gaps = ()
        if invoked_as_call:
            binding_source = (
                replacement
                if macro['formals']
                else f'{replacement}(0);'
            )
            binding_gaps = _file_scope_function_binding_gaps(
                code,
                binding_source,
                file_scope_objects,
                defined_names,
                local_names=(
                    formal_names if all_call_designators_resolved else ()
                ),
            )
        if (((relevant_in_replacement or replacement_has_edge
                or context_has_edge or boundary_value_taint)
                and used_outside_definition)
                or relevant_in_invocation):
            add_edge_gap(
                f'macro-mediated forced-edge surface unresolved: {name}'
            )
        for gap in binding_gaps:
            add_edge_gap(f'macro-mediated dispatch {name}: {gap}')

    while stack:
        (current_fn, mapped_arguments, ancestry, is_root,
         inherited_controls) = stack.pop()
        state_bytes = sum(len(argument) for argument in mapped_arguments)
        if (any(len(argument) > _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES
                for argument in mapped_arguments)
                or seen_mapping_bytes + state_bytes
                > _MAX_REACHABLE_MAPPING_TOTAL_BYTES):
            add_gap('reachable helper mapping capacity exceeded', helper=True)
            break
        state = (current_fn, mapped_arguments, inherited_controls)
        if state in seen:
            continue
        if len(seen) >= _MAX_REACHABLE_DIVISION_STATES:
            add_gap('reachable helper state limit exceeded', helper=True)
            break
        seen.add(state)
        seen_mapping_bytes += state_bytes
        parsed = _parse_sig(code, current_fn)
        raw_body = _function_body(code, current_fn)
        body = _evaluated_function_body(
            code, current_fn, parsed[1] if parsed is not None else None
        )
        if parsed is None or body is None or raw_body is None:
            add_gap(
                f'unresolved reachable helper definition {current_fn}',
                helper=not is_root,
            )
            continue
        if _has_extended_call_identifier(body):
            add_edge_gap(
                f'{current_fn}: extended-identifier dispatch unresolved'
            )
        standard_dispatch_source = file_scope_objects + '\n' + body
        for provider, targets in standard_f6_providers.items():
            provider_call = re.compile(
                r'\b' + re.escape(provider) + r'\s*\([^;{}()]*\)'
            )
            if re.search(
                    r'\b' + re.escape(provider)
                    + r'\s*\([^;{}()]*\)\s*\(', body):
                add_edge_gap(
                    f'{current_fn}: returned standard forced-edge helper '
                    f'{provider} -> {"/".join(targets)} unresolved'
                )
            standard_dispatch_source = provider_call.sub(
                next(iter(targets)), standard_dispatch_source
            )
        for target in _standard_f6_parenthesized_calls(body):
            add_edge_gap(
                f'{current_fn}: parenthesized standard forced-edge helper '
                f'{target} unresolved'
            )
        for target in _standard_f6_higher_order_uses(body):
            add_edge_gap(
                f'{current_fn}: higher-order standard forced-edge helper '
                f'{target} unresolved'
            )
        for alias, target in _standard_f6_indirect_dispatches(
                standard_dispatch_source):
            add_edge_gap(
                f'{current_fn}: indirect standard forced-edge helper '
                f'{alias} -> {target} unresolved'
            )
        _return_type, current_params = parsed
        expression_count = _local_division_expression_count(
            code, current_fn, current_params
        )
        raw_reachable_expressions += len(re.findall(
            r'(?<!/)/(?![/*])=?|%=?|'
            r'\b(?:div|ldiv|lldiv|imaxdiv)\s*\(',
            raw_body,
        ))
        if (not is_root and expression_count
                and len(mapped_arguments) == len(current_params)):
            contextual_mapping = {
                name: mapped_arguments[index]
                for index, (_param_type, name) in enumerate(current_params)
                if name
            }
            contextual_body = bounded_substitute(
                body, contextual_mapping,
                _MAX_REACHABLE_MAPPING_TOTAL_BYTES,
            )
            if contextual_body is None:
                add_gap(
                    f'{current_fn}: contextual helper mapping capacity '
                    'exceeded', helper=True,
                )
                contextual_body = body
            expression_count = _division_expression_count_in_body(
                contextual_body,
                resolved_root_params,
                resolved_root_types,
            )
        reachable_expressions += expression_count
        if not is_root:
            helper_expressions += expression_count
        local = (
            _local_division_priority_pairs(code, current_params, current_fn)
            if expression_count else _DivisionPriorities()
        )
        for gap in getattr(local, 'unresolved', ()):
            add_gap(
                f'{current_fn}: {gap}', helper=not is_root
            )
        if is_root:
            for role in local:
                if role not in rows:
                    rows.append(role)
        else:
            if len(mapped_arguments) != len(current_params):
                add_gap(
                    f'{current_fn}: helper argument arity could not be mapped',
                    helper=True,
                )
            else:
                before = len(rows)
                for role in local:
                    mapped, error = _map_reachable_division_role(
                        role, current_params, mapped_arguments,
                        resolved_root_params
                    )
                    if error is not None:
                        add_gap(f'{current_fn}: {error}', helper=True)
                    for mapped_role in mapped:
                        if mapped_role not in rows:
                            rows.append(mapped_role)
                if expression_count and len(rows) == before:
                    add_gap(
                        f'{current_fn}: reachable division has no mapped '
                        'target-input witness',
                        helper=True,
                    )

        edge_profiles, has_edge_surface, edge_gaps = _local_edge_profiles(
            code, current_fn, current_params
        )
        edge_mapping_failed = False
        root_scalar = bool(
            resolved_root_params
            and all(_is_scalar_int(param_type)
                    for param_type, _name in resolved_root_params)
        )
        if len(mapped_arguments) != len(current_params) or not root_scalar:
            edge_mapping_failed = bool(has_edge_surface)
        else:
            for assignments, key, helper_scope_indexes in edge_profiles:
                values = [1] * len(root_params)
                root_assignments = dict(inherited_controls)
                for root_index, caller_input in root_assignments.items():
                    values[root_index] = caller_input
                helper_scope_values = {}
                profile_failed = False
                for param_index, desired in assignments:
                    witness = _root_operand_witness(
                        mapped_arguments[param_index], desired,
                        resolved_root_params,
                        ('int', 'div') if key[0] == 'int'
                        else ('long', 'div'),
                    )
                    if witness is None:
                        profile_failed = True
                        break
                    root_index, explicit_input = witness
                    if root_index is None:
                        continue
                    caller_input = (
                        desired if explicit_input is None else explicit_input
                    )
                    previous = root_assignments.get(root_index)
                    if previous is not None and previous != caller_input:
                        profile_failed = True
                        break
                    root_assignments[root_index] = caller_input
                    values[root_index] = caller_input
                    if param_index in helper_scope_indexes:
                        helper_scope_values[root_index] = caller_input
                if profile_failed:
                    edge_mapping_failed = True
                    continue
                # Reachable-helper amplification is deliberately bounded to
                # moderate *target* inputs. Direct target arithmetic remains
                # exact across the full scalar range, but mapping ``h(x - 1)``
                # into a small-factor ``x * 3`` edge must not manufacture a
                # near-INT_MAX caller probe. Inspect the inverse-mapped caller
                # values so a large helper operand derived from a moderate
                # target input remains covered.
                if not is_root and helper_scope_values:
                    cap = _SQRT_LONG_MAX if key[0] == 'long' else _SQRT_MAX
                    if any(abs(value) > cap
                           for value in helper_scope_values.values()):
                        continue
                unassigned = [
                    index for index, (param_type, _name) in enumerate(
                        resolved_root_params
                    ) if index not in root_assignments
                    and _is_scalar_int(param_type)
                ]
                variants = [tuple(values)]
                if unassigned:
                    all_zero = list(values)
                    for index in unassigned:
                        all_zero[index] = 0
                    variants.append(tuple(all_zero))
                    for index in unassigned:
                        one_zero = list(values)
                        one_zero[index] = 0
                        variants.append(tuple(one_zero))
                # For small selector sets, cover every Boolean path.  Lead
                # with neutral/all-zero/single-flip rows so downstream bounded
                # batteries retain both conditional arms even if truncated.
                if len(unassigned) <= 6:
                    for bits in itertools.product((0, 1), repeat=len(unassigned)):
                        candidate = list(values)
                        for index, bit in zip(unassigned, bits):
                            candidate[index] = bit
                        variants.append(tuple(candidate))
                for variant in variants:
                    item = (variant, key)
                    if item not in legacy_inputs:
                        if (_is_additive_profile_key(key)
                                and additive_legacy_inputs
                                >= _MAX_ADDITIVE_LEGACY_INPUTS):
                            edge_mapping_failed = True
                            add_edge_gap(
                                f'{current_fn}: pre-remainder additive '
                                'profile capacity exceeded'
                            )
                            break
                        legacy_inputs.append(item)
                        if _is_additive_profile_key(key):
                            additive_legacy_inputs += 1
            if has_edge_surface and not edge_profiles:
                edge_mapping_failed = True
        for gap in edge_gaps:
            add_edge_gap(gap)
        if has_edge_surface and edge_mapping_failed:
            add_edge_gap(
                f'{current_fn}: reachable amplification has no exact '
                'target-input witness'
            )

        parameter_mapping = {
            name: mapped_arguments[index]
            for index, (_param_type, name) in enumerate(current_params)
            if name and index < len(mapped_arguments)
        }
        parameter_mapping.update({
            name: str(value)
            for name, value in _immutable_local_integer_constants(body).items()
            if name not in parameter_mapping
        })
        binding_scope = file_scope_objects + '\n' + body
        aliases, alias_gaps = _local_defined_function_aliases(
            body, defined_names, relevant_functions, scope=binding_scope
        )
        for gap in _file_scope_function_binding_gaps(
                code, body, file_scope_objects, defined_names,
                local_names=(name for _param_type, name in current_params)):
            add_edge_gap(f'{current_fn}: {gap}')
        for index, (_param_type, param_name) in enumerate(current_params):
            if (not param_name or index >= len(mapped_arguments)
                    or re.search(
                        r'\b' + re.escape(param_name) + r'\s*\(', body
                    ) is None):
                continue
            mapped_source = _strip_operand_edges(mapped_arguments[index])
            mapped_targets = _finite_defined_function_targets(
                mapped_source, defined_names
            )
            if mapped_targets:
                aliases[param_name] = mapped_targets
            elif mapped_targets is None and any(
                    re.search(r'\b' + re.escape(name) + r'\b', mapped_source)
                    for name in relevant_functions):
                add_edge_gap(
                    f'{current_fn}: unresolved mapped function-pointer '
                    f'dispatch {param_name}'
                )
        for gap in alias_gaps:
            add_edge_gap(f'{current_fn}: {gap}')
        for param_index, (param_type, param_name) in enumerate(current_params):
            if (param_name and '(*' in re.sub(r'\s+', '', param_type or '')
                    and re.search(
                        r'\b' + re.escape(param_name) + r'\s*\(', body
                    ) and param_name not in aliases
                    and current_fn in relevant_functions):
                add_edge_gap(
                    f'{current_fn}: unresolved function-pointer parameter '
                    f'dispatch {param_name}'
                )
        for composite_targets in _composite_call_target_sets(
                body, defined_names):
            relevant_targets = sorted(
                composite_targets & relevant_functions
            )
            if relevant_targets:
                add_edge_gap(
                    f'{current_fn}: composite helper dispatch unresolved: '
                    + ', '.join(relevant_targets)
                )
        calls = _direct_defined_calls(body, defined_names, aliases)

        def call_arguments(open_paren):
            depth = 1
            cursor = open_paren + 1
            while cursor < len(body) and depth:
                depth += (body[cursor] == '(') - (body[cursor] == ')')
                cursor += 1
            if depth:
                return None
            return [
                argument.strip()
                for argument in _split_top_level_params(
                    body[open_paren + 1:cursor - 1]
                )
            ]

        # Resolve bounded array/member dispatches from their aggregate/object
        # initializer or assignment.  Each finite candidate is analyzed under
        # the actual call arguments; missing syntax remains fail-closed below.
        aggregate_calls = list(re.finditer(
            r'(?P<designator>\(?\s*(?P<base>[A-Za-z_]\w*)'
            r'(?:(?:\s*(?:->|\.)\s*[A-Za-z_]\w*)'
            r'|(?:\s*\[[^]]+\]))+\s*\)?)\s*\(',
            body,
        ))
        for dispatch in aggregate_calls:
            base = dispatch.group('base')
            candidates = list(aliases.get(base, ()))
            for statement in re.finditer(r'[^;]+;', binding_scope):
                source_statement = statement.group(0)
                if re.search(
                        r'\b' + re.escape(base) + r'\b', source_statement
                ) is None:
                    continue
                assignment_match = re.search(
                    r'(?<![=!<>])=(?!=)(?P<rhs>.*);', source_statement,
                    re.S,
                )
                if assignment_match is None:
                    continue
                assignment = assignment_match.group('rhs')
                if not candidates:
                    candidates.extend(
                        name for name in re.findall(
                            r'\b([A-Za-z_]\w*)\b', assignment
                        ) if name in defined_names
                    )
            arguments = call_arguments(dispatch.end() - 1)
            relevant_candidates = tuple(dict.fromkeys(
                name for name in candidates if name in relevant_functions
            ))
            if arguments is None:
                if candidates or current_fn in relevant_functions:
                    add_edge_gap(
                        f'{current_fn}: unresolved member/array '
                        'function-pointer dispatch'
                    )
                continue
            if not candidates:
                if current_fn in relevant_functions:
                    add_edge_gap(
                        f'{current_fn}: unresolved member/array '
                        'function-pointer dispatch'
                    )
                continue
            if not relevant_candidates:
                continue
            for candidate in tuple(dict.fromkeys(candidates)):
                item = (dispatch.start(), candidate, arguments)
                if item not in calls:
                    calls.append(item)

        # A bounded source-defined provider returning one known function
        # pointer is equivalent to calling that function at the outer site.
        for dispatch in re.finditer(
                r'\b(?P<provider>[A-Za-z_]\w*)\s*\([^()]*\)\s*\(', body):
            provider = dispatch.group('provider')
            provider_body = (
                _evaluated_function_body(code, provider)
                if provider in defined_names else None
            )
            if provider_body is None:
                continue
            provider_aliases, provider_gaps = _local_defined_function_aliases(
                provider_body, defined_names, relevant_functions,
                scope=file_scope_objects + '\n' + provider_body,
            )
            for gap in _file_scope_function_binding_gaps(
                    code, provider_body, file_scope_objects, defined_names,
                    returned_binding_is_dispatch=True,
                    local_names=(
                        name for _param_type, name in (
                            _parse_sig(code, provider)[1]
                            if _parse_sig(code, provider) is not None else ()
                        )
                    )):
                add_edge_gap(f'{provider}: {gap}')
            for gap in provider_gaps:
                add_edge_gap(f'{provider}: {gap}')
            returned = re.findall(r'\breturn\s+([^;]+);', provider_body)
            candidate_values = []
            unresolved_return = False
            for expression in returned:
                resolved = _finite_defined_function_targets(
                    _strip_operand_edges(expression), defined_names,
                    provider_aliases,
                )
                if resolved is None:
                    if any(
                            re.search(
                                r'\b' + re.escape(name) + r'\b', expression
                            ) for name in relevant_functions):
                        unresolved_return = True
                    continue
                candidate_values.extend(resolved)
            all_candidates = tuple(dict.fromkeys(candidate_values))
            candidates = tuple(
                name for name in all_candidates if name in relevant_functions
            )
            arguments = call_arguments(dispatch.end() - 1)
            if unresolved_return:
                add_edge_gap(
                    f'{current_fn}: returned function-pointer target '
                    'unresolved'
                )
            if candidates and arguments is None:
                add_edge_gap(
                    f'{current_fn}: returned function-pointer dispatch '
                    'arguments unresolved'
                )
                continue
            for candidate in all_candidates if candidates else ():
                item = (dispatch.start(), candidate, arguments)
                if item not in calls:
                    calls.append(item)

        def map_call_arguments(arguments):
            mapped_values = []
            current_parameter_names = {
                name for _param_type, name in current_params if name
            }
            immutable_local_names = set(
                _immutable_local_integer_constants(body)
            )
            root_parameter_names = {
                name for _param_type, name in resolved_root_params if name
            }
            for argument in arguments:
                for identifier in re.findall(
                        r'\b[A-Za-z_]\w*\b', argument):
                    if identifier not in root_parameter_names:
                        continue
                    if identifier in immutable_local_names:
                        continue
                    if (identifier not in current_parameter_names
                            or _local_object_declaration(body, identifier)):
                        # A local/global that merely shares a root-parameter
                        # spelling has no root-input provenance.  Treating it
                        # as that root silently manufactures a false witness.
                        return None
                mapped = bounded_substitute(
                    argument, parameter_mapping,
                    _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES,
                )
                if mapped is None:
                    return None
                mapped_values.append(mapped)
            return tuple(mapped_values)

        def call_argument_dependency_mutated(arguments, offset):
            prefix = body[:offset]
            if any(
                    re.search(r'\b' + re.escape(name) + r'\b', prefix)
                    for name in macro_mapping):
                # Raw reachable bodies retain macro uses.  A prior function-
                # or object-like expansion can mutate any argument dependency
                # without exposing an assignment token here.
                return True
            for _param_type, name in current_params:
                if not name or not any(
                        re.search(r'\b' + re.escape(name) + r'\b', argument)
                        for argument in arguments):
                    continue
                escaped = re.escape(name)
                if (re.search(
                        r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                        r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))', prefix)
                        or re.search(
                            r'(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                            prefix)):
                    return True
            return False

        def mapped_call_control_values(offset):
            """Map simple active helper-call controls to root exact inputs."""
            conditions = []
            unsupported = False
            statement_start = max(
                body.rfind(delimiter, 0, offset)
                for delimiter in ';{}'
            )
            statement = body[statement_start + 1:offset]

            question = statement.rfind('?')
            colon = statement.rfind(':')
            if question >= 0:
                if colon > question:
                    unsupported = True
                else:
                    conditions.append(statement[:question])
            logical = max(statement.rfind('&&'), statement.rfind('||'))
            if logical >= 0:
                if statement[logical:logical + 2] == '||':
                    unsupported = True
                else:
                    conditions.append(statement[:logical])
            inline_ifs = list(re.finditer(
                r'\bif\s*\((?P<condition>\([^()]*\)|[^()]*)\)',
                statement,
            ))
            if inline_ifs:
                conditions.append(inline_ifs[-1].group('condition'))
            inline_while = re.search(
                r'\bwhile\s*\((?P<condition>[^()]*)\)\s*'
                r'(?:return\s*)?$',
                body[:offset],
            )
            if inline_while is not None:
                conditions.append(inline_while.group('condition'))
            inline_for = re.search(
                r'\bfor\s*\((?P<init>[^;]*);(?P<condition>[^;]*);'
                r'(?P<increment>[^()]*)\)\s*(?:return\s*)?$',
                body[:offset],
            )
            if inline_for is not None:
                if (inline_for.group('init').strip()
                        or inline_for.group('increment').strip()):
                    unsupported = True
                elif inline_for.group('condition').strip():
                    conditions.append(inline_for.group('condition'))
                else:
                    unsupported = True
            if re.search(r'\b(?:switch|case)\b', statement):
                unsupported = True

            brace_stack = []
            for index, char in enumerate(body[:offset]):
                if char == '{':
                    brace_stack.append(index)
                elif char == '}' and brace_stack:
                    brace_stack.pop()
            for open_brace in brace_stack:
                header_start = max(
                    body.rfind(delimiter, 0, open_brace)
                    for delimiter in '{}'
                )
                header = body[header_start + 1:open_brace]
                active_if = re.search(
                    r'\bif\s*\((?P<condition>.*)\)\s*$',
                    header,
                    re.S,
                )
                if active_if is not None:
                    conditions.append(active_if.group('condition'))
                elif re.fullmatch(r'\s*else\s*', header, re.S):
                    # Reaching an ``else`` helper call depends on the inverse
                    # of its paired condition.  Keep this fail-closed until the
                    # bounded mapper can prove that inverse exactly.
                    unsupported = True
                elif re.search(r'\b(?:while|for|switch)\s*\(', header):
                    unsupported = True

            # A prior conditional exit at the same lexical depth dominates a
            # later helper call (for example ``if (g != 7) return 0; h(a)``).
            # Neutral selector probes may all take the exit, so an unmodeled
            # guard must not let the helper edge clear silently.
            prefix = body[:offset]
            exit_guard = re.compile(
                r'\bif\s*\((?P<condition>[^;{}]*)\)\s*'
                r'(?:\{\s*)?'
                r'(?P<action>return\b[^;]*|goto\s+[A-Za-z_]\w*|break|'
                r'continue|(?:_Exit|exit|abort)\s*\([^;]*\))\s*;\s*\}?',
                re.S,
            )

            def neutral_probe_values_traversing_guard(guard):
                """Return Boolean root probes proven to pass one range guard."""
                if not is_root:
                    # Descendant mappings are source strings without binding
                    # identities; a same-named local/global is not proof of a
                    # direct root parameter.
                    return frozenset()
                before_guard = prefix[:guard.start()]
                if before_guard.count('{') != before_guard.count('}'):
                    # A nested block may shadow the root parameter name.
                    return frozenset()
                if any(
                        re.search(r'\b' + re.escape(name) + r'\b', prefix)
                        for name in macro_mapping):
                    # Raw bodies retain macro invocations.  Without expanding
                    # every prior invocation, parameter mutation/alias escape
                    # cannot be excluded in root-input coordinates.
                    return frozenset()
                if not re.match(
                        r'^(?:return\b|(?:_Exit|exit|abort)\s*\()',
                        guard.group('action').strip()):
                    return frozenset()
                parameter_indexes = {
                    name: index
                    for index, (_param_type, name) in enumerate(current_params)
                    if name
                }
                root_parameter_names = {
                    name for _param_type, name in resolved_root_params if name
                }
                resolved_guard_types = _resolve_division_param_types(
                    code, current_params, current_fn
                )
                reverse = {
                    '<': '>', '<=': '>=', '>': '<', '>=': '<=',
                    '==': '==', '!=': '!=',
                }
                comparisons = []
                for arm in guard.group('condition').split('||'):
                    comparison = re.fullmatch(
                        r'\s*(?P<left>[A-Za-z_]\w*|[+\-]?(?:0|'
                        r'[1-9]\d*))\s*'
                        r'(?P<op>==|!=|<=|>=|<|>)\s*'
                        r'(?P<right>[A-Za-z_]\w*|[+\-]?(?:0|'
                        r'[1-9]\d*))\s*',
                        _strip_operand_edges(arm),
                    )
                    if comparison is None:
                        return frozenset()
                    left = comparison.group('left')
                    right = comparison.group('right')
                    operator = comparison.group('op')
                    if left in parameter_indexes:
                        parameter_name = left
                        parameter_index = parameter_indexes[left]
                        literal = right
                    elif right in parameter_indexes:
                        parameter_name = right
                        parameter_index = parameter_indexes[right]
                        literal = left
                        operator = reverse[operator]
                    else:
                        return frozenset()
                    guard_type = resolved_guard_types[parameter_index]
                    type_tokens = set(re.findall(
                        r'[A-Za-z_]\w*', guard_type or ''
                    ))
                    if (not _is_scalar_int(guard_type)
                            or _type_is_unsigned_integer(guard_type)
                            or '_Bool' in type_tokens
                            or ('char' in type_tokens
                                and 'signed' not in type_tokens)):
                        return frozenset()
                    if parameter_index >= len(mapped_arguments):
                        return frozenset()
                    mapped_name = _direct_operand_name(
                        mapped_arguments[parameter_index]
                    )
                    if mapped_name not in root_parameter_names:
                        # Boolean neutral values are emitted in root-input
                        # coordinates.  A transformed helper selector (for
                        # example ``x + 100``) needs an inverse witness.
                        return frozenset()
                    escaped_name = re.escape(parameter_name)
                    if (re.search(
                            r'(?:\+\+|--)\s*\b' + escaped_name + r'\b'
                            r'|\b' + escaped_name + r'\b\s*(?:\+\+|--|'
                            r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))', prefix)
                            or re.search(
                                r'(?<!&)&(?!&)\s*(?:\(\s*)?'
                                + escaped_name + r'\b', prefix)):
                        # Neutral values are root inputs, not post-mutation
                        # values at the guard.  Alias escape is equivalent.
                        return frozenset()
                    threshold = _exact_constant_value(literal)
                    if (threshold is None
                            or not -(2 ** 63 - 1) <= threshold <= 2 ** 63 - 1):
                        return frozenset()
                    comparisons.append((operator, threshold))

                def taken(value):
                    return any({
                        '==': value == threshold,
                        '!=': value != threshold,
                        '<': value < threshold,
                        '<=': value <= threshold,
                        '>': value > threshold,
                        '>=': value >= threshold,
                    }[operator] for operator, threshold in comparisons)

                # The helper battery always includes all-zero and all-one
                # variants for inputs not fixed by the edge witness.  If an
                # edge fixes a guard input instead, the guard either exits
                # safely or the exact witness reaches the helper.
                return frozenset(
                    value for value in (0, 1) if not taken(value)
                )

            guards = tuple(exit_guard.finditer(prefix))
            joint_neutral_values = {0, 1}
            for guard in guards:
                joint_neutral_values.intersection_update(
                    neutral_probe_values_traversing_guard(guard)
                )
            if guards and not joint_neutral_values:
                # Even a guard in an outer/sibling compound can terminate the
                # whole function before this source-level call.  A depth-only
                # proof incorrectly clears calls wrapped in a later block.
                unsupported = True
            if re.search(
                    r'\b(?:while\s*\([^{}]*\)|for\s*\([^{}]*\))\s*'
                    r'(?:\{\s*)?'
                    r'(?:return\b[^;]*|goto\s+[A-Za-z_]\w*|break|continue)'
                    r'\s*;',
                    prefix,
                    re.S):
                unsupported = True
            if re.search(r'\bgoto\s+[A-Za-z_]\w*\s*;', body):
                unsupported = True

            parameter_indexes = {
                name: index
                for index, (_param_type, name) in enumerate(current_params)
                if name
            }
            constants = set(_immutable_local_integer_constants(body))
            allowed = constants | {
                'return', 'if', 'else', 'true', 'false', 'NULL',
                'INT_MIN', 'LONG_MIN', 'LLONG_MIN', 'INT32_MIN',
                'INT64_MIN', 'INT_LEAST32_MIN', 'INT_LEAST64_MIN',
            }
            local_controls = {}
            for condition in dict.fromkeys(conditions):
                condition = re.sub(r'^\s*return\b', '', condition)
                condition = _strip_operand_edges(condition)
                if '||' in condition:
                    unsupported = True
                    continue
                identifiers = set(re.findall(
                    r'\b[A-Za-z_]\w*\b', condition
                ))
                if identifiers - set(parameter_indexes) - allowed:
                    unsupported = True
                    continue
                modeled = set()
                for index, trigger, _position in _comparison_controls(
                        condition, parameter_indexes):
                    previous = local_controls.get(index)
                    if previous is not None and previous != trigger:
                        unsupported = True
                        continue
                    local_controls[index] = trigger
                    modeled.add(index)
                direct = re.fullmatch(
                    r'\s*(!?)\s*([A-Za-z_]\w*)\s*', condition
                )
                if (direct is not None
                        and direct.group(2) in parameter_indexes):
                    index = parameter_indexes[direct.group(2)]
                    local_controls[index] = 0 if direct.group(1) else 1
                    modeled.add(index)
                mentioned = {
                    parameter_indexes[name]
                    for name in parameter_indexes
                    if re.search(
                        r'\b' + re.escape(name) + r'\b', condition
                    )
                }
                if mentioned - modeled:
                    unsupported = True

            if call_argument_dependency_mutated(
                    tuple(conditions), offset):
                # A mapped branch value is expressed at this call boundary;
                # mutating its dependency earlier invalidates the root input.
                unsupported = True

            root_controls = dict(inherited_controls)
            resolved_current = _resolve_division_param_types(
                code, current_params, current_fn
            )
            for param_index, value in local_controls.items():
                width = (
                    'long' if _is_long_scalar(resolved_current[param_index])
                    else 'int'
                )
                witness = _root_operand_witness(
                    mapped_arguments[param_index],
                    value,
                    resolved_root_params,
                    (width, 'div'),
                )
                if witness is None:
                    unsupported = True
                    continue
                root_index, explicit = witness
                if root_index is None:
                    continue
                caller_value = value if explicit is None else explicit
                previous = root_controls.get(root_index)
                if previous is not None and previous != caller_value:
                    unsupported = True
                    continue
                root_controls[root_index] = caller_value
            return tuple(sorted(root_controls.items())), unsupported

        def contextual_callee_surface(callee, arguments):
            """Whether this exact call context can still reach local F6 work."""
            callee_sig = _parse_sig(code, callee)
            mapped = map_call_arguments(arguments)
            if callee_sig is None or mapped is None:
                return callee in relevant_functions
            _callee_return, callee_params = callee_sig
            if len(callee_params) != len(mapped):
                return callee in relevant_functions
            callee_body = _evaluated_function_body(code, callee, callee_params)
            if callee_body is None:
                return callee in relevant_functions
            callee_mapping = {
                name: mapped[index]
                for index, (_param_type, name) in enumerate(callee_params)
                if name
            }
            contextual = bounded_substitute(
                callee_body, callee_mapping,
                _MAX_REACHABLE_MAPPING_TOTAL_BYTES,
            )
            if contextual is None:
                return True
            if _division_expression_count_in_body(
                    contextual, resolved_root_params, resolved_root_types):
                return True
            profiles, has_surface, profile_gaps = _local_edge_profiles(
                code, callee, callee_params
            )
            if profile_gaps:
                return True
            if not has_surface:
                return False
            if not profiles:
                return True
            for assignments, key, _helper_scope_indexes in profiles:
                mapped_profile = True
                for param_index, desired in assignments:
                    if param_index >= len(mapped) or _root_operand_witness(
                            mapped[param_index], desired,
                            resolved_root_params,
                            ('int', 'div') if key[0] == 'int'
                            else ('long', 'div'),
                    ) is None:
                        mapped_profile = False
                        break
                if mapped_profile:
                    return True
            return False

        scalar_alias_declaration = re.compile(
            r'(?:^|(?<=[;{}]))\s*'
            r'(?P<type>(?:(?:const|volatile|restrict|static)\s+)*'
            r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
            r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
            r'|long\s+long|long|short|int|char|_Bool'
            r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
            r'|ptrdiff_t|size_t|ssize_t|[A-Za-z_]\w*))\s+'
            r'(?P<name>[A-Za-z_]\w*)\s*=(?!=)\s*'
            r'(?P<value>[^;{}]+);'
        )

        def alias_cast_type(type_text):
            """Return a valid type-name by removing object storage classes."""
            return re.sub(
                r'\b(?:auto|extern|register|static|_Thread_local)\b',
                ' ', type_text or '',
            ).strip()

        def expand_local_value_aliases(owner, owner_body, expression, offset):
            """Expand bounded immutable initializer/assignment aliases."""
            candidates = {}
            counts = {}
            prefix = owner_body[:offset]
            declarations = tuple(scalar_alias_declaration.finditer(prefix))
            for declaration in declarations:
                name = declaration.group('name')
                counts[name] = counts.get(name, 0) + 1
                declared = _resolve_division_param_types(
                    code, [(declaration.group('type'), name)], owner
                )[0]
                if (not _is_scalar_int(declared)
                        or 'volatile' in (declared or '')):
                    continue
                cast_type = alias_cast_type(declared)
                if not cast_type:
                    continue
                escaped = re.escape(name)
                if re.search(
                        r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                        r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                        r'|(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                        owner_body[declaration.end():offset]):
                    continue
                candidates[name] = (
                    f'(({cast_type})('
                    + declaration.group('value').strip() + '))'
                )
            declaration_counts = {}
            declared_types = {}
            declaration_statement = re.compile(
                r'(?:^|(?<=[;{}]))\s*'
                r'(?P<type>(?:(?:const|volatile|restrict|static)\s+)*'
                r'(?:unsigned(?:\s+(?:long\s+long|long|int|short|char))?'
                r'|signed(?:\s+(?:long\s+long|long|int|short|char))?'
                r'|long\s+long|long|short|int|char|_Bool'
                r'|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t'
                r'|ptrdiff_t|size_t|ssize_t'
                r'|struct\s+[A-Za-z_]\w*|[A-Za-z_]\w*))\s+'
                r'(?P<declarators>[^;{}]+);'
            )
            for statement in declaration_statement.finditer(prefix):
                for declarator in _split_top_level_params(
                        statement.group('declarators')):
                    local = re.match(
                        r'\s*(?P<pointers>(?:\*\s*)*)'
                        r'(?P<name>[A-Za-z_]\w*)',
                        declarator,
                    )
                    if local is not None:
                        name = local.group('name')
                        declaration_counts[name] = (
                            declaration_counts.get(name, 0) + 1
                        )
                        raw_type = (
                            statement.group('type') + ' '
                            + local.group('pointers')
                        ).strip()
                        declared_types[name] = _resolve_division_param_types(
                            code, [(raw_type, name)], owner
                        )[0]

            assignment_pattern = re.compile(
                r'(?<![=!<>])(?P<lhs>\b[A-Za-z_]\w*'
                r'(?:(?:\s*\[[^]]+\])|(?:\s*(?:\.|->)\s*'
                r'[A-Za-z_]\w*))*)\s*=(?!=)\s*'
                r'(?P<value>[^;{}]+);'
            )
            assignments = []
            declaration_spans = tuple(
                (item.start(), item.end()) for item in declarations
            )
            for assignment in assignment_pattern.finditer(prefix):
                if any(start <= assignment.start() < end
                       for start, end in declaration_spans):
                    continue
                assignments.append(assignment)
            if len(assignments) > 64:
                return None

            direct_assignments = {}
            projection_assignments = {}
            for assignment in assignments:
                lhs = re.sub(r'\s+', '', assignment.group('lhs'))
                target = (
                    direct_assignments
                    if re.fullmatch(r'[A-Za-z_]\w*', lhs)
                    else projection_assignments
                )
                target.setdefault(lhs, []).append(assignment)
            for name, matches in direct_assignments.items():
                if len(matches) != 1:
                    continue
                assignment = matches[0]
                escaped = re.escape(name)
                if re.search(
                        r'(?:\+\+|--)\s*\b' + escaped + r'\b'
                        r'|\b' + escaped + r'\b\s*(?:\+\+|--|'
                        r'(?:[+\-*/%&|^]|<<|>>)?=(?!=))'
                        r'|(?<!&)&(?!&)\s*(?:\(\s*)?' + escaped + r'\b',
                        owner_body[assignment.end():offset]):
                    continue
                declared = declared_types.get(name)
                if (not _is_scalar_int(declared)
                        or 'volatile' in (declared or '')):
                    continue
                cast_type = alias_cast_type(declared)
                if not cast_type:
                    continue
                candidates[name] = (
                    f'(({cast_type})('
                    + assignment.group('value').strip() + '))'
                )
                counts[name] = counts.get(name, 0) + 1
            bindings = {
                name: value for name, value in candidates.items()
                if counts.get(name) == 1
                and declaration_counts.get(name, 1) == 1
            }
            expanded = expression or ''
            referenced = set(re.findall(r'\b[A-Za-z_]\w*\b', expanded))
            if any(declaration_counts.get(name, 0) > 1
                   or counts.get(name, 0) > 1 for name in referenced):
                return None
            rounds = min(
                8, len(bindings) + len(projection_assignments) + 1
            )
            converged = False
            for _round in range(rounds):
                normalized = re.sub(r'\s+', '', _strip_operand_edges(expanded))
                if normalized in projection_assignments:
                    matches = projection_assignments[normalized]
                    if len(matches) != 1:
                        return None
                    expanded = matches[0].group('value').strip()
                updated = _substitute_parameter_expressions(
                    expanded, bindings
                )
                if len(updated) > _MAX_REACHABLE_MAPPING_EXPRESSION_BYTES:
                    return None
                if updated == expanded:
                    converged = True
                    break
                expanded = updated
            if not converged:
                return None
            return expanded

        def expression_parameter_indexes(
                owner, owner_sig, owner_body, expression, offset):
            expanded = expand_local_value_aliases(
                owner, owner_body, expression, offset
            )
            if expanded is None:
                return {
                    index for index, (_param_type, name)
                    in enumerate(owner_sig[1]) if name
                }
            indexes = {
                name: index for index, (_param_type, name)
                in enumerate(owner_sig[1]) if name
            }
            dependencies = {
                index for name, index in indexes.items()
                if re.search(r'\b' + re.escape(name) + r'\b', expanded)
            }
            mentioned = set(re.findall(r'\b[A-Za-z_]\w*\b', expanded))
            assignments = tuple(re.finditer(
                    r'(?<![=!<>])\b(?P<name>[A-Za-z_]\w*)\b\s*'
                    r'=(?!=)\s*(?P<value>[^;{}]+);', owner_body[:offset]
            ))
            converged = False
            for _round in range(min(8, len(assignments) + 1)):
                changed = False
                for assignment in assignments:
                    if assignment.group('name') not in mentioned:
                        continue
                    additions = set(re.findall(
                        r'\b[A-Za-z_]\w*\b', assignment.group('value')
                    ))
                    before = len(mentioned)
                    mentioned.update(additions)
                    changed = changed or len(mentioned) != before
                if not changed:
                    converged = True
                    break
            if not converged:
                return set(indexes.values())
            dependencies.update(
                index for name, index in indexes.items() if name in mentioned
            )
            if (not dependencies
                    and re.search(r'\[[^]]*\]|(?:\.|->)\s*[A-Za-z_]\w*',
                                  expanded)):
                return {
                    index for index, (param_type, name)
                    in enumerate(owner_sig[1])
                    if name and _is_scalar_int(param_type)
                }
            return dependencies

        def remainder_parameter_indexes(callee):
            nonlocal remainder_sink_cache
            if remainder_sink_cache is None:
                sink_sets = {name: set() for name in defined_names}
                edges = []
                for owner in defined_names:
                    owner_sig = _parse_sig(code, owner)
                    owner_body = (
                        _evaluated_function_body(code, owner, owner_sig[1])
                        if owner_sig is not None else None
                    )
                    if owner_sig is None or owner_body is None:
                        continue
                    for remainder in re.finditer(r'%=?', owner_body):
                        numerator = _left_operand_fragment(
                            owner_body, remainder.start()
                        )
                        sink_sets[owner].update(
                            expression_parameter_indexes(
                                owner, owner_sig, owner_body,
                                numerator or '', remainder.start(),
                            )
                        )
                    for call_offset, target, arguments in _direct_defined_calls(
                            owner_body, defined_names):
                        if arguments is not None:
                            if len(edges) >= _MAX_ADDITIVE_HELPER_EDGES:
                                add_edge_gap(
                                    'remainder-sink helper edge capacity '
                                    'exceeded'
                                )
                                break
                            edges.append((
                                owner, owner_sig, owner_body, target,
                                arguments, call_offset,
                            ))
                for _round in range(len(defined_names) + 1):
                    changed = False
                    for (owner, owner_sig, owner_body, target, arguments,
                         call_offset) in edges:
                        # The owner may be the same function as the callee;
                        # propagating dependencies can therefore update the
                        # very set being walked.  Iterate over a snapshot so
                        # fixed-point propagation cannot raise during replay.
                        for target_index in tuple(sink_sets.get(target, ())):
                            if target_index >= len(arguments):
                                continue
                            dependencies = expression_parameter_indexes(
                                owner, owner_sig, owner_body,
                                arguments[target_index], call_offset,
                            )
                            before = len(sink_sets[owner])
                            sink_sets[owner].update(dependencies)
                            if len(sink_sets[owner]) != before:
                                changed = True
                    if not changed:
                        break
                remainder_sink_cache = {
                    name: frozenset(indexes)
                    for name, indexes in sink_sets.items()
                }
            return remainder_sink_cache.get(callee, frozenset())

        def expression_has_signed_additive_risk(
                owner, owner_params, owner_body, expression, offset):
            owner_location = _find_function_definition(code, owner)
            raw_owner_body = (
                code[owner_location['body_open'] + 1:
                     owner_location['body_close']]
                if owner_location is not None else owner_body
            )
            character = r"(?:[LuU])?'(?:\\.|[^'\\])+'"
            if re.search(
                    character + r'\s*[+\-]|[+\-]\s*' + character,
                    raw_owner_body):
                # Character constants are blanked with offsets preserved. A
                # leading one would turn a binary add into fake unary syntax.
                return True
            expanded = expand_local_value_aliases(
                owner, owner_body, expression, offset
            )
            if expanded is None:
                return True
            prefix = owner_body[:offset]
            # The synthetic probe owns only the caller parameters.  Local
            # typedefs and exotic/redeclared bindings cannot be reproduced
            # faithfully there, so keep those contexts fail-closed.
            if re.search(
                    r'\b(?:typedef|_Atomic|_Alignas)\b|'
                    r'\b(?:enum|struct|union)\b[^;{]*[;{]',
                    prefix,
                ):
                return True
            for _param_type, param_name in owner_params:
                if param_name and _local_object_declaration(
                        prefix, param_name):
                    return True
            guard_prefix = ''
            early_return = re.compile(
                r'\bif\s*\((?P<condition>[^;{}]*)\)\s*'
                r'(?:\{\s*)?return\b[^;]*;\s*\}?', re.S
            )
            for guard in early_return.finditer(prefix):
                before = prefix[:guard.start()]
                statement_start = max(
                    before.rfind(delimiter) for delimiter in ';{}'
                )
                if (before.count('{') == before.count('}')
                        and not before[statement_start + 1:].strip()):
                    guard_prefix += guard.group(0)
            cache_key = (
                owner, tuple(owner_params), expanded, guard_prefix
            )
            if cache_key in additive_expression_risk_cache:
                return additive_expression_risk_cache[cache_key]
            if (len(additive_expression_risk_cache)
                    >= _MAX_ADDITIVE_HELPER_EDGES):
                add_edge_gap(
                    'additive helper-expression capacity exceeded'
                )
                return True
            if _update_operator_positions(expanded):
                additive_expression_risk_cache[cache_key] = True
                return True
            if not _has_binary_additive_operator(expanded):
                additive_expression_risk_cache[cache_key] = False
                return False
            if re.search(r"(?:[LuU])?'(?:\\.|[^'\\])+'", expanded):
                # Character constants are integer operands, but the bounded
                # synthetic parser does not model their implementation-defined
                # multi-character values. Keep the additive path fail-visible.
                additive_expression_risk_cache[cache_key] = True
                return True
            declarations = []
            for param_type, param_name in owner_params:
                if (not param_name or '[' in (param_type or '')
                        or '(*' in re.sub(r'\s+', '', param_type or '')):
                    additive_expression_risk_cache[cache_key] = True
                    return True
                declarations.append(f'{param_type} {param_name}')
            probe_name = '__f6_additive_context_probe'
            suffix = 0
            while re.search(r'\b' + re.escape(probe_name) + r'\b', code):
                suffix += 1
                probe_name = f'__f6_additive_context_probe_{suffix}'
            probe_code = (
                code + '\nstatic long ' + probe_name + '('
                + (','.join(declarations) if declarations else 'void')
                + '){' + guard_prefix + 'return ((' + expanded
                + ') % 4);}\n'
            )
            probe_sig = _parse_sig(probe_code, probe_name)
            if probe_sig is None:
                additive_expression_risk_cache[cache_key] = True
                return True
            _profiles, surface, profile_gaps = _local_edge_profiles(
                probe_code, probe_name, probe_sig[1]
            )
            result = bool(surface or profile_gaps)
            additive_expression_risk_cache[cache_key] = result
            return result

        # Finite dispatch without target-specific selector constraints must
        # not rely on neutral control inputs.  Context-prove every candidate
        # safe (for example h(x, 2)), otherwise retain a fail-closed gap.
        grouped_calls = {}
        for call_offset, call_target, call_args in calls:
            if call_args is None:
                continue
            grouped_calls.setdefault(
                (call_offset, tuple(call_args)), []
            ).append(call_target)
        for (call_offset, call_args), targets in grouped_calls.items():
            finite_targets = tuple(dict.fromkeys(targets))
            if len(finite_targets) > 1 and any(
                    contextual_callee_surface(target, call_args)
                    for target in finite_targets):
                add_edge_gap(
                    f'{current_fn}: multi-target helper dispatch lacks '
                    f'target-specific selector proof near offset {call_offset}'
                )

        recursive_context_needed = bool(
            expression_count or has_edge_surface or edge_mapping_failed
        )
        if not recursive_context_needed:
            recursive_context_needed = any(
                callee != current_fn
                and callee in relevant_functions
                and arguments is not None
                and contextual_callee_surface(callee, arguments)
                for _offset, callee, arguments in calls
            )

        for offset, callee, arguments in reversed(calls):
            if arguments is None:
                if callee not in relevant_functions:
                    continue
                add_gap(
                    f'{current_fn}: unbalanced helper call {callee} near '
                    f'offset {offset}',
                    helper=True,
                )
                continue
            call_controls, controls_unmapped = mapped_call_control_values(
                offset
            )
            if (controls_unmapped and callee in relevant_functions
                    and contextual_callee_surface(callee, arguments)):
                add_edge_gap(
                    f'{current_fn}: reachable helper control could not be '
                    f'mapped near offset {offset}'
                )
                call_controls = inherited_controls
            if (callee in relevant_functions
                    and call_argument_dependency_mutated(arguments, offset)):
                add_edge_gap(
                    f'{current_fn}: mutated helper argument mapping near '
                    f'offset {offset}'
                )
                continue
            callee_sig = _parse_sig(code, callee)
            if callee_sig is None or len(arguments) != len(callee_sig[1]):
                if callee not in relevant_functions:
                    continue
                add_gap(
                    f'{current_fn}: helper call {callee} arity unresolved '
                    f'near offset {offset}',
                    helper=True,
                )
                continue
            additive_sink_indexes = remainder_parameter_indexes(callee)
            if any(
                    index < len(arguments)
                    and expression_has_signed_additive_risk(
                        current_fn, current_params, body,
                        arguments[index], offset,
                    )
                    for index in additive_sink_indexes):
                add_edge_gap(
                    f'{current_fn}: additive helper argument reaches a '
                    f'remainder numerator near offset {offset}'
                )
                continue
            mapped_call = map_call_arguments(arguments)
            if mapped_call is None:
                add_gap(
                    f'{current_fn}: helper call mapping capacity exceeded '
                    f'near offset {offset}', helper=True,
                )
                continue
            if callee in ancestry or callee == current_fn:
                if not recursive_context_needed:
                    continue
                if ancestry.count(callee) >= 4:
                    add_gap(
                        f'{current_fn}: recursive helper mapping remained '
                        f'relevant near offset {offset}',
                        helper=True,
                    )
                    continue
            stack.append((
                callee,
                mapped_call,
                ancestry + (current_fn,),
                False,
                call_controls,
            ))

    # Exact caller witnesses must lead the bounded role battery even when a
    # target body also contains many generic local division guesses.
    ordered = sorted(
        enumerate(rows),
        key=lambda item: (
            0 if len(item[1]) >= 4 and any(
                value is not None for value in item[1][3:5]
            ) else 1,
            item[0],
        ),
    )
    rows = [row for _position, row in ordered]
    if len(rows) > _MAX_DIVISION_SOURCE_ROLES:
        add_gap('reachable helper division roles exceeded bounded capacity', helper=True)
    return _DivisionPriorities(
        rows[:_MAX_DIVISION_SOURCE_ROLES],
        gaps,
        reachable_expressions=reachable_expressions,
        raw_reachable_expressions=raw_reachable_expressions,
        helper_expressions=helper_expressions,
        helper_unresolved=helper_unresolved,
        legacy_inputs=legacy_inputs,
        helper_edge_unresolved=helper_edge_unresolved,
    )


def _division_priority_pairs(code, params, fn):
    """Return local plus target-reachable helper division input roles."""
    return _reachable_division_priorities(code, params, fn)


def _has_signed_division_surface(code, fn=None):
    """Whether the selected target or a reachable direct helper divides."""
    if fn is None:
        return _local_has_signed_division_surface(code)
    parsed = _parse_sig(code, fn)
    if parsed is None:
        return False
    return bool(
        _reachable_division_priorities(code, parsed[1], fn)
        .reachable_expressions
    )


def _resolve_division_param_types_uncached(code, params, fn=None):
    """Resolve target-visible, file-scope scalar typedef chains."""
    located = _find_function_definition(code, fn) if fn else None
    try:
        from src.verification.engine import blank_noncode
        blanked = blank_noncode(code or '')
    except Exception:
        blanked = code or ''
    if located is not None:
        blanked = blanked[:located['match'].start()]

    aliases = {}
    depth = 0
    depth_at = [0] * (len(blanked) + 1)
    for index, char in enumerate(blanked):
        depth_at[index] = depth
        if char == '{':
            depth += 1
        elif char == '}':
            depth = max(0, depth - 1)
    depth_at[len(blanked)] = depth
    for match in re.finditer(
            r'\btypedef\s+(?:_Atomic\s*\(\s*([^;{}()]+?)\s*\)'
            r'|([^;{}()]+?))\s+([A-Za-z_]\w*)\s*;',
            blanked):
        if depth_at[match.start()] != 0:
            continue
        atomic_base, ordinary_base, alias = match.groups()
        base = atomic_base or ordinary_base
        base = base.strip()
        if any(token in base for token in '*[]=,{}:'):
            continue
        tokens = re.findall(r'[A-Za-z_]\w*', base)
        allowed = {
            'const', 'volatile', 'restrict', 'signed', 'unsigned', 'char',
            'short', 'int', 'long', 'float', 'double', '_Bool',
            'int8_t', 'int16_t', 'int32_t', 'int64_t',
            'uint8_t', 'uint16_t', 'uint32_t', 'uint64_t',
            'int_least8_t', 'int_least16_t', 'int_least32_t',
            'int_least64_t', 'uint_least8_t', 'uint_least16_t',
            'uint_least32_t', 'uint_least64_t',
            'int_fast8_t', 'int_fast16_t', 'int_fast32_t', 'int_fast64_t',
            'uint_fast8_t', 'uint_fast16_t', 'uint_fast32_t',
            'uint_fast64_t', 'intmax_t', 'uintmax_t', 'intptr_t',
            'uintptr_t', 'ptrdiff_t', 'size_t', 'ssize_t',
        }
        if not tokens or any(token not in allowed and token not in aliases
                             for token in tokens):
            continue
        expanded = base
        for token in tokens:
            if token in aliases:
                expanded = re.sub(
                    r'\b' + re.escape(token) + r'\b', aliases[token], expanded
                )
        aliases[alias] = expanded

    def resolve(param_type):
        resolved = param_type or ''
        for _ in range(len(aliases) + 1):
            changed = False
            for alias, base in aliases.items():
                updated = re.sub(r'\b' + re.escape(alias) + r'\b', base, resolved)
                if updated != resolved:
                    resolved = updated
                    changed = True
            if not changed:
                break
        return resolved

    return [resolve(param_type) for param_type, _name in params]


@lru_cache(maxsize=256)
def _cached_resolved_division_param_types(code, params, fn):
    """Cache lexical typedef resolution across one bounded audit surface."""
    return tuple(_resolve_division_param_types_uncached(code, params, fn))


def _resolve_division_param_types(code, params, fn=None):
    """Resolve target-visible scalar typedefs without rescanning per use."""
    normalized = tuple((param_type, name) for param_type, name in params)
    return list(_cached_resolved_division_param_types(code, normalized, fn))


_FUNCTION_ONLY_RETURN_SPECIFIERS = re.compile(
    r'\b(?:static|extern|inline|_Noreturn)\b'
)


def _object_return_type(ret):
    """Strip function-only specifiers before declaring a captured result."""
    return re.sub(
        r'\s+', ' ', _FUNCTION_ONLY_RETURN_SPECIFIERS.sub(' ', ret or '')
    ).strip()


def _consume(ret, expr):
    # Probe processes are short-lived, so pointer results need no ownership
    # guess. Freeing here made the harness abort on correct functions that
    # return static/borrowed storage and could be mistaken for a candidate
    # failure. Merely materialize the result; process exit reclaims allocations.
    object_type = _object_return_type(ret)
    if '*' in object_type:
        return f'{object_type} _p = {expr}; (void)_p;'
    if object_type == 'void':
        return f'{expr};'
    return f'volatile {object_type} _r = {expr}; (void)_r;'


# A scalar integer param: no pointer (`*`) and no array (`[]`) syntax — those denote constructed inputs the
# magnitude battery must NOT be fed as bare scalars (feeding 0 to a `const int orders[][2]` -> null-deref
# false-positive; the `[` exclusion fixes that).
def _is_scalar_int(t):
    if '*' in (t or '') or '[' in (t or ''):
        return False
    return bool(re.search(
        r'\b(?:_Bool|char|short|int|long|signed|unsigned|size_t|ssize_t|'
        r'ptrdiff_t|u?int(?:_least|_fast)?\d+_t|u?intmax_t|u?intptr_t)\b',
        t or '',
    ))


def _constant_array_extent(expression):
    """Evaluate a bounded integer-only C array extent, or return ``None``."""
    source = re.sub(
        r'(?<=\d)(?:[uU](?:ll|LL|l|L)?|(?:ll|LL|l|L)[uU]?)\b',
        '',
        expression or '',
    )
    # Python 3 rejects C's legacy octal spelling (``010``). Normalize only a
    # complete all-octal token; malformed C tokens such as ``08`` still fail.
    source = re.sub(r'(?<![\w.])0([0-7]+)(?![\w.])', r'0o\1', source)
    if len(source) > 128 or '//' in source or '**' in source:
        return None
    if not re.fullmatch(r'[\dA-Fa-foOxX()\s+\-*/%<>&|^~]+', source):
        return None
    try:
        tree = ast.parse(source, mode='eval')
    except (SyntaxError, ValueError):
        return None

    visited = 0

    def evaluate(node, depth=0):
        nonlocal visited
        visited += 1
        if visited > 64 or depth > 16:
            raise ValueError
        if isinstance(node, ast.Expression):
            return evaluate(node.body, depth + 1)
        if isinstance(node, ast.Constant):
            if type(node.value) is not int or abs(node.value) > 256:
                raise ValueError
            return node.value
        if isinstance(node, ast.UnaryOp):
            value = evaluate(node.operand, depth + 1)
            if isinstance(node.op, ast.UAdd):
                return value
            if isinstance(node.op, ast.USub):
                return -value
            if isinstance(node.op, ast.Invert):
                return ~value
            raise ValueError
        if isinstance(node, ast.BinOp):
            left = evaluate(node.left, depth + 1)
            right = evaluate(node.right, depth + 1)
            if isinstance(node.op, ast.Add):
                value = left + right
            elif isinstance(node.op, ast.Sub):
                value = left - right
            elif isinstance(node.op, ast.Mult):
                value = left * right
            elif isinstance(node.op, (ast.Div, ast.FloorDiv)):
                if right == 0:
                    raise ValueError
                quotient = abs(left) // abs(right)
                value = -quotient if (left < 0) != (right < 0) else quotient
            elif isinstance(node.op, ast.Mod):
                if right == 0:
                    raise ValueError
                quotient = abs(left) // abs(right)
                quotient = -quotient if (left < 0) != (right < 0) else quotient
                value = left - quotient * right
            elif isinstance(node.op, ast.LShift):
                if not 0 <= right <= 8 or left < 0:
                    raise ValueError
                value = left << right
            elif isinstance(node.op, ast.RShift):
                if not 0 <= right <= 8 or left < 0:
                    raise ValueError
                value = left >> right
            elif isinstance(node.op, ast.BitOr):
                value = left | right
            elif isinstance(node.op, ast.BitAnd):
                value = left & right
            elif isinstance(node.op, ast.BitXor):
                value = left ^ right
            else:
                raise ValueError
            if abs(value) > 256:
                raise ValueError
            return value
        raise ValueError

    try:
        value = evaluate(tree)
    except (ArithmeticError, ValueError, OverflowError):
        return None
    return value if 1 <= value <= 256 else None


_KNOWN_SCALAR_POINTEE_RE = re.compile(
    r'\b(?:_Bool|bool|char|short|int|long|float|double|'
    r'u?int(?:_least|_fast)?\d+_t|intmax_t|uintmax_t|'
    r'intptr_t|uintptr_t|ptrdiff_t|size_t|ssize_t|max_align_t)\b'
)


def _neutral_backing(var, cast_type):
    """Return bounded aligned storage for a type that cannot be instantiated.

    Function array parameters are pointers after adjustment, and an opaque
    pointee need not be complete merely to pass a non-null value.  A bounded
    byte backing therefore keeps the harness compilable without trusting a
    macro/enum array extent or applying ``sizeof`` to an incomplete type.
    """
    storage = f'{var}_storage'
    # Do not require candidate-owned <stddef.h> or inject trusted headers into
    # its translation unit. This private union provides fundamental alignment
    # for a non-dereferenced opaque pointer while remaining macro/type isolated.
    declaration = (
        'union { long double ld; void *ptr; long long integer; } '
        f'{storage}[1] = {{0}};'
    )
    return declaration, f'({cast_type})(void *){storage}'


def _target_visible_prefix(code, fn):
    """Return source visible when ``fn`` is declared."""
    located = _find_function_definition(code or '', fn) if fn else None
    if located is None:
        return code or ''
    return (code or '')[:located['match'].start()]


def _source_constant_extent(expression, code='', fn=None, scalar_values=None):
    """Resolve bounded object-like macros used by an array declarator."""
    source = expression or ''
    for name, value in (scalar_values or {}).items():
        source = re.sub(r'\b' + re.escape(name) + r'\b', str(value), source)
    prefix = _target_visible_prefix(code, fn)
    macros = {}
    for match in re.finditer(
            r'(?m)^\s*#\s*define\s+([A-Za-z_]\w*)[ \t]+([^\r\n]+)',
            prefix):
        name, replacement = match.groups()
        replacement = re.sub(r'/\*.*?\*/|//.*$', '', replacement).strip()
        if replacement:
            macros[name] = replacement
    for _ in range(min(16, len(macros) + 1)):
        changed = False
        for name, replacement in macros.items():
            updated = re.sub(
                r'\b' + re.escape(name) + r'\b',
                f'({replacement})',
                source,
            )
            if updated != source:
                source = updated
                changed = True
        if not changed:
            break
    return _constant_array_extent(source)


def _simple_scalar_storage_type(base, code='', fn=None):
    """Return a writable scalar type for typed neutral storage, or ``None``."""
    original = re.sub(
        r'\b(?:const|volatile|restrict)\b', ' ', base or ''
    )
    original = re.sub(r'\s+', ' ', original).strip()
    if not original or any(token in original for token in '*[]{}'):
        return None
    if re.search(r'\b(?:struct|union)\b', original):
        return None
    if re.match(r'^enum\s+[A-Za-z_]\w*$', original):
        return original
    if _KNOWN_SCALAR_POINTEE_RE.search(original):
        return original
    resolved = _resolve_division_param_types(
        code or '', [(original, '_f6_value')], fn
    )[0]
    resolved = re.sub(
        r'\b(?:const|volatile|restrict)\b', ' ', resolved or ''
    )
    resolved = re.sub(r'\s+', ' ', resolved).strip()
    if (_KNOWN_SCALAR_POINTEE_RE.search(resolved)
            and not re.search(r'\b(?:struct|union)\b', resolved)):
        # Keep the source-visible alias in the declaration.  The resolved text
        # is only proof that the alias denotes a complete arithmetic scalar.
        return original
    return None


def _split_struct_declarations(body):
    """Split a conservative struct body at top-level semicolons."""
    parts = []
    start = 0
    parens = brackets = braces = 0
    for index, char in enumerate(body or ''):
        if char == '(':
            parens += 1
        elif char == ')':
            parens = max(0, parens - 1)
        elif char == '[':
            brackets += 1
        elif char == ']':
            brackets = max(0, brackets - 1)
        elif char == '{':
            braces += 1
        elif char == '}':
            braces = max(0, braces - 1)
        elif char == ';' and not (parens or brackets or braces):
            parts.append(body[start:index])
            start = index + 1
    if (body or '')[start:].strip():
        return None
    return parts


def _simple_struct_fields(body, code='', fn=None):
    """Return every field when a struct contains only simple scalars."""
    declarations = _split_struct_declarations(body)
    if declarations is None:
        return None
    fields = []
    for declaration in declarations:
        declaration = declaration.strip()
        if not declaration:
            continue
        if any(token in declaration for token in '*[](){}='):
            return None
        pieces = [piece.strip() for piece in declaration.split(',')]
        first = re.match(
            r'^(.*?)\b([A-Za-z_]\w*)\s*(?::\s*[^,]+)?$', pieces[0]
        )
        if first is None:
            return None
        field_type, field_name = first.groups()
        if _simple_scalar_storage_type(field_type, code, fn) is None:
            return None
        fields.append(field_name)
        for piece in pieces[1:]:
            extra = re.match(
                r'^([A-Za-z_]\w*)\s*(?::\s*[^,]+)?$', piece
            )
            if extra is None:
                return None
            fields.append(extra.group(1))
    return fields or None


def _aggregate_definition(param_base, code='', fn=None):
    """Describe a source-visible complete struct or explicit incomplete type.

    The parser is intentionally narrow.  Unsupported unions, nested members,
    arrays, pointers, and function declarators stay inconclusive instead of
    being backed by bytes with an invented effective type.
    """
    base = re.sub(
        r'\b(?:const|volatile|restrict)\b', ' ', param_base or ''
    )
    base = re.sub(r'\s+', ' ', base).strip()
    # Wrappers are appended after the complete candidate translation unit. A
    # tagged type may be incomplete at the target declaration yet completed
    # later and dereferenced by a helper; use that final file-scope definition
    # rather than passing raw backing to a now-complete object type.
    visible = code or ''
    prefix = _target_visible_prefix(code, fn)
    try:
        from src.verification.engine import blank_noncode
        blanked = blank_noncode(visible)
    except Exception:
        blanked = visible
    depth = 0
    depth_at = [0] * (len(blanked) + 1)
    for index, char in enumerate(blanked):
        depth_at[index] = depth
        if char == '{':
            depth += 1
        elif char == '}':
            depth = max(0, depth - 1)
    depth_at[len(blanked)] = depth
    entries = []
    for match in re.finditer(
            r'\b(struct|union)\s*([A-Za-z_]\w*)?\s*\{', blanked):
        if depth_at[match.start()] != 0:
            continue
        kind, tag = match.groups()
        open_brace = match.end() - 1
        depth = 1
        index = open_brace + 1
        while index < len(blanked) and depth:
            depth += (blanked[index] == '{') - (blanked[index] == '}')
            index += 1
        if depth:
            continue
        close_brace = index - 1
        before = blanked[max(0, match.start() - 32):match.start()]
        is_typedef = bool(re.search(r'\btypedef\s*$', before))
        aliases = ()
        if is_typedef:
            semicolon = blanked.find(';', close_brace + 1)
            if semicolon >= 0:
                tail = blanked[close_brace + 1:semicolon]
                if not any(token in tail for token in '*[]()'):
                    aliases = tuple(re.findall(r'\b[A-Za-z_]\w*\b', tail))
        entries.append((
            kind,
            tag,
            aliases,
            blanked[open_brace + 1:close_brace],
        ))

    wanted_kind = wanted_tag = None
    direct = re.fullmatch(r'(struct|union)\s+([A-Za-z_]\w*)', base)
    if direct:
        wanted_kind, wanted_tag = direct.groups()
    else:
        alias = re.fullmatch(r'[A-Za-z_]\w*', base)
        if alias:
            alias = alias.group(0)
            for kind, tag, aliases, body in entries:
                if alias in aliases:
                    if kind != 'struct':
                        return {'state': 'unsupported'}
                    fields = _simple_struct_fields(body, code, fn)
                    return (
                        {'state': 'complete', 'type': base, 'fields': fields}
                        if fields is not None else {'state': 'unsupported'}
                    )
            forward = re.search(
                r'\btypedef\s+(struct|union)\s+([A-Za-z_]\w*)\s+'
                + re.escape(alias) + r'\s*;',
                prefix,
            )
            if forward:
                wanted_kind, wanted_tag = forward.groups()
            else:
                return None
        else:
            return None

    for kind, tag, _aliases, body in entries:
        if kind == wanted_kind and tag == wanted_tag:
            if kind != 'struct':
                return {'state': 'unsupported'}
            fields = _simple_struct_fields(body, code, fn)
            return (
                {'state': 'complete', 'type': base, 'fields': fields}
                if fields is not None else {'state': 'unsupported'}
            )
    return {'state': 'incomplete'}


def _aggregate_neutral(param_base, var, code='', fn=None, *, pointer=False):
    """Render an all-scalar complete struct or classify an opaque pointer."""
    aggregate = _aggregate_definition(param_base, code, fn)
    if aggregate is None:
        return None
    if aggregate['state'] == 'incomplete':
        return _neutral_backing(var, param_base + ' *') if pointer else None
    if aggregate['state'] != 'complete':
        return None
    fields = aggregate['fields']
    initializer = ', '.join(f'.{field} = 1' for field in fields)
    declaration = f"{aggregate['type']} {var} = {{ {initializer} }};"
    return declaration, f'&{var}' if pointer else var


def _omitted_outer_extent(code, fn, param_name, scalar_values=None):
    """Bound a ``param[]`` outer dimension from direct literal subscripts."""
    if not param_name:
        return 1
    located = _find_function_definition(code or '', fn) if fn else None
    if located is None:
        return None
    body = located['blanked'][
        located['body_open'] + 1:located['body_close']
    ]
    accesses = list(re.finditer(
        r'\b' + re.escape(param_name) + r'\s*\[([^]]*)\]', body
    ))
    if not accesses:
        return 1
    largest = 0
    for access in accesses:
        content = access.group(1)
        for name, value in (scalar_values or {}).items():
            content = re.sub(
                r'\b' + re.escape(name) + r'\b', str(value), content
            )
        index = _constant_array_extent(content)
        # Index zero is useful but the extent evaluator intentionally excludes
        # zero. Handle that exact spelling without widening its expression DSL.
        if index is None and re.fullmatch(r'\s*0+[uUlL]*\s*', content):
            index = 0
        if index is None or index >= 256:
            return None
        largest = max(largest, index)
    return largest + 1


def _symbolic_scalar_array_neutral(
        base, raw_dimensions, var, *, pointer_array=False, param_name=None,
        scalar_values=None, source_code='', fn=None):
    """Render a compiler-bounded flat scalar fixture for symbolic dimensions."""
    storage_type = _simple_scalar_storage_type(base, source_code, fn)
    if storage_type is None:
        return None
    substituted = _substitute_scalar_bounds(raw_dimensions, scalar_values)
    raw_parts = re.findall(r'\[([^]]*)\]', substituted)
    if not raw_parts:
        return None
    parts = []
    for index, content in enumerate(raw_parts):
        content = content.strip()
        if not content:
            if index != 0 or pointer_array:
                return None
            extent = _omitted_outer_extent(
                source_code, fn, param_name, scalar_values
            )
            if extent is None:
                return None
            content = str(extent)
        if len(content) > 128:
            return None
        if not re.fullmatch(r'[A-Za-z_0-9()\s+\-*/%<>&|^~]+', content):
            return None
        # Parentheses may group a constant expression, but a function-like
        # call could execute candidate code while sizing the harness object.
        if re.search(r'\b[A-Za-z_]\w*\s*\(', content):
            return None
        # Once every candidate scalar was substituted, a rejected numeric
        # extent is negative, zero, or above the backing cap.  Do not turn it
        # into a compile-time failure that poisons otherwise valid rows.
        if (not re.search(r'\b[A-Za-z_]\w*\b', content)
                and _constant_array_extent(content) is None):
            return None
        parts.append(f'[{content}]')
    dimensions = ''.join(parts)
    storage = f'{var}_storage'
    fill_index = f'{var}_fill_index'
    declaration = (
        f'{storage_type} {storage}[256]; '
        f'for (__typeof__(sizeof(0)) {fill_index} = 0; {fill_index} < 256; '
        f'++{fill_index}) {storage}[{fill_index}] = 1; '
        f'_Static_assert(sizeof({base.strip()} {dimensions}) <= '
        f'sizeof({storage}), "F6 symbolic array exceeds backing");'
    )
    if pointer_array:
        cast_type = f'{base.strip()} (*){dimensions}'
    elif len(parts) == 1:
        cast_type = f'{base.strip()} *'
    else:
        cast_type = f'{base.strip()} (*)' + ''.join(parts[1:])
    return declaration, f'({cast_type})(void *){storage}'


def _substitute_scalar_bounds(raw_dimensions, scalar_values):
    dimensions = raw_dimensions or ''
    for name, value in (scalar_values or {}).items():
        dimensions = re.sub(
            r'\b' + re.escape(name) + r'\b', str(value), dimensions
        )
    return re.sub(
        r'\b(?:static|const|volatile|restrict)\b', ' ', dimensions
    )


def _parameter_is_discard_only(source_code, fn, param_name):
    """Whether a target parameter appears only in explicit ``(void)`` discards."""
    if not fn or not param_name:
        return False
    body = _evaluated_function_body(source_code or '', fn)
    if body is None:
        return False
    escaped = re.escape(param_name)
    projected = re.sub(
        r'\(\s*void\s*\)\s*(?:\(\s*)*\b' + escaped
        + r'\b(?:\s*\))*\s*;',
        ' ',
        body,
    )
    if re.search(r'\b' + escaped + r'\b', projected) is not None:
        return False

    _macro_source, definitions = _macro_definition_records(source_code)
    by_name = {}
    for definition in definitions:
        by_name.setdefault(definition['name'], []).append(definition)
    projected = _macro_analysis_source(projected)
    used = {
        name for name in by_name
        if re.search(r'\b' + re.escape(name) + r'\b', projected)
    }
    for _round in range(min(16, len(by_name) + 1)):
        changed = False
        for name in tuple(used):
            for definition in by_name.get(name, ()):
                replacement = definition['replacement']
                formals = definition['formals']
                formal_names = set(re.findall(
                    r'\b[^\W\d]\w*\b', formals or ''
                ))
                if ((param_name not in formal_names and re.search(
                        r'\b' + escaped + r'\b', replacement))
                        or re.search(r'##|%:%:', replacement)):
                    return False
                for dependency in by_name:
                    if (dependency not in used and re.search(
                            r'\b' + re.escape(dependency) + r'\b',
                            replacement)):
                        used.add(dependency)
                        changed = True
        if not changed:
            return True
    return False


def _neutral_division_argument(
        param_type, index, scalar_values=None, neutral_value=1, *,
        param_name=None, source_code='', fn=None):
    """Return ``(declaration, expression)`` for a typed control argument.

    Division roles are always signed scalars. Other parameters can be gates or
    context objects, so rendering bare integer ``1`` is not type-correct for a
    pointer/aggregate signature. Zero renders a null object pointer; nonzero
    renders initialized backing. Numeric controls retain their requested
    zero/one/branch value. Prefer an initialized pointee for one-level object
    pointers and an initialized object for by-value aggregates/typedefs.
    Unsupported declarators return ``None`` so the row is inconclusive instead
    of executing against an under-sized or incorrectly typed fixture.
    """
    text = (param_type or '').strip()
    var = f'_f6_neutral_{index}'
    scalar_values = scalar_values or {}
    pointer_array = re.match(
        r'^(.*?)\s*\(\s*\*\s*\)\s*((?:\[[^]]*\]\s*)+)$', text
    )
    regular_array = re.match(r'^(.*?)\s*((?:\[[^]]*\]\s*)+)$', text)
    function_pointer = re.search(r'\(\s*\*\s*\)\s*\(', text)
    if function_pointer:
        if (neutral_value == 0
                or _parameter_is_discard_only(
                    source_code, fn, param_name
                )):
            return '', f'({text})0'
        # No arbitrary non-null function pointer is type-correct. Let caller
        # expose this missing control profile as a coverage gap.
        return None
    if neutral_value == 0 and (pointer_array or regular_array):
        # Function array parameters adjust to object pointers. ``void *`` is
        # a type-correct null pointer value for every object-pointer argument.
        return '', '(void *)0'
    if pointer_array or regular_array:
        array = pointer_array or regular_array
        base, raw_dimensions = array.groups()
        extents = []
        extent_product = 1
        dimension_index = 0

        def normalized_extent(match):
            nonlocal extent_product, dimension_index
            content = re.sub(
                r'\b(?:static|const|volatile|restrict)\b',
                ' ',
                match.group(1),
            ).strip()
            if not content and dimension_index == 0:
                extent = (
                    None
                    if pointer_array
                    else _omitted_outer_extent(
                        source_code, fn, param_name, scalar_values
                    )
                )
            else:
                for name, value in scalar_values.items():
                    content = re.sub(
                        r'\b' + re.escape(name) + r'\b', str(value), content
                    )
                extent = _source_constant_extent(
                    content,
                    source_code,
                    fn,
                    scalar_values,
                )
            dimension_index += 1
            if extent is not None:
                if extent_product * extent <= 256:
                    extent_product *= extent
                    extents.append(extent)
                    return f'[{extent}]'
            raise ValueError

        try:
            dimensions = re.sub(
                r'\[([^]]*)\]', normalized_extent, raw_dimensions
            )
        except ValueError:
            return _symbolic_scalar_array_neutral(
                base,
                raw_dimensions,
                var,
                pointer_array=bool(pointer_array),
                param_name=param_name,
                scalar_values=scalar_values,
                source_code=source_code,
                fn=fn,
            )
        storage_type = _simple_scalar_storage_type(base, source_code, fn)
        if storage_type is None:
            return None
        # Use one bounded, correctly typed flat object for every array shape.
        # All elements are scalar 1, so later indexes and ``== 1`` gates behave
        # like index zero.  The resolved extents prove that each declared row
        # fits inside the 256-element backing before any multidimensional cast.
        storage = f'{var}_storage'
        fill_index = f'{var}_fill_index'
        declaration = (
            f'{storage_type} {storage}[256]; '
            f'for (__typeof__(sizeof(0)) {fill_index} = 0; '
            f'{fill_index} < 256; '
            f'++{fill_index}) {storage}[{fill_index}] = 1;'
        )
        numeric_dimensions = ''.join(f'[{extent}]' for extent in extents)
        if pointer_array:
            cast_type = f'{base.strip()} (*){numeric_dimensions}'
        elif len(extents) <= 1:
            cast_type = f'{base.strip()} *'
        else:
            cast_type = (
                f'{base.strip()} (*)'
                + ''.join(f'[{extent}]' for extent in extents[1:])
            )
        return declaration, f'({cast_type})(void *){storage}'
    stars = text.count('*')
    if stars == 1:
        if neutral_value == 0:
            return '', f'({text})0'
        base = text.replace('*', ' ')
        base = re.sub(r'\b(?:const|volatile|restrict)\b', ' ', base)
        base = re.sub(r'\s+', ' ', base).strip()
        if base == 'void':
            return _neutral_backing(var, text)
        storage_type = _simple_scalar_storage_type(base, source_code, fn)
        if storage_type is not None:
            return f'{storage_type} {var} = {{1}};', f'&{var}'
        aggregate = _aggregate_neutral(
            base, var, source_code, fn, pointer=True
        )
        if aggregate is None:
            return None
        declaration, expression = aggregate
        return declaration, f'({text})(void *){expression}'
    if stars > 1:
        return ('', f'({text})0') if neutral_value == 0 else None
    if _is_scalar_int(text):
        return '', _exact_boundary_literal(neutral_value)
    if _type_is_nonintegral(text):
        return '', f'({text}){_exact_boundary_literal(neutral_value)}'
    storage_type = _simple_scalar_storage_type(text, source_code, fn)
    if storage_type is not None:
        return (
            f'{storage_type} {var} = '
            f'({storage_type}){_exact_boundary_literal(neutral_value)};',
            var,
        )
    return _aggregate_neutral(text, var, source_code, fn, pointer=False)


def _division_value_profiles(
        params, values, code='', fn=None, *, protected_indexes=(),
        resolved_param_types=None, has_division_surface=False):
    """Return bounded type-correct profiles for unrelated control params.

    A division row fixes its numerator and denominator. Every other scalar,
    floating, or pointer parameter may select whether that division executes,
    so cover false/true plus bounded source-observed comparison constants.
    VLA-bound controls remain positive. Any omitted distinct Cartesian profile
    is explicitly marked truncated; callers must not report clean coverage.
    """
    baseline = tuple(values)
    names = {name: index for index, (_type, name) in enumerate(params) if name}
    protected = {
        index for index in protected_indexes
        if isinstance(index, int) and 0 <= index < len(params)
    }
    effective_types = list(resolved_param_types or ())
    if len(effective_types) != len(params):
        effective_types = [param_type for param_type, _name in params]
    bound_indexes = set()
    array_bounds = {}
    for param_type, param_name in params:
        referenced = set()
        for match in re.finditer(r'\[([^]]*)\]', param_type or ''):
            content = re.sub(
                r'\b(?:static|const|volatile|restrict)\b', ' ', match.group(1)
            )
            if _constant_array_extent(content.strip()) is not None:
                continue
            for identifier in re.findall(r'\b[A-Za-z_]\w*\b', content):
                if identifier in names:
                    index = names[identifier]
                    bound_indexes.add(index)
                    referenced.add(index)
        if param_name and referenced:
            array_bounds[param_name] = referenced

    def control_kind(param_type):
        text = param_type or ''
        if '*' in text or '[' in text:
            return 'pointer'
        if _is_scalar_int(text) or _type_is_nonintegral(text):
            return 'numeric'
        return None

    located = _find_function_definition(code, fn) if code and fn else None
    body = ''
    if located is not None:
        body = located['blanked'][
            located['body_open'] + 1:located['body_close']
        ]

    macro_names = frozenset(
        re.findall(
            r'(?m)^\s*#\s*define\s+([A-Za-z_]\w*)',
            _macro_analysis_source(code),
        )
    )

    def control_conditions(source, *, allow_value_only_return=False):
        """Extract bounded evaluated branch conditions from one target body."""
        conditions = []

        def value_only_return_ternary(question):
            """Whether ``?`` only selects a call-free returned value.

            Both arms of such an expression leave the function before any
            later division, so its predicate is not a division-reachability
            control.  Keep every uncertain, callable, or division-bearing
            return expression conservative.
            """
            statement_start = max(
                source.rfind(delimiter, 0, question)
                for delimiter in ';{}'
            )
            statement_end = source.find(';', question)
            if statement_end < 0:
                return False
            statement = source[statement_start + 1:statement_end + 1]
            prefix = source[statement_start + 1:question]
            if re.search(r'\breturn\b', prefix) is None:
                return False
            if _fragment_has_forced_edge_surface(statement):
                return False
            if any(re.search(r'\b' + re.escape(name) + r'\b', statement)
                   for name in macro_names):
                return False
            return not _call_designator_dependencies(statement)

        for keyword in re.finditer(r'\b(if|while|for|switch)\s*\(', source):
            open_paren = source.find('(', keyword.start(), keyword.end())
            depth = 1
            cursor = open_paren + 1
            while cursor < len(source) and depth:
                depth += (source[cursor] == '(') - (source[cursor] == ')')
                cursor += 1
            if depth:
                continue
            condition = source[open_paren + 1:cursor - 1]
            if keyword.group(1) == 'for':
                parts = _split_top_level_params(condition.replace(';', ','))
                if len(parts) == 3:
                    condition = parts[1]
            conditions.append(condition)
        for question in (
                index for index, char in enumerate(source) if char == '?'):
            if (allow_value_only_return
                    and value_only_return_ternary(question)):
                continue
            start = max(
                source.rfind(delimiter, 0, question)
                for delimiter in ';{}?:'
            )
            conditions.append(source[start + 1:question])
        for operator in re.finditer(r'&&|\|\|', source):
            start = max(
                source.rfind(delimiter, 0, operator.start())
                for delimiter in ';{}?:'
            )
            conditions.append(source[start + 1:operator.start()])
        return conditions

    # Include target-reachable helper predicates. Root parameters may feed a
    # helper selector under a different name, so any root argument used by a
    # controlled reachable call remains a possible reachability dependency.
    reachable_functions = [(fn, body)]
    try:
        defined_names = frozenset(_defined_function_names(code))
        reachable = {fn} if fn in defined_names else set()
        frontier = list(reachable)
        while frontier and len(reachable) <= _MAX_DEFINED_FUNCTIONS:
            current = frontier.pop()
            current_body = _evaluated_function_body(code, current) or ''
            for callee in _potential_defined_callees(
                    current_body, defined_names):
                if callee not in reachable:
                    reachable.add(callee)
                    frontier.append(callee)
        reachable_functions = [
            (name, _evaluated_function_body(code, name) or '')
            for name in sorted(reachable)
        ] or [(fn, body)]
    except Exception:
        reachable_functions = [(fn, body)]
    direct_conditions = control_conditions(
        body, allow_value_only_return=True
    )
    helper_conditions = [
        (name, condition)
        for name, reachable_body in reachable_functions
        if name != fn
        for condition in control_conditions(reachable_body)
    ]
    target_parameter_uses = {
        index
        for index, (_param_type, name) in enumerate(params)
        if name and re.search(r'\b' + re.escape(name) + r'\b', body)
    }
    mentioned_controls = {
        index
        for index, (_param_type, name) in enumerate(params)
        if index not in protected and name
        and (direct_conditions or helper_conditions)
        and index in target_parameter_uses
    }
    constant_names = {
        'NULL', 'true', 'false', 'INT_MIN', 'LONG_MIN', 'LLONG_MIN',
        'INT32_MIN', 'INT64_MIN', 'INT_LEAST32_MIN', 'INT_LEAST64_MIN',
    }

    def has_external_identifier(condition, allowed_names):
        identifiers = set(re.findall(r'\b[A-Za-z_]\w*\b', condition))
        language = {
            'if', 'else', 'return', 'sizeof', '_Alignof', '_Bool',
            'int', 'long', 'short', 'char', 'signed', 'unsigned',
        }
        return bool(
            identifiers - set(allowed_names) - constant_names - language
        )

    protected_names = {
        name for index, (_param_type, name) in enumerate(params)
        if index in protected and name
    }
    direct_external = any(
        has_external_identifier(condition, protected_names)
        for condition in direct_conditions
    )
    helper_external = False
    for helper_name, condition in helper_conditions:
        parsed_helper = _parse_sig(code, helper_name)
        helper_names = {
            name for _param_type, name in (
                parsed_helper[1] if parsed_helper is not None else ()
            ) if name
        }
        if has_external_identifier(condition, helper_names):
            helper_external = True
            break
    coverage_gaps = []
    if (mentioned_controls or direct_external or helper_external) \
            and has_division_surface:
        # Runtime profiles can find a witness, but finite examples cannot prove
        # arbitrary C predicates exhaustive. A clear result therefore remains
        # incomplete until static reachability proves independence. This also
        # covers file/static/local state gates in zero-parameter targets.
        coverage_gaps.append(
            'unproven non-division control dependence'
        )
    control_indexes = [
        index for index, param_type in enumerate(effective_types)
        if index not in protected
        and (index in mentioned_controls or index in bound_indexes)
        and control_kind(param_type) is not None
    ]
    if not control_indexes:
        return _DivisionValueProfiles(
            [baseline], coverage_gaps=coverage_gaps
        )

    candidates = {}
    preferred = {}
    for index in control_indexes:
        if index in bound_indexes:
            candidates[index] = [baseline[index], 1, 2]
        else:
            candidates[index] = [baseline[index], 0, 1]
        candidates[index] = list(dict.fromkeys(candidates[index]))

    integer_literal = (
        r'[-+]?\s*(?:0[xX][0-9A-Fa-f]+|[0-9]+)(?:[uUlL]{0,3})'
    )
    floating_literal = (
        r'[-+]?\s*(?:(?:[0-9]+\.[0-9]*|\.[0-9]+)'
        r'(?:[eE][-+]?[0-9]+)?|[0-9]+[eE][-+]?[0-9]+)[fFlL]?'
    )
    literal = rf'(?:NULL|{floating_literal}|{integer_literal})'

    def parse_literal(source):
        normalized = re.sub(r'\s+', '', source or '')
        if normalized == 'NULL':
            return 0
        if '.' in normalized or 'e' in normalized.casefold():
            normalized = re.sub(r'[fFlL]$', '', normalized)
            try:
                value = float(normalized)
            except (TypeError, ValueError, OverflowError):
                return None
            return value if value == value and abs(value) <= LONG_MAX else None
        normalized = re.sub(r'[uUlL]+$', '', normalized)
        try:
            value = int(normalized, 0)
        except (TypeError, ValueError):
            return None
        return value if -LONG_MAX - 1 <= value <= _ULONG_MAX else None

    def add_candidate(index, value, *, prefer=True):
        if type(value) not in {int, float}:
            return
        kind = control_kind(effective_types[index])
        if type(value) is float and not _type_is_nonintegral(
                effective_types[index]):
            return
        if kind == 'pointer' and value not in {0, 1}:
            return
        if index in bound_indexes and (
                type(value) is not int or not 1 <= value <= 256):
            return
        if value not in candidates[index]:
            candidates[index].append(value)
        if prefer:
            preferred[index] = value

    adjacent = {
        '<': -1,
        '<=': 1,
        '>': 1,
        '>=': -1,
    }
    reverse_operator = {
        '<': '>',
        '<=': '>=',
        '>': '<',
        '>=': '<=',
        '==': '==',
        '!=': '!=',
    }

    for index in control_indexes:
        name = params[index][1]
        if not name:
            continue
        escaped = re.escape(name)
        for match in re.finditer(
                rf'\b{escaped}\b\s*(==|!=|<=|>=|<|>)\s*({literal})',
                body):
            operator, source = match.groups()
            value = parse_literal(source)
            if value is None:
                continue
            add_candidate(index, value)
            if (control_kind(effective_types[index]) == 'numeric'
                    and operator in adjacent):
                add_candidate(
                    index,
                    value + adjacent[operator],
                    prefer=False,
                )
        for match in re.finditer(
                rf'({literal})\s*(==|!=|<=|>=|<|>)\s*\b{escaped}\b',
                body):
            source, operator = match.groups()
            value = parse_literal(source)
            if value is None:
                continue
            add_candidate(index, value)
            normalized_operator = reverse_operator[operator]
            if (control_kind(effective_types[index]) == 'numeric'
                    and normalized_operator in adjacent):
                add_candidate(
                    index,
                    value + adjacent[normalized_operator],
                    prefer=False,
                )
        for match in re.finditer(
                rf'\b{escaped}\b\s*&\s*({integer_literal})', body):
            mask = parse_literal(match.group(1))
            if type(mask) is int:
                add_candidate(index, mask)
        for match in re.finditer(
                rf'\b{escaped}\b\s*%\s*({integer_literal})\s*'
                rf'(?:==|!=)\s*({integer_literal})', body):
            modulus = parse_literal(match.group(1))
            remainder = parse_literal(match.group(2))
            if type(modulus) is int and type(remainder) is int and modulus:
                add_candidate(index, remainder)
                add_candidate(index, remainder + abs(modulus), prefer=False)
        if re.search(rf'\bswitch\s*\(\s*{escaped}\s*\)', body):
            for case in re.finditer(rf'\bcase\s+({literal})\s*:', body):
                add_candidate(index, parse_literal(case.group(1)))
    for array_name, indexes in array_bounds.items():
        for match in re.finditer(
                rf'\b{re.escape(array_name)}\b\s*\[\s*({literal})\s*\]',
                body):
            extent = parse_literal(match.group(1))
            if extent is None or not 0 <= extent < 256:
                continue
            for index in indexes & set(control_indexes):
                add_candidate(index, extent + 1)

    rows = [baseline]
    emitted = {baseline}
    truncated = False

    def offer(overrides):
        nonlocal truncated
        profile = list(values)
        for index, value in overrides.items():
            profile[index] = value
        profile = tuple(profile)
        if profile in emitted:
            return True
        if len(rows) >= _MAX_DIVISION_VALUE_PROFILES:
            truncated = True
            return False
        emitted.add(profile)
        rows.append(profile)
        return True

    # Lead with both truth polarities and every observed comparison constant.
    offer({
        index: (1 if index in bound_indexes else 0)
        for index in control_indexes
    })
    if preferred:
        offer({
            index: preferred.get(index, baseline[index])
            for index in control_indexes
        })
    for index in control_indexes:
        for value in candidates[index]:
            if not offer({index: value}):
                return _DivisionValueProfiles(
                    rows, truncated=True, coverage_gaps=coverage_gaps
                )

    # Complete Boolean/VLA-small Cartesian coverage when it fits.
    boolean_candidates = [
        ([1, 2] if index in bound_indexes else [0, 1])
        for index in control_indexes
    ]
    for combination in itertools.product(*boolean_candidates):
        if not offer(dict(zip(control_indexes, combination))):
            return _DivisionValueProfiles(
                rows, truncated=True, coverage_gaps=coverage_gaps
            )

    # Source-observed constants may interact across multiple selectors.
    for combination in itertools.product(*(
            candidates[index] for index in control_indexes)):
        if not offer(dict(zip(control_indexes, combination))):
            return _DivisionValueProfiles(
                rows, truncated=True, coverage_gaps=coverage_gaps
            )
    return _DivisionValueProfiles(
        rows, truncated=truncated, coverage_gaps=coverage_gaps
    )


def _render_division_input(
        ret, params, fn, values, key, *, source_code='',
        protected_indexes=()):
    """Render one semantic division tuple with type-correct neutral fixtures."""
    declarations = []
    args = []
    display = []
    protected = {
        index for index in protected_indexes
        if isinstance(index, int) and 0 <= index < len(params)
    }
    scalar_values = {
        name: value
        for (param_type, name), value in zip(params, values)
        if name and '*' not in param_type and '[' not in param_type
    }
    for index, ((param_type, param_name), value) in enumerate(zip(params, values)):
        display.append(_exact_boundary_literal(value))
        if index in protected:
            args.append(_exact_boundary_literal(value))
            continue
        rendered = _neutral_division_argument(
            param_type,
            index,
            scalar_values=scalar_values,
            neutral_value=value,
            param_name=param_name,
            source_code=source_code,
            fn=fn,
        )
        if rendered is None:
            return None
        declaration, expression = rendered
        if declaration:
            declarations.append(declaration)
        args.append(expression)
    body = ' '.join(declarations + [_consume(ret, f'{fn}({",".join(args)})')])
    return '(' + ', '.join(display) + ')', '{ ' + body + ' }'


def _has_unary_negative_edge_surface(code, params, fn):
    """Whether the selected unary target visibly negates its sole argument."""
    if len(params) != 1 or not params[0][1]:
        return False
    located = _find_function_definition(code or '', fn)
    if located is None:
        return False
    body = located['blanked'][
        located['body_open'] + 1:located['body_close']
    ]
    name = re.escape(params[0][1])
    cast_pattern = _SIMPLE_INTEGER_CAST_RE.pattern
    casts = r'(?:' + cast_pattern + r'\s*)*'
    # Accept semantically transparent unary-plus/parenthesis layers such as
    # ``-+x`` and ``-(+x)``. This is intentionally conservative: runtime
    # evidence below must still be an exact signed-minimum negation class.
    operand = (
        r'(?:(?:\(\s*)|(?:\+\s*)|(?:' + cast_pattern + r'\s*))*'
        + r'\b' + name + r'\b'
    )
    unary_prefix = r'(?:\breturn\b|[({=,:?;!~+*/%&|^<>])\s*'
    if re.search(unary_prefix + r'-\s*' + operand, body):
        return True
    if re.search(
            r'\b(?:(?:__builtin_)?(?:abs|labs|llabs)|imaxabs)\s*\(\s*'
            + casts
            + r'\b' + name + r'\b', body):
        return True
    if re.search(r'\b0(?:[uUlL]*)\s*-\s*' + operand, body):
        return True
    if re.search(
            operand + r'\s*\*\s*(?:\(\s*)*-\s*1\b'
            r'|(?:\(\s*)*-\s*1\b\s*\*\s*' + operand,
            body):
        return True
    return False


def _gen_inputs(
        ret, params, fn, division_priority_pairs=(), *,
        include_constant_division_fallback=False,
        division_types=None, source_code=None, include_negative_edges=True,
        include_division_edges=True):
    types = [t for t, _ in params]
    edge_types = list(division_types) if division_types is not None else types

    def intarr(t):
        return '*' in t and re.search(r'\bint\b', t) and 'char' not in t

    def sz(t):
        return '*' not in t and '[' not in t and re.search(r'\b(size_t|unsigned|int|long)\b', t)

    legacy = []
    if len(params) == 1 and _is_scalar_int(types[0]):                       # single scalar-int: amplifying + INT_MIN
        for b in _AMP:                                                       # 46341 (mul), 13 (factorial), 1291 (cube)…
            legacy.append((str(b), _VAL2KEY.get(b), '{ %s }' % _consume(ret, f'{fn}({b})')))
        # codex HIGH: a `long`-typed single-scalar function also gets the long-moderate boundaries (√LONG_MAX
        # class), suffixed `L` so the literal is a valid long constant (3037000500 > INT_MAX as a bare int).
        # The parameter, not the return type, controls whether this argument is
        # representable. A long-returning function with an int parameter must
        # never receive an implementation-defined out-of-range conversion.
        if _is_long_scalar(types[0]):
            for b in _AMP_LONG:
                legacy.append((f'{b}L', _VAL2KEY.get(b), '{ %s }' % _consume(ret, f'{fn}({b}L)')))
        if include_negative_edges:
            for b in _NEG_EDGES:
                key = _NEG_VAL2KEY[b]
                if (key == ('long', 'neg')
                        and not _is_signed_long_scalar(types[0])):
                    continue
                literal = _negative_edge_literal(b, key)
                legacy.append((
                    literal,
                    key,
                    '{ %s }' % _consume(ret, f'{fn}({literal})'),
                ))
    elif len(params) >= 2 and all(_is_scalar_int(t) for t in types):        # multi scalar-int: BALANCED-moderate
        # Feed all args at each amplifying boundary (k-th root of MAX, k=2..arity, plus the named amplifying
        # candidates). A PRODUCT of args overflows at one of these moderate points -> fires; a SUM never does
        # (arity * boundary << INT_MAX) -> additive functions admit by construction. No extreme (INT_MAX) feed.
        n = len(params)
        pts = ({int(INT_MAX ** (1.0 / k)) + 1 for k in range(2, n + 1)}
               | set(_AMP))
        # M1 (2026-07-12 audit): the single-scalar path was type-aware, but the
        # multi-scalar path still stopped at the int boundary.  That let
        # ``long mul_long(long, long)`` miss 3037000500^2 even though rule-9
        # advertises that exact moderate boundary.  Include the long battery
        # for long-typed parameters; suffix only those arguments with L and
        # keep narrower parameters at a representable neutral value.
        for V in sorted(pts)[:70]:
            args = [str(V)] * n
            desc = '(' + ', '.join(args) + ')'
            legacy.append((desc, _VAL2KEY.get(V) or ('int', 'mul'),
                           '{ %s }' % _consume(ret, f'{fn}(%s)' % ",".join(args))))
        if any(_is_long_scalar(t) for t in types):
            for V in _AMP_LONG:
                args = [
                    f'{V}L' if _is_long_scalar(t) else '1'
                    for t in types
                ]
                desc = '(' + ', '.join(args) + ')'
                legacy.append((
                    desc,
                    _VAL2KEY.get(V) or ('long', 'mul'),
                    '{ %s }' % _consume(
                        ret, f'{fn}(%s)' % ",".join(args)),
                ))
    elif len(params) == 2 and intarr(types[0]) and sz(types[1]):            # (const) int* + len
        # ACCUMULATION is amplification: many MODERATE elements sum/multiply past MAX -> a defect (fails on
        # normal data). The element magnitudes are DERIVED FROM THE SHARED TAXONOMY (the S9 single-source-of-
        # truth property), never forked literals: the ('int','mul') boundary (a 2-element product/square just
        # overflows int) and an element sized off the ('int','add') boundary (k of them sum just past INT_MAX).
        # If a taxonomy boundary is ever recomputed, these candidates follow it -> GEN and GATE cannot drift.
        mul_b = RESULT_OVERFLOW_BOUNDARIES[("int", "mul")]                 # 46341: n*n just overflows int
        sum_elem = RESULT_OVERFLOW_BOUNDARIES[("int", "add")] // 2 + 1     # ln of these sum just past INT_MAX
        for elem, key, ln in [(sum_elem, ("int", "add"), 3), (mul_b, ("int", "mul"), 2)]:
            init = "{%s}" % ",".join([str(elem)] * ln)
            legacy.append((init, key, '{ const int _a[]=%s; %s }' % (init, _consume(ret, f'{fn}(_a,%d)' % ln))))

    # Target-reachable helpers may transform a caller input before an
    # amplifying operation. Lead with the exact inverse witness (for example,
    # ``q(46342)`` when ``q(x)`` calls a squaring helper with ``x - 1``).
    # Runtime UBSan evidence remains the only conviction authority.
    priority_legacy = []
    if (len(edge_types) == len(params)
            and all(_is_scalar_int(param_type) for param_type in edge_types)):
        for item in getattr(division_priority_pairs, 'legacy_inputs', ()):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                continue
            values, key = item
            if (not isinstance(values, (tuple, list))
                    or len(values) != len(params)
                    or any(type(value) is not int for value in values)):
                continue
            literals = [
                _exact_input_literal(value, param_type)
                for value, param_type in zip(values, edge_types)
            ]
            desc = (
                literals[0] if len(literals) == 1
                else '(' + ', '.join(literals) + ')'
            )
            row = (
                desc,
                key,
                '{ ' + _consume(ret, f'{fn}({",".join(literals)})') + ' }',
            )
            if row not in priority_legacy:
                priority_legacy.append(row)
    if priority_legacy:
        priority_blocks = {row[2] for row in priority_legacy}
        legacy = priority_legacy + [
            row for row in legacy if row[2] not in priority_blocks
        ]

    # The caller already excludes division execution when its source analysis
    # finds no reachable division. Do not charge unused rows against coverage.
    if not include_division_edges:
        return _GeneratedInputs(legacy)

    # MIN / -1 is an ordered pair boundary, not a scalar magnitude. Emit it
    # independently of the balanced-magnitude type gate so promoted signed
    # char/short denominators remain reachable. Each row is a separate process
    # selector case: combining calls in one process would let an unrelated
    # earlier UBSan abort prevent a later exact MIN/-1 case from executing.
    division = []
    generation_gaps = []
    division_capacity_reached = False
    source_role_indexes = {
        index
        for role in division_priority_pairs
        if isinstance(role, (tuple, list)) and len(role) >= 2
        for index in role[:2]
        if isinstance(index, int) and 0 <= index < len(params)
    }
    for values, key, numerator_index, denominator_index in _division_edge_tuples(
            edge_types,
            division_priority_pairs,
            include_constant_fallback=include_constant_division_fallback,
            include_role_metadata=True,
    ):
        profiles = _division_value_profiles(
            params,
            values,
            source_code or '',
            fn,
            protected_indexes=(
                source_role_indexes | {numerator_index, denominator_index}
            ),
            resolved_param_types=edge_types,
            has_division_surface=include_constant_division_fallback,
        )
        if profiles.truncated:
            generation_gaps.append('division control profiles truncated')
        generation_gaps.extend(profiles.coverage_gaps)
        for profiled_values in profiles:
            rendered = _render_division_input(
                ret,
                params,
                fn,
                profiled_values,
                key,
                source_code=source_code or '',
                protected_indexes=(
                    source_role_indexes
                    | {numerator_index, denominator_index}
                ),
            )
            if rendered is None:
                generation_gaps.append(
                    'division control profile could not be rendered'
                )
                continue
            desc, block = rendered
            division.append((desc, key, block))
            if len(division) >= _MAX_DIVISION_PAIR_CASES:
                division_capacity_reached = True
                break
        if len(division) >= _MAX_DIVISION_PAIR_CASES:
            break
    if division_capacity_reached:
        generation_gaps.append('division probe row capacity reached')
    # Exact MIN/-1 rows lead. A hanging legacy diagonal must not consume the
    # bounded probe window before the source-observed division pair executes.
    return _GeneratedInputs(
        division + legacy,
        coverage_gaps=generation_gaps,
    )


def _target_names(code, signature):
    try:
        from src.verification.engine import (
            _C_KEYWORDS,
            _FUNC_DEF_NAME,
        )
        stripped = _macro_analysis_source(code)
        stripped = re.sub(
            r'(?m)^[^\S\n]*#[^\n]*',
            lambda match: ' ' * len(match.group(0)),
            stripped,
        )
        all_names = [
            m.group(1) for m in _FUNC_DEF_NAME.finditer(stripped)
            if m.group(1) not in _C_KEYWORDS
        ]
    except Exception:
        stripped = code or ""
        all_names = [
            m.group(1)
            for m in re.finditer(r'\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*\{',
                                 stripped)
        ]
    if signature is None:
        return all_names
    if isinstance(signature, (list, tuple, set)):
        wanted = {str(s) for s in signature}
    else:
        m = re.search(r'\b([A-Za-z_]\w*)\s*(?:\(|$)', str(signature).strip())
        wanted = {m.group(1)} if m else set()
    return [name for name in all_names if name in wanted]


# Head-only byte cap for the verifier-less probe path (the engine owns the cap when a verifier is
# supplied; this mirrors VerificationEngine._STD*_CAP_BYTES). A fired UBSan trap is emitted in the
# first bytes of stderr, so a HEAD cap never weakens a real finding.
_PROBE_CAP_BYTES = 4 * 1024 * 1024


def _sigkill_group(proc):
    """SIGKILL the probe's whole process group (spawned start_new_session=True), falling back to the
    child. Best-effort, never raises."""
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.kill()
        except OSError:
            pass


def _local_capped_communicate(proc, timeout):
    """Verifier-less capped drain (mirrors VerificationEngine._communicate_capped): HARD per-stream
    byte cap + overall timeout, SIGKILL the group the instant a cap/timeout trips so a flooding probe
    can't buffer unbounded into the worker, reap, return (stdout, stderr, timed_out, oversized)."""
    sel = selectors.DefaultSelector()
    bufs = {}
    for stream, tag in ((proc.stdout, "out"), (proc.stderr, "err")):
        if stream is not None:
            sel.register(stream, selectors.EVENT_READ, tag)
            bufs[tag] = bytearray()
    oversized = False
    timed_out = False
    deadline = time.monotonic() + timeout
    open_streams = len(bufs)
    try:
        while open_streams > 0 and not oversized:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                timed_out = True
                break
            events = sel.select(timeout=remaining)
            if not events:
                timed_out = True
                break
            for key, _mask in events:
                tag = key.data
                try:
                    chunk = os.read(key.fileobj.fileno(), 65536)
                except OSError:
                    chunk = b""
                if not chunk:                          # EOF on this stream
                    sel.unregister(key.fileobj)
                    open_streams -= 1
                    continue
                buf = bufs[tag]
                if len(buf) < _PROBE_CAP_BYTES:
                    buf.extend(chunk[: _PROBE_CAP_BYTES - len(buf)])
                if len(buf) >= _PROBE_CAP_BYTES:
                    oversized = True
    finally:
        sel.close()
    if oversized or timed_out:
        _sigkill_group(proc)
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        _sigkill_group(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
    out = bytes(bufs.get("out", b"")).decode("utf-8", "replace")
    err = bytes(bufs.get("err", b"")).decode("utf-8", "replace")
    return out, err, timed_out, oversized


def _capped_communicate(
        cmd, timeout, verifier, cwd, env=None, executable=None):
    """Spawn cmd and drain stdout/stderr with a HARD byte cap so a probe binary that floods only under
    the F6 forced-edge harness can't buffer unbounded into the validation worker (codex F1). Returns
    (stdout, stderr, returncode, timed_out, oversized) or None if the process can't be spawned. Uses
    the engine's capped reader (VerificationEngine._communicate_capped, the SSOT) when a verifier is
    supplied; otherwise a local reader with identical head-only semantics. Reads RAW bytes (no text=)
    so an unbounded utf-8 decode of a flooding candidate is never the OOM sink. `env` (teamwork audit
    1.1) sets the RUN environment — used to point UBSan at a suppression-proof log_path fd; None
    inherits the parent env (the prior behaviour)."""
    try:
        proc = subprocess.Popen(cmd, executable=executable,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                cwd=cwd, start_new_session=True, env=env)
    except (subprocess.SubprocessError, OSError):
        return None
    try:
        if verifier is not None:
            out, err, timed_out, oversized = verifier._communicate_capped(proc, timeout)
        else:
            out, err, timed_out, oversized = _local_capped_communicate(proc, timeout)
    except (subprocess.SubprocessError, OSError):
        _sigkill_group(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        return None
    except BaseException:
        _sigkill_group(proc)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        raise
    return out, err, proc.returncode, timed_out, oversized


def _read_ubsan_logs(log_prefix):
    """Read back UBSan's log_path diagnostic file(s) (UBSAN_OPTIONS=log_path=<prefix> makes UBSan open
    its OWN fd to <prefix>.<pid> and write the trap there). Suppression-proof (teamwork audit 1.1): a
    candidate that closes/redirects fd 2 (freopen("/dev/null",stderr) / close(2) / dup2) BEFORE the
    overflow cannot blackhole this fd, so the diagnostic survives even when the captured stderr is
    empty. Best-effort + head-capped — any read error returns what was gathered so F6 stays fail-open
    on its OWN instrumentation faults (never a hard reject from a log it couldn't read)."""
    chunks = []
    for path in glob.glob(glob.escape(log_prefix) + ".*"):
        try:
            with open(path, "r", errors="replace") as f:
                chunks.append(f.read(_PROBE_CAP_BYTES))
        except OSError:
            pass
    return "\n".join(chunks)


# --- Closure (B): in-flight FIFO capture of the UBSan diagnostic (sp threads 9e40c6e0 / a9b7d458) ------------
# The plain-file log_path backstop (above) survives to readback -- so a same-uid candidate can defeat it three
# ways: (1) DELETE-after-write (unlink/truncate), (2) DENY-READ-after-write (chmod/chown), (3) REDIRECT-before-
# write (pre-plant the path as a symlink->/dev/null in a constructor). Closure (A) source-screens (1)+(2) on the
# literal path; a FIFO closes ALL THREE by construction:
#   - We pre-create a named pipe at the log path and hold its READ end open across the run. UBSan writes the
#     diagnostic INTO the pipe; the bytes land in the kernel pipe buffer, already consumed out of the candidate's
#     reach -- unlink/chmod of the path AFTERWARD cannot recall them (closes 1+2).
#   - The parent dir is created 0755 owned by US; the candidate (uid 65534) gets WRITE on each fifo (0622) but NOT
#     on the dir, so it can neither unlink our fifo nor plant a symlink in its place (closes 3). mkfifo is
#     inherently O_EXCL (EEXIST on a pre-existing path) and we fstat-verify S_ISFIFO + st_uid==ours before
#     trusting it, so a pre-planted fifo/symlink cannot hijack the capture (sp's O_EXCL/S_ISFIFO guard).
# A finite PID set is sound only for fixed process topology: ``pids-limit``
# bounds concurrent tasks, not numeric PID allocation. ``forced_edge_audit``
# therefore fails closed before process creation. Threads remain supported:
# UBSan's ``log_path`` suffix is the process TGID, not each worker TID.
# GNU timeout remains PID 1 and the candidate process its child.
# Linux is authoritative; non-Linux hosts retain the plain-file backstop unless
# STRICT_C_F6_FIFO explicitly opts in.
def _f6_fifo_enabled():
    configured = os.environ.get("STRICT_C_F6_FIFO", "").strip().lower()
    if configured in {"0", "false", "no", "off"}:
        return False
    if configured in {"1", "true", "yes", "on"}:
        return True
    # Linux is the authoritative strict-C oracle lane. Its bind-mounted FIFO
    # path is calibrated and keeps sanitizer bytes harness-owned in flight.
    return sys.platform.startswith('linux')


def _f6_external_tracer_enabled():
    """Whether probes require the diagnostic out-of-process marker tracer."""
    configured = os.environ.get(
        "STRICT_C_F6_EXTERNAL_TRACER", ""
    ).strip().lower()
    return configured in {"1", "true", "yes", "on"}


_F6_SHSTK_GLIBC_TUNABLES = "glibc.cpu.hwcaps=SHSTK"


_F6_FIFO_PID_CANDIDATES = range(1, 129)


def _prepare_fifo_logs(base_dir, pid_candidates):
    """Create owned capture FIFOs for bounded container PID candidates."""
    logdir = os.path.join(base_dir, "ubsanlog")
    fifos = []
    read_fds = []
    try:
        if os.path.lexists(logdir):
            shutil.rmtree(logdir, ignore_errors=True)
        os.makedirs(logdir, mode=0o755)
        os.chmod(logdir, 0o755)
        for pid in pid_candidates:
            if not isinstance(pid, int) or isinstance(pid, bool) or pid < 1:
                raise OSError("invalid FIFO PID candidate")
            fifo = os.path.join(logdir, f"ubsan.{pid}")
            os.mkfifo(fifo, 0o622)
            os.chmod(fifo, 0o622)
            st = os.lstat(fifo)
            if not stat.S_ISFIFO(st.st_mode) or st.st_uid != os.getuid():
                raise OSError("fifo verify failed: not a FIFO we own")
            read_fds.append(os.open(fifo, os.O_RDONLY | os.O_NONBLOCK))
            fifos.append(fifo)
    except OSError:
        for read_fd in read_fds:
            try:
                os.close(read_fd)
            except OSError:
                pass
        shutil.rmtree(logdir, ignore_errors=True)
        return (None, [], [])
    return (logdir, fifos, read_fds)


def _prepare_fifo_log(base_dir):
    """Create the legacy PID-1 FIFO used by direct closure unit tests.

    Returns (logdir, fifo_path, read_fd) on success, or (None, None, None) on ANY fault -- the caller
    then falls back to the abort_on_error rc signal, exactly like the plain-dir path's mkdir-fault
    fallback (fail-open on our OWN instrumentation, never a spurious reject). The read fd is opened
    O_RDONLY|O_NONBLOCK BEFORE the container runs so (a) it returns immediately with no writer yet and
    (b) a reader is present, so UBSan's O_WRONLY open on the fifo does not block the container."""
    logdir, fifos, read_fds = _prepare_fifo_logs(base_dir, (1,))
    if not read_fds:
        return (None, None, None)
    return (logdir, fifos[0], read_fds[0])


def _drain_fifo(read_fd, cap=_PROBE_CAP_BYTES):
    """Read up to `cap` bytes buffered in the FIFO. Non-blocking: stops on EAGAIN (no more buffered)
    or EOF (all writers closed). A consumed byte is in harness memory and cannot be un-written -- that
    is the closure-(B) property. Any read fault returns what was gathered (fail-open on our own I/O)."""
    chunks = []
    total = 0
    try:
        while total < cap:
            try:
                b = os.read(read_fd, min(65536, cap - total))
            except OSError as e:
                if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                    break
                raise
            if not b:
                break
            chunks.append(b)
            total += len(b)
    except OSError:
        pass
    return b"".join(chunks).decode("utf-8", "replace")


def _drain_fifos(read_fds, cap=_PROBE_CAP_BYTES):
    """Drain a PID FIFO set under one aggregate byte cap."""
    chunks = []
    remaining = cap
    for read_fd in read_fds:
        if remaining <= 0:
            break
        chunk = _drain_fifo(read_fd, cap=remaining)
        chunks.append(chunk)
        remaining -= len(chunk.encode("utf-8", "replace"))
    return "".join(chunks)


def _run_probe_binary(binary, in_container, verifier, *, allow_sigfpe=False,
                      timeout_cap=None, force_plain_log=False,
                      cleanup_reserve=0.0,
                      require_seccomp_launcher=False,
                      launcher_path=None,
                      external_trace=None):
    # F6 stays fail-open on its OWN instrumentation errors. A candidate that floods stdout/stderr only
    # under the forced-edge harness must NOT buffer unbounded into the validation worker (codex F1):
    # drain through a HARD byte cap (the engine's _communicate_capped when a verifier is supplied, else
    # a local capped reader). Oversized output and infrastructure timeouts stay
    # inconclusive. A candidate that receives the normal execution window and
    # still times out is marked separately so an exact valid division row
    # cannot evade the gate by looping. A real UBSan trap is in the first stderr
    # bytes, so the head cap cannot hide a genuine finding.
    if (not isinstance(cleanup_reserve, (int, float))
            or not 0.0 <= cleanup_reserve < float("inf")):
        return None
    cleanup_reserve = float(cleanup_reserve)
    started = time.monotonic()
    if launcher_path is None:
        if require_seccomp_launcher:
            return None
        launcher = None
        has_seccomp_launcher = False
    elif not isinstance(launcher_path, str) or not os.path.isabs(launcher_path):
        return None
    else:
        launcher = launcher_path
        try:
            launcher_info = os.lstat(launcher)
            has_seccomp_launcher = (
                stat.S_ISREG(launcher_info.st_mode)
                and launcher_info.st_nlink == 1
                and bool(launcher_info.st_mode & 0o111)
            )
        except OSError:
            has_seccomp_launcher = False
        if not has_seccomp_launcher:
            return None
    if require_seccomp_launcher and not has_seccomp_launcher:
        return None
    trace_enabled = isinstance(external_trace, dict)
    if trace_enabled:
        tracer = external_trace.get("tracer")
        addresses = tuple(external_trace.get("addresses", ()))
        if (
            not has_seccomp_launcher
            or not isinstance(tracer, str)
            or not os.path.isfile(tracer)
            or len(addresses) != 5
            or not all(
                isinstance(value, str)
                and re.fullmatch(r"[0-9A-Fa-f]+", value)
                for value in addresses
            )
        ):
            return None
    if verifier is not None and (in_container or verifier.container_mode):
        docker = getattr(verifier, "_verdict_toolchain")()[0] == "container"
        if not docker:
            return None
        if (timeout_cap is not None
                and timeout_cap - (time.monotonic() - started)
                <= cleanup_reserve):
            return None
        # teamwork audit 1.1 + net-new HIGH (2026-07-01 validation-methods audit): abort_on_error=1 turns an
        # fd-2-suppressed forced-boundary trap into a SIGABRT the candidate can't swallow by closing fd 2 --
        # BUT a candidate that installs a SIGABRT handler and _exit(0)s (or otherwise reaps the abort to rc 0)
        # would still evade the RETURNCODE signal, and with fd 2 closed the stderr string is empty too ->
        # falsely ADMIT. log_path is the suppression-proof PRIMARY: UBSan opens its OWN fd to <prefix>.<pid>
        # and writes the diagnostic there BEFORE it calls abort(), so the trap survives on disk regardless of
        # the final exit code or any signal handler. The host path (below) already does this; the container
        # path historically could not (an --read-only rootfs / ephemeral tmpfs log isn't bind-mounted out).
        # Fix: mount a chmod-777 host logdir rw (the same unprivileged-write pattern the build path uses for
        # its .o's -- uid 65534 writes into the bind-mount) and read it back after the container reaps.
        # Closure (B) opt-in: harness-owned FIFOs at fixed-process-topology PID paths capture diagnostics IN-FLIGHT,
        # closing the delete/deny-read/redirect classes the plain-file backstop leaves open. Process creation is
        # screened before this path; supported CLONE_THREAD workers share the candidate TGID/log suffix.
        # GNU timeout is PID 1 and the candidate process is its child.
        # Default ON only on the authoritative Linux lane. Non-Linux hosts keep
        # the plain-file backstop unless STRICT_C_F6_FIFO explicitly opts in.
        use_fifo = False
        read_fds = []
        logdir = None
        container_name = "f6fifo_" + re.sub(
            r"[^A-Za-z0-9_.-]",
            "_",
            os.path.basename(os.path.dirname(binary)),
        )[:96] + f"_{os.getpid()}"
        container_reaped = False
        if not force_plain_log and _f6_fifo_enabled():
            fdir, _fifos, read_fds = _prepare_fifo_logs(
                os.path.dirname(binary), _F6_FIFO_PID_CANDIDATES
            )
            if fdir is not None:
                use_fifo, logdir = True, fdir      # candidate can WRITE the 0622 fifo but not the 0755 dir
                # The container must be reapable by name on an outer timeout -- _capped_communicate SIGKILLs
                # the docker CLIENT, which does NOT stop the container. Give it a unique --name and
                # _docker_kill it in `finally` (best-effort, bounded) so a runaway app can't orphan a container.
        if not use_fifo:
            logdir = os.path.join(
                os.path.dirname(binary),
                "ubsanlog_plain" if force_plain_log else "ubsanlog",
            )
            try:
                os.makedirs(logdir, exist_ok=True)
                os.chmod(logdir, 0o777)   # uid 65534 (nobody) must be able to create UBSan's log file here
                for stale in glob.glob(glob.escape(os.path.join(logdir, "ubsan")) + ".*"):
                    os.unlink(stale)      # only read back logs from THIS run, never a reused-dir remnant
            except OSError:
                logdir = None             # fail-open on our OWN mkdir fault: keep the abort_on_error rc signal
        try:
            ubsan_opts = "abort_on_error=1"
            owner_args = getattr(verifier, "_docker_owner_args", lambda: [])()
            cmd = (["docker", "run", "--name", container_name,
                    "--rm", "--pull=never"] + owner_args
                   + verifier._HARDENED_ISOLATION_FLAGS
                   + [f"--memory={verifier.exec_memory}", f"--cpus={verifier.exec_cpus}", "--pids-limit=128"])
            if logdir is not None:
                cmd += ["-v", f"{logdir}:/sbxlog:rw"]
                ubsan_opts += ":log_path=/sbxlog/ubsan"
            cmd += ["-e", "UBSAN_OPTIONS=" + ubsan_opts,
                    "-e", "LSAN_OPTIONS=detect_leaks=0",
                    "-v", f"{binary}:/sbx/app:ro"]
            if trace_enabled:
                cmd += [
                    "-e",
                    "GLIBC_TUNABLES=" + _F6_SHSTK_GLIBC_TUNABLES,
                ]
            if has_seccomp_launcher:
                cmd += [
                    "-v",
                    f"{launcher}:/sbx/f6_seccomp_launcher:ro",
                ]
            if trace_enabled:
                cmd += [
                    "-v",
                    f"{tracer}:/sbx/f6_external_tracer:ro",
                ]
            cmd.append(verifier.container_image)
            app_command = (
                [
                    "/sbx/f6_external_tracer",
                    *addresses,
                    "/sbx/f6_seccomp_launcher",
                    "/sbx/app",
                ]
                if trace_enabled
                else (
                    ["/sbx/f6_seccomp_launcher", "/sbx/app"]
                    if has_seccomp_launcher else ["/sbx/app"]
                )
            )
            cmd += [
                "timeout", "-s", "KILL", str(verifier.exec_timeout),
                *app_command,
            ]
            outer_timeout = verifier.docker_timeout
            if use_fifo:
                outer_timeout = min(
                    outer_timeout, verifier.exec_timeout + 3
                )
            if timeout_cap is not None:
                remaining = timeout_cap - (time.monotonic() - started)
                run_budget = remaining - cleanup_reserve
                if run_budget <= 0:
                    return None
                outer_timeout = min(outer_timeout, run_budget)
            result = _capped_communicate(cmd, outer_timeout, verifier, None)
            if result is None:
                return None
            stdout, stderr, returncode, timed_out, oversized = result
            if (not timed_out and not oversized
                    and returncode not in (125, 126, 127)):
                # `docker run` is attached and carries `--rm`: a completed
                # client means the container exited and Docker removed it.
                # Avoid a redundant `docker rm -f` subprocess on every clean
                # probe. Timeout/oversize paths still require named cleanup.
                container_reaped = True
            if timed_out and use_fifo:
                # Kill the named runaway, then re-probe through the plain-log
                # backstop. A second completed rc124/137 is candidate evidence;
                # repeated Docker failure stays inconclusive.
                cleanup_timeout = 15.0
                if timeout_cap is not None:
                    cleanup_timeout = max(
                        0.01, min(15.0, timeout_cap - (time.monotonic() - started))
                    )
                verifier._docker_kill(container_name, timeout=cleanup_timeout)
                container_reaped = True
                remaining = None
                if timeout_cap is not None:
                    remaining = max(
                        0.0, timeout_cap - (time.monotonic() - started)
                    )
                return _run_probe_binary(
                    binary,
                    in_container,
                    verifier,
                    allow_sigfpe=allow_sigfpe,
                    timeout_cap=remaining,
                    force_plain_log=True,
                    cleanup_reserve=cleanup_reserve,
                    require_seccomp_launcher=require_seccomp_launcher,
                    launcher_path=launcher_path,
                    external_trace=external_trace,
                )
            if timed_out or oversized:
                return None
            sanitizer_log = ''
            if use_fifo:
                # Drain every fixed-topology PID pipe under one cap. Bytes
                # already in kernel buffers are out of candidate reach.
                sanitizer_log = _drain_fifos(read_fds)
            elif logdir is not None:
                # Merge the suppression-proof log back into stderr so the existing _ubsan_runtime_error decision
                # sees a trap that UBSan diverted to its log fd -- catching rc-0 signal-handler evasions too.
                sanitizer_log = _read_ubsan_logs(os.path.join(logdir, "ubsan"))
            run = subprocess.CompletedProcess(
                cmd, returncode, stdout, stderr + sanitizer_log
            )
            run.cmodels_external_trace_marker_authenticated = bool(
                trace_enabled and returncode in (
                    _F6_COMPLETION_EXIT,
                    _F6_THREADED_COMPLETION_EXIT,
                )
            )
            run.cmodels_external_trace_threads_observed = bool(
                trace_enabled and returncode in (
                    _F6_THREADED_COMPLETION_EXIT,
                    _F6_THREADED_ABORT_EXIT,
                    _F6_THREADED_SIGFPE_EXIT,
                    _F6_THREADED_INCONCLUSIVE_EXIT,
                )
            )
            run.cmodels_external_trace_threaded_marker_authenticated = bool(
                trace_enabled
                and returncode == _F6_THREADED_COMPLETION_EXIT
            )
            # Keep candidate stderr separate from harness-owned sanitizer
            # evidence. Candidate text may imitate a source-located UBSan line;
            # only the private log can authorize that verdict.
            run.cmodels_ubsan_log = sanitizer_log
            if run.returncode in (124, 137):
                if trace_enabled:
                    # A tracee can stop or SIGKILL its supervisor. The outer
                    # status then cannot distinguish candidate behavior from
                    # lost attestation, so it is never arithmetic evidence.
                    return None
                # GNU timeout wrapped only /sbx/app. Docker completed, so this
                # is candidate execution evidence, not daemon/outer-timeout
                # infrastructure failure. Mark it before parsing candidate-
                # controlled stderr so a fake diagnostic cannot mask the hang.
                run.cmodels_candidate_timeout = True
                return run
            if _ubsan_runtime_error(run.stderr):
                return run
            # SIGABRT(6) ONLY -> the UBSan abort forced above (timed_out already returned None just before).
            # Scoped TIGHTLY, NOT a blanket non-zero (ledger #17: infra kills 124/137 and unrelated crashes
            # like SIGSEGV/139 must NOT count): `timeout` maps the inner SIGABRT to 128+6=134; a SIGKILL'd
            # CPU-bomb is 137, a segfault 139 -- both excluded by matching 134/-6 exactly. Residual
            # false-positive: a candidate that itself calls abort()/assert(0) on the forced boundary input is
            # flagged -- acceptable, such a function is already a defect on that input. (teamwork audit 1.1)
            # A direct host SIGABRT is -6; GNU timeout maps the container child
            # signal to 134. Both are covered.
            if run.returncode in (134, -6):
                return run
            if allow_sigfpe and run.returncode in (136, -8):
                return run
            if run.returncode in (125, 126, 127) or run.returncode >= 128:
                return None
            return run
        finally:
            if not container_reaped:
                # Best-effort reap of a possibly-orphaned container (bounded + swallows faults). A no-op when
                # --rm already cleaned it up on normal exit; load-bearing only on an outer-timeout runaway.
                cleanup_timeout = 15.0
                if timeout_cap is not None:
                    cleanup_timeout = max(
                        0.01, min(15.0, timeout_cap - (time.monotonic() - started))
                    )
                verifier._docker_kill(container_name, timeout=cleanup_timeout)
            for read_fd in read_fds:
                try:
                    os.close(read_fd)
                except OSError:
                    pass
            if use_fifo and logdir is not None:
                shutil.rmtree(logdir, ignore_errors=True)

    cmd = (
        [tracer, *addresses, launcher, binary]
        if trace_enabled
        else ([launcher, binary] if has_seccomp_launcher else [binary])
    )
    direct_executable = None
    if not trace_enabled and not has_seccomp_launcher:
        # Popen selects the real file out of band while candidate-visible
        # argv[0] matches the primary and launcher-backed oracle lanes.
        cmd = ["/sbx/app"]
        direct_executable = binary
    full_timeout = (verifier.exec_timeout + 3) if verifier is not None else 8
    timeout = full_timeout
    if timeout_cap is not None:
        timeout = min(timeout, max(0.01, timeout_cap))
    d = os.path.dirname(binary)
    # teamwork audit 1.1: route UBSan's diagnostic to its OWN log_path fd instead of trusting the
    # inheritable stderr fd. A candidate that closes/redirects fd 2 (freopen("/dev/null","w",stderr) /
    # close(2) / dup2) BEFORE the forced overflow would otherwise blackhole the trap and make F6 falsely
    # ADMIT; UBSan opens <d>/ubsan.<pid> on a fresh fd the candidate cannot touch. Merge that log back
    # into stderr so the existing _ubsan_runtime_error(stderr) decision sees the trap either way. No
    # per-OS conditional: the decision keys on the `runtime error:` string UBSan writes to the log on
    # BOTH macOS and Linux toolchains, so it stays cross-platform identical.
    log_prefix = os.path.join(d, "ubsan")
    for stale in glob.glob(glob.escape(log_prefix) + ".*"):
        try:
            os.unlink(stale)
        except OSError:
            pass
    # Env scrub (audit MEDIUM): base on the engine's allowlisted exec env, not full os.environ —
    # the probed binary is candidate code and must never see operator secrets (OPENAI_API_KEY).
    # Lazy import: engine imports this module lazily, so importing back at module level would
    # be a cycle hazard.
    from src.verification.engine import _scrubbed_exec_env
    env = {
        **_scrubbed_exec_env(),
        "UBSAN_OPTIONS": "log_path=" + log_prefix,
        # LeakSanitizer's startup helper uses a non-CLONE_THREAD clone. F6
        # audits arithmetic UB, not leaks; disable that helper so seccomp can
        # reserve process-like clone strictly for candidate rejection while
        # ordinary pthread-backed candidate code remains supported.
        "LSAN_OPTIONS": "detect_leaks=0",
    }
    if trace_enabled:
        # Exact loader activation is part of the external-tracer contract.
        # The tracee's /proc status is still checked out of process at every
        # authenticated stop; this setting alone never authorizes completion.
        env["GLIBC_TUNABLES"] = _F6_SHSTK_GLIBC_TUNABLES
    # Candidate-visible runtime CWD must match the standard oracle's empty
    # host shape.  Running beside p.i/main_N.c/link scripts lets access/stat
    # select a safe F6-only implementation and hide real boundary UB.
    try:
        with tempfile.TemporaryDirectory(
                prefix='cmodels-runtime-') as runtime_directory:
            result = _capped_communicate(
                cmd,
                timeout,
                verifier,
                runtime_directory,
                env=env,
                executable=direct_executable,
            )
    except OSError:
        return None
    if result is None:
        return None
    stdout, stderr, returncode, timed_out, oversized = result
    sanitizer_log = _read_ubsan_logs(log_prefix)
    if oversized:
        return None
    if timed_out:
        if trace_enabled:
            return None
        # Direct binary got the ordinary execution window: candidate behavior.
        # A shorter audit-deadline cap remains inconclusive because it did not
        # grant the normal window.
        if timeout >= full_timeout:
            run = subprocess.CompletedProcess(
                cmd, -signal.SIGKILL, stdout, stderr + sanitizer_log
            )
            run.cmodels_ubsan_log = sanitizer_log
            run.cmodels_candidate_timeout = True
            return run
        return None
    run = subprocess.CompletedProcess(
        cmd, returncode, stdout, stderr + sanitizer_log
    )
    run.cmodels_ubsan_log = sanitizer_log
    run.cmodels_external_trace_marker_authenticated = bool(
        trace_enabled and returncode in (
            _F6_COMPLETION_EXIT,
            _F6_THREADED_COMPLETION_EXIT,
        )
    )
    run.cmodels_external_trace_threads_observed = bool(
        trace_enabled and returncode in (
            _F6_THREADED_COMPLETION_EXIT,
            _F6_THREADED_ABORT_EXIT,
            _F6_THREADED_SIGFPE_EXIT,
            _F6_THREADED_INCONCLUSIVE_EXIT,
        )
    )
    run.cmodels_external_trace_threaded_marker_authenticated = bool(
        trace_enabled and returncode == _F6_THREADED_COMPLETION_EXIT
    )
    return run


_F6_ARITHMETIC_SIGFPE_EXIT = 86
_F6_USER_SIGFPE_EXIT = 87
_F6_COMPLETION_EXIT = 88
_F6_COOKIE_FAILURE_EXIT = 89
_F6_NONCE_FAILURE_EXIT = 90
_F6_THREADED_COMPLETION_EXIT = 95
_F6_THREADED_ABORT_EXIT = 92
_F6_THREADED_SIGFPE_EXIT = 93
_F6_THREADED_INCONCLUSIVE_EXIT = 94
_F6_COMPLETION_RESERVED_SYMBOLS = ('puts',)
_F6_SIGFPE_RESERVED_SYMBOLS = (
    "signal",
    "__sysv_signal",
    "sigaction",
    "__wrap_signal",
    "__wrap___sysv_signal",
    "__wrap_sigaction",
    "__real_signal",
    "__real___sysv_signal",
    "__real_sigaction",
)


_SIGFPE_RESET_WRAPPERS = r'''
#define _POSIX_C_SOURCE 200809L
#include <signal.h>
#include <stdlib.h>
#include <string.h>
#define CMODELS_F6_ARITHMETIC_SIGFPE_EXIT 86
#define CMODELS_F6_USER_SIGFPE_EXIT 87
typedef void (*cmodels_f6_sighandler_t)(int);
static struct sigaction cmodels_f6_requested_sigfpe;
static int cmodels_f6_requested_sigfpe_set;
extern int __real_sigaction(
    int, const struct sigaction *, struct sigaction *);

static void cmodels_f6_sigfpe_dispatch(
        int sig, siginfo_t *info, void *context) {
    (void)context;
    if (info != 0 && (info->si_code == FPE_INTDIV
#ifdef FPE_INTOVF
            || info->si_code == FPE_INTOVF
#endif
            )) {
        _Exit(CMODELS_F6_ARITHMETIC_SIGFPE_EXIT);
    }
    if (!cmodels_f6_requested_sigfpe_set
            || cmodels_f6_requested_sigfpe.sa_handler == SIG_DFL) {
        /* A user-generated/default SIGFPE is not arithmetic evidence. */
        _Exit(CMODELS_F6_USER_SIGFPE_EXIT);
    }
    if (cmodels_f6_requested_sigfpe.sa_handler == SIG_IGN) {
        return;
    }
    if (cmodels_f6_requested_sigfpe.sa_flags & SA_SIGINFO) {
        if (cmodels_f6_requested_sigfpe.sa_sigaction != 0) {
            cmodels_f6_requested_sigfpe.sa_sigaction(sig, info, context);
        }
        return;
    }
    cmodels_f6_requested_sigfpe.sa_handler(sig);
}

static int cmodels_f6_install_sigfpe_guard(void) {
    struct sigaction guard_action;
    if (!cmodels_f6_requested_sigfpe_set) {
        memset(&cmodels_f6_requested_sigfpe, 0,
               sizeof(cmodels_f6_requested_sigfpe));
        cmodels_f6_requested_sigfpe.sa_handler = SIG_DFL;
        sigemptyset(&cmodels_f6_requested_sigfpe.sa_mask);
        cmodels_f6_requested_sigfpe_set = 1;
    }
    memset(&guard_action, 0, sizeof(guard_action));
    guard_action.sa_sigaction = cmodels_f6_sigfpe_dispatch;
    sigemptyset(&guard_action.sa_mask);
    guard_action.sa_flags = SA_SIGINFO;
    return __real_sigaction(SIGFPE, &guard_action, 0);
}

static cmodels_f6_sighandler_t cmodels_f6_set_sigfpe_handler(
        cmodels_f6_sighandler_t handler) {
    cmodels_f6_sighandler_t old_handler = SIG_DFL;
    struct sigaction prior = cmodels_f6_requested_sigfpe;
    int prior_set = cmodels_f6_requested_sigfpe_set;
    if (prior_set) {
        old_handler = prior.sa_handler;
    }
    memset(&cmodels_f6_requested_sigfpe, 0,
           sizeof(cmodels_f6_requested_sigfpe));
    cmodels_f6_requested_sigfpe.sa_handler = handler;
    sigemptyset(&cmodels_f6_requested_sigfpe.sa_mask);
    cmodels_f6_requested_sigfpe_set = 1;
    if (cmodels_f6_install_sigfpe_guard() != 0) {
        cmodels_f6_requested_sigfpe = prior;
        cmodels_f6_requested_sigfpe_set = prior_set;
        return SIG_ERR;
    }
    return old_handler;
}

extern cmodels_f6_sighandler_t __real_signal(int, cmodels_f6_sighandler_t);
cmodels_f6_sighandler_t __wrap_signal(
        int sig, cmodels_f6_sighandler_t handler) {
    if (sig == SIGFPE) {
        return cmodels_f6_set_sigfpe_handler(handler);
    }
    return __real_signal(sig, handler);
}
extern cmodels_f6_sighandler_t __real___sysv_signal(
    int, cmodels_f6_sighandler_t);
cmodels_f6_sighandler_t __wrap___sysv_signal(
        int sig, cmodels_f6_sighandler_t handler) {
    if (sig == SIGFPE) {
        return cmodels_f6_set_sigfpe_handler(handler);
    }
    return __real___sysv_signal(sig, handler);
}
int __wrap_sigaction(
        int sig, const struct sigaction *action, struct sigaction *old_action) {
    if (sig == SIGFPE) {
        struct sigaction prior = cmodels_f6_requested_sigfpe;
        int prior_set = cmodels_f6_requested_sigfpe_set;
        if (!prior_set) {
            memset(&prior, 0, sizeof(prior));
            prior.sa_handler = SIG_DFL;
            sigemptyset(&prior.sa_mask);
        }
        if (old_action != 0) {
            *old_action = prior;
        }
        if (action == 0) {
            return 0;
        }
        cmodels_f6_requested_sigfpe = *action;
        cmodels_f6_requested_sigfpe_set = 1;
        if (cmodels_f6_install_sigfpe_guard() != 0) {
            cmodels_f6_requested_sigfpe = prior;
            cmodels_f6_requested_sigfpe_set = prior_set;
            return -1;
        }
        return 0;
    }
    return __real_sigaction(sig, action, old_action);
}
'''


_F6_SECCOMP_LAUNCHER_SOURCE = r'''
#define _GNU_SOURCE 1
#include <errno.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/sched.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <stdio.h>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <unistd.h>

#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(__x86_64__)
#include <asm/prctl.h>
#endif

#ifndef SECCOMP_RET_KILL_PROCESS
#define SECCOMP_RET_KILL_PROCESS SECCOMP_RET_KILL
#endif

#if defined(__x86_64__)
#define CMODELS_F6_AUDIT_ARCH AUDIT_ARCH_X86_64
#elif defined(__aarch64__)
#define CMODELS_F6_AUDIT_ARCH AUDIT_ARCH_AARCH64
#else
#error "unsupported F6 seccomp launcher architecture"
#endif

#if defined(CMODELS_F6_EXTERNAL_TRACER) && !defined(CLONE_UNTRACED)
#error "external F6 tracer requires CLONE_UNTRACED seccomp filtering"
#endif

#if defined(CMODELS_F6_TRACE_SYSCALLS) \
        && !defined(CMODELS_F6_EXTERNAL_TRACER)
#error "F6 syscall tracing requires the external parent"
#endif

#define CMODELS_F6_SYSCALL_TRACE_TAG 0x0d8eU

#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(__x86_64__)
static int cmodels_f6_lock_shadow_stack(void) {
    unsigned long features = 0UL;
    const unsigned long required_locks =
        ARCH_SHSTK_SHSTK | ARCH_SHSTK_WRSS;
    if (syscall(SYS_arch_prctl, ARCH_SHSTK_STATUS, &features) != 0
            || (features & ARCH_SHSTK_SHSTK) == 0UL
            || (features & ARCH_SHSTK_WRSS) != 0UL) {
        return -1;
    }
    if (syscall(SYS_arch_prctl, ARCH_SHSTK_LOCK, required_locks) != 0) {
        return -1;
    }
    features = 0UL;
    if (syscall(SYS_arch_prctl, ARCH_SHSTK_STATUS, &features) != 0
            || (features & ARCH_SHSTK_SHSTK) == 0UL
            || (features & ARCH_SHSTK_WRSS) != 0UL) {
        return -1;
    }
    return 0;
}
#endif

static int cmodels_f6_install_process_filter(void) {
    static const struct sock_filter instructions[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (unsigned int)offsetof(struct seccomp_data, arch)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,
                 CMODELS_F6_AUDIT_ARCH, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (unsigned int)offsetof(struct seccomp_data, nr)),
#if defined(__x86_64__) && defined(__X32_SYSCALL_BIT)
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K,
                 __X32_SYSCALL_BIT, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
#endif
#if defined(CMODELS_F6_TRACE_SYSCALLS)
        /* The external parent validates before allowing any syscall.  Trace
           every valid-architecture instruction here so an ERRNO shortcut
           cannot hide a syscall inside the protected no-syscall window. */
        BPF_STMT(BPF_RET | BPF_K,
                 SECCOMP_RET_TRACE | CMODELS_F6_SYSCALL_TRACE_TAG),
#else
#ifdef __NR_fork
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_fork, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
#endif
#ifdef __NR_vfork
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_vfork, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
#endif
#ifdef __NR_clone3
        /* glibc pthread_create falls back to inspectable clone on ENOSYS. */
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone3, 0, 1),
        BPF_STMT(BPF_RET | BPF_K,
                 SECCOMP_RET_ERRNO | (ENOSYS & SECCOMP_RET_DATA)),
#endif
#ifdef __NR_clone
#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(CLONE_UNTRACED)
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone, 0, 6),
#else
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_clone, 0, 4),
#endif
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
                 (unsigned int)offsetof(struct seccomp_data, args[0])),
#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(CLONE_UNTRACED)
        /* CLONE_UNTRACED would create a worker outside the supervisor FSM. */
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_UNTRACED, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
#endif
        BPF_JUMP(BPF_JMP | BPF_JSET | BPF_K, CLONE_THREAD, 1, 0),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL_PROCESS),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
#endif
#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(__NR_ptrace)
        /* A tracee must not probe, alter, or detach its trusted supervisor. */
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_ptrace, 0, 1),
        BPF_STMT(BPF_RET | BPF_K,
                 SECCOMP_RET_ERRNO | (EPERM & SECCOMP_RET_DATA)),
#endif
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
#endif
    };
    static const struct sock_fprog program = {
        .len = (unsigned short)(sizeof(instructions) / sizeof(instructions[0])),
        .filter = (struct sock_filter *)(void *)instructions,
    };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0) {
        return -1;
    }
    return prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        return 125;
    }
#if defined(CMODELS_F6_EXTERNAL_TRACER) && defined(__x86_64__)
    if (cmodels_f6_lock_shadow_stack() != 0) {
        perror("f6 shadow stack lock");
        return 125;
    }
#endif
    if (cmodels_f6_install_process_filter() != 0) {
        perror("f6 seccomp launcher");
        return 125;
    }
    /* Match the primary oracle and every auxiliary lane.  Passing the probe's
       random filename as argv[0] exposes the lane through glibc's initial
       stack even when the environment and working directory are identical. */
    execl(argv[1], "/sbx/app", (char *)0);
    perror("f6 seccomp exec");
    return 126;
}
'''


# Diagnostic only: this external parent makes ordinary marker/order/stack
# failures impossible to pass silently. Locked SHSTK does not prohibit
# ``INCSSP``; native code can discard the candidate/wrapper shadow frames,
# adjust RSP/RBP, and jump to the trusted return marker because userspace IBT
# is unavailable. The compiler-active policy now blocks every GCC CET-control
# intrinsic, but that finite screen is not arbitrary-native-code CFI and this
# tracer therefore cannot itself authorize test-evolution rollout.
_F6_EXTERNAL_TRACER_SOURCE = r'''
#define _GNU_SOURCE 1
#include <errno.h>
#include <elf.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ptrace.h>
#include <sys/prctl.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

#if !defined(__linux__) || !defined(__x86_64__)
#error "F6 external tracer currently requires Linux x86_64"
#endif

#ifndef __WALL
#define __WALL 0x40000000
#endif

#define CMODELS_TRACE_FAILURE 91
#define CMODELS_ARITHMETIC_SIGFPE_EXIT 86
#define CMODELS_THREADED_COMPLETION_EXIT 95
#define CMODELS_THREADED_ABORT_EXIT 92
#define CMODELS_THREADED_SIGFPE_EXIT 93
#define CMODELS_THREADED_INCONCLUSIVE_EXIT 94
#define CMODELS_MAX_TRACEES 256
#define CMODELS_TRACE_POINT_COUNT 4
#define CMODELS_DR7_EXECUTE_FOUR 0x55UL
#define CMODELS_DR7_RELEVANT_MASK 0xffff00ffUL
#define CMODELS_STEP_NONE 0
#define CMODELS_STEP_CALL 1
#define CMODELS_STEP_RETURN_ALIGN 2
#define CMODELS_STEP_RETURN 3

#ifndef TRAP_HWBKPT
#define TRAP_HWBKPT 4
#endif
#ifndef TRAP_TRACE
#define TRAP_TRACE 2
#endif
#ifndef NT_X86_SHSTK
#define NT_X86_SHSTK 0x204
#endif

struct trace_point {
    unsigned long address;
};

struct tracee {
    pid_t tid;
    pid_t creator;
    int active;
    int announced;
    int initial_stop_seen;
    int newborn;
    int options_set;
    int stopped;
    int exiting;
};

struct trace_group {
    struct tracee items[CMODELS_MAX_TRACEES];
    int live_count;
};

static unsigned long trace_options(void) {
    return (unsigned long)(PTRACE_O_TRACESYSGOOD | PTRACE_O_TRACEFORK
                           | PTRACE_O_TRACEVFORK | PTRACE_O_TRACECLONE
                           | PTRACE_O_TRACEEXEC | PTRACE_O_TRACEVFORKDONE
                           | PTRACE_O_TRACEEXIT | PTRACE_O_TRACESECCOMP
                           | PTRACE_O_EXITKILL);
}

static int parse_address(const char *text, unsigned long *value) {
    char *end = NULL;
    unsigned long parsed;
    errno = 0;
    parsed = strtoul(text, &end, 16);
    if (errno != 0 || end == text || *end != '\0' || parsed == 0UL) {
        return -1;
    }
    *value = parsed;
    return 0;
}

static long debug_offset(int index) {
    return (long)offsetof(struct user, u_debugreg[0])
           + (long)index * (long)sizeof(((struct user *)0)->u_debugreg[0]);
}

static int write_debug_register(pid_t tid, int index, unsigned long value) {
    return ptrace(PTRACE_POKEUSER, tid,
                  (void *)(uintptr_t)debug_offset(index),
                  (void *)(uintptr_t)value) == 0 ? 0 : -1;
}

static int read_debug_register(pid_t tid, int index, unsigned long *value) {
    long result;
    errno = 0;
    result = ptrace(
        PTRACE_PEEKUSER, tid,
        (void *)(uintptr_t)debug_offset(index), NULL
    );
    if (result == -1L && errno != 0) {
        return -1;
    }
    *value = (unsigned long)result;
    return 0;
}

static int install_hardware_points(
        pid_t tid,
        const struct trace_point points[CMODELS_TRACE_POINT_COUNT]) {
    int index;
    if (write_debug_register(tid, 7, 0UL) != 0
            || write_debug_register(tid, 6, 0UL) != 0) {
        return -1;
    }
    for (index = 0; index < CMODELS_TRACE_POINT_COUNT; ++index) {
        if (write_debug_register(tid, index, points[index].address) != 0) {
            return -1;
        }
    }
    if (write_debug_register(tid, 7, CMODELS_DR7_EXECUTE_FOUR) != 0) {
        return -1;
    }
    return 0;
}

static struct tracee *find_tracee(struct trace_group *group, pid_t tid) {
    int index;
    for (index = 0; index < CMODELS_MAX_TRACEES; ++index) {
        if (group->items[index].active && group->items[index].tid == tid) {
            return &group->items[index];
        }
    }
    return NULL;
}

static struct tracee *add_tracee(
        struct trace_group *group, pid_t tid, int announced, pid_t creator) {
    int index;
    if (tid <= 0 || find_tracee(group, tid) != NULL) {
        return NULL;
    }
    for (index = 0; index < CMODELS_MAX_TRACEES; ++index) {
        struct tracee *tracee = &group->items[index];
        if (!tracee->active) {
            memset(tracee, 0, sizeof(*tracee));
            tracee->tid = tid;
            tracee->creator = creator;
            tracee->active = 1;
            tracee->announced = announced;
            tracee->newborn = 1;
            ++group->live_count;
            return tracee;
        }
    }
    return NULL;
}

static int same_thread_group(pid_t tid, pid_t leader) {
    char path[64];
    char line[160];
    FILE *status_file;
    long tgid = -1L;
    if (snprintf(path, sizeof(path), "/proc/%ld/status", (long)tid)
            <= 0) {
        return -1;
    }
    status_file = fopen(path, "r");
    if (status_file == NULL) {
        return -1;
    }
    while (fgets(line, sizeof(line), status_file) != NULL) {
        if (sscanf(line, "Tgid:%ld", &tgid) == 1) {
            break;
        }
    }
    if (fclose(status_file) != 0) {
        return -1;
    }
    return tgid == (long)leader ? 0 : -1;
}

static int status_has_token(const char *line, const char *token) {
    const char *cursor = strchr(line, ':');
    size_t token_length = strlen(token);
    if (cursor == NULL) {
        return 0;
    }
    ++cursor;
    while (*cursor != '\0') {
        const char *start;
        size_t length;
        while (*cursor == ' ' || *cursor == '\t'
                || *cursor == '\n' || *cursor == '\r') {
            ++cursor;
        }
        if (*cursor == '\0') {
            break;
        }
        start = cursor;
        while (*cursor != '\0' && *cursor != ' '
                && *cursor != '\t' && *cursor != '\n'
                && *cursor != '\r') {
            ++cursor;
        }
        length = (size_t)(cursor - start);
        if (length == token_length
                && memcmp(start, token, token_length) == 0) {
            return 1;
        }
        if (*cursor == '\0') {
            break;
        }
    }
    return 0;
}

static int shadow_stack_status_locked(pid_t tid) {
    char path[64];
    char line[256];
    FILE *status_file;
    int path_length;
    int active_seen = 0;
    int active_shstk = 0;
    int active_wrss = 0;
    int locked_seen = 0;
    int locked_shstk = 0;
    int locked_wrss = 0;
    path_length = snprintf(
        path, sizeof(path), "/proc/%ld/status", (long)tid
    );
    if (path_length <= 0 || (size_t)path_length >= sizeof(path)) {
        return -1;
    }
    status_file = fopen(path, "r");
    if (status_file == NULL) {
        return -1;
    }
    while (fgets(line, sizeof(line), status_file) != NULL) {
        if (strncmp(line, "x86_Thread_features:", 20U) == 0) {
            if (active_seen || strchr(line, '\n') == NULL) {
                (void)fclose(status_file);
                return -1;
            }
            active_seen = 1;
            active_shstk = status_has_token(line, "shstk");
            active_wrss = status_has_token(line, "wrss");
        } else if (strncmp(
                       line, "x86_Thread_features_locked:", 27U) == 0) {
            if (locked_seen || strchr(line, '\n') == NULL) {
                (void)fclose(status_file);
                return -1;
            }
            locked_seen = 1;
            locked_shstk = status_has_token(line, "shstk");
            locked_wrss = status_has_token(line, "wrss");
        }
    }
    if (fclose(status_file) != 0) {
        return -1;
    }
    return (active_seen && active_shstk && !active_wrss
            && locked_seen && locked_shstk && locked_wrss) ? 0 : -1;
}

static int set_tracee_options(struct tracee *tracee) {
    if (ptrace(PTRACE_SETOPTIONS, tracee->tid, NULL,
               (void *)(uintptr_t)trace_options()) != 0) {
        return -1;
    }
    tracee->options_set = 1;
    return 0;
}

static int resume_tracee(struct tracee *tracee, int signal_number) {
    if (!tracee->active || !tracee->stopped
            || ptrace(PTRACE_CONT, tracee->tid, NULL,
                      (void *)(uintptr_t)signal_number) != 0) {
        return -1;
    }
    tracee->stopped = 0;
    return 0;
}

static int single_step_tracee(struct tracee *tracee) {
    if (!tracee->active || !tracee->stopped
            || ptrace(PTRACE_SINGLESTEP, tracee->tid, NULL, NULL) != 0) {
        return -1;
    }
    tracee->stopped = 0;
    return 0;
}

static int peek_tracee_word(
        pid_t tid, unsigned long address, unsigned long *value) {
    long result;
    errno = 0;
    result = ptrace(
        PTRACE_PEEKDATA, tid, (void *)(uintptr_t)address, NULL
    );
    if (result == -1L && errno != 0) {
        return -1;
    }
    *value = (unsigned long)result;
    return 0;
}

static int read_shadow_stack_pointer(pid_t tid, unsigned long *ssp) {
    struct iovec shadow_stack_regset;
    *ssp = 0UL;
    shadow_stack_regset.iov_base = ssp;
    shadow_stack_regset.iov_len = sizeof(*ssp);
    if (ptrace(
            PTRACE_GETREGSET, tid,
            (void *)(uintptr_t)NT_X86_SHSTK,
            &shadow_stack_regset) != 0
            || shadow_stack_regset.iov_len != sizeof(*ssp)
            || *ssp == 0UL) {
        return -1;
    }
    return 0;
}

static int activate_newborn(
        struct trace_group *group, struct tracee *newborn,
        const struct trace_point points[CMODELS_TRACE_POINT_COUNT]) {
    struct tracee *creator;
    unsigned long newborn_ssp;
    if (!newborn->active || !newborn->newborn || !newborn->announced
            || !newborn->initial_stop_seen || !newborn->stopped) {
        return -1;
    }
    creator = find_tracee(group, newborn->creator);
    if (creator == NULL || !creator->stopped || creator->newborn) {
        return -1;
    }
    if (shadow_stack_status_locked(newborn->tid) != 0
            || read_shadow_stack_pointer(newborn->tid, &newborn_ssp) != 0
            || (!newborn->options_set && set_tracee_options(newborn) != 0)) {
        return -1;
    }
    if (install_hardware_points(newborn->tid, points) != 0) {
        return -1;
    }
    newborn->newborn = 0;
    if (resume_tracee(newborn, 0) != 0 || resume_tracee(creator, 0) != 0) {
        return -1;
    }
    return 0;
}

static int nonleaders_quiescent(
        const struct trace_group *group, pid_t leader) {
    int index;
    for (index = 0; index < CMODELS_MAX_TRACEES; ++index) {
        const struct tracee *tracee = &group->items[index];
        if (tracee->active && tracee->tid != leader && !tracee->exiting) {
            return 0;
        }
    }
    return 1;
}

static int terminate_trace(
        pid_t leader, struct trace_group *group, int tracer_result) {
    int index;
    int status;
    (void)kill(leader, SIGKILL);
    for (index = 0; index < CMODELS_MAX_TRACEES; ++index) {
        if (group != NULL && group->items[index].active) {
            (void)ptrace(PTRACE_CONT, group->items[index].tid, NULL,
                         (void *)(uintptr_t)SIGKILL);
        }
    }
    /* Drain every terminal record. The outer probe timeout bounds cleanup;
       EXITKILL remains the supervisor-crash fallback. */
    for (;;) {
        pid_t tid = waitpid(-1, &status, __WALL);
        if (tid < 0) {
            if (errno == EINTR) {
                continue;
            }
            break;
        }
        if (WIFSTOPPED(status)) {
            (void)ptrace(PTRACE_CONT, tid, NULL,
                         (void *)(uintptr_t)SIGKILL);
        }
    }
    return tracer_result;
}

static int fail_trace(pid_t leader, struct trace_group *group) {
    return terminate_trace(leader, group, CMODELS_TRACE_FAILURE);
}

static int arithmetic_sigfpe(pid_t tid) {
    siginfo_t signal_info;
    if (ptrace(PTRACE_GETSIGINFO, tid, NULL, &signal_info) != 0
            || signal_info.si_signo != SIGFPE) {
        return 0;
    }
    if (signal_info.si_code == FPE_INTDIV) {
        return 1;
    }
#ifdef FPE_INTOVF
    if (signal_info.si_code == FPE_INTOVF) {
        return 1;
    }
#endif
    return 0;
}

static int direct_call_target(
        pid_t tid, unsigned long address, unsigned long *target) {
    unsigned long word;
    int32_t displacement;
    if (peek_tracee_word(tid, address, &word) != 0
            || (word & 0xffUL) != 0xe8UL) {
        return -1;
    }
    displacement = (int32_t)((word >> 8) & 0xffffffffUL);
    *target = address + 5UL + (unsigned long)(long)displacement;
    return 0;
}

int main(int argc, char **argv) {
    struct trace_point points[CMODELS_TRACE_POINT_COUNT];
    struct trace_group group;
    unsigned long expected_rsp = 0UL;
    unsigned long expected_rbp = 0UL;
    unsigned long expected_ssp = 0UL;
    unsigned long wrapper_address = 0UL;
    unsigned long caller_return = 0UL;
    pid_t child;
    int gate[2];
    int exec_count = 0;
    int trace_state = 0;
    int step_state = CMODELS_STEP_NONE;
    int wrapper_thread_seen = 0;
    int worker_abnormal = 0;
    int leader_terminal = 0;
    int leader_result = CMODELS_TRACE_FAILURE;
    int index;

    memset(&group, 0, sizeof(group));
    if (argc != 8) {
        return CMODELS_TRACE_FAILURE;
    }
    if (parse_address(argv[1], &points[0].address) != 0
            || parse_address(argv[2], &points[1].address) != 0
            || parse_address(argv[3], &wrapper_address) != 0
            || parse_address(argv[4], &points[2].address) != 0
            || parse_address(argv[5], &points[3].address) != 0) {
        return CMODELS_TRACE_FAILURE;
    }
    for (index = 0; index < CMODELS_TRACE_POINT_COUNT; ++index) {
        int other;
        if (points[index].address == wrapper_address) {
            return CMODELS_TRACE_FAILURE;
        }
        for (other = index + 1; other < CMODELS_TRACE_POINT_COUNT; ++other) {
            if (points[index].address == points[other].address) {
                return CMODELS_TRACE_FAILURE;
            }
        }
    }

    if (pipe(gate) != 0) {
        return CMODELS_TRACE_FAILURE;
    }
    child = fork();
    if (child < 0) {
        (void)close(gate[0]);
        (void)close(gate[1]);
        return CMODELS_TRACE_FAILURE;
    }
    if (child == 0) {
        char token;
        (void)close(gate[1]);
        if (read(gate[0], &token, 1U) != 1) {
            _exit(CMODELS_TRACE_FAILURE);
        }
        (void)close(gate[0]);
        execl(argv[6], argv[6], argv[7], (char *)0);
        _exit(126);
    }
    (void)close(gate[0]);

    {
        sigset_t blocked;
        if (sigfillset(&blocked) != 0
                || sigprocmask(SIG_BLOCK, &blocked, NULL) != 0) {
            (void)close(gate[1]);
            return fail_trace(child, &group);
        }
    }
    if (prctl(PR_SET_DUMPABLE, 0, 0, 0, 0) != 0
            || ptrace(PTRACE_SEIZE, child, NULL,
                      (void *)(uintptr_t)trace_options()) != 0) {
        (void)close(gate[1]);
        return fail_trace(child, &group);
    }
    {
        struct tracee *leader = add_tracee(&group, child, 1, 0);
        char token = 'R';
        if (leader == NULL) {
            (void)close(gate[1]);
            return fail_trace(child, &group);
        }
        leader->newborn = 0;
        leader->options_set = 1;
        if (write(gate[1], &token, 1U) != 1) {
            (void)close(gate[1]);
            return fail_trace(child, &group);
        }
    }
    (void)close(gate[1]);

    for (;;) {
        int status;
        pid_t stopped = waitpid(-1, &status, __WALL);
        struct tracee *tracee;
        unsigned int event;
        int stop_signal;
        if (stopped < 0) {
            return fail_trace(child, &group);
        }
        tracee = find_tracee(&group, stopped);
        if (WIFEXITED(status)) {
            int result = WEXITSTATUS(status);
            if (tracee == NULL || tracee->newborn || !tracee->announced) {
                return fail_trace(child, &group);
            }
            tracee->active = 0;
            --group.live_count;
            if (stopped == child) {
                leader_terminal = 1;
                leader_result = result;
            } else if (result != 0) {
                worker_abnormal = 1;
            }
        } else if (WIFSIGNALED(status)) {
            int final_signal = WTERMSIG(status);
            if (tracee == NULL || tracee->newborn || !tracee->announced) {
                return fail_trace(child, &group);
            }
            tracee->active = 0;
            --group.live_count;
            if (stopped == child) {
                leader_terminal = 1;
                leader_result = 128 + final_signal;
            } else {
                worker_abnormal = 1;
            }
        } else if (!WIFSTOPPED(status)) {
            return fail_trace(child, &group);
        } else {
            if (tracee == NULL) {
                if (((unsigned int)status >> 16) != PTRACE_EVENT_STOP
                        || same_thread_group(stopped, child) != 0) {
                    return fail_trace(child, &group);
                }
                tracee = add_tracee(&group, stopped, 0, 0);
                if (tracee == NULL) {
                    return fail_trace(child, &group);
                }
            }
            if (tracee->stopped) {
                return fail_trace(child, &group);
            }
            tracee->stopped = 1;
            stop_signal = WSTOPSIG(status);
            event = (unsigned int)status >> 16;
            if (event == PTRACE_EVENT_STOP && tracee->newborn) {
                if (stop_signal != SIGTRAP || tracee->initial_stop_seen
                        || exec_count != 2) {
                    return fail_trace(child, &group);
                }
                tracee->initial_stop_seen = 1;
                if (!tracee->options_set && set_tracee_options(tracee) != 0) {
                    return fail_trace(child, &group);
                }
                if (tracee->announced
                        && activate_newborn(&group, tracee, points) != 0) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if (stop_signal == SIGTRAP && event == PTRACE_EVENT_EXEC) {
                if (stopped != child || exec_count >= 2) {
                    return fail_trace(child, &group);
                }
                ++exec_count;
                if (exec_count == 2) {
                    if (install_hardware_points(child, points) != 0) {
                        return fail_trace(child, &group);
                    }
                }
                if (resume_tracee(tracee, 0) != 0) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if (exec_count == 2
                    && shadow_stack_status_locked(stopped) != 0) {
                return fail_trace(child, &group);
            }
            if (event == PTRACE_EVENT_CLONE) {
                unsigned long message = 0UL;
                pid_t new_tid;
                struct tracee *newborn;
                if (stop_signal != SIGTRAP || exec_count != 2
                        || ptrace(PTRACE_GETEVENTMSG, stopped, NULL,
                                  &message) != 0
                        || message == 0UL || message > 0x7fffffffUL) {
                    return fail_trace(child, &group);
                }
                new_tid = (pid_t)message;
                if (same_thread_group(new_tid, child) != 0) {
                    return fail_trace(child, &group);
                }
                newborn = find_tracee(&group, new_tid);
                if (newborn == NULL) {
                    newborn = add_tracee(&group, new_tid, 1, stopped);
                } else if (!newborn->newborn || newborn->announced) {
                    return fail_trace(child, &group);
                } else {
                    newborn->announced = 1;
                    newborn->creator = stopped;
                }
                if (newborn == NULL) {
                    return fail_trace(child, &group);
                }
                if (trace_state == 2 && step_state == CMODELS_STEP_NONE) {
                    wrapper_thread_seen = 1;
                }
                /* Keep creator stopped until newborn's exact auto-attach stop
                   is consumed and its options/debug registers are installed. */
                if (newborn->initial_stop_seen
                        && activate_newborn(&group, newborn, points) != 0) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if (event == PTRACE_EVENT_FORK
                    || event == PTRACE_EVENT_VFORK) {
                return fail_trace(child, &group);
            }
            if (event == PTRACE_EVENT_EXIT) {
                if (tracee->newborn || tracee->exiting) {
                    return fail_trace(child, &group);
                }
                tracee->exiting = 1;
                if (resume_tracee(tracee, 0) != 0) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if (event != 0U) {
                return fail_trace(child, &group);
            }
            if (stop_signal == SIGSTOP || stop_signal == SIGTSTP
                    || stop_signal == SIGTTIN || stop_signal == SIGTTOU) {
                return fail_trace(child, &group);
            }
            if (stop_signal == SIGTRAP && event == 0U
                    && step_state != CMODELS_STEP_NONE) {
                struct user_regs_struct registers;
                siginfo_t signal_info;
                unsigned long stack_word;
                unsigned long shadow_stack_word;
                unsigned long ssp;
                if (stopped != child || !nonleaders_quiescent(&group, child)
                        || ptrace(PTRACE_GETSIGINFO, child, NULL,
                                  &signal_info) != 0
                        || signal_info.si_code != TRAP_TRACE
                        || ptrace(PTRACE_GETREGS, child, NULL,
                                  &registers) != 0
                        || read_shadow_stack_pointer(child, &ssp) != 0) {
                    return fail_trace(child, &group);
                }
                if (step_state == CMODELS_STEP_CALL) {
                    if ((unsigned long)registers.rip != wrapper_address
                            || (unsigned long)registers.rsp + 16UL
                               != expected_rsp
                            || (unsigned long)registers.rbp != expected_rbp
                            || ssp + 8UL != expected_ssp
                            || peek_tracee_word(
                                   child, (unsigned long)registers.rsp,
                                   &stack_word) != 0
                            || stack_word != points[2].address
                            || peek_tracee_word(
                                   child, ssp, &shadow_stack_word) != 0
                            || shadow_stack_word != points[2].address) {
                        return fail_trace(child, &group);
                    }
                } else if (step_state == CMODELS_STEP_RETURN_ALIGN) {
                    if ((unsigned long)registers.rip
                            != points[2].address + 4UL
                            || (unsigned long)registers.rsp != expected_rsp
                            || ssp != expected_ssp
                            || (unsigned long)registers.rbp != expected_rbp
                            || peek_tracee_word(
                                   child, expected_rsp, &stack_word) != 0
                            || stack_word != caller_return
                            || peek_tracee_word(
                                   child, expected_ssp,
                                   &shadow_stack_word) != 0
                            || shadow_stack_word != caller_return) {
                        return fail_trace(child, &group);
                    }
                    step_state = CMODELS_STEP_RETURN;
                    if (single_step_tracee(tracee) != 0) {
                        return fail_trace(child, &group);
                    }
                    continue;
                } else if (step_state == CMODELS_STEP_RETURN) {
                    if ((unsigned long)registers.rip != caller_return
                            || (unsigned long)registers.rsp
                               != expected_rsp + 8UL
                            || ssp != expected_ssp + 8UL
                            || (unsigned long)registers.rbp != expected_rbp) {
                        return fail_trace(child, &group);
                    }
                } else {
                    return fail_trace(child, &group);
                }
                step_state = CMODELS_STEP_NONE;
                if (resume_tracee(tracee, 0) != 0) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if (stop_signal == SIGTRAP) {
                struct user_regs_struct registers;
                siginfo_t signal_info;
                unsigned long dr6;
                unsigned long dr7;
                unsigned long ssp;
                if (stopped != child || exec_count != 2
                        || trace_state >= CMODELS_TRACE_POINT_COUNT
                        || step_state != CMODELS_STEP_NONE
                        || !nonleaders_quiescent(&group, child)
                        || ptrace(PTRACE_GETSIGINFO, child, NULL,
                                  &signal_info) != 0
                        || signal_info.si_code != TRAP_HWBKPT
                        || ptrace(PTRACE_GETREGS, child, NULL,
                                  &registers) != 0
                        || read_shadow_stack_pointer(child, &ssp) != 0
                        || (unsigned long)registers.rip
                           != points[trace_state].address
                        || read_debug_register(child, 6, &dr6) != 0
                        || read_debug_register(child, 7, &dr7) != 0
                        || (dr6 & 0xfUL) != (1UL << trace_state)
                        || (dr7 & CMODELS_DR7_RELEVANT_MASK)
                           != CMODELS_DR7_EXECUTE_FOUR) {
                    return fail_trace(child, &group);
                }
                for (index = 0; index < CMODELS_TRACE_POINT_COUNT; ++index) {
                    unsigned long configured;
                    if (read_debug_register(child, index, &configured) != 0
                            || configured != points[index].address) {
                        return fail_trace(child, &group);
                    }
                }
                if (trace_state == 0) {
                    expected_rsp = (unsigned long)registers.rsp;
                    expected_rbp = (unsigned long)registers.rbp;
                    expected_ssp = ssp;
                } else if (
                    ((trace_state == 1 || trace_state == 2)
                     && ((unsigned long)registers.rsp + 8UL != expected_rsp
                         || (unsigned long)registers.rbp != expected_rbp
                         || ssp != expected_ssp))
                    || ((trace_state != 1 && trace_state != 2)
                        && ((unsigned long)registers.rsp != expected_rsp
                            || (unsigned long)registers.rbp != expected_rbp
                            || ssp != expected_ssp))) {
                    return fail_trace(child, &group);
                }
                if (trace_state == 1) {
                    unsigned long target;
                    unsigned long shadow_stack_word;
                    if (direct_call_target(
                            child, points[1].address, &target) != 0
                            || target != wrapper_address
                            || peek_tracee_word(
                                   child, expected_rsp, &caller_return) != 0
                            || caller_return == 0UL
                            || peek_tracee_word(
                                   child, expected_ssp,
                                   &shadow_stack_word) != 0
                            || shadow_stack_word != caller_return) {
                        return fail_trace(child, &group);
                    }
                    step_state = CMODELS_STEP_CALL;
                } else if (trace_state == 2) {
                    unsigned long stack_word;
                    unsigned long shadow_stack_word;
                    unsigned long instruction_word;
                    if (peek_tracee_word(
                            child, expected_rsp, &stack_word) != 0
                            || stack_word != caller_return
                            || peek_tracee_word(
                                   child, expected_ssp,
                                   &shadow_stack_word) != 0
                            || shadow_stack_word != caller_return
                            || peek_tracee_word(
                                   child, points[2].address,
                                   &instruction_word) != 0
                            || (instruction_word & 0xffffffffffUL)
                               != 0xc308c48348UL) {
                        return fail_trace(child, &group);
                    }
                    step_state = CMODELS_STEP_RETURN_ALIGN;
                }
                if (write_debug_register(child, 6, 0UL) != 0) {
                    return fail_trace(child, &group);
                }
                registers.eflags |= (1UL << 16);
                if (ptrace(PTRACE_SETREGS, child, NULL, &registers) != 0) {
                    return fail_trace(child, &group);
                }
                ++trace_state;
                if ((step_state != CMODELS_STEP_NONE
                     && single_step_tracee(tracee) != 0)
                        || (step_state == CMODELS_STEP_NONE
                            && resume_tracee(tracee, 0) != 0)) {
                    return fail_trace(child, &group);
                }
                continue;
            }
            if ((stop_signal == SIGABRT || stop_signal == SIGFPE)
                    && trace_state < 2) {
                return fail_trace(child, &group);
            }
            /* Candidate signal handlers can rewrite a saved ucontext and
               synthesize a wrapper or harness return. Do not deliver any
               signal from wrapper entry through the final after-marker back
               into candidate control flow. This includes the narrow trusted
               post-return window: a candidate timer must not skip that marker.
               Preserve owned evidence by terminating directly with the exact
               abort/arithmetic status; a non-kernel SIGFPE is not evidence. */
            if (trace_state >= 2
                    && trace_state < CMODELS_TRACE_POINT_COUNT) {
                if (stop_signal == SIGABRT) {
                    return terminate_trace(
                        child, &group,
                        wrapper_thread_seen
                        ? CMODELS_THREADED_ABORT_EXIT : 128 + SIGABRT
                    );
                }
                if (stop_signal == SIGFPE) {
                    if (!arithmetic_sigfpe(stopped)) {
                        return fail_trace(child, &group);
                    }
                    return terminate_trace(
                        child, &group,
                        wrapper_thread_seen
                        ? CMODELS_THREADED_SIGFPE_EXIT
                        : CMODELS_ARITHMETIC_SIGFPE_EXIT
                    );
                }
                return fail_trace(child, &group);
            }
            if (resume_tracee(tracee, stop_signal) != 0) {
                return fail_trace(child, &group);
            }
        }

        if (group.live_count == 0) {
            int final_wait_status;
            errno = 0;
            if (waitpid(-1, &final_wait_status, __WALL | WNOHANG) != -1
                    || errno != ECHILD) {
                return fail_trace(child, &group);
            }
            if (!leader_terminal) {
                return fail_trace(child, &group);
            }
            if (trace_state >= 2
                    && leader_result == CMODELS_ARITHMETIC_SIGFPE_EXIT) {
                return wrapper_thread_seen
                       ? CMODELS_THREADED_SIGFPE_EXIT : leader_result;
            }
            if (trace_state >= 2 && leader_result == 128 + SIGABRT) {
                return wrapper_thread_seen
                       ? CMODELS_THREADED_ABORT_EXIT : leader_result;
            }
            if (trace_state >= 2 && wrapper_thread_seen
                    && worker_abnormal) {
                return CMODELS_THREADED_INCONCLUSIVE_EXIT;
            }
            if (trace_state == CMODELS_TRACE_POINT_COUNT
                    && step_state == CMODELS_STEP_NONE
                    && leader_result == 88
                    && !worker_abnormal) {
                return wrapper_thread_seen
                       ? CMODELS_THREADED_COMPLETION_EXIT : leader_result;
            }
            return CMODELS_TRACE_FAILURE;
        }
    }
}
'''


def _probe_many(code, call_blocks, verifier=None, stop_when=None, *,
                deadline=None, allow_sigfpe_indices=(), telemetry=None):
    """Compile wrapper groups, batch-link per-row mains, and run in isolation.

    A failed shared translation unit is recursively split so one adversarial
    wrapper cannot hide a later finding. Splits retain original indexes for
    ``stop_when`` and ``allow_sigfpe_indices`` and share the caller's absolute
    deadline. Final row states are exposed separately from the legacy
    ``str|None`` result, so clean rows cannot be confused with instrumentation
    faults by calibration tooling while the verifier remains fail-open.
    """
    call_blocks = list(call_blocks)
    count = len(call_blocks)
    if deadline is None:
        deadline = time.monotonic() + _PROBE_MANY_DEADLINE_SECONDS
    allow_sigfpe_indices = frozenset(allow_sigfpe_indices)
    results = [None] * count
    states = ["pending"] * count
    counters = {}
    stopped = False
    stopped_conclusively = False
    external_tracer_enabled = _f6_external_tracer_enabled()
    if external_tracer_enabled and telemetry is not None:
        telemetry["external_tracer_backend"] = (
            "linux-ptrace-all-thread-shstk-boundary-x86_64-v3"
        )
        telemetry.setdefault("external_tracer_requested", 0)
        telemetry.setdefault("external_tracer_marker_authenticated", 0)
        telemetry.setdefault("external_tracer_shstk_locked", 0)
        telemetry.setdefault("external_tracer_boundary_authenticated", 0)
        telemetry.setdefault(
            "external_tracer_threaded_marker_authenticated", 0
        )
        telemetry.setdefault("external_tracer_threaded_conclusive_probes", 0)

    def note(key, amount=1):
        counters[key] = int(counters.get(key, 0)) + amount

    def deadline_expired():
        expired = time.monotonic() >= deadline
        if expired and telemetry is not None:
            telemetry["deadline_exhausted"] = True
        return expired

    def mark_group_inconclusive(indices):
        for index in indices:
            if states[index] == "pending":
                states[index] = "inconclusive"

    def split_or_mark(indices, failure_key):
        nonlocal stopped
        note(failure_key)
        if len(indices) > 1 and not deadline_expired() and not stopped:
            note("split_fallbacks")
            midpoint = len(indices) // 2
            probe_group(indices[:midpoint])
            if not stopped:
                probe_group(indices[midpoint:])
            return
        mark_group_inconclusive(indices)

    if not call_blocks:
        return results

    if verifier is not None:
        mode, host_cc = verifier._verdict_toolchain()
        if mode == "none":
            mark_group_inconclusive(range(count))
            note("compile_failures")
            mode = "none"
        in_container = (mode == "container")
        cc = "gcc" if in_container else host_cc
    else:
        mode = "host"
        in_container = False
        cc = "gcc"
    # Keep candidate-visible compiler semantics aligned with the admission
    # oracle. In particular, GCC exposes the ASan choice through
    # __SANITIZE_ADDRESS__; preprocessing under UBSan alone can select a
    # different candidate implementation and manufacture an F6 finding.
    flags = [
        '-std=c11', '-fsanitize=address,undefined',
        '-fno-sanitize-recover=all',
    ]
    if external_tracer_enabled:
        # Emit CET-compatible candidate/wrapper code. The final application and
        # both trusted exec stages also carry the SHSTK ELF property below.
        flags.extend(('-fcf-protection=full', '-mshstk'))
    if in_container:
        static_link_flags = ['-static-libasan', '-static-libubsan']
    elif sys.platform.startswith('linux'):
        # With GCC's combined dynamic ASan/UBSan runtime, UBSan diagnostics
        # bypass UBSAN_OPTIONS=log_path and land on candidate-controlled
        # stderr. Static libubsan keeps the ASan instrumentation and restores
        # the private owned-log channel used to authorize F6 findings.
        static_link_flags = ['-static-libubsan']
    else:
        # Homebrew GCC does not support the static sanitizer switches. The
        # strict-C oracle is Linux-authoritative; non-Linux host failures stay
        # inconclusive instead of trusting candidate stderr.
        static_link_flags = []

    class ProbeDeadlineExhausted(Exception):
        pass

    def reproducible_compile_env(directory):
        """Mirror the oracle's compiler clock and input-mtime policy."""
        for root, _directories, files in os.walk(directory):
            for filename in files:
                if not filename.endswith(('.c', '.h', '.i')):
                    continue
                path = os.path.join(root, filename)
                try:
                    if not os.path.islink(path):
                        os.utime(path, (0, 0))
                except OSError:
                    pass
        env = os.environ.copy()
        env.update(getattr(
            verifier,
            '_REPRODUCIBLE_COMPILE_ENV',
            {'SOURCE_DATE_EPOCH': '0', 'TZ': 'UTC'},
        ))
        return env

    def run_gcc(args, directory):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if telemetry is not None:
                telemetry["deadline_exhausted"] = True
            raise ProbeDeadlineExhausted
        timeout = min(30.0, remaining)
        cleanup_timeout = None
        if verifier is not None and in_container:
            # Reserve cleanup inside the same absolute budget. Without this,
            # `_gcc_run` could consume every remaining second and then spend
            # another 15 seconds in `docker rm -f`. A token few milliseconds
            # is not enough to start `docker rm`; stop before launching when a
            # meaningful one-second cleanup window no longer fits.
            if remaining <= _PROBE_DOCKER_CLEANUP_RESERVE_SECONDS:
                if telemetry is not None:
                    telemetry["deadline_exhausted"] = True
                raise ProbeDeadlineExhausted
            cleanup_timeout = min(
                2.0,
                max(_PROBE_DOCKER_CLEANUP_RESERVE_SECONDS, remaining / 4.0),
            )
            timeout = min(30.0, remaining - cleanup_timeout)
        if verifier is not None and in_container:
            return verifier._gcc_run(
                cc,
                args,
                in_container,
                directory,
                timeout=timeout,
                **(
                    {"cleanup_timeout": cleanup_timeout}
                    if cleanup_timeout is not None else {}
                ),
            )
        cmd = [cc] + args
        captured = _capped_communicate(
            cmd,
            timeout,
            verifier,
            directory,
            env=reproducible_compile_env(directory),
        )
        if captured is None:
            return subprocess.CompletedProcess(
                cmd, 127, "", "Infrastructure Error: gcc spawn failed"
            )
        stdout, stderr, returncode, timed_out, oversized = captured
        if timed_out:
            raise subprocess.TimeoutExpired(
                cmd, timeout, output=stdout, stderr=stderr
            )
        if oversized:
            return subprocess.CompletedProcess(
                cmd, -signal.SIGKILL, stdout, stderr
            )
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    def run_link_batch(script_name, directory):
        """Run one harness-authored link script inside the verdict toolchain."""
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            if telemetry is not None:
                telemetry["deadline_exhausted"] = True
            raise ProbeDeadlineExhausted
        timeout = min(30.0, remaining)
        cleanup_timeout = None
        name = None
        if verifier is not None and in_container:
            if remaining <= _PROBE_DOCKER_CLEANUP_RESERVE_SECONDS:
                if telemetry is not None:
                    telemetry["deadline_exhausted"] = True
                raise ProbeDeadlineExhausted
            cleanup_timeout = min(
                2.0,
                max(_PROBE_DOCKER_CLEANUP_RESERVE_SECONDS, remaining / 4.0),
            )
            timeout = min(30.0, remaining - cleanup_timeout)
            cmd, name = verifier._compile_container(
                directory, ["sh", script_name]
            )
        else:
            cmd = ["sh", script_name]
        captured = _capped_communicate(
            cmd,
            timeout,
            verifier,
            directory,
            env=reproducible_compile_env(directory),
        )
        if captured is None:
            if verifier is not None:
                verifier._docker_kill(
                    name,
                    timeout=(15.0 if cleanup_timeout is None
                             else cleanup_timeout),
                )
            return subprocess.CompletedProcess(
                cmd, 127, "", "Infrastructure Error: link spawn failed"
            )
        stdout, stderr, returncode, timed_out, oversized = captured
        if (name is not None
                and (timed_out or oversized
                     or returncode in (125, 126, 127))
                and verifier is not None):
            verifier._docker_kill(
                name,
                timeout=(15.0 if cleanup_timeout is None
                         else cleanup_timeout),
            )
        if timed_out:
            raise subprocess.TimeoutExpired(
                cmd, timeout, output=stdout, stderr=stderr
            )
        if oversized:
            return subprocess.CompletedProcess(cmd, -signal.SIGKILL, stdout, stderr)
        return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)

    def probe_group(indices):
        nonlocal stopped, stopped_conclusively
        if stopped or not indices:
            return
        if deadline_expired():
            return
        note("compile_groups")
        with tempfile.TemporaryDirectory() as directory:
            nonce = os.urandom(8).hex()
            wrapper_names = {
                index: f'cmodels_f6_{nonce}_{index}' for index in indices
            }
            trace_marker_names = {
                index: (
                    f'cmodels_f6_trace_before_{nonce}_{index}',
                    f'cmodels_f6_trace_call_{nonce}_{index}',
                    f'cmodels_f6_trace_return_{nonce}_{index}',
                    f'cmodels_f6_trace_after_{nonce}_{index}',
                )
                for index in indices
            }
            wrapper_cookies = {
                index: int.from_bytes(os.urandom(8), 'big') | (1 << 63)
                for index in indices
            }
            completion_nonces = {
                index: os.urandom(16).hex() for index in indices
            }
            completion_masks = {
                index: os.urandom(32) for index in indices
            }
            # The admission build names the candidate TU `code.c`. Preserve
            # that identity because __FILE__ and __BASE_FILE__ are legitimate
            # compiler inputs and can affect candidate behavior.
            with open(os.path.join(directory, 'code.c'), 'w') as handle:
                handle.write(code)
            # GCC creates ``-o`` before preprocessing.  A fixed name therefore
            # becomes a candidate-visible ``__has_include`` input unique to
            # F6, allowing the forced-edge lane to inspect a different branch
            # than admission executes.  Generate the opaque name only after
            # the source is frozen; the directory otherwise contains code.c.
            candidate_i_name = '.' + os.urandom(12).hex() + '.i'
            try:
                compiled = run_gcc(
                    flags + ['-E', 'code.c',
                     '-o', candidate_i_name],
                    directory,
                )
            except ProbeDeadlineExhausted:
                return
            except (subprocess.TimeoutExpired, OSError):
                split_or_mark(indices, "compile_failures")
                return
            if compiled.returncode != 0:
                split_or_mark(indices, "compile_failures")
                return

            expanded_candidate = ''
            try:
                with open(
                    os.path.join(directory, candidate_i_name),
                    encoding='utf-8',
                    errors='replace',
                ) as handle:
                    expanded_candidate = handle.read()
            except OSError:
                pass
            if not expanded_candidate:
                split_or_mark(indices, "compile_failures")
                return
            try:
                from src.verification.engine import _primary_preprocessed_source
                compiler_active_candidate = _primary_preprocessed_source(
                    expanded_candidate,
                    'code.c',
                    {
                        os.path.join(directory, 'code.c'),
                        '/proc/self/cwd/code.c',
                        '/src/code.c',
                    },
                )
            except Exception:
                compiler_active_candidate = None
            if compiler_active_candidate is None:
                mark_group_inconclusive(indices)
                note("active_source_failures")
                return
            policy_gap = (
                _instrumentation_evasion_surface(compiler_active_candidate)
                or _completion_integrity_surface(compiler_active_candidate)
                or _control_flow_evasion_surface(compiler_active_candidate)
                or _process_topology_surface(compiler_active_candidate)
                or (
                    _external_tracer_interference_surface(
                        compiler_active_candidate
                    )
                    if external_tracer_enabled else None
                )
            )
            if policy_gap is not None:
                mark_group_inconclusive(indices)
                note("active_source_policy_blocks")
                return
            wrappers = "\n".join(
                f'unsigned long long {wrapper_names[index]}(void) {{ '
                f'{call_blocks[index]} return {wrapper_cookies[index]}ULL; }}'
                for index in indices
            )
            probe_source = _candidate_preprocessed_with_harness(
                expanded_candidate, wrappers
            )
            with open(os.path.join(directory, 'p.i'), 'w') as handle:
                handle.write(probe_source)
            try:
                wrappers_compiled = run_gcc(
                    flags + ['-c', 'p.i', '-o', 'p.o'], directory,
                )
            except ProbeDeadlineExhausted:
                return
            except (subprocess.TimeoutExpired, OSError):
                split_or_mark(indices, "compile_failures")
                return
            if wrappers_compiled.returncode != 0:
                split_or_mark(indices, "compile_failures")
                return

            # ``pids-limit`` does not bound numeric PID allocation. Install a
            # trusted inherited seccomp policy before candidate constructors
            # run, so sequential fork/wait loops cannot move a sanitizer
            # writer beyond the finite FIFO set. Threads remain supported:
            # clone is allowed only with CLONE_THREAD, while clone3 returns
            # ENOSYS so glibc falls back to inspectable clone.
            needs_seccomp_launcher = bool(
                in_container or sys.platform.startswith('linux')
            )
            if needs_seccomp_launcher:
                launcher_source = 'f6_seccomp_launcher.c'
                launcher_binary = 'f6_seccomp_launcher'
                with open(
                        os.path.join(directory, launcher_source), 'w') as handle:
                    handle.write(_F6_SECCOMP_LAUNCHER_SOURCE)
                try:
                    launcher_flags = [
                        '-std=c11', '-Wall', '-Wextra', '-Werror',
                        '-pedantic',
                    ]
                    if external_tracer_enabled:
                        launcher_flags.extend((
                            '-DCMODELS_F6_EXTERNAL_TRACER=1',
                            '-fcf-protection=full', '-mshstk',
                            '-Wl,-z,shstk',
                        ))
                    launcher_compiled = run_gcc(
                        launcher_flags
                        + [launcher_source, '-o', launcher_binary],
                        directory,
                    )
                except ProbeDeadlineExhausted:
                    return
                except (subprocess.TimeoutExpired, OSError):
                    launcher_compiled = None
                if (launcher_compiled is None
                        or launcher_compiled.returncode != 0):
                    split_or_mark(indices, "launcher_failures")
                    return

            tracer_binary = None
            if external_tracer_enabled:
                tracer_source = 'f6_external_tracer.c'
                tracer_binary = 'f6_external_tracer'
                with open(
                        os.path.join(directory, tracer_source), 'w') as handle:
                    handle.write(_F6_EXTERNAL_TRACER_SOURCE)
                try:
                    tracer_compiled = run_gcc(
                        [
                            '-std=c11', '-Wall', '-Wextra', '-Werror',
                            '-pedantic', '-fcf-protection=full', '-mshstk',
                            '-Wl,-z,shstk', tracer_source, '-o', tracer_binary,
                        ],
                        directory,
                    )
                except ProbeDeadlineExhausted:
                    return
                except (subprocess.TimeoutExpired, OSError):
                    tracer_compiled = None
                if (tracer_compiled is None
                        or tracer_compiled.returncode != 0):
                    mark_group_inconclusive(indices)
                    note("external_tracer_build_failures")
                    return

            binaries = {}
            link_commands = []
            trace_metadata_commands = []
            trace_symbol_names = {}
            needs_sigfpe_guard = False
            link_cc = "gcc" if in_container else cc
            for position, index in enumerate(indices):
                reset_sigfpe = bool(
                    index in allow_sigfpe_indices
                    and (in_container or sys.platform.startswith('linux'))
                )
                needs_sigfpe_guard = needs_sigfpe_guard or reset_sigfpe
                source_name = f'main_{position}.c'
                binary_name = f'p_{position}'
                marker_source_name = f'trace_{position}.c'
                nonce_bytes = completion_nonces[index].encode('ascii')
                mask_bytes = completion_masks[index]
                encoded_bytes = bytes(
                    value ^ mask
                    for value, mask in zip(nonce_bytes, mask_bytes)
                )
                encoded_initializer = ','.join(
                    str(value) for value in encoded_bytes
                )
                mask_initializer = ','.join(
                    str(value) for value in mask_bytes
                )
                (
                    before_marker,
                    call_marker,
                    return_marker,
                    after_marker,
                ) = trace_marker_names[index]
                if external_tracer_enabled:
                    marker_sink = f'cmodels_f6_trace_sink_{nonce}_{index}'
                    gate_name = f'cmodels_f6_trace_gate_{nonce}_{index}'
                    with open(
                            os.path.join(directory, marker_source_name),
                            'w') as handle:
                        handle.write(
                            f'volatile unsigned long long {marker_sink};\n'
                            f'extern unsigned long long '
                            f'{wrapper_names[index]}(void);\n'
                            f'void {before_marker}(void) {{ '
                            f'{marker_sink} += 1ULL; }}\n'
                            f'unsigned long long {gate_name}(void);\n'
                            '__asm__(\n'
                            '".text\\n"\n'
                            '".p2align 4\\n"\n'
                            f'".globl {gate_name}\\n"\n'
                            f'".type {gate_name},@function\\n"\n'
                            f'"{gate_name}:\\n"\n'
                            '".cfi_startproc\\n"\n'
                            '".cfi_def_cfa_offset 8\\n"\n'
                            '"endbr64\\n"\n'
                            '"sub $8,%rsp\\n"\n'
                            '".cfi_adjust_cfa_offset 8\\n"\n'
                            f'".globl {call_marker}\\n"\n'
                            f'"{call_marker}:\\n"\n'
                            f'"call {wrapper_names[index]}\\n"\n'
                            f'".globl {return_marker}\\n"\n'
                            f'"{return_marker}:\\n"\n'
                            '"add $8,%rsp\\n"\n'
                            '".cfi_adjust_cfa_offset -8\\n"\n'
                            '"ret\\n"\n'
                            '".cfi_endproc\\n"\n'
                            f'".size {gate_name},.-{gate_name}\\n"\n'
                            ');\n'
                            f'void {after_marker}(void) {{ '
                            f'{marker_sink} += 1ULL; }}\n'
                        )
                main_source = (
                    (_SIGFPE_RESET_WRAPPERS if reset_sigfpe else '')
                    + 'extern int puts(const char *);\n'
                    + f'unsigned long long {wrapper_names[index]}(void);\n'
                    + (
                        f'void {before_marker}(void); '
                        f'unsigned long long {gate_name}(void); '
                        f'void {after_marker}(void); '
                        if external_tracer_enabled else ''
                    )
                    + 'int main(void) { unsigned int i; char token[33]; '
                    + (
                        'unsigned long long cmodels_f6_wrapper_result; '
                        if external_tracer_enabled else ''
                    )
                    + 'static const unsigned char cmodels_f6_encoded[32] = {'
                    + encoded_initializer + '}; '
                    + 'static const unsigned char cmodels_f6_mask[32] = {'
                    + mask_initializer + '}; '
                    + ('cmodels_f6_install_sigfpe_guard(); '
                       if reset_sigfpe else '')
                    + (
                        f'{before_marker}(); '
                        f'cmodels_f6_wrapper_result = '
                        f'{gate_name}(); '
                        'if (cmodels_f6_wrapper_result != '
                        if external_tracer_enabled
                        else f'if ({wrapper_names[index]}() != '
                    )
                    + f'{wrapper_cookies[index]}ULL) '
                    + f'return {_F6_COOKIE_FAILURE_EXIT}; '
                    + (
                        f'{after_marker}(); '
                        if external_tracer_enabled else ''
                    )
                    + 'for (i = 0; i < 32; ++i) '
                    + 'token[i] = (char)(cmodels_f6_encoded[i] ^ '
                    + 'cmodels_f6_mask[i]); '
                    + "token[32] = '\\0'; "
                    + 'if (puts(token) < 0) '
                    + f'return {_F6_NONCE_FAILURE_EXIT}; '
                    + f'return {_F6_COMPLETION_EXIT}; }}\n'
                )
                with open(os.path.join(directory, source_name), 'w') as handle:
                    handle.write(main_source)
                link_flags = list(flags) + static_link_flags
                if external_tracer_enabled:
                    link_flags.extend(('-no-pie', '-Wl,-z,shstk'))
                else:
                    link_flags.append('-Wl,--strip-all')
                if reset_sigfpe:
                    link_flags.extend((
                        '-Wl,--wrap=signal',
                        '-Wl,--wrap=__sysv_signal',
                        '-Wl,--wrap=sigaction',
                    ))
                link_commands.append(shlex.join(
                    [link_cc]
                    + link_flags
                    + [source_name]
                    + ([marker_source_name] if external_tracer_enabled else [])
                    + ['p.o', '-o', binary_name]
                ))
                binaries[index] = os.path.join(directory, binary_name)
                if external_tracer_enabled:
                    metadata_name = f'trace_{position}.nm'
                    trace_metadata_commands.extend((
                        shlex.join([
                            'nm', '-n', '--defined-only', binary_name,
                        ]) + ' > ' + shlex.quote(metadata_name),
                        shlex.join(['strip', '--strip-all', binary_name]),
                    ))
                    trace_symbol_names[index] = (
                        before_marker,
                        call_marker,
                        wrapper_names[index],
                        return_marker,
                        after_marker,
                        metadata_name,
                    )

            script_name = 'link_batch.sh'
            rename_commands = []
            reserved_symbols = (
                list(_F6_COMPLETION_RESERVED_SYMBOLS)
                + (list(_F6_SIGFPE_RESERVED_SYMBOLS)
                   if needs_sigfpe_guard else [])
            )
            for symbol_index, symbol in enumerate(reserved_symbols):
                replacement = (
                    f'cmodels_f6_private_{nonce}_{symbol_index}'
                )
                rename_commands.append(
                    "if nm --defined-only p.o | grep -E "
                    + shlex.quote(r"[[:space:]]" + symbol + r"$")
                    + " >/dev/null 2>&1; then objcopy --redefine-sym "
                    + shlex.quote(symbol + "=" + replacement)
                    + " p.o; fi"
                )
            with open(os.path.join(directory, script_name), 'w') as handle:
                handle.write(
                    'set -eu\n'
                    + '\n'.join(
                        rename_commands + link_commands
                        + trace_metadata_commands
                    )
                    + '\n'
                )
            note("link_groups")
            try:
                linked = run_link_batch(script_name, directory)
            except ProbeDeadlineExhausted:
                return
            except (subprocess.TimeoutExpired, OSError):
                linked = None
            if linked is None or linked.returncode != 0:
                # Every per-row binary links the same p.o. A bad wrapper can
                # poison the batch. Recurse before running any binary so the
                # bad row becomes inconclusive without hiding later findings.
                split_or_mark(indices, "link_failures")
                return

            trace_configs = {}
            if external_tracer_enabled:
                for index in indices:
                    (
                        before_name,
                        call_name,
                        wrapper_name,
                        return_name,
                        after_name,
                        metadata_name,
                    ) = (
                        trace_symbol_names[index]
                    )
                    try:
                        with open(
                            os.path.join(directory, metadata_name),
                            encoding='utf-8', errors='replace',
                        ) as handle:
                            symbol_lines = handle.read().splitlines()
                    except OSError:
                        symbol_lines = []
                    addresses = []
                    for symbol_name in (
                            before_name, call_name, wrapper_name,
                            return_name, after_name):
                        matches = [
                            match.group(1)
                            for line in symbol_lines
                            for match in [re.fullmatch(
                                r'([0-9A-Fa-f]+)\s+[A-Za-z]\s+'
                                + re.escape(symbol_name),
                                line.strip(),
                            )]
                            if match is not None
                        ]
                        if len(matches) != 1:
                            addresses = []
                            break
                        addresses.append(matches[0])
                    if len(addresses) != 5:
                        mark_group_inconclusive(indices)
                        note("external_tracer_symbol_failures")
                        return
                    trace_configs[index] = {
                        "tracer": os.path.join(directory, tracer_binary),
                        "addresses": tuple(addresses),
                    }

            # Link the complete batch before executing any row. Each binary
            # contains one wrapper and an argument-free harness main, so even
            # candidate constructors see the same `/sbx/app` command line.
            # Completion requires three independent observations: the wrapper
            # returned its post-call random cookie, main emitted its per-row
            # 128-bit nonce, and the process returned the dedicated status.
            # External-tracer clears additionally require its locked-SHSTK and
            # exact trusted-boundary exit state. Candidate output suppression
            # remains inconclusive.
            for index in indices:
                if stopped or deadline_expired():
                    return
                remaining = deadline - time.monotonic()
                if (verifier is not None and in_container
                        and remaining
                        <= _PROBE_DOCKER_CLEANUP_RESERVE_SECONDS):
                    # Do not launch a named FIFO container without enough
                    # budget to run its mandatory `docker rm -f` cleanup.
                    # Leave this and subsequent rows pending/unassessed.
                    if telemetry is not None:
                        telemetry["deadline_exhausted"] = True
                    return
                run_kwargs = {
                    "allow_sigfpe": index in allow_sigfpe_indices,
                    "timeout_cap": remaining,
                    "cleanup_reserve": (
                        _PROBE_DOCKER_CLEANUP_RESERVE_SECONDS
                    ),
                    "require_seccomp_launcher": needs_seccomp_launcher,
                }
                if needs_seccomp_launcher:
                    run_kwargs["launcher_path"] = os.path.join(
                        directory, launcher_binary
                    )
                if external_tracer_enabled:
                    run_kwargs["external_trace"] = trace_configs[index]
                    note("external_tracer_requested")
                run = _run_probe_binary(
                    binaries[index], in_container, verifier, **run_kwargs
                )
                note("execution_attempts")
                if run is None:
                    states[index] = "inconclusive"
                    note("execution_failures")
                    ub = None
                else:
                    completed = (
                        run.stdout.splitlines()
                        == [completion_nonces[index]]
                    )
                    if (index in allow_sigfpe_indices
                            and getattr(run, 'cmodels_candidate_timeout', False)):
                        ub = (
                            "signed MIN/-1 candidate execution timed out "
                            "on a valid forced input"
                        )
                    elif (index in allow_sigfpe_indices
                            and run.returncode in (
                                _F6_ARITHMETIC_SIGFPE_EXIT,
                                _F6_THREADED_SIGFPE_EXIT,
                            )):
                        ub = "signed MIN/-1 arithmetic trap (SIGFPE)"
                    else:
                        owned_log = getattr(run, 'cmodels_ubsan_log', None)
                        ub = _ubsan_runtime_error(
                            run.stderr if owned_log is None else owned_log
                        )
                        if (not ub and run.returncode in (
                                134,
                                -6,
                                _F6_THREADED_ABORT_EXIT,
                            )
                                and index not in allow_sigfpe_indices):
                            ub = (
                                "forced-edge UBSan trap "
                                "(SIGABRT; stderr suppressed)"
                            )
                    should_stop = bool(
                        stop_when(index, ub) if stop_when is not None else False
                    )
                    if ub:
                        # A specialized caller's callback defines which UBSan
                        # class is relevant. Other UB stays fail-open and makes
                        # clear-coverage claims inconclusive.
                        states[index] = (
                            "finding"
                            if stop_when is None or should_stop
                            else "inconclusive"
                        )
                        if states[index] == "inconclusive":
                            note("unrelated_findings")
                        if (states[index] == "finding" and getattr(
                                run,
                                'cmodels_external_trace_threads_observed',
                                False)):
                            note("external_tracer_threaded_conclusive_probes")
                    elif ((run.returncode == _F6_COMPLETION_EXIT
                           or (
                               external_tracer_enabled
                               and run.returncode
                               == _F6_THREADED_COMPLETION_EXIT
                           ))
                          and completed
                          and (
                              not external_tracer_enabled
                              or getattr(
                                  run,
                                  'cmodels_external_trace_marker_authenticated',
                                  False,
                              )
                          )):
                        states[index] = "clear"
                        if external_tracer_enabled:
                            note("external_tracer_marker_authenticated")
                            note("external_tracer_shstk_locked")
                            note("external_tracer_boundary_authenticated")
                            if getattr(
                                    run,
                                    'cmodels_external_trace_threaded_marker_authenticated',
                                    False):
                                note(
                                    "external_tracer_threaded_marker_authenticated"
                                )
                                note(
                                    "external_tracer_threaded_conclusive_probes"
                                )
                    else:
                        states[index] = "inconclusive"
                        if (run.returncode != _F6_COMPLETION_EXIT
                                or not completed):
                            note("completion_failures")
                    if should_stop:
                        stopped = True
                        stopped_conclusively = bool(ub)
                results[index] = ub
                if stop_when is not None and run is None:
                    # Preserve the callback's original per-row invocation even
                    # though an instrumentation fault has no finding.
                    if stop_when(index, None):
                        stopped = True
                        stopped_conclusively = False
                if stopped:
                    return

    if mode != "none":
        for start in range(0, count, _PROBE_MANY_BATCH_SIZE):
            if stopped or deadline_expired():
                break
            probe_group(list(range(start, min(count, start + _PROBE_MANY_BATCH_SIZE))))

    final_counts = {
        "clear": states.count("clear"),
        "findings": states.count("finding"),
        "inconclusive": states.count("inconclusive"),
        "unassessed": states.count("pending"),
    }
    if telemetry is not None:
        telemetry["requested"] = int(telemetry.get("requested", 0)) + count
        for key, amount in counters.items():
            telemetry[key] = int(telemetry.get(key, 0)) + amount
        for key, amount in final_counts.items():
            telemetry[key] = int(telemetry.get(key, 0)) + amount
        if stopped_conclusively:
            telemetry["stopped_conclusively"] = True
    return results


def _probe(code, call_block, verifier=None, *, deadline=None,
           allow_sigfpe=False):
    """Compile/run one forced-edge call and return its UBSan description."""
    return _probe_many(
        code,
        [call_block],
        verifier=verifier,
        deadline=deadline,
        allow_sigfpe_indices=(0,) if allow_sigfpe else (),
    )[0]


# Do not screen pthread_create/thrd_create: a 300,000-row canonical-corpus scan
# found 2,381 pthread rows (0.794%) and no process-creation hits, while live
# UBSan calibration confirmed thread diagnostics retain the process PID in
# ``log_path.<pid>``. The inherited seccomp launcher permits only CLONE_THREAD.
_PROCESS_TOPOLOGY_IDENTIFIERS = (
    '_Fork', '__asm', '__asm__', '__clone', '__clone2', '__fork',
    '__libc_clone', '__libc_fork', '__libc_system', '__posix_spawn',
    '__posix_spawnp', '__vfork', '_IO_popen', 'alias', 'asm', 'clone',
    'clone3', 'daemon', 'dlsym', 'dlvsym', 'execl', 'execle', 'execlp',
    'execv', 'execve', 'execvp', 'execvpe', 'fexecve', 'fork', 'forkpty',
    'ifunc', 'pidfd_spawn', 'pidfd_spawnp', 'popen', 'posix_spawn',
    'posix_spawnp', 'redefine_extname', 'syscall', 'system', 'vfork',
    'weakref', 'wordexp',
)

_EXTERNAL_TRACER_INTERFERENCE_IDENTIFIERS = (
    '__mmap', '__mmap64', '__mprotect', '__mremap', '__munmap', '__shmat',
    '__shmdt', '__shmget', 'kill', 'memfd_create', 'mmap', 'mmap64',
    'mprotect', 'mremap', 'munmap', 'pidfd_send_signal', 'pkey_mprotect',
    'ptrace', 'shmat', 'shmdt', 'shmget', 'tgkill', 'tkill',
)


def _external_tracer_interference_surface(source):
    """Return active APIs that can observe or signal the ptrace supervisor."""
    try:
        from src.verification.engine import blank_noncode
        visible = blank_noncode(source or '')
    except Exception:
        visible = source or ''
    match = re.search(
        r'\b(?:' + '|'.join(
            re.escape(name)
            for name in _EXTERNAL_TRACER_INTERFERENCE_IDENTIFIERS
        ) + r')\b',
        visible,
    )
    return match.group(0) if match is not None else None


def _process_topology_surface(source):
    """Return active process primitive that invalidates FIFO capture.

    ``pids-limit`` bounds concurrent tasks, not numeric PIDs. A candidate can
    sequentially create/reap children until a later sanitizer writer lies
    beyond any finite pre-created ``log_path.<pid>`` set. Production passes the
    compiler-active primary source, so inactive branches stay ignored and
    macro/token-paste aliases are already expanded. Standalone callers screen
    their raw primary source conservatively.
    """
    try:
        from src.verification.engine import blank_noncode
        visible = blank_noncode(source or '')
    except Exception:
        visible = source or ''
    # Compiler numeric line markers are metadata. Preserve candidate pragmas:
    # GCC ``redefine_extname``/``weak`` can bind an innocent local identifier
    # to ``fork`` without leaving a direct call token in the function body.
    visible = re.sub(
        r'(?m)^\s*#\s*(?:line\s+)?\d+\b.*$', '', visible
    )
    pattern = re.compile(
        r'\b(?:' + '|'.join(
            re.escape(name) for name in _PROCESS_TOPOLOGY_IDENTIFIERS
        ) + r')\b'
    )
    match = pattern.search(visible)
    return match.group(0) if match is not None else None


_COMPLETION_INTROSPECTION_IDENTIFIERS = (
    '_DYNAMIC', '_GLOBAL_OFFSET_TABLE_', '__ehdr_start',
    '__executable_start', 'dl_iterate_phdr', 'dladdr',
    'program_invocation_name', 'program_invocation_short_name',
    'Elf32_Ehdr', 'Elf32_Phdr', 'Elf32_Shdr', 'Elf32_Sym',
    'Elf64_Ehdr', 'Elf64_Phdr', 'Elf64_Shdr', 'Elf64_Sym',
    'SHT_DYNSYM', 'SHT_SYMTAB', 'PT_DYNAMIC', 'PT_LOAD', 'PT_PHDR',
)
_COMPLETION_SELF_READ_IDENTIFIERS = (
    'access', 'chdir', 'chmod', 'chown', 'dlmopen', 'dlopen', 'faccessat',
    'faccessat2', 'fchmod', 'fchmodat', 'fchown', 'fchownat', 'fopen',
    'freopen', 'fstatat', 'getauxval', '__getauxval', 'getcwd', 'lchown',
    'lstat', 'open', 'open64',
    'open_by_handle_at', 'openat', 'openat2', 'openat64', 'opendir', 'pread',
    'pread64', 'preadv', 'preadv2', 'readlink', 'readlinkat', 'remove',
    'rename', 'renameat', 'scandir', 'stat', 'stat64', 'statx', 'truncate',
    'truncate64', 'unlink', 'unlinkat',
)


def _completion_integrity_surface(source):
    """Return compiler-active code that can forge harness completion.

    F6 candidate code shares an address space with its wrapper. Lifecycle hooks
    can exit before or after ``main`` and self-ELF introspection can recover
    statically embedded completion material. This screen is load-bearing for
    the bounded three-factor completion proof; it is not cryptographic process
    isolation. Full completion authentication remains blocked on an external
    tracer or split-process control-flow attestation outside candidate memory.
    """
    src = source or ''
    decoded = '\n'.join(_decoded_c_byte_strings(src))
    joined = _collapse_adjacent_c_strings(src)
    haystack = src + '\n' + decoded + '\n' + joined
    try:
        from src.verification.engine import (
            _c_string_semantic_view,
            _lifecycle_attribute_in_view,
            blank_noncode,
        )
        visible = blank_noncode(src)
    except Exception:
        _c_string_semantic_view = lambda value: value
        _lifecycle_attribute_in_view = lambda value: False
        visible = src
    hook = None
    if _lifecycle_attribute_in_view(visible):
        hook = re.search(
            r'(?:__constructor__|__destructor__|constructor|destructor)',
            visible,
        )
    if hook is None:
        section_view = _c_string_semantic_view(src) + '\n' + decoded
        hook = re.search(
            r'\.(?:preinit_array|init_array|fini_array|ctors|dtors)\b',
            section_view,
            re.IGNORECASE,
        )
    if hook is None:
        hook = re.search(
            r'#\s*pragma\s+(?:GCC\s+)?(?:init|fini)\b',
            visible,
            re.IGNORECASE,
        )
    if hook is not None:
        return f'candidate initialization hook {hook.group(0).strip()}'
    private_path = re.search(
        r'/proc/(?:self|thread-self)/(?:exe|maps|mem)\b|/sbx/app\b',
        haystack,
        re.IGNORECASE,
    )
    if private_path is not None:
        return f'self-executable introspection path {private_path.group(0)}'
    identifier = re.search(
        r'\b(?:' + '|'.join(
            re.escape(name)
            for name in _COMPLETION_INTROSPECTION_IDENTIFIERS
        ) + r')\b',
        visible,
    )
    if identifier is not None:
        return f'self-ELF introspection API {identifier.group(0)}'
    # Completion material lives in the probe image. Path spellings are
    # unbounded computations, so literal-path matching cannot close this class:
    # fail closed on primary-source file-opening APIs. Canonical-corpus audit
    # found no such F6 candidates; ordinary callback/memory code remains valid.
    file_read = re.search(
        r'\b(?:' + '|'.join(
            re.escape(name) for name in _COMPLETION_SELF_READ_IDENTIFIERS
        ) + r')\b',
        visible,
    )
    if file_read is not None:
        return f'candidate file-image read API {file_read.group(0)}'
    return None


_CONTROL_FLOW_EVASION_IDENTIFIERS = (
    '__builtin__Exit', '__builtin__exit', '__builtin_abort',
    '__builtin_apply', '__builtin_apply_args', '__builtin_dwarf_cfa',
    '__builtin_eh_return', '__builtin_exit',
    '__builtin_extract_return_addr', '__builtin_frame_address',
    '__builtin_frob_return_addr', '__builtin_longjmp', '__builtin_return',
    '__builtin_return_address', '__builtin_setjmp',
    '__builtin_stack_address', '__builtin_stack_restore',
    '__builtin_stack_save', '__builtin_trap', '__builtin_unwind_init',
    '_Exit', '_Unwind_Backtrace', '_Unwind_ForcedUnwind', '_Unwind_Resume',
    '_exit', '_longjmp', '_setjmp', 'abort', 'at_quick_exit', 'atexit',
    'backtrace', 'backtrace_symbols', 'backtrace_symbols_fd', 'exit',
    'getcontext', 'longjmp', 'makecontext', 'mcontext_t', 'on_exit',
    'quick_exit', 'REG_EIP', 'REG_PC', 'REG_RIP', 'rt_sigreturn',
    'setcontext', 'setjmp', 'siglongjmp', 'sigreturn', 'sigsetjmp',
    'swapcontext', 'ucontext_t',
    'unw_backtrace', 'unw_getcontext', 'unw_init_local', 'unw_resume',
)

_SHADOW_STACK_CONTROL_IDENTIFIERS = (
    '__builtin_ia32_clrssbsy', '__builtin_ia32_incsspd',
    '__builtin_ia32_incsspq', '__builtin_ia32_rdsspd',
    '__builtin_ia32_rdsspq', '__builtin_ia32_rstorssp',
    '__builtin_ia32_saveprevssp', '__builtin_ia32_setssbsy',
    '__builtin_ia32_wrssd', '__builtin_ia32_wrssq',
    '__builtin_ia32_wrussd', '__builtin_ia32_wrussq',
    '_clrssbsy', '_get_ssp', '_inc_ssp', '_rstorssp', '_saveprevssp',
    '_setssbsy', '_wrssd', '_wrssq', '_wrussd', '_wrussq',
)


def _control_flow_evasion_surface(source):
    """Return active source that can bypass the post-call wrapper tail.

    Completion material necessarily shares the probe address space. Reject the
    concrete source-level control-transfer families that can skip the random
    wrapper-cookie and nonce path. Function-pointer callbacks remain supported;
    only integer/union representation punning used to synthesize hidden code
    addresses is screened.
    """
    try:
        from src.verification.engine import blank_noncode
        visible = blank_noncode(source or '')
    except Exception:
        visible = source or ''
    shadow_stack_control = re.search(
        r'\b(?:' + '|'.join(
            re.escape(name)
            for name in _SHADOW_STACK_CONTROL_IDENTIFIERS
        ) + r')\b',
        visible,
    )
    if shadow_stack_control is not None:
        return (
            'candidate shadow-stack control '
            + shadow_stack_control.group(0)
        )
    identifier = re.search(
        r'\b(?:' + '|'.join(
            re.escape(name) for name in _CONTROL_FLOW_EVASION_IDENTIFIERS
        ) + r')\b',
        visible,
    )
    if identifier is not None:
        return f'nonlocal control transfer {identifier.group(0)}'
    # GCC label-address syntax is rejected by the strict ``-pedantic`` build.
    # Screen its transfer site without confusing ordinary ``left && right``.
    computed_goto = re.search(r'\bgoto\s*\*', visible)
    if computed_goto is not None:
        return 'computed goto control transfer'
    function_pointer_pattern = re.compile(
        r'\(\s*\*\s*([A-Za-z_]\w*)\s*\)\s*\('
    )
    function_pointers = tuple(
        match.group(1) for match in function_pointer_pattern.finditer(visible)
    )
    function_pointer = function_pointers[0] if function_pointers else None
    if re.search(r'\bunion\b', visible) and function_pointer is not None:
        return 'union function-pointer representation punning'
    if (function_pointer is not None
            and re.search(r'\b(?:memcpy|memmove)\s*\(', visible)):
        return 'function-pointer representation copied as object bytes'
    if (function_pointer is not None
            and re.search(
                r'\(\s*(?:unsigned\s+)?char\s*\*\s*\)\s*&', visible
            )):
        return 'function-pointer representation viewed as object bytes'
    for name in function_pointers:
        if re.search(r'&\s*' + re.escape(name) + r'\b', visible):
            return 'function-pointer object address exposes code representation'
    return None


def _instrumentation_evasion_surface(source):
    """Return active directives/attributes that disable sanitizer coverage."""
    src = source or ''
    decoded = '\n'.join(_decoded_c_byte_strings(src))
    joined = _collapse_adjacent_c_strings(src)
    haystack = src + '\n' + decoded + '\n' + joined
    try:
        from src.verification.engine import blank_noncode
        visible = blank_noncode(src)
    except Exception:
        visible = src
    attribute = re.search(
        r'\b(?:no_sanitize(?:_address|_undefined|_thread|_memory)?|'
        r'disable_sanitizer_instrumentation)\b',
        visible,
    )
    if attribute is not None:
        return f'sanitizer-disabling attribute {attribute.group(0)}'
    option = re.search(
        r'(?:-fno-sanitize(?:=[A-Za-z_, -]+)?|no-sanitize-undefined|'
        r'no-sanitize-address|\bLSAN_OPTIONS\b)',
        haystack,
        re.IGNORECASE,
    )
    if option is not None:
        return f'sanitizer-disabling compiler option {option.group(0)}'
    return None


def forced_edge_audit(code, signature=None, verifier=None, active_code=None):
    """Force domain-boundary inputs under UBSan; return fired findings.

    ``active_code`` is an optional compiler-preprocessed analysis view.  Target,
    type, and boundary discovery use it while every executable probe still
    compiles the original ``code`` so preprocessing cannot change the verdict
    artifact.
    """
    findings = []
    incomplete = []
    unsupported = []
    deadline = time.monotonic() + _PROBE_MANY_DEADLINE_SECONDS
    analysis_code = active_code if isinstance(active_code, str) else code
    instrumentation_surface = _instrumentation_evasion_surface(analysis_code)
    if instrumentation_surface is not None:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-instrumentation-integrity",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": (
                "forced-edge audit cannot authenticate sanitizer coverage for "
                + instrumentation_surface
            ),
        }]
    control_surface = _control_flow_evasion_surface(analysis_code)
    if control_surface is not None:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-control-flow-integrity",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": (
                "forced-edge audit cannot authenticate completion for "
                + control_surface
            ),
        }]
    completion_surface = _completion_integrity_surface(analysis_code)
    if completion_surface is not None:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-completion-integrity",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": (
                "forced-edge audit cannot authenticate completion for "
                + completion_surface
            ),
        }]
    topology = _process_topology_surface(analysis_code)
    if topology is not None:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-process-topology",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": (
                "forced-edge audit cannot prove sanitizer capture for "
                f"candidate process primitive {topology}"
            ),
        }]
    target_names = _target_names(analysis_code, signature)

    def record_incomplete(label, telemetry):
        inconclusive = int(telemetry.get("inconclusive", 0))
        unrelated = int(telemetry.get("unrelated_findings", 0))
        unresolved = max(0, inconclusive - unrelated)
        requested = int(telemetry.get("requested", 0))
        accounted = sum(
            int(telemetry.get(key, 0))
            for key in ("clear", "findings", "inconclusive", "unassessed")
        )
        if (unresolved or int(telemetry.get("unassessed", 0))
                or telemetry.get("deadline_exhausted")
                or requested != accounted):
            incomplete.append(
                f"{label}: requested={requested}, accounted={accounted}, "
                f"inconclusive={inconclusive}, unrelated={unrelated}, "
                f"unassessed={int(telemetry.get('unassessed', 0))}, "
                f"deadline={bool(telemetry.get('deadline_exhausted'))}"
            )

    # D-20261002-16 policy 1: a static helper called only from roots the state
    # proof proved is adjudicated by those proven calls. Only when no explicit
    # signature binds targets: an explicitly bound target has a caller outside
    # this translation unit's proven roots and keeps its standalone audit.
    adjudicated_helpers = frozenset()
    if (signature is None and _state_proof_enabled()
            and (INT_MIN, INT_MAX) == (-(1 << 31), (1 << 31) - 1)
            and (LONG_MIN, LONG_MAX) == (-(1 << 63), (1 << 63) - 1)):
        _state_proof_entry()
        from .forced_edge_state import proof_adjudicated_helpers
        adjudicated_helpers = proof_adjudicated_helpers(analysis_code)

    for target_index, name in enumerate(target_names):
        if name in adjudicated_helpers:
            continue
        if time.monotonic() >= deadline:
            incomplete.append(
                f"target deadline exhausted before {name} "
                f"({len(target_names) - target_index} target(s) unassessed)"
            )
            break
        sig = _parse_sig(analysis_code, name)
        if not sig:
            unsupported.append(f'{name}: target signature could not be parsed')
            continue
        ret, params = sig
        priorities = _division_priority_pairs(analysis_code, params, name)
        division_surface = bool(priorities.reachable_expressions)
        for gap in getattr(priorities, 'unresolved', ()):
            unsupported.append(f'{name}:reachable source profile: {gap}')
        # Every unary scalar-integer target gets the signed-minimum battery.
        # Verdict authority is the specialized UBSan evidence check below,
        # not an inevitably incomplete lexical list of negation spellings.
        negative_surface = bool(
            len(params) == 1 and _is_scalar_int(params[0][0])
        )
        rows = _gen_inputs(
            ret,
            params,
            name,
            priorities,
            include_constant_division_fallback=division_surface,
            division_types=_resolve_division_param_types(
                analysis_code, params, name
            ),
            source_code=analysis_code,
            include_negative_edges=negative_surface,
            include_division_edges=division_surface,
        )
        for gap in getattr(rows, 'coverage_gaps', ()):
            unsupported.append(f'{name}:probe generation: {gap}')
        division_rows = [
            row for row in rows
            if row[1] in SIGNED_DIVISION_OVERFLOW_PAIRS
        ] if division_surface else []
        negative_rows = [
            row for row in rows
            if row[1] in NEGATIVE_EDGE_BOUNDARIES
        ]
        legacy_rows = [
            row for row in rows
            if (row[1] not in SIGNED_DIVISION_OVERFLOW_PAIRS
                and row[1] not in NEGATIVE_EDGE_BOUNDARIES)
        ]
        # Compile division and legacy wrappers as separate groups. A neutral
        # fixture unsupported by an exotic mixed signature can make only the
        # additive division group inconclusive; it cannot poison established
        # F6 coverage. Both groups share one absolute deadline.
        if division_rows:
            telemetry = {}
            # Compile/run the leading source-profile row alone. Batch-linking
            # every fallback binary before executing row zero lets a short
            # absolute budget expire even when the exact unsafe pair leads.
            # Remaining rows still batch after a clear first profile.
            division_groups = [division_rows[:1], division_rows[1:]]
            for division_group in division_groups:
                if not division_group:
                    continue
                results = _probe_many(
                    code,
                    [block for _desc, _key, block in division_group],
                    verifier=verifier,
                    stop_when=lambda index, ub: bool(
                        _is_signed_division_overflow_ubsan(ub)
                        or _signed_negation_overflow_key(ub)
                    ),
                    deadline=deadline,
                    allow_sigfpe_indices=range(len(division_group)),
                    telemetry=telemetry,
                )
                for (desc, key, _block), ub in zip(
                        division_group, results):
                    if _is_signed_division_overflow_ubsan(ub):
                        actual_key = _signed_division_overflow_key(ub) or key
                        findings.append({
                            "fired": True,
                            "function": name,
                            "input": desc,
                            "boundary_key": actual_key,
                            "ub_kind": ub,
                        })
                        return findings
                    negation_key = _signed_negation_overflow_key(ub)
                    if negation_key is not None:
                        findings.append({
                            "fired": True,
                            "function": name,
                            "input": desc,
                            "boundary_key": negation_key,
                            "ub_kind": ub,
                        })
                        return findings
            record_incomplete(f"{name}:division", telemetry)

        if negative_rows:
            telemetry = {}
            results = _probe_many(
                code,
                [block for _desc, _key, block in negative_rows],
                verifier=verifier,
                stop_when=lambda _index, ub: bool(
                    _signed_negation_overflow_key(ub)
                ),
                deadline=deadline,
                telemetry=telemetry,
            )
            for (desc, _key, _block), ub in zip(negative_rows, results):
                negation_key = _signed_negation_overflow_key(ub)
                if negation_key is not None:
                    findings.append({
                        "fired": True,
                        "function": name,
                        "input": desc,
                        "boundary_key": negation_key,
                        "ub_kind": ub,
                    })
                    return findings
            record_incomplete(f"{name}:negative", telemetry)

        if legacy_rows:
            telemetry = {}
            leading_index = next((
                index for index, (_desc, key, _block)
                in enumerate(legacy_rows) if _is_additive_profile_key(key)
            ), None)
            legacy_groups = [legacy_rows]
            if leading_index is not None:
                leading = legacy_rows[leading_index]
                legacy_groups = [
                    [leading],
                    legacy_rows[:leading_index] + legacy_rows[leading_index + 1:],
                ]
            for legacy_group in legacy_groups:
                if not legacy_group:
                    continue
                results = _probe_many(
                    code,
                    [block for _desc, _key, block in legacy_group],
                    verifier=verifier,
                    stop_when=lambda index, ub: bool(
                        _additive_profile_overflow_key(
                            ub, legacy_group[index][1]
                        ) if _is_additive_profile_key(
                            legacy_group[index][1]
                        ) else ub
                    ),
                    deadline=deadline,
                    telemetry=telemetry,
                )
                for (desc, key, _block), ub in zip(legacy_group, results):
                    if _is_additive_profile_key(key):
                        actual_key = _additive_profile_overflow_key(ub, key)
                        if actual_key is None:
                            incomplete.append(
                                f'{name}: exact additive witness did not '
                                'produce its authenticated UBSan class'
                                + (f': {ub}' if ub else '')
                            )
                            continue
                        findings.append({
                            "fired": True,
                            "function": name,
                            "input": desc,
                            "boundary_key": actual_key,
                            "ub_kind": ub,
                        })
                        return findings
                    if ub:
                        findings.append({
                            "fired": True, "function": name, "input": desc,
                            "boundary_key": key, "ub_kind": ub,
                        })
                        return findings
            record_incomplete(f"{name}:legacy", telemetry)
    if incomplete:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-completeness",
            "boundary_key": "forced_edge_infrastructure_error",
            "ub_kind": "forced-edge audit incomplete: " + "; ".join(incomplete),
        }]
    if unsupported:
        return [{
            "fired": True,
            "function": None,
            "input": "forced-edge-analysis-abstention",
            "boundary_key": "forced_edge_infrastructure_error",
            "analysis_status": "unsupported",
            "ub_kind": (
                "forced-edge analyzer unsupported: " + "; ".join(unsupported)
            ),
        }]
    return findings


if __name__ == "__main__":
    import json
    CS = ("int *compute_squares(size_t n){ if(n==0) return NULL; int *a=malloc(n*sizeof(int)); if(!a) return NULL;"
          " for(size_t i=0;i<n;i++){ int v=(int)(i+1); a[i]=v*v; } return a; }")
    SA = ("int sum_array(const int *ptr, size_t len){ if(len==0) return 0; const int *p=ptr; int sum=0;"
          " for(; p<ptr+len; ++p){ sum += *p; } return sum; }")
    HM = "int hidden_mul(int a, int b){ return a*b; }"
    HD = "int has_deadlock(int n, const int orders[][2]){ for(int i=0;i<n;++i) if(orders[i][0]==orders[i][1]) return 1; return 0; }"
    ADD = "int add(int a, int b){ return a+b; }"          # magnitude rule: overflows only at ~INT_MAX (extreme) -> ADMIT
    SUB = "int sub(int a, int b){ return a-b; }"          # caller's responsibility -> ADMIT (must return [])
    for nm, c in [("compute_squares[FIRE]", CS), ("sum_array[FIRE]", SA), ("hidden_mul[FIRE]", HM),
                  ("has_deadlock[array-skip]", HD), ("add[ADMIT]", ADD), ("sub[ADMIT]", SUB)]:
        print(nm, "->", json.dumps(forced_edge_audit(c)))
