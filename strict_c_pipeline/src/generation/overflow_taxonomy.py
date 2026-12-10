"""Single source of truth for arithmetic RESULT-overflow boundaries (F6).

Shared by two layers so they CANNOT drift (the S9 "one shared constant" property applied to the overflow
boundary spec):
  - GENERATION (rule-9 in teacher.py): renders these as the concrete boundary-test examples the teacher
    MUST exercise -- via ``rule9_boundary_examples()``.
  - GATE (agent's forced-edge audit / edge_battery): imports the scalar,
    negative-edge, and signed-pair APIs and FORCES each supported candidate
    under UBSan, catching whichever fires.

The boundary is where the RESULT (or an intermediate) first overflows the result type -- which for an
AMPLIFYING operation is a SMALL input (n*n overflows int at n=46341, NOT at n near INT_MAX), and a
near-limit input only for an ADDITIVE op. Keyed by (result_ctype, op_class) -> the SMALLEST input magnitude
at which that op overflows the result type.

import path (both layers, run from repo root with strict_c_pipeline on sys.path):
    from src.generation.overflow_taxonomy import RESULT_OVERFLOW_BOUNDARIES, candidate_boundary_set
"""

INT_MAX = 2147483647            # 2**31 - 1
INT_MIN = -2147483648           # -2**31 -- the asymmetric edge: |INT_MIN| = INT_MAX + 1 is unrepresentable
LONG_MAX = 9223372036854775807  # 2**63 - 1 (LP64)
LONG_MIN = -9223372036854775808  # -2**63 -- the corresponding LP64 asymmetric edge

# (result type, op class) -> smallest input magnitude at which the op overflows the result type.
RESULT_OVERFLOW_BOUNDARIES = {
    ("int",  "add"):       INT_MAX,      # a + b overflows just past INT_MAX
    ("int",  "mul"):       46341,        # n*n: 46341^2 = 2_147_488_281 > INT_MAX (floor(sqrt(INT_MAX))=46340)
    ("int",  "cube"):      1291,         # n^3: 1291^3 > INT_MAX (floor(cbrt(INT_MAX))=1290)
    ("int",  "factorial"): 13,           # 13! = 6_227_020_800 > INT_MAX (12! = 479_001_600 fits)
    ("int",  "shl"):       31,           # 1 << 31 overflows signed int
    ("long", "mul"):       3037000500,   # n*n: floor(sqrt(LONG_MAX))=3_037_000_499, +1 overflows
    ("long", "factorial"): 21,           # 21! > LONG_MAX (20! fits)
}

# Always-relevant edges independent of op (degenerate sizes / off-by-one).
_UNIVERSAL_EDGES = (0, 1, 2, INT_MAX - 1, INT_MAX)

# Negative-edge boundaries: the signed-minimum unary-overflow UB class. KEPT SEPARATE from
# RESULT_OVERFLOW_BOUNDARIES / candidate_boundary_set (the amplifying superset the gate magnitude-filters
# into _AMP) -- signed minima are probed via a dedicated UNARY path (negate / abs), NOT the positive-magnitude
# filter. A unary op at a signed minimum is the SYMMETRIC defect to n*n at its square-root boundary: UB at a
# valid input while claiming full-domain correctness -- e.g. `long my_abs(long n){return n<0?-n:n;}` is UB at
# LONG_MIN just as the int form is at INT_MIN.
NEGATIVE_EDGE_BOUNDARIES = {
    ("int", "neg"): INT_MIN,
    ("long", "neg"): LONG_MIN,
}

# Signed division has one different boundary shape: MIN / -1 overflows even
# though both operands are individually representable. Keep these ordered
# pairs separate from the scalar sets so a consumer cannot accidentally lift
# them into a diagonal (MIN, MIN) battery and claim the pair is covered.
SIGNED_DIVISION_OVERFLOW_PAIRS = {
    ("int", "div"): (INT_MIN, -1),
    ("long", "div"): (LONG_MIN, -1),
}


def _signed_division_pair_examples():
    """Render symbolic and exact pair values from the shared division table."""
    int_numerator, int_denominator = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]
    long_numerator, long_denominator = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]
    return (
        f"INT_MIN / {int_denominator} ({int_numerator} / {int_denominator}) and "
        f"LONG_MIN / {long_denominator} ({long_numerator} / {long_denominator})"
    )


def _compact_signed_division_pair_examples():
    """Render the pair table tersely enough for the v1 prompt budget."""
    int_pair = SIGNED_DIVISION_OVERFLOW_PAIRS[("int", "div")]
    long_pair = SIGNED_DIVISION_OVERFLOW_PAIRS[("long", "div")]
    if int_pair == (INT_MIN, -1) and long_pair == (LONG_MIN, -1):
        return "signed MIN/-1"
    return f"{int_pair[0]}/{int_pair[1]},{long_pair[0]}/{long_pair[1]}"


def negative_edge_set():
    """Signed-minimum edges F6 probes via its dedicated UNARY path (NOT the amplifying filter)."""
    return sorted(set(NEGATIVE_EDGE_BOUNDARIES.values()))


def candidate_boundary_set():
    """The UNION of every boundary input + the universal edges -- the forced-edge SUPERSET the gate probes.
    The gate forces ALL of these under UBSan and flags whichever produces UB; over-including is free (no
    false-positives -- a correct impl, e.g. a long-return square at 46341, simply doesn't fault), so the
    audit need not infer the exact op/type in advance. Returns a sorted list."""
    return sorted(set(_UNIVERSAL_EDGES) | set(RESULT_OVERFLOW_BOUNDARIES.values()))


def rule9_boundary_examples():
    """Render the per-op boundaries as the concrete examples rule-9 cites (the GENERATION layer), so the
    prompt's worked examples are sourced from the SAME table the gate enforces -- they cannot drift.

    Every value is interpolated from the shared scalar, negative-edge, or
    signed-pair tables (matching ``compact_rule9_boundary_examples``);
    previously this string hardcoded magnitudes, so the "cannot drift" claim
    was maintained by hand."""
    b = RESULT_OVERFLOW_BOUNDARIES
    n = NEGATIVE_EDGE_BOUNDARIES
    return (f"n*n overflows int at n={b[('int', 'mul')]}, n^3 at n={b[('int', 'cube')]}, "
            f"n! at n={b[('int', 'factorial')]}, 1<<n at n={b[('int', 'shl')]}; a+b overflows just past "
            f"INT_MAX ({b[('int', 'add')]}); -(n) and abs(n) overflow at n=INT_MIN "
            f"({n[('int', 'neg')]}) or, for long, LONG_MIN ({n[('long', 'neg')]}); "
            f"{_signed_division_pair_examples()} overflow their signed result; "
            f"a long n*n "
            f"overflows at n={b[('long', 'mul')]} (so a SMALL input for amplifying ops, a near-INT_MAX input "
            "for additive ops, and the signed type minimum for unary negate/abs)")


def compact_rule9_boundary_examples():
    """Short v1 prompt rendering sourced from the same boundary table."""
    b = RESULT_OVERFLOW_BOUNDARIES
    return (
        f"n*n overflows int at n={b[('int', 'mul')]}; "
        f"cube={b[('int', 'cube')]}; fact={b[('int', 'factorial')]}; "
        f"shl={b[('int', 'shl')]}; add>INT_MAX; "
        f"div={_compact_signed_division_pair_examples()} overflows"
        # NOTE: unary signed-minimum negate/abs stays in the full rendering only
        # to keep the v1 prompt compact. The ordered division pair is included
        # here because a scalar-only example cannot communicate that boundary.
    )
