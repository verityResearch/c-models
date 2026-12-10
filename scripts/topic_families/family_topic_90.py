"""Candidate-template family for strict-C generation, COMPLEXITY-TIERED.

Topic: Undefined Behavior Cartography: Classifying signed overflow vs defined
unsigned wraparound.

Every tier maps the SAME cartography this topic is about WITHOUT ever invoking
the undefined behavior it classifies:

  * The DEFINED side -- `(uint32_t)a + (uint32_t)b` -- wraps modulo 2^32 by
    ISO C11 6.2.5p9. Generated translation units assert the required exact-width
    integer model before relying on that deterministic result.
  * The (would-be) UNDEFINED side -- the *signed* `a + b`, undefined on overflow
    by ISO C11 6.5p5 -- is only ever CLASSIFIED, never performed. Generated `a`
    is non-negative, so negative underflow is impossible. Positive overflow is
    classified by representing `a` as its unsigned distance below `INT_MAX` and
    checking whether the positive increment exceeds that distance. This is the
    SEI CERT INT32-C precondition without signed subtraction or addition.

The entry point is `int f_{idx}(int seed)` returning a scalar `int`. The seed is
immediately reduced modulo a small modulus (`< 1000`). Tiers 1 and 3 then
recenter bounded values near `INT_MAX` without overflowing, so every classifier
operand remains rigorously bounded on any seed, including the F6 forced
amplifying edges. Each tier is a
structurally distinct skeleton that builds a small set of operand pairs from the
seed, classifies each pair (signed-overflow vs defined-wrap), and folds the
classification into a scalar via a progressively richer pipeline:

  tier 0 -- compact baseline: iterate bounded pairs, classify each pair, and
            accumulate a modular checksum.
  tier 1 -- tier 0 + a pre/post pipeline: bounded distance/increment operands
            represent a signed window where pairs genuinely cross the overflow
            boundary, then a filter pass folds only the overflowing class.
  tier 2 -- a record data structure: parse each pair into a `struct Pair`
            {distance, b_magnitude, b_nonnegative, wrap, overflows}, then fold
            TWO computed quantities (defined-wrap checksum and overflow count).
  tier 3 -- heap + singly-linked list + recursion: store each classified pair
            within one exact node arena, recenter pairs near INT_MAX, traverse
            once to total the defined wraps modularly,
            then recursively sum the wrap of only the overflowing-class nodes;
            the one exact arena is freed on every successful path.

Every tier is self-complete warning-clean ISO C11 under
`-Wall -Wextra -Werror -pedantic -fanalyzer` + ASan/UBSan, returns a scalar int
from `f_{idx}(int seed)`, discriminates on seed (>=3 asserts, >=2 distinct
expected from a Python oracle that EXACTLY mirrors the C bit-for-bit, with
floored modulo on both sides), is F6-overflow-safe (operands bounded in a small
window, the classifier never performs the signed add, and positive generated C
uses no division, remainder, signed negation, or arithmetic product), cites ISO
C11 + SEI CERT INT32-C/MEM31-C, and frees every malloc.
"""

from functools import lru_cache

# 32-bit unsigned modulus -- the defined wrap width for ``uint32_t``.
_U32 = 1 << 32
_INT_MIN = -(1 << 31)
_INT_MAX = (1 << 31) - 1


def _fmod(x, m):
    """Floored (non-negative) modulo -- mirrors the C ``((x %% m) + m) %% m``."""
    return ((x % m) + m) % m


def _u32_wrap(a, b):
    """Defined unsigned wrap of a + b in [0, 2^32) -- mirrors (unsigned)a+(unsigned)b."""
    return ((a % _U32) + (b % _U32)) % _U32


def _signed_overflows(a, b):
    """INT32-C precondition mirror: True iff the math a + b leaves [INT_MIN, INT_MAX].

    Generated C computes the same predicate from an unsigned INT_MAX distance
    and increment, without performing either signed operation. The Python
    oracle keeps the direct mathematical branch structure for clarity.
    """
    if b > 0:
        return a > _INT_MAX - b
    if b < 0:
        return a < _INT_MIN - b
    return False


def family_topic_90(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_{}".format(idx)

    # Per-idx constants (deterministic, vary structure/constants so bodies are
    # globally unique). All small so every operand stays in a tiny window.
    n, mod, mul, add = _level_params(idx)
    seeds = _seeds_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mod, mul, add, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mod, mul, add, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mod, mul, add, seeds)
    return _level3(idx, fn, n, mod, mul, add, seeds)


def _level_params(idx):
    return (5 + idx % 4, 17 + idx % 23, 1 + idx % 6, idx % 13)


def _oracle_topic_90(seed, idx, complexity=0):
    """Canonical exact-width oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    n, mod, mul, add = _level_params(idx)
    pairs = [_operands_py(seed, i, n, mod, mul, add) for i in range(n)]
    if complexity == 1 or complexity == 3:
        pairs = [(_INT_MAX - a, (b % mod) + 1) for a, b in pairs]
    wraps = [_u32_wrap(a, b) % mod for a, b in pairs]
    flags = [int(_signed_overflows(a, b)) for a, b in pairs]
    wrap_total = sum(wraps) % mod
    if complexity == 0:
        return (wrap_total + sum(flags)) % mod
    if complexity == 1:
        return sum(wrap for wrap, flag in zip(wraps, flags) if flag) % mod
    if complexity == 2:
        return (wrap_total + sum(flags) * 7) % mod
    overflow_total = sum(wrap for wrap, flag in zip(wraps, flags) if flag) % mod
    return (wrap_total + overflow_total) % mod


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark calls whose unsafe classifier replacement performs signed UB."""
    complexity = max(0, min(int(complexity), 3))
    n, mod, mul, add = _level_params(idx)
    pairs = [_operands_py(seed, i, n, mod, mul, add) for i in range(n)]
    if complexity in (1, 3):
        pairs = [(_INT_MAX - a, (b % mod) + 1) for a, b in pairs]
    if any(_signed_overflows(a, b) for a, b in pairs):
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_90(seed, idx, complexity)


def _perform_topic_90_unsafe_signed_add(source):
    """Replace the distance comparison with the forbidden signed addition."""
    safe = (
        "    if (active != 0U) {\n"
        "        return increment > distance;\n"
        "    }\n"
        "    return 0;\n"
    )
    unsafe = (
        "    if (active != 0U) {\n"
        "        volatile int a = INT_MAX - (int)distance;\n"
        "        volatile int b = (int)increment;\n"
        "        volatile int sum = a + b;\n"
        "        return sum < a;\n"
        "    }\n"
        "    return 0;\n"
    )
    if source.count(safe) != 1:
        raise ValueError(
            "topic-90 signed-overflow hook requires exactly one classifier")
    return source.replace(safe, unsafe, 1)


def _topic_90_branch_states(seed, idx):
    """Return defined-wrap and classification states for all four tiers."""
    n, mod, mul, add = _level_params(idx)
    base = [_operands_py(seed, i, n, mod, mul, add) for i in range(n)]
    recentered = [(_INT_MAX - a, (b % mod) + 1) for a, b in base]
    base_states = {
        "u32_wrap" if a + b < 0 else "u32_no_wrap"
        for a, b in base
    } | {
        "b_positive" if b > 0 else "b_nonpositive"
        for _a, b in base
    }
    edge_states = {
        "signed_overflow" if _signed_overflows(a, b) else "signed_no_overflow"
        for a, b in recentered
    }
    return (base_states, edge_states, base_states, edge_states)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering the exact seed-modulus behavior."""
    mod = _level_params(idx)[1]
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level, states in enumerate(_topic_90_branch_states(seed, idx)):
            reachable[level].update(states)
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level, states in enumerate(_topic_90_branch_states(seed, idx)):
            covered[level].update(states)
            outputs[level].add(_oracle_topic_90(seed, idx, level))
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(_topic_90_branch_states(seed, idx)[level] - covered[level])
                + int(len(outputs[level]) < 2 and _oracle_topic_90(seed, idx, level) not in outputs[level])
                for level in range(4)
            ),
        )
        selected.append(best)
        for level, states in enumerate(_topic_90_branch_states(best, idx)):
            covered[level].update(states)
            outputs[level].add(_oracle_topic_90(best, idx, level))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    return tuple(selected)


_TOPIC = (
    "Undefined Behavior Cartography: Classifying signed overflow vs "
    "defined unsigned wraparound"
)


# Shared C snippet: derive operand a_i, b_i for index i from the seed, both
# bounded. ``a`` ranges over [0, mod); ``b`` is recentered to [-half, mod-half)
# so both signs occur. Because ``a`` is non-negative, negative ``b`` cannot
# underflow; positive ``b`` exercises the INT32-C overflow precondition.
def _operands_py(seed, i, n, mod, mul, add):
    half = mod // 2
    a = _fmod(seed + i * mul + add, mod)
    b = _fmod(seed * 2 + i * mul, mod) - half
    return a, b


def _operands_unvalidated_py(seed, i, n, mod, mul, add):
    """Mirror MIN-safe magnitude reduction without negative complementation."""
    del n
    seed_mod = abs(seed) % mod
    a = (seed_mod + i * mul + add) % mod
    b = (seed_mod * 2 + i * mul) % mod - mod // 2
    return a, b


def _oracle_topic_90_unvalidated(seed, idx, complexity=0):
    """Mirror every tier after omitting negative-residue complementation."""
    complexity = max(0, min(int(complexity), 3))
    n, mod, mul, add = _level_params(idx)
    pairs = [
        _operands_unvalidated_py(seed, i, n, mod, mul, add)
        for i in range(n)
    ]
    if complexity in (1, 3):
        pairs = [(_INT_MAX - a, (b % mod) + 1) for a, b in pairs]
    wraps = [_u32_wrap(a, b) % mod for a, b in pairs]
    flags = [int(_signed_overflows(a, b)) for a, b in pairs]
    wrap_total = sum(wraps) % mod
    if complexity == 0:
        return (wrap_total + sum(flags)) % mod
    if complexity == 1:
        return sum(
            wrap for wrap, flag in zip(wraps, flags) if flag) % mod
    if complexity == 2:
        return (wrap_total + sum(flags) * 7) % mod
    overflow_total = sum(
        wrap for wrap, flag in zip(wraps, flags) if flag) % mod
    return (wrap_total + overflow_total) % mod


def _remove_topic_90_negative_seed_correction(source, idx):
    """Remove exactly the negative-residue complementation step."""
    correction = (
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = CART_MOD_%d - rem;\n" % idx +
        "    }\n"
    )
    if source.count(correction) != 1:
        raise ValueError(
            "topic-90 input-validation hook requires exactly one correction")
    return source.replace(correction, "", 1)


def _emit_math_helpers(idx, mod, *, include_scale=False):
    """Emit exact-width, MIN-safe bounded arithmetic without /, %, or product."""
    scale = (
        "static unsigned cart_scale_%d(unsigned value, unsigned count) {\n" % idx +
        "    unsigned result = 0U;\n"
        "    for (unsigned step = 0U; step < count; ++step) {\n"
        "        result = cart_add_%d(result, value);\n" % idx +
        "    }\n"
        "    return result;\n"
        "}\n\n"
        if include_scale else ""
    )
    return (
        "#define CART_MOD_%d %dU\n" % (idx, mod) +
        "#define CART_NONNEG_%d %dU\n\n" % (idx, mod - mod // 2) +
        "static unsigned cart_add_%d(unsigned left, unsigned right) {\n" % idx +
        "    unsigned sum = left + right;\n"
        "    if (sum >= CART_MOD_%d) {\n" % idx +
        "        sum -= CART_MOD_%d;\n" % idx +
        "    }\n"
        "    return sum;\n"
        "}\n\n" +
        scale +
        "static unsigned cart_reduce_full_%d(unsigned value) {\n" % idx +
        "    unsigned rem = 0U;\n"
        "    unsigned mask = ~0U;\n"
        "    mask -= mask >> 1U;\n"
        "    while (mask != 0U) {\n"
        "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        "        rem = (rem << 1U) | top;\n"
        "        if (rem >= CART_MOD_%d) {\n" % idx +
        "            rem -= CART_MOD_%d;\n" % idx +
        "        }\n"
        "        mask >>= 1U;\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static unsigned cart_norm_%d(int value) {\n" % idx +
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) {\n"
        "        magnitude = 0U - magnitude;\n"
        "    }\n"
        "    unsigned rem = cart_reduce_full_%d(magnitude);\n" % idx +
        "    if (value < 0 && rem != 0U) {\n"
        "        rem = CART_MOD_%d - rem;\n" % idx +
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        "static int sov_%d(unsigned distance, unsigned increment, unsigned active) {\n" % idx +
        "    if (active != 0U) {\n"
        "        return increment > distance;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
    )


def _emit_operand_cursor_setup(idx, add):
    """Initialize exact a and centered-b residue cursors from the seed."""
    return (
        "    unsigned seed_cursor = cart_norm_%d(seed);\n" % idx +
        "    unsigned a_cursor = cart_add_%d(seed_cursor, %dU);\n" % (idx, add) +
        "    unsigned b_cursor = cart_add_%d(seed_cursor, seed_cursor);\n" % idx +
        "    b_cursor = cart_add_%d(b_cursor, CART_NONNEG_%d);\n" % (idx, idx)
    )


def _emit_operand_cursor_advance(idx, mul):
    return (
        "        a_cursor = cart_add_%d(a_cursor, %dU);\n" % (idx, mul) +
        "        b_cursor = cart_add_%d(b_cursor, %dU);\n" % (idx, mul)
    )


def _emit_base_pair_c(idx, mul):
    """Emit the small signed pair through unsigned sign/magnitude bits."""
    return (
        "        unsigned b_nonnegative = b_cursor < CART_NONNEG_%d ? 1U : 0U;\n" % idx +
        "        unsigned b_magnitude = b_nonnegative != 0U\n"
        "            ? b_cursor : CART_MOD_%d - b_cursor;\n" % idx +
        "        uint32_t b_bits = b_nonnegative != 0U\n"
        "            ? (uint32_t)b_magnitude : (uint32_t)(0U - b_magnitude);\n"
        "        uint32_t wrap = (uint32_t)a_cursor + b_bits;\n"
        "        unsigned wrap_residue = cart_reduce_full_%d((unsigned)wrap);\n" % idx +
        "        unsigned distance = (unsigned)INT_MAX - a_cursor;\n"
        "        unsigned ov = (unsigned)sov_%d(\n" % idx +
        "            distance, b_magnitude, b_nonnegative);\n" +
        _emit_operand_cursor_advance(idx, mul)
    )


def _emit_recentered_pair_c(idx, mul):
    """Emit an INT_MAX-distance pair with both classifier branches reachable."""
    return (
        "        unsigned distance = a_cursor;\n"
        "        unsigned increment = b_cursor + 1U;\n"
        "        uint32_t a_bits = (uint32_t)INT_MAX - (uint32_t)distance;\n"
        "        uint32_t wrap = a_bits + (uint32_t)increment;\n"
        "        unsigned wrap_residue = cart_reduce_full_%d((unsigned)wrap);\n" % idx +
        "        unsigned ov = (unsigned)sov_%d(distance, increment, 1U);\n" % idx +
        _emit_operand_cursor_advance(idx, mul)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- compact baseline: classify each pair, modular checksum.          #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mod, mul, add, seeds):
    exps = [_oracle_topic_90(seed, idx, 0) for seed in seeds]
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        "_Static_assert(INT_MAX == 2147483647, \"topic 90 requires 32-bit int\");\n"
        "_Static_assert(UINT_MAX == UINT32_MAX, \"topic 90 requires uint32_t unsigned\");\n\n" +
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        _emit_operand_cursor_setup(idx, add) +
        "    unsigned acc = 0U;\n"
        "    for (unsigned int i = 0U; i < %dU; ++i) {\n" % n +
        _emit_base_pair_c(idx, mul) +
        "        acc = cart_add_%d(acc, wrap_residue);\n" % idx +
        "        acc = cart_add_%d(acc, ov);\n" % idx +
        "    }\n"
        "    return (int)acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d charts the boundary between defined and undefined integer arithmetic over %d "
        "seed-derived operand pairs. A MIN-safe bit reducer and two bounded residue cursors derive "
        "a in [0, %d) and b in [-%d, %d) without division, remainder, signed negation, or products. "
        "The C represents b by an unsigned sign/magnitude pair and its exact uint32_t bits, so per "
        "SEI CERT INT30-C/INT32-C no operand or accumulator can overflow. For each pair it computes "
        "the DEFINED uint32_t wrap, which ISO C11 6.2.5p9 defines modulo 2^32 on the asserted model, "
        "and separately CLASSIFIES whether signed a + b would be undefined (ISO C11 6.5p5) by "
        "comparing a positive increment with a's distance from INT_MAX. Negative underflow is "
        "impossible because a is non-negative and b is tiny. Thus classification never performs "
        "the signed add, and bounded subtraction/repeated addition keeps every residue below %d. Distinct "
        "seeds yield distinct checksums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod // 2, mod - mod // 2, mod)
    )
    instruction = (
        "Implement int %s(int seed): for %d seed-derived bounded operand pairs (a,b), compute the defined "
        "unsigned wraparound of a+b and classify (without performing it) whether the signed a+b would "
        "overflow, then return the modular checksum (mod %d) of the reduced wraps plus the overflow flags." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a recenter pre-pass and an overflow-class filter fold.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mod, mul, add, seeds):
    # Recenter each `a` toward the positive limit as INT_MAX - a (a in [0, mod)),
    # and force b strictly positive in [1, mod]. The pair (INT_MAX - a) + b then
    # signed-overflows EXACTLY when b > a -- a genuine, seed-varying ~half split,
    # so the overflow-class filter fold is non-trivial and discriminating.
    exps = [_oracle_topic_90(seed, idx, 1) for seed in seeds]
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        "_Static_assert(INT_MAX == 2147483647, \"topic 90 requires 32-bit int\");\n"
        "_Static_assert(UINT_MAX == UINT32_MAX, \"topic 90 requires uint32_t unsigned\");\n\n" +
        _emit_math_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        _emit_operand_cursor_setup(idx, add) +
        "    unsigned total = 0U;\n"
        "    for (unsigned int i = 0U; i < %dU; ++i) {\n" % n +
        _emit_recentered_pair_c(idx, mul) +
        "        if (ov != 0U) {\n"
        "            total = cart_add_%d(total, wrap_residue);\n" % idx +
        "        }\n"
        "    }\n"
        "    return (int)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a recentered distance/increment pass and an overflow-class filter fold to the baseline "
        "cartography. A MIN-safe bit reducer and two bounded cursors derive %d tiny distances in [0, %d) "
        "and positive increments in [1, %d] without division, remainder, negation, or products. The "
        "conceptual signed pair (INT_MAX-distance)+increment overflows EXACTLY when increment > distance, "
        "a genuine seed-varying split. Stage 2 classifies that relation directly, without performing the "
        "undefined ISO C11 6.5p5 add, and folds the DEFINED uint32_t bit-pattern addition (6.2.5p9) of only "
        "the overflowing class into a bounded modular total. Per SEI CERT INT30-C/INT32-C, all positive "
        "source arithmetic is unsigned and each stored residue remains below %d. Distinct "
        "seeds yield distinct totals, so the testbench discriminates against a constant-return stub." %
        (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): derive %d bounded operands, recenter each `a` to INT_MAX - a and each "
        "`b` to a positive value, then return the modular sum (mod %d) of the defined unsigned wraparound "
        "of only those recentered pairs whose signed addition would overflow (classified without performing "
        "it)." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct Pair record + two computed quantities folded together.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mod, mul, add, seeds):
    exps = [_oracle_topic_90(seed, idx, 2) for seed in seeds]
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n\n"
        "_Static_assert(INT_MAX == 2147483647, \"topic 90 requires 32-bit int\");\n"
        "_Static_assert(UINT_MAX == UINT32_MAX, \"topic 90 requires uint32_t unsigned\");\n\n" +
        _emit_math_helpers(idx, mod, include_scale=True) +
        "struct Pair_%d {\n" % idx +
        "    unsigned distance;\n"
        "    unsigned b_magnitude;\n"
        "    unsigned b_nonnegative;\n"
        "    unsigned wrap;\n"
        "    unsigned overflows;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_operand_cursor_setup(idx, add) +
        "    struct Pair_%d recs[%d];\n" % (idx, n) +
        "    for (unsigned int i = 0U; i < %dU; ++i) {\n" % n +
        _emit_base_pair_c(idx, mul) +
        "        recs[i].distance = distance;\n"
        "        recs[i].b_magnitude = b_magnitude;\n"
        "        recs[i].b_nonnegative = b_nonnegative;\n"
        "        recs[i].wrap = wrap_residue;\n"
        "        recs[i].overflows = ov;\n"
        "    }\n"
        "    /* Quantity 1: modular checksum of the defined wraps. */\n"
        "    unsigned int wsum = 0U;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        wsum = cart_add_%d(wsum, recs[i].wrap);\n" % idx +
        "    }\n"
        "    /* Quantity 2: count of the (would-be) signed-overflow class. */\n"
        "    unsigned int ocount = 0U;\n"
        "    for (int i = 0; i < %d; ++i) {\n" % n +
        "        ocount = cart_add_%d(ocount, recs[i].overflows);\n" % idx +
        "    }\n"
        "    unsigned weighted_count = cart_scale_%d(ocount, 7U);\n" % idx +
        "    return (int)cart_add_%d(wsum, weighted_count);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d parses %d seed-derived pairs into a `struct Pair` record array holding the exact INT_MAX "
        "distance, signed-b magnitude/sign, DEFINED unsigned-wrap residue (mod %d), and overflow "
        "classification, then folds TWO quantities into one result. MIN-safe normalization and bounded "
        "residue cursors avoid division, remainder, negation, and products. The uint32_t wrap is modulo "
        "2^32 on the asserted exact-width model (ISO C11 6.2.5p9); classification compares the increment "
        "with the distance without performing the potentially undefined signed add (ISO C11 6.5p5). "
        "Per SEI CERT INT30-C/INT32-C, every positive-source operation is unsigned and bounded below %d. "
        "Quantity 1 is the wrap checksum and quantity 2 the overflow count; bounded repeated addition "
        "applies its weight. Distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub." %
        (idx, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): parse %d seed-derived pairs into a struct array of {INT_MAX-distance, "
        "signed-b magnitude/sign, defined-wrap residue, overflow-flag}, then return (modular wrap "
        "checksum + 7 * overflow-class count) mod %d." %
        (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap + singly-linked list + two traversals (one recursive).      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mod, mul, add, seeds):
    exps = [_oracle_topic_90(seed, idx, 3) for seed in seeds]
    code = (
        "#include <limits.h>\n"
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        "_Static_assert(INT_MAX == 2147483647, \"topic 90 requires 32-bit int\");\n"
        "_Static_assert(UINT_MAX == UINT32_MAX, \"topic 90 requires uint32_t unsigned\");\n\n" +
        _emit_math_helpers(idx, mod) +
        "struct Node_%d {\n" % idx +
        "    unsigned wrap;\n"
        "    unsigned overflows;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Traversal 1: modular total of every node's defined wrap. */\n"
        "static unsigned wrap_total_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned t = 0U;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        t = cart_add_%d(t, cur->wrap);\n" % idx +
        "    }\n"
        "    return t;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): modular sum of the wrap of the overflowing class. */\n"
        "static unsigned over_total_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0U;\n"
        "    unsigned rest = over_total_%d(head->next);\n" % idx +
        "    if (head->overflows != 0U) {\n"
        "        return cart_add_%d(head->wrap, rest);\n" % idx +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        _emit_operand_cursor_setup(idx, add) +
        "    struct Node_%d *nodes = malloc(sizeof(struct Node_%d[%d]));\n" % (idx, idx, n) +
        "    if (nodes == NULL) return -1;\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (unsigned int i = 0U; i < %dU; ++i) {\n" % n +
        _emit_recentered_pair_c(idx, mul) +
        "        nodes[i].wrap = wrap_residue;\n"
        "        nodes[i].overflows = ov;\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    unsigned wtotal = wrap_total_%d(head);\n" % idx +
        "    unsigned ototal = over_total_%d(head);\n" % idx +
        "    free(nodes);\n"
        "    return (int)cart_add_%d(wtotal, ototal);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked view over one exact node arena and maps every seed-derived pair to "
        "a bounded INT_MAX distance and positive increment, so both overflow-class branches are reachable. "
        "MIN-safe bit reduction and residue cursors use no division, remainder, signed negation, or products. "
        "The conceptual signed pair overflows exactly when increment exceeds distance, which the C classifies "
        "without performing the undefined ISO C11 6.5p5 addition; its exact uint32_t bit-pattern addition is "
        "defined modulo 2^32 by 6.2.5p9. Per SEI CERT INT30-C/INT32-C, bounded unsigned addition keeps each "
        "stored residue below %d. Traversal 1 totals every wrap; recursive traversal 2 totals only the "
        "overflowing class. The exact arena is freed before return and allocation failure returns immediately "
        "per SEI CERT MEM31-C. Distinct "
        "seeds yield distinct results, so the testbench discriminates against any constant-return stub." %
        (idx, mod)
    )
    instruction = (
        "Implement int %s(int seed): recenter %d seed-derived pairs near INT_MAX, build a linked-list "
        "view over one node arena holding each uint32_t wrap and signed-overflow classification, then return "
        "(modular total of all wraps + modular sum of the overflowing-class wraps) mod %d." % (fn, n, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def gen_topic_90_tests(idx, complexity=0):
    """Signed witnesses spanning exact residue and classification states."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_90(seed, idx, complexity),
            discriminates_because="overflow-cartography-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_90.gen_tests = gen_topic_90_tests


def gen_topic_90_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and sanitizer-bound overflow negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_90(idx, complexity)
    modes = ["off_by_one"]
    if any(
        _signed_overflow_witness_oracle(seed, idx, complexity)
        != _oracle_topic_90(seed, idx, complexity)
        for seed in seeds
    ):
        modes.append("signed_overflow")
    if any(
        _oracle_topic_90_unvalidated(seed, idx, complexity)
        != _oracle_topic_90(seed, idx, complexity)
        for seed in seeds
    ):
        modes.append("missing_input_validation")
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_90(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": _perform_topic_90_unsafe_signed_add,
                "missing_input_validation": lambda code: (
                    _remove_topic_90_negative_seed_correction(
                        code, idx)),
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(seed, idx, complexity)),
                "missing_input_validation": lambda seed: (
                    _oracle_topic_90_unvalidated(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=modes,
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_90.gen_negatives = gen_topic_90_negatives
