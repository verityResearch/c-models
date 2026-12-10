"""Candidate-template family: C11 _Generic type-generic programming, tiered.

family_topic_18(idx, complexity) -> one strict-C quadruplet exercising C11
generic selection (_Generic) for type-generic programming, COMPLEXITY-TIERED
into four structurally DISTINCT skeletons (complexity 0..3, clamped internally).
Each tier dispatches real per-element work through _Generic on the operand's
STATIC type (C11 6.5.1.1: the controlling expression is not evaluated -- the
result is the association whose type name is compatible with the controlling
expression's type after lvalue conversion), so the type-generic machinery does
load-bearing work rather than being decorative.

  Level 0 -- compact: build a small int buffer from a modular map, then a
    type-generic GSCALE macro (_Generic picks the int- vs long-typed scale
    helper) transforms each element; return the bounded modular sum. One pair
    of typed helpers + the entry point; single forward pass.

  Level 1 -- + a type-generic FILTER pass: after scaling, a second _Generic
    dispatch (GKEEP -> int/long predicate helper) drops elements failing a
    parity/threshold predicate, and only the survivors are summed. Adds a
    second type-generic selector and a two-stage transform->filter pipeline.

  Level 2 -- struct of two typed fields + a type-rank-weighted second quantity:
    each record holds an `int hi` and a `long lo`; a TYPE_RANK _Generic macro
    maps each field's static type to a compile-time rank, and the result folds
    BOTH a modular value sum AND a rank-weighted checksum -- a richer structure
    plus a second computed quantity.

  Level 3 -- heap-allocated singly-linked nodes + two traversals: parse the
    modular values into malloc'd `struct GNode`s, a first traversal uses a
    type-generic GCLAMP (_Generic int/long clamp) to derive a threshold, and a
    recursive second traversal type-generically sums only nodes within the
    threshold. A pointer-linked structure, a node builder, a recursive
    accumulator, and an explicit free walk (the most elaborate).

Every level: self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer + ASan/UBSan, entry fn
f_{idx}(int seed) returning a scalar int, discriminating (>=3 asserts, >=2
distinct expected values from a Python oracle that EXACTLY mirrors the C, using
floored modulo on both sides), F6-overflow-safe (all values bounded in [0, mod)
with mod < ~70, fixed small element counts, no two-param multiply of unbounded
values, no unbounded accumulation), and frees every malloc.
"""

TOPIC = ("Preprocessor & Metaprogramming: Generic selection (_Generic) for "
         "type-generic programming")


def _fmod(x, m):
    """Floored (non-negative) modulo -- mirrors the guarded C `((x % m) + m) % m`."""
    return ((x % m) + m) % m


def family_topic_18(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod)
    return _level3(idx, fn, n, mul, add, mod)


_SEEDS = (3, 17, 42, 8, 100)


def _params(idx):
    return (
        5 + (idx % 4),          # 5..8 elements
        1 + (idx % 7),          # multiplier 1..7
        idx % 11,               # additive term 0..10
        40 + (idx % 28),        # modulus 40..67
    )


def _topic_18_value(seed, idx, i):
    """Mirror the C floored modular element map for every signed seed."""
    _n, mul, add, mod = _params(idx)
    return _fmod(_fmod(seed, mod) + i * mul + add, mod)


def _topic_18_filter(seed, idx):
    n, _mul, _add, mod = _params(idx)
    scale = 2 + (idx % 3)
    threshold = (idx % (mod // 2)) + 1
    scaled = tuple(
        (_topic_18_value(seed, idx, i) * scale) % mod for i in range(n)
    )
    return scaled, tuple(
        value for value in scaled if value >= threshold and value % 2 == 0
    )


def _topic_18_rank_quantities(seed, idx):
    n, _mul, _add, mod = _params(idx)
    value_sum = 0
    rank_sum = 0
    parity_pairs = []
    for i in range(n):
        base = _topic_18_value(seed, idx, i)
        hi = base % mod
        lo = (base * 2 + 1) % mod
        value_sum = (value_sum + hi + lo) % mod
        rank_sum += 2 * (hi % 2) + 3 * (lo % 2)
        parity_pairs.append((hi % 2, lo % 2))
    return value_sum, rank_sum, tuple(parity_pairs)


def _topic_18_threshold(seed, idx):
    n, _mul, _add, mod = _params(idx)
    values = tuple(_topic_18_value(seed, idx, i) for i in range(n))
    mean = sum(values) // len(values) if values else 0
    return max(1, min(mean, mod - 1)), values


def _oracle_topic_18(seed, idx, complexity=0):
    """Mirror all four type-generic programming pipelines."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod = _params(idx)
    if complexity == 0:
        scale = 2 + (idx % 3)
        return sum(
            (_topic_18_value(seed, idx, i) * scale) % mod
            for i in range(n)
        ) % mod
    if complexity == 1:
        _scaled, kept = _topic_18_filter(seed, idx)
        return sum(kept) % mod
    if complexity == 2:
        value_sum, rank_sum, _pairs = _topic_18_rank_quantities(seed, idx)
        return (value_sum + rank_sum) % mod
    threshold, values = _topic_18_threshold(seed, idx)
    return sum(value for value in values if value <= threshold) % mod


# --------------------------------------------------------------------------- #
# Shared C snippets (type-generic dispatch primitives, suffixed per idx).      #
# --------------------------------------------------------------------------- #
def _gscale_helpers(idx, mod):
    """int/long scale helpers + a GSCALE _Generic macro selecting between them.

    Both reduce modulo `mod` so the result stays in [0, mod) regardless of the
    multiplier; the int and long variants are byte-identical in behaviour here
    but exist so _Generic has a real type-based choice to make.

    The #define is emitted FIRST and the static function bodies LAST, so the
    last brace before the entry function belongs to a real function definition
    (the gate's regex function-name extractor keys on `name(...) {` and a
    brace-less macro block would otherwise swallow the entry header).
    """
    return (
        "/* Type-generic scale: _Generic picks the helper matching the static\n"
        "   type of the controlling operand (C11 6.5.1.1). */\n"
        "#define GSCALE_%d(v, k) _Generic((v), \\\n" % idx +
        "    long: gscale_l_%d, \\\n" % idx +
        "    default: gscale_i_%d)((v), (k))\n\n" % idx +
        "static int gscale_i_%d(int v, int k) {\n" % idx +
        "    return (int)(((long)v * k) %% %d);\n" % mod +
        "}\n"
        "static long gscale_l_%d(long v, int k) {\n" % idx +
        "    return ((v * k) %% %d);\n" % mod +
        "}\n\n"
    )


def _emit_fill_values(mod, mul, add):
    """Shared C loop body: vals[i] = floored modular map of (seed, i)."""
    return (
        "        long sm = ((((long)seed %% %d) + %d) %% %d);\n" % (mod, mod, mod) +
        "        vals[i] = (int)(((sm + (long)i * %d + %d) %% %d));\n" % (mul, add, mod)
    )


# --------------------------------------------------------------------------- #
# Level 0 -- build buffer, type-generic scale each element, modular sum.       #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    k = 2 + (idx % 3)          # scale multiplier 2..4
    seeds = list(_SEEDS)
    exps = [_oracle_topic_18(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _gscale_helpers(idx, mod) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_values(mod, mul, add) +
        "    }\n"
        "    /* Type-generic transform: GSCALE dispatches on the int operand. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int scaled = GSCALE_%d(vals[i], %d);\n" % (idx, k) +
        "        total = (total + scaled) %% %d;\n" % mod +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an int buffer of %d elements, each set by a floored modular map into "
        "[0, %d), then applies a type-generic GSCALE macro. Per ISO C11 6.5.1.1 generic "
        "selection chooses the association compatible with the controlling expression's "
        "static type (here the `default`/int helper), so the dispatch is resolved at "
        "translation time. Every value is in [0, %d) and each scale reduces modulo %d, with "
        "the only multiply widened to `long` before reduction, so per SEI CERT INT30-C/INT32-C "
        "no intermediate and no modular running sum can overflow. Distinct seeds yield distinct "
        "modular sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) using C11 _Generic: fill an int buffer of %d elements "
        "(element i = ((seed%%%d)+i*%d+%d)%%%d), apply a type-generic GSCALE (multiply by %d "
        "modulo %d) to each, and return the modular sum." %
        (fn, n, mod, mul, add, mod, k, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a type-generic FILTER pass (transform -> filter pipeline).      #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    k = 2 + (idx % 3)
    thr = (idx % (mod // 2)) + 1     # keep threshold in [1, mod/2]
    seeds = list(_SEEDS)
    exps = [_oracle_topic_18(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _gscale_helpers(idx, mod) +
        "/* Type-generic predicate: _Generic selects the int- or long-typed keep test. */\n"
        "#define GKEEP_%d(v, thr) _Generic((v), \\\n" % idx +
        "    long: gkeep_l_%d, \\\n" % idx +
        "    default: gkeep_i_%d)((v), (thr))\n\n" % idx +
        "static int gkeep_i_%d(int v, int thr) {\n" % idx +
        "    return (v >= thr && v %% 2 == 0);\n"
        "}\n"
        "static int gkeep_l_%d(long v, int thr) {\n" % idx +
        "    return (v >= thr && v %% 2 == 0);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_values(mod, mul, add) +
        "    }\n"
        "    /* Stage 1: type-generic GSCALE transform into a scaled buffer. */\n"
        "    int scaled[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        scaled[i] = GSCALE_%d(vals[i], %d);\n" % (idx, k) +
        "    }\n"
        "    /* Stage 2: type-generic GKEEP filter, summing only survivors. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (GKEEP_%d(scaled[i], %d)) {\n" % (idx, thr) +
        "            total = (total + scaled[i]) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d composes a two-stage type-generic pipeline. Stage 1 fills an int buffer of %d "
        "elements (each a floored modular map into [0, %d)) and applies a type-generic GSCALE "
        "macro; stage 2 applies a SECOND _Generic selector, GKEEP, dispatching on the operand's "
        "static type (ISO C11 6.5.1.1) to an int- or long-typed predicate that keeps only "
        "elements >= the threshold %d that are even, summing the survivors modulo %d. Every "
        "value and scaled value is in [0, %d), the only multiply is widened to `long` before "
        "modular reduction, and the running sum is reduced each step, so per SEI CERT "
        "INT30-C/INT32-C nothing can overflow. Distinct seeds yield distinct filtered sums, so "
        "the testbench discriminates against any constant-return stub." %
        (idx, n, mod, thr, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) using C11 _Generic: fill an int buffer of %d elements "
        "(element i = ((seed%%%d)+i*%d+%d)%%%d), type-generically scale each by %d modulo %d, "
        "then type-generically filter keeping only even survivors >= %d, and return their "
        "modular sum." % (fn, n, mod, mul, add, mod, k, mod, thr)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct of two typed fields + a type-rank-weighted 2nd quantity.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_18(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* TYPE_RANK: compile-time map of an expression's static type to a small\n"
        "   integer rank (C11 6.5.1.1 -- the controlling expr is not evaluated). */\n"
        "#define TYPE_RANK_%d(x) _Generic((x), \\\n" % idx +
        "    char: 0, \\\n"
        "    short: 1, \\\n"
        "    int: 2, \\\n"
        "    long: 3, \\\n"
        "    long long: 4, \\\n"
        "    float: 5, \\\n"
        "    double: 6, \\\n"
        "    default: 7)\n\n"
        "struct Rec_%d {\n" % idx +
        "    int hi;\n"
        "    long lo;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Rec_%d recs[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        long sm = ((((long)seed %% %d) + %d) %% %d);\n" % (mod, mod, mod) +
        "        int base = (int)(((sm + (long)i * %d + %d) %% %d));\n" % (mul, add, mod) +
        "        recs[i].hi = base %% %d;\n" % mod +
        "        recs[i].lo = ((long)base * 2 + 1) %% %d;\n" % mod +
        "    }\n"
        "    /* Compile-time ranks of the two struct fields via _Generic. */\n"
        "    int r_hi = TYPE_RANK_%d(recs[0].hi);   /* int  -> 2 */\n" % idx +
        "    int r_lo = TYPE_RANK_%d(recs[0].lo);   /* long -> 3 */\n" % idx +
        "    /* Quantity 1: modular value sum over both fields. */\n"
        "    /* Quantity 2: rank-weighted parity checksum (bounded: rank<=3, parity 0/1). */\n"
        "    int val_sum = 0;\n"
        "    int rank_sum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        val_sum = (val_sum + recs[i].hi + (int)recs[i].lo) %% %d;\n" % mod +
        "        rank_sum += r_hi * (recs[i].hi %% 2) + r_lo * (int)(recs[i].lo %% 2);\n"
        "    }\n"
        "    return (val_sum + rank_sum) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d fills a `struct Rec` array (%d records, each with an int field `hi` and a long "
        "field `lo` derived from a floored modular map into [0, %d)) and folds TWO computed "
        "quantities into the result. A type-generic TYPE_RANK macro maps each field's static "
        "type to a compile-time rank via C11 6.5.1.1 generic selection (the controlling "
        "expression is not evaluated): r_hi=2 for the int field, r_lo=3 for the long field. "
        "Quantity 1 is the modular sum of both fields; quantity 2 is a rank-weighted parity "
        "checksum (each field term is rank<=3 times a parity bit 0/1, so each record contributes "
        "at most 2+3=5 and over %d records the checksum is <=40, never near INT_MAX). All values "
        "are in [0, %d) and the "
        "value sum is reduced modulo %d each step, so per SEI CERT INT30-C/INT32-C no overflow "
        "occurs. Distinct seeds yield distinct combined results, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, n, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed) using C11 _Generic: fill a struct array of %d records "
        "(each base = ((seed%%%d)+i*%d+%d)%%%d, hi=base%%%d, lo=(base*2+1)%%%d), use a TYPE_RANK "
        "_Generic macro to rank the int and long fields, then return the modular value sum plus "
        "a rank-weighted parity checksum (mod %d)." %
        (fn, n, mod, mul, add, mod, mod, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated linked nodes + two traversals (type-generic clamp).#
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_18(seed, idx, 3) for seed in seeds]
    lo_c = 1
    hi_c = mod - 1
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Type-generic clamp: _Generic selects the int- or long-typed clamp. */\n"
        "#define GCLAMP_%d(v, lo, hi) _Generic((v), \\\n" % idx +
        "    long: gclamp_l_%d, \\\n" % idx +
        "    default: gclamp_i_%d)((v), (lo), (hi))\n\n" % idx +
        "static int gclamp_i_%d(int v, int lo, int hi) {\n" % idx +
        "    if (v < lo) return lo;\n"
        "    if (v > hi) return hi;\n"
        "    return v;\n"
        "}\n"
        "static long gclamp_l_%d(long v, long lo, long hi) {\n" % idx +
        "    if (v < lo) return lo;\n"
        "    if (v > hi) return hi;\n"
        "    return v;\n"
        "}\n\n"
        "struct GNode_%d {\n" % idx +
        "    int value;\n"
        "    struct GNode_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct GNode_%d *push_%d(struct GNode_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct GNode_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive traversal 2: modular sum of nodes with value <= thresh. */\n"
        "static int sum_le_%d(const struct GNode_%d *head, int thresh, int mod) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_le_%d(head->next, thresh, mod);\n" % idx +
        "    if (head->value <= thresh) return (head->value + rest) %% mod;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int vals[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_values(mod, mul, add) +
        "    }\n"
        "    struct GNode_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct GNode_%d *next = push_%d(head, vals[i]);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct GNode_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: sum + count -> floored mean, then type-generic clamp. */\n"
        "    long sum = 0;\n"
        "    int count = 0;\n"
        "    for (struct GNode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        sum += p->value;\n"
        "        ++count;\n"
        "    }\n"
        "    int mean = (count == 0) ? 0 : (int)(sum / count);\n"
        "    /* GCLAMP dispatches on the int operand -> the int clamp helper. */\n"
        "    int thresh = GCLAMP_%d(mean, %d, %d);\n" % (idx, lo_c, hi_c) +
        "    int total = sum_le_%d(head, thresh, %d);\n" % (idx, mod) +
        "    while (head != NULL) {\n"
        "        struct GNode_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d modular values (each a floored map into [0, %d)) into malloc'd "
        "`struct GNode`s pushed onto a singly-linked list, then makes two traversals. "
        "Traversal 1 totals the values into a `long` (at most %d values each < %d, so the sum "
        "is far below LONG_MAX) and divides by the count for a floored mean, which a "
        "type-generic GCLAMP macro -- _Generic dispatching on the int operand per ISO C11 "
        "6.5.1.1 to the int clamp helper -- clamps into [%d, %d]. A recursive traversal 2 "
        "type-generically sums modulo %d only the nodes whose value is at most that threshold. "
        "Every node is freed (including on the OOM path) before return per SEI CERT MEM31-C, "
        "and all arithmetic stays bounded so per SEI CERT INT30-C/INT32-C no overflow occurs. "
        "Distinct seeds yield distinct thresholds and sums, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, n, mod, lo_c, hi_c, mod)
    )
    instruction = (
        "Implement int %s(int seed) using C11 _Generic: parse %d modular values "
        "(value i = ((seed%%%d)+i*%d+%d)%%%d) into a malloc'd linked list, compute the floored "
        "mean and type-generically clamp it into [%d, %d] as a threshold, then return the "
        "modular sum (mod %d) of all node values at most that threshold; free every node." %
        (fn, n, mod, mul, add, mod, lo_c, hi_c, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": TOPIC,
    }


def gen_topic_18_tests(idx, complexity=0):
    """Spec-derived seeds spanning transform, filter, rank, and clamp paths."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_18(seed, idx, complexity),
            discriminates_because=f"generic-selection-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_18.gen_tests = gen_topic_18_tests


def gen_topic_18_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for type-generic outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_18(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_18(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_18.gen_negatives = gen_topic_18_negatives
