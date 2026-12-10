"""Strict-C quadruplet family, COMPLEXITY-TIERED into four structurally distinct
skeletons (complexity 0..3, clamped internally).

TOPIC: "Standard Library & Numerics: IEEE 754 NaN/Inf handling and numerically
stable summation".

Every tier builds a small ``double`` buffer of EXACT small-integer values from the
seed, deliberately poisons some slots with the <math.h> IEEE 754 special values
NAN/+INFINITY/-INFINITY, screens those out with the C11 7.12.3 classification
macros ``isnan``/``isinf`` (NaN/Inf handling), and accumulates the surviving
finite values with Kahan compensated summation (the numerically-stable-summation
algorithm). Because every finite contributor is an exact small integer that fits a
``double`` without rounding, the compensated sum is computed EXACTLY, so a Python
oracle reproduces the C result bit-for-bit. The entry point returns a bounded
scalar ``int`` derived from that floating work.

  complexity 0 -- baseline: one buffer, classify-and-skip NaN/Inf, Kahan-sum the
    finite values, return (rounded sum) folded modulo `mod`. One helper + entry.

  complexity 1 -- + a pre-processing FILTER pass: a second helper first compacts
    the buffer, dropping NaN/Inf AND finite values failing a predicate (value is a
    multiple of 3), then the Kahan stable-sum runs over the survivors. Adds a
    distinct filter stage and a second helper absent at level 0.

  complexity 2 -- a richer accumulator struct + a SECOND computed quantity folded
    into the result: a `struct Stat {sum; count; maxv}` carries the Kahan sum, the
    finite count, and the running max of the finite values; the result combines two
    quantities (sum and max) rather than one. A different data shape entirely.

  complexity 3 -- heap-allocated singly-linked list + two passes: finite values are
    pushed onto malloc'd `struct Node`s, traversal 1 derives the integer mean of the
    list, then a recursive traversal 2 Kahan-stable-sums only nodes at-or-below that
    mean. A pointer-linked structure, a node helper, a recursive accumulator, and an
    explicit free walk (the most elaborate).

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C), F6-overflow-safe (every finite double value bounded in [0, mod)
with mod < 100, fixed small buffer length, floored modulo on both sides, integer
accumulators bounded by len*mod << INT_MAX), and frees every malloc (no ASan/
analyzer leak). Deterministic in idx; constants vary by idx so bodies are unique.
"""


_SEEDS = [3, 17, 42, 8, 100]


def _topic_28_params(idx):
    """Return bounded deterministic constants shared by C and oracle paths."""
    return 6 + (idx % 4), 1 + (idx % 7), idx % 11, 40 + (idx % 30)


def _topic_28_finite_value(seed, i, mul, add, mod):
    normalized = ((seed % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def _topic_28_special_code(idx, i):
    """Return 0 finite, 1 NaN, 2 positive Inf, or 3 negative Inf."""
    if i == 0:
        return 0
    residue = (i + idx) % 7
    return {1: 1, 3: 2, 5: 3}.get(residue, 0)


def _finite_values(seed, idx):
    """Return exact finite contributors in slot order."""
    n, mul, add, mod = _topic_28_params(idx)
    return [
        _topic_28_finite_value(seed, i, mul, add, mod)
        for i in range(n)
        if _topic_28_special_code(idx, i) == 0
    ]


def _oracle_topic_28(seed, idx, complexity=0):
    """Tier-specific stable-summation oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    _n, _mul, _add, mod = _topic_28_params(idx)
    values = _finite_values(seed, idx)
    if complexity == 1:
        values = [value for value in values if value % 3 != 0]
    if complexity in (0, 1):
        return sum(values) % mod
    if complexity == 2:
        return (sum(values) + max(values, default=0)) % mod
    threshold = sum(values) // len(values) if values else 0
    return sum(value for value in values if value <= threshold) % mod


def family_topic_28(idx, complexity=0):
    """Return a verified strict-C quadruplet for the IEEE-754 / stable-sum family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    topic = ("Standard Library & Numerics: IEEE 754 NaN/Inf handling and "
             "numerically stable summation")

    n, mul, add, mod = _topic_28_params(idx)

    if complexity == 0:
        return _level0(idx, fn, topic, n, mul, add, mod, _SEEDS)
    if complexity == 1:
        return _level1(idx, fn, topic, n, mul, add, mod, _SEEDS)
    if complexity == 2:
        return _level2(idx, fn, topic, n, mul, add, mod, _SEEDS)
    return _level3(idx, fn, topic, n, mul, add, mod, _SEEDS)


# --------------------------------------------------------------------------- #
# Shared C snippet: fill buf[i] from the seed, poisoning slots per special_code. #
# --------------------------------------------------------------------------- #
def _emit_buf_fill(idx, n, mul, add, mod):
    """Emit C that fills `double buf[n]`, slot by slot, with finite/NAN/INF values
    matching special_code(i) exactly so the Python oracle can mirror it."""
    lines = []
    for i in range(n):
        code = _topic_28_special_code(idx, i)
        if code == 0:
            lines.append(
                "    buf[%d] = (double)((((seed %% %d) + %d) %% %d + %d) %% %d);\n"
                % (i, mod, mod, mod, i * mul + add, mod))
        elif code == 1:
            lines.append("    buf[%d] = NAN;\n" % i)
        elif code == 2:
            lines.append("    buf[%d] = INFINITY;\n" % i)
        else:
            lines.append("    buf[%d] = -INFINITY;\n" % i)
    return "".join(lines)


def _common_reasoning_tail():
    return (
        "The classification uses the ISO C11 7.12.3 type-generic macros isnan/isinf, "
        "which test the IEEE 754 category without raising floating-point exceptions, so "
        "NaN and +/-Inf are excluded before they can poison the accumulator (SEI CERT "
        "FLP04-C: detect and handle floating-point NaN and infinity inputs). Surviving "
        "values are accumulated with Kahan compensated summation, carrying the lost "
        "low-order bits in a correction term to bound round-off (ISO C11 6.5.6 additive "
        "ops); since every finite contributor is an exact small integer in [0, %d) the "
        "compensated sum is computed exactly. All integer results are bounded by "
        "len*mod < INT_MAX (SEI CERT INT30-C/INT32-C), so no signed overflow can occur, "
        "and distinct seeds yield distinct results, so the testbench discriminates "
        "against any constant-return stub.")


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: classify-and-skip NaN/Inf, Kahan-sum, fold modulo.      #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, topic, n, mul, add, mod, seeds):
    exps = [_oracle_topic_28(seed, idx, 0) for seed in seeds]

    code = (
        "#include <math.h>\n"
        "#include <stddef.h>\n\n"
        "/* Kahan compensated sum over the FINITE entries of buf (NaN/Inf skipped). */\n"
        "static double stable_sum_%d(const double *buf, size_t n) {\n" % idx +
        "    double sum = 0.0;\n"
        "    double comp = 0.0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        double x = buf[i];\n"
        "        if (isnan(x) || isinf(x)) {\n"
        "            continue;\n"
        "        }\n"
        "        double y = x - comp;\n"
        "        double t = sum + y;\n"
        "        comp = (t - sum) - y;\n"
        "        sum = t;\n"
        "    }\n"
        "    return sum;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    double buf[%d];\n" % n +
        _emit_buf_fill(idx, n, mul, add, mod) +
        "    double total = stable_sum_%d(buf, %d);\n" % (idx, n) +
        "    return (int)total %% %d;\n" % mod +
        "}\n"
    )

    reasoning = (
        ("f_%d fills a %d-slot double buffer from the seed, deliberately poisoning some "
         "slots with the <math.h> NAN/INFINITY/-INFINITY special values, then Kahan-"
         "stable-sums only the finite entries and returns the truncated sum folded modulo "
         "%d. " % (idx, n, mod))
        + (_common_reasoning_tail() % mod)
    )
    instruction = (
        "Implement int %s(int seed): build a double buffer where some slots hold IEEE 754 "
        "NaN or +/-Inf, perform a numerically stable (Kahan-compensated) summation over only "
        "the finite slots, and return the truncated total modulo %d." % (fn, mod)
    )
    return _pack(idx, fn, topic, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + pre-processing FILTER pass (compact out NaN/Inf and v%3==0).    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, topic, n, mul, add, mod, seeds):
    exps = [_oracle_topic_28(seed, idx, 1) for seed in seeds]

    code = (
        "#include <math.h>\n"
        "#include <stddef.h>\n\n"
        "/* Pre-filter: copy finite, predicate-passing entries (value not a multiple of 3)\n"
        "   of src into dst; return the number kept. NaN/Inf are dropped here. */\n"
        "static size_t prefilter_%d(const double *src, size_t n, double *dst) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        double x = src[i];\n"
        "        if (isnan(x) || isinf(x)) {\n"
        "            continue;\n"
        "        }\n"
        "        if (((long)x) %% 3 == 0) {\n"
        "            continue;\n"
        "        }\n"
        "        dst[w++] = x;\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Kahan compensated sum over the first n entries of buf (all finite). */\n"
        "static double stable_sum_%d(const double *buf, size_t n) {\n" % idx +
        "    double sum = 0.0;\n"
        "    double comp = 0.0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        double y = buf[i] - comp;\n"
        "        double t = sum + y;\n"
        "        comp = (t - sum) - y;\n"
        "        sum = t;\n"
        "    }\n"
        "    return sum;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    double buf[%d];\n" % n +
        _emit_buf_fill(idx, n, mul, add, mod) +
        "    double kept[%d];\n" % n +
        "    size_t m = prefilter_%d(buf, %d, kept);\n" % (idx, n) +
        "    double total = stable_sum_%d(kept, m);\n" % idx +
        "    return (int)total %% %d;\n" % mod +
        "}\n"
    )

    reasoning = (
        ("f_%d fills a %d-slot double buffer from the seed with some slots poisoned by "
         "<math.h> NAN/INFINITY/-INFINITY, then runs a two-stage pipeline: a pre-filter pass "
         "drops every NaN/Inf AND every finite value that is a multiple of 3, after which a "
         "Kahan stable-sum runs over the compacted survivors and the truncated total is folded "
         "modulo %d. " % (idx, n, mod))
        + (_common_reasoning_tail() % mod)
    )
    instruction = (
        "Implement int %s(int seed): build a double buffer with some IEEE 754 NaN/+/-Inf slots, "
        "filter it down to the finite values that are not multiples of 3, perform a Kahan-"
        "compensated stable summation over the survivors, and return the truncated total modulo "
        "%d." % (fn, mod)
    )
    return _pack(idx, fn, topic, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- richer accumulator struct + a SECOND computed quantity (max).     #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, topic, n, mul, add, mod, seeds):
    exps = [_oracle_topic_28(seed, idx, 2) for seed in seeds]

    code = (
        "#include <math.h>\n"
        "#include <stddef.h>\n\n"
        "/* Accumulator carrying the Kahan sum, finite count, and running max. */\n"
        "struct Stat_%d {\n" % idx +
        "    double sum;\n"
        "    double comp;\n"
        "    size_t count;\n"
        "    double maxv;\n"
        "};\n\n"
        "/* Fold one buffer entry into the accumulator, skipping NaN/Inf. */\n"
        "static void accum_%d(struct Stat_%d *st, double x) {\n" % (idx, idx) +
        "    if (isnan(x) || isinf(x)) {\n"
        "        return;\n"
        "    }\n"
        "    double y = x - st->comp;\n"
        "    double t = st->sum + y;\n"
        "    st->comp = (t - st->sum) - y;\n"
        "    st->sum = t;\n"
        "    if (st->count == 0 || x > st->maxv) {\n"
        "        st->maxv = x;\n"
        "    }\n"
        "    st->count += 1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    double buf[%d];\n" % n +
        _emit_buf_fill(idx, n, mul, add, mod) +
        "    struct Stat_%d st;\n" % idx +
        "    st.sum = 0.0;\n"
        "    st.comp = 0.0;\n"
        "    st.count = 0;\n"
        "    st.maxv = 0.0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        accum_%d(&st, buf[i]);\n" % idx +
        "    }\n"
        "    unsigned total = (unsigned)st.sum;\n"
        "    total += (unsigned)st.maxv;\n"
        "    while (total >= %dU) { total -= %dU; }\n" % (mod, mod) +
        "    return (int)total;\n"
        "}\n"
    )

    reasoning = (
        ("f_%d fills a %d-slot double buffer from the seed with some slots poisoned by "
         "<math.h> NAN/INFINITY/-INFINITY, then folds each entry into a struct accumulator that "
         "carries THREE quantities at once -- the Kahan compensated sum, the finite count, and "
         "the running maximum of the finite values -- and returns the sum plus the max folded "
         "modulo %d, so two computed quantities (not one) determine the result. " % (idx, n, mod))
        + (_common_reasoning_tail() % mod)
    )
    instruction = (
        "Implement int %s(int seed): build a double buffer with some IEEE 754 NaN/+/-Inf slots, "
        "fold the finite entries into an accumulator carrying a Kahan-compensated stable sum and "
        "the running maximum, and return (sum + max) modulo %d." % (fn, mod)
    )
    return _pack(idx, fn, topic, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated linked list + two passes + recursive Kahan sum.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, topic, n, mul, add, mod, seeds):
    exps = [_oracle_topic_28(seed, idx, 3) for seed in seeds]

    code = (
        "#include <math.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    double value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, double value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the list values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    double sum = 0.0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return (int)sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): Kahan stable-sum nodes whose value is <= thresh.\n"
        "   `comp` carries the running compensation across the recursion. */\n"
        "static double sum_le_%d(const struct Node_%d *head, int thresh, double sum, double *comp) {\n" % (idx, idx) +
        "    if (head == NULL) return sum;\n"
        "    if (head->value <= (double)thresh) {\n"
        "        double y = head->value - *comp;\n"
        "        double t = sum + y;\n"
        "        *comp = (t - sum) - y;\n"
        "        sum = t;\n"
        "    }\n"
        "    return sum_le_%d(head->next, thresh, sum, comp);\n" % idx +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    double buf[%d];\n" % n +
        _emit_buf_fill(idx, n, mul, add, mod) +
        "    /* Push the FINITE buffer entries onto a singly-linked list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        double x = buf[i];\n"
        "        if (isnan(x) || isinf(x)) {\n"
        "            continue;\n"
        "        }\n"
        "        struct Node_%d *next = push_%d(head, x);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    double comp = 0.0;\n"
        "    double total = sum_le_%d(head, thresh, 0.0, &comp);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return (int)total %% %d;\n" % mod +
        "}\n"
    )

    reasoning = (
        ("f_%d fills a %d-slot double buffer from the seed with some slots poisoned by "
         "<math.h> NAN/INFINITY/-INFINITY, then pushes only the finite entries onto malloc'd "
         "singly-linked nodes and makes two passes: traversal 1 totals the values to derive the "
         "integer mean threshold, and a recursive traversal 2 Kahan-stable-sums every node whose "
         "value is at most that threshold, returning the truncated total modulo %d. Every node is "
         "freed (including on the OOM path) per SEI CERT MEM31-C. " % (idx, n, mod))
        + (_common_reasoning_tail() % mod)
    )
    instruction = (
        "Implement int %s(int seed): build a double buffer with some IEEE 754 NaN/+/-Inf slots, "
        "push the finite values onto a linked list, compute the integer mean of the list, then "
        "perform a Kahan-compensated stable summation over the nodes at or below that mean and "
        "return the truncated total modulo %d." % (fn, mod)
    )
    return _pack(idx, fn, topic, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, topic, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
        "topic": topic,
    }


def gen_topic_28_tests(idx, complexity=0):
    """Spec-derived seeds spanning IEEE special-value handling."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_28(seed, idx, complexity),
            discriminates_because=f"ieee-stable-sum-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_28.gen_tests = gen_topic_28_tests


def gen_topic_28_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for IEEE stable-sum outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_28(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_28(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_28.gen_negatives = gen_topic_28_negatives
