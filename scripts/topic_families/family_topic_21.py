"""Type System & Integer Semantics: integer promotion + the usual arithmetic
conversions, COMPLEXITY-TIERED into four structurally distinct skeletons
(complexity 0..3, clamped internally).

The topic is exercised concretely at every tier: `unsigned char` / `signed
char` operands are subjected to the integer promotions (ISO C11 6.3.1.1p2 --
both promote to `int`), and mixed signed/`unsigned int` comparisons exercise
the usual arithmetic conversions (ISO C11 6.3.1.8 -- the signed operand is
converted to `unsigned int`, so a negative value becomes a large unsigned one).
Every promoted intermediate is kept small (operands live in [0, mod) with a
modest mod), so per SEI CERT INT30-C/INT32-C no signed overflow can occur.

  Level 0 -- baseline single forward pass: build a small `unsigned char` buffer
    from the seed, promote each element to `int`, subtract a `signed char` bias
    (a promoted signed/signed subtraction that can go negative), and accumulate
    the promoted differences. One helper + the entry point.

  Level 1 -- + a pre-filter stage and a post classify stage: a first pass marks
    each element with the usual-arithmetic-conversion predicate ((unsigned)elem
    converted vs an unsigned threshold), a second pass sums the promoted values
    of only the marked elements. A record struct + two composed traversals.

  Level 2 -- richer struct + a second computed quantity folded in: parse each
    element into a {promoted, converted} record, compute TWO accumulators (the
    promoted-difference sum and the count of usual-arithmetic-conversion hits),
    then fold them into one scalar result. A different data shape and an extra
    quantity carried through the computation.

  Level 3 -- heap / singly-linked-list two-pass variant: push each promoted
    element onto a malloc'd linked list, traverse once to derive an integer
    mean threshold, then a recursive traversal sums the usual-arithmetic-
    conversion outcome against that threshold. A pointer-linked structure, a
    node builder, a recursive accumulator, and an explicit free walk.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed),
scalar `int` return, discriminating (>=4 asserts, >=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C bit-for-bit, floored modulo on
both sides), F6-overflow-safe (operands bounded in [0, mod) with mod < ~70,
counts capped, no unbounded accumulation, no two-param multiply of unbounded
values), and frees every malloc (no ASan/analyzer leak).
"""


def family_topic_21(idx, complexity=0):
    """Return a verified strict-C quadruplet for the integer-promotion family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants so
        every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n, mul, add, mod, bias, uthr = _params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, bias, uthr)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, bias, uthr)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, bias, uthr)
    return _level3(idx, fn, n, mul, add, mod, bias, uthr)


_SEEDS = (3, 17, 42, 8, 100)


def _params(idx):
    return (
        5 + (idx % 4),          # 5..8 elements
        1 + (idx % 7),          # multiplier 1..7
        idx % 11,               # additive term 0..10
        50 + (idx % 17),        # modulus 50..66
        (idx % 9) - 4,          # signed-char bias -4..4
        (idx % 13) + 3,         # unsigned threshold 3..15
    )


def _topic_21_elem(seed, idx, i):
    """Mirror the C floored modular element map for every signed seed."""
    _n, mul, add, mod, _bias, _uthr = _params(idx)
    normalized = ((seed % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def _emit_fill_buf(mod, mul, add):
    """Shared C snippet: write element i (in [0, mod), mod < 256) into an
    `unsigned char` buf at index i. The cast is exact since 0 <= field < mod < 256."""
    return (
        "        int field = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n" % (mod, mod, mod, mul, add, mod) +
        "        buf[i] = (unsigned char)field;\n"
    )


def _uac_hit(elem_val, uthr):
    """Mirror the C usual-arithmetic-conversion test exactly.

    In C the comparison is `(unsigned int)((int)e - K) >= (unsigned int)uthr`,
    where e is in [0, mod). When (int)e - K is negative the conversion to
    `unsigned int` wraps it to a large value (ISO C11 6.3.1.8), so the
    comparison is TRUE; otherwise it is the ordinary magnitude test. We model
    the 32-bit unsigned conversion with a mask so Python matches C bit-for-bit.
    """
    diff = elem_val - 1            # promoted (int) e - 1  (can be -1 when e == 0)
    converted = diff & 0xFFFFFFFF  # (unsigned int) conversion, 32-bit wraparound
    return 1 if converted >= uthr else 0


def _topic_21_uac_counts(seed, idx):
    n, _mul, _add, _mod, _bias, uthr = _params(idx)
    hits = sum(_uac_hit(_topic_21_elem(seed, idx, i), uthr) for i in range(n))
    return hits, n - hits


def _topic_21_mean_equal_count(seed, idx):
    n, _mul, _add, _mod, bias, _uthr = _params(idx)
    promoted = [_topic_21_elem(seed, idx, i) - bias for i in range(n)]
    mean = _int_div(sum(promoted), len(promoted)) if promoted else 0
    return sum(value == mean for value in promoted)


def _oracle_topic_21(seed, idx, complexity=0):
    """Mirror all four promotion and usual-conversion pipelines."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod, bias, uthr = _params(idx)
    elems = [_topic_21_elem(seed, idx, i) for i in range(n)]
    promoted = [elem - bias for elem in elems]
    hits = [_uac_hit(elem, uthr) for elem in elems]
    if complexity == 0:
        return sum(promoted)
    if complexity == 1:
        return sum(value for value, hit in zip(promoted, hits) if hit)
    if complexity == 2:
        return sum(promoted) + sum(hits) * mod
    mean = _int_div(sum(promoted), len(promoted)) if promoted else 0
    return sum(value for value in promoted if ((value - mean) & 0xFFFFFFFF) >= 1)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: promote each elem, subtract a signed bias, accumulate.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, bias, uthr):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_21(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Promote one unsigned-char element to int and subtract the signed bias\n"
        "   (6.3.1.1: both operands promote to int -> a signed int subtraction). */\n"
        "static int promote_diff_%d(unsigned char e, signed char bias) {\n" % idx +
        "    int pe = e;          /* integer promotion: unsigned char -> int */\n"
        "    int pb = bias;       /* integer promotion: signed char   -> int */\n"
        "    return pe - pb;      /* signed int subtraction, may be negative */\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        total += promote_diff_%d(buf[i], (signed char)%d);\n" % (idx, bias) +
        "    }\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an unsigned-char buffer of %d elements (each bounded in [0, %d) by a modular "
        "map, so per SEI CERT INT30-C/INT32-C neither a promoted value nor the capped sum -- at "
        "most %d in magnitude -- can overflow int), then for each element applies the integer "
        "promotions of ISO C11 6.3.1.1p2: the unsigned char and the signed char operands both "
        "promote to int, making the subtraction a signed int subtraction whose result may be "
        "negative. It accumulates those promoted differences and returns the total. The malloc'd "
        "buffer is freed before return per SEI CERT MEM31-C, and distinct seeds yield distinct "
        "totals, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n * (mod + 4))
    )
    instruction = (
        "Implement int %s(int seed): build an unsigned-char buffer of %d elements "
        "((seed%%%d)+i*%d+%d)%%%d, promote each to int, subtract the signed-char bias %d, and "
        "return the sum of the promoted differences." % (fn, n, mod, mul, add, mod, bias)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter (UAC predicate) then sum promoted values of marked.    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, bias, uthr):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_21(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Rec_%d {\n" % idx +
        "    int promoted;\n"
        "    int marked;\n"
        "};\n\n"
        "/* Usual arithmetic conversions (6.3.1.8): compare (int)e - 1 -- converted to\n"
        "   unsigned int -- against an unsigned threshold. A negative (int)e - 1 wraps to\n"
        "   a large unsigned value and so satisfies the >= comparison. */\n"
        "static int uac_hit_%d(unsigned char e, unsigned int uthr) {\n" % idx +
        "    int diff = (int)e - 1;                 /* promoted signed subtraction */\n"
        "    return (unsigned int)diff >= uthr;     /* signed->unsigned conversion */\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        "    struct Rec_%d *recs = malloc(n * sizeof *recs);\n" % idx +
        "    if (recs == NULL) { free(buf); return -1; }\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    /* Stage 1: promote each element and apply the UAC mark predicate. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        recs[i].promoted = (int)buf[i] - (int)(signed char)%d;\n" % bias +
        "        recs[i].marked = uac_hit_%d(buf[i], %du);\n" % (idx, uthr) +
        "    }\n"
        "    /* Stage 2: sum the promoted values of only the marked records. */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (recs[i].marked) total += recs[i].promoted;\n"
        "    }\n"
        "    free(recs);\n"
        "    free(buf);\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an unsigned-char buffer of %d elements (each bounded in [0, %d) by a modular "
        "map, so per SEI CERT INT30-C/INT32-C no promoted value and no capped sum can overflow int) "
        "and parses them into a struct Rec record array, then runs a two-stage pipeline. Stage 1 "
        "applies the integer promotions of ISO C11 6.3.1.1p2 (unsigned char and signed char operands "
        "promote to int) to compute each promoted difference, and the usual arithmetic conversions "
        "of ISO C11 6.3.1.8 to MARK each element: (int)e - 1 is converted to unsigned int before the "
        ">= comparison with the unsigned threshold %du, so a negative value wraps to a large unsigned "
        "one and the comparison is well-defined. Stage 2 sums the promoted values of only the marked "
        "records. Both malloc'd arrays are freed per SEI CERT MEM31-C, and distinct seeds yield "
        "distinct sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, uthr)
    )
    instruction = (
        "Implement int %s(int seed): build an unsigned-char buffer of %d elements "
        "((seed%%%d)+i*%d+%d)%%%d, mark each element whose (int)e-1 (converted to unsigned int) is "
        ">= %du, and return the sum of the promoted (value minus signed bias %d) of the marked "
        "elements." % (fn, n, mod, mul, add, mod, uthr, bias)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- {promoted, converted} struct + two accumulators folded into one.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, bias, uthr):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_21(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Pair_%d {\n" % idx +
        "    int promoted;     /* (int)e - bias, via integer promotions */\n"
        "    int converted;    /* 1 iff the usual-arithmetic-conversion test holds */\n"
        "};\n\n"
        "/* Classify one element: record its promoted difference and the UAC outcome. */\n"
        "static struct Pair_%d classify_%d(unsigned char e, signed char bias, unsigned int uthr) {\n" % (idx, idx) +
        "    struct Pair_%d p;\n" % idx +
        "    p.promoted = (int)e - (int)bias;            /* 6.3.1.1 integer promotions */\n"
        "    int diff = (int)e - 1;                      /* promoted signed subtraction */\n"
        "    p.converted = ((unsigned int)diff >= uthr); /* 6.3.1.8 usual conversions */\n"
        "    return p;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    /* Carry two accumulators: the promoted-difference sum and the UAC-hit count. */\n"
        "    int diff_sum = 0;\n"
        "    int hit_count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct Pair_%d p = classify_%d(buf[i], (signed char)%d, %du);\n" % (idx, idx, bias, uthr) +
        "        diff_sum += p.promoted;\n"
        "        hit_count += p.converted;\n"
        "    }\n"
        "    free(buf);\n"
        "    /* Fold the second quantity into the result: count weighted by mod. */\n"
        "    return diff_sum + hit_count * %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d builds an unsigned-char buffer of %d elements (each bounded in [0, %d) by a modular "
        "map, so per SEI CERT INT30-C/INT32-C no promoted value and no accumulator can overflow int: "
        "diff_sum is at most %d in magnitude and hit_count*mod is at most %d) and classifies each "
        "into a struct Pair carrying TWO computed quantities. The promoted field applies the integer "
        "promotions of ISO C11 6.3.1.1p2 (unsigned char and signed char both promote to int, so the "
        "subtraction is a signed int subtraction). The converted field applies the usual arithmetic "
        "conversions of ISO C11 6.3.1.8: (int)e - 1 is converted to unsigned int before the >= "
        "comparison with the unsigned threshold %du, so a negative value wraps to a large unsigned "
        "one. The loop carries a promoted-difference sum AND a UAC-hit count, then folds the count "
        "(weighted by mod) into the result. The malloc'd buffer is freed per SEI CERT MEM31-C, and "
        "distinct seeds yield distinct folds, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, n * (mod + 4), n * mod, uthr)
    )
    instruction = (
        "Implement int %s(int seed): build an unsigned-char buffer of %d elements "
        "((seed%%%d)+i*%d+%d)%%%d, for each element compute the promoted difference ((int)e minus "
        "signed bias %d) and the usual-arithmetic-conversion hit ((unsigned)((int)e-1) >= %du), then "
        "return diff_sum + hit_count*%d." % (fn, n, mod, mul, add, mod, bias, uthr, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked-list build + mean traversal + recursive UAC accumulator.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, bias, uthr):
    seeds = list(_SEEDS)
    exps = [_oracle_topic_21(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before the old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the promoted node values (0 for empty). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): add value when the usual-arithmetic-conversion test\n"
        "   (unsigned int)(value - thresh) >= 1u holds -- i.e. value != thresh. */\n"
        "static int sum_uac_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = sum_uac_%d(head->next, thresh);\n" % idx +
        "    unsigned int converted = (unsigned int)(head->value - thresh);\n"
        "    if (converted >= 1u) return head->value + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    unsigned char *buf = malloc(n);\n"
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    /* Promote each element, subtract the signed bias, push onto a list. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int promoted = (int)buf[i] - (int)(signed char)%d;\n" % bias +
        "        struct Node_%d *next = push_%d(head, promoted);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            free(buf);\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    free(buf);\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_uac_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an unsigned-char buffer of %d elements (each bounded in [0, %d) by a modular "
        "map, so per SEI CERT INT30-C/INT32-C no promoted value, no threshold, and no capped sum can "
        "overflow int) and pushes each onto a malloc'd singly-linked list, storing in each node the "
        "promoted difference: per the integer promotions of ISO C11 6.3.1.1p2 the unsigned char and "
        "signed char operands both promote to int, so (int)e - bias is a signed int subtraction. "
        "Traversal 1 totals the promoted node values to derive an integer mean threshold. The "
        "recursive traversal 2 applies the usual arithmetic conversions of ISO C11 6.3.1.8: for each "
        "node it converts (value - thresh) to unsigned int and adds the value when that conversion "
        "is >= 1u (true unless value == thresh), a well-defined comparison where a negative "
        "difference wraps to a large unsigned value. Every node and the buffer are freed (including "
        "on the OOM path) per SEI CERT MEM31-C, and distinct seeds yield distinct lists, thresholds, "
        "and sums, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod)
    )
    instruction = (
        "Implement int %s(int seed): build an unsigned-char buffer of %d elements "
        "((seed%%%d)+i*%d+%d)%%%d, promote each (subtracting signed bias %d) into a singly-linked "
        "list, compute the integer mean of the node values, then return the sum of every node value "
        "whose (unsigned)(value - mean) is >= 1u (i.e. not equal to the mean)." %
        (fn, n, mod, mul, add, mod, bias)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


def _int_div(a, b):
    """C integer division (truncates toward zero), to mirror the C `/` operator
    exactly for the (possibly negative) sum / count of the mean."""
    q = abs(a) // abs(b)
    return q if (a < 0) == (b < 0) else -q


def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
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
        "topic": (
            "Type System & Integer Semantics: Integer promotion and the usual "
            "arithmetic conversions"
        ),
    }


def gen_topic_21_tests(idx, complexity=0):
    """Spec-derived seeds spanning wrapped and ordinary unsigned comparisons."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_21(seed, idx, complexity),
            discriminates_because=f"integer-promotion-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_21.gen_tests = gen_topic_21_tests


def gen_topic_21_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for promotion/conversion outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_21(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_21(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_21.gen_negatives = gen_topic_21_negatives
