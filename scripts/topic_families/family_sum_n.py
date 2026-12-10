"""Family family_sum_n: weighted integer summation of 3 arguments.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). The topic is fixed: a weighted summation of THREE int
arguments. Every tier's entry point is int f_{idx}(int a, int b, int c).

  tier 0 -- baseline: map the three arguments into a small bounded weight-array
    by a modular map, then accumulate a weighted sum over that array in a single
    pass. Multi-step (build buffer -> weighted accumulate), not one expression.

  tier 1 -- tier 0 + a filter pre-pass: a second helper drops the terms whose
    bounded value fails a predicate (value % 3 == 0) before the weighted
    accumulation, so the result depends on a filter/transform stage.

  tier 2 -- struct-array with a SECOND computed quantity folded in: parse the
    three args into a `struct Term {int val; int weight;}` record array, compute
    BOTH a weighted sum and a parity-count, and fold the count into the returned
    scalar (weighted_sum + count_of_even_terms * c_bounded).

  tier 3 -- malloc'd singly-linked list + two traversals: build a node list of
    the bounded term values, traverse once to derive an integer mean threshold,
    then a recursive second traversal accumulates the weighted sum of only the
    nodes at or below that threshold. Every node is freed on every path.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes, own helpers), returns a scalar int from f_{idx}, discriminates
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C, floored modulo on both sides), and is F6-overflow-safe: every
term value is bounded in [0, mod) with mod < 64, weights are compile-time
constants <= 9, and the term count is fixed (3), so the weighted sum is bounded
by 3 * 9 * 63 < 1800 -- far below INT_MAX. malloc is always paired with free.
Each raw argument is reduced before its bounded per-position offset is added,
so INT_MIN/INT_MAX cannot overflow before the final modular reduction.
"""

# All term values are bounded in [0, MOD_CAP); weights are <= WEIGHT_CAP. With a
# fixed 3 terms the weighted sum is bounded by 3 * WEIGHT_CAP * MOD_CAP, which we
# keep < 2000 so no signed-int overflow is possible (F6-safe by construction).
_N_TERMS = 3
_MOD_CAP = 64
_WEIGHT_CAP = 9


def family_sum_n(idx, complexity=0):
    """Return a verified strict-C quadruplet for the weighted-sum-of-3 family.

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    # Per-idx constants. Kept small so all intermediates stay provably in range.
    mod = 40 + (idx % (_MOD_CAP - 40))           # 40..63
    w0 = 1 + (idx % _WEIGHT_CAP)                  # 1..9  (weight of term 0)
    w1 = 1 + ((idx + 3) % _WEIGHT_CAP)           # 1..9  (weight of term 1)
    w2 = 1 + ((idx + 6) % _WEIGHT_CAP)           # 1..9  (weight of term 2)
    add = idx % 11                               # 0..10 (per-term offset)

    def bounded(x, i):
        """Bounded term value: floored modulo so Python matches C for any sign."""
        base = ((x % mod) + mod) % mod
        return (base + i * 2 + add) % mod

    ctx = (idx, fn, mod, (w0, w1, w2), add, bounded)
    if complexity == 0:
        return _level0(*ctx)
    if complexity == 1:
        return _level1(*ctx)
    if complexity == 2:
        return _level2(*ctx)
    return _level3(*ctx)


def _floored_mod_c(idx):
    """Shared C helper: floored modulo so negative args agree with the oracle."""
    return (
        "/* Floored modulo: result has the sign of the divisor (always >= 0 here). */\n"
        "static int fmod_%d(int x, int m) {\n" % idx +
        "    int r = x % m;\n"
        "    if (r < 0) r += m;\n"
        "    return r;\n"
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: bounded weight-array, single weighted-accumulate pass.   #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, mod, weights, add, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        total = 0
        for i in range(_N_TERMS):
            total += ws[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    /* Bound each argument into [0, %d) by a floored modular map. */\n" % mod +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Weighted accumulation over the bounded array (single pass). */\n"
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        total += weights[i] * vals[i];\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maps its three int arguments into a bounded weight-array: each value is reduced into "
        "[0, %d) before its bounded per-position offset is added and re-reduced (so per SEI CERT "
        "INT30-C the map is defined even at INT_MIN/INT_MAX and matches the Python oracle), then "
        "accumulates a weighted sum with "
        "compile-time weights %d, %d, %d. With exactly 3 terms, each weight <= 9 and each value < %d, "
        "the total is bounded by 3*9*%d < 2000, far below INT_MAX, so per SEI CERT INT32-C and ISO C11 "
        "6.5.6 no signed-integer overflow can occur. Distinct inputs yield distinct weighted sums, so "
        "the testbench discriminates against any constant-return stub." % (idx, mod, w0, w1, w2, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d) via a floored "
        "modular map, then return the weighted sum with weights %d, %d, %d." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a FILTER pre-pass (drop terms with value % 3 == 0).       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, mod, weights, add, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        total = 0
        for i in range(_N_TERMS):
            if vals[i] % 3 != 0:          # filter: keep terms not divisible by 3
                total += ws[i] * vals[i]
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "/* Filter predicate: keep a term iff its bounded value is not a multiple of 3. */\n"
        "static int keep_%d(int v) {\n" % idx +
        "    return v %% 3 != 0;\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    int vals[%d];\n" % _N_TERMS +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        vals[i] = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "    }\n"
        "    /* Filter pre-pass: only terms passing keep_%d contribute. */\n" % idx +
        "    int total = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        if (keep_%d(vals[i])) {\n" % idx +
        "            total += weights[i] * vals[i];\n"
        "        }\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d extends the baseline weighted sum with a filter pre-pass: each of the three arguments is "
        "reduced into [0, %d) before its bounded position offset is added and re-reduced (per SEI CERT "
        "INT30-C, defined at INT_MIN/INT_MAX and oracle-matching), then the keep predicate drops every "
        "term whose bounded value "
        "is a multiple of 3 before the weighted accumulation (weights %d, %d, %d). Filtering only "
        "removes terms, so the bound on the result is no larger than the unfiltered case (3*9*%d < 2000), "
        "well below INT_MAX, so per SEI CERT INT32-C and ISO C11 6.5.5/6.5.6 no overflow occurs. Distinct "
        "inputs yield distinct sums, so the testbench discriminates against any constant-return stub."
        % (idx, mod, w0, w1, w2, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d) via a floored modular "
        "map, drop any term whose value is a multiple of 3, and return the weighted sum (weights %d, "
        "%d, %d) of the surviving terms." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct-array record + a SECOND computed quantity folded in.        #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, mod, weights, add, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        weighted = 0
        even_count = 0
        for i in range(_N_TERMS):
            weighted += ws[i] * vals[i]
            if vals[i] % 2 == 0:
                even_count += 1
        c_bounded = bounded(c, 2)
        # Fold the second quantity (count of even terms) into the result.
        return weighted + even_count * c_bounded

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n\n"
        "struct Term_%d {\n" % idx +
        "    int val;\n"
        "    int weight;\n"
        "};\n\n"
        + _floored_mod_c(idx) +
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    struct Term_%d terms[%d];\n" % (idx, _N_TERMS) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        terms[i].val = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "        terms[i].weight = weights[i];\n"
        "    }\n"
        "    /* First quantity: the weighted sum.  Second quantity: count of even terms. */\n"
        "    int weighted = 0;\n"
        "    int even_count = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        weighted += terms[i].weight * terms[i].val;\n"
        "        if (terms[i].val % 2 == 0) ++even_count;\n"
        "    }\n"
        "    /* Fold the even-count (0..3) scaled by the bounded third arg into the result. */\n"
        "    int c_bounded = terms[2].val;\n"
        "    return weighted + even_count * c_bounded;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses its three arguments into a `struct Term` record array (value + weight), reducing "
        "each raw value into [0, %d) before its bounded position offset is added and re-reduced (per "
        "SEI CERT INT30-C, defined at INT_MIN/INT_MAX and oracle-matching), then computes TWO "
        "quantities in one pass: a weighted sum (weights %d, "
        "%d, %d) and a count of even-valued terms (0..3). The second quantity is folded into the result "
        "as even_count * c_bounded, where c_bounded < %d. The weighted sum is bounded by 3*9*%d, the "
        "fold by 3*%d, so the total stays under ~2200 -- far below INT_MAX, so per SEI CERT INT32-C and "
        "ISO C11 6.5.6 no overflow occurs. Distinct inputs yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, w0, w1, w2, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d) via a floored modular "
        "map, store value+weight records, compute the weighted sum (weights %d, %d, %d) and the count "
        "of even-valued terms, and return weighted_sum + even_count * (the bounded third argument)."
        % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- malloc'd linked list + two traversals + recursive accumulator.     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, mod, weights, add, bounded):
    w0, w1, w2 = weights

    def ref(a, b, c):
        vals = [bounded(a, 0), bounded(b, 1), bounded(c, 2)]
        ws = [w0, w1, w2]
        # Build list pushing onto head -> reverses order: index 2,1,0.
        nodes = []
        for i in range(_N_TERMS):
            nodes.insert(0, (vals[i], ws[i]))
        # Traversal 1: integer mean of the node values -> threshold.
        s = 0
        cnt = 0
        for v, _w in nodes:
            s += v
            cnt += 1
        thresh = s // cnt if cnt else 0
        # Traversal 2 (recursive in C): weighted sum of nodes with value <= thresh.
        total = 0
        for v, w in nodes:
            if v <= thresh:
                total += w * v
        return total

    cases = [(1, 2, 3), (10, 20, 30), (0, 0, 0), (5, 5, 5), (-7, 11, -2)]
    exps = [ref(*c) for c in cases]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int val;\n"
        "    int weight;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _floored_mod_c(idx) +
        "/* Push a (val, weight) node before head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int val, int weight) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->val = val;\n"
        "    node->weight = weight;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1: integer mean of node values (0 for an empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        sum += cur->val;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): weighted sum of nodes whose value is <= thresh. */\n"
        "static int wsum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = wsum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->val <= thresh) return head->weight * head->val + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int a, int b, int c) {\n" % fn +
        "    int raw[%d] = { a, b, c };\n" % _N_TERMS +
        "    int weights[%d] = { %d, %d, %d };\n" % (_N_TERMS, w0, w1, w2) +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %d; ++i) {\n" % _N_TERMS +
        "        int base = fmod_%d(raw[i], %d);\n" % (idx, mod) +
        "        int v = (base + (int)i * 2 + %d) %% %d;\n" % (add, mod) +
        "        struct Node_%d *next = push_%d(head, v, weights[i]);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = wsum_le_%d(head, thresh);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a malloc'd singly-linked list of the three (value, weight) terms -- each value "
        "reduced into [0, %d) before its bounded position offset is added and re-reduced (per SEI CERT "
        "INT30-C, defined at INT_MIN/INT_MAX and oracle-matching) -- then makes two traversals: "
        "traversal 1 totals the values (ISO C11 "
        "6.5.6) to derive the integer mean threshold, and a recursive traversal 2 accumulates the "
        "weighted sum (weights %d, %d, %d) of only the nodes whose value is at most that threshold. "
        "With 3 terms, weights <= 9 and values < %d, the weighted sum is bounded by 3*9*%d < 2000, far "
        "below INT_MAX, so per SEI CERT INT32-C no overflow occurs. Every node is freed on the success "
        "and OOM paths per SEI CERT MEM31-C (no leak). Distinct inputs yield distinct thresholds and "
        "sums, so the testbench discriminates against any constant-return stub."
        % (idx, mod, w0, w1, w2, mod, mod)
    )
    instruction = (
        "Implement int %s(int a, int b, int c): reduce each argument into [0, %d) via a floored modular "
        "map, store the three (value, weight) terms in a linked list, compute the integer mean of the "
        "values, then return the weighted sum (weights %d, %d, %d) of the terms whose value is at most "
        "that mean." % (fn, mod, w0, w1, w2)
    )
    return _pack(idx, fn, code, reasoning, instruction, cases, exps)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(idx, fn, code, reasoning, instruction, cases, exps):
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (fn, ", ".join(str(x) for x in c), e)
        for c, e in zip(cases, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int a, int b, int c);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "weighted integer summation of 3 arguments",
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (first MULTI-ARG family; B-unblock at f8cffeb).  #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    mod = 40 + (idx % (_MOD_CAP - 40))
    w0 = 1 + (idx % _WEIGHT_CAP)
    w1 = 1 + ((idx + 3) % _WEIGHT_CAP)
    w2 = 1 + ((idx + 6) % _WEIGHT_CAP)
    add = idx % 11
    return mod, w0, w1, w2, add


def _bounded_py(x, i, mod, add):
    base = ((x % mod) + mod) % mod
    return (base + i * 2 + add) % mod


def _oracle_sum_n(a, b, c, complexity, mod, w0, w1, w2, add):
    """Tier-specific oracle mirroring family_sum_n's per-tier ref(a, b, c)."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_bounded_py(a, 0, mod, add),
            _bounded_py(b, 1, mod, add),
            _bounded_py(c, 2, mod, add)]
    ws = [w0, w1, w2]
    if complexity == 0:
        return sum(ws[i] * vals[i] for i in range(_N_TERMS))
    if complexity == 1:
        return sum(ws[i] * vals[i] for i in range(_N_TERMS) if vals[i] % 3 != 0)
    if complexity == 2:
        weighted = sum(ws[i] * vals[i] for i in range(_N_TERMS))
        even_count = sum(1 for v in vals if v % 2 == 0)
        c_bounded = _bounded_py(c, 2, mod, add)
        return weighted + even_count * c_bounded
    # complexity == 3 — push-front list (reverses); sum + threshold-filtered
    # weighted-sum are order-invariant; thresh = sum // cnt with Python `//`
    # which for non-negative bounded values matches C truncation.
    s = sum(vals)
    cnt = len(vals)
    thresh = s // cnt if cnt else 0
    return sum(ws[i] * vals[i] for i in range(_N_TERMS) if vals[i] <= thresh)


def gen_sum_n_tests(idx, complexity=0):
    """Spec-derived testpoints for family_sum_n's int f_idx(int a, int b, int c).

    First MULTI-ARG family adoption — input is a 3-tuple of ints (admit_merge
    B-unblock at f8cffeb handles arity-matching to the 3-arg fn). Per rule-9
    Option (b): testpoints derived from the family's bounded input domain
    (each arg mapped into [0, mod) via floored modulo + per-position offset)."""
    from sample_test_entry import TestEntry
    mod, w0, w1, w2, add = _params_for_idx(idx)

    # Spec-derived tuple picks: each arg-position's modular boundary tested in
    # isolation + an all-midpoint interior + a negative-arg floored-modulo probe.
    tuple_specs = [
        ([0, 0, 0],                  "boundary:all_zero"),
        ([mod - 1, 0, 0],            "boundary:a=mod-1_pre_wraparound_arg0"),
        ([0, mod - 1, 0],            "boundary:b=mod-1_pre_wraparound_arg1"),
        ([0, 0, mod - 1],            "boundary:c=mod-1_pre_wraparound_arg2"),
        ([mod // 2, mod // 2, mod // 2], "interior:all_midpoint"),
        ([-1, -1, -1],               "boundary:all_negative_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=args,  # list of 3 ints — admit_merge multi-arg path consumes it
            expected=_oracle_sum_n(args[0], args[1], args[2], complexity,
                                    mod, w0, w1, w2, add),
            discriminates_because=why,
        )
        for args, why in tuple_specs
    ]


family_sum_n.gen_tests = gen_sum_n_tests


def gen_sum_n_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_sum_n via shared mutation library.

    Phase 4 multi-arg fan-out: FIRST multi-arg adoption (3-int weighted-sum
    entry). Validates that the shared mutation_library handles multi-arg
    signatures end-to-end (FamilyContext.sample_inputs as tuples → oracle
    lambda unpacks → _compile_and_run builds multi-arg driver → check-(2)
    + check-(3) gates as usual).

    No SSOT refactor needed: _compile_and_run already comma-separates
    list/tuple inputs; _extract_entry_function_body regex matches any arg
    list. Multi-arg adoption is purely family-side.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    mod, w0, w1, w2, add = _params_for_idx(idx)
    sample_inputs = (
        [0, 0, 0],
        [mod - 1, 0, 0],
        [0, mod - 1, 0],
        [0, 0, mod - 1],
        [mod // 2, mod // 2, mod // 2],
        [-1, -1, -1],
    )
    positive_quad = family_sum_n(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int a, int b, int c)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda args: _oracle_sum_n(args[0], args[1], args[2],
                                                complexity, mod, w0, w1, w2, add),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_sum_n.gen_negatives = gen_sum_n_negatives
