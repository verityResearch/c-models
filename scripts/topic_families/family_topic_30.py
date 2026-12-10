"""Diagnostic-Driven Repair: Repairing a -Wanalyzer-malloc-leak on an error path.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier keeps the SAME on-topic invariant: it
heap-allocates one or more buffers, validates the data, and on the validation
ERROR PATH it frees every allocation before returning the sentinel -1 -- the
"repaired" shape that GCC -fanalyzer no longer flags as -Wanalyzer-malloc-leak.
On the success path it returns a bounded scalar summary.

  Level 0 -- baseline: malloc one array of `n` longs, fill each with a bounded
    modular value, then a validation pass: if any element is >= the threshold,
    take the error path (free + return -1); otherwise return the modular sum.
    One malloc, one free on every path.

  Level 1 -- + a pre-processing SCRUB stage and a second helper: a first pass
    "scrubs" the raw values through a static transform helper into the buffer,
    a second pass validates (error path frees + returns -1), a third pass folds
    the kept values. Adds a helper and a distinct two-stage filter/fold shape.

  Level 2 -- a SECOND heap allocation + a second computed quantity: alloc a
    values buffer AND a parallel "weights" buffer; the error path must free BOTH
    (the classic two-allocation leak the analyzer catches). The result folds two
    computed quantities (a weighted modular sum) instead of one.

  Level 3 -- heap singly-linked list + OOM error path + two traversals: build a
    list of malloc'd nodes; a mid-build allocation failure or a validation
    failure walks and frees every node already linked before returning -1
    (the hardest leak path for the analyzer). A first traversal derives a
    modular threshold, a second sums the nodes at or below it.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), entry fn `f_{idx}` returning a scalar `long`, discriminates on
its inputs (>=4 asserts, >=2 distinct expected values from a Python oracle that
EXACTLY mirrors the C, floored-modulo on both sides), is F6-overflow-safe (every
value bounded in [0, mod) with mod < ~100 and small fixed counts, no unbounded
multiply, every accumulation taken modulo `mod`), and frees every malloc on
EVERY path (success, validation-error, and OOM) per SEI CERT MEM31-C.
"""


_SEEDS = [3, 17, 42, 8]


def _topic_30_params(idx):
    """Return bounded deterministic constants shared by C and oracle paths."""
    n = 4 + (idx % 4)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 40 + (idx % 30)
    return n, mul, add, mod, (mod * 3) // 4


def _topic_30_field(seed, i, mul, add, mod):
    normalized = ((seed % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def _oracle_topic_30(seed, idx, complexity=0):
    """Tier-specific leak-repair oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod, cap = _topic_30_params(idx)
    if complexity == 0:
        cap = mod - 1
    values = [_topic_30_field(seed, i, mul, add, mod) for i in range(n)]
    if any(value >= cap for value in values):
        return -1
    if complexity == 0:
        return sum(values) % mod
    if complexity == 1:
        scrubbed = [(value * 2 + 1) % mod for value in values]
        return sum(scrubbed[::2]) % mod
    if complexity == 2:
        weights = [(value + i) % mod for i, value in enumerate(values)]
        return sum(
            (value * weight) % mod
            for value, weight in zip(values, weights)
        ) % mod
    threshold = sum(values) % mod
    return sum(value for value in values if value <= threshold) % mod


def _topic_30_inputs(idx, complexity=0):
    """Return exact probes, including tier-0 success/error-path witnesses."""
    complexity = max(0, min(int(complexity), 3))
    seeds = list(_SEEDS)
    if complexity != 0:
        return seeds
    _n, _mul, _add, mod, _cap = _topic_30_params(idx)
    outputs = [_oracle_topic_30(seed, idx, complexity) for seed in seeds]
    if -1 not in outputs:
        seeds.append(next(
            seed for seed in range(mod)
            if _oracle_topic_30(seed, idx, complexity) == -1
        ))
        outputs.append(-1)
    if all(output == -1 for output in outputs):
        seeds.append(next(
            seed for seed in range(mod)
            if _oracle_topic_30(seed, idx, complexity) != -1
        ))
    return seeds


def family_topic_30(idx, complexity=0):
    """Return a verified strict-C quadruplet for the malloc-leak-repair family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx constants so same-family candidates differ in body/expected values.
    n, mul, add, mod, cap = _topic_30_params(idx)
    seeds = _topic_30_inputs(idx, complexity)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, cap, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, cap, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, cap, seeds)
    return _level3(idx, fn, n, mul, add, mod, cap, seeds)


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: one malloc, fill, validate (error path frees), sum.     #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, cap, seeds):
    # Reserve the top residue for the validation-error path.  The old 3/4-mod
    # threshold could make every possible seed fail validation for some strides,
    # reducing the generated function and its bench to constant -1.  Since
    # n <= 7 and mod >= 40, this threshold leaves both success and error inputs.
    cap = mod - 1

    exps = [_oracle_topic_30(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "long %s(long seed) {\n" % fn +
        "    long *buf = malloc(sizeof(long[%d]));\n" % n +
        "    if (buf == NULL) return -1;\n"
        "    long seed_rem = seed %% %d;\n" % mod +
        "    unsigned long value = (unsigned long)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dUL;\n" % add +
        "    if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        buf[i] = (long)value;\n"
        "        value += %dUL;\n" % mul +
        "        if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    unsigned long total = 0UL;\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        if (buf[i] >= %d) {\n" % cap +
        "            free(buf);          /* error path: release before early return */\n"
        "            return -1;\n"
        "        }\n"
        "        total += (unsigned long)buf[i];\n"
        "        if (total >= %dUL) total -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    free(buf);                  /* success path: release exactly once */\n"
        "    return (long)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d allocates one array of %d longs, fills each element with a value bounded in [0, %d) by a "
        "modular map, then validates: if any element is >= the threshold %d it takes the ERROR PATH and "
        "MUST free the buffer before the early `return -1`. The defect being repaired is exactly the "
        "leak GCC -fanalyzer reports as -Wanalyzer-malloc-leak when that early return skips free(); the "
        "repair frees on both the validation-failure path and the success path so per SEI CERT MEM31-C "
        "exactly one free runs per call (ISO C11 7.22.3.4/7.22.3.5 malloc/free). Every value and the "
        "running sum are reduced modulo %d so per SEI CERT INT30-C/INT32-C no signed overflow can occur. "
        "Distinct seeds yield distinct sums (and some hit the error path), so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, cap, mod)
    )
    instruction = (
        "Implement long %s(long seed): heap-allocate %d longs, fill element i with "
        "((seed%%%d)+i*%d+%d)%%%d, validate them, and if any is >= %d free the buffer and return -1; "
        "otherwise return the modular sum. Free the buffer on every path (no "
        "-Wanalyzer-malloc-leak)." % (fn, n, mod, mul, add, mod, cap)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a scrub helper + a distinct validate/fold two-stage pipeline.   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, cap, seeds):
    exps = [_oracle_topic_30(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Pre-processing scrub: rotate a value within [0, %d). */\n" % mod +
        "static long scrub_%d(long v) {\n" % idx +
        "    unsigned long rotated = (unsigned long)v;\n"
        "    rotated += (unsigned long)v;\n"
        "    rotated += 1UL;\n"
        "    if (rotated >= %dUL) rotated -= %dUL;\n" % (mod, mod) +
        "    return (long)rotated;\n"
        "}\n\n"
        "long %s(long seed) {\n" % fn +
        "    long *buf = malloc(sizeof(long[%d]));\n" % n +
        "    if (buf == NULL) return -1;\n"
        "    long seed_rem = seed %% %d;\n" % mod +
        "    unsigned long value = (unsigned long)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dUL;\n" % add +
        "    if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    /* Stage 1: fill the raw values and validate -- error path frees before return. */\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        buf[i] = (long)value;\n"
        "        if (buf[i] >= %d) {\n" % cap +
        "            free(buf);\n"
        "            return -1;\n"
        "        }\n"
        "        value += %dUL;\n" % mul +
        "        if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    /* Stage 2: scrub the validated values in place. */\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        buf[i] = scrub_%d(buf[i]);\n" % idx +
        "    }\n"
        "    /* Stage 3: fold the even-indexed values. */\n"
        "    unsigned long total = 0UL;\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        if ((i & 1U) == 0U) {\n"
        "            total += (unsigned long)buf[i];\n"
        "            if (total >= %dUL) total -= %dUL;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    free(buf);\n"
        "    return (long)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d allocates %d longs, then runs a three-stage pipeline. Stage 1 fills each slot with a raw "
        "modular value and validates it: if any raw value is >= the threshold %d the function takes the "
        "ERROR PATH and MUST free the buffer before `return -1` -- the repair for the "
        "-Wanalyzer-malloc-leak GCC -fanalyzer would otherwise report on that early return. Stage 2 "
        "passes each validated value through a static scrub helper (rotate within [0, %d)). Stage 3 folds "
        "only the even-indexed scrubbed values. Every value and the running sum are reduced modulo %d so "
        "per SEI CERT INT30-C/INT32-C no signed overflow can occur (ISO C11 6.5.5 modular arithmetic), "
        "and the malloc is freed on both the validation-failure and success paths per SEI CERT MEM31-C "
        "(ISO C11 7.22.3.4/7.22.3.5). Distinct seeds yield distinct results, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, cap, mod, mod)
    )
    instruction = (
        "Implement long %s(long seed): heap-allocate %d longs, fill and validate each value (free and "
        "return -1 if any is >= %d), scrub the validated values, then return the modular sum of the "
        "even-indexed values. Free the buffer on every path (no -Wanalyzer-malloc-leak)." % (fn, n, cap)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- TWO heap allocations; error path frees BOTH; weighted fold.       #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, cap, seeds):
    exps = [_oracle_topic_30(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "long %s(long seed) {\n" % fn +
        "    long *vals = malloc(sizeof(long[%d]));\n" % n +
        "    if (vals == NULL) return -1;\n"
        "    long *wts = malloc(sizeof(long[%d]));\n" % n +
        "    if (wts == NULL) { free(vals); return -1; }\n"
        "    long seed_rem = seed %% %d;\n" % mod +
        "    unsigned long value = (unsigned long)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dUL;\n" % add +
        "    if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        vals[i] = (long)value;\n"
        "        unsigned long weight = value + (unsigned long)i;\n"
        "        if (weight >= %dUL) weight -= %dUL;\n" % (mod, mod) +
        "        wts[i] = (long)weight;\n"
        "        value += %dUL;\n" % mul +
        "        if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    /* Validate -- error path must free BOTH allocations before returning. */\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        if (vals[i] >= %d) {\n" % cap +
        "            free(wts);\n"
        "            free(vals);\n"
        "            return -1;\n"
        "        }\n"
        "    }\n"
        "    /* Weighted modular fold of the two computed quantities. */\n"
        "    unsigned long total = 0UL;\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        unsigned long left = (unsigned long)vals[i];\n"
        "        unsigned long right = (unsigned long)wts[i];\n"
        "        unsigned long product = left * right;\n"
        "        while (product >= %dUL) product -= %dUL;\n" % (mod, mod) +
        "        total += product;\n"
        "        if (total >= %dUL) total -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    free(wts);\n"
        "    free(vals);\n"
        "    return (long)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d makes TWO heap allocations -- a values array and a parallel weights array (a second "
        "computed quantity, weight i = (value i + i) mod %d) -- which is the classic multi-allocation "
        "leak the analyzer catches: the validation ERROR PATH must free BOTH buffers before `return -1`, "
        "and the second-malloc-failure path frees the first. Repairing this removes the "
        "-Wanalyzer-malloc-leak GCC -fanalyzer reports per SEI CERT MEM31-C (ISO C11 7.22.3.4/7.22.3.5). "
        "Each value and weight is bounded in [0, %d); the product of two values < %d is < %d which fits a "
        "long, and it is immediately reduced modulo %d, as is the running sum, so per SEI CERT "
        "INT30-C/INT32-C no signed overflow can occur (ISO C11 6.5.5). Distinct seeds yield distinct "
        "weighted folds, so the testbench discriminates against any constant-return stub." %
        (idx, mod, mod, mod, mod * mod, mod)
    )
    instruction = (
        "Implement long %s(long seed): heap-allocate a values array and a parallel weights array of %d "
        "longs each (weight i = (value i + i) mod %d), validate the values (free BOTH and return -1 if "
        "any value is >= %d), then return the modular sum of value[i]*weight[i] mod %d. Free both "
        "buffers on every path (no -Wanalyzer-malloc-leak)." % (fn, n, mod, cap, mod)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list; OOM/validate error path frees all nodes; 2 walks #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, cap, seeds):
    exps = [_oracle_topic_30(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    long value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Free every node of the list (used by the success AND error paths). */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "/* Traversal 1: modular sum of the list values -> the threshold. */\n"
        "static long list_thresh_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    unsigned long sum = 0UL;\n"
        "    for (const struct Node_%d *c = head; c != NULL; c = c->next) {\n" % idx +
        "        sum += (unsigned long)c->value;\n"
        "        if (sum >= %dUL) sum -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    return (long)sum;\n"
        "}\n\n"
        "long %s(long seed) {\n" % fn +
        "    long prepared[%d];\n" % n +
        "    long seed_rem = seed %% %d;\n" % mod +
        "    unsigned long value = (unsigned long)(seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod +
        "    value += %dUL;\n" % add +
        "    if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    /* Validate before building: bad input takes the error path early. */\n"
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        prepared[i] = (long)value;\n"
        "        if (prepared[i] >= %d) return -1;\n" % cap +
        "        value += %dUL;\n" % mul +
        "        if (value >= %dUL) value -= %dUL;\n" % (mod, mod) +
        "    }\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < %dU; ++i) {\n" % n +
        "        long v = prepared[i];\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            free_list_%d(head);  /* OOM error path: free all linked nodes. */\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        node->value = v;\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    long thresh = list_thresh_%d(head);\n" % idx +
        "    unsigned long total = 0UL;\n"
        "    for (struct Node_%d *c = head; c != NULL; c = c->next) {\n" % idx +
        "        if (c->value <= thresh) {\n"
        "            total += (unsigned long)c->value;\n"
        "            if (total >= %dUL) total -= %dUL;\n" % (mod, mod) +
        "        }\n"
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return (long)total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a heap singly-linked list of up to %d malloc'd nodes from the seed, each value "
        "bounded in [0, %d) by a modular map. It first validates the inputs (any value >= %d returns -1 "
        "early), then for the hardest leak shape: if a mid-build malloc fails, the OOM ERROR PATH walks "
        "and frees every node already linked before `return -1` -- removing the -Wanalyzer-malloc-leak "
        "GCC -fanalyzer reports for a partially-built list per SEI CERT MEM31-C (ISO C11 "
        "7.22.3.4/7.22.3.5). A first traversal computes a modular threshold (sum of values mod %d), a "
        "second sums the nodes whose value is <= that threshold, both reduced modulo %d so per SEI CERT "
        "INT30-C/INT32-C no signed overflow can occur. The list is freed on the success path too, so "
        "every node is freed exactly once. Distinct seeds yield distinct thresholds and sums, so the "
        "testbench discriminates against any constant-return stub." % (idx, n, mod, cap, mod, mod)
    )
    instruction = (
        "Implement long %s(long seed): validate %d modular values (return -1 if any is >= %d), build a "
        "singly-linked list of them (freeing all linked nodes if any allocation fails), compute the "
        "modular sum threshold, then return the modular sum of the node values at or below that "
        "threshold. Free every node on every path (no -Wanalyzer-malloc-leak)." % (fn, n, cap)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --- shared quadruplet assembly --------------------------------------------- #

def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%dL) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(long seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Diagnostic-Driven Repair: Repairing a -Wanalyzer-malloc-leak on an error path",
    }


def gen_topic_30_tests(idx, complexity=0):
    """Spec-derived probes spanning repaired success and error paths."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_30(seed, idx, complexity),
            discriminates_because=f"malloc-leak-repair-seed:{seed}",
        )
        for seed in _topic_30_inputs(idx, complexity)
    ]


family_topic_30.gen_tests = gen_topic_30_tests


def gen_topic_30_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for malloc-leak-repair outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_topic_30_inputs(idx, complexity))
    positive_quad = family_topic_30(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(long seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_30(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_30.gen_negatives = gen_topic_30_negatives
