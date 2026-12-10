"""Behavior-preserving refactoring family, COMPLEXITY-TIERED into four
structurally distinct skeletons (complexity 0..3, clamped internally).

The TOPIC is "extract a helper without changing observable behavior": at every
tier the per-element transform (and, at higher tiers, the predicate / combine /
node steps) is pulled OUT of the entry function into one or more named pure
helpers. Per ISO C11 6.5.2.2, calling a side-effect-free function yields a value
with no other observable effect, so replacing an inline expression with a call
to the extracted helper is behavior-preserving -- the scalar returned by f_{idx}
is identical to the equivalent inlined implementation.

  Level 0 -- the original shape, made compact-but-complex: build a small fixed
    internal int array (seeded by `seed`), apply an EXTRACTED per-element
    transform helper (clamp into a band, then offset), and return the sum.

  Level 1 -- level 0 + a second EXTRACTED stage: a filter predicate helper marks
    each element keep/drop, then a separate accumulation pass sums the extracted
    transform of only the kept elements. Two helpers, a two-stage filter pipeline.

  Level 2 -- a `struct Acc` record carrying TWO computed quantities (a running
    sum and a running count of "high" elements) folded by an EXTRACTED combine
    helper, and a final EXTRACTED finalize helper that mixes the two into one
    scalar. Record type + dual accumulation = a different control-flow shape.

  Level 3 -- a malloc'd singly-linked list: an EXTRACTED push helper builds the
    nodes, an EXTRACTED recursive accumulator folds the transform over the list,
    and an explicit free walk releases every node. Pointer structure + recursion.

Every level is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), the entry fn is f_{idx}(int seed) returning a scalar long,
discriminates on seed (>=3 asserts, >=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C bit-for-bit), is F6-overflow-safe (every
element bounded in [0, mod) with mod < 100 and a small fixed element count, so
the long accumulator cannot overflow; the only multiplies are by compile-time
constants), and frees every malloc (no ASan/analyzer leak). Floored modulo
(((x % m) + m) % m) is used on BOTH sides so any seed sign agrees.
"""


_SEEDS = [3, 17, 42, 8, 100]


def _topic_32_params(idx):
    """Return bounded deterministic constants shared by C and oracle paths."""
    return (
        5 + (idx % 4),
        1 + (idx % 7),
        idx % 11,
        40 + (idx % 30),
        idx % 5,
        25 + (idx % 12),
        1 + (idx % 4),
    )


def _topic_32_element(seed, i, mul, add, mod):
    normalized = ((seed % mod) + mod) % mod
    return (normalized + i * mul + add) % mod


def _topic_32_transform(value, lo, hi, off):
    return min(max(value, lo), hi) + off


def _oracle_topic_32(seed, idx, complexity=0):
    """Tier-specific helper-extraction oracle shared by every output path."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod, lo, hi, off = _topic_32_params(idx)
    values = [_topic_32_element(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 1:
        values = [value for value in values if value % 3 != 0]
    total = sum(_topic_32_transform(value, lo, hi, off) for value in values)
    if complexity == 2:
        threshold = (lo + hi) // 2
        total += sum(value >= threshold for value in values) * off
    return total


def family_topic_32(idx, complexity=0):
    """Return a verified strict-C quadruplet for the refactoring-extraction family.

    Args:
      idx: sample index; parameterizes the entry-fn / helper names and constants.
      complexity: 0..3 (clamped); selects one of four progressively richer,
        structurally distinct code skeletons that all keep the helper-extraction
        topic central.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Deterministic, idx-varying constants -- all kept small so the bounded
    # accumulation stays provably in range (F6-safe).
    n, mul, add, mod, lo, hi, off = _topic_32_params(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, lo, hi, off, _SEEDS)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, lo, hi, off, _SEEDS)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, lo, hi, off, _SEEDS)
    return _level3(idx, fn, n, mul, add, mod, lo, hi, off, _SEEDS)


def _emit_elem_c(mod, mul, add):
    """Shared C snippet: compute element i (bounded in [0, mod)) into `int v`."""
    return (
        "        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
        % (mod, mod, mod, mul, add, mod)
    )


def _emit_transform_c(idx, lo, hi, off):
    """Shared C snippet: the EXTRACTED pure per-element transform helper."""
    return (
        "/* Extracted pure transform: clamp x into [%d, %d] then add the offset. */\n"
        % (lo, hi) +
        "static long transform_%d(int x) {\n" % idx +
        "    if (x < %d) { x = %d; }\n" % (lo, lo) +
        "    if (x > %d) { x = %d; }\n" % (hi, hi) +
        "    return (long)x + %d;\n" % off +
        "}\n\n"
    )


# --------------------------------------------------------------------------- #
# Level 0 -- original: fixed array, extracted transform, sum. One forward pass #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, lo, hi, off, seeds):
    exps = [_oracle_topic_32(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_transform_c(idx, lo, hi, off) +
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    long total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem_c(mod, mul, add) +
        "        total += transform_%d(v);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d seeded elements, each bounded in [0, %d) by a modular map, "
        "and sums an EXTRACTED pure transform (clamp into [%d, %d] then add %d) over "
        "them. Pulling that inline clamp-and-add expression into the pure helper "
        "transform_%d is behavior-preserving: per ISO C11 6.5.2.2 a call to a "
        "side-effect-free function yields a value with no other observable effect, so "
        "substituting the call for the inlined expression cannot change the result. "
        "Per SEI CERT INT30-C/INT32-C every element is < %d and the transformed "
        "contribution is at most %d, so summing %d of them in a long cannot overflow. "
        "Distinct seeds yield distinct sums, so the testbench discriminates against "
        "any constant-return stub."
        % (idx, n, mod, lo, hi, off, idx, mod, hi + off, n)
    )
    instruction = (
        "Implement long %s(int seed): build %d elements ((seed%%%d)+i*%d+%d)%%%d, "
        "apply a per-element transform (clamp into [%d, %d] then add %d) that is "
        "EXTRACTED into a pure helper rather than inlined, and return the sum."
        % (fn, n, mod, mul, add, mod, lo, hi, off)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + extracted filter predicate -> two-stage filter then accumulate #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, lo, hi, off, seeds):
    exps = [_oracle_topic_32(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        + _emit_transform_c(idx, lo, hi, off) +
        "/* Extracted predicate: keep an element iff it is not a multiple of 3. */\n"
        "static int keep_%d(int x) {\n" % idx +
        "    return (x %% 3) != 0;\n"
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    long total = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem_c(mod, mul, add) +
        "        /* Stage 1: extracted filter predicate. */\n"
        "        if (!keep_%d(v)) { continue; }\n" % idx +
        "        /* Stage 2: accumulate the extracted transform of kept elements. */\n"
        "        total += transform_%d(v);\n" % idx +
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds %d seeded elements (each bounded in [0, %d) by a modular map) and "
        "runs a two-stage pipeline whose stages are both EXTRACTED helpers: stage 1 is "
        "the pure predicate keep_%d (element not a multiple of 3), stage 2 accumulates "
        "the pure transform_%d (clamp into [%d, %d] then add %d) of only the kept "
        "elements. Extracting the inline predicate and transform into named pure "
        "functions is behavior-preserving per ISO C11 6.5.2.2: side-effect-free calls "
        "yield exactly the value the inlined expressions would, so the observable result "
        "is unchanged. Per SEI CERT INT30-C/INT32-C each kept contribution is at most %d "
        "and at most %d elements are summed, so the long accumulator cannot overflow. "
        "Distinct seeds yield distinct sums, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod, idx, idx, lo, hi, off, hi + off, n)
    )
    instruction = (
        "Implement long %s(int seed): build %d elements ((seed%%%d)+i*%d+%d)%%%d, then "
        "(stage 1) keep only elements that are not multiples of 3 via an EXTRACTED "
        "predicate helper, and (stage 2) return the sum of an EXTRACTED transform "
        "(clamp into [%d, %d] then add %d) over the kept elements."
        % (fn, n, mod, mul, add, mod, lo, hi, off)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct Acc carrying TWO quantities + extracted combine/finalize   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, lo, hi, off, seeds):
    # Threshold for the "high" count, in the middle of the clamp band.
    thr = (lo + hi) // 2

    exps = [_oracle_topic_32(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "struct Acc_%d {\n" % idx +
        "    long sum;\n"
        "    long high;\n"
        "};\n\n"
        + _emit_transform_c(idx, lo, hi, off) +
        "/* Extracted combine: fold one element into the dual accumulator. */\n"
        "static struct Acc_%d combine_%d(struct Acc_%d acc, int v) {\n"
        % (idx, idx, idx) +
        "    acc.sum += transform_%d(v);\n" % idx +
        "    if (v >= %d) { acc.high += 1; }\n" % thr +
        "    return acc;\n"
        "}\n\n"
        "/* Extracted finalize: mix the two computed quantities into one scalar. */\n"
        "static long finalize_%d(struct Acc_%d acc) {\n" % (idx, idx) +
        "    return acc.sum + acc.high * %d;\n" % off +
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Acc_%d acc = { 0, 0 };\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem_c(mod, mul, add) +
        "        acc = combine_%d(acc, v);\n" % idx +
        "    }\n"
        "    return finalize_%d(acc);\n" % idx +
        "}\n"
    )
    reasoning = (
        "f_%d folds %d seeded elements (each bounded in [0, %d) by a modular map) into a "
        "`struct Acc` record carrying TWO computed quantities -- a running sum of the "
        "transform and a running count of elements >= %d -- via the EXTRACTED pure "
        "combine_%d helper, then mixes the two into one scalar via the EXTRACTED "
        "finalize_%d helper (sum + high*%d). Extracting the inline fold and the inline "
        "mix into named pure functions is behavior-preserving per ISO C11 6.5.2.2: each "
        "side-effect-free call returns exactly the value the inlined code would, so the "
        "observable result is identical. Per SEI CERT INT30-C/INT32-C the sum of at most "
        "%d contributions (each <= %d) plus high (<= %d) times %d stays far inside long, "
        "so nothing overflows. Distinct seeds yield distinct results, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, n, mod, thr, idx, idx, off, n, hi + off, n, off)
    )
    instruction = (
        "Implement long %s(int seed): build %d elements ((seed%%%d)+i*%d+%d)%%%d and fold "
        "them into a struct accumulator holding both the sum of an EXTRACTED transform "
        "(clamp into [%d, %d] then add %d) and the count of elements >= %d, using an "
        "EXTRACTED combine helper, then return an EXTRACTED finalize of (sum + count*%d)."
        % (fn, n, mod, mul, add, mod, lo, hi, off, thr, off)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd linked list + extracted push + recursive accumulator     #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, lo, hi, off, seeds):
    exps = [_oracle_topic_32(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        + _emit_transform_c(idx, lo, hi, off) +
        "/* Extracted push: allocate a node holding value, linked before head. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n"
        % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) { return NULL; }\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Extracted recursive accumulator: sum the transform over the list. */\n"
        "static long sum_transform_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) { return 0; }\n"
        "    return transform_%d(head->value) + sum_transform_%d(head->next);\n"
        % (idx, idx) +
        "}\n\n"
        "long %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_elem_c(mod, mul, add) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct Node_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    long total = sum_transform_%d(head);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a singly-linked list of %d seeded nodes (each value bounded in "
        "[0, %d) by a modular map) via the EXTRACTED push_%d helper, then sums the "
        "EXTRACTED transform_%d (clamp into [%d, %d] then add %d) over the list with the "
        "EXTRACTED recursive accumulator sum_transform_%d. Extracting the node build, "
        "the per-element transform, and the fold into named pure helpers is "
        "behavior-preserving per ISO C11 6.5.2.2: each side-effect-free call yields "
        "exactly the value the inlined code would, so the observable scalar is unchanged. "
        "Per SEI CERT INT30-C/INT32-C each contribution is at most %d and at most %d are "
        "summed, so the long total cannot overflow. Every malloc'd node is freed before "
        "return (including on the OOM path) per SEI CERT MEM31-C, so there is no leak. "
        "Distinct seeds yield distinct sums, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod, idx, idx, lo, hi, off, idx, hi + off, n)
    )
    instruction = (
        "Implement long %s(int seed): build a singly-linked list of %d nodes with values "
        "((seed%%%d)+i*%d+%d)%%%d using an EXTRACTED push helper, then return the sum of "
        "an EXTRACTED transform (clamp into [%d, %d] then add %d) over the list computed "
        "by an EXTRACTED recursive accumulator, freeing every node."
        % (fn, n, mod, mul, add, mod, lo, hi, off)
    )
    return _pack(idx, fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(idx, fn, code, reasoning, instruction, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = ("Behavior-Preserving Refactoring: Extracting a helper without "
             "changing observable behavior")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_32_tests(idx, complexity=0):
    """Spec-derived seeds spanning helper-extraction behavior."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_32(seed, idx, complexity),
            discriminates_because=f"helper-extraction-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_32.gen_tests = gen_topic_32_tests


def gen_topic_32_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for helper-extraction outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_32(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_32(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_32.gen_negatives = gen_topic_32_negatives
