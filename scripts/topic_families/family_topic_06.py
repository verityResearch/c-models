"""Phase-2 family: priority queues (heaps), complexity-tiered.

Topic: "Data Structures: Priority Queues (Heaps)".

Four structurally DISTINCT skeletons (not just different constants):

  complexity 0 -- baseline: build an array-backed binary MAX-heap (sift-up on
                  insert, sift-down on extract) from values derived from the
                  seed by a bounded modular map, perform k extract-max pops, and
                  return the value removed on the k-th pop (the k-th largest).
  complexity 1 -- + a pre-processing FILTER stage and a post-processing fold:
                  only values passing a predicate (value not a multiple of 3)
                  are pushed into the heap, then after popping the top two the
                  result is their modular sum -- an extra helper + two extra
                  stages absent at level 0.
  complexity 2 -- TWO heaps (a max-heap and a min-heap) maintained in parallel,
                  plus a second computed quantity: pop the top of each a few
                  times and fold the running max-top and min-top into a single
                  modular "spread" accumulator (a richer dual-structure shape).
  complexity 3 -- malloc'd heap + full HEAPSORT then a second fold pass:
                  build a max-heap in a heap-allocated buffer, run the in-place
                  heapsort drain to produce an ascending array, scan its
                  even-indexed entries, and return their modular sum. A heap
                  buffer + sort + strided fold.

Every level: self-complete ISO C11 (bare <angle-bracket> includes only, all
helpers defined locally and suffixed with idx for co-compilation), entry fn
f_{idx}(int seed) returning a scalar int, discriminating (>=3 asserts, >=2
distinct expected values from a Python oracle that EXACTLY mirrors the C),
F6-overflow-safe (every heap value is bounded in [0, mod) with mod < ~100 and
the element count is a small fixed constant; the only additions are taken
modulo `mod` so every intermediate stays in [0, mod) -- no unbounded
accumulation, no two-param multiply of unbounded values), and every malloc is
paired with free on every path (no ASan leak). Floored modulo on BOTH the
Python and C sides so negative seeds agree.
"""


def family_topic_06(idx, complexity=0):
    """Return a verified strict-C quadruplet for the priority-queue (heap) family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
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


# --------------------------------------------------------------------------- #
# Shared Python oracle building blocks (mirror the C heap semantics exactly).  #
# --------------------------------------------------------------------------- #
def _max_extract_sequence(values):
    """Return the values popped, in order, by repeated extract-max on a max-heap.

    A correct max-heap pops values in descending order; sorting descending is an
    exact mirror of the C sift-up/sift-down array heap's pop sequence.
    """
    return sorted(values, reverse=True)


def _min_extract_sequence(values):
    """Pop sequence of a min-heap: ascending order."""
    return sorted(values)


# Fixed boundary-rich probes keep generated benches and mutation gates aligned.
SEEDS = (-2147483648, -1, 0, 1, 3, 17, 42, 2147483647)


def _params(idx):
    """Return bounded heap parameters shared by C generation and oracle."""
    return 7 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30


def _heap_values(seed, idx):
    n, mul, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return [(reduced + i * mul + add) % mod for i in range(n)]


def _oracle_topic_06(seed, idx, complexity=0):
    """Mirror all priority-queue tiers over the full signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, add, mod = _params(idx)
    values = _heap_values(seed, idx)
    if complexity == 0:
        return _max_extract_sequence(values)[idx % n]
    if complexity == 1:
        popped = _max_extract_sequence([value for value in values if value % 3])
        if not popped:
            return -1
        if len(popped) == 1:
            return popped[0] % mod
        return (popped[0] + popped[1]) % mod
    if complexity == 2:
        rounds = 2 + idx % 3
        maxq = _max_extract_sequence(values)
        minq = _min_extract_sequence(values)
        acc = 0
        for top_max, top_min in zip(maxq[:rounds], minq[:rounds]):
            acc = (acc + (top_max + top_min) % mod) % mod
        return acc

    smod = 11 + idx % 9
    reduced = ((seed % smod) + smod) % smod
    ascending = sorted((reduced * (i + 1) + add) % smod for i in range(n))
    return sum(ascending[::2]) % smod


# --------------------------------------------------------------------------- #
# Shared C snippets.                                                           #
# --------------------------------------------------------------------------- #
def _max_heap_helpers(idx):
    """Static sift-up / sift-down helpers for an int array-backed MAX-heap."""
    return (
        "static void sift_up_%d(int *h, size_t i) {\n" % idx +
        "    while (i > 0) {\n"
        "        size_t parent = (i - 1) / 2;\n"
        "        if (h[i] <= h[parent]) break;\n"
        "        int tmp = h[i]; h[i] = h[parent]; h[parent] = tmp;\n"
        "        i = parent;\n"
        "    }\n"
        "}\n\n"
        "static void sift_down_%d(int *h, size_t count, size_t i) {\n" % idx +
        "    for (;;) {\n"
        "        size_t l = 2 * i + 1, r = 2 * i + 2, big = i;\n"
        "        if (l < count && h[l] > h[big]) big = l;\n"
        "        if (r < count && h[r] > h[big]) big = r;\n"
        "        if (big == i) break;\n"
        "        int tmp = h[i]; h[i] = h[big]; h[big] = tmp;\n"
        "        i = big;\n"
        "    }\n"
        "}\n\n"
    )


def _max_sift_down_helper(idx):
    """Static sift-down only, for bottom-up heapsort without dead helpers."""
    return (
        "static void sift_down_%d(int *h, size_t count, size_t i) {\n" % idx +
        "    for (;;) {\n"
        "        size_t l = 2 * i + 1, r = 2 * i + 2, big = i;\n"
        "        if (l < count && h[l] > h[big]) big = l;\n"
        "        if (r < count && h[r] > h[big]) big = r;\n"
        "        if (big == i) break;\n"
        "        int tmp = h[i]; h[i] = h[big]; h[big] = tmp;\n"
        "        i = big;\n"
        "    }\n"
        "}\n\n"
    )


def _min_heap_helpers(idx):
    """Static sift-up / sift-down helpers for an int array-backed MIN-heap."""
    return (
        "static void min_sift_up_%d(int *h, size_t i) {\n" % idx +
        "    while (i > 0) {\n"
        "        size_t parent = (i - 1) / 2;\n"
        "        if (h[i] >= h[parent]) break;\n"
        "        int tmp = h[i]; h[i] = h[parent]; h[parent] = tmp;\n"
        "        i = parent;\n"
        "    }\n"
        "}\n\n"
        "static void min_sift_down_%d(int *h, size_t count, size_t i) {\n" % idx +
        "    for (;;) {\n"
        "        size_t l = 2 * i + 1, r = 2 * i + 2, small = i;\n"
        "        if (l < count && h[l] < h[small]) small = l;\n"
        "        if (r < count && h[r] < h[small]) small = r;\n"
        "        if (small == i) break;\n"
        "        int tmp = h[i]; h[i] = h[small]; h[small] = tmp;\n"
        "        i = small;\n"
        "    }\n"
        "}\n\n"
    )


def _fill_loop(mod, mul, add):
    """C snippet computing element i = ((seed%mod)+i*mul+add)%mod into `v`."""
    return ("        int v = ((((seed %% %d) + %d) %% %d + (int)i * %d + %d) %% %d);\n"
            % (mod, mod, mod, mul, add, mod))


# --------------------------------------------------------------------------- #
# Level 0 -- baseline max-heap: build, k extract-max pops, return k-th largest. #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    k = 1 + (idx % n)           # 1..n  (how many extract-max pops)

    seeds = SEEDS
    exps = [_oracle_topic_06(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _max_heap_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    int heap[%d];\n" % n +
        "    size_t count = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _fill_loop(mod, mul, add) +
        "        heap[count] = v;\n"
        "        sift_up_%d(heap, count);\n" % idx +
        "        ++count;\n"
        "    }\n"
        "    int popped = 0;\n"
        "    for (size_t j = 0; j < %d; ++j) {\n" % k +
        "        popped = heap[0];\n"
        "        --count;\n"
        "        heap[0] = heap[count];\n"
        "        sift_down_%d(heap, count, 0);\n" % idx +
        "    }\n"
        "    return popped;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array-backed binary max-heap from %d values, each bounded in [0, %d) by a "
        "floored modular map (so per SEI CERT INT30-C/INT32-C no value can overflow and, because pops "
        "only move existing elements -- never combine them arithmetically -- no intermediate can "
        "overflow either), inserting each with a sift-up (ISO C11 6.5.6 in-bounds index arithmetic on "
        "size_t against a size_t count, per SEI CERT ARR30-C). It then performs %d extract-max pops, "
        "each a sift-down, and returns the value removed on the k-th pop -- the k-th largest element. "
        "No heap memory is allocated (fixed automatic array) so there is nothing to leak. Distinct "
        "seeds yield distinct k-th-largest values, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, k)
    )
    instruction = (
        "Implement int %s(int seed): build a binary max-heap (priority queue) from %d values "
        "((seed%%%d)+i*%d+%d)%%%d, perform %d extract-max operations, and return the value removed on "
        "the last (k-th) extraction (the k-th largest element)." % (fn, n, mod, mul, add, mod, k)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter into the heap + post-pop modular fold of the top two.   #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    seeds = SEEDS
    exps = [_oracle_topic_06(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Predicate: keep a value iff it is not a multiple of 3. */\n"
        "static int keep_%d(int v) { return v %% 3 != 0; }\n\n" % idx +
        _max_heap_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    int heap[%d];\n" % n +
        "    size_t count = 0;\n"
        "    /* Stage 1: pre-filter -- only kept values enter the heap. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _fill_loop(mod, mul, add) +
        "        if (!keep_%d(v)) continue;\n" % idx +
        "        heap[count] = v;\n"
        "        sift_up_%d(heap, count);\n" % idx +
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return -1;\n"
        "    /* Stage 2: pop the top, then (if present) the next; fold them modularly. */\n"
        "    int first = heap[0];\n"
        "    --count;\n"
        "    heap[0] = heap[count];\n"
        "    sift_down_%d(heap, count, 0);\n" % idx +
        "    if (count == 0) return first %% %d;\n" % mod +
        "    int second = heap[0];\n"
        "    return (first + second) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d runs a two-stage priority-queue pipeline. Stage 1 PRE-FILTERS the %d candidate values "
        "(each bounded in [0, %d) by a floored modular map, so per SEI CERT INT30-C/INT32-C none can "
        "overflow), pushing only those passing the keep predicate (not a multiple of 3) into an "
        "array-backed max-heap via sift-up. Stage 2 extracts the top via sift-down, then the next, and "
        "returns their sum taken modulo %d -- so the only addition is reduced into [0, %d) and cannot "
        "overflow (SEI CERT INT32-C); it returns -1 when nothing survives the filter and the single "
        "value mod %d when only one does. All indices are size_t against a size_t count per SEI CERT "
        "ARR30-C / ISO C11 6.5.6, and the heap is a fixed automatic array so there is nothing to leak. "
        "Distinct seeds yield distinct folded results, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): from %d values ((seed%%%d)+i*%d+%d)%%%d, push only those that are "
        "not multiples of 3 into a max-heap, then extract the top two and return their sum modulo %d "
        "(or the single value mod %d if only one survives, or -1 if none do)." %
        (fn, n, mod, mul, add, mod, mod, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- dual heaps (max + min) + a second computed "spread" accumulator.  #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    rounds = 2 + (idx % 3)      # 2..4 pop rounds

    seeds = SEEDS
    exps = [_oracle_topic_06(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _max_heap_helpers(idx)
        + _min_heap_helpers(idx) +
        "int %s(int seed) {\n" % fn +
        "    int maxh[%d];\n" % n +
        "    int minh[%d];\n" % n +
        "    size_t mc = 0, nc = 0;\n"
        "    /* Build a max-heap and a min-heap over the SAME values in parallel. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        _fill_loop(mod, mul, add) +
        "        maxh[mc] = v; sift_up_%d(maxh, mc); ++mc;\n" % idx +
        "        minh[nc] = v; min_sift_up_%d(minh, nc); ++nc;\n" % idx +
        "    }\n"
        "    int acc = 0;\n"
        "    size_t rounds = %d;\n" % rounds +
        "    for (size_t j = 0; j < rounds && mc > 0 && nc > 0; ++j) {\n"
        "        int top_max = maxh[0];\n"
        "        int top_min = minh[0];\n"
        "        /* both tops are in [0, mod); their sum mod `mod` stays in [0, mod). */\n"
        "        int blend = (top_max + top_min) %% %d;\n" % mod +
        "        acc = (acc + blend) %% %d;\n" % mod +
        "        --mc; maxh[0] = maxh[mc]; sift_down_%d(maxh, mc, 0);\n" % idx +
        "        --nc; minh[0] = minh[nc]; min_sift_down_%d(minh, nc, 0);\n" % idx +
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d maintains TWO array-backed priority queues over the same %d seed-derived values (each "
        "bounded in [0, %d) by a floored modular map, so per SEI CERT INT30-C/INT32-C none can "
        "overflow): a max-heap and a min-heap, each built with its own sift-up. It then runs up to %d "
        "pop rounds; in each round it reads the current max-top and min-top (each in [0, %d)), folds "
        "their sum reduced modulo %d into an accumulator that therefore also stays in [0, %d) -- the "
        "only addition is bounded by 2*mod before reduction and 2*%d < INT_MAX, so it cannot overflow "
        "(SEI CERT INT32-C). It then extracts the top of each heap via sift-down. All indices are "
        "size_t against size_t counts per SEI CERT ARR30-C / ISO C11 6.5.6; both heaps are fixed "
        "automatic arrays so there is nothing to leak. Distinct seeds reorder which values land at the "
        "tops (the modular map wraps mod, so the multiset shape -- not just a shift -- changes with the "
        "seed), yielding distinct accumulated blends, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, rounds, mod, mod, mod, mod)
    )
    instruction = (
        "Implement int %s(int seed): from %d values ((seed%%%d)+i*%d+%d)%%%d build both a max-heap and "
        "a min-heap; for up to %d rounds, add (max-top plus min-top) modulo %d to an accumulator and "
        "extract the top of each heap, then return the accumulator." %
        (fn, n, mod, mul, add, mod, rounds, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- malloc'd heap + bottom-up heapify + heapsort + strided fold.      #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    # A MULTIPLICATIVE seed map (s*(i+1)) scrambles the residues so the sorted
    # output's shape -- not just a shift -- changes with the seed; smod in 11..19
    # keeps it discriminating for every idx while staying tiny.
    smod = 11 + (idx % 9)       # 11..19

    seeds = SEEDS
    exps = [_oracle_topic_06(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _max_sift_down_helper(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *heap = malloc(n * sizeof *heap);\n"
        "    if (heap == NULL) return -1;\n"
        "    /* Fill the malloc'd buffer, then build the max-heap bottom-up. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = (((seed %% %d) + %d) %% %d);\n" % (smod, smod, smod) +
        "        int v = ((s * ((int)i + 1) + %d) %% %d);\n" % (add, smod) +
        "        heap[i] = v;\n"
        "    }\n"
        "    for (size_t i = n / 2; i > 0; --i) {\n"
        "        sift_down_%d(heap, n, i - 1);\n" % idx +
        "    }\n"
        "    /* Heapsort drain: repeatedly move the max to the back -> ascending array. */\n"
        "    size_t live = n;\n"
        "    while (live > 1) {\n"
        "        --live;\n"
        "        int tmp = heap[0]; heap[0] = heap[live]; heap[live] = tmp;\n"
        "        sift_down_%d(heap, live, 0);\n" % idx +
        "    }\n"
        "    /* Second pass: strided modular sum of the sorted entries at even indices. */\n"
        "    int acc = 0;\n"
        "    for (size_t i = 0; i < n; i += 2) {\n"
        "        acc = (acc + heap[i]) %% %d;\n" % smod +
        "    }\n"
        "    free(heap);\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d composes a three-stage priority-queue pipeline in a heap-allocated buffer. Stage 1 "
        "builds an array-backed max-heap from %d values v = (s*(i+1)+%d) mod %d, where s = seed mod %d "
        "is first reduced into [0, %d); since s < %d and (i+1) <= %d, the product s*(i+1) is at most "
        "%d and v stays in [0, %d), so per SEI CERT INT30-C/INT32-C no value or intermediate can "
        "overflow (and the heap thereafter only moves existing elements). A bottom-up sift-down pass "
        "builds the heap in linear work. Stage 2 is the in-place HEAPSORT drain: it repeatedly swaps the max into the back "
        "and sift-downs the shrinking prefix, yielding an ascending array (ISO C11 6.5.8 ordered "
        "comparisons). Stage 3 is a strided second pass that sums the sorted entries at even indices "
        "modulo %d, so the accumulator stays in [0, %d) and the only addition is bounded by 2*%d < "
        "INT_MAX before reduction -- no overflow (SEI CERT INT32-C). The malloc'd heap is freed before "
        "return on every path (including the OOM early-return) per SEI CERT MEM31-C, so there is no "
        "leak, and all indices are size_t against size_t counts per SEI CERT ARR30-C. Bottom-up "
        "heap construction uses linear work rather than repeated logarithmic sift-up insertion. The "
        "multiplicative seed map makes the sorted shape -- and hence the strided sum -- depend on the "
        "seed, so distinct seeds yield distinct sums and the testbench discriminates against any "
        "constant-return stub." %
        (idx, n, add, smod, smod, smod, smod, n, (smod - 1) * n + add, smod, smod, smod, smod)
    )
    instruction = (
        "Implement int %s(int seed): build a max-heap (in a malloc'd buffer) from %d values "
        "(seed%%%d*(i+1)+%d)%%%d, heapsort it into ascending order, then return the sum modulo %d of "
        "the sorted elements at even indices (0, 2, 4, ...)." %
        (fn, n, smod, add, smod, smod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    if len(set(exps)) < 2:
        raise ValueError("topic 06 oracle inputs do not discriminate")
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
        "topic": "Data Structures: Priority Queues (Heaps)",
    }


def gen_topic_06_tests(idx, complexity=0):
    """Spec-derived heap seeds including signed-int boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_06(seed, idx, complexity),
            discriminates_because=f"heap-seed:{seed}",
        )
        for seed in SEEDS
    ]


family_topic_06.gen_tests = gen_topic_06_tests


def gen_topic_06_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for priority-queue outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_06(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_06(seed, idx, complexity),
            sample_inputs=SEEDS,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=SEEDS,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_06.gen_negatives = gen_topic_06_negatives
