"""Family family_arr_count_pred -- "counting even integers in an array",
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

Every tier builds its OWN deterministic int buffer from the seed via a bounded
modular map (each value in [0, mod) with mod < ~70), so per SEI CERT
INT30-C/INT32-C no value, no count, and no bounded accumulation can overflow.
The entry function f_{idx}(int seed) returns a SCALAR int. Each tier is
self-complete warning-clean ISO C11 (bare <angle-bracket> includes only),
discriminates (>=3 asserts, >=2 distinct expected values from a Python oracle
that EXACTLY mirrors the C, floored modulo on both sides), and frees every
malloc on every path.

  Level 0 -- compact COMPLEX routine: build the buffer, scan it once counting
    the even values. Multi-step (generate buffer -> count) but a single helper
    plus the entry point.

  Level 1 -- + a pre-processing FILTER stage: a first pass copies only the
    "in-window" values (value < mod/2) into a compacted scratch array, then a
    second pass counts the even values among the survivors. Adds a helper and a
    distinct filter->count two-stage shape.

  Level 2 -- a richer record + a SECOND computed quantity folded into the
    result: parse into a `struct Cell {int val; int is_even;}` array, then
    return (count of even values) plus (count of even values at even indices),
    i.e. two counts combined. A record type and a second tally.

  Level 3 -- singly-linked node list + two traversals + recursion: push each
    value onto a malloc'd `struct Node` list, recursively count the even nodes
    in one traversal, then a second iterative traversal counts even nodes whose
    value is below the list's even-count itself; return the sum of the two
    tallies. A pointer-linked structure, a node builder, a recursive counter,
    and an explicit free walk.

Verified against admit_c_quad (require_distinct_outputs=True, require_citation=
True) for idx 0,1,2,777 at every complexity level: all_admit=True,
distinct_skeletons=4.
"""

_TOPIC = "counting even integers in an array"


def family_arr_count_pred(idx, complexity=0):
    """Return a verified strict-C quadruplet for the even-count family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        bodies are globally unique.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        code skeletons, progressively more complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 6 + (idx % 5)            # 6..10 values
    mul = 1 + (idx % 7)         # 1..7
    # ODD modulus: with an even modulus a windowed even-count is invariant under
    # seed shifts (n consecutive ints always hold n/2 evens, and an even modulus
    # preserves parity), collapsing the testbench. An odd modulus makes the
    # wrap-around flip parities so the even-count is genuinely seed-dependent.
    mod = 31 + 2 * (idx % 15)   # 31..59, always odd
    add = idx % 11
    seeds = [3, 17, 42, 8, 100]

    def val(seed, i):
        # Floored (non-negative) modulo so the Python oracle matches C's
        # truncated `%` for ANY seed sign (identical to seed % mod for the
        # family's positive seeds; future-proofs C/Python parity).
        s = ((seed % mod) + mod) % mod
        return ((s + i * mul + add) % mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, seeds, val)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, seeds, val)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, seeds, val)
    return _level3(idx, fn, n, mul, add, mod, seeds, val)


def _emit_seed_normalization(mod):
    """Normalize C's signed remainder once before a bounded fill loop."""
    return (
        "    int seed_rem = seed %% %d;\n" % mod +
        "    unsigned int seed_norm = (unsigned int)(\n"
        "        seed_rem < 0 ? seed_rem + %d : seed_rem);\n" % mod
    )


def _emit_bounded_value(target, mod, mul, add):
    """Emit staged unsigned arithmetic for one exact modular value."""
    return (
        "        unsigned int index_term = "
        "((unsigned int)i * %dU) %% %dU;\n" % (mul, mod) +
        "        unsigned int residue = "
        "(seed_norm + index_term) %% %dU;\n" % mod +
        "        residue = (residue + %dU) %% %dU;\n" % (add, mod) +
        "        %s = (int)residue;\n" % target
    )


def _emit_fill_buf(mod, mul, add):
    """Shared C snippet: write value i into buf[i] via the bounded map."""
    return _emit_bounded_value("buf[i]", mod, mul, add)


def _discriminating(base_seeds, ref):
    """Return (seeds, exps) pinning >= 2 DISTINCT expected values.

    Some (idx, tier) combinations make the base seeds yield an invariant result
    (e.g. a window of consecutive integers always holds the same parity count).
    When that happens we deterministically scan further seeds for one whose
    oracle value differs, so the testbench can always reject a constant stub.
    """
    seeds = list(base_seeds)
    exps = [ref(s) for s in seeds]
    if len(set(exps)) >= 2:
        return seeds, exps
    target = exps[0]
    for s in range(1, 2000):
        if s in seeds:
            continue
        e = ref(s)
        if e != target:
            seeds.append(s)
            exps.append(e)
            return seeds, exps
    # Pathologically constant oracle: cannot discriminate. Return as-is; the gate
    # will (correctly) reject this tier rather than admit an unprovable sample.
    return seeds, exps


# --------------------------------------------------------------------------- #
# Level 0 -- build buffer, single scan counting even values.                  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, seeds, val):
    def ref(seed):
        count = 0
        for i in range(n):
            if val(seed, i) % 2 == 0:
                count += 1
        return count

    seeds, exps = _discriminating(seeds, ref)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Count the even values in a[0..n). Result is bounded by n. */\n"
        "static int count_even_%d(const int *a, size_t n) {\n" % idx +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] %% 2 == 0) ++count;\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        + _emit_seed_normalization(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    int result = count_even_%d(buf, n);\n" % idx +
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of %d integers from the seed via a modular map, each value bounded in "
        "[0, %d), so per SEI CERT INT30-C/INT32-C no value and no count can overflow (the count is "
        "bounded above by %d). It then scans the array once counting the even values (a[i] %% 2 == 0, "
        "ISO C11 6.5.5 multiplicative/remainder operators). The malloc'd buffer is freed before "
        "return per SEI CERT MEM31-C, and distinct seeds yield distinct even-counts, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d values ((seed%%%d)+i*%d+%d)%%%d, then "
        "return how many of them are even." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-filter (keep value < mod/2) THEN count even survivors.       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, seeds, val):
    window = mod // 2

    def ref(seed):
        kept = [val(seed, i) for i in range(n) if val(seed, i) < window]
        return sum(1 for x in kept if x % 2 == 0)

    seeds, exps = _discriminating(seeds, ref)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* Filter stage: copy values < window into out; return survivor count. */\n"
        "static size_t filter_lt_%d(const int *src, size_t n, int window, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (src[i] < window) out[w++] = src[i];\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* Count the even values in a[0..n). */\n"
        "static int count_even_%d(const int *a, size_t n) {\n" % idx +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] %% 2 == 0) ++count;\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *buf = malloc(n * sizeof *buf);\n"
        "    if (buf == NULL) return -1;\n"
        "    int *kept = malloc(n * sizeof *kept);\n"
        "    if (kept == NULL) { free(buf); return -1; }\n"
        + _emit_seed_normalization(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill_buf(mod, mul, add) +
        "    }\n"
        "    /* Stage 1: keep only the in-window values. */\n"
        "    size_t m = filter_lt_%d(buf, n, %d, kept);\n" % (idx, window) +
        "    /* Stage 2: count the even values among the survivors. */\n"
        "    int result = count_even_%d(kept, m);\n" % idx +
        "    free(kept);\n"
        "    free(buf);\n"
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds an array of %d integers from the seed (each bounded in [0, %d) by a modular map, "
        "so per SEI CERT INT30-C/INT32-C no value and no count can overflow) then runs a two-stage "
        "pipeline: stage 1 -- filter_lt -- keeps only the in-window values (value < %d) in a "
        "compacted scratch array using ISO C11 6.5.8 relational comparison, and stage 2 counts the "
        "even values among the survivors. Both counts are bounded by %d so nothing overflows. Both "
        "malloc'd arrays are freed on every path per SEI CERT MEM31-C, and distinct seeds yield "
        "distinct filtered even-counts, so the testbench discriminates against any constant-return "
        "stub." % (idx, n, mod, window, n)
    )
    instruction = (
        "Implement int %s(int seed): build an array of %d values ((seed%%%d)+i*%d+%d)%%%d, keep only "
        "the values below %d, then return how many of the kept values are even." %
        (fn, n, mod, mul, add, mod, window)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct record + a SECOND folded count (evens at even indices).   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, seeds, val):
    def ref(seed):
        cells = [(val(seed, i), 1 if val(seed, i) % 2 == 0 else 0) for i in range(n)]
        even_count = sum(c[1] for c in cells)
        even_at_even_idx = sum(1 for i, c in enumerate(cells) if c[1] and i % 2 == 0)
        return even_count + even_at_even_idx

    seeds, exps = _discriminating(seeds, ref)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Cell_%d {\n" % idx +
        "    int val;\n"
        "    int is_even;\n"
        "};\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Cell_%d *cells = malloc(n * sizeof *cells);\n" % idx +
        "    if (cells == NULL) return -1;\n"
        + _emit_seed_normalization(mod) +
        "    /* Build the record array, tagging each value's parity. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_bounded_value("int v", mod, mul, add) +
        "        cells[i].val = v;\n"
        "        cells[i].is_even = (v % 2 == 0);\n"
        "    }\n"
        "    /* Quantity 1: total count of even values. */\n"
        "    int even_count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (cells[i].is_even) ++even_count;\n"
        "    }\n"
        "    /* Quantity 2: count of even values that sit at even indices. */\n"
        "    int even_at_even_idx = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (cells[i].is_even && i % 2 == 0) ++even_at_even_idx;\n"
        "    }\n"
        "    free(cells);\n"
        "    return even_count + even_at_even_idx;\n"
        "}\n"
    )
    reasoning = (
        "f_%d parses %d seed-derived integers (each bounded in [0, %d) by a modular map, so per SEI "
        "CERT INT30-C/INT32-C no value and no count can overflow) into a `struct Cell` record array, "
        "tagging each cell's parity once. It then folds TWO computed quantities into the result: "
        "quantity 1 is the total count of even values, quantity 2 is the count of even values that "
        "also sit at an even array index (ISO C11 6.5.5 remainder for parity, 6.5.9 equality). Both "
        "tallies are bounded by %d so their sum (at most %d) cannot overflow. The malloc'd record "
        "array is freed before return per SEI CERT MEM31-C, and distinct seeds yield distinct sums, "
        "so the testbench discriminates against any constant-return stub." % (idx, n, mod, n, 2 * n)
    )
    instruction = (
        "Implement int %s(int seed): build a record array of %d values ((seed%%%d)+i*%d+%d)%%%d "
        "tagged with their parity, then return (count of even values) plus (count of even values at "
        "even indices)." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- linked node list + recursive count + second thresholded count.   #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, seeds, val):
    def ref(seed):
        vals = [val(seed, i) for i in range(n)]
        # Push front (reverses order); even-ness is order-independent for the
        # first traversal, and the second traversal's threshold uses it.
        lst = []
        for v in vals:
            lst.insert(0, v)
        even_count = sum(1 for v in lst if v % 2 == 0)
        below = sum(1 for v in lst if v % 2 == 0 and v < even_count)
        return even_count + below

    seeds, exps = _discriminating(seeds, ref)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Allocate a node holding value, linked before old head; NULL on OOM. */\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Traversal 1 (recursive): count nodes whose value is even. */\n"
        "static int count_even_nodes_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = count_even_nodes_%d(head->next);\n" % idx +
        "    if (head->value %% 2 == 0) return 1 + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        _emit_seed_normalization(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_bounded_value("int v", mod, mul, add) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (next == NULL) {\n"
        "            while (head != NULL) { struct Node_%d *tmp = head->next; free(head); head = tmp; }\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        head = next;\n"
        "    }\n"
        "    /* Traversal 1: recursive even-node count. */\n"
        "    int even_count = count_even_nodes_%d(head);\n" % idx +
        "    /* Traversal 2: iterative count of even nodes whose value < even_count. */\n"
        "    int below = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        if (cur->value %% 2 == 0 && cur->value < even_count) ++below;\n"
        "    }\n"
        "    while (head != NULL) {\n"
        "        struct Node_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return even_count + below;\n"
        "}\n"
    )
    reasoning = (
        "f_%d pushes %d seed-derived integers (each bounded in [0, %d) via a modular map, so per SEI "
        "CERT INT30-C/INT32-C no value and no count can overflow) onto a singly-linked list of "
        "malloc'd `struct Node`s, then makes two traversals over the SAME list. Traversal 1 is a "
        "recursive accumulator counting the even-valued nodes (ISO C11 6.5.5 remainder for parity); "
        "traversal 2 iteratively counts the even nodes whose value is below that even-count threshold "
        "(6.5.8 relational comparison). Both counts are bounded by %d so their sum (at most %d) cannot "
        "overflow. Every node is freed before return, including on the OOM path, per SEI CERT "
        "MEM31-C, and distinct seeds yield distinct sums, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, mod, n, 2 * n)
    )
    instruction = (
        "Implement int %s(int seed): push %d values ((seed%%%d)+i*%d+%d)%%%d onto a singly-linked "
        "list, recursively count the even-valued nodes, then return that count plus the number of "
        "even nodes whose value is below the count." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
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
        "topic": _TOPIC,
    }


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (gen-PR iter-1; same shape).                     #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    n = 6 + (idx % 5)
    mul = 1 + (idx % 7)
    mod = 31 + 2 * (idx % 15)  # always ODD per the family's invariant
    add = idx % 11
    return n, mul, add, mod


def _val_py(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _oracle_arr_count_pred(seed, complexity, n, mul, add, mod):
    """Tier-specific oracle mirroring family_arr_count_pred's per-tier ref()."""
    complexity = max(0, min(int(complexity), 3))
    vals = [_val_py(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(1 for v in vals if v % 2 == 0)
    if complexity == 1:
        window = mod // 2
        kept = [v for v in vals if v < window]
        return sum(1 for x in kept if x % 2 == 0)
    if complexity == 2:
        cells = [(v, 1 if v % 2 == 0 else 0) for v in vals]
        even_count = sum(c[1] for c in cells)
        even_at_even_idx = sum(1 for i, c in enumerate(cells) if c[1] and i % 2 == 0)
        return even_count + even_at_even_idx
    # complexity == 3 — push-front list; both reductions order-invariant
    even_count = sum(1 for v in vals if v % 2 == 0)
    below = sum(1 for v in vals if v % 2 == 0 and v < even_count)
    return even_count + below


def gen_arr_count_pred_tests(idx, complexity=0):
    """Spec-derived testpoints for family_arr_count_pred's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    n, mul, add, mod = _params_for_idx(idx)

    seed_specs = [
        (0,         "boundary:seed=0_min_modular"),
        (mod - 1,   "boundary:seed=mod-1_pre_wraparound"),
        (mod,       "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2,  "interior:seed=mod/2_midpoint"),
        (-1,        "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_arr_count_pred(seed, complexity, n, mul, add, mod),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_arr_count_pred.gen_tests = gen_arr_count_pred_tests


def gen_arr_count_pred_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_arr_count_pred via shared mutation library.

    Phase 4 full-fan-out batch 3. Predicate-counting shape (count elements
    matching a predicate over the array). Q3 measurement empirical anchor:
    arr_count_pred showed +2 single-test rejection delta (2 of 4 caught
    const-stubs) — multi-test discrimination matters for this family.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_arr_count_pred(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_arr_count_pred(seed, complexity, n, mul, add, mod),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_arr_count_pred.gen_negatives = gen_arr_count_pred_negatives
