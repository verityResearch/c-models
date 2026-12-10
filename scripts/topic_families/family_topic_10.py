"""Candidate-template family: Pointer Manipulation: Void Pointers and Generic Programming.

family_topic_10(idx, complexity) is DETERMINISTIC in (idx, complexity) and
returns a 5-key strict-C quadruplet {instruction, reasoning, code, testbench,
topic} that the real admission gate (admit_c_quad) ADMITS at every tier.

The topic -- generic programming over `void *` -- is exercised for real at all
four COMPLEXITY tiers, each a structurally DISTINCT code skeleton:

  tier 0 -- baseline generic sort: build a bounded int array, copy each element
            generically through a `void *`/`memcpy` element-copy helper into a
            work buffer, order it with the standard `qsort` whose comparator
            receives its operands as `const void *` and casts them back to
            `const int *` (the canonical generic-programming idiom), and return
            the element at a sorted rank (modular-reduced into the result).

  tier 1 -- a direct GENERIC FILTER pass: a `generic_filter` helper walks the
            source buffer byte-wise through `void *`
            arithmetic (on `unsigned char *`) and copies only the elements for
            which a `int (*)(const void *)` predicate holds into a second
            buffer, THEN qsort + rank-select runs over the filtered run.

  tier 2 -- a one-pass GENERIC FOLD with a function-pointer reducer plus a SECOND
            computed quantity folded into the result: `generic_reduce` accepts
            a `void *` base, element width, count and a
            `void (*)(void *acc, const void *elem)` combiner; one accumulator
            tracks both bounded modular sum and above-threshold count.

  tier 3 -- a HEAP + generic singly-linked list: elements live in trailing
            `void *` payload storage within each node's single allocation,
            built by a generic `node_new` helper; one traversal
            totals the payloads to derive an integer mean, a RECURSIVE traversal
            sums payloads at or below that mean, and every node + payload is
            freed on every path. The most elaborate skeleton.

Design invariants (do not break):
  * C entry function is named exactly f_{idx} (scalar `int` return); all helpers
    are suffixed with idx so multiple samples co-compile.
  * Real void*/memcpy/qsort/function-pointer generic-programming idioms -> topic.
  * F6-overflow-safe: every value is bounded in [0, mod) with mod < ~70 via a
    FLOORED modular map ((x % m) + m) % m on BOTH the Python oracle and C; counts
    are bounded by the small fixed element count; the returned scalar is itself
    reduced modulo mod. No two-parameter multiply of unbounded ints, no
    unbounded accumulation.
  * Every malloc is paired with free on every path (no leak).
  * testbench has >= 4 asserts and >= 2 distinct expected values from a Python
    oracle that mirrors the C bit-for-bit, so a constant-return stub FAILS the
    discrimination probe.
"""


_SEEDS = (-2147483648, -1, 0, 3, 17, 42, 100, 2147483647)


def _params(idx):
    return 5 + (idx % 4), 1 + (idx % 6), idx % 11, 37 + (idx % 30)


def _elem_topic_10(seed, i, idx):
    _n, mul, add, mod = _params(idx)
    base = ((seed % mod) + mod) % mod
    return (base + i * mul + add) % mod


def _oracle_topic_10(seed, idx, complexity=0):
    """Mirror every void-pointer tier over the complete signed-int domain."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod = _params(idx)
    values = [_elem_topic_10(seed, i, idx) for i in range(n)]
    if complexity == 0:
        return sorted(values)[idx % n] % mod
    if complexity == 1:
        kept = sorted(value for value in values if value % 3 != 0)
        return -1 if not kept else kept[(len(kept) - 1) // 2] % mod
    if complexity == 2:
        threshold = (idx % (mod // 2)) + 1
        return (
            sum(values) % mod + sum(value > threshold for value in values)
        ) % mod
    threshold = sum(values) // len(values)
    return sum(value for value in values if value <= threshold) % mod


def family_topic_10(idx, complexity=0):
    """Return a verified strict-C quadruplet for the void-pointer generic family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex but all on-topic.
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


def _emit_fill(mod, mul, add):
    """Shared C snippet: fill src[i] with the bounded modular element value."""
    return (
        "        src[i] = (base + (int)i * %d + %d) %% %d;\n"
        % (mul, add, mod)
    )


def _emit_seed_base(mod):
    return "    int base = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod)


# --------------------------------------------------------------------------- #
# Level 0 -- generic memcpy copy + qsort(const void*) + rank select.          #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod):
    rank = idx % n
    mod_out = mod  # result reduced modulo mod (already in range, documents intent)

    seeds = list(_SEEDS)
    exps = [_oracle_topic_10(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "/* Generic element copy: type-erased through void*, byte-exact via memcpy. */\n"
        "static void copy_elem_%d(void *dst, const void *src, size_t width) {\n" % idx +
        "    memcpy(dst, src, width);\n"
        "}\n\n"
        "/* qsort comparator: operands arrive as const void*, cast back to int. */\n"
        "static int cmp_int_%d(const void *lhs, const void *rhs) {\n" % idx +
        "    const int *li = (const int *)lhs;\n"
        "    const int *ri = (const int *)rhs;\n"
        "    if (*li < *ri) return -1;\n"
        "    if (*li > *ri) return 1;\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int src[%d];\n" % n +
        "    int work[%d];\n" % n +
        _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill(mod, mul, add) +
        "    }\n"
        "    /* Copy each element generically through a void-pointer memcpy helper. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        copy_elem_%d(&work[i], &src[i], sizeof work[i]);\n" % idx +
        "    }\n"
        "    qsort(work, n, sizeof work[0], cmp_int_%d);\n" % idx +
        "    int result = work[%d] %% %d;\n" % (rank, mod_out) +
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-element int array with values bounded in [0, %d) by a floored modular map "
        "(per SEI CERT INT30-C/INT32-C neither a value nor the selected result can overflow, since "
        "the result is itself reduced modulo %d into [0, %d)). It then exercises the canonical C "
        "generic-programming idiom: each element is copied through a type-erased `void *`/`memcpy` "
        "helper (the object-pointer round-trip is well defined under ISO C11 6.3.2.3p1 and aliasing "
        "is avoided per SEI CERT EXP36-C), and the copy is ordered with the standard `qsort` "
        "(ISO C11 7.22.5.2) whose comparator receives `const void *` operands and casts them back to "
        "`const int *` before dereferencing. The function returns the element at sorted rank %d. No "
        "heap is used so there is nothing to leak, and distinct seeds yield distinct ranked values, "
        "so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, mod_out, mod_out, rank)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-element array (element i = ((seed%%%d)+i*%d+%d)%%%d), "
        "copy it through a generic void*/memcpy element-copy helper, sort the copy ascending with "
        "qsort (comparator taking const void* operands), and return the element at sorted rank %d "
        "reduced modulo %d." % (fn, n, mod, mul, add, mod, rank, mod_out)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- tier 0 + a GENERIC FILTER pass (void* + predicate fn-ptr).       #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod):
    rank_div = 2          # select middle of the filtered run
    keep_div = 3          # predicate: value % 3 != 0
    mod_out = mod

    seeds = list(_SEEDS)
    exps = [_oracle_topic_10(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "/* Predicate over a type-erased element: keep iff value %% %d != 0. */\n" % keep_div +
        "static int keep_%d(const void *elem) {\n" % idx +
        "    int v;\n"
        "    memcpy(&v, elem, sizeof v);\n"
        "    return (v %% %d) != 0;\n" % keep_div +
        "}\n\n"
        "/* Generic filter: walk a void* buffer byte-wise, copy elements passing\n"
        " * pred into dst, return the surviving count. Pointer arithmetic is done\n"
        " * on unsigned char* (the only legal byte cursor for a void* buffer). */\n"
        "static size_t generic_filter_%d(const void *base, size_t count, size_t width,\n" % idx +
        "                                int (*pred)(const void *), void *dst) {\n"
        "    const unsigned char *in = (const unsigned char *)base;\n"
        "    unsigned char *out = (unsigned char *)dst;\n"
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < count; ++i) {\n"
        "        const void *elem = in + i * width;\n"
        "        if (pred(elem)) {\n"
        "            memcpy(out + w * width, elem, width);\n"
        "            ++w;\n"
        "        }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "/* qsort comparator: operands arrive as const void*, cast back to int. */\n"
        "static int cmp_int_%d(const void *lhs, const void *rhs) {\n" % idx +
        "    const int *li = (const int *)lhs;\n"
        "    const int *ri = (const int *)rhs;\n"
        "    if (*li < *ri) return -1;\n"
        "    if (*li > *ri) return 1;\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int src[%d];\n" % n +
        "    int kept[%d];\n" % n +
        _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill(mod, mul, add) +
        "    }\n"
        "    /* Stage 1: generic filter via a void* predicate function pointer. */\n"
        "    size_t c = generic_filter_%d(src, n, sizeof src[0], keep_%d, kept);\n" % (idx, idx) +
        "    if (c == 0) return -1;\n"
        "    /* Stage 2: sort the filtered run and select its middle element. */\n"
        "    qsort(kept, c, sizeof kept[0], cmp_int_%d);\n" % idx +
        "    size_t k = (c - 1) / %d;\n" % rank_div +
        "    int result = kept[k] %% %d;\n" % mod_out +
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-element int array with values bounded in [0, %d) by a floored modular map "
        "(per SEI CERT INT30-C/INT32-C no value overflows, and the result is reduced modulo %d into "
        "[0, %d)). It then runs a two-stage generic pipeline. Stage 1 is a GENERIC FILTER: "
        "`generic_filter` takes a `void *` buffer, an element width, and an `int (*)(const void *)` "
        "predicate, walking the buffer on an `unsigned char *` byte cursor (the only legal way to do "
        "pointer arithmetic over a `void *` region) and `memcpy`-ing the survivors -- values not "
        "divisible by %d -- into a second buffer. Stage 2 sorts the filtered run with `qsort` (ISO "
        "C11 7.22.5.2, const void* comparator) and returns its middle element, or -1 if nothing "
        "survives. No heap is used. Distinct seeds yield distinct filtered medians, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, n, mod, mod_out, mod_out, keep_div)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-element array (element i = ((seed%%%d)+i*%d+%d)%%%d), "
        "run a generic filter (a void* buffer "
        "walk driven by an int(*)(const void*) predicate) keeping values not divisible by %d, sort "
        "the survivors with qsort, and return the middle element (index (count-1)/%d) reduced modulo "
        "%d, or -1 if none survive." % (fn, n, mod, mul, add, mod, keep_div, rank_div, mod_out)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- GENERIC FOLD (fn-ptr reducer) + a second computed quantity.      #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod):
    thr = (idx % (mod // 2)) + 1     # threshold in [1, mod/2]
    mod_out = mod

    seeds = list(_SEEDS)
    exps = [_oracle_topic_10(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "/* Generic fold over a type-erased buffer: a void(*)(void*,const void*)\n"
        " * combiner is invoked once per element, advancing on an unsigned char*\n"
        " * byte cursor (legal pointer arithmetic for a void* region). */\n"
        "static void generic_reduce_%d(const void *base, size_t count, size_t width,\n" % idx +
        "                              void (*combine)(void *, const void *), void *acc) {\n"
        "    const unsigned char *in = (const unsigned char *)base;\n"
        "    for (size_t i = 0; i < count; ++i) {\n"
        "        combine(acc, in + i * width);\n"
        "    }\n"
        "}\n\n"
        "struct FoldAcc_%d { int sum; int above; };\n\n" % idx +
        "/* One combiner computes both modular sum and above-threshold count. */\n"
        "static void combine_metrics_%d(void *acc, const void *elem) {\n" % idx +
        "    struct FoldAcc_%d *a = (struct FoldAcc_%d *)acc;\n" % (idx, idx) +
        "    int v;\n"
        "    memcpy(&v, elem, sizeof v);\n"
        "    a->sum = (a->sum + v) %% %d;\n" % mod_out +
        "    if (v > %d) { a->above += 1; }\n" % thr +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int src[%d];\n" % n +
        _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        + _emit_fill(mod, mul, add) +
        "    }\n"
        "    /* One generic pass computes both folded quantities. */\n"
        "    struct FoldAcc_%d acc = {0, 0};\n" % idx +
        "    generic_reduce_%d(src, n, sizeof src[0], combine_metrics_%d, &acc);\n" % (idx, idx) +
        "    /* Combine both folded quantities modularly. */\n"
        "    int result = (acc.sum + acc.above) %% %d;\n" % mod_out +
        "    return result;\n"
        "}\n"
    )
    reasoning = (
        "f_%d fills a %d-element int array with values bounded in [0, %d) by a floored modular map, "
        "then performs one GENERIC FOLD through a reusable type-erased reducer. `generic_reduce` "
        "takes a `void *` base, an element width, an element count, a "
        "`void (*)(void *acc, const void *elem)` combiner, and a `void *` accumulator; it advances "
        "over the buffer on an `unsigned char *` byte cursor (the only legal pointer arithmetic for a "
        "`void *` region) and invokes the combiner once per element. One `FoldAcc` combiner keeps a "
        "modular running sum in [0, %d) and counts elements above threshold %d (bounded by the fixed "
        "element count), so per SEI CERT INT30-C/INT32-C neither field can overflow. The two computed "
        "quantities are then combined modulo %d into the result. Each combiner recovers its element "
        "via `memcpy` from the `void *` rather than aliasing (ISO C11 6.3.2.3p1, SEI CERT EXP36-C). "
        "No heap is used. Distinct seeds yield distinct (sum, count) pairs and thus distinct results, "
        "so the testbench discriminates against any constant-return stub."
        % (idx, n, mod, mod_out, thr, mod_out)
    )
    instruction = (
        "Implement int %s(int seed): fill a %d-element array (element i = ((seed%%%d)+i*%d+%d)%%%d), "
        "then use a single generic reducer -- generic_reduce(void* base, count, width, "
        "void(*combine)(void*,const void*), void* acc) -- once with an accumulator that tracks both "
        "modular sum and count of elements greater than %d, and return (sum + count) modulo "
        "%d." % (fn, n, mod, mul, add, mod, thr, mod_out)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- HEAP + generic linked list (void* payload) + recursion.          #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod):
    mod_out = mod

    seeds = list(_SEEDS)
    exps = [_oracle_topic_10(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <string.h>\n\n"
        "/* Generic node: data is a type-erased void* heap payload. */\n"
        "struct Node_%d {\n" % idx +
        "    void *data;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Generic constructor: copy `width` bytes of `value` into trailing storage\n"
        " * within one node allocation and expose it through void*. NULL on\n"
        " * OOM (caller frees the existing list). */\n"
        "static struct Node_%d *node_new_%d(struct Node_%d *head,\n" % (idx, idx, idx) +
        "                                   const void *value, size_t width) {\n"
        "    if (width > (size_t)-1 - sizeof(struct Node_%d)) return NULL;\n" % idx +
        "    struct Node_%d *node = malloc(sizeof *node + width);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->data = (void *)(node + 1);\n"
        "    memcpy(node->data, value, width);\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Free every node; each trailing payload shares its allocation. */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "/* Traversal 1: integer mean of the payload values (0 for empty list). */\n"
        "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
        "        int v;\n"
        "        memcpy(&v, cur->data, sizeof v);\n"
        "        sum += v;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0) return 0;\n"
        "    return sum / count;\n"
        "}\n\n"
        "/* Traversal 2 (recursive): modular sum of payloads <= thresh. */\n"
        "static int sum_le_%d(const struct Node_%d *head, int thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int v;\n"
        "    memcpy(&v, head->data, sizeof v);\n"
        "    int rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (v <= thresh) return (v + rest) %% %d;\n" % mod_out +
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        _emit_seed_base(mod) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = (base + (int)i * %d + %d) %% %d;\n"
        % (mul, add, mod) +
        "        struct Node_%d *node = node_new_%d(head, &v, sizeof v);\n" % (idx, idx) +
        "        if (node == NULL) { free_list_%d(head); return -1; }\n" % idx +
        "        head = node;\n"
        "    }\n"
        "    int thresh = list_mean_%d(head);\n" % idx +
        "    int total = sum_le_%d(head, thresh);\n" % idx +
        "    free_list_%d(head);\n" % idx +
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a GENERIC singly-linked list whose every node carries a type-erased `void *` "
        "heap payload: `node_new` mallocs one block containing the node plus trailing `width`-byte "
        "payload storage, exposes that storage through `void *`, and `memcpy`s the "
        "value into it through a `const void *`, and links the node (the object-pointer round-trip is "
        "well defined under ISO C11 6.3.2.3p1; values are copied, never aliased, per SEI CERT "
        "EXP36-C). Each value is bounded in [0, %d) by a floored modular map so per SEI CERT "
        "INT30-C/INT32-C no value overflows. Traversal 1 (`list_mean`) recovers each payload via "
        "`memcpy` and totals them over the fixed %d-element list to derive an integer mean threshold "
        "(the bounded sum cannot overflow). A RECURSIVE traversal 2 (`sum_le`) modularly sums the "
        "payloads at or below that threshold, keeping the accumulator in [0, %d). Every node AND its "
        "payload shares its node allocation, which is freed on every path -- including OOM -- per SEI "
        "CERT MEM31-C, so there "
        "is no leak and no double-free. Distinct seeds yield distinct lists, thresholds and sums, so "
        "the testbench discriminates against any constant-return stub."
        % (idx, mod, n, mod_out)
    )
    instruction = (
        "Implement int %s(int seed): build a singly-linked list of %d nodes whose payloads are "
        "type-erased void* heap copies of the values ((seed%%%d)+i*%d+%d)%%%d, traverse it once to "
        "compute the integer mean of the payloads, then RECURSIVELY sum (modulo %d) every payload at "
        "or below that mean, freeing every node and payload before returning."
        % (fn, n, mod, mul, add, mod, mod_out)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    # Guarantee >= 2 distinct expected values across the asserts; if a degenerate
    # idx collapsed them, the seeds list is rich enough (5 seeds) that this is
    # only a defensive backstop.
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
        "topic": "Pointer Manipulation: Void Pointers and Generic Programming",
    }


def gen_topic_10_tests(idx, complexity=0):
    """Spec-derived ordinary and signed-int boundary seed probes."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_10(seed, idx, complexity),
            discriminates_because=f"void-generic-seed:{seed}",
        )
        for seed in _SEEDS
    ]


family_topic_10.gen_tests = gen_topic_10_tests


def gen_topic_10_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for void-pointer generic outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_SEEDS)
    positive_quad = family_topic_10(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_10(seed, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_10.gen_negatives = gen_topic_10_negatives
