"""Function Pointers & Callbacks family, COMPLEXITY-TIERED into four
structurally-distinct skeletons (complexity 0..3, clamped internally).

The topic is real at every tier: the operation actually applied is selected at
RUNTIME by indexing a table of function pointers (callbacks) and invoking it
through the indirection operator -- never by a compile-time branch on the
selector. The tiers differ in CODE SKELETON, not just constants:

  tier 0 -- DISPATCH TABLE + REDUCER callback: build a small fixed int buffer,
            map every element through a transform callback chosen from an
            `int(*)(int)` table, and fold the mapped values with a reducer
            callback chosen from an `int(*)(int,int)` table. One compact
            multi-step routine.

  tier 1 -- + a PREDICATE-callback FILTER stage: a first pass keeps only the
            elements for which a predicate callback (`int(*)(int)`) returns
            true, compacting them into a second buffer; the transform+reduce
            fold then runs over the survivors. An extra callback type and an
            extra traversal absent at tier 0.

  tier 2 -- RICHER STRUCTURE + a SECOND computed quantity: the transforms live
            in a struct-of-{tag, callback} operation table, and the result
            folds together TWO quantities -- the reduced transformed sum AND a
            count of elements satisfying a comparator callback (`int(*)(int,
            int)`) against a runtime pivot -- combined modularly into one
            scalar. A record type plus a second callback-driven measurement.

  tier 3 -- HEAP + a linked PIPELINE of callbacks: the buffer is malloc'd and
            filled by a generator callback, then a singly-linked list of stage
            nodes -- each carrying a transform function pointer -- is walked so
            every element flows through the whole callback pipeline in order;
            a final reducer callback folds the result. Every malloc is paired
            with free on every path.

Every level is self-complete warning-clean ISO C11, returns a scalar int from
f_{idx}(unsigned selector) (tier 2 takes a second unsigned pivot selector),
discriminates on the selector (>=4 asserts, >=2 distinct expected values from a
Python oracle that EXACTLY mirrors the C bit-for-bit), and is F6-overflow-safe:
the unsigned selector(s) are reduced modulo small table lengths before any use,
the data values live in [0, 8] (or [0, mod) with a small mod), and every fold
either stays bounded by construction or is taken modulo a small constant, so no
intermediate can overflow on an emitted entry path. The bench requires at least
two distinct outputs; it does not require every distinct selector to produce a
unique result.
"""

TOPIC = "Pointer Manipulation: Function Pointers & Callbacks"

_SELECTORS = (0, 1, 2, 3, 7, 13, 100, 4294967295)
_PAIR_SELECTORS = (
    (0, 0),
    (1, 2),
    (2, 4),
    (7, 8),
    (13, 5),
    (4294967295, 0),
    (0, 4294967295),
    (4294967295, 4294967295),
)


def _transform_topic_09(value, operation):
    if operation == 0:
        return 2 * value
    if operation == 1:
        return value + 1
    if operation == 2:
        return -value
    return value if value < 3 else 3


def _reduce_topic_09(accumulator, value, reducer):
    return accumulator + value if reducer == 0 else max(accumulator, value)


def _pipeline_transform_topic_09(value, operation):
    if operation == 0:
        return 2 * value
    if operation == 1:
        return value + 1
    if operation == 2:
        return value if value < 3 else 3
    return value


def _oracle_topic_09(selector, idx, complexity=0, pivot_selector=0):
    """Mirror all callback tiers across full-width unsigned selectors."""
    complexity = max(0, min(int(complexity), 3))
    selector &= 0xFFFFFFFF
    pivot_selector &= 0xFFFFFFFF
    if complexity == 3:
        reducer = selector % 2
        stages = (
            (selector // 2) % 4,
            (selector // 8) % 4,
            (selector // 32) % 4,
        )
        values = [(i * 3 + idx % 7) % 9 for i in range(6)]
        accumulator = (0, -1000)[reducer]
        for value in values:
            for stage in stages:
                value = _pipeline_transform_topic_09(value, stage)
            accumulator = _reduce_topic_09(accumulator, value, reducer)
        return accumulator

    data = _data(idx)
    operation = selector % 4
    if complexity == 0:
        reducer = (selector // 4) % 2
        values = data
    elif complexity == 1:
        predicate = (selector // 4) % 2
        reducer = (selector // 8) % 2
        values = [
            value for value in data
            if (value % 2 == 0 if predicate == 0 else value > 0)
        ]
    else:
        comparator = (selector // 4) % 2
        pivot = pivot_selector % 9
        tag = (2, 3, 5, 7)[operation]
        transformed_sum = sum(
            _transform_topic_09(value, operation) for value in data
        )
        count = sum(
            value >= pivot if comparator == 0 else value < pivot
            for value in data
        )
        mod = 100 + (idx % 50)
        return (transformed_sum * tag + count * 11) % mod

    accumulator = (0, -1000)[reducer]
    for value in values:
        accumulator = _reduce_topic_09(
            accumulator, _transform_topic_09(value, operation), reducer,
        )
    return accumulator


def family_topic_09(idx, complexity=0):
    """Return a verified strict-C quadruplet for the callbacks family.

    Args:
      idx: sample index; parameterizes the entry-fn name, helper names and the
        per-sample constants so every body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally-distinct
        callback skeletons, progressively more elaborate.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


# --------------------------------------------------------------------------- #
# Shared, per-idx fixed data (bounded values, no overflow possible).          #
# Mirrors the C `data[]` initializer exactly.                                  #
# --------------------------------------------------------------------------- #
def _data(idx):
    base = [3, 1, 4, 1, 5, 9]
    # Each element shifted into 0..8 by a per-idx rotation; bounded -> safe.
    return [((v + (idx % 7)) % 9) for v in base]


# --------------------------------------------------------------------------- #
# Tier 0 -- dispatch table of transform callbacks + reducer callback fold.    #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    data = _data(idx)
    n = len(data)
    data_init = ", ".join(str(v) for v in data)

    selectors = list(_SELECTORS)
    exps = [_oracle_topic_09(selector, idx, 0) for selector in selectors]

    code = (
        "#include <limits.h>\n"
        "#include <stddef.h>\n\n"
        "typedef int (*transform_cb_%d)(int);\n" % idx +
        "typedef int (*reduce_cb_%d)(int, int);\n\n" % idx +
        "static int t_double_%d(int x) {\n" % idx +
        "    if (x > INT_MAX / 2) return INT_MAX;\n"
        "    if (x < INT_MIN / 2) return INT_MIN;\n"
        "    return x + x;\n"
        "}\n" +
        "static int t_inc_%d(int x) {\n" % idx +
        "    return x == INT_MAX ? INT_MAX : x + 1;\n"
        "}\n" +
        "static int t_neg_%d(int x) {\n" % idx +
        "    int maximum = INT_MAX;\n"
        "    if (x < 0) {\n"
        "        int shifted = x + maximum;\n"
        "        if (shifted < 0) return maximum;\n"
        "        return maximum - shifted;\n"
        "    }\n"
        "    return (maximum - x) - maximum;\n"
        "}\n" +
        "static int t_clamp3_%d(int x) { return x < 3 ? x : 3; }\n\n" % idx +
        "static int r_sum_%d(int acc, int v) { return acc + v; }\n" % idx +
        "static int r_max_%d(int acc, int v) { return v > acc ? v : acc; }\n\n" % idx +
        "int %s(unsigned selector) {\n" % fn +
        "    static const int data[%d] = { %s };\n" % (n, data_init) +
        "    const transform_cb_%d transforms[4] = {\n" % idx +
        "        t_double_%d, t_inc_%d, t_neg_%d, t_clamp3_%d };\n" % (idx, idx, idx, idx) +
        "    const reduce_cb_%d reducers[2] = { r_sum_%d, r_max_%d };\n" % (idx, idx, idx) +
        "    const int red_init[2] = { 0, -1000 };\n"
        "    unsigned op = selector %% 4U;\n"
        "    unsigned red = (selector / 4U) %% 2U;\n"
        "    const transform_cb_%d tr = transforms[op];\n" % idx +
        "    const reduce_cb_%d rd = reducers[red];\n" % idx +
        "    int acc = red_init[red];\n"
        "    for (size_t i = 0; i < %du; ++i) {\n" % n +
        "        acc = rd(acc, tr(data[i]));\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d drives a fixed buffer of %d small non-negative ints (each in [0, 8]) through a "
        "function-pointer DISPATCH TABLE: a transform callback `int(*)(int)` is selected at runtime "
        "as transforms[selector %% 4] and a reducer callback `int(*)(int,int)` as reducers[(selector/4) "
        "%% 2], each invoked through the indirection (function-call) operator per ISO C11 6.5.2.2 (and "
        "6.3.2.1 for the function-to-pointer conversion). Per SEI CERT EXP37-C every callback is called "
        "through a pointer whose declared type exactly matches its definition. The unsigned selector is "
        "reduced modulo the exact table lengths before indexing, so per ARR30-C no table access is out of "
        "bounds even for the largest unsigned selector; all transforms (doubling at most 8->16, inc, "
        "negate, clamp) and the fold keep values tiny. The transform callbacks guard or saturate "
        "boundaries before operating, so they remain total for every int input. Thus per SEI CERT "
        "INT32-C no signed overflow can occur. The selected cases produce multiple expected values, so "
        "the testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(unsigned selector): over a fixed internal array of %d small non-negative "
        "integers, use a dispatch table of function pointers to select (by selector %% 4) a per-element "
        "transform callback and (by (selector/4) %% 2) a reducer callback, map every element through the "
        "transform, fold the results with the reducer, and return the bounded scalar accumulator." % (fn, n)
    )
    return _pack(fn, selectors, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- tier 0 + a predicate-callback FILTER pass over the buffer.        #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    data = _data(idx)
    n = len(data)
    data_init = ", ".join(str(v) for v in data)

    selectors = list(_SELECTORS)
    exps = [_oracle_topic_09(selector, idx, 1) for selector in selectors]

    code = (
        "#include <limits.h>\n"
        "#include <stddef.h>\n\n"
        "typedef int (*transform_cb_%d)(int);\n" % idx +
        "typedef int (*predicate_cb_%d)(int);\n" % idx +
        "typedef int (*reduce_cb_%d)(int, int);\n\n" % idx +
        "static int t_double_%d(int x) {\n" % idx +
        "    if (x > INT_MAX / 2) return INT_MAX;\n"
        "    if (x < INT_MIN / 2) return INT_MIN;\n"
        "    return x + x;\n"
        "}\n" +
        "static int t_inc_%d(int x) {\n" % idx +
        "    return x == INT_MAX ? INT_MAX : x + 1;\n"
        "}\n" +
        "static int t_neg_%d(int x) {\n" % idx +
        "    int maximum = INT_MAX;\n"
        "    if (x < 0) {\n"
        "        int shifted = x + maximum;\n"
        "        if (shifted < 0) return maximum;\n"
        "        return maximum - shifted;\n"
        "    }\n"
        "    return (maximum - x) - maximum;\n"
        "}\n" +
        "static int t_clamp3_%d(int x) { return x < 3 ? x : 3; }\n\n" % idx +
        "static int p_even_%d(int x) { return x %% 2 == 0; }\n" % idx +
        "static int p_pos_%d(int x) { return x > 0; }\n\n" % idx +
        "static int r_sum_%d(int acc, int v) { return acc + v; }\n" % idx +
        "static int r_max_%d(int acc, int v) { return v > acc ? v : acc; }\n\n" % idx +
        # Filter stage: copy only elements for which pred() is true; return count.
        "static size_t filter_%d(const int *src, size_t n, predicate_cb_%d pred, int *out) {\n" % (idx, idx) +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (pred(src[i])) { out[w++] = src[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(unsigned selector) {\n" % fn +
        "    static const int data[%d] = { %s };\n" % (n, data_init) +
        "    const transform_cb_%d transforms[4] = {\n" % idx +
        "        t_double_%d, t_inc_%d, t_neg_%d, t_clamp3_%d };\n" % (idx, idx, idx, idx) +
        "    const predicate_cb_%d predicates[2] = { p_even_%d, p_pos_%d };\n" % (idx, idx, idx) +
        "    const reduce_cb_%d reducers[2] = { r_sum_%d, r_max_%d };\n" % (idx, idx, idx) +
        "    const int red_init[2] = { 0, -1000 };\n"
        "    unsigned op = selector %% 4U;\n"
        "    unsigned pred = (selector / 4U) %% 2U;\n"
        "    unsigned red = (selector / 8U) %% 2U;\n"
        "    int kept[%d];\n" % n +
        "    size_t c = filter_%d(data, %du, predicates[pred], kept);\n" % (idx, n) +
        "    const transform_cb_%d tr = transforms[op];\n" % idx +
        "    const reduce_cb_%d rd = reducers[red];\n" % idx +
        "    int acc = red_init[red];\n"
        "    for (size_t i = 0; i < c; ++i) {\n"
        "        acc = rd(acc, tr(kept[i]));\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d extends the callback dispatch with a PREDICATE-callback filter stage. Stage 1 walks the "
        "fixed buffer of %d small ints (each in [0, 8]) and, through a predicate callback `int(*)(int)` "
        "chosen at runtime as predicates[(selector/4) %% 2], compacts the survivors into a second buffer; "
        "stage 2 maps each survivor through a transform callback transforms[selector %% 4] and folds with "
        "a reducer callback reducers[(selector/8) %% 2]. Every callback is invoked through the indirection "
        "operator per ISO C11 6.5.2.2, and per SEI CERT EXP37-C each pointer's declared type exactly "
        "matches the called function. The unsigned selector is reduced modulo the exact table lengths "
        "before any index (per ARR30-C, in bounds for every selector), the survivor count never exceeds "
        "the buffer length, and all values stay tiny, so per SEI CERT INT32-C no signed overflow occurs. "
        "The selected cases produce multiple expected values across the callback combinations, "
        "so the testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(unsigned selector): over a fixed internal array of %d small non-negative "
        "integers, first filter the elements through a predicate callback selected by (selector/4) %% 2, "
        "then map the survivors through a transform callback selected by selector %% 4 and fold them with "
        "a reducer callback selected by (selector/8) %% 2, returning the bounded scalar accumulator." % (fn, n)
    )
    return _pack(fn, selectors, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- struct-of-{tag,callback} op table + a SECOND callback-counted     #
#           quantity folded modularly into the result.                        #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    data = _data(idx)
    n = len(data)
    data_init = ", ".join(str(v) for v in data)
    mod = 100 + (idx % 50)        # 100..149; combine modulo this, bounded result

    selectors = list(_PAIR_SELECTORS)
    exps = [
        _oracle_topic_09(selector, idx, 2, pivot)
        for selector, pivot in selectors
    ]

    code = (
        "#include <limits.h>\n"
        "#include <stddef.h>\n\n"
        "typedef int (*transform_cb_%d)(int);\n" % idx +
        "typedef int (*compare_cb_%d)(int, int);\n\n" % idx +
        "struct Op_%d {\n" % idx +
        "    int tag;\n"
        "    transform_cb_%d apply;\n" % idx +
        "};\n\n"
        "static int t_double_%d(int x) {\n" % idx +
        "    if (x > INT_MAX / 2) return INT_MAX;\n"
        "    if (x < INT_MIN / 2) return INT_MIN;\n"
        "    return x + x;\n"
        "}\n" +
        "static int t_inc_%d(int x) {\n" % idx +
        "    return x == INT_MAX ? INT_MAX : x + 1;\n"
        "}\n" +
        "static int t_neg_%d(int x) {\n" % idx +
        "    int maximum = INT_MAX;\n"
        "    if (x < 0) {\n"
        "        int shifted = x + maximum;\n"
        "        if (shifted < 0) return maximum;\n"
        "        return maximum - shifted;\n"
        "    }\n"
        "    return (maximum - x) - maximum;\n"
        "}\n" +
        "static int t_clamp3_%d(int x) { return x < 3 ? x : 3; }\n\n" % idx +
        "static int c_ge_%d(int x, int pivot) { return x >= pivot; }\n" % idx +
        "static int c_lt_%d(int x, int pivot) { return x < pivot; }\n\n" % idx +
        "int %s(unsigned selector, unsigned pivot_selector) {\n" % fn +
        "    static const int data[%d] = { %s };\n" % (n, data_init) +
        "    const struct Op_%d ops[4] = {\n" % idx +
        "        { 2, t_double_%d }, { 3, t_inc_%d },\n" % (idx, idx) +
        "        { 5, t_neg_%d }, { 7, t_clamp3_%d } };\n" % (idx, idx) +
        "    const compare_cb_%d comparators[2] = { c_ge_%d, c_lt_%d };\n" % (idx, idx, idx) +
        "    unsigned op = selector %% 4U;\n"
        "    unsigned cmp = (selector / 4U) %% 2U;\n"
        "    int pivot = (int)(pivot_selector %% 9U);\n"
        "    const struct Op_%d chosen = ops[op];\n" % idx +
        "    const compare_cb_%d cp = comparators[cmp];\n" % idx +
        "    /* One pass computes tag-weighted transform input and comparator count. */\n"
        "    int tsum = 0;\n"
        "    int cnt = 0;\n"
        "    for (size_t i = 0; i < %du; ++i) {\n" % n +
        "        tsum += chosen.apply(data[i]);\n"
        "        if (cp(data[i], pivot)) { ++cnt; }\n"
        "    }\n"
        "    int a = tsum * chosen.tag;\n"
        "    /* Combine both into one bounded scalar (floored modulo). */\n"
        "    int combined = ((a + cnt * 11) %% %d + %d) %% %d;\n" % (mod, mod, mod) +
        "    return combined;\n"
        "}\n"
    )

    reasoning = (
        "f_%d stores its transforms in a RICHER structure -- a table of struct Op { int tag; "
        "int(*apply)(int); } -- and folds TWO callback-driven quantities into one scalar. The chosen op "
        "(ops[selector %% 4]) supplies both a transform callback, invoked through the indirection operator "
        "per ISO C11 6.5.2.2 to form quantity A (the transformed sum multiplied by its tag), and a "
        "tag. Quantity B counts the elements of the buffer that satisfy a comparator callback "
        "`int(*)(int,int)` (comparators[(selector/4) %% 2]) against a runtime pivot in [0, 8]. Per SEI "
        "CERT EXP37-C every callback pointer's type exactly matches its definition. The buffer holds %d "
        "ints in [0, 8] so quantity A is at most a few hundred and quantity B at most %d; the two are "
        "combined with floored modulo %% %d into [0, %d), so per SEI CERT INT30-C/INT32-C no intermediate "
        "overflows, and all unsigned selectors are reduced modulo the exact table lengths before indexing "
        "(ARR30-C). The selected (selector,pivot) cases produce multiple expected values, so the testbench "
        "discriminates against any constant-return stub." % (idx, n, n, mod, mod)
    )
    instruction = (
        "Implement int %s(unsigned selector, unsigned pivot_selector): over a fixed internal array of %d "
        "small non-negative integers, use a struct table of {tag, transform-callback} indexed by selector "
        "%% 4 to compute a tag-weighted transformed sum and count in the same pass the elements satisfying a "
        "comparator callback (selected by (selector/4) %% 2) against pivot = pivot_selector %% 9, then "
        "combine both quantities with floored modulo into a single bounded scalar." % (fn, n)
    )
    return _pack(fn, selectors, exps, code, reasoning, instruction, two_args=True)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap buffer filled by a generator callback + a linked PIPELINE of #
#           transform-callback stage nodes + a final reducer callback.        #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n = 6
    mod = 9                       # generated values in [0, 8]
    seed_add = idx % 7

    selectors = list(_SELECTORS)
    exps = [_oracle_topic_09(selector, idx, 3) for selector in selectors]

    code = (
        "#include <limits.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "typedef int (*transform_cb_%d)(int);\n" % idx +
        "typedef int (*reduce_cb_%d)(int, int);\n" % idx +
        "typedef int (*generate_cb_%d)(int);\n\n" % idx +
        "struct Stage_%d {\n" % idx +
        "    transform_cb_%d apply;\n" % idx +
        "    struct Stage_%d *next;\n" % idx +
        "};\n\n"
        "static int gen_%d(int i) { return (i * 3 + %d) %% %d; }\n\n" % (idx, seed_add, mod) +
        "static int t_double_%d(int x) {\n" % idx +
        "    if (x > INT_MAX / 2) return INT_MAX;\n"
        "    if (x < INT_MIN / 2) return INT_MIN;\n"
        "    return x + x;\n"
        "}\n" +
        "static int t_inc_%d(int x) {\n" % idx +
        "    return x == INT_MAX ? INT_MAX : x + 1;\n"
        "}\n" +
        "static int t_clamp3_%d(int x) { return x < 3 ? x : 3; }\n" % idx +
        "static int t_id_%d(int x) { return x; }\n\n" % idx +
        "static int r_sum_%d(int acc, int v) { return acc + v; }\n" % idx +
        "static int r_max_%d(int acc, int v) { return v > acc ? v : acc; }\n\n" % idx +
        "int %s(unsigned selector) {\n" % fn +
        "    const transform_cb_%d transforms[4] = {\n" % idx +
        "        t_double_%d, t_inc_%d, t_clamp3_%d, t_id_%d };\n" % (idx, idx, idx, idx) +
        "    const reduce_cb_%d reducers[2] = { r_sum_%d, r_max_%d };\n" % (idx, idx, idx) +
        "    const int red_init[2] = { 0, -1000 };\n"
        "    const generate_cb_%d gen = gen_%d;\n" % (idx, idx) +
        "    unsigned red = selector %% 2U;\n"
        "    unsigned s0 = (selector / 2U) %% 4U;\n"
        "    unsigned s1 = (selector / 8U) %% 4U;\n"
        "    unsigned s2 = (selector / 32U) %% 4U;\n"
        "    /* Build the buffer on the heap via the generator callback. */\n"
        "    int *buf = malloc(%du * sizeof *buf);\n" % n +
        "    if (buf == NULL) return -1;\n"
        "    for (size_t i = 0; i < %du; ++i) {\n" % n +
        "        buf[i] = gen((int)i);\n"
        "    }\n"
        "    /* One allocation holds three linked stages in traversal order. */\n"
        "    struct Stage_%d *pipe = malloc(3u * sizeof *pipe);\n" % idx +
        "    if (pipe == NULL) { free(buf); return -1; }\n"
        "    pipe[0].apply = transforms[s0];\n"
        "    pipe[0].next = &pipe[1];\n"
        "    pipe[1].apply = transforms[s1];\n"
        "    pipe[1].next = &pipe[2];\n"
        "    pipe[2].apply = transforms[s2];\n"
        "    pipe[2].next = NULL;\n"
        "    /* Flow every element through the whole pipeline, then reduce. */\n"
        "    const reduce_cb_%d rd = reducers[red];\n" % idx +
        "    int acc = red_init[red];\n"
        "    for (size_t i = 0; i < %du; ++i) {\n" % n +
        "        int y = buf[i];\n"
        "        for (struct Stage_%d *st = pipe; st != NULL; st = st->next) {\n" % idx +
        "            y = st->apply(y);\n"
        "        }\n"
        "        acc = rd(acc, y);\n"
        "    }\n"
        "    free(pipe);\n"
        "    free(buf);\n"
        "    return acc;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a HEAP buffer and a linked callback PIPELINE. A generator callback `int(*)(int)` "
        "(gen) fills a malloc'd buffer of %d values, each (i*3 + %d) %% %d in [0, 8]. A singly-linked "
        "single allocation of three linked stage nodes is then built, each node carrying a transform callback selected from a table "
        "by a slice of the selector (selector/2, selector/8, selector/32, each %% 4); every buffer element "
        "flows through the entire pipeline in order, each stage invoked through the indirection operator "
        "per ISO C11 6.5.2.2, and a reducer callback reducers[selector %% 2] folds the results. Per SEI "
        "CERT EXP37-C every callback pointer's type exactly matches its definition. Three transform stages "
        "over inputs in [0, 8] (each at most a doubling) keep every intermediate well under a hundred, so "
        "per SEI CERT INT32-C no overflow occurs; selectors are reduced modulo the exact table lengths "
        "before indexing (ARR30-C). Both mallocs (buffer and contiguous stage block) are paired with free on "
        "every path including each OOM branch per SEI CERT MEM31-C, so there is no leak. The selected "
        "pipelines produce multiple expected values, so the testbench discriminates against any "
        "constant-return stub." % (idx, n, seed_add, mod)
    )
    instruction = (
        "Implement int %s(unsigned selector): fill a heap-allocated buffer of %d values via a generator "
        "callback, build a singly-linked pipeline of stage nodes each holding a transform callback chosen "
        "by successive slices of the selector, flow every buffer element through the whole pipeline, fold "
        "the outputs with a reducer callback selected by selector %% 2, and return the bounded scalar "
        "accumulator (freeing every allocation)." % (fn, n)
    )
    return _pack(fn, selectors, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                 #
# --------------------------------------------------------------------------- #
def _pack(fn, selectors, exps, code, reasoning, instruction, two_args=False):
    if two_args:
        asserts = "\n".join(
            "    assert(%s(%dU, %dU) == %d);" % (fn, s, p, e)
            for (s, p), e in zip(selectors, exps)
        )
        proto = "int %s(unsigned selector, unsigned pivot_selector);\n" % fn
    else:
        asserts = "\n".join(
            "    assert(%s(%dU) == %d);" % (fn, s, e)
            for s, e in zip(selectors, exps)
        )
        proto = "int %s(unsigned selector);\n" % fn
    testbench = (
        "#include <assert.h>\n"
        + proto +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": TOPIC,
    }


def _topic_09_inputs(complexity):
    complexity = max(0, min(int(complexity), 3))
    return _PAIR_SELECTORS if complexity == 2 else _SELECTORS


def _oracle_topic_09_input(input_value, idx, complexity):
    if max(0, min(int(complexity), 3)) == 2:
        return _oracle_topic_09(
            input_value[0], idx, complexity, input_value[1],
        )
    return _oracle_topic_09(input_value, idx, complexity)


def gen_topic_09_tests(idx, complexity=0):
    """Spec-derived callback selectors including full-width unsigned bounds."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=input_value,
            expected=_oracle_topic_09_input(input_value, idx, complexity),
            discriminates_because=f"callback-selector:{input_value}",
        )
        for input_value in _topic_09_inputs(complexity)
    ]


family_topic_09.gen_tests = gen_topic_09_tests


def gen_topic_09_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for callback-dispatch outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    sample_inputs = tuple(_topic_09_inputs(complexity))
    positive_quad = family_topic_09(idx, complexity)
    signature = (
        "int f_%d(unsigned selector, unsigned pivot_selector)" % idx
        if max(0, min(int(complexity), 3)) == 2
        else "int f_%d(unsigned selector)" % idx
    )
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature=signature,
            entry_fn="f_%d" % idx,
            oracle=lambda input_value: _oracle_topic_09_input(
                input_value, idx, complexity,
            ),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_09.gen_negatives = gen_topic_09_negatives
