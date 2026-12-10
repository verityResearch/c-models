"""Topic family: Output Prediction & Execution Tracing -- predicting printf
output that involves pointer arithmetic. COMPLEXITY-TIERED into four
structurally distinct skeletons (complexity 0..3, clamped internally).

The unifying exercise: "trace what printf would emit" reduced to a probeable
scalar -- the number of characters printf WOULD write. `snprintf` returns
exactly that would-be length (ISO C11 7.21.6.5p3: "the number of characters
that would have been written had n been sufficiently large"), so the C counts
output by accumulating snprintf return values while traversing data via
genuine POINTER ARITHMETIC (`*(p + i)`, an end pointer `p + n`, pointer
difference). An exact Python oracle re-derives the same character counts.

  Level 0 -- baseline: build a bounded int array from the seed, walk it with a
    moving pointer, render the first element as "%d" and each later one as
    "<sep>%d", and return the total predicted printf char count. One pointer
    walk; a single forward pass.

  Level 1 -- + a FILTER pre-pass: a second helper marks which elements pass a
    predicate (value is odd); only the kept elements are rendered into the
    traced output. Two stages (filter -> trace) and an extra helper absent at
    level 0.

  Level 2 -- a RICHER record + a SECOND computed quantity: parse each value
    into a `struct Cell {int width; int separator_width;}`, then fold TWO
    quantities -- total traced char count plus maximum field width -- without
    formatting each value twice.

  Level 3 -- HEAP linked list + two traversals: malloc one exact node arena,
    nodes, then a first traversal renders each node as a "k=v" pair (counting
    predicted output via snprintf) and a recursive second traversal counts the
    even-valued nodes, folding both into the result. Every node is freed on
    the owning path.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), entry fn f_{idx}(int seed) returning a scalar long,
discriminating (>=3 asserts, >=2 distinct expected values from a Python oracle
that EXACTLY mirrors the C), and F6-overflow-safe -- the seed is mapped through
a floored modulo into a small range [0, mod) with mod < 100 BEFORE any
arithmetic, so even the forced-edge audit's amplifying inputs (46341, INT_MAX,
...) stay bounded; all accumulation is over a small fixed count of <=3-digit
renders, so the long total cannot overflow. Every owned arena is freed.
"""

from functools import lru_cache


_SEPARATORS = (",", "-", "/", "|")


def _params(idx):
    return (4 + idx % 4, 1 + idx % 7, idx % 11, 40 + idx % 30,
            _SEPARATORS[idx % len(_SEPARATORS)])


def _values(seed, idx):
    n, mul, add, mod, _ = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return [(reduced + i * mul + add) % mod for i in range(n)]


def _oracle_topic_50(seed, idx, complexity=0):
    """Mirror all four bounded printf-length computations."""
    complexity = max(0, min(int(complexity), 3))
    _, _, _, _, sep = _params(idx)
    values = _values(seed, idx)
    if complexity == 1:
        values = [value for value in values if value % 2 != 0]
    if complexity < 2:
        return sum(_digits(value) + (len(sep) if i else 0)
                   for i, value in enumerate(values))
    if complexity == 2:
        widths = [_digits(value) for value in values]
        trace = sum(width + (len(sep) if i else 0)
                    for i, width in enumerate(widths))
        return trace * 10 + max(widths)
    values.reverse()
    trace = sum(_digits(i) + 1 + _digits(value)
                for i, value in enumerate(values))
    return trace * 10 + sum(value % 2 == 0 for value in values)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_50(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_50(seed, idx, tier)
                != _oracle_topic_50(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_50(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 50 cannot find eight signed seeds")


def family_topic_50(idx, complexity=0):
    """Return a verified strict-C quadruplet for the printf-trace family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants so
        each body is globally unique and deterministic in idx.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Per-idx parameters. mod < 100 keeps every rendered value to 1 or 2 digits.
    n, mul, add, mod, sep = _params(idx)
    seeds = _seeds_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, sep, seeds)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, sep, seeds)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, sep, seeds)
    return _level3(idx, fn, n, mul, add, mod, sep, seeds)


# --------------------------------------------------------------------------- #
# Shared C snippet: fill a local `int vals[n]` from the seed, mirroring        #
# field_val EXACTLY (floored modulo, then the linear map, all mod `mod`).      #
# Returns a fully-substituted string (NO further %-formatting applied to it).  #
# --------------------------------------------------------------------------- #
def _seed_to_vals(n, mod, mul, add):
    return (
        "    int vals[" + str(n) + "];\n"
        "    int s = ((seed % " + str(mod) + ") + " + str(mod) + ") % " + str(mod) + ";\n"
        "    for (size_t i = 0; i < " + str(n) + "; ++i) {\n"
        "        vals[i] = (s + (int)i * " + str(mul) + " + " + str(add) + ") % " + str(mod) + ";\n"
        "    }\n"
    )


def _digits(v):
    """Decimal digit count printf uses for a non-negative int (mod < 100 -> 1 or 2)."""
    return 1 if v < 10 else 2


# --------------------------------------------------------------------------- #
# Level 0 -- baseline: pointer-walk an array, snprintf-trace, sum char count.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, sep, seeds):
    exps = [_oracle_topic_50(seed, idx, 0) for seed in seeds]
    code = (
        "#include <stdio.h>\n"
        "#include <stddef.h>\n\n"
        "long " + fn + "(int seed) {\n"
        + _seed_to_vals(n, mod, mul, add) +
        "    /* Walk the array with a moving pointer (pointer arithmetic) and\n"
        "       count the characters printf would emit, via snprintf returns. */\n"
        "    const int *p = vals;\n"
        "    const int *const end = p + " + str(n) + ";\n"
        "    char buf[16];\n"
        "    long total = 0;\n"
        "    size_t i = 0;\n"
        "    for (const int *q = p; q < end; ++q, ++i) {\n"
        "        int w;\n"
        "        if (i == 0) {\n"
        "            w = snprintf(buf, sizeof buf, \"%d\", *q);\n"
        "        } else {\n"
        "            w = snprintf(buf, sizeof buf, \"" + sep + "%d\", *(p + i));\n"
        "        }\n"
        "        if (w < 0) return -1;\n"
        "        total += (long)w;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d-element array whose values are mapped into [0, %d) by a floored modulo "
        "of the seed (so per SEI CERT INT30-C/INT32-C no input -- including extreme audit inputs -- "
        "can overflow, and every value renders as 1 or 2 decimal digits), then PREDICTS printf output "
        "by walking the array with a moving pointer (`*(p + i)`, the one-past-the-end pointer `p + n` "
        "which ISO C11 6.5.6p8 allows forming, per SEI CERT ARR30-C never dereferenced) and summing "
        "the snprintf return values. snprintf returns exactly the would-be output length (ISO C11 "
        "7.21.6.5p3), so the accumulated total is the predicted printf char count; with at most "
        "%d 3-char renders the long total cannot overflow. Distinct seeds yield distinct traced "
        "lengths, so the testbench discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build a %d-element int array (element i = "
        "((seed%%%d)+i*%d+%d)%%%d), then walk it with a moving pointer and return the total number of "
        "characters printf would emit when printing the first element as \"%%d\" and each later element "
        "as \"%s%%d\"." % (fn, n, mod, mul, add, mod, sep)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 1 -- + a FILTER pre-pass: only odd-valued elements are traced.         #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, sep, seeds):
    exps = [_oracle_topic_50(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stdio.h>\n"
        "#include <stddef.h>\n\n"
        "/* Filter predicate: keep a value iff it is odd. */\n"
        "static int keep_" + str(idx) + "(int v) {\n"
        "    return v % 2 != 0;\n"
        "}\n\n"
        "long " + fn + "(int seed) {\n"
        + _seed_to_vals(n, mod, mul, add) +
        "    /* Pre-pass: compact the kept (odd) values into a second array. */\n"
        "    int kept[" + str(n) + "];\n"
        "    int *kp = kept;\n"
        "    for (const int *p = vals; p < vals + " + str(n) + "; ++p) {\n"
        "        if (keep_" + str(idx) + "(*p)) { *kp++ = *p; }\n"
        "    }\n"
        "    /* Trace pass: pointer-walk the kept values, summing predicted output. */\n"
        "    const int *const end = kept + (kp - kept);\n"
        "    char buf[16];\n"
        "    long total = 0;\n"
        "    size_t i = 0;\n"
        "    for (const int *q = kept; q < end; ++q, ++i) {\n"
        "        int w;\n"
        "        if (i == 0) {\n"
        "            w = snprintf(buf, sizeof buf, \"%d\", *q);\n"
        "        } else {\n"
        "            w = snprintf(buf, sizeof buf, \"" + sep + "%d\", *(kept + i));\n"
        "        }\n"
        "        if (w < 0) return -1;\n"
        "        total += (long)w;\n"
        "    }\n"
        "    return total;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d-element array bounded in [0, %d) by a floored modulo of the seed (so per "
        "SEI CERT INT30-C/INT32-C nothing -- not even extreme audit inputs -- overflows, and every "
        "value renders as 1 or 2 digits), then runs a TWO-STAGE pipeline. Stage 1 is a filter pre-pass "
        "that compacts the odd values into a second array using a moving write pointer (`*kp++`); the "
        "compacted length is the pointer difference (kp - kept), valid per ISO C11 6.5.6. Stage 2 "
        "PREDICTS printf output over the kept subsequence by walking it with a pointer (`*(kept + i)`, "
        "end pointer `kept + count` per SEI CERT ARR30-C) and summing snprintf returns, each the "
        "would-be output length (ISO C11 7.21.6.5p3). With at most %d 3-char renders the long total "
        "cannot overflow, and distinct seeds yield distinct kept-traces, so the testbench discriminates "
        "against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build a %d-element int array (element i = "
        "((seed%%%d)+i*%d+%d)%%%d), filter it keeping only the odd values, then return the total number "
        "of characters printf would emit printing the first kept value as \"%%d\" and each later kept "
        "value as \"%s%%d\"." % (fn, n, mod, mul, add, mod, sep)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 2 -- struct record + a SECOND computed quantity folded into result.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, sep, seeds):
    exps = [_oracle_topic_50(seed, idx, 2) for seed in seeds]
    code = (
        "#include <stdio.h>\n"
        "#include <stddef.h>\n\n"
        "struct Cell_" + str(idx) + " {\n"
        "    int width;\n"
        "    int separator_width;\n"
        "};\n\n"
        "long " + fn + "(int seed) {\n"
        + _seed_to_vals(n, mod, mul, add) +
        "    /* Build a record array from one snprintf per value. */\n"
        "    struct Cell_" + str(idx) + " cells[" + str(n) + "];\n"
        "    char buf[16];\n"
        "    for (size_t i = 0; i < " + str(n) + "; ++i) {\n"
        "        int v = *(vals + i);\n"
        "        int w = snprintf(buf, sizeof buf, \"%d\", v);\n"
        "        if (w < 0) return -1;\n"
        "        cells[i].width = w;\n"
        "        cells[i].separator_width = (i == 0) ? 0 : " + str(len(sep)) + ";\n"
        "    }\n"
        "    /* Quantity A: total predicted printf output length of the sequence. */\n"
        "    const struct Cell_" + str(idx) + " *const end = cells + " + str(n) + ";\n"
        "    long trace = 0;\n"
        "    for (const struct Cell_" + str(idx) + " *c = cells; c < end; ++c) {\n"
        "        trace += (long)c->width + (long)c->separator_width;\n"
        "    }\n"
        "    /* Quantity B: the maximum field width across the records. */\n"
        "    int max_w = 0;\n"
        "    for (const struct Cell_" + str(idx) + " *c = cells; c < end; ++c) {\n"
        "        if (c->width > max_w) max_w = c->width;\n"
        "    }\n"
        "    /* Fold both predicted quantities into one scalar. */\n"
        "    return trace * 10 + max_w;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d-element array bounded in [0, %d) by a floored modulo of the seed (per SEI "
        "CERT INT30-C/INT32-C overflow-proof against any input including extreme audit inputs; every "
        "value renders as 1 or 2 digits), then parses each value into a `struct Cell {width, separator_width}` "
        "record where width is the digit count printf uses -- obtained once from snprintf's return (ISO C11 "
        "7.21.6.5p3). It computes TWO printf-trace quantities by pointer-walking the records (`c->width` "
        "via the moving pointer `c`, end pointer `cells + n` per SEI CERT ARR30-C): quantity A is the "
        "total predicted output length of the sequence, quantity B is the maximum field width. Both are "
        "folded into the scalar as trace*10 + max_w; trace <= 3*%d and max_w <= 2, so trace*10 stays "
        "far below LONG_MAX and cannot overflow. Distinct seeds yield distinct (trace, max_w) pairs, so "
        "the testbench discriminates against any constant-return stub." % (idx, n, mod, n)
    )
    instruction = (
        "Implement long %s(int seed): build a %d-element int array (element i = "
        "((seed%%%d)+i*%d+%d)%%%d), record each value's printf field and separator widths, then return trace*10 + "
        "max_width where trace is the total characters printf would emit (first as \"%%d\", later as "
        "\"%s%%d\") and max_width is the widest field." % (fn, n, mod, mul, add, mod, sep)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked list + two traversals (one recursive) + free walk.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, sep, seeds):
    exps = [_oracle_topic_50(seed, idx, 3) for seed in seeds]
    sidx = str(idx)
    code = (
        "#include <stdio.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_" + sidx + " {\n"
        "    int value;\n"
        "    struct Node_" + sidx + " *next;\n"
        "};\n\n"
        "/* Traversal 2 (recursive): count nodes whose value is even. */\n"
        "static long count_even_" + sidx + "(const struct Node_" + sidx + " *head) {\n"
        "    if (head == NULL) return 0;\n"
        "    long rest = count_even_" + sidx + "(head->next);\n"
        "    return (head->value % 2 == 0) ? rest + 1 : rest;\n"
        "}\n\n"
        "long " + fn + "(int seed) {\n"
        + _seed_to_vals(n, mod, mul, add) +
        "    struct Node_" + sidx + " *nodes = malloc(" + str(n) + " * sizeof *nodes);\n"
        "    if (nodes == NULL) return -1;\n"
        "    /* Build a singly-linked list in one arena, pushing onto the head. */\n"
        "    struct Node_" + sidx + " *head = NULL;\n"
        "    for (size_t i = 0; i < " + str(n) + "; ++i) {\n"
        "        nodes[i].value = *(vals + i);\n"
        "        nodes[i].next = head;\n"
        "        head = &nodes[i];\n"
        "    }\n"
        "    /* Traversal 1: predict printf output of rendering each node as\n"
        "       \"<index>=<value>\" via snprintf, summing the would-be lengths. */\n"
        "    char buf[32];\n"
        "    long trace = 0;\n"
        "    size_t i = 0;\n"
        "    for (struct Node_" + sidx + " *cur = head; cur != NULL; cur = cur->next, ++i) {\n"
        "        int w = snprintf(buf, sizeof buf, \"%zu=%d\", i, cur->value);\n"
        "        if (w < 0) {\n"
        "            free(nodes);\n"
        "            return -1;\n"
        "        }\n"
        "        trace += (long)w;\n"
        "    }\n"
        "    /* Traversal 2: recursive even-value count. */\n"
        "    long even = count_even_" + sidx + "(head);\n"
        "    free(nodes);\n"
        "    return trace * 10 + even;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a %d-element array bounded in [0, %d) by a floored modulo of the seed (per SEI "
        "CERT INT30-C/INT32-C overflow-proof against any input including extreme audit inputs; values "
        "render as 1 or 2 digits and indices 0..%d as 1 digit), then links one exact node arena, "
        "pushing each value onto the head. Traversal 1 PREDICTS printf output by walking the list and "
        "snprintf-rendering each node as \"<index>=<value>\", summing the would-be lengths (ISO C11 "
        "7.21.6.5p3); traversal 2 is a recursive count of even-valued nodes. The result folds both as "
        "trace*10 + even; trace <= %d*6 and even <= %d, so trace*10 stays far below LONG_MAX. Every "
        "arena is freed on every owning path; OOM returns before ownership -- per SEI CERT MEM31-C. "
        "Distinct seeds yield distinct (trace, even) pairs, "
        "so the testbench discriminates against any constant-return stub." % (idx, n, mod, n - 1, n, n)
    )
    instruction = (
        "Implement long %s(int seed): build a %d-element int array (element i = "
        "((seed%%%d)+i*%d+%d)%%%d), push the values onto a singly-linked list, then return trace*10 + "
        "even, where trace is the total characters printf would emit rendering each node as "
        "\"<index>=<value>\" and even is the count of even-valued nodes." % (fn, n, mod, mul, add, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 50 oracle seeds do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "long %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = ("Output Prediction & Execution Tracing: Predicting printf output "
             "involving pointer arithmetic")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_50_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning printf-length traces."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_50(seed, idx, complexity),
            discriminates_because=f"printf-pointer-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_50.gen_tests = gen_topic_50_tests


def gen_topic_50_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for printf/pointer traces."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_50(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_50(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_50.gen_negatives = gen_topic_50_negatives
