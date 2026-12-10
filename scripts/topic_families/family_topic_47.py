"""Output Prediction & Execution Tracing: predicting sizeof and struct padding,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

Every tier declares a small struct internally whose member layout forces a
predictable amount of internal/tail padding under the selected natural-alignment
ABI. Every generated program compile-time asserts its modeled member sizes,
offsets, and total struct size; incompatible ABIs fail closed instead of being
assigned a false Python oracle. Layout facts are decided at TRANSLATION TIME by
sizeof/offsetof, so no arithmetic runs on untrusted layout data; the
small bounded argument x is folded in modularly only to make each tier's output
input-dependent (discriminating) without any risk of overflow.

  Level 0 -- compact multi-step trace: materialize the struct's per-member byte
    offsets into a small offset array (via offsetof), then in a second loop sum
    those offsets and fold the argument x in modulo a small constant. One static
    helper that fills the array + the entry point; build-an-array-then-reduce.

  Level 1 -- + a filter/threshold pre-pass: in addition to the offset array,
    compute each member's leading PADDING GAP (offset minus the running end of
    the previous member) and, via a second helper, sum only the gaps that exceed
    a small threshold, then fold x in. Adds a record-derived quantity and a
    predicate-filtered reduction absent at level 0.

  Level 2 -- struct-of-records + a second computed quantity: fill an array of
    `struct Member {size_t off; size_t sz; size_t gap;}` describing every member,
    then fold TWO quantities together -- a position-weighted sum of offsets and
    the total padding -- modulo a small constant, with x mixed in. A richer
    record type and two interleaved accumulations.

  Level 3 -- heap linked-list + two passes + explicit free: build a singly-linked
    list from one exact member-descriptor arena, traverse
    once to derive the integer mean offset, then a second (recursive) traversal
    sums the offsets that are <= that mean, folds x in, and an explicit walk frees
    every node. A pointer-linked structure, a node builder, a recursive
    accumulator, and one free.

All tiers are self-complete warning-clean ISO C11, return a scalar long from
f_{idx}(int x), discriminate on x (>=4 asserts, >=2 distinct expected values
from a Python oracle that mirrors the C bit-for-bit), are F6-overflow-safe
(every fold is taken modulo a small constant < 1000 and x is itself reduced to
[0, mod) first, so no intermediate can overflow), and free every owned arena.
"""

from functools import lru_cache


_SHAPES = (
    (("char a;", 1, 1), ("int b;", 4, 4)),
    (("char a;", 1, 1), ("double b;", 8, 8)),
    (("int a;", 4, 4), ("char b;", 1, 1)),
    (("char a;", 1, 1), ("short b;", 2, 2), ("char c;", 1, 1)),
    (("double a;", 8, 8), ("char b;", 1, 1), ("int c;", 4, 4)),
    (("short a;", 2, 2), ("double b;", 8, 8), ("char c;", 1, 1)),
)


def _layout(members):
    """Return modeled offsets, sizes, leading gaps, and total struct size."""
    struct_align = max(alignment for _, _, alignment in members)
    offsets, sizes, gaps = [], [], []
    offset = 0
    previous_end = 0
    for _, size, alignment in members:
        if offset % alignment != 0:
            offset += alignment - offset % alignment
        gaps.append(offset - previous_end)
        offsets.append(offset)
        sizes.append(size)
        offset += size
        previous_end = offset
    if offset % struct_align != 0:
        offset += struct_align - offset % struct_align
    return tuple(offsets), tuple(sizes), tuple(gaps), offset


def _params(idx):
    shape = _SHAPES[idx % len(_SHAPES)]
    offsets, sizes, gaps, total_size = _layout(shape)
    return shape, 97 + idx % 100, offsets, sizes, gaps, total_size


def _oracle_topic_47(x, idx, complexity=0):
    """Mirror all four ABI-bound C computations."""
    complexity = max(0, min(int(complexity), 3))
    shape, mod, offsets, sizes, gaps, total_size = _params(idx)
    xr = ((x % mod) + mod) % mod
    if complexity == 0:
        return (sum(offsets) + xr) % mod
    if complexity == 1:
        return (sum(gap for gap in gaps if gap > 1) + sum(offsets) + xr) % mod
    if complexity == 2:
        weighted = sum((i + 1) * offset for i, offset in enumerate(offsets))
        tail_gap = total_size - (offsets[-1] + sizes[-1])
        return (weighted + sum(gaps) + tail_gap + xr) % mod
    threshold = sum(offsets) // len(shape)
    return (sum(offset for offset in offsets if offset <= threshold) + xr) % mod


@lru_cache(maxsize=None)
def _xs_for_idx(idx):
    """Return exactly eight signed inputs discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -13, -5, -1,
                  0, 1, 5, 13, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_47(x, idx, tier) for x in selected}) < 2
    }
    while unresolved:
        best = max(
            (x for x in candidates if x not in selected),
            key=lambda x: sum(
                _oracle_topic_47(x, idx, tier)
                != _oracle_topic_47(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_47(x, idx, tier) for x in selected}) < 2
        }
    for x in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if x not in selected:
            selected.append(x)
    raise ValueError("topic 47 cannot find eight signed inputs")


def family_topic_47(idx, complexity=0):
    """Return a verified strict-C quadruplet for the sizeof/padding family.

    Args:
      idx: sample index; parameterizes the entry-fn name, the struct shape, and
        the fold constants -> globally-unique body per idx.
      complexity: 0..3 (clamped); selects one of four structurally distinct
        skeletons of increasing complexity.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # --- choose a struct shape deterministically from idx ---------------------
    # Each member is (member_decl, modeled size, modeled alignment). C11 permits
    # ABI variation, so generated _Static_asserts bind every modeled layout fact.
    shape, mod, offsets, sizes, gaps, total_size = _params(idx)

    member_names = [m[0].split()[-1].rstrip(";") for m in shape]
    member_decls = "".join("    " + m[0] + "\n" for m in shape)
    struct_block = (
        "    struct S {\n"
        + member_decls
        + "    };\n"
        + "    /* Bind the Python layout oracle; incompatible ABIs fail closed. */\n"
        + "    _Static_assert(sizeof(struct S) == %d, \"unexpected struct size\");\n" % total_size
        + "".join(
            "    _Static_assert(sizeof(((struct S*)0)->%s) == %d, \"unexpected member size\");\n"
            "    _Static_assert(offsetof(struct S, %s) == %d, \"unexpected member offset\");\n"
            % (member_names[i], sizes[i], member_names[i], offsets[i])
            for i in range(len(shape))
        )
    )
    members_desc = ", ".join(m[0].rstrip(";") for m in shape)
    n = len(shape)

    ctx = {
        "fn": fn, "idx": idx, "mod": mod, "n": n,
        "offsets": offsets, "sizes": sizes, "gaps": gaps,
        "total_size": total_size, "member_names": member_names,
        "struct_block": struct_block, "members_desc": members_desc,
    }

    if complexity == 0:
        return _level0(ctx)
    if complexity == 1:
        return _level1(ctx)
    if complexity == 2:
        return _level2(ctx)
    return _level3(ctx)


# --------------------------------------------------------------------------- #
# Level 0 -- materialize offset array via offsetof, reduce + fold x.          #
# --------------------------------------------------------------------------- #
def _level0(ctx):
    fn, idx, mod, n = ctx["fn"], ctx["idx"], ctx["mod"], ctx["n"]
    offsets, names = ctx["offsets"], ctx["member_names"]

    xs = _xs_for_idx(idx)
    exps = [_oracle_topic_47(x, idx, 0) for x in xs]

    # C fills the offset array with offsetof(struct S, member) at translation time.
    fill_lines = "".join(
        "    off[%d] = offsetof(struct S, %s);\n" % (i, names[i])
        for i in range(n)
    )
    code = (
        "#include <stddef.h>\n\n"
        "/* Sum a small array of byte offsets modulo a fixed constant. */\n"
        "static long reduce_off_%d(const size_t *a, size_t k) {\n" % idx +
        "    long acc = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        acc = (acc + (long)a[i]) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "long %s(int x) {\n" % fn +
        ctx["struct_block"] +
        "    size_t off[%d];\n" % n +
        fill_lines +
        "    long xr = (((long)x %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    long acc = reduce_off_%d(off, %d);\n" % (idx, n) +
        "    return (acc + xr) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d declares a struct [%s] whose member offsets are fixed at translation time by "
        "the selected ABI layout, compile-time bound by _Static_assert over every member size, "
        "offset, and total struct size. It records every member's "
        "offsetof into a size_t array, then reduces that array modulo %d, folding in the argument x "
        "(itself reduced to [0, %d) with the floored form ((x%%m)+m)%%m so the Python oracle matches "
        "C for any sign). Every accumulation is taken modulo %d, so per SEI CERT INT30-C/INT32-C no "
        "intermediate can overflow. Distinct x yield distinct results, so the testbench discriminates "
        "against any constant-return stub." % (idx, ctx["members_desc"], mod, mod, mod)
    )
    instruction = (
        "Implement long %s(int x): declare a struct with members [%s], record each member's byte "
        "offset (offsetof) into an array, sum the offsets modulo %d, and add the reduced argument x. "
        "This is an output-prediction / execution-tracing exercise on struct padding and offsetof." %
        (fn, ctx["members_desc"], mod)
    )
    return _pack(fn, xs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 1 -- + per-member padding-gap derivation + threshold-filtered sum.    #
# --------------------------------------------------------------------------- #
def _level1(ctx):
    fn, idx, mod, n = ctx["fn"], ctx["idx"], ctx["mod"], ctx["n"]
    names, sizes = ctx["member_names"], ctx["sizes"]
    thr = 1  # keep only gaps strictly greater than 1 byte

    xs = _xs_for_idx(idx)
    exps = [_oracle_topic_47(x, idx, 1) for x in xs]

    # Member sizes are compile-time: sizeof(((struct S*)0)->member).
    fill_lines = "".join(
        "    off[%d] = offsetof(struct S, %s);\n"
        "    msz[%d] = sizeof(((struct S*)0)->%s);\n" % (i, names[i], i, names[i])
        for i in range(n)
    )
    code = (
        "#include <stddef.h>\n\n"
        "/* Sum array entries that strictly exceed a threshold, modulo a constant. */\n"
        "static long sum_above_%d(const size_t *a, size_t k, size_t thr) {\n" % idx +
        "    long acc = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        if (a[i] > thr) {\n"
        "            acc = (acc + (long)a[i]) %% %d;\n" % mod +
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "/* Sum an array of offsets modulo a constant. */\n"
        "static long sum_mod_%d(const size_t *a, size_t k) {\n" % idx +
        "    long acc = 0;\n"
        "    for (size_t i = 0; i < k; ++i) {\n"
        "        acc = (acc + (long)a[i]) %% %d;\n" % mod +
        "    }\n"
        "    return acc;\n"
        "}\n\n"
        "long %s(int x) {\n" % fn +
        ctx["struct_block"] +
        "    size_t off[%d];\n" % n +
        "    size_t msz[%d];\n" % n +
        fill_lines +
        "    /* Stage 1: derive each member's leading padding gap. */\n"
        "    size_t gap[%d];\n" % n +
        "    size_t prev_end = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        gap[i] = off[i] - prev_end;\n"
        "        prev_end = off[i] + msz[i];\n"
        "    }\n"
        "    /* Stage 2: threshold-filtered gap sum + a member-offset sum. */\n"
        "    long gsum = sum_above_%d(gap, %d, %d);\n" % (idx, n, thr) +
        "    long span = sum_mod_%d(off, %d);\n" % (idx, n) +
        "    long xr = (((long)x %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (gsum + span + xr) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d declares a struct [%s] and, from offsetof and per-member sizeof (both compile-time "
        "constants bound by compile-time member-size, offset, and struct-size assertions), derives each member's "
        "leading PADDING GAP as offset minus the running end of the previous member. A two-stage "
        "pipeline then sums only the gaps strictly greater than %d (a filtered reduction) and "
        "separately sums the member offsets, folding both with the argument x. x is reduced to "
        "[0, %d) via the floored form ((x%%m)+m)%%m so the Python oracle matches C for any sign, and "
        "every accumulation is taken modulo %d, so per SEI CERT INT30-C/INT32-C no intermediate can "
        "overflow. Distinct x yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, ctx["members_desc"], thr, mod, mod)
    )
    instruction = (
        "Implement long %s(int x): declare a struct with members [%s], compute each member's leading "
        "padding gap from offsetof and sizeof, sum the gaps greater than %d plus the member offsets "
        "modulo %d, and add the reduced argument x." %
        (fn, ctx["members_desc"], thr, mod)
    )
    return _pack(fn, xs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 2 -- struct-of-records {off,sz,gap} + two interleaved accumulations.  #
# --------------------------------------------------------------------------- #
def _level2(ctx):
    fn, idx, mod, n = ctx["fn"], ctx["idx"], ctx["mod"], ctx["n"]
    names, sizes, offs = ctx["member_names"], ctx["sizes"], ctx["offsets"]

    xs = _xs_for_idx(idx)
    exps = [_oracle_topic_47(x, idx, 2) for x in xs]

    fill_lines = "".join(
        "    mem[%d].off = offsetof(struct S, %s);\n"
        "    mem[%d].sz  = sizeof(((struct S*)0)->%s);\n" % (i, names[i], i, names[i])
        for i in range(n)
    )
    code = (
        "#include <stddef.h>\n\n"
        "/* Per-member layout descriptor. */\n"
        "struct Member_%d {\n" % idx +
        "    size_t off;\n"
        "    size_t sz;\n"
        "    size_t gap;\n"
        "};\n\n"
        "long %s(int x) {\n" % fn +
        ctx["struct_block"] +
        "    struct Member_%d mem[%d];\n" % (idx, n) +
        fill_lines +
        "    /* Derive each member's leading padding gap into the record. */\n"
        "    size_t prev_end = 0;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        mem[i].gap = mem[i].off - prev_end;\n"
        "        prev_end = mem[i].off + mem[i].sz;\n"
        "    }\n"
        "    size_t tail_gap = sizeof(struct S) - prev_end;\n"
        "    /* Two interleaved accumulations: position-weighted offsets + padding. */\n"
        "    long weighted = 0;\n"
        "    long padtotal = (long)tail_gap;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        weighted = (weighted + (long)(i + 1) * (long)mem[i].off) %% %d;\n" % mod +
        "        padtotal = (padtotal + (long)mem[i].gap) %% %d;\n" % mod +
        "    }\n"
        "    long xr = (((long)x %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (weighted + padtotal + xr) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d declares a struct [%s] and fills an array of `struct Member` records, each holding a "
        "member's offsetof, sizeof and derived leading padding gap (all fixed at translation time by "
        "the selected ABI and bound by compile-time size/offset assertions). It then runs two interleaved accumulations over "
        "the records -- a POSITION-WEIGHTED offset sum (i+1)*off and the TOTAL padding -- combining "
        "two distinct computed quantities. Each weight (i+1) <= %d and each offset is a small struct "
        "byte offset, so (i+1)*off stays far below LONG_MAX, and every accumulation is reduced modulo "
        "%d; per SEI CERT INT30-C/INT32-C no intermediate can overflow. x is reduced to [0, %d) with "
        "the floored form ((x%%m)+m)%%m so the Python oracle matches C for any sign. Distinct x yield "
        "distinct results, so the testbench discriminates against any constant-return stub." %
        (idx, ctx["members_desc"], n, mod, mod)
    )
    instruction = (
        "Implement long %s(int x): declare a struct with members [%s], fill a record array of "
        "{offset, size, gap} per member, then combine a position-weighted sum of offsets and the "
        "total padding modulo %d and add the reduced argument x." %
        (fn, ctx["members_desc"], mod)
    )
    return _pack(fn, xs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Level 3 -- heap linked-list of member-descriptors + two passes + free walk. #
# --------------------------------------------------------------------------- #
def _level3(ctx):
    fn, idx, mod, n = ctx["fn"], ctx["idx"], ctx["mod"], ctx["n"]
    names, offs = ctx["member_names"], ctx["offsets"]

    xs = _xs_for_idx(idx)
    exps = [_oracle_topic_47(x, idx, 3) for x in xs]

    link_lines = "".join(
        "    nodes[%d].off = offsetof(struct S, %s);\n"
        "    nodes[%d].next = head;\n"
        "    head = &nodes[%d];\n" % (i, names[i], i, i)
        for i in range(n)
    )
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "/* A heap node holding one struct member's byte offset. */\n"
        "struct ONode_%d {\n" % idx +
        "    size_t off;\n"
        "    struct ONode_%d *next;\n" % idx +
        "};\n\n"
        "/* Pass 2 (recursive): sum offsets <= thresh, modulo a constant. */\n"
        "static long sum_le_%d(const struct ONode_%d *head, size_t thresh) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    long rest = sum_le_%d(head->next, thresh);\n" % idx +
        "    if (head->off <= thresh) {\n"
        "        return ((long)head->off + rest) %% %d;\n" % mod +
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "long %s(int x) {\n" % fn +
        ctx["struct_block"] +
        "    size_t count = %d;\n" % n +
        "    struct ONode_%d *nodes = malloc(count * sizeof *nodes);\n" % idx +
        "    if (nodes == NULL) return -1;\n"
        "    struct ONode_%d *head = NULL;\n" % idx +
        "    /* Link one exact node arena in reverse member order. */\n"
        + link_lines +
        "    /* Pass 1: total the offsets to derive the integer mean threshold. */\n"
        "    long total = 0;\n"
        "    for (const struct ONode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        total += (long)p->off;\n"
        "    }\n"
        "    size_t thresh = (size_t)(total / (long)count);\n"
        "    /* Pass 2: recursive sum of offsets <= thresh. */\n"
        "    long acc = sum_le_%d(head, thresh);\n" % idx +
        "    free(nodes);\n"
        "    long xr = (((long)x %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    return (acc + xr) %% %d;\n" % mod +
        "}\n"
    )
    reasoning = (
        "f_%d declares a struct [%s] and links one exact malloc'd arena of nodes, one per "
        "member, each holding that member's offsetof (a translation-time constant bound to the "
        "modeled ABI by compile-time size/offset assertions). It makes two passes: pass 1 totals the offsets to "
        "derive the integer mean threshold, and a recursive pass 2 sums every offset <= that "
        "threshold. Each offset is a small struct byte offset and the count is fixed, so the pass-1 "
        "total is tiny and cannot overflow; the recursive sum is reduced modulo %d at every step per "
        "SEI CERT INT30-C/INT32-C. The arena is freed before return per SEI CERT MEM31-C; allocation "
        "failure returns before ownership exists. x is reduced to [0, %d) with the "
        "floored form ((x%%m)+m)%%m so the Python oracle matches C for any sign. Distinct x yield "
        "distinct results, so the testbench discriminates against any constant-return stub." %
        (idx, ctx["members_desc"], mod, mod)
    )
    instruction = (
        "Implement long %s(int x): declare a struct with members [%s], build a linked list of nodes "
        "holding each member's byte offset in one exact arena, compute the integer mean offset, sum "
        "the offsets at most that mean modulo %d, and add the reduced argument x. Free the arena." %
        (fn, ctx["members_desc"], mod)
    )
    return _pack(fn, xs, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Shared quadruplet assembly.                                                  #
# --------------------------------------------------------------------------- #
def _pack(fn, xs, exps, code, reasoning, instruction):
    if len(xs) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 47 oracle inputs do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, x, e) for x, e in zip(xs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(int x);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    topic = ("Output Prediction & Execution Tracing: Predicting sizeof and "
             "struct padding results")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_47_tests(idx, complexity=0):
    """Spec-derived signed inputs for ABI-bound layout computations."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=x,
            expected=_oracle_topic_47(x, idx, complexity),
            discriminates_because=f"struct-layout-input:{x}",
        )
        for x in _xs_for_idx(idx)
    ]


family_topic_47.gen_tests = gen_topic_47_tests


def gen_topic_47_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for struct-layout computations."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    xs = _xs_for_idx(idx)
    positive_quad = family_topic_47(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int x)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda x: _oracle_topic_47(x, idx, complexity),
            sample_inputs=xs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=xs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_47.gen_negatives = gen_topic_47_negatives
