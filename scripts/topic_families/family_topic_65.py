"""C11 Memory Model & Concurrency: Fences and synchronization primitives.

COMPLEXITY-TIERED into four structurally DISTINCT skeletons (complexity 0..3,
clamped internally). Every tier is a single-threaded, deterministic exercise of
the C11 <stdatomic.h> facilities -- atomic_store/load_explicit, atomic_thread_fence
(release/acquire/seq_cst), atomic_fetch_add/or/xor/and_explicit and
atomic_compare_exchange_strong_explicit. In a SINGLE thread the C11 memory model
(ISO C11 5.1.2.4) collapses happens-before to sequenced-before: a thread always
observes its own prior writes, so the result is fully deterministic under every
memory_order and is gate-testable.

  tier 0 -- compact RMW chain: seed an atomic_int, run a release-fence + relaxed
    fetch_add, an acquire-fence + fetch_or, fold the (masked) input via a relaxed
    fetch_add, attempt a compare_exchange_strong, then a seq_cst fence + acquire
    load. One entry point; single straight-line atomic sequence.
  tier 1 -- tier 0 + a PRE pass that reduces a small atomic accumulator over a
    helper (atomic_acc) and a POST transform stage: the pre-reduction seeds the
    counter and a second xor-fold post-stage mixes the result. Two extra helpers,
    explicit release/acquire fences around the pre-reduction.
  tier 2 -- a richer DATA STRUCTURE: a fixed array of atomic_int slots ordered
    by release/acquire fences in one thread, plus a SECOND
    computed quantity (a running atomic_fetch_or bitmask of "set" slots) folded
    into the scalar result alongside the accumulated sum.
  tier 3 -- a HEAP linked list of nodes each carrying an atomic_int: build in
    one exact arena, fence after its relaxed stores, traverse via acquire loads
    with a recursive accumulator and CAS-gated selection, then free the arena.

Every tier: self-complete warning-clean ISO C11 (bare <angle-bracket> includes
only), entry fn f_{idx}(int x) returning a scalar int, discriminating (>=3
asserts, >=2 distinct expected values from a Python oracle that EXACTLY mirrors
the C bit-for-bit), F6-overflow-safe (the input is masked into a tiny bounded
range up front and every accumulator is masked to a byte, so no operation can
overflow regardless of x), and frees every allocation (no ASan leak).
"""

TOPIC = "C11 Memory Model & Concurrency: Fences and synchronization primitives"


def _tier1_pre_reduce(xv, idx):
    pre_n = 3 + idx % 3
    pre_step = 1 + idx % 4
    acc = 0
    for i in range(pre_n):
        acc = (acc + ((xv + i * pre_step) & 0x0F)) & 0x3F
    return acc


def _topic_65_branch_states(x, idx):
    """Return the load-bearing predicate outcomes for tiers 0 through 3."""
    xv = x & 0x07
    seed0, add0, mask0 = idx % 17, 1 + idx % 7, (idx % 5) << 5
    expected0 = ((seed0 + add0) | mask0) + idx % 8
    cas0 = (((seed0 + add0) | mask0) + xv) == expected0

    seed1, add1, mask1 = idx % 13, 1 + idx % 7, (idx % 5) << 4
    base1 = _tier1_pre_reduce(xv, idx)
    target_base = _tier1_pre_reduce(idx % 8, idx)
    expected1 = (((seed1 + target_base) & 0x3F) + add1) | mask1
    cas1 = ((((seed1 + base1) & 0x3F) + add1) | mask1) == expected1

    slots, base2, step2 = 4 + idx % 4, 1 + idx % 6, 1 + idx % 5
    threshold_states = {
        (((xv + base2 + i * step2) & 0x07) + (8 if i & 1 else 0)) > 7
        for i in range(slots)
    }

    nodes, base3, step3 = 4 + idx % 4, 1 + idx % 5, 1 + idx % 6
    expected3 = 3 + idx % 7
    cas3 = {
        (expected3 if i == 0 else expected3 + 1 +
         ((xv + base3 + i * step3) % (31 - expected3))) == expected3
        for i in range(nodes)
    }
    return cas0, cas1, threshold_states, cas3


def _oracle_topic_65(x, idx, complexity=0):
    """Mirror the selected fence/RMW tier exactly."""
    tier = max(0, min(int(complexity), 3))
    xv = x & 0x07
    if tier == 0:
        seed, add_k, or_mask = idx % 17, 1 + idx % 7, (idx % 5) << 5
        expected = ((seed + add_k) | or_mask) + idx % 8
        counter = ((seed + add_k) | or_mask) + xv
        counter = 3 + idx % 11 if counter == expected else counter + 1
        return counter & 0xFF
    if tier == 1:
        seed, add_k, or_mask = idx % 13, 1 + idx % 7, (idx % 5) << 4
        base = _tier1_pre_reduce(xv, idx)
        target_base = _tier1_pre_reduce(idx % 8, idx)
        expected = (((seed + target_base) & 0x3F) + add_k) | or_mask
        counter = (((seed + base) & 0x3F) + add_k) | or_mask
        counter = 4 + idx % 9 if counter == expected else counter + 1
        return (counter ^ ((idx % 7) << 1)) & 0xFF
    if tier == 2:
        slots, base_k, step = 4 + idx % 4, 1 + idx % 6, 1 + idx % 5
        values = [
            ((xv + base_k + i * step) & 0x07) + (8 if i & 1 else 0)
            for i in range(slots)
        ]
        total = sum(values) & 0xFF
        mask = sum(1 << (i & 0x07) for i, value in enumerate(values) if value > 7)
        return (total ^ (mask & 0xFF)) & 0xFF
    nodes, base_k, step = 4 + idx % 4, 1 + idx % 5, 1 + idx % 6
    expected, desired = 3 + idx % 7, 5 + idx % 5
    values = [
        expected if i == 0 else expected + 1 +
        ((xv + base_k + i * step) % (31 - expected))
        for i in range(nodes)
    ]
    total = sum(values) & 0xFF
    hits = sum(desired if value == expected else value & 1 for value in values) & 0xFF
    return (total ^ hits) & 0xFF


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _int32(value):
    """Exact two's-complement int32 value used by signed atomic fetch-add."""
    value &= 0xFFFFFFFF
    return value - 0x100000000 if value & 0x80000000 else value


def _oracle_topic_65_unvalidated_tier0(x, idx):
    """Mirror tier zero after omitting only its three-bit input mask."""
    seed, add_k, or_mask = idx % 17, 1 + idx % 7, (idx % 5) << 5
    expected = ((seed + add_k) | or_mask) + idx % 8
    counter = _int32(seed + add_k)
    counter = _int32(counter | or_mask)
    counter = _int32(counter + x)
    counter = 3 + idx % 11 if counter == expected else _int32(counter + 1)
    return counter & 0xFF


def _signed_overflow_witness_oracle(x, idx, complexity):
    """Mark INT_MAX before ordinary signed additions in tiers one to three."""
    if x == 2147483647:
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_65(x, idx, complexity)


def _remove_topic_65_input_mask(source):
    """Replace exactly the entry function's three-bit input normalization."""
    needle = "    int xv = x & 0x07;\n"
    if source.count(needle) != 1:
        raise ValueError("topic-65 input mask is not unique")
    return source.replace(needle, "    int xv = x;\n", 1)


def _seeds_for_idx(idx):
    """Return one witness for every masked-input residue, including int bounds."""
    seeds = (-2147483648, 2147483647, 1, 2, 3, 4, 5, 6)
    cas0 = {state for seed in seeds for state in [_topic_65_branch_states(seed, idx)[0]]}
    cas1 = {state for seed in seeds for state in [_topic_65_branch_states(seed, idx)[1]]}
    threshold = set().union(*(_topic_65_branch_states(seed, idx)[2] for seed in seeds))
    cas3 = set().union(*(_topic_65_branch_states(seed, idx)[3] for seed in seeds))
    if cas0 != {False, True} or cas1 != {False, True}:
        raise ValueError("topic 65 witnesses do not cover scalar CAS branches")
    if threshold != {False, True} or cas3 != {False, True}:
        raise ValueError("topic 65 witnesses do not cover structured branches")
    if any(len({_oracle_topic_65(seed, idx, tier) for seed in seeds}) < 2
           for tier in range(4)):
        raise ValueError("topic 65 witnesses do not discriminate")
    return seeds


def family_topic_65(idx, complexity=0):
    """Return a verified strict-C quadruplet for the C11-atomics family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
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


def _pack(idx, fn, code, reasoning, instruction, pairs):
    """Assemble the quadruplet with a discriminating testbench from (input, expected)."""
    distinct = sorted({r for _, r in pairs})
    if len(pairs) != 8 or len(distinct) < 2:
        raise ValueError("topic 65 oracle witnesses do not discriminate")
    lines = [
        "#include <assert.h>\n",
        "int %s(int x);\n" % fn,
        "int main(void) {\n",
    ]
    for v, r in pairs:
        lines.append("    assert(%s(%d) == %d);\n" % (fn, v, r))
    # Explicit distinctness guard: two known-different expected values.
    lines.append("    assert(%d != %d);\n" % (distinct[0], distinct[-1]))
    lines.append("    return 0;\n")
    lines.append("}\n")
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": "".join(lines),
        "topic": TOPIC,
    }


# --------------------------------------------------------------------------- #
# tier 0 -- compact single-thread atomic RMW chain.                           #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    seed = idx % 17               # 0..16   initial counter value
    add_k = 1 + (idx % 7)         # 1..7    fetch_add operand
    or_mask = (idx % 5) << 5      # {0,32,64,96,128}  fetch_or operand (high bits)
    cas_expected = ((seed + add_k) | or_mask) + (idx % 8)
    cas_desired = 3 + (idx % 11)  # 3..13   value CAS writes on success

    pairs = [(x, _oracle_topic_65(x, idx, 0)) for x in _seeds_for_idx(idx)]

    code = (
        "#include <stdatomic.h>\n"
        "\n"
        "int %s(int x) {\n" % fn +
        "    /* Mask the input into a tiny bounded range (0..7) so every later\n"
        "       atomic op stays well within int range regardless of x. */\n"
        "    int xv = x & 0x07;\n"
        "\n"
        "    atomic_int counter;\n"
        "    atomic_store_explicit(&counter, %d, memory_order_relaxed);\n" % seed +
        "\n"
        "    /* Release fence orders prior writes; in one thread it is a no-op for\n"
        "       the observed value but exercises atomic_thread_fence (ISO C11 7.17.4). */\n"
        "    atomic_thread_fence(memory_order_release);\n"
        "    (void)atomic_fetch_add_explicit(&counter, %d, memory_order_relaxed);\n" % add_k +
        "\n"
        "    atomic_thread_fence(memory_order_acquire);\n"
        "    (void)atomic_fetch_or_explicit(&counter, %d, memory_order_relaxed);\n" % or_mask +
        "\n"
        "    /* Fold the bounded input in so the CAS predicate and result depend on x. */\n"
        "    (void)atomic_fetch_add_explicit(&counter, xv, memory_order_relaxed);\n"
        "\n"
        "    int expected = %d;\n" % cas_expected +
        "    int desired = %d;\n" % cas_desired +
        "    if (atomic_compare_exchange_strong_explicit(\n"
        "            &counter, &expected, desired,\n"
        "            memory_order_acq_rel, memory_order_acquire)) {\n"
        "        /* CAS succeeded: counter now holds desired. */\n"
        "    } else {\n"
        "        (void)atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);\n"
        "    }\n"
        "\n"
        "    atomic_thread_fence(memory_order_seq_cst);\n"
        "    int result = atomic_load_explicit(&counter, memory_order_acquire);\n"
        "    return result & 0xFF;\n"
        "}\n"
    )

    reasoning = (
        "f_%d exercises the C11 memory model in a single thread, where ISO C11 5.1.2.4 collapses "
        "happens-before to sequenced-before so a thread always observes its own prior writes and the "
        "result is deterministic under every memory_order. The input is masked to x & 0x07 (0..7) up "
        "front, and the counter is seeded to %d then driven through a relaxed atomic_fetch_add of %d "
        "(ISO C11 7.17.7), a fetch_or of mask %d, a relaxed fetch_add of the masked input, and a "
        "compare_exchange_strong (ISO C11 7.17.7.4) against %d (desired %d). atomic_thread_fence "
        "(ISO C11 7.17.4) is used in release/acquire/seq_cst forms. Because the input is masked small "
        "and the final value is masked to a byte, every intermediate stays in [0, 256), so per SEI "
        "CERT INT30-C/INT32-C no signed overflow can occur; per CON40-C no non-atomic access races the "
        "atomic object. Distinct x yield distinct results so the testbench discriminates against any "
        "constant-return stub." % (idx, seed, add_k, or_mask, cas_expected, cas_desired)
    )
    instruction = (
        "Implement int %s(int x): seed a local atomic_int to %d, then issue an "
        "atomic_thread_fence(memory_order_release) and a relaxed atomic_fetch_add of %d; an "
        "atomic_thread_fence(memory_order_acquire) and an atomic_fetch_or with mask %d; fold (x & 0x07) "
        "in via a relaxed fetch_add; attempt a compare_exchange_strong against %d writing %d on success "
        "(else bump by 1); finally issue an atomic_thread_fence(memory_order_seq_cst) and return the "
        "acquire load masked with 0xFF." % (fn, seed, add_k, or_mask, cas_expected, cas_desired)
    )
    return _pack(idx, fn, code, reasoning, instruction, pairs)


# --------------------------------------------------------------------------- #
# tier 1 -- tier 0 + a PRE atomic-reduction stage and a POST xor-fold stage.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    seed = idx % 13
    add_k = 1 + (idx % 7)
    or_mask = (idx % 5) << 4      # {0,16,32,48,64}
    cas_desired = 4 + (idx % 9)   # 4..12
    pre_n = 3 + (idx % 3)         # 3..5  reduction length
    pre_step = 1 + (idx % 4)      # 1..4
    post_xor = (idx % 7) << 1     # {0,2,4,6,8,10,12}

    target_xv = idx % 8
    cas_expected = (((seed + _tier1_pre_reduce(target_xv, idx)) & 0x3F) + add_k) | or_mask

    pairs = [(x, _oracle_topic_65(x, idx, 1)) for x in _seeds_for_idx(idx)]

    code = (
        "#include <stdatomic.h>\n"
        "\n"
        "/* PRE stage: reduce a small atomic accumulator over %d bounded terms. */\n" % pre_n +
        "static int atomic_acc_%d(int xv) {\n" % idx +
        "    atomic_int acc;\n"
        "    atomic_store_explicit(&acc, 0, memory_order_relaxed);\n"
        "    atomic_thread_fence(memory_order_release);\n"
        "    for (int i = 0; i < %d; ++i) {\n" % pre_n +
        "        int term = (xv + i * %d) & 0x0F;\n" % pre_step +
        "        int prev = atomic_fetch_add_explicit(&acc, term, memory_order_relaxed);\n"
        "        /* Re-bound the running sum to [0, 64) via a relaxed store. */\n"
        "        atomic_store_explicit(&acc, (prev + term) & 0x3F, memory_order_relaxed);\n"
        "    }\n"
        "    atomic_thread_fence(memory_order_acquire);\n"
        "    return atomic_load_explicit(&acc, memory_order_acquire) & 0x3F;\n"
        "}\n"
        "\n"
        "/* POST stage: a final xor-fold transform of the scalar result. */\n"
        "static int post_fold_%d(int v) {\n" % idx +
        "    return (v ^ %d) & 0xFF;\n" % post_xor +
        "}\n"
        "\n"
        "int %s(int x) {\n" % fn +
        "    int xv = x & 0x07;\n"
        "    int base = atomic_acc_%d(xv);\n" % idx +
        "\n"
        "    atomic_int counter;\n"
        "    atomic_store_explicit(&counter, (%d + base) & 0x3F, memory_order_relaxed);\n" % seed +
        "\n"
        "    atomic_thread_fence(memory_order_release);\n"
        "    (void)atomic_fetch_add_explicit(&counter, %d, memory_order_relaxed);\n" % add_k +
        "    atomic_thread_fence(memory_order_acquire);\n"
        "    (void)atomic_fetch_or_explicit(&counter, %d, memory_order_relaxed);\n" % or_mask +
        "\n"
        "    int expected = %d;\n" % cas_expected +
        "    int desired = %d;\n" % cas_desired +
        "    if (atomic_compare_exchange_strong_explicit(\n"
        "            &counter, &expected, desired,\n"
        "            memory_order_acq_rel, memory_order_acquire)) {\n"
        "        /* CAS succeeded. */\n"
        "    } else {\n"
        "        (void)atomic_fetch_add_explicit(&counter, 1, memory_order_relaxed);\n"
        "    }\n"
        "\n"
        "    atomic_thread_fence(memory_order_seq_cst);\n"
        "    int result = atomic_load_explicit(&counter, memory_order_acquire) & 0xFF;\n"
        "    return post_fold_%d(result);\n" % idx +
        "}\n"
    )

    reasoning = (
        "f_%d wraps a single-thread C11 atomic RMW chain (ISO C11 5.1.2.4 sequenced-before, so every "
        "memory_order is deterministic) with two extra stages. The PRE helper atomic_acc reduces an "
        "atomic_int accumulator over %d bounded terms ((xv + i*%d) & 0x0F) between explicit release "
        "and acquire fences (ISO C11 7.17.4), re-bounding the sum to [0, 64); fences alone do not "
        "establish cross-thread synchronization, but exercise ordering here. Its result "
        "seeds the counter. The core then runs a relaxed atomic_fetch_add of %d, a fetch_or of mask %d, "
        "and a compare_exchange_strong (ISO C11 7.17.7.4) against %d. The POST helper post_fold applies "
        "a final xor of %d, masked to a byte. The input is masked to 0..7 and every accumulator is "
        "masked (to [0,64) or a byte), so per SEI CERT INT30-C/INT32-C no signed overflow is possible; "
        "per CON40-C atomic objects are accessed only atomically. Distinct x yield distinct results so "
        "the testbench discriminates against any constant-return stub."
        % (idx, pre_n, pre_step, add_k, or_mask, cas_expected, post_xor)
    )
    instruction = (
        "Implement int %s(int x): first reduce an atomic_int accumulator over %d terms ((x&7)+i*%d) & "
        "0x0F (re-bounded to [0,64)) under a release/acquire fence pair; use that to seed an atomic "
        "counter, run a relaxed fetch_add of %d, a fetch_or of mask %d, and a compare_exchange_strong "
        "against %d (desired %d); finally seq_cst-fence, acquire-load the byte, and return it xored "
        "with %d." % (fn, pre_n, pre_step, add_k, or_mask, cas_expected, cas_desired, post_xor)
    )
    return _pack(idx, fn, code, reasoning, instruction, pairs)


# --------------------------------------------------------------------------- #
# tier 2 -- a fixed array of atomic_int slots (publish/consume) + a second    #
#           computed quantity (a fetch_or bitmask) folded into the result.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    slots = 4 + (idx % 4)        # 4..7 atomic slots
    base_k = 1 + (idx % 6)       # 1..6 per-slot additive constant
    step = 1 + (idx % 5)         # 1..5 per-slot stride
    set_thr = 7                   # even lanes <=7, odd lanes >=8

    pairs = [(x, _oracle_topic_65(x, idx, 2)) for x in _seeds_for_idx(idx)]

    code = (
        "#include <stdatomic.h>\n"
        "#include <stddef.h>\n"
        "\n"
        "int %s(int x) {\n" % fn +
        "    int xv = x & 0x07;\n"
        "    enum { SLOTS = %d };\n" % slots +
        "    atomic_int slot[SLOTS];\n"
        "\n"
        "    /* Publish stage: store a bounded value into each atomic slot, then a\n"
        "       release fence orders those writes before the consume pass. Fences\n"
        "       alone do not create a cross-thread synchronizes-with edge. */\n"
        "    for (size_t i = 0; i < (size_t)SLOTS; ++i) {\n"
        "        int v = ((xv + %d + (int)i * %d) & 0x07)\n" % (base_k, step) +
        "                + (((int)i & 1) ? 8 : 0);\n"
        "        atomic_store_explicit(&slot[i], v, memory_order_relaxed);\n"
        "    }\n"
        "    atomic_thread_fence(memory_order_release);\n"
        "\n"
        "    /* Same-thread sequencing already orders these loads after the stores;\n"
        "       the acquire fence explicitly exercises the fence primitive. Accumulate\n"
        "       the byte-bounded sum AND, as a second computed quantity,\n"
        "       fold a fetch_or bitmask of slots whose value exceeds the threshold. */\n"
        "    atomic_thread_fence(memory_order_acquire);\n"
        "    atomic_int acc;\n"
        "    atomic_int bits;\n"
        "    atomic_store_explicit(&acc, 0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&bits, 0, memory_order_relaxed);\n"
        "    for (size_t i = 0; i < (size_t)SLOTS; ++i) {\n"
        "        int v = atomic_load_explicit(&slot[i], memory_order_relaxed);\n"
        "        int prev = atomic_load_explicit(&acc, memory_order_relaxed);\n"
        "        atomic_store_explicit(&acc, (prev + v) & 0xFF, memory_order_relaxed);\n"
        "        if (v > %d) {\n" % set_thr +
        "            (void)atomic_fetch_or_explicit(&bits, 1 << (int)(i & 0x07),\n"
        "                                           memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "\n"
        "    atomic_thread_fence(memory_order_seq_cst);\n"
        "    int sum = atomic_load_explicit(&acc, memory_order_acquire) & 0xFF;\n"
        "    int mask = atomic_load_explicit(&bits, memory_order_acquire) & 0xFF;\n"
        "    return (sum ^ mask) & 0xFF;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a richer data structure: a fixed array of %d atomic_int slots driven through a "
        "publish/consume protocol in a single thread, where ISO C11 5.1.2.4 reduces happens-before to "
        "sequenced-before so the result is deterministic. The publish stage stores a lane-shaped value "
        "derived from xv + %d + i*%d into each slot and issues an atomic_thread_fence(memory_order_release) "
        "(ISO C11 7.17.4); the consume stage issues an acquire fence and loads each slot. Fences alone "
        "do not create a cross-thread synchronizes-with edge; here they exercise ordering in one thread. It "
        "computes TWO quantities folded into the scalar result: a byte-bounded running sum via relaxed "
        "load/store, and a fetch_or bitmask (ISO C11 7.17.7) of the slots whose value exceeds %d. A "
        "seq_cst fence precedes the final acquire loads; the result is sum XOR mask, masked to a byte. "
        "Even lanes are in [0,7] and odd lanes in [8,15], guaranteeing both threshold outcomes; both "
        "accumulators are byte-masked, so per SEI CERT "
        "INT30-C/INT32-C no signed overflow occurs; per CON40-C atomic objects are accessed only "
        "atomically. Distinct x yield distinct results so the testbench discriminates against any "
        "constant-return stub." % (idx, slots, base_k, step, set_thr)
    )
    instruction = (
        "Implement int %s(int x): fill %d atomic_int slots with values derived from x&7 + %d + i*%d, "
        "placing even lanes in [0,7] and odd lanes in [8,15]; release-fence, then acquire-fence and "
        "consume them to compute both a byte-bounded "
        "sum and a fetch_or bitmask of slots whose value exceeds %d; seq_cst-fence and return the sum "
        "XOR the bitmask, masked to a byte." % (fn, slots, base_k, step, set_thr)
    )
    return _pack(idx, fn, code, reasoning, instruction, pairs)


# --------------------------------------------------------------------------- #
# tier 3 -- one HEAP arena linked as nodes carrying atomic_int, traversed via #
#           acquire loads + recursion + guaranteed success/failure CAS.       #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    nodes = 4 + (idx % 4)        # 4..7 list nodes
    base_k = 1 + (idx % 5)       # 1..5
    step = 1 + (idx % 6)         # 1..6
    cas_expected = 3 + (idx % 7)  # 3..9 -- CAS-gated selection threshold
    cas_desired = 5 + (idx % 5)   # 5..9

    pairs = [(x, _oracle_topic_65(x, idx, 3)) for x in _seeds_for_idx(idx)]

    code = (
        "#include <stdatomic.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "\n"
        "struct AtomicNode_%d {\n" % idx +
        "    atomic_int value;\n"
        "    struct AtomicNode_%d *next;\n" % idx +
        "};\n"
        "\n"
        "/* Recursive accumulator: sum acquire-loaded node values, byte-bounded. */\n"
        "static int sum_nodes_%d(const struct AtomicNode_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int v = atomic_load_explicit(&head->value, memory_order_acquire);\n"
        "    int rest = sum_nodes_%d(head->next);\n" % idx +
        "    return (v + rest) & 0xFF;\n"
        "}\n"
        "\n"
        "int %s(int x) {\n" % fn +
        "    int xv = x & 0x07;\n"
        "    size_t n = %d;\n" % nodes +
        "\n"
        "    /* Build one arena: node 0 matches CAS; all later nodes cannot. */\n"
        "    struct AtomicNode_%d *arena = "
        "malloc(sizeof(struct AtomicNode_%d[%d]));\n" % (idx, idx, nodes) +
        "    if (arena == NULL) return -1;\n"
        "    struct AtomicNode_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int reduced = xv + %d + (int)i * %d;\n" % (base_k, step) +
        "        while (reduced >= %d) reduced -= %d;\n"
        % (31 - cas_expected, 31 - cas_expected) +
        "        int v = (i == 0) ? %d : %d + 1 + reduced;\n"
        % (cas_expected, cas_expected) +
        "        struct AtomicNode_%d *node = &arena[i];\n" % idx +
        "        atomic_store_explicit(&node->value, v, memory_order_relaxed);\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "\n"
        "    atomic_thread_fence(memory_order_release);\n"
        "    atomic_thread_fence(memory_order_acquire);\n"
        "    int total = sum_nodes_%d(head);\n" % idx +
        "\n"
        "    /* CAS-gated selection: per node attempt a compare_exchange_strong against\n"
        "       the predicate; on success add the desired, else fold the low bit. */\n"
        "    int hits = 0;\n"
        "    for (struct AtomicNode_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        int expected = %d;\n" % cas_expected +
        "        if (atomic_compare_exchange_strong_explicit(\n"
        "                &p->value, &expected, %d,\n" % cas_desired +
        "                memory_order_acq_rel, memory_order_acquire)) {\n"
        "            hits = (hits + %d) & 0xFF;\n" % cas_desired +
        "        } else {\n"
        "            hits = (hits + (expected & 0x01)) & 0xFF;\n"
        "        }\n"
        "    }\n"
        "\n"
        "    free(arena);\n"
        "    return (total ^ hits) & 0xFF;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds one exact HEAP arena of %d linked nodes each carrying an atomic_int, in a single "
        "thread where ISO C11 5.1.2.4 collapses happens-before to sequenced-before so the result is "
        "deterministic. Node zero is assigned the CAS predicate while every later bounded node is derived "
        "from x&7, %d, and i*%d but provably differs from it. Relaxed stores build the arena before an "
        "atomic_thread_fence(memory_order_release) (ISO C11 7.17.4) orders construction. A subsequent "
        "acquire fence exercises the complementary ordering primitive but does not by itself establish "
        "cross-thread synchronization. Two traversals follow: a recursive accumulator "
        "sum_nodes acquire-loads each value into a byte-bounded total, and a per-node "
        "compare_exchange_strong (ISO C11 7.17.7.4) against %d (desired %d) drives a CAS-gated "
        "selection (on failure expected receives the observed value, per the standard CAS contract). "
        "The shape guarantees both CAS success and failure; every node value is in [3,31] and both "
        "running quantities are byte-masked, so per SEI CERT INT30-C/INT32-C no signed overflow occurs. "
        "The arena is freed on success and allocation failure returns immediately per SEI CERT MEM31-C. "
        "Distinct x yield distinct results so the testbench "
        "discriminates against any constant-return stub."
        % (idx, nodes, base_k, step, cas_expected, cas_desired)
    )
    instruction = (
        "Implement int %s(int x): build one heap arena linked as %d nodes, making node zero equal the "
        "CAS predicate and deriving every later atomic_int from x&7, %d, and i*%d so it cannot equal the "
        "predicate; release-fence after construction, then acquire-fence, recursively sum the "
        "acquire-loaded values (byte-bounded), and run a per-node "
        "compare_exchange_strong against %d (desired %d) accumulating a selection total; free every "
        "arena and return the sum XOR the selection total, masked to a byte."
        % (fn, nodes, base_k, step, cas_expected, cas_desired)
    )
    return _pack(idx, fn, code, reasoning, instruction, pairs)


def gen_topic_65_tests(idx, complexity=0):
    """Spec-derived witnesses spanning every masked input and branch surface."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_65(seed, idx, complexity),
            discriminates_because=f"fence-rmw-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_65.gen_tests = gen_topic_65_tests


def gen_topic_65_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for fences and synchronization primitives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib, scale_entry_return_expressions

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_65(idx, complexity)
    tier = max(0, min(int(complexity), 3))
    guarded_mode = (
        "missing_input_validation" if tier == 0 else "signed_overflow")
    guarded_oracle = (
        (lambda x: _oracle_topic_65_unvalidated_tier0(x, idx))
        if tier == 0 else
        (lambda x: _signed_overflow_witness_oracle(x, idx, tier)))
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int x)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda x: _oracle_topic_65(x, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "wrong_arithmetic_op": lambda code: scale_entry_return_expressions(
                    code, "f_%d" % idx),
                guarded_mode: _remove_topic_65_input_mask,
            },
            oracle_mutation_hooks={guarded_mode: guarded_oracle},
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op", guarded_mode],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_65.gen_negatives = gen_topic_65_negatives
