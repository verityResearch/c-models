"""Family: ISR (interrupt service routine) dispatch core, complexity-tiered.

Topic: Low-Level Kernel/Embedded Logic: Writing interrupt service routines (ISR)
in strict C.

Four structurally DISTINCT skeletons (not just different constants), selected by
`complexity` (0..3, clamped). Each models the deterministic, side-effect-free core
of an ISR: read interrupt status/mask registers, arbitrate by priority (lowest
vector index = highest priority, ARM NVIC-style), and reduce to a scalar.

  complexity 0 -- baseline: derive a 16-bit status word and a 16-bit mask word
                  from the seed, AND them, then in a single forward pass over the
                  16 vectors accumulate a bounded "service tally" (vector index +
                  per-vector handler cost) for every pending+enabled IRQ. One
                  helper + the entry point.

  complexity 1 -- + a pre-processing FILTER stage: a second helper first clears a
                  set of "spurious" / level-vs-edge vectors out of the status word
                  before the same dispatch pass runs. Two stages (sanitize -> serve).

  complexity 2 -- richer data structure + a second computed quantity: build an
                  array of `struct Vector` descriptors {vector, priority, latency},
                  populate it from the masked status, then fold BOTH a priority-
                  weighted tally AND the worst-case (max) latency into one result.

  complexity 3 -- heap / linked-list variant: push every pending+enabled IRQ onto
                  a malloc'd singly-linked pending queue, drain it once to derive a
                  budget threshold, then recursively serve only the nodes whose
                  cost is within budget; every node is freed on every path.

Every level: self-complete warning-clean ISO C11 (bare <angle-bracket> includes,
own helpers), entry fn f_{idx}(int seed) returning a scalar int, discriminating
(>=3 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C), and F6-overflow-safe: the seed is mapped to a 16-bit register via
a modular map and every per-vector cost is bounded in [0, mod) with mod < 1000, so
no intermediate can overflow regardless of the probed input. Every malloc is freed
(no ASan leak).
"""

from functools import lru_cache


def family_topic_67(idx, complexity=0):
    """Return a verified strict-C ISR-dispatch quadruplet for the given idx/tier.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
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


_TOPIC = (
    "Low-Level Kernel/Embedded Logic: Writing interrupt service routines (ISR) "
    "in strict C"
)


# --- shared oracle building blocks (mirror the C bit-for-bit) ---------------

def _regs(seed, idx):
    """Derive (status, mask) 16-bit registers from the seed, exactly as the C does.

    Floored modulo keeps the Python oracle equal to C's truncated `%` for any seed
    sign; for the family's non-negative probed seeds it is identical to `& 0xFFFF`.
    """
    s = ((seed % 65536) + 65536) % 65536
    status = (s ^ (0x9E37 + idx)) & 0xFFFF
    mask = ((s * 3 + 0x1234 + idx) % 65536) & 0xFFFF
    return status, mask


def _cost(vector, mod):
    """Per-vector bounded handler cost in [0, mod), mirrored on both sides."""
    return (vector * 7 + 3) % mod


def _topic_67_observation(seed, idx):
    """Return all tier outputs and load-bearing branch states for one seed."""
    mod = 100 + (idx % 50)
    lat_mod = 50 + (idx % 30)
    spurious = (0x5 + idx) & 0xFFFF
    status, mask = _regs(seed, idx)
    active = status & mask

    pending_states = {bool(active & (1 << v)) for v in range(16)}
    out0 = sum(v + _cost(v, mod) for v in range(16)
               if active & (1 << v))

    sanitized_active = (status & (~spurious & 0xFFFF)) & mask
    sanitize_changed = bool(active & spurious)
    out1 = sum(v + _cost(v, mod) for v in range(16)
               if sanitized_active & (1 << v))

    weighted = 0
    worst = 0
    max_states = set()
    queued = []
    for v in range(16):
        if active & (1 << v):
            latency = (v * v + 5) % lat_mod
            max_states.add(latency > worst)
            worst = max(worst, latency)
            weighted += (16 - v) + (_cost(v, mod) % 8)
            queued.insert(0, (v, _cost(v, mod)))
    out2 = weighted + worst

    budget = (sum(cost for _v, cost in queued) // len(queued)
              if queued else 0)
    budget_states = {cost <= budget for _v, cost in queued}
    out3 = sum(v + cost for v, cost in queued if cost <= budget)
    return (
        (out0, out1, out2, out3),
        (pending_states, {sanitize_changed}, max_states, budget_states),
    )


def _oracle_topic_67(seed, idx, complexity=0):
    """Mirror the selected ISR tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_67_observation(seed, idx)[0][tier]


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark signed extremes whose raw register-mask multiply overflows."""
    if seed in (-2147483648, 2147483647):
        return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_67(seed, idx, complexity)


def _remove_topic_67_register_normalization(source):
    """Derive the mask from the raw signed seed before 16-bit narrowing."""
    normalized = "    uint16_t s = (uint16_t)(seed & 0xFFFF);\n"
    multiply = "(s * 3u + 0x1234u +"
    if source.count(normalized) != 1 or source.count(multiply) != 1:
        raise ValueError("topic-67 register derivation is not unique")
    return source.replace(
        normalized, "    int s = seed;\n", 1,
    ).replace(multiply, "(s * 3 + 0x1234u +", 1)


def _topic_67_branch_states(seed, idx):
    """Return pending, sanitize, maximum, and budget predicate outcomes."""
    return _topic_67_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight int witnesses covering every load-bearing branch."""
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    candidates = (-2147483648, 2147483647, *range(65536))
    for seed in candidates:
        outputs, branches = _topic_67_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
        if (all(states == {False, True} for states in branch_sets)
                and all(len(outputs_for_tier) >= 2
                        for outputs_for_tier in output_sets)):
            break
    else:
        raise ValueError("topic 67 could not construct complete witnesses")

    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    if len(chosen) != 8:
        raise ValueError("topic 67 requires exactly eight witnesses")
    return tuple(chosen)


# === complexity 0 : baseline dispatch tally =================================

def _level0(idx, fn):
    mod = 100 + (idx % 50)        # 100..149

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_67(seed, idx, 0) for seed in seeds]

    code = (
        "#include <stdint.h>\n\n"
        "/* Bounded per-vector handler cost in [0, %d). */\n" % mod +
        "static int handler_cost_%d(int vector) {\n" % idx +
        "    unsigned bounded = (unsigned)vector & 15U;\n"
        "    return (int)((bounded * 7U + 3U) %% %dU);\n" % mod +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    uint16_t s = (uint16_t)(seed & 0xFFFF);\n"
        "    uint16_t status = (uint16_t)(s ^ (uint16_t)(0x9E37 + %d));\n" % idx +
        "    uint16_t mask = (uint16_t)((s * 3u + 0x1234u + %du) & 0xFFFFu);\n" % idx +
        "    uint16_t active = (uint16_t)(status & mask);\n"
        "    int tally = 0;\n"
        "    for (int v = 0; v < 16; ++v) {\n"
        "        if (active & (uint16_t)(1u << v)) {\n"
        "            tally += v + handler_cost_%d(v);\n" % idx +
        "        }\n"
        "    }\n"
        "    return tally;\n"
        "}\n"
    )

    reasoning = (
        "f_%d models the deterministic dispatch core of an ISR. It derives a 16-bit "
        "interrupt status register and a 16-bit interrupt mask register from the seed (each masked "
        "to 0xFFFF, so both are bounded in [0, 65536) per ISO C11 6.5.7 well-defined unsigned shifts "
        "of a 1u operand by 0..15), ANDs them to obtain the pending-and-enabled set, then in one "
        "forward pass over the 16 vectors accumulates a service tally: for each pending+enabled IRQ "
        "it adds the vector index plus a bounded handler cost in [0, %d). At most 16 terms each below "
        "%d are summed, so the tally is far below INT_MAX and no signed overflow can occur (SEI CERT "
        "INT30-C/INT32-C); the modular cost map keeps every intermediate bounded regardless of the "
        "seed. The convention is ARM NVIC-style fixed priority by position (lowest vector = highest "
        "priority). Distinct seeds yield distinct active sets and thus distinct tallies, so the "
        "testbench discriminates against any constant-return stub." % (idx, mod, mod)
    )
    instruction = (
        "Write a strict ISO C11 function int %s(int seed) implementing an ISR dispatch core: derive a "
        "16-bit interrupt status register and a 16-bit mask register from the seed, AND them, then sum "
        "(vector index + a bounded handler cost) over every pending-and-enabled interrupt vector "
        "(0..15) and return the total." % fn
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# === complexity 1 : sanitize (filter spurious) THEN dispatch ================

def _level1(idx, fn):
    mod = 100 + (idx % 50)            # 100..149
    spurious = (0x5 + idx) & 0xFFFF   # vectors to clear before dispatch

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_67(seed, idx, 1) for seed in seeds]

    code = (
        "#include <stdint.h>\n\n"
        "/* Bounded per-vector handler cost in [0, %d). */\n" % mod +
        "static int handler_cost_%d(int vector) {\n" % idx +
        "    unsigned bounded = (unsigned)vector & 15U;\n"
        "    return (int)((bounded * 7U + 3U) %% %dU);\n" % mod +
        "}\n\n"
        "/* Stage 1: clear spurious / level-vs-edge vectors out of the status word. */\n"
        "static uint16_t sanitize_status_%d(uint16_t status) {\n" % idx +
        "    uint16_t spurious = (uint16_t)(0x%04Xu);\n" % spurious +
        "    return (uint16_t)(status & (uint16_t)~spurious);\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    uint16_t s = (uint16_t)(seed & 0xFFFF);\n"
        "    uint16_t status = (uint16_t)(s ^ (uint16_t)(0x9E37 + %d));\n" % idx +
        "    uint16_t mask = (uint16_t)((s * 3u + 0x1234u + %du) & 0xFFFFu);\n" % idx +
        "    status = sanitize_status_%d(status);\n" % idx +
        "    uint16_t active = (uint16_t)(status & mask);\n"
        "    int tally = 0;\n"
        "    for (int v = 0; v < 16; ++v) {\n"
        "        if (active & (uint16_t)(1u << v)) {\n"
        "            tally += v + handler_cost_%d(v);\n" % idx +
        "        }\n"
        "    }\n"
        "    return tally;\n"
        "}\n"
    )

    reasoning = (
        "f_%d adds a pre-processing sanitize stage in front of the ISR dispatch core. It "
        "derives a 16-bit status register and a 16-bit mask register from the seed (both masked to "
        "0xFFFF, bounded in [0, 65536); shifts of a 1u operand by 0..15 are well-defined per ISO C11 "
        "6.5.7). Stage 1 -- sanitize_status -- clears a fixed set of spurious / level-vs-edge vectors "
        "(0x%04X) out of the status word with a bitwise-AND of the complement before any handler runs, "
        "a standard ISR de-glitch step. Stage 2 ANDs the sanitized status with the mask and, in one "
        "forward pass, sums (vector index + a bounded handler cost in [0, %d)) over the pending+enabled "
        "vectors. At most 16 terms each below %d are summed so the tally is far below INT_MAX and no "
        "signed overflow can occur (SEI CERT INT30-C/INT32-C). Distinct seeds yield distinct sanitized "
        "active sets and thus distinct tallies, so the testbench discriminates against any constant-"
        "return stub." % (idx, spurious, mod, mod)
    )
    instruction = (
        "Write a strict ISO C11 function int %s(int seed) implementing a two-stage ISR core: derive a "
        "16-bit status and a 16-bit mask register from the seed, FIRST clear a fixed set of spurious "
        "vectors out of the status word, THEN AND it with the mask and return the sum of (vector index "
        "+ a bounded handler cost) over every pending-and-enabled vector." % fn
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# === complexity 2 : descriptor array + dual fold (tally + worst latency) =====

def _level2(idx, fn):
    mod = 100 + (idx % 50)            # 100..149
    lat_mod = 50 + (idx % 30)         # 50..79

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_67(seed, idx, 2) for seed in seeds]

    code = (
        "#include <stdint.h>\n\n"
        "struct Vector_%d {\n" % idx +
        "    int vector;\n"
        "    int priority;\n"
        "    int latency;\n"
        "};\n\n"
        "/* Bounded per-vector handler cost in [0, %d). */\n" % mod +
        "static int handler_cost_%d(int vector) {\n" % idx +
        "    unsigned bounded = (unsigned)vector & 15U;\n"
        "    return (int)((bounded * 7U + 3U) %% %dU);\n" % mod +
        "}\n\n"
        "/* Bounded per-vector service latency in [0, %d). */\n" % lat_mod +
        "static int latency_%d(int vector) {\n" % idx +
        "    unsigned bounded = (unsigned)vector & 15U;\n"
        "    return (int)((bounded * bounded + 5U) %% %dU);\n" % lat_mod +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    uint16_t s = (uint16_t)(seed & 0xFFFF);\n"
        "    uint16_t status = (uint16_t)(s ^ (uint16_t)(0x9E37 + %d));\n" % idx +
        "    uint16_t mask = (uint16_t)((s * 3u + 0x1234u + %du) & 0xFFFFu);\n" % idx +
        "    uint16_t active = (uint16_t)(status & mask);\n"
        "    int latencies[16];\n"
        "    int cost_mod8[16];\n"
        "    for (int vector = 0; vector < 16; ++vector) {\n"
        "        latencies[vector] = latency_%d(vector);\n" % idx +
        "        cost_mod8[vector] = handler_cost_%d(vector) & 7;\n" % idx +
        "    }\n"
        "    struct Vector_%d descs[16];\n" % idx +
        "    int n = 0;\n"
        "    for (int v = 0; v < 16; ++v) {\n"
        "        if (active & (uint16_t)(1u << v)) {\n"
        "            descs[n].vector = v;\n"
        "            descs[n].priority = 15 - v;\n"
        "            descs[n].latency = latencies[v];\n"
        "            ++n;\n"
        "        }\n"
        "    }\n"
        "    int weighted = 0;\n"
        "    int worst = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        weighted += (descs[i].priority + 1) + cost_mod8[descs[i].vector];\n"
        "        if (descs[i].latency > worst) {\n"
        "            worst = descs[i].latency;\n"
        "        }\n"
        "    }\n"
        "    return weighted + worst;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a richer descriptor structure and folds two quantities. It derives a "
        "16-bit status and a 16-bit mask register from the seed (masked to 0xFFFF; 1u shifts by 0..15 "
        "well-defined per ISO C11 6.5.7), ANDs them, and for each pending+enabled vector fills a "
        "`struct Vector` record {vector, priority = 15 - vector, latency in [0, %d)} into a fixed "
        "16-slot array (at most 16 vectors can be set, so the array never overflows -- SEI CERT "
        "ARR30-C). It then folds the array twice in one pass: a priority-weighted tally ((priority+1) "
        "plus a bounded handler cost reduced mod 8, each term < 24) and the worst-case (maximum) "
        "service latency, returning their sum. At most 16 small terms are summed and every component is "
        "bounded by a modular map, so the result is far below INT_MAX and no signed overflow can occur "
        "(SEI CERT INT30-C/INT32-C). Distinct seeds yield distinct descriptor sets and thus distinct "
        "results, so the testbench discriminates against any constant-return stub." % (idx, lat_mod)
    )
    instruction = (
        "Write a strict ISO C11 function int %s(int seed) implementing an ISR core that builds a "
        "descriptor array {vector, priority, latency} for every pending-and-enabled interrupt, then "
        "returns the sum of a priority-weighted service tally and the worst-case service latency." % fn
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# === complexity 3 : malloc'd pending queue + budget + recursive serve =======

def _level3(idx, fn):
    mod = 100 + (idx % 50)            # 100..149

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_67(seed, idx, 3) for seed in seeds]

    code = (
        "#include <stdint.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Irq_%d {\n" % idx +
        "    int vector;\n"
        "    int cost;\n"
        "    struct Irq_%d *next;\n" % idx +
        "};\n\n"
        "/* Bounded per-vector handler cost in [0, %d). */\n" % mod +
        "static int handler_cost_%d(int vector) {\n" % idx +
        "    unsigned bounded = (unsigned)vector & 15U;\n"
        "    return (int)((bounded * 7U + 3U) %% %dU);\n" % mod +
        "}\n\n"
        "/* Traversal 1: integer budget = mean cost (0 for an empty queue). */\n"
        "static int budget_%d(const struct Irq_%d *head) {\n" % (idx, idx) +
        "    unsigned sum = 0U;\n"
        "    unsigned count = 0U;\n"
        "    for (const struct Irq_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        sum += (unsigned)p->cost;\n"
        "        ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0;\n"
        "    return (int)(sum / count);\n"
        "}\n\n"
        "/* Traversal 2 (recursive): serve nodes whose cost is within budget. */\n"
        "static int serve_%d(const struct Irq_%d *head, int budget) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = serve_%d(head->next, budget);\n" % idx +
        "    if (head->cost <= budget) return head->vector + head->cost + rest;\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    uint16_t s = (uint16_t)(seed & 0xFFFF);\n"
        "    uint16_t status = (uint16_t)(s ^ (uint16_t)(0x9E37 + %d));\n" % idx +
        "    uint16_t mask = (uint16_t)((s * 3u + 0x1234u + %du) & 0xFFFFu);\n" % idx +
        "    uint16_t active = (uint16_t)(status & mask);\n"
        "    int costs[16];\n"
        "    for (int vector = 0; vector < 16; ++vector) {\n"
        "        costs[vector] = handler_cost_%d(vector);\n" % idx +
        "    }\n"
        "    size_t count = 0U;\n"
        "    for (int v = 0; v < 16; ++v) {\n"
        "        if (active & (uint16_t)(1u << v)) ++count;\n"
        "    }\n"
        "    if (count == 0U) return 0;\n"
        "    struct Irq_%d *arena = malloc(sizeof(struct Irq_%d[16]));\n" % (idx, idx) +
        "    if (arena == NULL) return -1;\n"
        "    struct Irq_%d *head = NULL;\n" % idx +
        "    size_t used = 0U;\n"
        "    for (int v = 0; v < 16; ++v) {\n"
        "        if (active & (uint16_t)(1u << v)) {\n"
        "            struct Irq_%d *node = &arena[used++];\n" % idx +
        "            node->vector = v;\n"
        "            node->cost = costs[v];\n"
        "            node->next = head;\n"
        "            head = node;\n"
        "        }\n"
        "    }\n"
        "    int budget = budget_%d(head);\n" % idx +
        "    int served = serve_%d(head, budget);\n" % idx +
        "    free(arena);\n"
        "    return served;\n"
        "}\n"
    )

    reasoning = (
        "f_%d models a heap-backed ISR pending queue. It derives a 16-bit status and a 16-bit "
        "mask register from the seed (masked to 0xFFFF; 1u shifts by 0..15 well-defined per ISO C11 "
        "6.5.7), ANDs them, counts the pending IRQs, and allocates one bounded 16-node `struct Irq` arena before "
        "linking {vector, cost in [0, %d)} records into a pending queue. Traversal 1 totals the costs to "
        "derive an integer budget threshold (the mean cost); because at most 16 costs each below %d are "
        "summed, the total is far below INT_MAX and no signed overflow can occur (SEI CERT "
        "INT30-C/INT32-C). A recursive traversal 2 then serves only the nodes whose cost is within "
        "budget, accumulating (vector + cost). The one arena is freed on success and allocation failure "
        "returns before ownership, per SEI CERT MEM31-C, so there is no leak. Distinct seeds yield "
        "distinct pending queues and budgets and thus distinct served totals, so the testbench "
        "discriminates against any constant-return stub." % (idx, mod, mod)
    )
    instruction = (
        "Write a strict ISO C11 function int %s(int seed) implementing an ISR core that pushes every "
        "pending-and-enabled interrupt into one bounded 16-node heap arena linked as a queue, computes a budget equal to "
        "the mean handler cost, then returns the sum of (vector + cost) over the queued interrupts "
        "whose cost is within budget. Free every node." % fn
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    asserts = "\n".join(
        "    assert(%s(%s) == %d);" % (
            fn, "(-2147483647 - 1)" if s == -2147483648 else str(s), e,
        ) for s, e in zip(seeds, exps)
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
        "topic": topic,
    }


def gen_topic_67_tests(idx, complexity=0):
    """Spec-derived int-boundary witnesses spanning every ISR branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_67(seed, idx, complexity),
            discriminates_because=f"isr-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_67.gen_tests = gen_topic_67_tests


def gen_topic_67_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for the ISR dispatch family."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_67(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_67(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": _remove_topic_67_register_normalization,
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_67.gen_negatives = gen_topic_67_negatives
