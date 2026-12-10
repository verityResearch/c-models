"""Bounded priority-queue max-heap audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence


_TOPIC = "Data Structures: bounded priority-queue heap audit"
_OPS = (
    "push", "sift", "rank", "merge", "gate", "fold",
    "span", "mask", "pivot", "clip", "trace", "window",
)


def family_topic_95(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded max-heap audit."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, item_count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_95(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, item_count, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build and "
        "audit a %d-item bounded max-priority heap, apply helpers %s, repair "
        "the heap after each priority update, and return its modular checksum."
        % (fn, mod, item_count, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed overflow, builds a fixed "
        "%d-item max-heap, bounds each selected slot before access, and repairs "
        "the heap bottom-up after every priority change. State, priorities, and "
        "checksum stay below %d after bounded reduction; child root+root+1 stays "
        "within the fixed heap walk. ISO C11 6.5.2.1/6.8.5 define subscripting "
        "and loops, and CERT INT30-C/INT32-C bounds the arithmetic. The return "
        "uses the repaired root, invariant result, state, and selected values."
        % (fn, item_count, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (61 + idx % 29, 5 + (idx // 5) % 5)


def _norm(value, mod):
    return value % mod


def _sift_down(heap, root):
    size = len(heap)
    while True:
        child = root * 2 + 1
        if child >= size:
            return
        if child + 1 < size and heap[child + 1] > heap[child]:
            child += 1
        if heap[root] >= heap[child]:
            return
        heap[root], heap[child] = heap[child], heap[root]
        root = child


def _heapify(heap):
    for root in range(len(heap) // 2, 0, -1):
        _sift_down(heap, root - 1)


def _is_max_heap(heap):
    return all(heap[(child - 1) // 2] >= heap[child] for child in range(1, len(heap)))


def _oracle(seed, mod, item_count, seq):
    base = _norm(seed, mod)
    heap = [(base + i * 6 + (i % 4) * 5) % mod for i in range(item_count)]
    _heapify(heap)
    state = (base + heap[0] + item_count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        slot = (state + pos * 2 + heap[0]) % item_count
        value = heap[slot]
        root = heap[0]
        state = _apply_op(name, state, value, root, pos, mod)
        heap[slot] = (value + state + pos) % mod
        _heapify(heap)
        valid = int(_is_max_heap(heap))
        checksum = (checksum + state + value + heap[0] + slot + valid) % mod
    return (checksum + state + heap[0] + heap[state % item_count]) % mod


def _oracle_topic_95(seed, idx, complexity=0):
    """Canonical max-heap oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, item_count = _level_params(idx)
    return _oracle(seed, mod, item_count, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Every protected call reaches the final unnormalized priority slot."""
    return dict(_MISSING_BOUNDS_EXPECTATION)


def _remove_topic_95_final_slot_bound(source, idx, complexity):
    """Heap-back storage, then remove only the final slot normalization."""
    complexity = max(0, min(int(complexity), 3))
    private_idx = idx % 1_000_000_000
    pos = 3 + complexity
    bounded = (
        f"    while (slot_{pos} >= PQ_COUNT_{private_idx}) "
        f"slot_{pos} -= PQ_COUNT_{private_idx};\n"
    )
    declaration = f"    unsigned heap[PQ_COUNT_{private_idx}];\n"
    final_return = "    return (int)final_raw;\n"
    assert source.count(bounded) == 1
    assert source.count(declaration) == 1
    assert source.count(final_return) == 1
    mutated = source.replace(
        "#include <stddef.h>\n",
        "#include <stddef.h>\n#include <stdlib.h>\n",
        1,
    ).replace(
        declaration,
        f"    unsigned *heap = malloc(PQ_COUNT_{private_idx} * sizeof *heap);\n"
        "    if (heap == NULL) return -1;\n",
        1,
    ).replace(bounded, "", 1)
    return mutated.replace(
        final_return,
        "    int result = (int)final_raw;\n"
        "    free(heap);\n"
        "    return result;\n",
        1,
    )


def _topic_95_branch_states(seed, idx, complexity):
    """Return reachable heap selection, repair, and helper branch states."""
    complexity = max(0, min(int(complexity), 3))
    mod, item_count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = _norm(seed, mod)
    heap = [(base + i * 6 + (i % 4) * 5) % mod for i in range(item_count)]
    before = tuple(heap)
    _heapify(heap)
    states = {"initial_reordered" if tuple(heap) != before else "initial_ordered"}
    state = (base + heap[0] + item_count) % mod
    for pos, name in enumerate(seq):
        raw_slot = state + pos * 2 + heap[0]
        states.add("slot_wrap" if raw_slot >= item_count else "slot_direct")
        slot = raw_slot % item_count
        value = heap[slot]
        root = heap[0]
        states.add("select_root" if slot == 0 else "select_nonroot")
        if name == "sift":
            states.add("sift_lt" if value < root else "sift_ge")
        elif name == "gate":
            states.add("gate_%d" % ((state + value + root + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "clip":
            threshold = mod // 2 + pos % 3
            states.add("clip_high" if value >= threshold else "clip_low")
        prior_state = state
        state = _apply_op(name, state, value, root, pos, mod)
        states.add("state_drop" if state < prior_state else "state_nondrop")
        replacement = (value + state + pos) % mod
        states.add("priority_up" if replacement > value else
                   "priority_down" if replacement < value else "priority_same")
        heap[slot] = replacement
        unrepaired = tuple(heap)
        _heapify(heap)
        states.add("repair_moved" if tuple(heap) != unrepaired else "repair_stable")
        states.add("root_changed" if heap[0] != root else "root_stable")
        states.add("heap_valid" if _is_max_heap(heap) else "heap_invalid")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Select eight signed witnesses covering all exact residue-domain states."""
    mod, _item_count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    candidate_states = {
        seed: tuple(_topic_95_branch_states(seed, idx, level) for level in range(4))
        for seed in candidates
    }
    candidate_outputs = {
        seed: tuple(_oracle_topic_95(seed, idx, level) for level in range(4))
        for seed in candidates
    }
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(candidate_states[seed][level])
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(candidate_states[seed][level])
            outputs[level].add(candidate_outputs[seed][level])
    while len(selected) < 8 and (
        covered != reachable or any(len(values) < 2 for values in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(candidate_states[seed][level] - covered[level])
                + int(len(outputs[level]) < 2 and
                      candidate_outputs[seed][level] not in outputs[level])
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(candidate_states[best][level])
            outputs[level].add(candidate_outputs[best][level])
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(values) >= 2 for values in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, item_count, seq):
    # Registry candidates encode ``family_index * 1_000_000_000 + local_index``.
    # Keep that identity in the public entry point while using the local
    # coordinate for private names, which are not part of the callable ABI.
    idx %= 1_000_000_000
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    operation_ids = {name: pos + 1 for pos, name in enumerate(_OPS)}
    operation_cases = ""
    for name in used:
        operation_cases += f"    case {operation_ids[name]}U: {{\n"
        if name == "push":
            operation_cases += (
                "        unsigned next = state[0] + value + root + pos + 3U;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "sift":
            operation_cases += (
                "        unsigned next = state[0] + pos;\n"
                "        if (value < root) {\n"
                "            next += root;\n"
                "            next += 5U;\n"
                "            next -= value;\n"
                "        } else {\n"
                "            next += value;\n"
                "            next += 7U;\n"
                "            next -= root;\n"
                "        }\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "rank":
            operation_cases += (
                "        unsigned next = state[0] + state[0] + state[0];\n"
                "        next += value;\n"
                "        next += root;\n"
                "        next += pos;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "merge":
            operation_cases += (
                "        unsigned next = state[0] + value + value;\n"
                "        next += root;\n"
                "        next += pos;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "gate":
            operation_cases += (
                "        unsigned branch = state[0] + value + root + pos;\n"
                "        while (branch >= 4U) branch -= 4U;\n"
                "        unsigned next;\n"
                "        switch (branch) {\n"
                "        case 0U: next = value + pos + 11U; break;\n"
                "        case 1U: next = state[0] + root + 13U; break;\n"
                "        case 2U: next = state[0] + value + 17U; break;\n"
                "        default: next = state[0] + value + root + 19U; break;\n"
                "        }\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "fold":
            operation_cases += (
                "        unsigned compact = value + root + pos;\n"
                "        unsigned next = state[0] + compact + compact + compact + 3U;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "span":
            operation_cases += (
                "        unsigned compact = value + root + pos;\n"
                "        unsigned next = state[0] + compact + compact + 2U;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "mask":
            operation_cases += (
                "        unsigned next = (state[0] ^ value) + root + pos;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "pivot":
            operation_cases += (
                "        unsigned bucket = state[0] + value + pos;\n"
                "        while (bucket >= 5U) bucket -= 5U;\n"
                "        unsigned next;\n"
                "        switch (bucket) {\n"
                "        case 0U: next = root + 23U; break;\n"
                "        case 1U: next = state[0] + value + 29U; break;\n"
                "        case 2U: next = state[0] + root + 31U; break;\n"
                "        case 3U: next = value + root + 37U; break;\n"
                "        default: next = state[0] + value + root + 41U; break;\n"
                "        }\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 3U) lane -= 3U;\n"
                f"        unsigned threshold = {mod // 2}U + lane;\n"
                "        unsigned next = state[0] + root;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + PQ_UMOD_{idx};\n"
                "            next -= threshold;\n"
                "        } else {\n"
                "            next += threshold;\n"
                "            next -= value;\n"
                "        }\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "trace":
            operation_cases += (
                "        unsigned vr = value;\n"
                "        while (vr >= 7U) vr -= 7U;\n"
                "        unsigned ar = root;\n"
                "        while (ar >= 5U) ar -= 5U;\n"
                "        unsigned next = state[0] + vr + vr + vr;\n"
                "        next += ar + ar + ar + ar;\n"
                "        next += pos;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state[0] + value + root + pos;\n"
                f"        tail = pq_reduce_{idx}(tail);\n"
                "        unsigned next = state[0] + value + root + root + tail;\n"
                f"        state[0] = pq_reduce_{idx}(next);\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"
    calls = []
    for pos, name in enumerate(seq):
        calls.append(
            f"    unsigned slot_{pos} = state[0];\n"
            f"    slot_{pos} += {pos * 2}U;\n"
            f"    slot_{pos} += heap[0];\n"
            f"    while (slot_{pos} >= PQ_COUNT_{idx}) "
            f"slot_{pos} -= PQ_COUNT_{idx};\n"
            f"    pq_step_{idx}(heap, state, checksum, slot_{pos}, {pos}U, "
            f"{operation_ids[name]}U);\n"
        )
    step_helper = (
        f"static void pq_step_{idx}(unsigned heap[PQ_COUNT_{idx}], "
        "unsigned state[1], unsigned checksum[1], unsigned slot, "
        "unsigned pos, unsigned op) {\n"
        "    unsigned value = heap[slot];\n"
        "    unsigned root = heap[0];\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        + "    unsigned next_value = value + state[0] + pos;\n"
        + f"    heap[slot] = pq_reduce_{idx}(next_value);\n"
        + f"    pq_heapify_{idx}(heap);\n"
        + f"    unsigned valid = pq_is_heap_{idx}(heap);\n"
        + "    unsigned next_checksum = checksum[0] + state[0] + value;\n"
        + "    next_checksum += heap[0] + slot + valid;\n"
        + f"    checksum[0] = pq_reduce_{idx}(next_checksum);\n"
        + "}\n\n"
    )
    return (
        "#include <stddef.h>\n\n"
        f"#define PQ_UMOD_{idx} {mod}U\n"
        f"#define PQ_COUNT_{idx} {item_count}U\n\n"
        f"static unsigned pq_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= PQ_UMOD_{idx}) value -= PQ_UMOD_{idx};\n"
        "    return value;\n"
        "}\n\n"
        f"static unsigned pq_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    unsigned weight = 1U;\n"
        "    while (value != 0U) {\n"
        "        if ((value & 1U) != 0U) {\n"
        "            rem += weight;\n"
        f"            if (rem >= PQ_UMOD_{idx}) rem -= PQ_UMOD_{idx};\n"
        "        }\n"
        "        value >>= 1U;\n"
        "        weight += weight;\n"
        f"        if (weight >= PQ_UMOD_{idx}) weight -= PQ_UMOD_{idx};\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        f"static int pq_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = pq_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = PQ_UMOD_{idx} - rem;\n"
        "    return (int)rem;\n"
        "}\n\n"
        + f"static void pq_sift_down_{idx}(unsigned heap[PQ_COUNT_{idx}], size_t root) {{\n"
        "    for (;;) {\n"
        "        size_t child = root + root + 1U;\n"
        f"        if (child >= PQ_COUNT_{idx}) return;\n"
        f"        if (child + 1U < PQ_COUNT_{idx} && heap[child + 1U] > heap[child]) ++child;\n"
        "        if (heap[root] >= heap[child]) return;\n"
        "        unsigned tmp = heap[root];\n"
        "        heap[root] = heap[child];\n"
        "        heap[child] = tmp;\n"
        "        root = child;\n"
        "    }\n"
        "}\n\n"
        f"static void pq_heapify_{idx}(unsigned heap[PQ_COUNT_{idx}]) {{\n"
        f"    for (size_t parent = PQ_COUNT_{idx} / 2U; parent > 0U; --parent) {{\n"
        f"        pq_sift_down_{idx}(heap, parent - 1U);\n"
        "    }\n"
        "}\n\n"
        f"static unsigned pq_is_heap_{idx}(const unsigned heap[PQ_COUNT_{idx}]) {{\n"
        f"    for (size_t child = 1U; child < PQ_COUNT_{idx}; ++child) {{\n"
        "        if (heap[(child - 1U) / 2U] < heap[child]) return 0U;\n"
        "    }\n"
        "    return 1U;\n"
        "}\n\n"
        + step_helper
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = (unsigned)pq_norm_{idx}(seed);\n"
        f"    unsigned heap[PQ_COUNT_{idx}];\n"
        f"    for (size_t i = 0U; i < PQ_COUNT_{idx}; ++i) {{\n"
        "        unsigned raw = base;\n"
        "        raw += (unsigned)i;\n"
        "        raw += (unsigned)i;\n"
        "        raw += (unsigned)i;\n"
        "        raw += (unsigned)i;\n"
        "        raw += (unsigned)i;\n"
        "        raw += (unsigned)i;\n"
        "        unsigned lane = (unsigned)i;\n"
        "        while (lane >= 4U) lane -= 4U;\n"
        "        raw += lane;\n"
        "        raw += lane;\n"
        "        raw += lane;\n"
        "        raw += lane;\n"
        "        raw += lane;\n"
        f"        heap[i] = pq_reduce_{idx}(raw);\n"
        "    }\n"
        f"    pq_heapify_{idx}(heap);\n"
        + f"    unsigned state_raw = base + heap[0] + PQ_COUNT_{idx};\n"
        + "    unsigned state[1];\n"
        + f"    state[0] = pq_reduce_{idx}(state_raw);\n"
        + "    unsigned checksum[1] = {0U};\n"
        + "".join(calls)
        + "    unsigned final_slot = state[0];\n"
        + f"    while (final_slot >= PQ_COUNT_{idx}) final_slot -= PQ_COUNT_{idx};\n"
        + "    unsigned final_raw = checksum[0] + state[0] + heap[0];\n"
        + "    final_raw += heap[final_slot];\n"
        + f"    final_raw = pq_reduce_{idx}(final_raw);\n"
        + "    return (int)final_raw;\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, seed, exp)
        for seed, exp in zip(seeds, exps)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            "int %s(int seed);\n" % fn
            + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
        ),
        "topic": _TOPIC,
    }


def gen_topic_95_tests(idx, complexity=0):
    """Return the canonical eight max-heap mutation witnesses."""
    from sample_test_entry import TestEntry

    complexity = max(0, min(int(complexity), 3))
    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_95(seed, idx, complexity),
            discriminates_because="max-heap-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_95.gen_tests = gen_topic_95_tests


def gen_topic_95_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Emit verified output and missing-bound rows for the max-heap family."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_95(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_95(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _remove_topic_95_final_slot_bound(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_bounds_check"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_95.gen_negatives = gen_topic_95_negatives
