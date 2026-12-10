"""Bounded circular-deque rotation audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Data Structures: bounded deque rotation audit"
_OPS = (
    "span", "push", "pivot", "window", "sift", "merge",
    "trace", "gate", "fold", "clip", "rank", "mask",
)


def family_topic_99(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine bounded circular deque."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, capacity = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_99(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, capacity, seq)
    instruction = (
        "Implement int %s(int seed): initialize a full %d-slot circular deque, "
        "derive front/back/middle evidence, rotate left or right through its "
        "bounded ring using helpers %s, update one logical slot, and return the "
        "modular checksum." % (fn, capacity, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, then keeps a full deque in a fixed array with an explicit "
        "head. Left rotation advances the head and carries the old front into "
        "the new tail; right rotation retreats the head and carries the old "
        "back into the new front. Direct operation tags and bounded unsigned "
        "subtraction keep every logical access within %d slots. ISO C11 "
        "6.5.2.1 and SEI CERT ARR30-C, INT30-C, and INT32-C govern the array "
        "and integer bounds."
        % (fn, capacity)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (79 + idx % 37, 7 + (idx // 5) % 5)


def _initial_deque(base, mod, capacity):
    slots = [(base + lane * 9 + (lane % 3) * 5) % mod for lane in range(capacity)]
    head = (base + capacity // 2) % capacity
    return slots, head


def _logical(slots, head, logical):
    return slots[(head + logical) % len(slots)]


def _rotate_left(slots, head):
    capacity = len(slots)
    old_head = head
    saved = slots[old_head]
    head = (head + 1) % capacity
    slots[(head + capacity - 1) % capacity] = saved
    return head


def _rotate_right(slots, head):
    capacity = len(slots)
    back = (head + capacity - 1) % capacity
    saved = slots[back]
    head = (head + capacity - 1) % capacity
    slots[head] = saved
    return head


def _apply_deque_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 6 + pos % 3
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, capacity, seq):
    base = seed % mod
    slots, head = _initial_deque(base, mod, capacity)
    state = (base + _logical(slots, head, 0) + capacity) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        front = _logical(slots, head, 0)
        back = _logical(slots, head, capacity - 1)
        middle = _logical(slots, head, capacity // 2)
        value = (front + back) % mod
        aux = (middle + head) % mod
        state = _apply_deque_op(name, state, value, aux, pos, mod)
        steps = 1 + (state + pos) % (capacity - 1)
        rotate_left = (state + front + pos) % 2 == 0
        for _ in range(steps):
            head = _rotate_left(slots, head) if rotate_left else _rotate_right(slots, head)
        logical = (state + middle + pos * 2) % capacity
        physical = (head + logical) % capacity
        mode = (state + slots[physical] + pos) % 3
        if mode == 0:
            slots[physical] = (slots[physical] + state + 1) % mod
        elif mode == 1:
            slots[physical] = (slots[physical] + mod - state) % mod
        else:
            slots[physical] = (slots[physical] + front + back + pos) % mod
        checksum = (checksum + state + front + back + middle + slots[physical] + head) % mod
    return (checksum + state + head + sum(slots)) % mod


def _oracle_topic_99(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, capacity = _level_params(idx)
    return _oracle(seed, mod, capacity, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_physical_slot(seed, idx):
    """Return the first mutated deque slot before ring normalization."""
    mod, capacity = _level_params(idx)
    base = seed % mod
    slots, head = _initial_deque(base, mod, capacity)
    state = (base + _logical(slots, head, 0) + capacity) % mod
    front = _logical(slots, head, 0)
    back = _logical(slots, head, capacity - 1)
    middle = _logical(slots, head, capacity // 2)
    value = (front + back) % mod
    aux = (middle + head) % mod
    first_op = _op_sequence(idx, _OPS, 4)[0]
    state = _apply_deque_op(first_op, state, value, aux, 0, mod)
    steps = 1 + state % (capacity - 1)
    rotate_left = (state + front) % 2 == 0
    for _ in range(steps):
        head = (_rotate_left(slots, head) if rotate_left
                else _rotate_right(slots, head))
    logical = (state + middle) % capacity
    return head + logical


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify first physical slots that exceed deque storage."""
    _mod, capacity = _level_params(idx)
    if _first_raw_physical_slot(seed, idx) >= capacity:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_99(seed, idx, complexity)


def _remove_topic_99_first_physical_bound(source, idx, complexity=0):
    """Heap-back deque slots and remove only the first physical bound."""
    del complexity
    _mod, capacity = _level_params(idx)
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = f"unsigned slots[DQ_CAP_{idx}];"
    allocation = (
        f"unsigned *slots = malloc(sizeof(unsigned[{capacity}])); "
        "if (slots == NULL) return -1;")
    if source.count(declaration) != 1:
        raise AssertionError("topic 99 slot declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_bound = (
        f"while (physical_0 >= DQ_CAP_{idx}) physical_0 -= DQ_CAP_{idx};")
    if source.count(first_bound) != 1:
        raise AssertionError("topic 99 first physical-slot bound drifted")
    source = source.replace(first_bound, "", 1)
    final_return = f"return (int)dq_reduce_{idx}(total);"
    if source.count(final_return) != 1:
        raise AssertionError("topic 99 final return drifted")
    return source.replace(
        final_return, "free(slots); " + final_return, 1)


def _topic_99_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, capacity = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    slots, head = _initial_deque(base, mod, capacity)
    state = (base + _logical(slots, head, 0) + capacity) % mod
    states = set()
    for pos, name in enumerate(seq):
        front = _logical(slots, head, 0)
        back = _logical(slots, head, capacity - 1)
        middle = _logical(slots, head, capacity // 2)
        states.add("front_eq_back" if front == back else "front_ne_back")
        states.add("middle_even" if middle % 2 == 0 else "middle_odd")
        value = (front + back) % mod
        aux = (middle + head) % mod
        if name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "clip":
            states.add("clip_high" if value >= 6 + pos % 3 else "clip_low")
        prior = state
        state = _apply_deque_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        steps = 1 + (state + pos) % (capacity - 1)
        states.add("rotate_single" if steps == 1 else "rotate_multi")
        rotate_left = (state + front + pos) % 2 == 0
        states.add("rotate_left" if rotate_left else "rotate_right")
        for _ in range(steps):
            if rotate_left:
                states.add("head_left_wrap" if head + 1 == capacity else "head_left_direct")
                head = _rotate_left(slots, head)
            else:
                states.add("head_right_wrap" if head == 0 else "head_right_direct")
                head = _rotate_right(slots, head)
        logical = (state + middle + pos * 2) % capacity
        states.add("logical_front" if logical == 0 else "logical_back" if logical == capacity - 1 else "logical_inner")
        raw_physical = head + logical
        states.add("physical_wrap" if raw_physical >= capacity else "physical_direct")
        physical = raw_physical % capacity
        mode = (state + slots[physical] + pos) % 3
        states.add(("slot_add", "slot_sub", "slot_mix")[mode])
        before = slots[physical]
        if mode == 0:
            slots[physical] = (slots[physical] + state + 1) % mod
        elif mode == 1:
            slots[physical] = (slots[physical] + mod - state) % mod
        else:
            slots[physical] = (slots[physical] + front + back + pos) % mod
        states.add("slot_changed" if slots[physical] != before else "slot_stable")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod, _capacity = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {seed: tuple(_topic_99_branch_states(seed, idx, level) for level in range(4)) for seed in candidates}
    output_map = {seed: tuple(_oracle_topic_99(seed, idx, level) for level in range(4)) for seed in candidates}
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(state_map[seed][level])
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(state_map[seed][level])
            outputs[level].add(output_map[seed][level])
    while len(selected) < 8 and (covered != reachable or any(len(values) < 2 for values in outputs)):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(state_map[seed][level] - covered[level])
                + int(len(outputs[level]) < 2 and output_map[seed][level] not in outputs[level])
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(state_map[best][level])
            outputs[level].add(output_map[best][level])
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(values) >= 2 for values in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, capacity, seq):
    # Registry coordinates use family_index * 1_000_000_000 + local_index.
    # Preserve that public identity while keeping private C names compact.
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
                "        next += value + aux + pos + 3U;\n"
            )
        elif name == "sift":
            operation_cases += (
                "        next += pos;\n"
                "        if (value < aux) {\n"
                "            next += aux + 5U;\n"
                "            next -= value;\n"
                "        } else {\n"
                "            next += value + 7U;\n"
                "            next -= aux;\n"
                "        }\n"
            )
        elif name == "rank":
            operation_cases += (
                "        next += state[0] + state[0] + value + aux + pos;\n"
            )
        elif name == "merge":
            operation_cases += (
                "        next += value + value + aux + pos;\n"
            )
        elif name == "gate":
            operation_cases += (
                "        unsigned branch = state[0] + value + aux + pos;\n"
                "        while (branch >= 4U) branch -= 4U;\n"
                "        switch (branch) {\n"
                "        case 0U: next = value + pos + 11U; break;\n"
                "        case 1U: next = state[0] + aux + 13U; break;\n"
                "        case 2U: next = state[0] + value + 17U; break;\n"
                "        default: next = state[0] + value + aux + 19U; break;\n"
                "        }\n"
            )
        elif name == "fold":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        next += compact + compact + compact + 3U;\n"
            )
        elif name == "span":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        next += compact + compact + 2U;\n"
            )
        elif name == "mask":
            operation_cases += (
                "        next = (state[0] ^ value) + aux + pos;\n"
            )
        elif name == "pivot":
            operation_cases += (
                "        unsigned bucket = state[0] + value + pos;\n"
                "        while (bucket >= 5U) bucket -= 5U;\n"
                "        switch (bucket) {\n"
                "        case 0U: next = aux + 23U; break;\n"
                "        case 1U: next = state[0] + value + 29U; break;\n"
                "        case 2U: next = state[0] + aux + 31U; break;\n"
                "        case 3U: next = value + aux + 37U; break;\n"
                "        default: next = state[0] + value + aux + 41U; break;\n"
                "        }\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 3U) lane -= 3U;\n"
                "        unsigned threshold = 6U + lane;\n"
                "        next += aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + DQ_MOD_{idx};\n"
                "            next -= threshold;\n"
                "        } else {\n"
                "            next += threshold;\n"
                "            next -= value;\n"
                "        }\n"
            )
        elif name == "trace":
            operation_cases += (
                "        unsigned vr = value;\n"
                "        while (vr >= 7U) vr -= 7U;\n"
                "        unsigned ar = aux;\n"
                "        while (ar >= 5U) ar -= 5U;\n"
                "        next += vr + vr + vr + ar + ar + ar + ar + pos;\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state[0] + value + aux + pos;\n"
                f"        tail = dq_reduce_{idx}(tail);\n"
                "        next += value + aux + aux + tail;\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"
    first_name = seq[0]
    first_pass = (
        f"    unsigned front_0 = dq_at_{idx}(slots, head[0], 0U);\n"
        f"    unsigned back_0 = dq_at_{idx}(slots, head[0], DQ_CAP_{idx} - 1U);\n"
        f"    unsigned middle_0 = dq_at_{idx}(slots, head[0], DQ_MID_{idx});\n"
        f"    unsigned value_0 = dq_reduce_{idx}(front_0 + back_0);\n"
        f"    unsigned aux_0 = dq_reduce_{idx}(middle_0 + head[0]);\n"
        f"    dq_apply_{idx}(state, value_0, aux_0, 0U, "
        f"{operation_ids[first_name]}U);\n"
        "    unsigned steps_0 = state[0];\n"
        f"    while (steps_0 >= DQ_CAP_{idx} - 1U) steps_0 -= DQ_CAP_{idx} - 1U;\n"
        "    ++steps_0;\n"
        "    unsigned left_0 = (state[0] + front_0) & 1U;\n"
        "    for (unsigned step_0 = 0U; step_0 < steps_0; ++step_0) {\n"
        f"        if (left_0 == 0U) head[0] = dq_left_{idx}(head[0]);\n"
        f"        else head[0] = dq_right_{idx}(head[0]);\n"
        "    }\n"
        f"    unsigned logical_0 = dq_wrap_{idx}(state[0] + middle_0);\n"
        "    unsigned physical_0 = head[0] + logical_0;\n"
        f"    while (physical_0 >= DQ_CAP_{idx}) physical_0 -= DQ_CAP_{idx};\n"
        "    unsigned mode_0 = state[0] + slots[physical_0];\n"
        "    while (mode_0 >= 3U) mode_0 -= 3U;\n"
        "    unsigned update_0 = slots[physical_0];\n"
        "    if (mode_0 == 0U) update_0 += state[0] + 1U;\n"
        f"    else if (mode_0 == 1U) {{ update_0 += DQ_MOD_{idx}; "
        "update_0 -= state[0]; }\n"
        "    else update_0 += front_0 + back_0;\n"
        f"    slots[physical_0] = dq_reduce_{idx}(update_0);\n"
        "    unsigned next_checksum_0 = checksum[0] + state[0] + front_0;\n"
        "    next_checksum_0 += back_0 + middle_0 + slots[physical_0] + head[0];\n"
        f"    checksum[0] = dq_reduce_{idx}(next_checksum_0);\n"
    )
    later_passes = "".join(
        f"    dq_step_{idx}(slots, head, state, checksum, {pos}U, "
        f"{operation_ids[name]}U);\n"
        for pos, name in enumerate(seq[1:], start=1)
    )
    step_helper = (
        f"static void dq_step_{idx}(unsigned slots[DQ_CAP_{idx}], unsigned "
        f"head[1], unsigned state[1], unsigned checksum[1], unsigned pos, "
        "unsigned op) {\n"
        f"    unsigned front = dq_at_{idx}(slots, head[0], 0U);\n"
        f"    unsigned back = dq_at_{idx}(slots, head[0], DQ_CAP_{idx} - 1U);\n"
        f"    unsigned middle = dq_at_{idx}(slots, head[0], DQ_MID_{idx});\n"
        f"    unsigned value = dq_reduce_{idx}(front + back);\n"
        f"    unsigned aux = dq_reduce_{idx}(middle + head[0]);\n"
        f"    dq_apply_{idx}(state, value, aux, pos, op);\n"
        "    unsigned steps = state[0] + pos;\n"
        f"    while (steps >= DQ_CAP_{idx} - 1U) steps -= DQ_CAP_{idx} - 1U;\n"
        "    ++steps;\n"
        "    unsigned left = (state[0] + front + pos) & 1U;\n"
        "    for (unsigned step = 0U; step < steps; ++step) {\n"
        f"        if (left == 0U) head[0] = dq_left_{idx}(head[0]);\n"
        f"        else head[0] = dq_right_{idx}(head[0]);\n"
        "    }\n"
        f"    unsigned logical = dq_wrap_{idx}(state[0] + middle + pos + pos);\n"
        f"    unsigned physical = dq_wrap_{idx}(head[0] + logical);\n"
        "    unsigned mode = state[0] + slots[physical] + pos;\n"
        "    while (mode >= 3U) mode -= 3U;\n"
        "    unsigned update = slots[physical];\n"
        "    if (mode == 0U) update += state[0] + 1U;\n"
        f"    else if (mode == 1U) {{ update += DQ_MOD_{idx}; "
        "update -= state[0]; }\n"
        "    else update += front + back + pos;\n"
        f"    slots[physical] = dq_reduce_{idx}(update);\n"
        "    unsigned next_checksum = checksum[0] + state[0] + front;\n"
        "    next_checksum += back + middle + slots[physical] + head[0];\n"
        f"    checksum[0] = dq_reduce_{idx}(next_checksum);\n"
        "}\n\n"
    )
    return (
        f"#define DQ_MOD_{idx} {mod}U\n#define DQ_CAP_{idx} {capacity}U\n"
        f"#define DQ_MID_{idx} {capacity // 2}U\n\n"
        f"static unsigned dq_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= DQ_MOD_{idx}) value -= DQ_MOD_{idx};\n"
        "    return value;\n"
        "}\n\n"
        f"static unsigned dq_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    for (unsigned bit = 32U; bit > 0U; --bit) {\n"
        "        rem += rem + ((value >> (bit - 1U)) & 1U);\n"
        f"        if (rem >= DQ_MOD_{idx}) rem -= DQ_MOD_{idx};\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        f"static unsigned dq_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = dq_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = DQ_MOD_{idx} - rem;\n"
        "    return rem;\n"
        "}\n\n"
        f"static unsigned dq_wrap_{idx}(unsigned value) {{\n"
        f"    while (value >= DQ_CAP_{idx}) value -= DQ_CAP_{idx};\n"
        "    return value;\n"
        "}\n\n"
        + f"static unsigned dq_at_{idx}(const unsigned slots[DQ_CAP_{idx}], unsigned head, unsigned logical) {{ unsigned physical = head + logical; return slots[dq_wrap_{idx}(physical)]; }}\n\n"
        + f"static unsigned dq_left_{idx}(unsigned head) {{ ++head; if (head == DQ_CAP_{idx}) head = 0U; return head; }}\n\n"
        + f"static unsigned dq_right_{idx}(unsigned head) {{ if (head == 0U) head = DQ_CAP_{idx}; return head - 1U; }}\n\n"
        + f"static void dq_apply_{idx}(unsigned state[1], unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        "    unsigned next = state[0];\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        + f"    state[0] = dq_reduce_{idx}(next);\n"
        "}\n\n"
        + step_helper
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = dq_norm_{idx}(seed);\n"
        f"    unsigned slots[DQ_CAP_{idx}];\n"
        "    unsigned lane_nine = 0U, lane_three = 0U;\n"
        f"    for (unsigned lane = 0U; lane < DQ_CAP_{idx}; ++lane) {{\n"
        "        unsigned raw = base + lane_nine;\n"
        "        raw += lane_three + lane_three + lane_three + lane_three + lane_three;\n"
        f"        slots[lane] = dq_reduce_{idx}(raw);\n"
        "        lane_nine += 9U;\n"
        "        ++lane_three; if (lane_three == 3U) lane_three = 0U;\n"
        "    }\n"
        f"    unsigned head_raw = base + DQ_MID_{idx};\n"
        f"    unsigned head[1] = {{dq_wrap_{idx}(head_raw)}};\n"
        f"    unsigned state_raw = base + dq_at_{idx}(slots, head[0], 0U) + DQ_CAP_{idx};\n"
        f"    unsigned state[1] = {{dq_reduce_{idx}(state_raw)}};\n"
        "    unsigned checksum[1] = {0U};\n"
        + first_pass + later_passes
        + "    unsigned total = checksum[0] + state[0] + head[0];\n"
        f"    for (unsigned i = 0U; i < DQ_CAP_{idx}; ++i) {{\n"
        "        total += slots[i];\n"
        f"        total = dq_reduce_{idx}(total);\n"
        "    }\n"
        f"    return (int)dq_reduce_{idx}(total);\n"
        "}\n"
    )

def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions), "topic": _TOPIC}


def gen_topic_99_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_99(seed, idx, complexity),
                      discriminates_because="deque-rotation-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_99.gen_tests = gen_topic_99_tests


def gen_topic_99_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_99(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_99(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_99_first_physical_bound(
                                      code, idx, complexity)),
                          },
                          oracle_mutation_hooks={
                              "missing_bounds_check": lambda seed: (
                                  _missing_bounds_witness_oracle(
                                      seed, idx, complexity)),
                          },
                          original_code=quad["code"], positive_quad=quad),
        applicable_modes=["off_by_one", "missing_bounds_check"],
        test_inputs=seeds, telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad)


family_topic_99.gen_negatives = gen_topic_99_negatives
