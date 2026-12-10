"""Bounded precedence-stack parser audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Parser Logic: bounded precedence-stack audit"
_OPS = (
    "gate", "rank", "span", "clip", "window", "push",
    "fold", "mask", "merge", "pivot", "sift", "trace",
)


def family_topic_102(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine precedence-stack parser."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_102(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, count, seq)
    instruction = (
        "Implement int %s(int seed): build a %d-operand infix expression, "
        "evaluate it modulo %d with bounded value and operator stacks, reduce "
        "higher-precedence multiplication before addition/subtraction, audit "
        "through helpers %s, mutate the expression, and return its checksum."
        % (fn, count, mod, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, then uses a bounded shunting-yard evaluator. Each operand is "
        "pushed once; an operator is reduced before an incoming operator when "
        "its precedence is at least as high, and the remaining stack is "
        "drained left-to-right. Addition, modular subtraction, and repeated-"
        "addition multiplication remain unsigned and bounded. Direct operation "
        "tags keep parser control and every stack index explicit. ISO C11 "
        "6.5.2.1 and SEI CERT ARR30-C, INT30-C, and INT32-C govern the bounds "
        "and arithmetic." % fn
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return 97 + idx % 43, 6 + (idx // 5) % 7


def _precedence(op):
    return 2 if op == 2 else 1


def _reduce(left, right, op, mod):
    if op == 0:
        return (left + right) % mod
    if op == 1:
        return (left + mod - right) % mod
    return (left * right) % mod


def _evaluate(operands, operators, mod, states=None):
    values = [operands[0]]
    ops = []
    reductions_before = 0
    reductions_final = 0
    mul_reductions = 0
    max_depth = 0
    for pos, incoming in enumerate(operators):
        if states is not None:
            states.add("incoming_high" if incoming == 2 else "incoming_low")
            states.add(("operator_add", "operator_sub", "operator_mul")[incoming])
        reduced = False
        while ops and _precedence(ops[-1]) >= _precedence(incoming):
            op = ops.pop()
            right = values.pop()
            left = values.pop()
            values.append(_reduce(left, right, op, mod))
            reductions_before += 1
            mul_reductions += int(op == 2)
            reduced = True
        if states is not None:
            states.add("precedence_reduce" if reduced else "precedence_defer")
        ops.append(incoming)
        max_depth = max(max_depth, len(ops))
        values.append(operands[pos + 1])
    while ops:
        op = ops.pop()
        right = values.pop()
        left = values.pop()
        values.append(_reduce(left, right, op, mod))
        reductions_final += 1
        mul_reductions += int(op == 2)
    if states is not None:
        states.add("operator_depth_multi" if max_depth > 1 else "operator_depth_one")
        states.add("final_reduce")
    assert len(values) == 1
    return values[0], reductions_before, reductions_final, max_depth, mul_reductions


def _initial_expression(base, idx, mod, count):
    operands = [
        (base + slot * 7 + (slot % 3) * 5 + idx % 11) % mod
        for slot in range(count)
    ]
    operators = [(base + slot * 2 + idx // 3) % 3 for slot in range(count - 1)]
    return operands, operators


def _apply_parser_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 3 + pos % 4
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, idx, mod, count, seq, states=None):
    base = seed % mod
    operands, operators = _initial_expression(base, idx, mod, count)
    state = (base + operands[0] + count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        value, before, final, depth, muls = _evaluate(operands, operators, mod, states)
        aux = (before * 3 + final * 5 + depth * 7 + muls * 11) % mod
        if states is not None:
            if name == "gate":
                states.add("gate_%d" % ((state + value + aux + pos) % 4))
            elif name == "pivot":
                states.add("pivot_%d" % ((state + value + pos) % 5))
            elif name == "sift":
                states.add("sift_lt" if value < aux else "sift_ge")
            elif name == "clip":
                states.add("clip_high" if value >= 3 + pos % 4 else "clip_low")
        prior = state
        state = _apply_parser_op(name, state, value, aux, pos, mod)
        if states is not None:
            states.add("state_drop" if state < prior else "state_nondrop")
        operand_slot = (state + value + pos) % count
        raw_operand = operands[operand_slot] + state + aux + pos
        if states is not None:
            states.add("operand_wrap" if raw_operand >= mod else "operand_direct")
        operands[operand_slot] = raw_operand % mod
        operator_slot = (state + depth + pos) % (count - 1)
        old_operator = operators[operator_slot]
        operators[operator_slot] = (old_operator + 1 + (state + muls) % 2) % 3
        if states is not None:
            states.add("operator_changed" if operators[operator_slot] != old_operator else "operator_stable")
        checksum = (checksum + state + value + aux + operand_slot + operator_slot) % mod
    final_value, before, final, depth, muls = _evaluate(operands, operators, mod, states)
    return (checksum + state + final_value + before + final + depth + muls) % mod


def _oracle_topic_102(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, count = _level_params(idx)
    return _oracle(seed, idx, mod, count, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_operand_slot(seed, idx):
    """Return the first selected operand slot before count normalization."""
    mod, count = _level_params(idx)
    base = seed % mod
    operands, operators = _initial_expression(base, idx, mod, count)
    state = (base + operands[0] + count) % mod
    value, before, final, depth, muls = _evaluate(
        operands, operators, mod)
    aux = (before * 3 + final * 5 + depth * 7 + muls * 11) % mod
    first_op = _op_sequence(idx, _OPS, 4)[0]
    state = _apply_parser_op(first_op, state, value, aux, 0, mod)
    return state + value


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify witnesses whose unbounded first operand slot is invalid."""
    _mod, count = _level_params(idx)
    if _first_raw_operand_slot(seed, idx) >= count:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_102(seed, idx, complexity)


def _remove_topic_102_first_operand_bound(source, idx, complexity=0):
    """Heap-back operands and remove only the first operand-slot bound."""
    del complexity
    public_idx = idx
    _mod, count = _level_params(idx)
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = (
        f"unsigned operands[PS_COUNT_{idx}], "
        f"operators[PS_COUNT_{idx} - 1U];")
    allocation = (
        f"unsigned *operands = malloc(sizeof(unsigned[{count}])); "
        f"unsigned operators[PS_COUNT_{idx} - 1U]; "
        "if (operands == NULL) return -1;")
    if source.count(declaration) != 1:
        raise AssertionError("topic 102 operand declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_bound = (
        f"while (operand_slot_0 >= PS_COUNT_{idx}) "
        f"operand_slot_0 -= PS_COUNT_{idx};"
    )
    if source.count(first_bound) != 1:
        raise AssertionError("topic 102 first operand-slot bound drifted")
    source = source.replace(first_bound, "", 1)
    final_return = f"return (int)ps_reduce_{idx}(total);"
    if source.count(final_return) != 1:
        raise AssertionError("topic 102 final return drifted")
    function_marker = f"int f_{public_idx}(int seed)"
    prefix, marker, body = source.partition(function_marker)
    if not marker:
        raise AssertionError("topic 102 entry function drifted")
    body = body.replace(
        final_return, "free(operands); " + final_return, 1)
    return prefix + marker + body


def _topic_102_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, count = _level_params(idx)
    states = set()
    _oracle(seed, idx, mod, count, _op_sequence(idx, _OPS, 4 + complexity), states)
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod, _count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {seed: tuple(_topic_102_branch_states(seed, idx, level) for level in range(4)) for seed in candidates}
    output_map = {seed: tuple(_oracle_topic_102(seed, idx, level) for level in range(4)) for seed in candidates}
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(state_map[seed][level])
    selected: list[int] = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(state_map[seed][level])
            outputs[level].add(output_map[seed][level])
    while len(selected) < 8 and (covered != reachable or any(len(values) < 2 for values in outputs)):
        best = max((seed for seed in candidates if seed not in selected), key=lambda seed: sum(
            len(state_map[seed][level] - covered[level])
            + int(len(outputs[level]) < 2 and output_map[seed][level] not in outputs[level])
            for level in range(4)))
        selected.append(best)
        for level in range(4):
            covered[level].update(state_map[best][level])
            outputs[level].add(output_map[best][level])
    if covered != reachable or any(len(values) < 2 for values in outputs):
        beam_selected, covered, outputs = _beam_witnesses(
            candidates, state_map, output_map, reachable
        )
        selected = [int(seed) for seed in beam_selected]
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(values) >= 2 for values in outputs)
    return tuple(selected)


def _beam_witnesses(candidates, state_map, output_map, reachable):
    """Find an eight-row exact cover when greedy selection hits a tie trap."""
    boundaries: tuple[int, int] = (-2147483648, 2147483647)
    order = {seed: pos for pos, seed in enumerate(candidates)}
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in boundaries:
        for level in range(4):
            covered[level].update(state_map[seed][level])
            outputs[level].add(output_map[seed][level])
    beam = [(boundaries, covered, outputs)]
    for _slot in range(6):
        expanded = {}
        for selected, prior_covered, prior_outputs in beam:
            ranked = sorted(
                (seed for seed in candidates if seed not in selected),
                key=lambda seed: (
                    sum(len(state_map[seed][level] - prior_covered[level]) for level in range(4)),
                    sum(output_map[seed][level] not in prior_outputs[level] for level in range(4)),
                    -order[seed],
                ), reverse=True,
            )[:16]
            for seed in ranked:
                next_covered = [set(values) for values in prior_covered]
                next_outputs = [set(values) for values in prior_outputs]
                for level in range(4):
                    next_covered[level].update(state_map[seed][level])
                    next_outputs[level].add(output_map[seed][level])
                signature = tuple(frozenset(values) for values in next_covered)
                candidate = (selected + (seed,), next_covered, next_outputs)
                incumbent = expanded.get(signature)
                if incumbent is None or sum(len(values) for values in next_outputs) > sum(len(values) for values in incumbent[2]):
                    expanded[signature] = candidate
        beam = sorted(expanded.values(), key=lambda item: (
            sum(len(item[1][level]) for level in range(4)),
            sum(min(2, len(values)) for values in item[2])), reverse=True)[:256]
    for selected, final_covered, final_outputs in beam:
        if final_covered == reachable and all(len(values) >= 2 for values in final_outputs):
            return list(selected), final_covered, final_outputs
    raise AssertionError("no eight-witness precedence-stack cover")


def _emit_code(idx, fn, mod, count, seq):
    # Registry coordinates use family_index * 1_000_000_000 + local_index.
    # Preserve that public identity while keeping private C names compact.
    operand_offset = idx % 11
    operator_offset = (idx // 3) % 3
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
            operation_cases += "        next += value + aux + pos + 3U;\n"
        elif name == "sift":
            operation_cases += (
                "        next += pos;\n"
                "        if (value < aux) { next += aux + 5U; next -= value; }\n"
                "        else { next += value + 7U; next -= aux; }\n"
            )
        elif name == "rank":
            operation_cases += (
                "        next += state + state + value + aux + pos;\n"
            )
        elif name == "merge":
            operation_cases += "        next += value + value + aux + pos;\n"
        elif name == "gate":
            operation_cases += (
                "        unsigned branch = state + value + aux + pos;\n"
                "        while (branch >= 4U) branch -= 4U;\n"
                "        switch (branch) {\n"
                "        case 0U: next = value + pos + 11U; break;\n"
                "        case 1U: next = state + aux + 13U; break;\n"
                "        case 2U: next = state + value + 17U; break;\n"
                "        default: next = state + value + aux + 19U; break;\n"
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
            operation_cases += "        next = (state ^ value) + aux + pos;\n"
        elif name == "pivot":
            operation_cases += (
                "        unsigned bucket = state + value + pos;\n"
                "        while (bucket >= 5U) bucket -= 5U;\n"
                "        switch (bucket) {\n"
                "        case 0U: next = aux + 23U; break;\n"
                "        case 1U: next = state + value + 29U; break;\n"
                "        case 2U: next = state + aux + 31U; break;\n"
                "        case 3U: next = value + aux + 37U; break;\n"
                "        default: next = state + value + aux + 41U; break;\n"
                "        }\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 4U) lane -= 4U;\n"
                "        unsigned threshold = 3U + lane;\n"
                "        next += aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + PS_MOD_{idx}; next -= threshold;\n"
                "        } else { next += threshold; next -= value; }\n"
            )
        elif name == "trace":
            operation_cases += (
                "        unsigned vr = value; while (vr >= 7U) vr -= 7U;\n"
                "        unsigned ar = aux; while (ar >= 5U) ar -= 5U;\n"
                "        next += vr + vr + vr + ar + ar + ar + ar + pos;\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state + value + aux + pos;\n"
                f"        tail = ps_reduce_{idx}(tail);\n"
                "        next += value + aux + aux + tail;\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"

    operation_tags = ", ".join(
        f"{operation_ids[name]}U" for name in seq
    )
    return (
        f"#define PS_MOD_{idx} {mod}U\n#define PS_COUNT_{idx} {count}U\n"
        f"#define PS_STEPS_{idx} {len(seq)}U\n\n"
        f"static unsigned ps_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= PS_MOD_{idx}) value -= PS_MOD_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned ps_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    for (unsigned bit = 32U; bit > 0U; --bit) {\n"
        "        rem += rem + ((value >> (bit - 1U)) & 1U);\n"
        f"        if (rem >= PS_MOD_{idx}) rem -= PS_MOD_{idx};\n"
        "    }\n    return rem;\n}\n\n"
        f"static unsigned ps_norm_seed_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = ps_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = PS_MOD_{idx} - rem;\n"
        "    return rem;\n}\n\n"
        f"static unsigned ps_wrap_operand_{idx}(unsigned value) {{\n"
        f"    while (value >= PS_COUNT_{idx}) value -= PS_COUNT_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned ps_wrap_operator_{idx}(unsigned value) {{\n"
        f"    while (value >= PS_COUNT_{idx} - 1U) value -= PS_COUNT_{idx} - 1U;\n"
        "    return value;\n}\n\n"
        f"static unsigned ps_reduce_three_{idx}(unsigned value) {{\n"
        "    while (value >= 3U) value -= 3U;\n"
        "    return value;\n}\n\n"
        f"static unsigned ps_precedence_{idx}(unsigned op) {{\n"
        "    return op == 2U ? 2U : 1U;\n}\n\n"
        f"static unsigned ps_multiply_{idx}(unsigned left, unsigned right) {{\n"
        "    unsigned result = 0U;\n"
        "    while (right > 0U) {\n"
        f"        result = ps_reduce_{idx}(result + left);\n"
        "        --right;\n"
        "    }\n    return result;\n}\n\n"
        f"static unsigned ps_reduce_value_{idx}(unsigned left, unsigned right, unsigned op) {{\n"
        f"    if (op == 0U) return ps_reduce_{idx}(left + right);\n"
        f"    if (op == 1U) return ps_reduce_{idx}(left + PS_MOD_{idx} - right);\n"
        f"    return ps_multiply_{idx}(left, right);\n"
        "}\n\n"
        f"struct ps_audit_{idx} {{ unsigned value, before, final, depth, muls; }};\n\n"
        f"static struct ps_audit_{idx} ps_eval_{idx}(\n"
        f"        const unsigned operands[PS_COUNT_{idx}],\n"
        f"        const unsigned operators[PS_COUNT_{idx} - 1U]) {{\n"
        f"    unsigned values[PS_COUNT_{idx}], ops[PS_COUNT_{idx} - 1U];\n"
        "    unsigned value_count = 1U, op_count = 0U;\n"
        f"    struct ps_audit_{idx} audit = {{0U, 0U, 0U, 0U, 0U}};\n"
        "    values[0] = operands[0];\n"
        f"    for (unsigned pos = 0U; pos + 1U < PS_COUNT_{idx}; ++pos) {{\n"
        "        unsigned incoming = operators[pos];\n"
        f"        while (op_count > 0U && ps_precedence_{idx}(ops[op_count - 1U]) >= ps_precedence_{idx}(incoming)) {{\n"
        "            unsigned op = ops[--op_count];\n"
        "            unsigned right = values[--value_count];\n"
        "            unsigned left = values[--value_count];\n"
        f"            values[value_count++] = ps_reduce_value_{idx}(left, right, op);\n"
        "            ++audit.before;\n"
        "            audit.muls += op == 2U;\n"
        "        }\n"
        "        ops[op_count++] = incoming;\n"
        "        if (op_count > audit.depth) audit.depth = op_count;\n"
        "        values[value_count++] = operands[pos + 1U];\n"
        "    }\n"
        "    while (op_count > 0U) {\n"
        "        unsigned op = ops[--op_count];\n"
        "        unsigned right = values[--value_count];\n"
        "        unsigned left = values[--value_count];\n"
        f"        values[value_count++] = ps_reduce_value_{idx}(left, right, op);\n"
        "        ++audit.final;\n"
        "        audit.muls += op == 2U;\n"
        "    }\n"
        "    audit.value = values[0];\n"
        "    return audit;\n}\n\n"
        f"static unsigned ps_audit_aux_{idx}(struct ps_audit_{idx} audit) {{\n"
        "    unsigned total = audit.before + audit.before + audit.before;\n"
        "    total += audit.final + audit.final + audit.final + audit.final + audit.final;\n"
        "    total += audit.depth + audit.depth + audit.depth + audit.depth;\n"
        "    total += audit.depth + audit.depth + audit.depth;\n"
        "    total += audit.muls + audit.muls + audit.muls + audit.muls;\n"
        "    total += audit.muls + audit.muls + audit.muls + audit.muls;\n"
        "    total += audit.muls + audit.muls + audit.muls;\n"
        f"    return ps_reduce_{idx}(total);\n"
        "}\n\n"
        f"static unsigned ps_apply_{idx}(unsigned state, unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        "    unsigned next = state;\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n        return state;\n    }\n"
        + f"    return ps_reduce_{idx}(next);\n"
        "}\n\n"
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = ps_norm_seed_{idx}(seed);\n"
        f"    unsigned operands[PS_COUNT_{idx}], operators[PS_COUNT_{idx} - 1U];\n"
        "    unsigned slot_seven = 0U, lane_five = 0U, lane_three = 0U;\n"
        f"    for (unsigned slot = 0U; slot < PS_COUNT_{idx}; ++slot) {{\n"
        f"        operands[slot] = ps_reduce_{idx}(base + slot_seven + lane_five + {operand_offset}U);\n"
        "        slot_seven += 7U;\n"
        "        lane_five += 5U;\n"
        "        ++lane_three;\n"
        "        if (lane_three == 3U) { lane_three = 0U; lane_five = 0U; }\n"
        "    }\n"
        f"    unsigned operator_value = ps_reduce_three_{idx}(base + {operator_offset}U);\n"
        f"    for (unsigned slot = 0U; slot + 1U < PS_COUNT_{idx}; ++slot) {{\n"
        "        operators[slot] = operator_value;\n"
        f"        operator_value = ps_reduce_three_{idx}(operator_value + 2U);\n"
        "    }\n"
        f"    unsigned state = ps_reduce_{idx}(base + operands[0] + PS_COUNT_{idx});\n"
        "    unsigned checksum = 0U;\n"
        f"    const unsigned operations[PS_STEPS_{idx}] = {{{operation_tags}}};\n"
        f"    for (unsigned pos = 0U; pos < PS_STEPS_{idx}; ++pos) {{\n"
        f"        struct ps_audit_{idx} audit = ps_eval_{idx}(operands, operators);\n"
        "        unsigned value = audit.value;\n"
        f"        unsigned aux = ps_audit_aux_{idx}(audit);\n"
        f"        state = ps_apply_{idx}(state, value, aux, pos, operations[pos]);\n"
        "        unsigned operand_slot;\n"
        "        if (pos == 0U) {\n"
        "            unsigned operand_slot_0 = state + value;\n"
        f"            while (operand_slot_0 >= PS_COUNT_{idx}) operand_slot_0 -= PS_COUNT_{idx};\n"
        "            operand_slot = operand_slot_0;\n"
        f"        }} else operand_slot = ps_wrap_operand_{idx}(state + value + pos);\n"
        "        unsigned operand_raw = operands[operand_slot] + state + aux + pos;\n"
        f"        operands[operand_slot] = ps_reduce_{idx}(operand_raw);\n"
        f"        unsigned operator_slot = ps_wrap_operator_{idx}(state + audit.depth + pos);\n"
        "        unsigned parity = (state + audit.muls) & 1U;\n"
        f"        operators[operator_slot] = ps_reduce_three_{idx}(operators[operator_slot] + 1U + parity);\n"
        "        unsigned next_checksum = checksum + state + value + aux;\n"
        "        next_checksum += operand_slot + operator_slot;\n"
        f"        checksum = ps_reduce_{idx}(next_checksum);\n"
        "    }\n"
        f"    struct ps_audit_{idx} final_audit = ps_eval_{idx}(operands, operators);\n"
        "    unsigned total = checksum + state + final_audit.value;\n"
        "    total += final_audit.before + final_audit.final;\n"
        "    total += final_audit.depth + final_audit.muls;\n"
        f"    return (int)ps_reduce_{idx}(total);\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions), "topic": _TOPIC}


def gen_topic_102_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_102(seed, idx, complexity),
                      discriminates_because="precedence-stack-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_102.gen_tests = gen_topic_102_tests


def gen_topic_102_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_102(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_102(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_102_first_operand_bound(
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


family_topic_102.gen_negatives = gen_topic_102_negatives
