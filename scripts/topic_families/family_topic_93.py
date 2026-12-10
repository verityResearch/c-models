"""Bounded graph-frontier propagation family.

This family provides another non-composition source of structural novelty for
strict-C candidate generation. It emits small graph/dataflow kernels: the entry
function builds bounded node weights and frontier flags, then applies a
per-sample sequence of frontier update helpers. The selected helpers and order
vary with ``idx`` so normalized-code-skeleton novelty comes from control-flow
shape rather than from constants alone.
"""

from functools import lru_cache

_TOPIC = "Graph Algorithms: bounded frontier propagation audit"

_OPS = (
    "scan",
    "relax",
    "mark",
    "lift",
    "merge",
    "gate",
    "wave",
    "rank",
    "pivot",
    "clip",
    "echo",
    "span",
)

def family_topic_93(idx, complexity=0):
    """Return a strict-C quadruplet for bounded frontier propagation."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, node_count = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_93(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, node_count, seq)
    reasoning = _reasoning(idx, mod, node_count, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build a "
        "%d-node bounded frontier graph, apply frontier helpers %s, and "
        "return the modular propagation checksum."
        % (fn, mod, node_count, ", ".join(seq))
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (53 + idx % 37, 5 + (idx // 3) % 5)


def _op_sequence(idx, length):
    x = idx
    seq = []
    for pos in range(length):
        seq.append(_OPS[(x + pos * 11) % len(_OPS)])
        x //= len(_OPS)
    return seq


def _norm(x, mod):
    return ((x % mod) + mod) % mod


def _apply_op(name, state, node, weight, mark, pos, mod):
    state = _norm(state, mod)
    node = _norm(node, mod)
    weight = _norm(weight, mod)
    mark = _norm(mark, mod)
    pos = _norm(pos, mod)
    if name == "scan":
        return (state + node + weight + mark + pos) % mod
    if name == "relax":
        if mark != 0:
            return (state + weight * 2 + pos + 3) % mod
        return (state + node + 5) % mod
    if name == "mark":
        branch = (node + mark + pos) % 3
        if branch == 0:
            return (weight + pos + 7) % mod
        if branch == 1:
            return (state + weight + 11) % mod
        return (state + node + 13) % mod
    if name == "lift":
        acc = state
        for j in range(3):
            acc = (acc + node + weight + mark + pos + j) % mod
        return acc
    if name == "merge":
        pair = [state, (node + weight + mark) % mod]
        return (pair[0] + 2 * pair[1] + pos) % mod
    if name == "gate":
        if weight < state:
            return (state - weight + node + pos) % mod
        if weight == state:
            return (state + mark + pos + 17) % mod
        return (weight - state + node + mark) % mod
    if name == "wave":
        acc = state
        j = 0
        while j < 2:
            acc = (acc + node + weight + mark + pos + j * 2) % mod
            j += 1
        return acc
    if name == "rank":
        return ((state * 3) % mod + weight + node + mark + pos) % mod
    if name == "pivot":
        bucket = (state + node + pos) % 5
        if bucket == 0:
            return (weight + 19) % mod
        if bucket == 1:
            return (state + mark + 23) % mod
        if bucket == 2:
            return (node + weight + 29) % mod
        if bucket == 3:
            return (state + node + 31) % mod
        return (state + weight + mark + 37) % mod
    if name == "clip":
        threshold = (mod // 2) + (pos % 4)
        if weight >= threshold:
            return (state + weight + mark - threshold + mod) % mod
        return (state + threshold - weight + node + mark) % mod
    if name == "echo":
        return ((state ^ weight) + node + mark + pos) % mod
    if name == "span":
        slots = [state, weight, (node + mark + pos) % mod]
        return (slots[0] + slots[1] + 2 * slots[2]) % mod
    raise ValueError(name)


def _oracle(seed, mod, node_count, seq):
    base = _norm(seed, mod)
    weights = [
        (base + i * 6 + (i % 3) * 4) % mod
        for i in range(node_count)
    ]
    marks = [
        (base + i) % 2
        for i in range(node_count)
    ]
    state = (base + node_count + weights[base % node_count]) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        node = (state + pos * 2 + marks[pos % node_count]) % node_count
        weight = (weights[node] + weights[(node + 1) % node_count] + pos) % mod
        mark = marks[node]
        state = _apply_op(name, state, node, weight, mark, pos, mod)
        marks[(node + pos + 1) % node_count] = (mark + state + pos) % 2
        checksum = (checksum + state + weight + mark + node) % mod
    return (checksum + state + weights[state % node_count]) % mod


def _oracle_topic_93(seed, idx, complexity=0):
    """Canonical frontier oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, node_count = _level_params(idx)
    return _oracle(seed, mod, node_count, _op_sequence(idx, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_node(seed, idx):
    """Return the first frontier node before its node-count reduction."""
    mod, node_count = _level_params(idx)
    base = _norm(seed, mod)
    weights = [
        (base + i * 6 + (i % 3) * 4) % mod
        for i in range(node_count)
    ]
    state = (base + node_count + weights[base % node_count]) % mod
    return state + base % 2


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify witnesses whose unbounded first node indexes out of range."""
    _mod, node_count = _level_params(idx)
    if _first_raw_node(seed, idx) >= node_count:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_93(seed, idx, complexity)


def _remove_topic_93_first_node_bound(source, idx, complexity=0):
    """Heap-back frontier arrays and remove only the first node reduction."""
    del complexity
    _mod, node_count = _level_params(idx)
    source = source.replace(
        "#include <stddef.h>\n",
        "#include <stddef.h>\n#include <stdlib.h>\n",
        1,
    )
    declarations = (
        "    unsigned weights[%d];\n"
        "    unsigned marks[%d];\n" % (node_count, node_count)
    )
    allocations = (
        "    unsigned *weights = malloc(sizeof(unsigned[%d]));\n"
        "    unsigned *marks = malloc(sizeof(unsigned[%d]));\n"
        "    if (weights == NULL || marks == NULL) {\n"
        "        free(weights);\n"
        "        free(marks);\n"
        "        return -1;\n"
        "    }\n" % (node_count, node_count)
    )
    if declarations not in source:
        raise AssertionError("topic 93 frontier declarations drifted")
    source = source.replace(declarations, allocations, 1)
    first_reduction = (
        "    while (node >= %dU) {\n"
        "        node -= %dU;\n"
        "    }\n" % (node_count, node_count)
    )
    if source.count(first_reduction) < 1:
        raise AssertionError("topic 93 first node reduction drifted")
    source = source.replace(first_reduction, "", 1)
    final_return = "    return (int)result;\n"
    if final_return not in source:
        raise AssertionError("topic 93 final return drifted")
    return source.replace(
        final_return,
        "    free(marks);\n    free(weights);\n" + final_return,
        1,
    )


def _topic_93_branch_states(seed, idx, complexity):
    """Observable frontier-selection, update, and helper branch states."""
    complexity = max(0, min(int(complexity), 3))
    mod, node_count = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    base = _norm(seed, mod)
    weights = [
        (base + i * 6 + (i % 3) * 4) % mod
        for i in range(node_count)
    ]
    marks = [(base + i) % 2 for i in range(node_count)]
    state = (base + node_count + weights[base % node_count]) % mod
    states = set()
    for pos, name in enumerate(seq):
        raw_node = state + pos * 2 + marks[pos % node_count]
        states.add("node_wrap" if raw_node >= node_count else "node_direct")
        node = raw_node % node_count
        states.add("next_wrap" if node + 1 >= node_count else "next_direct")
        raw_weight = weights[node] + weights[(node + 1) % node_count] + pos
        states.add("weight_wrap" if raw_weight >= mod else "weight_no_wrap")
        weight = raw_weight % mod
        mark = marks[node]
        states.add("mark_one" if mark else "mark_zero")
        if name == "relax":
            states.add("relax_marked" if mark else "relax_clear")
        elif name == "mark":
            states.add("mark_branch_%d" % ((node + mark + pos) % 3))
        elif name == "gate":
            states.add(
                "gate_lt" if weight < state else
                "gate_eq" if weight == state else
                "gate_gt"
            )
        elif name == "pivot":
            states.add("pivot_%d" % ((state + node + pos) % 5))
        elif name == "clip":
            threshold = mod // 2 + pos % 4
            states.add("clip_high" if weight >= threshold else "clip_low")
        prior = state
        state = _apply_op(name, state, node, weight, mark, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        raw_mark_index = node + pos + 1
        states.add(
            "mark_index_wrap" if raw_mark_index >= node_count
            else "mark_index_direct"
        )
        mark_index = raw_mark_index % node_count
        raw_mark_value = mark + state + pos
        states.add(
            "mark_value_wrap" if raw_mark_value >= 2
            else "mark_value_direct"
        )
        new_mark = raw_mark_value % 2
        states.add("mark_flip" if new_mark != marks[mark_index] else "mark_stay")
        marks[mark_index] = new_mark
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering every reachable residue-domain state."""
    mod, _node_count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(_topic_93_branch_states(seed, idx, level))
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(_topic_93_branch_states(seed, idx, level))
            outputs[level].add(_oracle_topic_93(seed, idx, level))
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(_topic_93_branch_states(seed, idx, level) - covered[level])
                + int(
                    len(outputs[level]) < 2
                    and _oracle_topic_93(seed, idx, level) not in outputs[level]
                )
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(_topic_93_branch_states(best, idx, level))
            outputs[level].add(_oracle_topic_93(best, idx, level))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, node_count, seq):
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    helpers = _reduction_helper(idx) + "".join(
        _HELPERS[name](idx) for name in used
    )
    first_name = seq[0]
    first_step = (
        "    node = state + marks[0];\n"
        "    /* First node bound remains the explicit mutation surface. */\n"
        f"    while (node >= {node_count}U) {{\n"
        f"        node -= {node_count}U;\n"
        "    }\n"
        "    next_node = node + 1U;\n"
        f"    while (next_node >= {node_count}U) {{\n"
        f"        next_node -= {node_count}U;\n"
        "    }\n"
        "    weight = weights[node] + weights[next_node];\n"
        f"    while (weight >= GF_MOD_{idx}) {{\n"
        f"        weight -= GF_MOD_{idx};\n"
        "    }\n"
        "    mark = marks[node];\n"
        f"    state = gf_{first_name}_{idx}(state, node, weight, mark, 0U);\n"
        "    mark_index = node + 1U;\n"
        f"    while (mark_index >= {node_count}U) {{\n"
        f"        mark_index -= {node_count}U;\n"
        "    }\n"
        "    mark_value = mark + state;\n"
        "    while (mark_value >= 2U) {\n"
        "        mark_value -= 2U;\n"
        "    }\n"
        "    marks[mark_index] = mark_value;\n"
        "    checksum += state + weight + mark + node;\n"
        f"    while (checksum >= GF_MOD_{idx}) {{\n"
        f"        checksum -= GF_MOD_{idx};\n"
        "    }\n"
    )
    later_steps = "".join(
        f"    gf_step_{idx}(weights, marks, &state, &checksum, "
        f"{pos}U, gf_{name}_{idx});\n"
        for pos, name in enumerate(seq[1:], start=1)
    )
    step_helper = (
        f"static void gf_step_{idx}(unsigned weights[GF_COUNT_{idx}], "
        f"unsigned marks[GF_COUNT_{idx}], unsigned state[1], "
        "unsigned checksum[1], unsigned pos, "
        "int (*op)(int, int, int, int, int)) {\n"
        "    unsigned node = state[0] + pos + pos + "
        f"marks[pos % GF_COUNT_{idx}];\n"
        f"    while (node >= GF_COUNT_{idx}) node -= GF_COUNT_{idx};\n"
        "    unsigned next_node = node + 1U;\n"
        f"    while (next_node >= GF_COUNT_{idx}) next_node -= GF_COUNT_{idx};\n"
        "    unsigned weight = weights[node] + weights[next_node] + pos;\n"
        f"    while (weight >= GF_MOD_{idx}) weight -= GF_MOD_{idx};\n"
        "    unsigned mark = marks[node];\n"
        "    state[0] = (unsigned)op((int)state[0], (int)node, (int)weight, "
        "(int)mark, (int)pos);\n"
        "    unsigned mark_index = node + pos + 1U;\n"
        f"    while (mark_index >= GF_COUNT_{idx}) mark_index -= GF_COUNT_{idx};\n"
        "    unsigned mark_value = mark + state[0] + pos;\n"
        "    while (mark_value >= 2U) mark_value -= 2U;\n"
        "    marks[mark_index] = mark_value;\n"
        "    checksum[0] += state[0] + weight + mark + node;\n"
        f"    while (checksum[0] >= GF_MOD_{idx}) checksum[0] -= GF_MOD_{idx};\n"
        "}\n\n"
    )
    return (
        "#include <stddef.h>\n\n"
        "#define GF_MOD_%d %d\n" % (idx, mod)
        + "#define GF_HALF_%d %dU\n" % (idx, mod // 2)
        + "#define GF_COUNT_%d %dU\n\n" % (idx, node_count)
        + helpers
        + step_helper
        + "int %s(int seed) {\n" % fn
        + "    unsigned base = (unsigned)gf_norm_%d(seed);\n" % idx
        + "    unsigned weights[%d];\n" % node_count
        + "    unsigned marks[%d];\n" % node_count
        + "    for (size_t i = 0; i < %d; ++i) {\n" % node_count
        + "        unsigned lane = (unsigned)i;\n"
        + "        while (lane >= 3U) {\n"
        + "            lane -= 3U;\n"
        + "        }\n"
        + "        weights[i] = base + (unsigned)i * 6U + lane * 4U;\n"
        + "        while (weights[i] >= GF_MOD_%d) {\n" % idx
        + "            weights[i] -= GF_MOD_%d;\n" % idx
        + "        }\n"
        + "        marks[i] = base + (unsigned)i;\n"
        + "        while (marks[i] >= 2U) {\n"
        + "            marks[i] -= 2U;\n"
        + "        }\n"
        + "    }\n"
        + "    unsigned base_index = base;\n"
        + "    while (base_index >= %dU) {\n" % node_count
        + "        base_index -= %dU;\n" % node_count
        + "    }\n"
        + "    unsigned state = base + %dU + weights[base_index];\n" %
        node_count
        + "    while (state >= GF_MOD_%d) {\n" % idx
        + "        state -= GF_MOD_%d;\n" % idx
        + "    }\n"
        + "    unsigned checksum = 0U;\n"
        + "    unsigned node = 0U;\n"
        + "    unsigned next_node = 0U;\n"
        + "    unsigned mark_index = 0U;\n"
        + "    unsigned mark_value = 0U;\n"
        + "    unsigned weight = 0U;\n"
        + "    unsigned mark = 0U;\n"
        + first_step
        + later_steps
        + "    unsigned final_index = state;\n"
        + "    while (final_index >= %dU) {\n" % node_count
        + "        final_index -= %dU;\n" % node_count
        + "    }\n"
        + "    unsigned result = checksum + state + weights[final_index];\n"
        + "    while (result >= GF_MOD_%d) {\n" % idx
        + "        result -= GF_MOD_%d;\n" % idx
        + "    }\n"
        + "    return (int)result;\n"
        + "}\n"
    )


def _reasoning(idx, mod, node_count, seq):
    return (
        "f_%d propagates a bounded frontier over %d nodes. Floored modulo "
        "normalizes seed under GF_MOD=%d. Node and neighbor indices are "
        "reduced below %d before access; weights, state, and checksum stay below "
        "%d, and marks below 2. Helpers use bounded "
        "arithmetic and indexing (ISO C11 6.5.2.1; SEI CERT INT30-C/INT32-C). "
        "Array state and helper order determine the result, so "
        "constant code fails."
        % (idx, node_count, mod, node_count, mod)
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e)
        for s, e in zip(seeds, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn
        + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": _TOPIC,
    }


def _reduction_helper(idx):
    return (
        "static unsigned gf_reduce_%d(unsigned value, unsigned modulus) {\n"
        % idx
        + "    if (modulus == 0U) {\n"
        + "        return 0U;\n"
        + "    }\n"
        + "    while (value >= modulus) {\n"
        + "        value -= modulus;\n"
        + "    }\n"
        + "    return value;\n"
        + "}\n\n"
        + "static unsigned gf_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0U;\n"
        + "    unsigned mask = ~0U;\n"
        + "    mask -= mask >> 1U;\n"
        + "    while (mask != 0U) {\n"
        + "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        + "        rem = (rem << 1U) | top;\n"
        + "        if (rem >= GF_MOD_%d) {\n" % idx
        + "            rem -= GF_MOD_%d;\n" % idx
        + "        }\n"
        + "        mask >>= 1U;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + "static int gf_norm_%d(int value) {\n" % idx
        + "    unsigned magnitude = (unsigned)value;\n"
        + "    if (value < 0) {\n"
        + "        magnitude = 0U - magnitude;\n"
        + "    }\n"
        + "    unsigned rem = gf_reduce_full_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0U) {\n"
        + "        rem = GF_MOD_%d - rem;\n" % idx
        + "    }\n"
        + "    return (int)rem;\n"
        + "}\n\n"
    )


def _normalization_lines(idx):
    return "".join(
        "    %s = gf_norm_%d(%s);\n" % (name, idx, name)
        for name in ("state", "node", "weight", "mark", "pos")
    )


def _helper_open(name, idx):
    return (
        "static int gf_%s_%d(int state, int node, int weight, int mark, "
        "int pos) {\n" % (name, idx)
        + _normalization_lines(idx)
    )


def _h_scan(idx):
    return (
        _helper_open("scan", idx)
        + "    return (int)gf_reduce_%d(state + node + weight + mark + " % idx
        + "pos, GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_relax(idx):
    return (
        _helper_open("relax", idx)
        + "    if (mark != 0U) {\n"
        + "        return (int)gf_reduce_%d(state + weight + weight + " % idx
        + "pos + 3, GF_MOD_%d);\n" % idx
        + "    }\n"
        + "    return (int)gf_reduce_%d(state + node + 5U, GF_MOD_%d);\n" %
        (idx, idx)
        + "}\n\n"
    )


def _h_mark(idx):
    return (
        _helper_open("mark", idx)
        + "    switch (gf_reduce_%d(node + mark + pos, 3U)) {\n" % idx
        + "    case 0: return (int)gf_reduce_%d(weight + pos + 7U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    case 1: return (int)gf_reduce_%d(state + weight + 11U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    default: return (int)gf_reduce_%d(state + node + 13U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    }\n"
        + "}\n\n"
    )


def _h_lift(idx):
    return (
        _helper_open("lift", idx)
        + "    unsigned acc = (unsigned)state;\n"
        + "    for (unsigned j = 0U; j < 3U; ++j) {\n"
        + "        acc = gf_reduce_%d(acc + node + weight + mark + pos + " % idx
        + "j, GF_MOD_%d);\n" % idx
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n\n"
    )


def _h_merge(idx):
    return (
        _helper_open("merge", idx)
        + "    unsigned pair[2];\n"
        + "    pair[0] = (unsigned)state;\n"
        + "    pair[1] = gf_reduce_%d(node + weight + mark, GF_MOD_%d);\n" %
        (idx, idx)
        + "    return (int)gf_reduce_%d(pair[0] + pair[1] + pair[1] + " % idx
        + "pos, GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_gate(idx):
    return (
        _helper_open("gate", idx)
        + "    if (weight < state) {\n"
        + "        return (int)gf_reduce_%d(state - weight + node + pos, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    }\n"
        + "    if (weight == state) {\n"
        + "        return (int)gf_reduce_%d(state + mark + pos + 17U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    }\n"
        + "    return (int)gf_reduce_%d(weight - state + node + mark, " % idx
        + "GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_wave(idx):
    return (
        _helper_open("wave", idx)
        + "    unsigned acc = (unsigned)state;\n"
        + "    unsigned j = 0U;\n"
        + "    while (j < 2U) {\n"
        + "        acc = gf_reduce_%d(acc + node + weight + mark + pos + " % idx
        + "j * 2U, GF_MOD_%d);\n" % idx
        + "        ++j;\n"
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n\n"
    )


def _h_rank(idx):
    return (
        _helper_open("rank", idx)
        + "    return (int)gf_reduce_%d(state + state + state + weight + " % idx
        + "node + mark + pos, GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_pivot(idx):
    return (
        _helper_open("pivot", idx)
        + "    switch (gf_reduce_%d(state + node + pos, 5U)) {\n" % idx
        + "    case 0: return (int)gf_reduce_%d(weight + 19U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    case 1: return (int)gf_reduce_%d(state + mark + 23U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    case 2: return (int)gf_reduce_%d(node + weight + 29U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    case 3: return (int)gf_reduce_%d(state + node + 31U, " % idx
        + "GF_MOD_%d);\n" % idx
        + "    default: return (int)gf_reduce_%d(state + weight + mark + " % idx
        + "37U, GF_MOD_%d);\n" % idx
        + "    }\n"
        + "}\n\n"
    )


def _h_clip(idx):
    return (
        _helper_open("clip", idx)
        + "    int threshold = (int)(GF_HALF_%d + " % idx
        + "gf_reduce_%d((unsigned)pos, 4U));\n" % idx
        + "    if (weight >= threshold) {\n"
        + "        return (int)gf_reduce_%d(state + weight + mark - " % idx
        + "threshold + GF_MOD_%d, GF_MOD_%d);\n" % (idx, idx)
        + "    }\n"
        + "    return (int)gf_reduce_%d(state + threshold - weight + " % idx
        + "node + mark, GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_echo(idx):
    return (
        _helper_open("echo", idx)
        + "    return (int)gf_reduce_%d((state ^ weight) + node + mark + " % idx
        + "pos, GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


def _h_span(idx):
    return (
        _helper_open("span", idx)
        + "    unsigned slots[3];\n"
        + "    slots[0] = (unsigned)state;\n"
        + "    slots[1] = (unsigned)weight;\n"
        + "    slots[2] = gf_reduce_%d(node + mark + pos, GF_MOD_%d);\n" %
        (idx, idx)
        + "    return (int)gf_reduce_%d(slots[0] + slots[1] + slots[2] " % idx
        + "+ slots[2], GF_MOD_%d);\n" % idx
        + "}\n\n"
    )


_HELPERS = {
    "scan": _h_scan,
    "relax": _h_relax,
    "mark": _h_mark,
    "lift": _h_lift,
    "merge": _h_merge,
    "gate": _h_gate,
    "wave": _h_wave,
    "rank": _h_rank,
    "pivot": _h_pivot,
    "clip": _h_clip,
    "echo": _h_echo,
    "span": _h_span,
}


def gen_topic_93_tests(idx, complexity=0):
    """Signed witnesses spanning reachable frontier control flow."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_93(seed, idx, complexity),
            discriminates_because="graph-frontier-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_93.gen_tests = gen_topic_93_tests


def gen_topic_93_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic and node-bounds frontier negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_93(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_93(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _remove_topic_93_first_node_bound(
                        code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_bounds_check"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_93.gen_negatives = gen_topic_93_negatives
