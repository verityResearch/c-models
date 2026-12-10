"""Bounded disjoint-set label audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Graph Algorithms: bounded disjoint-set label audit"
_OPS = (
    "merge", "sift", "push", "rank", "clip", "gate",
    "mask", "window", "span", "trace", "pivot", "fold",
)


def family_topic_101(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine disjoint-set label map."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_101(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, count, seq)
    instruction = (
        "Implement int %s(int seed): initialize %d singleton sets, create a "
        "seeded forest, find roots with path compression, audit and union pairs "
        "by rank through helpers %s, maintain root-owned labels, and return the "
        "modular component checksum." % (fn, count, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, then stores parent, rank, and root-owned label arrays of "
        "length %d. Find walks to a self-parent root and compresses the "
        "traversed chain. Union attaches lower rank to higher, increments rank "
        "on ties, and moves the merged label to the surviving root. Bounded "
        "reduction, additive counters, and direct operation tags keep every "
        "array access and unsigned sum explicit. ISO C11 6.5.2.1 and SEI CERT "
        "ARR30-C, INT30-C, and INT32-C govern the bounds and arithmetic."
        % (fn, count)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (89 + idx % 41, 6 + (idx // 5) % 7)


def _find(parent, node):
    root = node
    while parent[root] != root:
        root = parent[root]
    compressed = False
    while parent[node] != node:
        nxt = parent[node]
        if parent[node] != root:
            compressed = True
        parent[node] = root
        node = nxt
    return root, compressed


def _union(parent, ranks, labels, left, right, state, mod):
    root_left, compressed_left = _find(parent, left)
    root_right, compressed_right = _find(parent, right)
    relation = "same"
    rank_relation = "same"
    surviving = root_left
    if root_left != root_right:
        relation = "different"
        if ranks[root_left] < ranks[root_right]:
            rank_relation = "lt"
            parent[root_left] = root_right
            surviving = root_right
        elif ranks[root_left] > ranks[root_right]:
            rank_relation = "gt"
            parent[root_right] = root_left
            surviving = root_left
        else:
            rank_relation = "eq"
            parent[root_right] = root_left
            ranks[root_left] += 1
            surviving = root_left
        labels[surviving] = (labels[root_left] + labels[root_right] + state) % mod
    else:
        labels[surviving] = (labels[surviving] + state + 1) % mod
    return surviving, relation, rank_relation, compressed_left or compressed_right


def _initial_sets(base, mod, count):
    parent = list(range(count))
    ranks = [0] * count
    labels = [(base + node * 11 + (node % 3) * 7) % mod for node in range(count)]
    initial = 1 + base % max(1, count - 2)
    for edge in range(initial):
        left = (base + edge * 2) % count
        right = (left + 1 + edge % (count - 1)) % count
        _union(parent, ranks, labels, left, right, edge, mod)
    return parent, ranks, labels


def _apply_dsu_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 5 + pos % 4
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, count, seq):
    base = seed % mod
    parent, ranks, labels = _initial_sets(base, mod, count)
    state = (base + labels[base % count] + count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        left = (state + pos * 2 + base) % count
        right = (state + labels[left] + pos + 1) % count
        root_left, _ = _find(parent, left)
        root_right, _ = _find(parent, right)
        same = int(root_left == root_right)
        value = (labels[root_left] + labels[root_right] + same) % mod
        aux = (ranks[root_left] + ranks[root_right] + root_left + root_right) % mod
        state = _apply_dsu_op(name, state, value, aux, pos, mod)
        surviving, _relation, _rank_relation, _compressed = _union(
            parent, ranks, labels, left, right, state, mod
        )
        checksum = (checksum + state + surviving + labels[surviving] + same) % mod
    components = 0
    label_sum = 0
    for node in range(count):
        root, _ = _find(parent, node)
        if root == node:
            components += 1
            label_sum += labels[root]
    return (checksum + state + components + label_sum) % mod


def _oracle_topic_101(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, count = _level_params(idx)
    return _oracle(seed, mod, count, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_left(seed, idx):
    """Return the first audit node before its DSU-count normalization."""
    mod, count = _level_params(idx)
    base = seed % mod
    _parent, _ranks, labels = _initial_sets(base, mod, count)
    state = (base + labels[base % count] + count) % mod
    return state + base


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify witnesses whose unbounded first DSU node is invalid."""
    _mod, count = _level_params(idx)
    if _first_raw_left(seed, idx) >= count:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_101(seed, idx, complexity)


def _remove_topic_101_first_left_bound(source, idx, complexity=0):
    """Heap-back the parent array and remove only the first left-node bound."""
    del complexity
    public_idx = idx
    _mod, count = _level_params(idx)
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = (
        "unsigned parent[DSU_COUNT_%d], rank[DSU_COUNT_%d] = {0U}, "
        "labels[DSU_COUNT_%d];" % (idx, idx, idx)
    )
    allocation = (
        "unsigned *parent = malloc(sizeof(unsigned[%d])); "
        "unsigned *labels = malloc(sizeof(unsigned[%d])); "
        "unsigned rank[DSU_COUNT_%d] = {0U}; "
        "if (parent == NULL || labels == NULL) { free(parent); free(labels); "
        "return -1; }" % (count, count, idx)
    )
    if declaration not in source:
        raise AssertionError("topic 101 parent declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_bound = (
        f"while (left_0 >= DSU_COUNT_{idx}) left_0 -= DSU_COUNT_{idx};"
    )
    if source.count(first_bound) != 1:
        raise AssertionError("topic 101 first left-node bound drifted")
    source = source.replace(first_bound, "", 1)
    final_return = (
        "return (int)dsu_reduce_%d(total);"
        % idx
    )
    if source.count(final_return) != 1:
        raise AssertionError("topic 101 final return drifted")
    function_marker = f"int f_{public_idx}(int seed)"
    prefix, marker, body = source.partition(function_marker)
    if not marker:
        raise AssertionError("topic 101 entry function drifted")
    body = body.replace(
        final_return, "free(labels); free(parent); " + final_return, 1)
    return prefix + marker + body


def _topic_101_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    parent, ranks, labels = _initial_sets(base, mod, count)
    state = (base + labels[base % count] + count) % mod
    states = set()
    for pos, name in enumerate(seq):
        raw_left = state + pos * 2 + base
        states.add("left_wrap" if raw_left >= count else "left_direct")
        left = raw_left % count
        raw_right = state + labels[left] + pos + 1
        states.add("right_wrap" if raw_right >= count else "right_direct")
        right = raw_right % count
        root_left, compressed_left = _find(parent, left)
        root_right, compressed_right = _find(parent, right)
        states.add("find_compressed" if compressed_left or compressed_right else "find_stable")
        same = int(root_left == root_right)
        states.add("same_set" if same else "different_set")
        value = (labels[root_left] + labels[root_right] + same) % mod
        aux = (ranks[root_left] + ranks[root_right] + root_left + root_right) % mod
        if name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "clip":
            states.add("clip_high" if value >= 5 + pos % 4 else "clip_low")
        prior = state
        state = _apply_dsu_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        before_labels = tuple(labels)
        surviving, relation, rank_relation, _compressed = _union(parent, ranks, labels, left, right, state, mod)
        states.add("union_" + relation)
        states.add("rank_" + rank_relation)
        states.add("survivor_left" if surviving == root_left else "survivor_right")
        states.add("label_changed" if tuple(labels) != before_labels else "label_stable")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod, _count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {seed: tuple(_topic_101_branch_states(seed, idx, level) for level in range(4)) for seed in candidates}
    output_map = {seed: tuple(_oracle_topic_101(seed, idx, level) for level in range(4)) for seed in candidates}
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
    """Find an eight-row exact cover when the fast greedy path hits a tie trap."""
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
                ),
                reverse=True,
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
                if incumbent is None or sum(len(values) for values in next_outputs) > sum(
                    len(values) for values in incumbent[2]
                ):
                    expanded[signature] = candidate
        beam = sorted(
            expanded.values(),
            key=lambda item: (
                sum(len(item[1][level]) for level in range(4)),
                sum(min(2, len(values)) for values in item[2]),
            ),
            reverse=True,
        )[:256]
    for selected, final_covered, final_outputs in beam:
        if final_covered == reachable and all(len(values) >= 2 for values in final_outputs):
            return list(selected), final_covered, final_outputs
    raise AssertionError("no eight-witness disjoint-set cover")


def _emit_code(idx, fn, mod, count, seq):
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
                "        unsigned threshold = 5U + lane;\n"
                "        next += aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + DSU_MOD_{idx}; next -= threshold;\n"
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
                f"        tail = dsu_reduce_{idx}(tail);\n"
                "        next += value + aux + aux + tail;\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"

    operation_tags = ", ".join(
        f"{operation_ids[name]}U" for name in seq
    )
    return (
        f"#define DSU_MOD_{idx} {mod}U\n#define DSU_COUNT_{idx} {count}U\n"
        f"#define DSU_STEPS_{idx} {len(seq)}U\n\n"
        f"static unsigned dsu_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= DSU_MOD_{idx}) value -= DSU_MOD_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned dsu_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    for (unsigned bit = 32U; bit > 0U; --bit) {\n"
        "        rem += rem + ((value >> (bit - 1U)) & 1U);\n"
        f"        if (rem >= DSU_MOD_{idx}) rem -= DSU_MOD_{idx};\n"
        "    }\n    return rem;\n}\n\n"
        f"static unsigned dsu_norm_seed_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = dsu_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = DSU_MOD_{idx} - rem;\n"
        "    return rem;\n}\n\n"
        f"static unsigned dsu_wrap_{idx}(unsigned value) {{\n"
        f"    while (value >= DSU_COUNT_{idx}) value -= DSU_COUNT_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned dsu_find_{idx}(unsigned parent[DSU_COUNT_{idx}], unsigned node) {{\n"
        "    unsigned root = node;\n"
        "    while (parent[root] != root) root = parent[root];\n"
        "    while (parent[node] != node) {\n"
        "        unsigned next = parent[node];\n"
        "        parent[node] = root;\n"
        "        node = next;\n"
        "    }\n    return root;\n}\n\n"
        f"static unsigned dsu_union_{idx}(unsigned parent[DSU_COUNT_{idx}], "
        f"unsigned rank[DSU_COUNT_{idx}], unsigned labels[DSU_COUNT_{idx}], "
        "unsigned left, unsigned right, unsigned state) {\n"
        f"    unsigned a = dsu_find_{idx}(parent, left);\n"
        f"    unsigned b = dsu_find_{idx}(parent, right);\n"
        "    unsigned surviving = a;\n"
        "    if (a != b) {\n"
        "        if (rank[a] < rank[b]) { parent[a] = b; surviving = b; }\n"
        "        else if (rank[a] > rank[b]) parent[b] = a;\n"
        "        else { parent[b] = a; ++rank[a]; }\n"
        f"        labels[surviving] = dsu_reduce_{idx}(labels[a] + labels[b] + state);\n"
        f"    }} else labels[surviving] = dsu_reduce_{idx}(labels[surviving] + state + 1U);\n"
        "    return surviving;\n}\n\n"
        f"static unsigned dsu_apply_{idx}(unsigned state, unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        "    unsigned next = state;\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n        return state;\n    }\n"
        + f"    return dsu_reduce_{idx}(next);\n"
        "}\n\n"
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = dsu_norm_seed_{idx}(seed);\n"
        f"    unsigned parent[DSU_COUNT_{idx}], rank[DSU_COUNT_{idx}] = {{0U}}, labels[DSU_COUNT_{idx}];\n"
        "    unsigned node_eleven = 0U, lane_seven = 0U, lane_three = 0U;\n"
        f"    for (unsigned node = 0U; node < DSU_COUNT_{idx}; ++node) {{\n"
        "        parent[node] = node;\n"
        f"        labels[node] = dsu_reduce_{idx}(base + node_eleven + lane_seven);\n"
        "        node_eleven += 11U;\n"
        "        lane_seven += 7U;\n"
        "        ++lane_three;\n"
        "        if (lane_three == 3U) { lane_three = 0U; lane_seven = 0U; }\n"
        "    }\n"
        "    unsigned initial_lane = base;\n"
        f"    while (initial_lane >= DSU_COUNT_{idx} - 2U) initial_lane -= DSU_COUNT_{idx} - 2U;\n"
        "    unsigned initial = 1U + initial_lane, edge_twice = 0U;\n"
        "    for (unsigned edge = 0U; edge < initial; ++edge) {\n"
        f"        unsigned left = dsu_wrap_{idx}(base + edge_twice);\n"
        f"        unsigned right = dsu_wrap_{idx}(left + 1U + edge);\n"
        f"        (void)dsu_union_{idx}(parent, rank, labels, left, right, edge);\n"
        "        edge_twice += 2U;\n"
        "    }\n"
        f"    const unsigned operations[DSU_STEPS_{idx}] = {{{operation_tags}}};\n"
        f"    unsigned base_slot = dsu_wrap_{idx}(base);\n"
        f"    unsigned state = dsu_reduce_{idx}(base + labels[base_slot] + DSU_COUNT_{idx});\n"
        "    unsigned checksum = 0U, pos_twice = 0U;\n"
        f"    for (unsigned pos = 0U; pos < DSU_STEPS_{idx}; ++pos) {{\n"
        "        unsigned left;\n"
        "        if (pos == 0U) {\n"
        "            unsigned left_0 = state + base;\n"
        f"            while (left_0 >= DSU_COUNT_{idx}) left_0 -= DSU_COUNT_{idx};\n"
        "            left = left_0;\n"
        f"        }} else left = dsu_wrap_{idx}(state + pos_twice + base);\n"
        f"        unsigned right = dsu_wrap_{idx}(state + labels[left] + pos + 1U);\n"
        f"        unsigned root_left = dsu_find_{idx}(parent, left);\n"
        f"        unsigned root_right = dsu_find_{idx}(parent, right);\n"
        "        unsigned same = root_left == root_right;\n"
        f"        unsigned value = dsu_reduce_{idx}(labels[root_left] + labels[root_right] + same);\n"
        f"        unsigned aux = dsu_reduce_{idx}(rank[root_left] + rank[root_right] + root_left + root_right);\n"
        f"        state = dsu_apply_{idx}(state, value, aux, pos, operations[pos]);\n"
        f"        unsigned surviving = dsu_union_{idx}(parent, rank, labels, left, right, state);\n"
        "        unsigned next_checksum = checksum + state + surviving;\n"
        "        next_checksum += labels[surviving] + same;\n"
        f"        checksum = dsu_reduce_{idx}(next_checksum);\n"
        "        pos_twice += 2U;\n"
        "    }\n"
        "    unsigned components = 0U, label_sum = 0U;\n"
        f"    for (unsigned node = 0U; node < DSU_COUNT_{idx}; ++node) {{\n"
        f"        unsigned root = dsu_find_{idx}(parent, node);\n"
        "        if (root == node) {\n"
        "            ++components;\n"
        f"            label_sum = dsu_reduce_{idx}(label_sum + labels[root]);\n"
        "        }\n"
        "    }\n"
        "    unsigned total = checksum + state + components + label_sum;\n"
        f"    return (int)dsu_reduce_{idx}(total);\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions), "topic": _TOPIC}


def gen_topic_101_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_101(seed, idx, complexity),
                      discriminates_because="disjoint-set-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_101.gen_tests = gen_topic_101_tests


def gen_topic_101_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_101(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_101(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_101_first_left_bound(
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


family_topic_101.gen_negatives = gen_topic_101_negatives
