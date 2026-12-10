"""Bounded 3x3 matrix-stencil audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Numeric Algorithms: bounded matrix stencil audit"
_OPS = (
    "window", "fold", "rank", "push", "clip", "merge",
    "gate", "span", "trace", "sift", "pivot", "mask",
)
_SIDE = 3
_CELLS = _SIDE * _SIDE


def family_topic_98(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine bounded matrix stencil."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod = _level_mod(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_98(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, seq)
    instruction = (
        "Implement int %s(int seed): initialize a bounded 3x3 matrix, apply "
        "%d clipped-neighborhood stencil passes through helpers %s, mutate "
        "one selected cell per pass, and return the modular checksum."
        % (fn, len(seq), ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, then stores nine residues. Each pass applies the exact clipped "
        "orthogonal 3x3 stencil, audits center/corners/edges, and updates one "
        "bounded cell through a direct operation tag. Bounded subtraction keeps "
        "all indices in range and every unsigned sum small before reduction "
        "below %d. ISO C11 6.5.2.1 and SEI CERT ARR30-C, INT30-C, and INT32-C "
        "govern the array and integer bounds."
        % (fn, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_mod(idx):
    return 73 + idx % 35


def _initial_grid(base, mod):
    return [
        (base + row * 11 + col * 7 + (row * col) * 3) % mod
        for row in range(_SIDE) for col in range(_SIDE)
    ]


def _stencil(grid, mod):
    result = []
    neighbor_counts = []
    for row in range(_SIDE):
        for col in range(_SIDE):
            total = 2 * grid[row * _SIDE + col]
            count = 0
            if row > 0:
                total += grid[(row - 1) * _SIDE + col]
                count += 1
            if row + 1 < _SIDE:
                total += grid[(row + 1) * _SIDE + col]
                count += 1
            if col > 0:
                total += grid[row * _SIDE + col - 1]
                count += 1
            if col + 1 < _SIDE:
                total += grid[row * _SIDE + col + 1]
                count += 1
            result.append((total + count) % mod)
            neighbor_counts.append(count)
    return result, neighbor_counts


def _metrics(grid, mod):
    center = grid[4]
    corners = (grid[0] + grid[2] + grid[6] + grid[8]) % mod
    edges = (grid[1] + grid[3] + grid[5] + grid[7]) % mod
    return center, corners, edges


def _apply_matrix_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 5 + pos % 4
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, seq):
    base = seed % mod
    grid = _initial_grid(base, mod)
    state = (base + grid[4] + grid[0]) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        grid, _counts = _stencil(grid, mod)
        center, corners, edges = _metrics(grid, mod)
        value = (center + corners) % mod
        aux = (edges + grid[(state + pos) % _CELLS]) % mod
        state = _apply_matrix_op(name, state, value, aux, pos, mod)
        cell = (state + center + pos * 2) % _CELLS
        mode = (state + grid[cell] + pos) % 3
        if mode == 0:
            grid[cell] = (grid[cell] + state + 1) % mod
        elif mode == 1:
            grid[cell] = (grid[cell] + mod - (state % mod)) % mod
        else:
            grid[cell] = (grid[cell] + center + edges + pos) % mod
        checksum = (checksum + state + center + corners + edges + grid[cell]) % mod
    return (checksum + state + sum(grid)) % mod


def _oracle_topic_98(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    return _oracle(seed, _level_mod(idx), _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_probe(seed, idx):
    """Return the first auxiliary-probe index before cell normalization."""
    mod = _level_mod(idx)
    base = seed % mod
    grid = _initial_grid(base, mod)
    return (base + grid[4] + grid[0]) % mod


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify first auxiliary probes that exceed matrix storage."""
    if _first_raw_probe(seed, idx) >= _CELLS:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_98(seed, idx, complexity)


def _remove_topic_98_first_probe_bound(source, idx, complexity=0):
    """Heap-back the grid and inject one raw first-probe read."""
    public_idx = idx
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = (
        f"unsigned grid[MS_CELLS_{idx}], next[MS_CELLS_{idx}];")
    allocation = (
        f"unsigned *grid = malloc(sizeof(unsigned[{_CELLS}])); "
        f"unsigned next[MS_CELLS_{idx}]; if (grid == NULL) return -1;")
    if source.count(declaration) != 1:
        raise AssertionError("topic 98 grid declaration drifted")
    source = source.replace(declaration, allocation, 1)
    seq = _op_sequence(
        public_idx, _OPS, 4 + max(0, min(int(complexity), 3)))
    operation_ids = {name: pos + 1 for pos, name in enumerate(_OPS)}
    first_call = (
        f"    ms_step_{idx}(grid, next, state, checksum, 0U, "
        f"{operation_ids[seq[0]]}U);\n")
    if source.count(first_call) != 1:
        raise AssertionError("topic 98 first probe call drifted")
    unsafe_call = (
        "    volatile unsigned unsafe_probe_0 = grid[state[0]];\n"
        "    (void)unsafe_probe_0;\n"
        + first_call
    )
    source = source.replace(first_call, unsafe_call, 1)
    final_return = f"return (int)ms_reduce_{idx}(total);"
    if source.count(final_return) != 1:
        raise AssertionError("topic 98 final return drifted")
    return source.replace(
        final_return, "free(grid); " + final_return, 1)


def _topic_98_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod = _level_mod(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    grid = _initial_grid(base, mod)
    state = (base + grid[4] + grid[0]) % mod
    states = set()
    for pos, name in enumerate(seq):
        grid, counts = _stencil(grid, mod)
        states.update("neighbors_%d" % count for count in counts)
        center, corners, edges = _metrics(grid, mod)
        states.add("center_even" if center % 2 == 0 else "center_odd")
        states.add("corners_ge_edges" if corners >= edges else "corners_lt_edges")
        raw_probe = state + pos
        states.add("probe_wrap" if raw_probe >= _CELLS else "probe_direct")
        value = (center + corners) % mod
        aux = (edges + grid[raw_probe % _CELLS]) % mod
        if name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "clip":
            states.add("clip_high" if value >= 5 + pos % 4 else "clip_low")
        prior = state
        state = _apply_matrix_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        raw_cell = state + center + pos * 2
        states.add("cell_wrap" if raw_cell >= _CELLS else "cell_direct")
        cell = raw_cell % _CELLS
        mode = (state + grid[cell] + pos) % 3
        states.add(("cell_add", "cell_sub", "cell_mix")[mode])
        before = grid[cell]
        if mode == 0:
            grid[cell] = (grid[cell] + state + 1) % mod
        elif mode == 1:
            grid[cell] = (grid[cell] + mod - (state % mod)) % mod
        else:
            grid[cell] = (grid[cell] + center + edges + pos) % mod
        states.add("cell_changed" if grid[cell] != before else "cell_stable")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod = _level_mod(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {s: tuple(_topic_98_branch_states(s, idx, level) for level in range(4)) for s in candidates}
    output_map = {s: tuple(_oracle_topic_98(s, idx, level) for level in range(4)) for s in candidates}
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


def _emit_code(idx, fn, mod, seq):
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
                "        unsigned next = state[0] + value + aux + pos + 3U;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "sift":
            operation_cases += (
                "        unsigned next = state[0] + pos;\n"
                "        if (value < aux) {\n"
                "            next += aux + 5U;\n"
                "            next -= value;\n"
                "        } else {\n"
                "            next += value + 7U;\n"
                "            next -= aux;\n"
                "        }\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "rank":
            operation_cases += (
                "        unsigned next = state[0] + state[0] + state[0];\n"
                "        next += value + aux + pos;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "merge":
            operation_cases += (
                "        unsigned next = state[0] + value + value;\n"
                "        next += aux + pos;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "gate":
            operation_cases += (
                "        unsigned branch = state[0] + value + aux + pos;\n"
                "        while (branch >= 4U) branch -= 4U;\n"
                "        unsigned next;\n"
                "        switch (branch) {\n"
                "        case 0U: next = value + pos + 11U; break;\n"
                "        case 1U: next = state[0] + aux + 13U; break;\n"
                "        case 2U: next = state[0] + value + 17U; break;\n"
                "        default: next = state[0] + value + aux + 19U; break;\n"
                "        }\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "fold":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + compact + 3U;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "span":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + 2U;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "mask":
            operation_cases += (
                "        unsigned next = (state[0] ^ value) + aux + pos;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "pivot":
            operation_cases += (
                "        unsigned bucket = state[0] + value + pos;\n"
                "        while (bucket >= 5U) bucket -= 5U;\n"
                "        unsigned next;\n"
                "        switch (bucket) {\n"
                "        case 0U: next = aux + 23U; break;\n"
                "        case 1U: next = state[0] + value + 29U; break;\n"
                "        case 2U: next = state[0] + aux + 31U; break;\n"
                "        case 3U: next = value + aux + 37U; break;\n"
                "        default: next = state[0] + value + aux + 41U; break;\n"
                "        }\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 4U) lane -= 4U;\n"
                "        unsigned threshold = 5U + lane;\n"
                "        unsigned next = state[0] + aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + MS_MOD_{idx};\n"
                "            next -= threshold;\n"
                "        } else {\n"
                "            next += threshold;\n"
                "            next -= value;\n"
                "        }\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "trace":
            operation_cases += (
                "        unsigned vr = value;\n"
                "        while (vr >= 7U) vr -= 7U;\n"
                "        unsigned ar = aux;\n"
                "        while (ar >= 5U) ar -= 5U;\n"
                "        unsigned next = state[0] + vr + vr + vr;\n"
                "        next += ar + ar + ar + ar + pos;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state[0] + value + aux + pos;\n"
                f"        tail = ms_reduce_{idx}(tail);\n"
                "        unsigned next = state[0] + value + aux + aux + tail;\n"
                f"        state[0] = ms_reduce_{idx}(next);\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"
    passes = "".join(
        f"    ms_step_{idx}(grid, next, state, checksum, {pos}U, "
        f"{operation_ids[name]}U);\n"
        for pos, name in enumerate(seq)
    )
    step_helper = (
        f"static void ms_step_{idx}(unsigned grid[MS_CELLS_{idx}], unsigned "
        f"next[MS_CELLS_{idx}], unsigned state[1], unsigned checksum[1], "
        f"unsigned pos, unsigned op) {{\n"
        f"    ms_stencil_{idx}(grid, next);\n"
        f"    for (unsigned i = 0U; i < MS_CELLS_{idx}; ++i) grid[i] = next[i];\n"
        "    unsigned center = grid[4];\n"
        "    unsigned corners = grid[0] + grid[2] + grid[6] + grid[8];\n"
        f"    corners = ms_reduce_{idx}(corners);\n"
        "    unsigned edges = grid[1] + grid[3] + grid[5] + grid[7];\n"
        f"    edges = ms_reduce_{idx}(edges);\n"
        "    unsigned value = center + corners;\n"
        f"    value = ms_reduce_{idx}(value);\n"
        "    unsigned probe = state[0] + pos;\n"
        f"    while (probe >= MS_CELLS_{idx}) probe -= MS_CELLS_{idx};\n"
        "    unsigned aux = edges + grid[probe];\n"
        f"    aux = ms_reduce_{idx}(aux);\n"
        f"    ms_apply_{idx}(state, value, aux, pos, op);\n"
        "    unsigned cell = state[0] + center + pos + pos;\n"
        f"    while (cell >= MS_CELLS_{idx}) cell -= MS_CELLS_{idx};\n"
        "    unsigned mode = state[0] + grid[cell] + pos;\n"
        "    while (mode >= 3U) mode -= 3U;\n"
        "    unsigned update = grid[cell];\n"
        "    if (mode == 0U) update += state[0] + 1U;\n"
        f"    else if (mode == 1U) {{ update += MS_MOD_{idx}; "
        "update -= state[0]; }\n"
        "    else update += center + edges + pos;\n"
        f"    grid[cell] = ms_reduce_{idx}(update);\n"
        "    unsigned checksum_raw = checksum[0] + state[0] + center;\n"
        "    checksum_raw += corners + edges + grid[cell];\n"
        f"    checksum[0] = ms_reduce_{idx}(checksum_raw);\n"
        "}\n\n"
    )
    return (
        f"#define MS_MOD_{idx} {mod}U\n#define MS_SIDE_{idx} 3U\n#define MS_CELLS_{idx} 9U\n\n"
        f"static unsigned ms_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= MS_MOD_{idx}) value -= MS_MOD_{idx};\n"
        "    return value;\n"
        "}\n\n"
        f"static unsigned ms_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U, weight = 1U;\n"
        "    while (value != 0U) {\n"
        "        if ((value & 1U) != 0U) {\n"
        "            rem += weight;\n"
        f"            if (rem >= MS_MOD_{idx}) rem -= MS_MOD_{idx};\n"
        "        }\n"
        "        value >>= 1U;\n"
        "        weight += weight;\n"
        f"        if (weight >= MS_MOD_{idx}) weight -= MS_MOD_{idx};\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        f"static unsigned ms_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = ms_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = MS_MOD_{idx} - rem;\n"
        "    return rem;\n"
        "}\n\n"
        f"static void ms_apply_{idx}(unsigned state[1], unsigned value, "
        "unsigned aux, unsigned pos, unsigned op) {\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        "}\n\n"
        + f"static void ms_stencil_{idx}(const unsigned in[MS_CELLS_{idx}], unsigned out[MS_CELLS_{idx}]) {{\n"
        "    unsigned total_0 = in[0] + in[0] + in[1] + in[3] + 2U;\n"
        "    unsigned total_1 = in[1] + in[1] + in[0] + in[2] + in[4] + 3U;\n"
        "    unsigned total_2 = in[2] + in[2] + in[1] + in[5] + 2U;\n"
        "    unsigned total_3 = in[3] + in[3] + in[0] + in[4] + in[6] + 3U;\n"
        "    unsigned total_4 = in[4] + in[4] + in[1] + in[3] + in[5] + in[7] + 4U;\n"
        "    unsigned total_5 = in[5] + in[5] + in[2] + in[4] + in[8] + 3U;\n"
        "    unsigned total_6 = in[6] + in[6] + in[3] + in[7] + 2U;\n"
        "    unsigned total_7 = in[7] + in[7] + in[4] + in[6] + in[8] + 3U;\n"
        "    unsigned total_8 = in[8] + in[8] + in[5] + in[7] + 2U;\n"
        f"    out[0] = ms_reduce_{idx}(total_0); out[1] = ms_reduce_{idx}(total_1);\n"
        f"    out[2] = ms_reduce_{idx}(total_2); out[3] = ms_reduce_{idx}(total_3);\n"
        f"    out[4] = ms_reduce_{idx}(total_4); out[5] = ms_reduce_{idx}(total_5);\n"
        f"    out[6] = ms_reduce_{idx}(total_6); out[7] = ms_reduce_{idx}(total_7);\n"
        f"    out[8] = ms_reduce_{idx}(total_8);\n"
        "}\n\n"
        + step_helper
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = ms_norm_{idx}(seed);\n"
        f"    unsigned grid[MS_CELLS_{idx}], next[MS_CELLS_{idx}];\n"
        "    unsigned at = 0U, row_term = 0U;\n"
        f"    for (unsigned row = 0U; row < MS_SIDE_{idx}; ++row) {{\n"
        "        unsigned col_term = 0U, cross_term = 0U;\n"
        f"        for (unsigned col = 0U; col < MS_SIDE_{idx}; ++col) {{\n"
        "            unsigned raw = base + row_term + col_term + cross_term;\n"
        f"            grid[at] = ms_reduce_{idx}(raw);\n"
        "            ++at; col_term += 7U; cross_term += row + row + row;\n"
        "        }\n"
        "        row_term += 11U;\n"
        "    }\n"
        "    unsigned state_raw = base + grid[4] + grid[0];\n"
        f"    unsigned state[1] = {{ms_reduce_{idx}(state_raw)}};\n"
        "    unsigned checksum[1] = {0U};\n"
        + passes
        + "    unsigned total = checksum[0] + state[0];\n"
        f"    for (unsigned i = 0U; i < MS_CELLS_{idx}; ++i) {{\n"
        "        total += grid[i];\n"
        f"        total = ms_reduce_{idx}(total);\n"
        "    }\n"
        f"    return (int)ms_reduce_{idx}(total);\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions),
            "topic": _TOPIC}


def gen_topic_98_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_98(seed, idx, complexity),
                      discriminates_because="matrix-stencil-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_98.gen_tests = gen_topic_98_tests


def gen_topic_98_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_98(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_98(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_98_first_probe_bound(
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


family_topic_98.gen_negatives = gen_topic_98_negatives
