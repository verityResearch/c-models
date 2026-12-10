"""Bounded polynomial rolling-hash stream audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Numeric Algorithms: bounded rolling-hash stream audit"
_OPS = (
    "rank", "window", "mask", "fold", "push", "trace",
    "pivot", "merge", "clip", "span", "gate", "sift",
)
_BASE = 5


def family_topic_100(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine rolling-hash stream."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, length, width = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_100(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, length, width, seq)
    instruction = (
        "Implement int %s(int seed): build a %d-element circular stream, keep "
        "a width-%d base-%d polynomial hash, slide it by removing the outgoing "
        "weighted term and adding the incoming value, apply helpers %s, mutate "
        "one window element, and return the modular checksum."
        % (fn, length, width, _BASE, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN. It computes base^(width-1) modulo %d once through bounded "
        "repeated addition. Each slide removes the outgoing weighted term, "
        "scales by %d, adds the incoming value, and must agree with a full "
        "bounded recomputation before state mutation. Direct operation tags "
        "and explicit circular reduction keep every stream access in range. "
        "ISO C11 6.5.2.1 and SEI CERT ARR30-C, INT30-C, and INT32-C govern "
        "the array and integer bounds."
        % (fn, mod, _BASE)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (83 + idx % 39, 8 + (idx // 5) % 5, 3 + (idx // 7) % 3)


def _initial_stream(base, mod, length):
    return [(base + lane * 13 + (lane % 4) * 7) % mod for lane in range(length)]


def _power(mod, width):
    value = 1
    for _ in range(width - 1):
        value = value * _BASE % mod
    return value


def _hash_window(stream, start, width, mod):
    value = 0
    for offset in range(width):
        value = (value * _BASE + stream[(start + offset) % len(stream)]) % mod
    return value


def _roll_hash(value, outgoing, incoming, power, mod):
    removed = outgoing * power % mod
    return (((value + mod - removed) % mod) * _BASE + incoming) % mod


def _apply_hash_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 7 + pos % 4
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, length, width, seq):
    base = seed % mod
    stream = _initial_stream(base, mod, length)
    start = (base + width) % length
    power = _power(mod, width)
    rolling = _hash_window(stream, start, width, mod)
    state = (base + rolling + width) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        outgoing = stream[start]
        incoming_index = (start + width) % length
        incoming = stream[incoming_index]
        start = (start + 1) % length
        rolling = _roll_hash(rolling, outgoing, incoming, power, mod)
        recomputed = _hash_window(stream, start, width, mod)
        assert rolling == recomputed
        value = (rolling + outgoing) % mod
        aux = (incoming + start + width) % mod
        state = _apply_hash_op(name, state, value, aux, pos, mod)
        logical = (state + pos + rolling) % width
        physical = (start + logical) % length
        mode = (state + stream[physical] + pos) % 3
        if mode == 0:
            stream[physical] = (stream[physical] + state + 1) % mod
        elif mode == 1:
            stream[physical] = (stream[physical] + mod - state) % mod
        else:
            stream[physical] = (stream[physical] + outgoing + incoming + pos) % mod
        rolling = _hash_window(stream, start, width, mod)
        checksum = (checksum + state + rolling + outgoing + incoming + stream[physical] + start) % mod
    return (checksum + state + rolling + sum(stream)) % mod


def _oracle_topic_100(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, length, width = _level_params(idx)
    return _oracle(seed, mod, length, width, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}
_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity=0):
    """Classify only stream-cell offsets that overflow signed int."""
    _mod, length, _width = _level_params(idx)
    for lane in range(length):
        offset = lane * 13 + (lane % 4) * 7
        raw = seed + offset
        if raw < -2147483648 or raw > 2147483647:
            return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_100(seed, idx, complexity)


def _delay_topic_100_stream_normalization(source, idx, complexity=0):
    """Add each stream-cell offset to the raw seed before reduction."""
    del complexity
    idx %= 1_000_000_000
    canonical = (
        "        unsigned raw = base + lane_thirteen;\n"
        "        raw += lane_four + lane_four + lane_four + lane_four;\n"
        "        raw += lane_four + lane_four + lane_four;\n"
        f"        stream[lane] = rh_reduce_{idx}(raw);\n"
    )
    if source.count(canonical) != 1:
        raise AssertionError("topic 100 stream construction drifted")
    return source.replace(
        canonical,
        "        int raw = seed;\n"
        "        raw += (int)lane_thirteen;\n"
        "        raw += (int)(lane_four + lane_four + lane_four + lane_four);\n"
        "        raw += (int)(lane_four + lane_four + lane_four);\n"
        f"        stream[lane] = rh_norm_{idx}(raw);\n",
        1,
    )


def _first_raw_physical_slot(seed, idx):
    """Return the first mutated stream slot before circular normalization."""
    mod, length, width = _level_params(idx)
    base = seed % mod
    stream = _initial_stream(base, mod, length)
    start = (base + width) % length
    power = _power(mod, width)
    rolling = _hash_window(stream, start, width, mod)
    state = (base + rolling + width) % mod
    outgoing = stream[start]
    incoming = stream[(start + width) % length]
    start = (start + 1) % length
    rolling = _roll_hash(rolling, outgoing, incoming, power, mod)
    value = (rolling + outgoing) % mod
    aux = (incoming + start + width) % mod
    first_op = _op_sequence(idx, _OPS, 4)[0]
    state = _apply_hash_op(first_op, state, value, aux, 0, mod)
    logical = (state + rolling) % width
    return start + logical


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify first circular slots that exceed the stream allocation."""
    _mod, length, _width = _level_params(idx)
    if _first_raw_physical_slot(seed, idx) >= length:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_100(seed, idx, complexity)


def _remove_topic_100_first_physical_bound(source, idx, complexity=0):
    """Heap-back the stream and remove only the first physical-slot bound."""
    del complexity
    public_idx = idx
    _mod, length, _width = _level_params(idx)
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = f"unsigned stream[RH_LEN_{idx}];"
    allocation = (
        f"unsigned *stream = malloc(sizeof(unsigned[{length}])); "
        "if (stream == NULL) return -1;")
    if source.count(declaration) != 1:
        raise AssertionError("topic 100 stream declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_bound = (
        f"while (physical_0 >= RH_LEN_{idx}) physical_0 -= RH_LEN_{idx};")
    if source.count(first_bound) != 1:
        raise AssertionError("topic 100 first physical-slot bound drifted")
    source = source.replace(first_bound, "", 1)
    function_marker = f"int f_{public_idx}(int seed)"
    prefix, marker, body = source.partition(function_marker)
    if not marker:
        raise AssertionError("topic 100 entry function drifted")
    body = body.replace(
        "return -1;", "{ free(stream); return -1; }")
    final_return = f"return (int)rh_reduce_{idx}(total);"
    if body.count(final_return) != 1:
        raise AssertionError("topic 100 final return drifted")
    body = body.replace(
        final_return, "free(stream); " + final_return, 1)
    return prefix + marker + body


def _topic_100_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, length, width = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    stream = _initial_stream(base, mod, length)
    start = (base + width) % length
    power = _power(mod, width)
    rolling = _hash_window(stream, start, width, mod)
    state = (base + rolling + width) % mod
    states = set()
    for pos, name in enumerate(seq):
        outgoing = stream[start]
        raw_incoming = start + width
        states.add("incoming_wrap" if raw_incoming >= length else "incoming_direct")
        incoming = stream[raw_incoming % length]
        states.add("outgoing_eq_incoming" if outgoing == incoming else "outgoing_ne_incoming")
        states.add("start_wrap" if start + 1 == length else "start_direct")
        start = (start + 1) % length
        rolling = _roll_hash(rolling, outgoing, incoming, power, mod)
        recomputed = _hash_window(stream, start, width, mod)
        states.add("hash_match" if rolling == recomputed else "hash_mismatch")
        states.add("hash_even" if rolling % 2 == 0 else "hash_odd")
        value = (rolling + outgoing) % mod
        aux = (incoming + start + width) % mod
        if name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "clip":
            states.add("clip_high" if value >= 7 + pos % 4 else "clip_low")
        prior = state
        state = _apply_hash_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        logical = (state + pos + rolling) % width
        states.add("logical_first" if logical == 0 else "logical_last" if logical + 1 == width else "logical_inner")
        raw_physical = start + logical
        if pos == 0:
            states.add(
                "first_physical_wrap"
                if raw_physical >= length
                else "first_physical_direct"
            )
        states.add("physical_wrap" if raw_physical >= length else "physical_direct")
        physical = raw_physical % length
        mode = (state + stream[physical] + pos) % 3
        states.add(("slot_add", "slot_sub", "slot_mix")[mode])
        before = stream[physical]
        if mode == 0:
            stream[physical] = (stream[physical] + state + 1) % mod
        elif mode == 1:
            stream[physical] = (stream[physical] + mod - state) % mod
        else:
            stream[physical] = (stream[physical] + outgoing + incoming + pos) % mod
        states.add("slot_changed" if stream[physical] != before else "slot_stable")
        rolling = _hash_window(stream, start, width, mod)
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod, _length, _width = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {seed: tuple(_topic_100_branch_states(seed, idx, level) for level in range(4)) for seed in candidates}
    output_map = {seed: tuple(_oracle_topic_100(seed, idx, level) for level in range(4)) for seed in candidates}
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
                    -candidates.index(seed),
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
    raise AssertionError("no eight-witness rolling-hash cover")


def _emit_code(idx, fn, mod, length, width, seq):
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
                "        next += state[0] + state[0] + value + aux + pos;\n"
            )
        elif name == "merge":
            operation_cases += "        next += value + value + aux + pos;\n"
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
            operation_cases += "        next = (state[0] ^ value) + aux + pos;\n"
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
                "        while (lane >= 4U) lane -= 4U;\n"
                "        unsigned threshold = 7U + lane;\n"
                "        next += aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + RH_MOD_{idx}; next -= threshold;\n"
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
                "        unsigned tail = state[0] + value + aux + pos;\n"
                f"        tail = rh_reduce_{idx}(tail);\n"
                "        next += value + aux + aux + tail;\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"

    operation_tags = ", ".join(
        f"{operation_ids[name]}U" for name in seq
    )
    return (
        f"#define RH_MOD_{idx} {mod}U\n#define RH_LEN_{idx} {length}U\n"
        f"#define RH_WIDTH_{idx} {width}U\n#define RH_STEPS_{idx} {len(seq)}U\n\n"
        f"static unsigned rh_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= RH_MOD_{idx}) value -= RH_MOD_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned rh_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    for (unsigned bit = 32U; bit > 0U; --bit) {\n"
        "        rem += rem + ((value >> (bit - 1U)) & 1U);\n"
        f"        if (rem >= RH_MOD_{idx}) rem -= RH_MOD_{idx};\n"
        "    }\n    return rem;\n}\n\n"
        f"static unsigned rh_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = rh_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = RH_MOD_{idx} - rem;\n"
        "    return rem;\n}\n\n"
        f"static unsigned rh_wrap_{idx}(unsigned value) {{\n"
        f"    while (value >= RH_LEN_{idx}) value -= RH_LEN_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned rh_scale_{idx}(unsigned value) {{\n"
        "    unsigned next = value + value + value + value + value;\n"
        f"    return rh_reduce_{idx}(next);\n"
        "}\n\n"
        f"static unsigned rh_product_{idx}(unsigned left, unsigned right) {{\n"
        "    unsigned product = 0U;\n"
        "    for (unsigned count = 0U; count < left; ++count) {\n"
        f"        product = rh_reduce_{idx}(product + right);\n"
        "    }\n    return product;\n}\n\n"
        f"static unsigned rh_hash_{idx}(const unsigned stream[RH_LEN_{idx}], unsigned start) {{\n"
        "    unsigned value = 0U;\n"
        f"    for (unsigned offset = 0U; offset < RH_WIDTH_{idx}; ++offset) {{\n"
        f"        unsigned physical = rh_wrap_{idx}(start + offset);\n"
        f"        value = rh_reduce_{idx}(rh_scale_{idx}(value) + stream[physical]);\n"
        "    }\n    return value;\n}\n\n"
        f"static unsigned rh_roll_{idx}(unsigned value, unsigned outgoing, unsigned incoming, unsigned power) {{\n"
        f"    unsigned removed = rh_product_{idx}(outgoing, power);\n"
        f"    unsigned trimmed = rh_reduce_{idx}(value + RH_MOD_{idx} - removed);\n"
        f"    return rh_reduce_{idx}(rh_scale_{idx}(trimmed) + incoming);\n"
        "}\n\n"
        f"static void rh_apply_{idx}(unsigned state[1], unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        "    unsigned next = state[0];\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n        return;\n    }\n"
        + f"    state[0] = rh_reduce_{idx}(next);\n"
        "}\n\n"
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = rh_norm_{idx}(seed);\n"
        f"    unsigned stream[RH_LEN_{idx}];\n"
        "    unsigned lane_thirteen = 0U, lane_four = 0U;\n"
        f"    for (unsigned lane = 0U; lane < RH_LEN_{idx}; ++lane) {{\n"
        "        unsigned raw = base + lane_thirteen;\n"
        "        raw += lane_four + lane_four + lane_four + lane_four;\n"
        "        raw += lane_four + lane_four + lane_four;\n"
        f"        stream[lane] = rh_reduce_{idx}(raw);\n"
        "        lane_thirteen += 13U;\n"
        "        ++lane_four; if (lane_four == 4U) lane_four = 0U;\n"
        "    }\n"
        f"    const unsigned operations[RH_STEPS_{idx}] = {{{operation_tags}}};\n"
        f"    unsigned start = rh_wrap_{idx}(base + RH_WIDTH_{idx});\n"
        "    unsigned power = 1U;\n"
        f"    for (unsigned i = 1U; i < RH_WIDTH_{idx}; ++i) power = rh_scale_{idx}(power);\n"
        f"    unsigned rolling = rh_hash_{idx}(stream, start);\n"
        f"    unsigned state[1] = {{rh_reduce_{idx}(base + rolling + RH_WIDTH_{idx})}};\n"
        "    unsigned checksum = 0U;\n"
        f"    for (unsigned pos = 0U; pos < RH_STEPS_{idx}; ++pos) {{\n"
        "        unsigned outgoing = stream[start];\n"
        f"        unsigned incoming_index = rh_wrap_{idx}(start + RH_WIDTH_{idx});\n"
        "        unsigned incoming = stream[incoming_index];\n"
        f"        ++start; if (start == RH_LEN_{idx}) start = 0U;\n"
        f"        rolling = rh_roll_{idx}(rolling, outgoing, incoming, power);\n"
        f"        if (rolling != rh_hash_{idx}(stream, start)) return -1;\n"
        f"        unsigned value = rh_reduce_{idx}(rolling + outgoing);\n"
        f"        unsigned aux = rh_reduce_{idx}(incoming + start + RH_WIDTH_{idx});\n"
        f"        rh_apply_{idx}(state, value, aux, pos, operations[pos]);\n"
        "        unsigned logical = state[0] + pos + rolling;\n"
        f"        while (logical >= RH_WIDTH_{idx}) logical -= RH_WIDTH_{idx};\n"
        "        unsigned physical;\n"
        "        if (pos == 0U) {\n"
        "            unsigned physical_0 = start + logical;\n"
        f"            while (physical_0 >= RH_LEN_{idx}) physical_0 -= RH_LEN_{idx};\n"
        "            physical = physical_0;\n"
        f"        }} else physical = rh_wrap_{idx}(start + logical);\n"
        "        unsigned mode = state[0] + stream[physical] + pos;\n"
        "        while (mode >= 3U) mode -= 3U;\n"
        "        unsigned update = stream[physical];\n"
        "        if (mode == 0U) update += state[0] + 1U;\n"
        f"        else if (mode == 1U) {{ update += RH_MOD_{idx}; update -= state[0]; }}\n"
        "        else update += outgoing + incoming + pos;\n"
        f"        stream[physical] = rh_reduce_{idx}(update);\n"
        f"        rolling = rh_hash_{idx}(stream, start);\n"
        "        unsigned next_checksum = checksum + state[0] + rolling;\n"
        "        next_checksum += outgoing + incoming + stream[physical] + start;\n"
        f"        checksum = rh_reduce_{idx}(next_checksum);\n"
        "    }\n"
        "    unsigned total = checksum + state[0] + rolling;\n"
        f"    for (unsigned i = 0U; i < RH_LEN_{idx}; ++i) {{\n"
        "        total += stream[i];\n"
        f"        total = rh_reduce_{idx}(total);\n"
        "    }\n"
        f"    return (int)rh_reduce_{idx}(total);\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions), "topic": _TOPIC}


def gen_topic_100_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_100(seed, idx, complexity),
                      discriminates_because="rolling-hash-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_100.gen_tests = gen_topic_100_tests


def gen_topic_100_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_100(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_100(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_100_first_physical_bound(
                                      code, idx, complexity)),
                              "signed_overflow": lambda code: (
                                  _delay_topic_100_stream_normalization(
                                      code, idx, complexity)),
                          },
                          oracle_mutation_hooks={
                              "missing_bounds_check": lambda seed: (
                                  _missing_bounds_witness_oracle(
                                      seed, idx, complexity)),
                              "signed_overflow": lambda seed: (
                                  _signed_overflow_witness_oracle(
                                      seed, idx, complexity)),
                          },
                          original_code=quad["code"], positive_quad=quad),
        applicable_modes=["off_by_one", "missing_bounds_check", "signed_overflow"],
        test_inputs=seeds, telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad)


family_topic_100.gen_negatives = gen_topic_100_negatives
