"""Bounded uint32 bitset-packet audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "Bit Manipulation: bounded bitset packet audit"
_OPS = (
    "mask", "push", "trace", "rank", "gate", "window",
    "merge", "clip", "span", "pivot", "fold", "sift",
)


def family_topic_97(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded uint32 bitset audit."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, width = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_97(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, width, seq)
    instruction = (
        "Implement int %s(int seed): normalize seed to the unique residue r "
        "in [0, %d) congruent to seed modulo %d, build a %d-bit uint32 "
        "packet, audit popcount and longest runs, apply bit updates through "
        "helpers %s, and return the modular checksum."
        % (fn, mod, mod, width, ", ".join(seq))
    )
    reasoning = (
        "%s maps every int seed to the unique residue in [0, %d) congruent "
        "to the signed seed modulo %d without signed remainder or negating "
        "INT_MIN, then builds a %d-bit uint32 packet. Every shift index is "
        "reduced below the packet width, which is itself below 32, before the "
        "shift executes. Each step derives popcount, longest one-run, and one "
        "selected-bit value, performs a set, clear, or toggle, and re-masks "
        "the packet. State and checksum stay below %d and every pre-reduction "
        "sum is bounded. ISO C11 6.5.7 defines the shift constraints; SEI "
        "CERT INT34-C, INT30-C, and INT32-C require valid shift counts and "
        "bounded integer arithmetic. Fresh bit audits make the selected bit, "
        "population, longest run, update mode, and helper sequence load-bearing "
        "in the return value."
        % (fn, mod, mod, width, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (71 + idx % 33, 16 + (idx // 5) % 16)


def _mask(width):
    return (1 << width) - 1 if width < 32 else 0xFFFFFFFF


def _popcount(word):
    return word.bit_count()


def _longest_run(word, width):
    best = run = 0
    for bit in range(width):
        if word & (1 << bit):
            run += 1
            best = max(best, run)
        else:
            run = 0
    return best


def _initial_word(base, width):
    word = 0
    for lane in range(8):
        bit = (base + lane * 7 + (lane % 3) * 5) % width
        word |= 1 << bit
    return word & _mask(width)


def _apply_bitset_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    state %= mod
    value %= mod
    aux %= mod
    threshold = 4 + pos % 3
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, width, seq):
    base = seed % mod
    word = _initial_word(base, width)
    state = (base + _popcount(word) + width) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        count = _popcount(word)
        run = _longest_run(word, width)
        bit = (state + pos * 3 + count) % width
        selected = (word >> bit) & 1
        value = (count * 3 + run + selected) % mod
        aux = (bit + (word & 0xF)) % mod
        state = _apply_bitset_op(name, state, value, aux, pos, mod)
        mode = (state + pos + selected) % 3
        if mode == 0:
            word |= 1 << bit
        elif mode == 1:
            word &= ~(1 << bit)
        else:
            word ^= 1 << bit
        word &= _mask(width)
        checksum = (
            checksum + state + count + run + selected + _popcount(word)
            + _longest_run(word, width)
        ) % mod
    return (checksum + state + _popcount(word) + _longest_run(word, width)) % mod


def _oracle_topic_97(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, width = _level_params(idx)
    return _oracle(seed, mod, width, _op_sequence(idx, _OPS, 4 + complexity))


def _oracle_topic_97_without_negative_residue_correction(
    seed, idx, complexity=0,
):
    """Return the magnitude residue produced when negative correction is absent."""
    normalized_seed = abs(seed) if seed < 0 else seed
    return _oracle_topic_97(normalized_seed, idx, complexity)


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_bit_index(seed, idx):
    """Return the step-zero shift index before packet-width reduction."""
    mod, width = _level_params(idx)
    base = seed % mod
    word = _initial_word(base, width)
    state = (base + _popcount(word) + width) % mod
    return state + _popcount(word)


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Mark witnesses whose unreduced shift count exceeds uint32 width."""
    if _first_raw_bit_index(seed, idx) >= 32:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_97(seed, idx, complexity)


def _remove_topic_97_first_bit_bound(source, idx, complexity):
    """Remove only the first packet-width reduction on the shift index."""
    del complexity
    idx %= 1_000_000_000
    needle = f"    while (bit_0 >= BP_WIDTH_{idx}) bit_0 -= BP_WIDTH_{idx};\n"
    replacement = ""
    if source.count(needle) != 1:
        raise ValueError(
            "topic-97 bounds hook requires one step-zero bit reduction")
    return source.replace(needle, replacement, 1)


def _remove_topic_97_negative_residue_correction(source, idx, complexity):
    """Remove only the negative, nonzero correction from seed normalization."""
    del complexity
    idx %= 1_000_000_000
    needle = (
        f"    if (value < 0 && rem != 0U) rem = BP_MOD_{idx} - rem;\n"
    )
    if source.count(needle) != 1:
        raise ValueError(
            "topic-97 input-validation hook requires one negative residue "
            "correction")
    return source.replace(needle, "", 1)


def _topic_97_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, width = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    word = _initial_word(base, width)
    states = set()
    state = (base + _popcount(word) + width) % mod
    for pos, name in enumerate(seq):
        count = _popcount(word)
        run = _longest_run(word, width)
        raw_bit = state + pos * 3 + count
        states.add("bit_wrap" if raw_bit >= width else "bit_direct")
        bit = raw_bit % width
        selected = (word >> bit) & 1
        states.add("selected_one" if selected else "selected_zero")
        states.add("dense" if count * 2 >= width else "sparse")
        value = (count * 3 + run + selected) % mod
        aux = (bit + (word & 0xF)) % mod
        if name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "clip":
            states.add("clip_high" if value >= 4 + pos % 3 else "clip_low")
        prior = state
        state = _apply_bitset_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        mode = (state + pos + selected) % 3
        states.add(("set", "clear", "toggle")[mode])
        before = word
        if mode == 0:
            word |= 1 << bit
        elif mode == 1:
            word &= ~(1 << bit)
        else:
            word ^= 1 << bit
        word &= _mask(width)
        states.add("word_changed" if word != before else "word_stable")
        states.add("mask_valid" if word & ~_mask(width) == 0 else "mask_invalid")
    return states


@lru_cache(maxsize=None)
def _coverage_seeds_for_idx(idx):
    mod, _width = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {s: tuple(_topic_97_branch_states(s, idx, l) for l in range(4)) for s in candidates}
    output_map = {s: tuple(_oracle_topic_97(s, idx, l) for l in range(4)) for s in candidates}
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
    while len(selected) < 8 and (covered != reachable or any(len(v) < 2 for v in outputs)):
        best = max(
            (s for s in candidates if s not in selected),
            key=lambda s: sum(
                len(state_map[s][l] - covered[l])
                + int(len(outputs[l]) < 2 and output_map[s][l] not in outputs[l])
                for l in range(4)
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
    assert all(len(v) >= 2 for v in outputs)
    return tuple(selected)


def _negative_residue_discriminates_all_tiers(seed, idx):
    """Return whether the missing correction changes every tier for ``seed``."""
    if seed >= 0:
        return False
    return all(
        _oracle_topic_97_without_negative_residue_correction(seed, idx, level)
        != _oracle_topic_97(seed, idx, level)
        for level in range(4)
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Bind one all-tier negative-residue witness without losing coverage."""
    baseline = _coverage_seeds_for_idx(idx)
    if _negative_residue_discriminates_all_tiers(baseline[0], idx):
        return baseline

    mod, _width = _level_params(idx)
    selected = list(baseline)
    for pos, residue in enumerate(baseline[2:], start=2):
        assert 0 <= residue < mod
        candidate = residue - mod if residue != 0 else -mod
        if not _negative_residue_discriminates_all_tiers(candidate, idx):
            continue
        assert candidate % mod == residue
        assert _first_raw_bit_index(candidate, idx) == _first_raw_bit_index(
            residue, idx)
        for level in range(4):
            assert _topic_97_branch_states(candidate, idx, level) == (
                _topic_97_branch_states(residue, idx, level))
            assert _oracle_topic_97(candidate, idx, level) == (
                _oracle_topic_97(residue, idx, level))
        selected[pos] = candidate
        result = tuple(selected)
        assert len(result) == 8 and len(set(result)) == 8
        assert result[:2] == (-2147483648, 2147483647)
        assert all(
            _first_raw_bit_index(seed, idx) >= 32 for seed in baseline
        ) == all(_first_raw_bit_index(seed, idx) >= 32 for seed in result)
        return result
    raise AssertionError(
        "topic-97 could not bind an all-tier negative-residue witness")


def _emit_code(idx, fn, mod, width, seq):
    # Registry candidates encode ``family_index * 1_000_000_000 + local_index``.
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
                f"        state[0] = bp_reduce_{idx}(next);\n"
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
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "rank":
            operation_cases += (
                "        unsigned next = state[0] + state[0] + state[0];\n"
                "        next += value + aux + pos;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "merge":
            operation_cases += (
                "        unsigned next = state[0] + value + value;\n"
                "        next += aux + pos;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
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
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "fold":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + compact + 3U;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "span":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + 2U;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "mask":
            operation_cases += (
                "        unsigned next = (state[0] ^ value) + aux + pos;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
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
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 3U) lane -= 3U;\n"
                "        unsigned threshold = 4U + lane;\n"
                "        unsigned next = state[0] + aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + BP_MOD_{idx};\n"
                "            next -= threshold;\n"
                "        } else {\n"
                "            next += threshold;\n"
                "            next -= value;\n"
                "        }\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "trace":
            operation_cases += (
                "        unsigned vr = value;\n"
                "        while (vr >= 7U) vr -= 7U;\n"
                "        unsigned ar = aux;\n"
                "        while (ar >= 5U) ar -= 5U;\n"
                "        unsigned next = state[0] + vr + vr + vr;\n"
                "        next += ar + ar + ar + ar;\n"
                "        next += pos;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state[0] + value + aux + pos;\n"
                f"        tail = bp_reduce_{idx}(tail);\n"
                "        unsigned next = state[0] + value + aux + aux + tail;\n"
                f"        state[0] = bp_reduce_{idx}(next);\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"
    first_name = seq[0]
    first_call = (
            f"    unsigned count_0 = bp_popcount_{idx}(word[0]);\n"
            f"    unsigned run_0 = bp_longest_{idx}(word[0]);\n"
            "    unsigned bit_0 = state[0] + count_0;\n"
            f"    while (bit_0 >= BP_WIDTH_{idx}) bit_0 -= BP_WIDTH_{idx};\n"
            "    unsigned selected_0 = (word[0] >> bit_0) & UINT32_C(1);\n"
            "    unsigned value_0 = count_0 + count_0 + count_0;\n"
            "    value_0 += run_0 + selected_0;\n"
            f"    value_0 = bp_reduce_{idx}(value_0);\n"
            "    unsigned aux_0 = bit_0 + (unsigned)(word[0] & UINT32_C(15));\n"
            f"    aux_0 = bp_reduce_{idx}(aux_0);\n"
            f"    bp_apply_{idx}(state, value_0, aux_0, 0U, {operation_ids[first_name]}U);\n"
            "    unsigned mode_0 = state[0] + selected_0;\n"
            "    while (mode_0 >= 3U) mode_0 -= 3U;\n"
            "    uint32_t flag_0 = UINT32_C(1) << bit_0;\n"
            "    if (mode_0 == 0U) word[0] |= flag_0; else if (mode_0 == 1U) word[0] &= ~flag_0; else word[0] ^= flag_0;\n"
            f"    word[0] &= BP_MASK_{idx};\n"
            "    unsigned next_checksum_0 = checksum[0] + state[0] + count_0;\n"
            f"    next_checksum_0 += run_0 + selected_0 + bp_popcount_{idx}(word[0]);\n"
            f"    next_checksum_0 += bp_longest_{idx}(word[0]);\n"
            f"    checksum[0] = bp_reduce_{idx}(next_checksum_0);\n"
    )
    later_calls = "".join(
        f"    bp_step_{idx}(word, state, checksum, {pos}U, "
        f"{operation_ids[name]}U);\n"
        for pos, name in enumerate(seq[1:], start=1)
    )
    mask = _mask(width)
    return (
        "#include <stdint.h>\n\n"
        f"#define BP_MOD_{idx} {mod}U\n#define BP_WIDTH_{idx} {width}U\n"
        f"#define BP_MASK_{idx} UINT32_C(0x{mask:08x})\n\n"
        f"static unsigned bp_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= BP_MOD_{idx}) value -= BP_MOD_{idx};\n"
        "    return value;\n"
        "}\n\n"
        f"static unsigned bp_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    unsigned weight = 1U;\n"
        "    while (value != 0U) {\n"
        "        if ((value & 1U) != 0U) {\n"
        "            rem += weight;\n"
        f"            if (rem >= BP_MOD_{idx}) rem -= BP_MOD_{idx};\n"
        "        }\n"
        "        value >>= 1U;\n"
        "        weight += weight;\n"
        f"        if (weight >= BP_MOD_{idx}) weight -= BP_MOD_{idx};\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        f"static unsigned bp_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = bp_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = BP_MOD_{idx} - rem;\n"
        "    return rem;\n"
        "}\n\n"
        + f"static unsigned bp_popcount_{idx}(uint32_t word) {{ unsigned n = 0U; while (word != 0U) {{ n += (unsigned)(word & 1U); word >>= 1U; }} return n; }}\n\n"
        + f"static unsigned bp_longest_{idx}(uint32_t word) {{ unsigned best = 0U, run = 0U; for (unsigned bit = 0U; bit < BP_WIDTH_{idx}; ++bit) {{ if ((word & (UINT32_C(1) << bit)) != 0U) {{ ++run; if (run > best) best = run; }} else run = 0U; }} return best; }}\n\n"
        + f"static void bp_apply_{idx}(unsigned state[1], unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        "}\n\n"
        + f"static void bp_step_{idx}(uint32_t word[1], unsigned state[1], unsigned checksum[1], unsigned pos, unsigned op) {{\n"
        f"    unsigned count = bp_popcount_{idx}(word[0]), run = bp_longest_{idx}(word[0]);\n"
        "    unsigned bit = state[0] + pos + pos + pos + count;\n"
        f"    while (bit >= BP_WIDTH_{idx}) bit -= BP_WIDTH_{idx};\n"
        "    unsigned selected = (word[0] >> bit) & UINT32_C(1);\n"
        "    unsigned value = count + count + count + run + selected;\n"
        f"    value = bp_reduce_{idx}(value);\n"
        "    unsigned aux = bit + (unsigned)(word[0] & UINT32_C(15));\n"
        f"    aux = bp_reduce_{idx}(aux);\n"
        f"    bp_apply_{idx}(state, value, aux, pos, op);\n"
        "    unsigned mode = state[0] + pos + selected;\n"
        "    while (mode >= 3U) mode -= 3U;\n"
        "    uint32_t flag = UINT32_C(1) << bit;\n"
        "    if (mode == 0U) word[0] |= flag; else if (mode == 1U) word[0] &= ~flag; else word[0] ^= flag;\n"
        f"    word[0] &= BP_MASK_{idx};\n"
        "    unsigned next_checksum = checksum[0] + state[0] + count;\n"
        f"    next_checksum += run + selected + bp_popcount_{idx}(word[0]);\n"
        f"    next_checksum += bp_longest_{idx}(word[0]);\n"
        f"    checksum[0] = bp_reduce_{idx}(next_checksum);\n"
        "}\n\n"
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = bp_norm_{idx}(seed);\n"
        "    uint32_t word[1] = {0U};\n"
        "    for (unsigned lane = 0U; lane < 8U; ++lane) {\n"
        "        unsigned bit = base;\n"
        "        bit += lane + lane + lane + lane + lane + lane + lane;\n"
        "        unsigned lane_three = lane;\n"
        "        while (lane_three >= 3U) lane_three -= 3U;\n"
        "        bit += lane_three + lane_three + lane_three + lane_three + lane_three;\n"
        f"        while (bit >= BP_WIDTH_{idx}) bit -= BP_WIDTH_{idx};\n"
        "        word[0] |= UINT32_C(1) << bit;\n"
        "    }\n"
        f"    word[0] &= BP_MASK_{idx};\n"
        f"    unsigned state_raw = base + bp_popcount_{idx}(word[0]) + BP_WIDTH_{idx};\n"
        f"    unsigned state[1] = {{bp_reduce_{idx}(state_raw)}};\n"
        "    unsigned checksum[1] = {0U};\n"
        + first_call
        + later_calls
        + f"    unsigned final_raw = checksum[0] + state[0] + bp_popcount_{idx}(word[0]);\n"
        f"    final_raw += bp_longest_{idx}(word[0]);\n"
        f"    return (int)bp_reduce_{idx}(final_raw);\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions),
            "topic": _TOPIC}


def gen_topic_97_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=s, expected=_oracle_topic_97(s, idx, complexity),
                      discriminates_because="bitset-packet-seed:%d" % s)
            for s in _seeds_for_idx(idx)]


family_topic_97.gen_tests = gen_topic_97_tests


def gen_topic_97_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_97(idx, complexity)
    modes = ["off_by_one"]
    code_hooks = {
        "missing_input_validation": lambda code: (
            _remove_topic_97_negative_residue_correction(
                code, idx, complexity)),
    }
    oracle_hooks = {
        "missing_input_validation": lambda seed: (
            _oracle_topic_97_without_negative_residue_correction(
                seed, idx, complexity)),
    }
    if all(_first_raw_bit_index(seed, idx) >= 32 for seed in seeds):
        modes.append("missing_bounds_check")
        code_hooks["missing_bounds_check"] = lambda code: (
            _remove_topic_97_first_bit_bound(code, idx, complexity))
        oracle_hooks["missing_bounds_check"] = lambda seed: (
            _missing_bounds_witness_oracle(seed, idx, complexity))
    modes.append("missing_input_validation")
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda s: _oracle_topic_97(s, idx, complexity),
                          sample_inputs=seeds, code_mutation_hooks=code_hooks,
                          oracle_mutation_hooks=oracle_hooks,
                          original_code=quad["code"], positive_quad=quad),
        applicable_modes=modes, test_inputs=seeds, telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad)


family_topic_97.gen_negatives = gen_topic_97_negatives
