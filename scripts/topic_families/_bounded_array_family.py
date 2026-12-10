"""Shared emitter for bounded array-state strict-C novelty families."""


def make_bounded_array_family(
    idx,
    complexity,
    *,
    topic,
    prefix,
    domain,
    ops,
    seeds,
    base_mod,
    mod_span,
    len_base,
    len_span,
):
    """Return one strict-C quadruplet with structural helper-sequence variety."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod = base_mod + (idx % mod_span)
    item_count = len_base + ((idx // 5) % len_span)
    seq = _op_sequence(idx, ops, 4 + complexity)
    exps = [_oracle(seed, mod, item_count, seq) for seed in seeds]
    code = _emit_code(idx, fn, prefix, mod, item_count, seq)
    reasoning = _reasoning(idx, topic, prefix, domain, mod, item_count, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build a "
        "%d-item bounded %s state, apply helpers %s, and return the modular "
        "audit checksum."
        % (fn, mod, item_count, domain, ", ".join(seq))
    )
    return _pack(fn, code, reasoning, instruction, topic, seeds, exps)


def _op_sequence(idx, ops, length):
    x = idx
    seq = []
    for pos in range(length):
        seq.append(ops[(x + pos * 7) % len(ops)])
        x //= len(ops)
    return seq


def _norm(x, mod):
    return ((x % mod) + mod) % mod


def _apply_op(name, state, value, aux, pos, mod):
    state = _norm(state, mod)
    value = _norm(value, mod)
    aux = _norm(aux, mod)
    pos = _norm(pos, mod)
    if name == "push":
        return (state + value + aux + pos + 3) % mod
    if name == "sift":
        if value < aux:
            return (state + aux - value + pos + 5) % mod
        return (state + value - aux + pos + 7) % mod
    if name == "rank":
        return ((state * 3) % mod + value + aux + pos) % mod
    if name == "merge":
        slots = [state, value, (aux + pos) % mod]
        return (slots[0] + 2 * slots[1] + slots[2]) % mod
    if name == "gate":
        branch = (state + value + aux + pos) % 4
        if branch == 0:
            return (value + pos + 11) % mod
        if branch == 1:
            return (state + aux + 13) % mod
        if branch == 2:
            return (state + value + 17) % mod
        return (state + value + aux + 19) % mod
    if name == "fold":
        acc = state
        for j in range(3):
            acc = (acc + value + aux + pos + j) % mod
        return acc
    if name == "span":
        acc = state
        j = 0
        while j < 2:
            acc = (acc + value + aux + pos + j * 2) % mod
            j += 1
        return acc
    if name == "mask":
        return ((state ^ value) + aux + pos) % mod
    if name == "pivot":
        bucket = (state + value + pos) % 5
        if bucket == 0:
            return (aux + 23) % mod
        if bucket == 1:
            return (state + value + 29) % mod
        if bucket == 2:
            return (state + aux + 31) % mod
        if bucket == 3:
            return (value + aux + 37) % mod
        return (state + value + aux + 41) % mod
    if name == "clip":
        threshold = (mod // 2) + (pos % 3)
        if value >= threshold:
            return (state + value + aux - threshold + mod) % mod
        return (state + threshold - value + aux) % mod
    if name == "trace":
        return (state + (value % 7) * 3 + (aux % 5) * 4 + pos) % mod
    if name == "window":
        window = [state, value, aux, (state + value + aux + pos) % mod]
        return (window[0] + window[1] + 2 * window[2] + window[3]) % mod
    raise ValueError(name)


def _oracle(seed, mod, item_count, seq):
    base = _norm(seed, mod)
    values = [(base + i * 6 + (i % 4) * 5) % mod for i in range(item_count)]
    auxes = [(base + i * 3 + (i % 3) * 7) % mod for i in range(item_count)]
    state = (base + values[0] + item_count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        slot = (state + pos * 2 + auxes[pos % item_count]) % item_count
        value = values[slot]
        aux = auxes[(slot + pos + 1) % item_count]
        state = _apply_op(name, state, value, aux, pos, mod)
        values[slot] = (value + state + pos) % mod
        auxes[(slot + pos + 1) % item_count] = (aux + state + value + pos) % mod
        checksum = (checksum + state + value + aux + slot) % mod
    return (checksum + state + values[state % item_count]) % mod


def _emit_code(idx, fn, prefix, mod, item_count, seq):
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    helpers = "".join(_HELPERS[name](idx, prefix) for name in used)
    calls = []
    for pos, name in enumerate(seq):
        calls.append(
            "    slot = (state + %dU + auxes[%d]) %% %dU;\n"
            "    value = values[slot];\n"
            "    aux = auxes[(slot + %dU + 1U) %% %dU];\n"
            "    unsigned call_state_%d = state;\n"
            "    unsigned call_value_%d = value;\n"
            "    unsigned call_aux_%d = aux;\n"
            "    state = %s_%s_%d(call_state_%d, call_value_%d, "
            "call_aux_%d, %dU);\n"
            "    unsigned next_value_%d = value;\n"
            "    next_value_%d += state;\n"
            "    next_value_%d += %dU;\n"
            "    values[slot] = %s_norm_%d(next_value_%d);\n"
            "    unsigned next_aux_%d = aux;\n"
            "    next_aux_%d += state;\n"
            "    next_aux_%d += value;\n"
            "    next_aux_%d += %dU;\n"
            "    auxes[(slot + %dU + 1U) %% %dU] = %s_norm_%d(next_aux_%d);\n"
            "    unsigned next_checksum_%d = checksum;\n"
            "    next_checksum_%d += state;\n"
            "    next_checksum_%d += value;\n"
            "    next_checksum_%d += aux;\n"
            "    next_checksum_%d += slot;\n"
            "    checksum = %s_norm_%d(next_checksum_%d);\n"
            % (
                pos * 2, pos % item_count, item_count, pos, item_count,
                pos, pos, pos, prefix, name, idx, pos, pos, pos, pos,
                pos, pos, pos, pos, prefix, idx, pos,
                pos, pos, pos, pos, pos, pos, item_count,
                prefix, idx, pos,
                pos, pos, pos, pos, pos, prefix, idx, pos,
            )
        )
    return (
        "#include <stddef.h>\n\n"
        "#define %s_MOD_%d %dU\n\n" % (prefix.upper(), idx, mod)
        + "static unsigned %s_norm_%d(unsigned x) {\n" % (prefix, idx)
        + "    return x %% %s_MOD_%d;\n" % (prefix.upper(), idx)
        + "}\n\n"
        + helpers
        + "int %s(int seed) {\n" % fn
        + "    int seed_rem = seed %% %d;\n" % mod
        + "    unsigned base = ((unsigned)seed_rem + %dU) %% %dU;\n" % (mod, mod)
        + "    unsigned values[%d];\n" % item_count
        + "    unsigned auxes[%d];\n" % item_count
        + "    for (size_t i = 0; i < %d; ++i) {\n" % item_count
        + "        unsigned value_raw = base;\n"
        + "        value_raw += (unsigned)i * 6U;\n"
        + "        value_raw += ((unsigned)i % 4U) * 5U;\n"
        + "        values[i] = %s_norm_%d(value_raw);\n" % (prefix, idx)
        + "        unsigned aux_raw = base;\n"
        + "        aux_raw += (unsigned)i * 3U;\n"
        + "        aux_raw += ((unsigned)i % 3U) * 7U;\n"
        + "        auxes[i] = %s_norm_%d(aux_raw);\n" % (prefix, idx)
        + "    }\n"
        + "    unsigned state_raw = base;\n"
        + "    state_raw += values[0];\n"
        + "    state_raw += %dU;\n" % item_count
        + "    unsigned state = %s_norm_%d(state_raw);\n" % (prefix, idx)
        + "    unsigned checksum = 0U;\n"
        + "    unsigned slot = 0U;\n"
        + "    unsigned value = 0U;\n"
        + "    unsigned aux = 0U;\n"
        + "".join(calls)
        + "    unsigned final_raw = checksum;\n"
        + "    final_raw += state;\n"
        + "    final_raw += values[(size_t)state %% %dU];\n" % item_count
        + "    return (int)%s_norm_%d(final_raw);\n" % (prefix, idx)
        + "}\n"
    )


def _reasoning(idx, topic, prefix, domain, mod, item_count, seq):
    return (
        "f_%d audits %s for %s with %d bounded items. The seed is first reduced "
        "by floored modulo under %s_MOD=%d, every array entry and state update is "
        "reduced back into [0,%d), and the helpers (%s) use only bounded array "
        "subscripting, fixed tiny loops, switch/if control flow, and small "
        "arithmetic. ISO C11 6.5.2.1 defines array subscripting, 6.5.5 defines "
        "the remainder reductions, and 6.8.4.2/6.8.5 define the branch and loop "
        "control flow. Per SEI CERT INT30-C/INT32-C, signed overflow is not "
        "reachable because operands remain below %d before each reduction. The "
        "return value depends on the evolving arrays and helper sequence, so a "
        "constant-return implementation fails the testbench."
        % (
            idx, topic, domain, item_count, prefix.upper(), mod, mod,
            ", ".join(seq), mod,
        )
    )


def _pack(fn, code, reasoning, instruction, topic, seeds, exps):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, seed, exp)
        for seed, exp in zip(seeds, exps)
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
        "topic": topic,
    }


def _h_push(idx, prefix):
    return _helper(
        idx, prefix, "push",
        "    return %s_norm_%d(state + value + aux + pos + 3);\n" % (prefix, idx),
    )


def _h_sift(idx, prefix):
    return _helper(
        idx, prefix, "sift",
        "    if (value < aux) {\n"
        "        return %s_norm_%d(state + aux - value + pos + 5);\n"
        "    }\n"
        "    return %s_norm_%d(state + value - aux + pos + 7);\n"
        % (prefix, idx, prefix, idx),
    )


def _h_rank(idx, prefix):
    return _helper(
        idx, prefix, "rank",
        "    unsigned ranked = state;\n"
        "    ranked += state;\n"
        "    ranked += state;\n"
        "    ranked += value;\n"
        "    ranked += aux;\n"
        "    ranked += pos;\n"
        "    /* Bounded inputs require at most five reductions. */\n"
        "    while (ranked >= %s_MOD_%d) {\n"
        "        ranked -= %s_MOD_%d;\n"
        "    }\n"
        "    return ranked;\n"
        % (
            prefix.upper(), idx, prefix.upper(), idx,
        ),
    )


def _h_merge(idx, prefix):
    return _helper(
        idx, prefix, "merge",
        "    unsigned slots[3];\n"
        "    slots[0] = %s_norm_%d(state);\n"
        "    slots[1] = %s_norm_%d(value);\n"
        "    unsigned a = aux %% %s_MOD_%d;\n"
        "    unsigned p = pos %% %s_MOD_%d;\n"
        "    slots[2] = %s_norm_%d(a + p);\n"
        "    return %s_norm_%d(slots[0] + slots[1] + slots[1] + slots[2]);\n"
        % (
            prefix, idx, prefix, idx, prefix.upper(), idx,
            prefix.upper(), idx, prefix, idx,
            prefix, idx,
        ),
    )


def _h_gate(idx, prefix):
    return _helper(
        idx, prefix, "gate",
        "    switch ((state + value + aux + pos) %% 4) {\n"
        "    case 0: return %s_norm_%d(value + pos + 11);\n"
        "    case 1: return %s_norm_%d(state + aux + 13);\n"
        "    case 2: return %s_norm_%d(state + value + 17);\n"
        "    default: return %s_norm_%d(state + value + aux + 19);\n"
        "    }\n"
        % (prefix, idx, prefix, idx, prefix, idx, prefix, idx),
    )


def _h_fold(idx, prefix):
    return _helper(
        idx, prefix, "fold",
        "    unsigned acc = state;\n"
        "    for (unsigned j = 0U; j < 3U; ++j) {\n"
        "        acc = %s_norm_%d(acc + value + aux + pos + j);\n"
        "    }\n"
        "    return acc;\n" % (prefix, idx),
    )


def _h_span(idx, prefix):
    return _helper(
        idx, prefix, "span",
        "    unsigned acc = state;\n"
        "    unsigned j = 0U;\n"
        "    while (j < 2U) {\n"
        "        acc = %s_norm_%d(acc + value + aux + pos + j * 2);\n"
        "        ++j;\n"
        "    }\n"
        "    return acc;\n" % (prefix, idx),
    )


def _h_mask(idx, prefix):
    return _helper(
        idx, prefix, "mask",
        "    return %s_norm_%d((state ^ value) + aux + pos);\n" % (prefix, idx),
    )


def _h_pivot(idx, prefix):
    return _helper(
        idx, prefix, "pivot",
        "    switch ((state + value + pos) %% 5) {\n"
        "    case 0: return %s_norm_%d(aux + 23);\n"
        "    case 1: return %s_norm_%d(state + value + 29);\n"
        "    case 2: return %s_norm_%d(state + aux + 31);\n"
        "    case 3: return %s_norm_%d(value + aux + 37);\n"
        "    default: return %s_norm_%d(state + value + aux + 41);\n"
        "    }\n"
        % (prefix, idx, prefix, idx, prefix, idx, prefix, idx, prefix, idx),
    )


def _h_clip(idx, prefix):
    return _helper(
        idx, prefix, "clip",
        "    unsigned threshold = (%s_MOD_%d / 2U) + (pos %% 3U);\n"
        "    if (value >= threshold) {\n"
        "        return %s_norm_%d(state + value + aux - threshold + %s_MOD_%d);\n"
        "    }\n"
        "    return %s_norm_%d(state + threshold - value + aux);\n"
        % (prefix.upper(), idx, prefix, idx, prefix.upper(), idx, prefix, idx),
    )


def _h_trace(idx, prefix):
    return _helper(
        idx, prefix, "trace",
        "    unsigned vr = value %% 7U;\n"
        "    unsigned ar = aux %% 5U;\n"
        "    unsigned vw = vr + vr + vr;\n"
        "    unsigned aw = ar + ar + ar + ar;\n"
        "    unsigned s = state %% %s_MOD_%d;\n"
        "    unsigned v = vw %% %s_MOD_%d;\n"
        "    unsigned a = aw %% %s_MOD_%d;\n"
        "    unsigned p = pos %% %s_MOD_%d;\n"
        "    return %s_norm_%d(s + v + a + p);\n"
        % (
            prefix.upper(), idx, prefix.upper(), idx,
            prefix.upper(), idx, prefix.upper(), idx, prefix, idx,
        ),
    )


def _h_window(idx, prefix):
    return _helper(
        idx, prefix, "window",
        "    unsigned window[4];\n"
        "    window[0] = %s_norm_%d(state);\n"
        "    window[1] = %s_norm_%d(value);\n"
        "    window[2] = %s_norm_%d(aux);\n"
        "    unsigned p = pos %% %s_MOD_%d;\n"
        "    window[3] = %s_norm_%d(window[0] + window[1] + window[2] +\n"
        "                            p);\n"
        "    return %s_norm_%d(window[0] + window[1] + window[2] +\n"
        "                      window[2] + window[3]);\n"
        % (
            prefix, idx, prefix, idx, prefix, idx, prefix.upper(), idx,
            prefix, idx,
            prefix, idx,
        ),
    )


def _helper(idx, prefix, name, body):
    return (
        "static unsigned %s_%s_%d(unsigned state, unsigned value, "
        "unsigned aux, unsigned pos) {\n"
        % (prefix, name, idx)
        + body
        + "}\n\n"
    )


_HELPERS = {
    "push": _h_push,
    "sift": _h_sift,
    "rank": _h_rank,
    "merge": _h_merge,
    "gate": _h_gate,
    "fold": _h_fold,
    "span": _h_span,
    "mask": _h_mask,
    "pivot": _h_pivot,
    "clip": _h_clip,
    "trace": _h_trace,
    "window": _h_window,
}
