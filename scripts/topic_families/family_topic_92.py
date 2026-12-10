"""Bounded table-driven token decoder family.

This family adds a second non-composition source of structural novelty under the
normalized-code-skeleton duplicate bar. It emits small parser-like decoders:
the entry function builds a bounded token stream and dispatches through a
per-sample sequence of decoder helpers. The helper set, order, table length, and
stream length vary with ``idx`` so novelty is structural, not just constant
renaming.

All arithmetic is kept below a small modulus after reducing ``seed``. The code
uses integer tokens instead of C ``char`` classification to avoid locale and
signed-char ambiguity while preserving parser/control-flow shape.
"""

from functools import lru_cache

_TOPIC = "Parser Logic: bounded table-driven token decoder audit"

_OPS = (
    "emit",
    "shift",
    "gate",
    "pair",
    "fold",
    "rank",
    "span",
    "mix",
    "bucket",
    "mask",
    "toggle",
    "window",
)

def family_topic_92(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded table decoder."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, stream_len, table_len = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    table = _table(idx, mod, table_len)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_92(seed, idx, complexity) for seed in seeds]

    code = _emit_code(idx, fn, mod, stream_len, table, seq)
    reasoning = _reasoning(idx, mod, stream_len, table_len, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build a "
        "%d-token bounded stream, classify each selected token through a "
        "%d-entry decode table, and apply decoder helpers %s. Return the "
        "bounded decoder checksum."
        % (fn, mod, stream_len, table_len, ", ".join(seq))
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (47 + idx % 43, 6 + (idx // 5) % 5, 4 + (idx // 11) % 4)


def _op_sequence(idx, length):
    x = idx
    seq = []
    for pos in range(length):
        seq.append(_OPS[(x + pos * 7) % len(_OPS)])
        x //= len(_OPS)
    return seq


def _table(idx, mod, table_len):
    return [
        (idx // (i + 3) + i * 9 + 5) % mod
        for i in range(table_len)
    ]


def _norm(x, mod):
    return ((x % mod) + mod) % mod


def _apply_op(name, state, token, pos, mod):
    state = _norm(state, mod)
    token = _norm(token, mod)
    pos = _norm(pos, mod)
    if name == "emit":
        return (state + token + pos + 1) % mod
    if name == "shift":
        if token % 3 == 0:
            return (state + pos + 5) % mod
        return (state + token * 2 + 3) % mod
    if name == "gate":
        branch = (state + token) % 4
        if branch == 0:
            return (token + pos + 7) % mod
        if branch == 1:
            return (state + token + 11) % mod
        if branch == 2:
            return (state + pos + 13) % mod
        return (state + token + pos + 17) % mod
    if name == "pair":
        pair = [state, (token + pos) % mod]
        return (pair[0] + 2 * pair[1] + 3) % mod
    if name == "fold":
        acc = state
        for j in range(3):
            acc = (acc + token + pos + j) % mod
        return acc
    if name == "rank":
        if token < state:
            return (state - token + pos + 19) % mod
        if token == state:
            return (state + pos + 23) % mod
        return (token - state + pos + 29) % mod
    if name == "span":
        acc = state
        j = 0
        while j < 2:
            acc = (acc + token + pos + j * 2) % mod
            j += 1
        return acc
    if name == "mix":
        return ((state ^ token) + pos + 31) % mod
    if name == "bucket":
        bucket = (token + pos) % 5
        if bucket == 0:
            return (state + 2) % mod
        if bucket == 1:
            return (state + token + 3) % mod
        if bucket == 2:
            return (token + pos + 5) % mod
        if bucket == 3:
            return (state + pos + 7) % mod
        return (state + token + pos + 11) % mod
    if name == "mask":
        flags = [state % 2, token % 2, pos % 2]
        return (state + token + flags[0] * 3 + flags[1] * 5 + flags[2] * 7) % mod
    if name == "toggle":
        if (state + pos) % 2:
            return (state + token + 37) % mod
        return (state + pos + 41) % mod
    if name == "window":
        window = [state, token, (state + token + pos) % mod]
        return (window[0] + window[1] * 2 + window[2]) % mod
    raise ValueError(name)


def _oracle(seed, mod, stream_len, table, seq):
    base = _norm(seed, mod)
    stream = [
        (base + i * 5 + (i % 4) * 7) % mod
        for i in range(stream_len)
    ]
    state = (base + table[base % len(table)]) % mod
    checksum = 0
    token = 0
    for pos, name in enumerate(seq):
        token = stream[(pos * 2 + state + table[pos % len(table)]) % stream_len]
        token = (token + table[(token + pos) % len(table)]) % mod
        state = _apply_op(name, state, token, pos, mod)
        checksum = (checksum + state + token + table[pos % len(table)]) % mod
    return (checksum + state + stream[state % stream_len]) % mod


def _oracle_topic_92(seed, idx, complexity=0):
    """Canonical table-decoder oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, stream_len, table_len = _level_params(idx)
    table = _table(idx, mod, table_len)
    return _oracle(seed, mod, stream_len, table, _op_sequence(idx, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_selection(seed, idx):
    """Return the first stream index before its stream-length reduction."""
    mod, _stream_len, table_len = _level_params(idx)
    table = _table(idx, mod, table_len)
    base = _norm(seed, mod)
    state = (base + table[base % table_len]) % mod
    return state + table[0]


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify witnesses whose unbounded first stream selection is invalid."""
    _mod, stream_len, _table_len = _level_params(idx)
    if _first_raw_selection(seed, idx) >= stream_len:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_92(seed, idx, complexity)


def _remove_topic_92_first_selection_bound(source, idx, complexity=0):
    """Heap-back the stream and remove only its first selection reduction."""
    del complexity
    _mod, stream_len, _table_len = _level_params(idx)
    source = source.replace(
        "#include <stddef.h>\n",
        "#include <stddef.h>\n#include <stdlib.h>\n",
        1,
    )
    declaration = "    int stream[%d];\n" % stream_len
    allocation = (
        "    int *stream = malloc(sizeof(int[%d]));\n"
        "    if (stream == NULL) return -1;\n" % stream_len
    )
    if declaration not in source:
        raise AssertionError("topic 92 stream declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_bound = (
        "    /* First stream bound remains the explicit mutation surface. */\n"
        "    while (selection_index >= %dU) {\n"
        "        selection_index -= %dU;\n"
        "    }\n" % (stream_len, stream_len)
    )
    if source.count(first_bound) != 1:
        raise AssertionError("topic 92 first selection bound drifted")
    source = source.replace(
        first_bound,
        "    /* First stream bound intentionally omitted. */\n",
        1,
    )
    final_return = "    return (int)result;\n"
    if final_return not in source:
        raise AssertionError("topic 92 final return drifted")
    return source.replace(
        final_return, "    free(stream);\n" + final_return, 1)


def _topic_92_branch_states(seed, idx, complexity):
    """Observable selection, reduction, and decoder-helper branch states."""
    complexity = max(0, min(int(complexity), 3))
    mod, stream_len, table_len = _level_params(idx)
    table = _table(idx, mod, table_len)
    seq = _op_sequence(idx, 4 + complexity)
    base = _norm(seed, mod)
    stream = [
        (base + i * 5 + (i % 4) * 7) % mod
        for i in range(stream_len)
    ]
    state = (base + table[base % table_len]) % mod
    states = set()
    for pos, name in enumerate(seq):
        raw_selection = pos * 2 + state + table[pos % table_len]
        states.add(
            "selection_wrap" if raw_selection >= stream_len
            else "selection_direct"
        )
        token = stream[raw_selection % stream_len]
        raw_table_index = token + pos
        states.add(
            "table_wrap" if raw_table_index >= table_len
            else "table_direct"
        )
        raw_token = token + table[raw_table_index % table_len]
        states.add("token_wrap" if raw_token >= mod else "token_no_wrap")
        token = raw_token % mod
        if name == "shift":
            states.add("shift_div3" if token % 3 == 0 else "shift_other")
        elif name == "gate":
            states.add("gate_%d" % ((state + token) % 4))
        elif name == "rank":
            states.add(
                "rank_lt" if token < state else
                "rank_eq" if token == state else
                "rank_gt"
            )
        elif name == "bucket":
            states.add("bucket_%d" % ((token + pos) % 5))
        elif name == "mask":
            states.add("mask_state_odd" if state % 2 else "mask_state_even")
            states.add("mask_token_odd" if token % 2 else "mask_token_even")
        elif name == "toggle":
            states.add("toggle_odd" if (state + pos) % 2 else "toggle_even")
        prior = state
        state = _apply_op(name, state, token, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering every reachable residue-domain state."""
    mod, _stream_len, _table_len = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(_topic_92_branch_states(seed, idx, level))
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(_topic_92_branch_states(seed, idx, level))
            outputs[level].add(_oracle_topic_92(seed, idx, level))
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(_topic_92_branch_states(seed, idx, level) - covered[level])
                + int(
                    len(outputs[level]) < 2
                    and _oracle_topic_92(seed, idx, level) not in outputs[level]
                )
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(_topic_92_branch_states(best, idx, level))
            outputs[level].add(_oracle_topic_92(best, idx, level))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, stream_len, table, seq):
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    helpers = _math_helpers(idx, mod) + "".join(
        _HELPERS[name](idx) for name in used
    )
    table_init = ", ".join(str(x) for x in table)
    table_len = len(table)
    first_name = seq[0]
    first_step = (
        "    selection_index = state + (unsigned)table[0];\n"
        "    /* First stream bound remains the explicit mutation surface. */\n"
        f"    while (selection_index >= {stream_len}U) {{\n"
        f"        selection_index -= {stream_len}U;\n"
        "    }\n"
        "    token = (unsigned)stream[selection_index];\n"
        "    table_index = token;\n"
        f"    while (table_index >= {table_len}U) {{\n"
        f"        table_index -= {table_len}U;\n"
        "    }\n"
        "    token += (unsigned)table[table_index];\n"
        f"    while (token >= TD_MOD_{idx}) token -= TD_MOD_{idx};\n"
        f"    state = (unsigned)td_{first_name}_{idx}((int)state, "
        "(int)token, 0);\n"
        "    checksum += state + token + (unsigned)table[0];\n"
        f"    while (checksum >= TD_MOD_{idx}) checksum -= TD_MOD_{idx};\n"
    )
    later_steps = "".join(
        f"    td_step_{idx}(stream, table, &state, &checksum, {pos}U, "
        f"td_{name}_{idx});\n"
        for pos, name in enumerate(seq[1:], start=1)
    )
    step_helper = (
        f"static void td_step_{idx}(const int stream[TD_STREAM_{idx}], "
        f"const int table[TD_TABLE_{idx}], unsigned state[1], "
        "unsigned checksum[1], unsigned pos, "
        "int (*op)(int, int, int)) {\n"
        "    unsigned selection = pos + pos + state[0] + "
        f"(unsigned)table[pos % TD_TABLE_{idx}];\n"
        f"    while (selection >= TD_STREAM_{idx}) selection -= TD_STREAM_{idx};\n"
        "    unsigned token = (unsigned)stream[selection];\n"
        "    unsigned table_index = token + pos;\n"
        f"    while (table_index >= TD_TABLE_{idx}) table_index -= TD_TABLE_{idx};\n"
        "    token += (unsigned)table[table_index];\n"
        f"    while (token >= TD_MOD_{idx}) token -= TD_MOD_{idx};\n"
        "    state[0] = (unsigned)op((int)state[0], (int)token, (int)pos);\n"
        f"    checksum[0] += state[0] + token + (unsigned)table[pos % TD_TABLE_{idx}];\n"
        f"    while (checksum[0] >= TD_MOD_{idx}) checksum[0] -= TD_MOD_{idx};\n"
        "}\n\n"
    )
    return (
        "#include <stddef.h>\n\n"
        + "#define TD_STREAM_%d %dU\n" % (idx, stream_len)
        + "#define TD_TABLE_%d %dU\n" % (idx, table_len)
        + helpers
        + step_helper
        + "int %s(int seed) {\n" % fn
        + "    unsigned base = (unsigned)td_norm_%d(seed);\n" % idx
        + "    int stream[%d];\n" % stream_len
        + "    int table[%d] = {%s};\n" % (table_len, table_init)
        + "    for (size_t i = 0; i < %d; ++i) {\n" % stream_len
        + "        unsigned lane = (unsigned)i;\n"
        + "        while (lane >= 4U) {\n"
        + "            lane -= 4U;\n"
        + "        }\n"
        + "        unsigned mapped = base + (unsigned)i * 5U + lane * 7U;\n"
        + "        while (mapped >= TD_MOD_%d) {\n" % idx
        + "            mapped -= TD_MOD_%d;\n" % idx
        + "        }\n"
        + "        stream[i] = (int)mapped;\n"
        + "    }\n"
        + "    unsigned base_index = base;\n"
        + "    while (base_index >= %dU) {\n" % table_len
        + "        base_index -= %dU;\n" % table_len
        + "    }\n"
        + "    unsigned state = base + (unsigned)table[base_index];\n"
        + "    while (state >= TD_MOD_%d) {\n" % idx
        + "        state -= TD_MOD_%d;\n" % idx
        + "    }\n"
        + "    unsigned checksum = 0U;\n"
        + "    unsigned token = 0U;\n"
        + "    unsigned selection_index = 0U;\n"
        + "    unsigned table_index = 0U;\n"
        + first_step
        + later_steps
        + "    unsigned final_index = state;\n"
        + "    while (final_index >= %dU) {\n" % stream_len
        + "        final_index -= %dU;\n" % stream_len
        + "    }\n"
        + "    unsigned result = checksum + state + "
        + "(unsigned)stream[final_index];\n"
        + "    while (result >= TD_MOD_%d) {\n" % idx
        + "        result -= TD_MOD_%d;\n" % idx
        + "    }\n"
        + "    return (int)result;\n"
        + "}\n"
    )


def _reasoning(idx, mod, stream_len, table_len, seq):
    return (
        "f_%d decodes a bounded %d-token stream through a %d-entry table. "
        "Floored modulo normalizes seed under TD_MOD=%d. Stream and table "
        "indices are reduced before access; tokens, state, and checksum stay "
        "below %d. Helpers use bounded arithmetic and indexing (ISO C11 "
        "6.5.2.1; SEI CERT INT30-C/INT32-C). Selected entries, state, and the "
        "ordered helper sequence determine the result, so constant code fails."
        % (idx, stream_len, table_len, mod, mod)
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


def _math_helpers(idx, mod):
    return (
        "#define TD_MOD_%d %dU\n\n" % (idx, mod)
        + "static unsigned td_reduce_%d(unsigned value, " % idx
        + "unsigned modulus) {\n"
        + "    if (modulus == 0U) {\n"
        + "        return 0U;\n"
        + "    }\n"
        + "    while (value >= modulus) {\n"
        + "        value -= modulus;\n"
        + "    }\n"
        + "    return value;\n"
        + "}\n\n"
        + "static unsigned td_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0U;\n"
        + "    unsigned mask = ~0U;\n"
        + "    mask -= mask >> 1U;\n"
        + "    while (mask != 0U) {\n"
        + "        unsigned top = (value & mask) != 0U ? 1U : 0U;\n"
        + "        rem = (rem << 1U) | top;\n"
        + "        if (rem >= TD_MOD_%d) {\n" % idx
        + "            rem -= TD_MOD_%d;\n" % idx
        + "        }\n"
        + "        mask >>= 1U;\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + "static int td_norm_%d(int value) {\n" % idx
        + "    unsigned magnitude = (unsigned)value;\n"
        + "    if (value < 0) {\n"
        + "        magnitude = 0U - magnitude;\n"
        + "    }\n"
        + "    unsigned rem = td_reduce_full_%d(magnitude);\n" % idx
        + "    if (value < 0 && rem != 0U) {\n"
        + "        rem = TD_MOD_%d - rem;\n" % idx
        + "    }\n"
        + "    return (int)rem;\n"
        + "}\n\n"
    )


def _normalization_lines(idx):
    return "".join(
        "    %s = td_norm_%d(%s);\n" % (name, idx, name)
        for name in ("state", "token", "pos")
    )


def _helper_open(name, idx):
    return (
        "static int td_%s_%d(int state, int token, int pos) {\n"
        % (name, idx)
        + _normalization_lines(idx)
    )


def _h_emit(idx):
    return (
        _helper_open("emit", idx)
        + "    unsigned result = (unsigned)(state + token + pos + 1);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_shift(idx):
    return (
        _helper_open("shift", idx)
        + "    if (td_reduce_%d((unsigned)token, 3U) == 0U) {\n" % idx
        + "        unsigned result = (unsigned)(state + pos + 5);\n"
        + "        return (int)td_reduce_%d(result, TD_MOD_%d);\n" %
        (idx, idx)
        + "    }\n"
        + "    unsigned result = (unsigned)(state + token + token + 3);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_gate(idx):
    return (
        _helper_open("gate", idx)
        + "    switch (td_reduce_%d((unsigned)(state + token), 4U)) {\n" % idx
        + "    case 0: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(token + pos + 7), TD_MOD_%d);\n" % idx
        + "    case 1: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + token + 11), TD_MOD_%d);\n" % idx
        + "    case 2: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + pos + 13), TD_MOD_%d);\n" % idx
        + "    default: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + token + pos + 17), TD_MOD_%d);\n" % idx
        + "    }\n"
        + "}\n\n"
    )


def _h_pair(idx):
    return (
        _helper_open("pair", idx)
        + "    int pair[2];\n"
        + "    pair[0] = state;\n"
        + "    pair[1] = (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(token + pos), TD_MOD_%d);\n" % idx
        + "    unsigned result = (unsigned)(pair[0] + pair[1] + pair[1] + 3);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_fold(idx):
    return (
        _helper_open("fold", idx)
        + "    unsigned acc = (unsigned)state;\n"
        + "    for (unsigned j = 0U; j < 3U; ++j) {\n"
        + "        acc = td_reduce_%d(acc + (unsigned)token + " % idx
        + "(unsigned)pos + j, TD_MOD_%d);\n" % idx
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n\n"
    )


def _h_rank(idx):
    return (
        _helper_open("rank", idx)
        + "    if (token < state) {\n"
        + "        unsigned result = (unsigned)(state - token + pos + 19);\n"
        + "        return (int)td_reduce_%d(result, TD_MOD_%d);\n" %
        (idx, idx)
        + "    }\n"
        + "    if (token == state) {\n"
        + "        unsigned result = (unsigned)(state + pos + 23);\n"
        + "        return (int)td_reduce_%d(result, TD_MOD_%d);\n" %
        (idx, idx)
        + "    }\n"
        + "    unsigned result = (unsigned)(token - state + pos + 29);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_span(idx):
    return (
        _helper_open("span", idx)
        + "    unsigned acc = (unsigned)state;\n"
        + "    unsigned j = 0U;\n"
        + "    while (j < 2U) {\n"
        + "        acc = td_reduce_%d(acc + (unsigned)token + " % idx
        + "(unsigned)pos + j * 2U, TD_MOD_%d);\n" % idx
        + "        ++j;\n"
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n\n"
    )


def _h_mix(idx):
    return (
        _helper_open("mix", idx)
        + "    unsigned result = (unsigned)((state ^ token) + pos + 31);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_bucket(idx):
    return (
        _helper_open("bucket", idx)
        + "    switch (td_reduce_%d((unsigned)(token + pos), 5U)) {\n" % idx
        + "    case 0: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + 2), TD_MOD_%d);\n" % idx
        + "    case 1: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + token + 3), TD_MOD_%d);\n" % idx
        + "    case 2: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(token + pos + 5), TD_MOD_%d);\n" % idx
        + "    case 3: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + pos + 7), TD_MOD_%d);\n" % idx
        + "    default: return (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + token + pos + 11), TD_MOD_%d);\n" % idx
        + "    }\n"
        + "}\n\n"
    )


def _h_mask(idx):
    return (
        _helper_open("mask", idx)
        + "    int flags[3];\n"
        + "    flags[0] = (int)td_reduce_%d((unsigned)state, 2U);\n" % idx
        + "    flags[1] = (int)td_reduce_%d((unsigned)token, 2U);\n" % idx
        + "    flags[2] = (int)td_reduce_%d((unsigned)pos, 2U);\n" % idx
        + "    int offset = 0;\n"
        + "    if (flags[0] != 0) { offset += 3; }\n"
        + "    if (flags[1] != 0) { offset += 5; }\n"
        + "    if (flags[2] != 0) { offset += 7; }\n"
        + "    unsigned result = (unsigned)(state + token + offset);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_toggle(idx):
    return (
        _helper_open("toggle", idx)
        + "    if (td_reduce_%d((unsigned)(state + pos), 2U) != 0U) {\n" % idx
        + "        unsigned result = (unsigned)(state + token + 37);\n"
        + "        return (int)td_reduce_%d(result, TD_MOD_%d);\n" %
        (idx, idx)
        + "    }\n"
        + "    unsigned result = (unsigned)(state + pos + 41);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


def _h_window(idx):
    return (
        _helper_open("window", idx)
        + "    int window[3];\n"
        + "    window[0] = state;\n"
        + "    window[1] = token;\n"
        + "    window[2] = (int)td_reduce_%d(\n" % idx
        + "        (unsigned)(state + token + pos), TD_MOD_%d);\n" % idx
        + "    unsigned result = (unsigned)(window[0] + window[1] + "
        + "window[1] + window[2]);\n"
        + "    return (int)td_reduce_%d(result, TD_MOD_%d);\n" % (idx, idx)
        + "}\n\n"
    )


_HELPERS = {
    "emit": _h_emit,
    "shift": _h_shift,
    "gate": _h_gate,
    "pair": _h_pair,
    "fold": _h_fold,
    "rank": _h_rank,
    "span": _h_span,
    "mix": _h_mix,
    "bucket": _h_bucket,
    "mask": _h_mask,
    "toggle": _h_toggle,
    "window": _h_window,
}


def gen_topic_92_tests(idx, complexity=0):
    """Signed witnesses spanning reachable decoder control flow."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_92(seed, idx, complexity),
            discriminates_because="table-decoder-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_92.gen_tests = gen_topic_92_tests


def gen_topic_92_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified arithmetic and stream-bounds decoder negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_92(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_92(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _remove_topic_92_first_selection_bound(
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


family_topic_92.gen_negatives = gen_topic_92_negatives
