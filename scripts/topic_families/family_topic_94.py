"""Bounded interval-conflict scheduler family.

This family adds a fourth non-composition high-novelty source for strict-C
candidate generation. It emits small interval scheduling/conflict audits: the
entry function builds bounded start/duration arrays, then applies a per-sample
sequence of conflict/update helpers. Helper selection and call order vary with
``idx`` so normalized-code-skeleton variety is structural.
"""

from functools import lru_cache

_TOPIC = "Scheduling Logic: bounded interval conflict audit"

_OPS = (
    "place",
    "overlap",
    "slide",
    "merge",
    "score",
    "gate",
    "pack",
    "rank",
    "window",
    "pivot",
    "trace",
    "fold",
)

def family_topic_94(idx, complexity=0):
    """Return a strict-C quadruplet for bounded interval scheduling."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, slot_count = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_94(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, slot_count, seq)
    reasoning = _reasoning(idx, mod, slot_count, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build %d "
        "bounded intervals, apply scheduler helpers %s, and return the modular "
        "conflict checksum."
        % (fn, mod, slot_count, ", ".join(seq))
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (59 + idx % 31, 5 + (idx // 5) % 5)


def _op_sequence(idx, length):
    x = idx
    seq = []
    for pos in range(length):
        seq.append(_OPS[(x + pos * 13) % len(_OPS)])
        x //= len(_OPS)
    return seq


def _norm(x, mod):
    return ((x % mod) + mod) % mod


def _apply_op(name, state, start, duration, conflict, pos, mod):
    state = _norm(state, mod)
    start = _norm(start, mod)
    duration = _norm(duration, mod)
    conflict = _norm(conflict, mod)
    pos = _norm(pos, mod)
    if name == "place":
        return (state + start + duration + conflict + pos) % mod
    if name == "overlap":
        if conflict != 0:
            return (state + duration * 2 + start + pos + 3) % mod
        return (state + start + duration + 5) % mod
    if name == "slide":
        branch = (start + duration + pos) % 3
        if branch == 0:
            return (state + start + conflict + 7) % mod
        if branch == 1:
            return (duration + conflict + pos + 11) % mod
        return (state + duration + conflict + 13) % mod
    if name == "merge":
        pair = [state, (start + duration + conflict) % mod]
        return (pair[0] + 2 * pair[1] + pos) % mod
    if name == "score":
        acc = state
        for j in range(3):
            acc = (acc + start + duration + conflict + pos + j) % mod
        return acc
    if name == "gate":
        end = (start + duration) % mod
        if end < state:
            return (state - end + conflict + pos) % mod
        if end == state:
            return (state + start + conflict + 17) % mod
        return (end - state + duration + conflict) % mod
    if name == "pack":
        acc = state
        j = 0
        while j < 2:
            acc = (acc + start + duration + conflict + pos + j * 2) % mod
            j += 1
        return acc
    if name == "rank":
        return ((state * 3) % mod + start + duration + conflict + pos) % mod
    if name == "window":
        slots = [state, start, (duration + conflict + pos) % mod]
        return (slots[0] + slots[1] + 2 * slots[2]) % mod
    if name == "pivot":
        bucket = (state + start + duration + pos) % 5
        if bucket == 0:
            return (state + conflict + 19) % mod
        if bucket == 1:
            return (start + duration + 23) % mod
        if bucket == 2:
            return (state + duration + conflict + 29) % mod
        if bucket == 3:
            return (state + start + 31) % mod
        return (state + start + duration + conflict + 37) % mod
    if name == "trace":
        return ((state ^ start) + duration + conflict + pos) % mod
    if name == "fold":
        threshold = 3 + (pos % 4)
        if duration >= threshold:
            return (state + duration + conflict - threshold + mod) % mod
        return (state + threshold - duration + start + conflict) % mod
    raise ValueError(name)


def _oracle(seed, mod, slot_count, seq):
    base = _norm(seed, mod)
    starts = [(base + i * 4 + (i % 3) * 6) % mod for i in range(slot_count)]
    durations = [1 + ((base + i * 3) % 7) for i in range(slot_count)]
    state = (base + starts[base % slot_count] + slot_count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        idx = (state + pos * 2 + durations[pos % slot_count]) % slot_count
        start = starts[idx]
        duration = durations[idx]
        other = (idx + pos + 1) % slot_count
        end = start + duration
        other_end = starts[other] + durations[other]
        conflict = 1 if start < other_end and starts[other] < end else 0
        state = _apply_op(name, state, start, duration, conflict, pos, mod)
        starts[other] = (starts[other] + state + conflict + pos) % mod
        durations[idx] = 1 + ((durations[idx] + state + pos) % 7)
        checksum = (checksum + state + start + duration + conflict) % mod
    return (checksum + state + starts[state % slot_count]) % mod


def _oracle_topic_94(seed, idx, complexity=0):
    """Canonical interval-scheduler oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, slot_count = _level_params(idx)
    return _oracle(seed, mod, slot_count, _op_sequence(idx, 4 + complexity))


_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Mark seeds whose raw interval-start offsets overflow signed int."""
    _mod, slot_count = _level_params(idx)
    for i in range(slot_count):
        raw_start = seed + i * 4
        if raw_start > 2147483647 or raw_start < -2147483648:
            return dict(_SIGNED_OVERFLOW_EXPECTATION)
        raw_start += (i % 3) * 6
        if raw_start > 2147483647 or raw_start < -2147483648:
            return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_94(seed, idx, complexity)


def _delay_topic_94_interval_start_normalization(source, idx):
    """Move seed normalization after each load-bearing start offset."""
    private_idx = idx % 1_000_000_000
    bounded_start = (
        "        unsigned start_raw = base;\n"
        "        start_raw += (unsigned)i * 4U;\n"
        "        start_raw += ((unsigned)i %% 3U) * 6U;\n"
        "        while (start_raw >= IS_UMOD_%d) start_raw -= IS_UMOD_%d;\n"
        "        starts[i] = start_raw;\n" % (private_idx, private_idx)
    )
    if source.count(bounded_start) != 1:
        raise ValueError(
            "topic-94 signed-overflow hook requires one bounded start map")
    raw_start = (
        "        int start_raw = seed;\n"
        "        start_raw += (int)i * 4;\n"
        "        start_raw += (int)((i %% 3U) * 6U);\n"
        "        starts[i] = (unsigned)is_norm_%d(start_raw);\n" % private_idx
    )
    return source.replace(bounded_start, raw_start, 1)


def _topic_94_branch_states(seed, idx, complexity):
    """Observable interval selection, conflict, update, and helper states."""
    complexity = max(0, min(int(complexity), 3))
    mod, slot_count = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    base = _norm(seed, mod)
    starts = [
        (base + i * 4 + (i % 3) * 6) % mod
        for i in range(slot_count)
    ]
    durations = [1 + ((base + i * 3) % 7) for i in range(slot_count)]
    state = (base + starts[base % slot_count] + slot_count) % mod
    states = set()
    for pos, name in enumerate(seq):
        raw_index = state + pos * 2 + durations[pos % slot_count]
        states.add("index_wrap" if raw_index >= slot_count else "index_direct")
        slot = raw_index % slot_count
        start = starts[slot]
        duration = durations[slot]
        raw_other = slot + pos + 1
        states.add("other_wrap" if raw_other >= slot_count else "other_direct")
        other = raw_other % slot_count
        end = start + duration
        other_end = starts[other] + durations[other]
        states.add("end_wrap" if end >= mod else "end_no_wrap")
        states.add("other_end_wrap" if other_end >= mod else "other_end_no_wrap")
        conflict = int(start < other_end and starts[other] < end)
        states.add("conflict_yes" if conflict else "conflict_no")
        if name == "overlap":
            states.add("overlap_conflict" if conflict else "overlap_clear")
        elif name == "slide":
            states.add("slide_%d" % ((start + duration + pos) % 3))
        elif name == "gate":
            reduced_end = (start + duration) % mod
            states.add(
                "gate_lt" if reduced_end < state else
                "gate_eq" if reduced_end == state else
                "gate_gt"
            )
        elif name == "pivot":
            states.add("pivot_%d" % ((state + start + duration + pos) % 5))
        elif name == "fold":
            states.add("fold_high" if duration >= 3 + pos % 4 else "fold_low")
        prior = state
        state = _apply_op(name, state, start, duration, conflict, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        raw_start = starts[other] + state + conflict + pos
        states.add(
            "start_update_wrap" if raw_start >= mod
            else "start_update_no_wrap"
        )
        starts[other] = raw_start % mod
        raw_duration = durations[slot] + state + pos
        states.add(
            "duration_update_wrap" if raw_duration >= 7
            else "duration_update_no_wrap"
        )
        durations[slot] = 1 + raw_duration % 7
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering every reachable residue-domain state."""
    mod, _slot_count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(_topic_94_branch_states(seed, idx, level))
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(_topic_94_branch_states(seed, idx, level))
            outputs[level].add(_oracle_topic_94(seed, idx, level))
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(_topic_94_branch_states(seed, idx, level) - covered[level])
                + int(
                    len(outputs[level]) < 2
                    and _oracle_topic_94(seed, idx, level) not in outputs[level]
                )
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(_topic_94_branch_states(best, idx, level))
            outputs[level].add(_oracle_topic_94(best, idx, level))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, slot_count, seq):
    # ``build_candidate`` encodes the registry coordinate as
    # ``family_index * 1_000_000_000 + local_index``.  The public entry name
    # keeps that full identity through ``fn``; private static names only need
    # the local coordinate and should not repeatedly consume its family prefix
    # in the model-visible target.
    idx %= 1_000_000_000
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    operation_ids = {name: pos + 1 for pos, name in enumerate(_OPS)}
    helpers = "".join(
        _HELPERS[name](idx) for name in used
        if name not in {"score", "pack"}
    )
    all_calls = "".join(
        f"    is_step_{idx}(starts, durations, &state, &checksum, {pos}U, "
        f"{operation_ids[name]}U);\n"
        for pos, name in enumerate(seq)
    )
    operation_cases = ""
    compact_init = ""
    if any(name in {"score", "pack"} for name in used):
        compact_init = (
            "    unsigned compact = start + duration + conflict + pos;\n"
        )
    for name in used:
        operation_id = operation_ids[name]
        operation_cases += f"    case {operation_id}U:\n"
        if name == "score":
            operation_cases += (
                f"        state[0] = is_reduce_{idx}(state[0] + compact + "
                "compact + compact + 3U);\n"
            )
        elif name == "pack":
            operation_cases += (
                f"        state[0] = is_reduce_{idx}(state[0] + compact + "
                "compact + 2U);\n"
            )
        else:
            operation_cases += (
                f"        state[0] = (unsigned)is_{name}_{idx}(IS_ARGS_{idx});\n"
            )
        operation_cases += "        break;\n"
    step_helper = (
        f"#define IS_ARGS_{idx} (int)state[0], (int)start, (int)duration, "
        f"(int)conflict, (int)pos\n"
        f"static void is_step_{idx}(unsigned starts[{slot_count}], unsigned "
        f"durations[{slot_count}], unsigned state[1], unsigned checksum[1], "
        f"unsigned pos, unsigned op) {{\n"
        f"    unsigned idx_raw = state[0] + pos + pos + durations[pos % "
        f"{slot_count}U];\n"
        f"    while (idx_raw >= {slot_count}U) idx_raw -= {slot_count}U;\n"
        f"    unsigned selected = idx_raw;\n"
        f"    unsigned start = starts[selected];\n"
        f"    unsigned duration = durations[selected];\n"
        f"    unsigned other = selected + pos + 1U;\n"
        f"    while (other >= {slot_count}U) other -= {slot_count}U;\n"
        f"    unsigned end = start + duration;\n"
        f"    unsigned other_end = starts[other] + durations[other];\n"
        f"    unsigned conflict = (start < other_end && starts[other] < end) "
        f"? 1U : 0U;\n"
        + compact_init
        + "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        f"    unsigned next_start = starts[other] + state[0] + conflict + pos;\n"
        f"    while (next_start >= IS_UMOD_{idx}) next_start -= "
        f"IS_UMOD_{idx};\n"
        f"    starts[other] = next_start;\n"
        f"    unsigned next_duration = durations[selected] + state[0] + pos;\n"
        f"    while (next_duration >= 7U) next_duration -= 7U;\n"
        f"    durations[selected] = 1U + next_duration;\n"
        f"    unsigned next_checksum = checksum[0] + state[0] + start + duration "
        f"+ conflict;\n"
        f"    while (next_checksum >= IS_UMOD_{idx}) next_checksum -= "
        f"IS_UMOD_{idx};\n"
        f"    checksum[0] = next_checksum;\n"
        "}\n"
        f"#undef IS_ARGS_{idx}\n\n"
    )
    return (
        "#include <stddef.h>\n\n"
        "#define IS_MOD_%d %d\n" % (idx, mod)
        + "#define IS_UMOD_%d %dU\n\n" % (idx, mod)
        + "static unsigned is_reduce_%d(unsigned value) {\n" % idx
        + "    while (value >= IS_UMOD_%d) {\n" % idx
        + "        value -= IS_UMOD_%d;\n" % idx
        + "    }\n"
        + "    return value;\n"
        + "}\n\n"
        + "static unsigned is_reduce_full_%d(unsigned value) {\n" % idx
        + "    unsigned rem = 0U;\n"
        + "    unsigned weight = 1U;\n"
        + "    while (value != 0U) {\n"
        + "        if ((value & 1U) != 0U) {\n"
        + "            rem += weight;\n"
        + "            if (rem >= IS_UMOD_%d) {\n" % idx
        + "                rem -= IS_UMOD_%d;\n" % idx
        + "            }\n"
        + "        }\n"
        + "        value >>= 1U;\n"
        + "        weight <<= 1U;\n"
        + "        if (weight >= IS_UMOD_%d) {\n" % idx
        + "            weight -= IS_UMOD_%d;\n" % idx
        + "        }\n"
        + "    }\n"
        + "    return rem;\n"
        + "}\n\n"
        + "static int is_norm_%d(int x) {\n" % idx
        + "    unsigned magnitude = (unsigned)x;\n"
        + "    if (x < 0) {\n"
        + "        magnitude = 0U - magnitude;\n"
        + "    }\n"
        + "    unsigned rem = is_reduce_full_%d(magnitude);\n" % idx
        + "    if (x < 0 && rem != 0U) {\n"
        + "        rem = IS_UMOD_%d - rem;\n" % idx
        + "    }\n"
        + "    return (int)rem;\n"
        + "}\n\n"
        + helpers
        + step_helper
        + "int %s(int seed) {\n" % fn
        + "    unsigned base = (unsigned)is_norm_%d(seed);\n" % idx
        + "    unsigned starts[%d];\n" % slot_count
        + "    unsigned durations[%d];\n" % slot_count
        + "    for (size_t i = 0; i < %d; ++i) {\n" % slot_count
        + "        unsigned start_raw = base;\n"
        + "        start_raw += (unsigned)i * 4U;\n"
        + "        start_raw += ((unsigned)i % 3U) * 6U;\n"
        + "        while (start_raw >= IS_UMOD_%d) start_raw -= IS_UMOD_%d;\n" % (idx, idx)
        + "        starts[i] = start_raw;\n"
        + "        unsigned duration_raw = base;\n"
        + "        duration_raw += (unsigned)i * 3U;\n"
        + "        while (duration_raw >= 7U) duration_raw -= 7U;\n"
        + "        durations[i] = 1U + duration_raw;\n"
        + "    }\n"
        + "    unsigned state_raw = base;\n"
        + "    unsigned base_slot = base;\n"
        + "    while (base_slot >= %dU) base_slot -= %dU;\n" % (slot_count, slot_count)
        + "    state_raw += starts[base_slot];\n"
        + "    state_raw += %dU;\n" % slot_count
        + "    while (state_raw >= IS_UMOD_%d) state_raw -= IS_UMOD_%d;\n" % (idx, idx)
        + "    unsigned state = state_raw;\n"
        + "    unsigned checksum = 0U;\n"
        + all_calls
        + "    unsigned final_raw = checksum;\n"
        + "    final_raw += state;\n"
        + "    unsigned final_slot = state;\n"
        + "    while (final_slot >= %dU) final_slot -= %dU;\n" % (slot_count, slot_count)
        + "    final_raw += starts[final_slot];\n"
        + "    while (final_raw >= IS_UMOD_%d) final_raw -= IS_UMOD_%d;\n" % (idx, idx)
        + "    return (int)final_raw;\n"
        + "}\n"
    )


def _reasoning(idx, mod, slot_count, seq):
    return (
        "f_%d audits conflicts across %d bounded intervals. Floored reduction "
        "under IS_MOD=%d bounds the seed, starts, state, and checksum; durations "
        "stay in [1,7]. Helpers (%s) use bounded subscripts and fixed loops. "
        "ISO C11 6.5.2.1 defines indexing, 6.5.5 remainder, and 6.8.4.2/6.8.5 "
        "branch and loop flow. Per SEI CERT INT30-C/INT32-C, every operand stays "
        "below %d before reduction, so signed overflow is unreachable. The "
        "return depends on interval endpoints, conflict flags, and evolving state."
        % (idx, slot_count, mod, ", ".join(seq), mod)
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


def _normalization_lines(idx):
    return "".join(
        "    %s = is_norm_%d(%s);\n" % (name, idx, name)
        for name in ("state", "start", "duration", "conflict", "pos")
    )


def _helper_open(name, idx):
    return (
        "static int is_%s_%d(int state, int start, int duration, "
        "int conflict, int pos) {\n" % (name, idx)
        + _normalization_lines(idx)
    )


def _h_place(idx):
    return (
        _helper_open("place", idx)
        + "    unsigned result = (unsigned)state;\n"
        + "    result += (unsigned)start;\n"
        + "    result += (unsigned)duration;\n"
        + "    result += (unsigned)conflict;\n"
        + "    result += (unsigned)pos;\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_overlap(idx):
    return (
        _helper_open("overlap", idx)
        + "    if (conflict != 0) {\n"
        + "        unsigned result = (unsigned)(state + duration + duration + start + pos + 3);\n"
        + "        return (int)is_reduce_%d(result);\n" % idx
        + "    }\n"
        + "    unsigned result = (unsigned)state;\n"
        + "    result += (unsigned)start;\n"
        + "    result += (unsigned)duration;\n"
        + "    result += 5U;\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_slide(idx):
    return (
        _helper_open("slide", idx)
        + "    unsigned branch = (unsigned)start;\n"
        + "    branch += (unsigned)duration;\n"
        + "    branch += (unsigned)pos;\n"
        + "    while (branch >= 3U) branch -= 3U;\n"
        + "    unsigned result;\n"
        + "    switch (branch) {\n"
        + "    case 0:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)start;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += 7U;\n"
        + "        break;\n"
        + "    case 1:\n"
        + "        result = (unsigned)duration;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += (unsigned)pos;\n"
        + "        result += 11U;\n"
        + "        break;\n"
        + "    default:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)duration;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += 13U;\n"
        + "        break;\n"
        + "    }\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_merge(idx):
    return (
        _helper_open("merge", idx)
        + "    unsigned pair[2];\n"
        + "    pair[0] = (unsigned)state;\n"
        + "    pair[1] = (unsigned)start;\n"
        + "    pair[1] += (unsigned)duration;\n"
        + "    pair[1] += (unsigned)conflict;\n"
        + "    pair[1] = is_reduce_%d(pair[1]);\n" % idx
        + "    unsigned merged = pair[0] + pair[1] + pair[1] + pos;\n"
        + "    return (int)is_reduce_%d(merged);\n" % idx
        + "}\n\n"
    )


def _h_score(idx):
    return (
        _helper_open("score", idx)
        + "    unsigned acc = (unsigned)state;\n"
        + "    for (unsigned j = 0U; j < 3U; ++j) {\n"
        + "        acc += (unsigned)start;\n"
        + "        acc += (unsigned)duration;\n"
        + "        acc += (unsigned)conflict;\n"
        + "        acc += (unsigned)pos;\n"
        + "        acc += j;\n"
        + "        acc = is_reduce_%d(acc);\n" % idx
        + "    }\n"
        + "    return (int)acc;\n"
        + "}\n\n"
    )


def _h_gate(idx):
    return (
        _helper_open("gate", idx)
        + "    unsigned end = (unsigned)start;\n"
        + "    end += (unsigned)duration;\n"
        + "    end = is_reduce_%d(end);\n" % idx
        + "    unsigned gated;\n"
        + "    if (end < (unsigned)state) {\n"
        + "        gated = (unsigned)state - end;\n"
        + "        gated += (unsigned)conflict;\n"
        + "        gated += (unsigned)pos;\n"
        + "    } else if (end == (unsigned)state) {\n"
        + "        gated = (unsigned)state;\n"
        + "        gated += (unsigned)start;\n"
        + "        gated += (unsigned)conflict;\n"
        + "        gated += 17U;\n"
        + "    } else {\n"
        + "        gated = end - (unsigned)state;\n"
        + "        gated += (unsigned)duration;\n"
        + "        gated += (unsigned)conflict;\n"
        + "    }\n"
        + "    return (int)is_reduce_%d(gated);\n" % idx
        + "}\n\n"
    )


def _h_pack(idx):
    return (
        _helper_open("pack", idx)
        + "    unsigned packed = (unsigned)state + 2U;\n"
        + "    packed += 2U * (unsigned)start;\n"
        + "    packed += 2U * (unsigned)duration;\n"
        + "    packed += 2U * (unsigned)conflict;\n"
        + "    packed += 2U * (unsigned)pos;\n"
        + "    return (int)is_reduce_%d(packed);\n" % idx
        + "}\n\n"
    )


def _h_rank(idx):
    return (
        _helper_open("rank", idx)
        + "    unsigned ranked = (unsigned)(state + state + state + start + duration + conflict + pos);\n"
        + "    return (int)is_reduce_%d(ranked);\n" % idx
        + "}\n\n"
    )


def _h_window(idx):
    return (
        _helper_open("window", idx)
        + "    unsigned slots[3];\n"
        + "    slots[0] = (unsigned)state;\n"
        + "    slots[1] = (unsigned)start;\n"
        + "    unsigned slot_value = (unsigned)duration;\n"
        + "    slot_value += (unsigned)conflict;\n"
        + "    slot_value += (unsigned)pos;\n"
        + "    slots[2] = is_reduce_%d(slot_value);\n" % idx
        + "    unsigned result = slots[0] + slots[1] + slots[2] + slots[2];\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_pivot(idx):
    return (
        _helper_open("pivot", idx)
        + "    unsigned bucket = (unsigned)state;\n"
        + "    bucket += (unsigned)start;\n"
        + "    bucket += (unsigned)duration;\n"
        + "    bucket += (unsigned)pos;\n"
        + "    while (bucket >= 5U) bucket -= 5U;\n"
        + "    unsigned result;\n"
        + "    switch (bucket) {\n"
        + "    case 0:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += 19U;\n"
        + "        break;\n"
        + "    case 1:\n"
        + "        result = (unsigned)start;\n"
        + "        result += (unsigned)duration;\n"
        + "        result += 23U;\n"
        + "        break;\n"
        + "    case 2:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)duration;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += 29U;\n"
        + "        break;\n"
        + "    case 3:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)start;\n"
        + "        result += 31U;\n"
        + "        break;\n"
        + "    default:\n"
        + "        result = (unsigned)state;\n"
        + "        result += (unsigned)start;\n"
        + "        result += (unsigned)duration;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += 37U;\n"
        + "        break;\n"
        + "    }\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_trace(idx):
    return (
        _helper_open("trace", idx)
        + "    unsigned result = (unsigned)state ^ (unsigned)start;\n"
        + "    result += (unsigned)duration;\n"
        + "    result += (unsigned)conflict;\n"
        + "    result += (unsigned)pos;\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


def _h_fold(idx):
    return (
        _helper_open("fold", idx)
        + "    unsigned lane = (unsigned)pos;\n"
        + "    while (lane >= 4U) lane -= 4U;\n"
        + "    unsigned threshold = 3U + lane;\n"
        + "    unsigned result = (unsigned)state;\n"
        + "    if ((unsigned)duration >= threshold) {\n"
        + "        result += (unsigned)duration;\n"
        + "        result += (unsigned)conflict;\n"
        + "        result += IS_UMOD_%d;\n" % idx
        + "        result -= threshold;\n"
        + "    } else {\n"
        + "        result += threshold;\n"
        + "        result -= (unsigned)duration;\n"
        + "        result += (unsigned)start;\n"
        + "        result += (unsigned)conflict;\n"
        + "    }\n"
        + "    return (int)is_reduce_%d(result);\n" % idx
        + "}\n\n"
    )


_HELPERS = {
    "place": _h_place,
    "overlap": _h_overlap,
    "slide": _h_slide,
    "merge": _h_merge,
    "score": _h_score,
    "gate": _h_gate,
    "pack": _h_pack,
    "rank": _h_rank,
    "window": _h_window,
    "pivot": _h_pivot,
    "trace": _h_trace,
    "fold": _h_fold,
}


def gen_topic_94_tests(idx, complexity=0):
    """Signed witnesses spanning reachable interval-scheduler control flow."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_94(seed, idx, complexity),
            discriminates_because="interval-scheduler-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_94.gen_tests = gen_topic_94_tests


def gen_topic_94_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and sanitizer-bound interval-scheduler negatives."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_94(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_94(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "signed_overflow": lambda code: (
                    _delay_topic_94_interval_start_normalization(code, idx)),
            },
            oracle_mutation_hooks={
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_94.gen_negatives = gen_topic_94_negatives
