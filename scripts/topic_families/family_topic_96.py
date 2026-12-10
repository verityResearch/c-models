"""Bounded delimiter-span parser audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence


_TOPIC = "String Parsing: bounded delimiter span audit"
_OPS = (
    "gate", "span", "push", "window", "pivot", "fold",
    "sift", "trace", "merge", "rank", "clip", "mask",
)
_TOKENS = ("(", "[", "{", "x", ")", "]", "}")
_CLOSES = {")": "(", "]": "[", "}": "{"}


def family_topic_96(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded delimiter parser."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, token_count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_96(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, token_count, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, build a "
        "%d-token delimiter stream, parse matched spans with a bounded stack, "
        "apply helpers %s while updating tokens, and return the modular audit."
        % (fn, mod, token_count, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, builds a fixed %d-token stream, and scans actual (), [], and "
        "{} delimiters with a bounded stack. Each opener is written at most "
        "once per input position, closers inspect depth-1 only after depth>0, "
        "and every token slot is reduced before subscripting. State and checksum "
        "stay below %d and all pre-reduction additions remain bounded. ISO C11 "
        "6.5.2.1 and 6.8.5 define subscripting and loops; SEI CERT ARR30-C, "
        "INT30-C, and INT32-C require valid indices and bounded arithmetic. "
        "Fresh scans make errors, nesting depth, matched spans, and balance "
        "load-bearing in the returned audit."
        % (fn, token_count, mod)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (67 + idx % 31, 6 + (idx // 5) % 5)


def _scan(tokens):
    stack = []
    matched = 0
    errors = 0
    max_depth = 0
    span_sum = 0
    for pos, token in enumerate(tokens):
        if token in "([{":
            stack.append((token, pos))
            max_depth = max(max_depth, len(stack))
        elif token in _CLOSES:
            if stack and stack[-1][0] == _CLOSES[token]:
                _opener, start = stack.pop()
                matched += 1
                span_sum += pos - start
            else:
                errors += 1
    errors += len(stack)
    return matched, errors, max_depth, span_sum, int(errors == 0)


def _scan_without_closer_validation(tokens):
    """Bug oracle that silently accepts mismatched or unmatched closers."""
    stack = []
    matched = 0
    max_depth = 0
    span_sum = 0
    for pos, token in enumerate(tokens):
        if token in "([{":
            stack.append((token, pos))
            max_depth = max(max_depth, len(stack))
        elif token in _CLOSES and stack and stack[-1][0] == _CLOSES[token]:
            _opener, start = stack.pop()
            matched += 1
            span_sum += pos - start
    errors = len(stack)
    return matched, errors, max_depth, span_sum, int(errors == 0)


def _initial_tokens(base, token_count):
    return [
        _TOKENS[(base + pos * 5 + (pos % 3) * 2) % len(_TOKENS)]
        for pos in range(token_count)
    ]


def _apply_parser_op(name, state, value, aux, pos, mod):
    """Apply one helper with a parser-scale live clip threshold."""
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    state %= mod
    value %= mod
    aux %= mod
    pos %= mod
    threshold = 3 + pos % 3
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, mod, token_count, seq, scan=_scan):
    base = seed % mod
    tokens = _initial_tokens(base, token_count)
    state = (base + token_count + scan(tokens)[1]) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        matched, errors, max_depth, span_sum, balanced = scan(tokens)
        slot = (state + pos * 2 + errors + max_depth) % token_count
        value = (matched + max_depth + span_sum) % mod
        aux = (errors * 3 + balanced + _TOKENS.index(tokens[slot])) % mod
        state = _apply_parser_op(name, state, value, aux, pos, mod)
        token_index = (_TOKENS.index(tokens[slot]) + state + pos + 1) % len(_TOKENS)
        tokens[slot] = _TOKENS[token_index]
        after = scan(tokens)
        checksum = (
            checksum + state + value + aux + after[1] + after[2]
            + after[3] + after[4]
        ) % mod
    final = scan(tokens)
    return (checksum + state + final[0] + final[1] + final[3]) % mod


def _oracle_topic_96(seed, idx, complexity=0):
    """Canonical delimiter-span oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, token_count = _level_params(idx)
    return _oracle(seed, mod, token_count, _op_sequence(idx, _OPS, 4 + complexity))


def _oracle_topic_96_without_closer_validation(seed, idx, complexity=0):
    """Return the result after omitting mismatched-closer validation."""
    complexity = max(0, min(int(complexity), 3))
    mod, token_count = _level_params(idx)
    return _oracle(
        seed,
        mod,
        token_count,
        _op_sequence(idx, _OPS, 4 + complexity),
        scan=_scan_without_closer_validation,
    )


def _remove_topic_96_closer_validation(source, idx, complexity):
    """Remove only the generated scanner's invalid-closer error increment."""
    del idx, complexity
    needle = "            } else { ++out.errors; }\n"
    if source.count(needle) != 1:
        return source
    return source.replace(needle, "            }\n", 1)


def _parser_states(metrics, prefix):
    matched, errors, max_depth, span_sum, balanced = metrics
    return {
        prefix + ("balanced" if balanced else "unbalanced"),
        prefix + ("matched" if matched else "unmatched"),
        prefix + ("errors" if errors else "clean"),
        prefix + ("nested" if max_depth >= 2 else "shallow"),
        prefix + ("span" if span_sum else "no_span"),
    }


def _topic_96_branch_states(seed, idx, complexity):
    """Return reachable parser, update, selection, and helper states."""
    complexity = max(0, min(int(complexity), 3))
    mod, token_count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    base = seed % mod
    tokens = _initial_tokens(base, token_count)
    initial = _scan(tokens)
    states = _parser_states(initial, "initial_")
    state = (base + token_count + initial[1]) % mod
    for pos, name in enumerate(seq):
        metrics = _scan(tokens)
        matched, errors, max_depth, span_sum, balanced = metrics
        states.update(_parser_states(metrics, "before_"))
        raw_slot = state + pos * 2 + errors + max_depth
        states.add("slot_wrap" if raw_slot >= token_count else "slot_direct")
        slot = raw_slot % token_count
        old_index = _TOKENS.index(tokens[slot])
        states.add("selected_delimiter" if tokens[slot] != "x" else "selected_text")
        value = (matched + max_depth + span_sum) % mod
        aux = (errors * 3 + balanced + old_index) % mod
        if name == "sift":
            states.add("sift_lt" if value < aux else "sift_ge")
        elif name == "gate":
            states.add("gate_%d" % ((state + value + aux + pos) % 4))
        elif name == "pivot":
            states.add("pivot_%d" % ((state + value + pos) % 5))
        elif name == "clip":
            threshold = 3 + pos % 3
            states.add("clip_high" if value >= threshold else "clip_low")
        prior = state
        state = _apply_parser_op(name, state, value, aux, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
        new_index = (old_index + state + pos + 1) % len(_TOKENS)
        states.add("token_changed" if new_index != old_index else "token_same")
        tokens[slot] = _TOKENS[new_index]
        states.update(_parser_states(_scan(tokens), "after_"))
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Select eight signed witnesses covering each exact residue-domain state."""
    mod, _token_count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    candidate_states = {
        seed: tuple(_topic_96_branch_states(seed, idx, level) for level in range(4))
        for seed in candidates
    }
    candidate_outputs = {
        seed: tuple(_oracle_topic_96(seed, idx, level) for level in range(4))
        for seed in candidates
    }
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(candidate_states[seed][level])
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(candidate_states[seed][level])
            outputs[level].add(candidate_outputs[seed][level])
    while len(selected) < 8 and (
        covered != reachable or any(len(values) < 2 for values in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(candidate_states[seed][level] - covered[level])
                + int(len(outputs[level]) < 2 and
                      candidate_outputs[seed][level] not in outputs[level])
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(candidate_states[best][level])
            outputs[level].add(candidate_outputs[best][level])
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(values) >= 2 for values in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, token_count, seq):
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
                f"        state[0] = ds_reduce_{idx}(next);\n"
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
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "rank":
            operation_cases += (
                "        unsigned next = state[0] + state[0] + state[0];\n"
                "        next += value + aux + pos;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "merge":
            operation_cases += (
                "        unsigned next = state[0] + value + value;\n"
                "        next += aux + pos;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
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
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "fold":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + compact + 3U;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "span":
            operation_cases += (
                "        unsigned compact = value + aux + pos;\n"
                "        unsigned next = state[0] + compact + compact + 2U;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "mask":
            operation_cases += (
                "        unsigned next = (state[0] ^ value) + aux + pos;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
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
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "clip":
            operation_cases += (
                "        unsigned lane = pos;\n"
                "        while (lane >= 3U) lane -= 3U;\n"
                "        unsigned threshold = 3U + lane;\n"
                "        unsigned next = state[0] + aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + DS_UMOD_{idx};\n"
                "            next -= threshold;\n"
                "        } else {\n"
                "            next += threshold;\n"
                "            next -= value;\n"
                "        }\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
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
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        elif name == "window":
            operation_cases += (
                "        unsigned tail = state[0] + value + aux + pos;\n"
                f"        tail = ds_reduce_{idx}(tail);\n"
                "        unsigned next = state[0] + value + aux + aux + tail;\n"
                f"        state[0] = ds_reduce_{idx}(next);\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"
    calls = "".join(
        f"    ds_step_{idx}(tokens, state, checksum, {pos}U, "
        f"{operation_ids[name]}U);\n"
        for pos, name in enumerate(seq)
    )
    step_helper = (
        f"static void ds_step_{idx}(char tokens[DS_COUNT_{idx}], "
        "unsigned state[1], unsigned checksum[1], unsigned pos, "
        "unsigned op) {\n"
        f"    struct ds_metrics_{idx} before = ds_scan_{idx}(tokens);\n"
        "    unsigned slot = state[0] + pos + pos;\n"
        "    slot += before.errors + before.max_depth;\n"
        f"    while (slot >= DS_COUNT_{idx}) slot -= DS_COUNT_{idx};\n"
        f"    unsigned old = ds_token_index_{idx}(tokens[slot]);\n"
        "    unsigned value = before.matched + before.max_depth;\n"
        "    value += before.span_sum;\n"
        f"    value = ds_reduce_{idx}(value);\n"
        "    unsigned aux = before.errors + before.errors + before.errors;\n"
        "    aux += before.balanced + old;\n"
        f"    aux = ds_reduce_{idx}(aux);\n"
        "    switch (op) {\n"
        + operation_cases
        + "    default:\n"
        + "        return;\n"
        + "    }\n"
        "    unsigned token_index = old + state[0] + pos + 1U;\n"
        "    while (token_index >= 7U) token_index -= 7U;\n"
        f"    tokens[slot] = ds_palette_{idx}[token_index];\n"
        f"    struct ds_metrics_{idx} after = ds_scan_{idx}(tokens);\n"
        "    unsigned next_checksum = checksum[0] + state[0] + value + aux;\n"
        "    next_checksum += after.errors + after.max_depth;\n"
        "    next_checksum += after.span_sum + after.balanced;\n"
        f"    checksum[0] = ds_reduce_{idx}(next_checksum);\n"
        "}\n\n"
    )
    return (
        "#include <stddef.h>\n\n"
        f"#define DS_UMOD_{idx} {mod}U\n"
        f"#define DS_COUNT_{idx} {token_count}U\n\n"
        f"static unsigned ds_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= DS_UMOD_{idx}) value -= DS_UMOD_{idx};\n"
        "    return value;\n"
        "}\n\n"
        f"static unsigned ds_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    unsigned weight = 1U;\n"
        "    while (value != 0U) {\n"
        "        if ((value & 1U) != 0U) {\n"
        "            rem += weight;\n"
        f"            if (rem >= DS_UMOD_{idx}) rem -= DS_UMOD_{idx};\n"
        "        }\n"
        "        value >>= 1U;\n"
        "        weight += weight;\n"
        f"        if (weight >= DS_UMOD_{idx}) weight -= DS_UMOD_{idx};\n"
        "    }\n"
        "    return rem;\n"
        "}\n\n"
        f"static int ds_norm_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = ds_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = DS_UMOD_{idx} - rem;\n"
        "    return (int)rem;\n"
        "}\n\n"
        f"static const char ds_palette_{idx}[7] = {{'(', '[', '{{', 'x', ')', ']', '}}'}};\n\n"
        + f"struct ds_metrics_{idx} {{ unsigned matched, errors, max_depth, span_sum, balanced; }};\n\n"
        + f"static unsigned ds_token_index_{idx}(char token) {{\n"
        f"    for (unsigned i = 0U; i < 7U; ++i) if (ds_palette_{idx}[i] == token) return i;\n"
        "    return 3U;\n"
        "}\n\n"
        + f"static struct ds_metrics_{idx} ds_scan_{idx}(const char tokens[DS_COUNT_{idx}]) {{\n"
        f"    char stack[DS_COUNT_{idx}];\n"
        f"    size_t starts[DS_COUNT_{idx}];\n"
        "    size_t depth = 0U;\n"
        f"    struct ds_metrics_{idx} out = {{0U, 0U, 0U, 0U, 0U}};\n"
        f"    for (size_t pos = 0U; pos < DS_COUNT_{idx}; ++pos) {{\n"
        "        char token = tokens[pos];\n"
        "        if (token == '(' || token == '[' || token == '{') {\n"
        "            stack[depth] = token; starts[depth] = pos; ++depth;\n"
        "            if (depth > out.max_depth) out.max_depth = (unsigned)depth;\n"
        "        } else if (token == ')' || token == ']' || token == '}') {\n"
        "            char expected = token == ')' ? '(' : token == ']' ? '[' : '{';\n"
        "            if (depth > 0U && stack[depth - 1U] == expected) {\n"
        "                --depth; ++out.matched; out.span_sum += (unsigned)(pos - starts[depth]);\n"
        "            } else { ++out.errors; }\n"
        "        }\n"
        "    }\n"
        "    out.errors += (unsigned)depth; out.balanced = out.errors == 0U ? 1U : 0U;\n"
        "    return out;\n"
        "}\n\n"
        + step_helper
        + f"int {fn}(int seed) {{\n"
        f"    unsigned base = (unsigned)ds_norm_{idx}(seed);\n"
        f"    char tokens[DS_COUNT_{idx}];\n"
        f"    for (size_t pos = 0U; pos < DS_COUNT_{idx}; ++pos) {{\n"
        "        unsigned raw = base;\n"
        "        raw += (unsigned)pos;\n"
        "        raw += (unsigned)pos;\n"
        "        raw += (unsigned)pos;\n"
        "        raw += (unsigned)pos;\n"
        "        raw += (unsigned)pos;\n"
        "        unsigned lane = (unsigned)pos;\n"
        "        while (lane >= 3U) lane -= 3U;\n"
        "        raw += lane + lane;\n"
        "        while (raw >= 7U) raw -= 7U;\n"
        f"        tokens[pos] = ds_palette_{idx}[raw];\n"
        "    }\n"
        f"    struct ds_metrics_{idx} initial = ds_scan_{idx}(tokens);\n"
        f"    unsigned state_raw = base + DS_COUNT_{idx} + initial.errors;\n"
        "    unsigned state[1];\n"
        f"    state[0] = ds_reduce_{idx}(state_raw);\n"
        "    unsigned checksum[1] = {0U};\n"
        + calls
        + f"    struct ds_metrics_{idx} final = ds_scan_{idx}(tokens);\n"
        "    unsigned final_raw = checksum[0] + state[0] + final.matched;\n"
        "    final_raw += final.errors + final.span_sum;\n"
        f"    final_raw = ds_reduce_{idx}(final_raw);\n"
        "    return (int)final_raw;\n"
        "}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, seed, exp)
        for seed, exp in zip(seeds, exps)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": (
            "#include <assert.h>\nint %s(int seed);\n" % fn
            + "int main(void) {\n%s\n    return 0;\n}\n" % asserts
        ),
        "topic": _TOPIC,
    }


def gen_topic_96_tests(idx, complexity=0):
    """Return the canonical eight delimiter-parser mutation witnesses."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_96(seed, idx, complexity),
            discriminates_because="delimiter-parser-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_96.gen_tests = gen_topic_96_tests


def gen_topic_96_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Emit verifier-rejected off-by-one rows for the delimiter parser."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_96(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_96(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_input_validation": lambda code: (
                    _remove_topic_96_closer_validation(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "missing_input_validation": lambda seed: (
                    _oracle_topic_96_without_closer_validation(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "missing_input_validation"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_96.gen_negatives = gen_topic_96_negatives
