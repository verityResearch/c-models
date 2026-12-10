"""Bounded trie-prefix parser audit family."""

from functools import lru_cache

from ._bounded_array_family import _apply_op, _op_sequence

_TOPIC = "String Parsing: bounded trie prefix audit"
_OPS = (
    "window", "trace", "push", "rank", "gate", "clip",
    "merge", "span", "pivot", "fold", "mask", "sift",
)


def family_topic_103(idx, complexity=0):
    """Return a strict-C quadruplet for a genuine bounded prefix trie."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, word_count = _level_params(idx)
    seq = _op_sequence(idx, _OPS, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_103(seed, idx, complexity) for seed in seeds]
    code = _emit_code(idx, fn, mod, word_count, seq)
    instruction = (
        "Implement int %s(int seed): build a bounded four-symbol trie from %d "
        "seeded words, query exact and missing prefixes, track prefix and "
        "terminal multiplicities, insert each query through helpers %s, and "
        "return the modular trie audit checksum." %
        (fn, word_count, ", ".join(seq))
    )
    reasoning = (
        "%s normalizes every int seed without signed remainder or negating "
        "INT_MIN, then stores four child links, a prefix multiplicity, and a "
        "terminal multiplicity per node. Queries follow existing edges until "
        "the first missing symbol; insertion creates only missing nodes and "
        "increments the multiplicities on the traversed path. Capacity "
        "reserves four nodes for every initial and audit word. Bounded "
        "subtractive reduction, additive counters, and direct operation tags "
        "keep every array access and unsigned sum explicit. ISO C11 6.5.2.1 "
        "and SEI CERT ARR30-C, INT30-C, and INT32-C govern the bounds and "
        "arithmetic." % fn
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return 101 + idx % 47, 6 + (idx // 5) % 7


def _word(base, idx, slot):
    length = 2 + (base + slot + idx) % 3
    return [(base + slot * 3 + pos * 2 + idx) % 4 for pos in range(length)]


def _new_trie(capacity):
    return {
        "children": [[-1] * 4 for _ in range(capacity)],
        "prefix": [0] * capacity,
        "terminal": [0] * capacity,
        "nodes": 1,
    }


def _insert(trie, symbols):
    node = 0
    created = 0
    for symbol in symbols:
        nxt = trie["children"][node][symbol]
        if nxt < 0:
            assert trie["nodes"] < len(trie["children"])
            nxt = trie["nodes"]
            trie["nodes"] += 1
            trie["children"][node][symbol] = nxt
            created += 1
        node = nxt
        trie["prefix"][node] += 1
    trie["terminal"][node] += 1
    return created


def _query(trie, symbols):
    node = 0
    matched = 0
    for symbol in symbols:
        nxt = trie["children"][node][symbol]
        if nxt < 0:
            break
        node = nxt
        matched += 1
    prefix = trie["prefix"][node] if matched else 0
    terminal = trie["terminal"][node] if matched == len(symbols) else 0
    return matched, prefix, terminal, len(symbols) - matched


def _query_word(base, idx, word_count, state, pos):
    slot = (state + pos) % word_count
    source = _word(base, idx, slot)
    length = 1 + (state + pos) % len(source)
    query = source[:length]
    perturbed = (state + pos) % 2 == 1
    if perturbed:
        query[-1] = (query[-1] + 1) % 4
    return query, perturbed


def _apply_trie_op(name, state, value, aux, pos, mod):
    if name != "clip":
        return _apply_op(name, state, value, aux, pos, mod)
    threshold = 20 + pos % 5
    if value >= threshold:
        return (state + value + aux - threshold + mod) % mod
    return (state + threshold - value + aux) % mod


def _oracle(seed, idx, mod, word_count, seq, states=None):
    base = seed % mod
    capacity = 1 + (word_count + 7) * 4
    trie = _new_trie(capacity)
    for slot in range(word_count):
        _insert(trie, _word(base, idx, slot))
    state = (base + trie["nodes"] + word_count) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        query, perturbed = _query_word(base, idx, word_count, state, pos)
        if states is not None:
            states.add("query_perturbed" if perturbed else "query_source_prefix")
        matched, prefix, terminal, missing = _query(trie, query)
        if states is not None:
            states.add("query_full" if missing == 0 else "query_missing")
            states.add("match_none" if matched == 0 else "match_some")
            states.add("terminal_present" if terminal else "terminal_absent")
            states.add("prefix_multiple" if prefix > 1 else "prefix_single_or_zero")
        value = (matched * 5 + prefix * 3 + terminal * 7 + missing * 11) % mod
        aux = (trie["nodes"] + len(query) * 13 + pos) % mod
        if states is not None:
            if name == "gate":
                states.add("gate_%d" % ((state + value + aux + pos) % 4))
            elif name == "pivot":
                states.add("pivot_%d" % ((state + value + pos) % 5))
            elif name == "sift":
                states.add("sift_lt" if value < aux else "sift_ge")
            elif name == "clip":
                states.add("clip_high" if value >= 20 + pos % 5 else "clip_low")
        prior = state
        state = _apply_trie_op(name, state, value, aux, pos, mod)
        if states is not None:
            states.add("state_drop" if state < prior else "state_nondrop")
        created = _insert(trie, query)
        if states is not None:
            states.add("insert_duplicate" if created == 0 else "insert_new_path")
            states.add("created_many" if created > 1 else "created_zero_or_one")
        checksum = (checksum + state + value + aux + created + trie["nodes"]) % mod
    final_query, _ = _query_word(base, idx, word_count, state, len(seq))
    matched, prefix, terminal, missing = _query(trie, final_query)
    return (checksum + state + trie["nodes"] + matched + prefix + terminal + missing) % mod


def _oracle_topic_103(seed, idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    mod, word_count = _level_params(idx)
    return _oracle(seed, idx, mod, word_count, _op_sequence(idx, _OPS, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}


def _first_raw_query_length(seed, idx):
    """Return the first query length before source-word normalization."""
    mod, word_count = _level_params(idx)
    base = seed % mod
    trie = _new_trie(1 + (word_count + 7) * 4)
    for slot in range(word_count):
        _insert(trie, _word(base, idx, slot))
    state = (base + trie["nodes"] + word_count) % mod
    return 1 + state


def _missing_bounds_witness_oracle(seed, idx, complexity=0):
    """Classify witnesses whose unbounded first query exceeds its buffer."""
    if _first_raw_query_length(seed, idx) > 4:
        return dict(_MISSING_BOUNDS_EXPECTATION)
    return _oracle_topic_103(seed, idx, complexity)


def _remove_topic_103_first_query_length_bound(source, idx, complexity=0):
    """Heap-back the query and remove only its first length normalization."""
    del complexity
    public_idx = idx
    idx %= 1_000_000_000
    source = "#include <stdlib.h>\n\n" + source
    declaration = "unsigned query[4], created = 0U;"
    allocation = (
        "unsigned *query = malloc(sizeof(unsigned[4])); "
        "unsigned created = 0U; if (query == NULL) return -1;")
    if source.count(declaration) != 1:
        raise AssertionError("topic 103 query declaration drifted")
    source = source.replace(declaration, allocation, 1)
    first_length = (
        f"query_length_0 = 1U + tri_wrap_length_{idx}("
        "state, source_length);")
    if source.count(first_length) != 1:
        raise AssertionError("topic 103 first query-length bound drifted")
    source = source.replace(
        first_length,
        "query_length_0 = 1U + state;", 1)
    function_marker = f"int f_{public_idx}(int seed)"
    prefix, marker, body = source.partition(function_marker)
    if not marker:
        raise AssertionError("topic 103 entry function drifted")
    body = body.replace(
        "return -1;", "{ free(query); return -1; }")
    final_return = (
        f"return (int)tri_reduce_{idx}(checksum + state + trie.nodes + "
        "final_audit.matched + final_audit.prefix + final_audit.terminal + "
        "final_audit.missing);")
    if body.count(final_return) != 1:
        raise AssertionError("topic 103 final return drifted")
    body = body.replace(
        final_return, "free(query); " + final_return, 1)
    return prefix + marker + body


def _topic_103_branch_states(seed, idx, complexity):
    complexity = max(0, min(int(complexity), 3))
    mod, word_count = _level_params(idx)
    states = set()
    _oracle(seed, idx, mod, word_count, _op_sequence(idx, _OPS, 4 + complexity), states)
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    mod, _word_count = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    state_map = {seed: tuple(_topic_103_branch_states(seed, idx, level) for level in range(4)) for seed in candidates}
    output_map = {seed: tuple(_oracle_topic_103(seed, idx, level) for level in range(4)) for seed in candidates}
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
    boundaries = (-2147483648, 2147483647)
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
    raise AssertionError("no eight-witness trie-prefix cover")


def _emit_code(idx, fn, mod, word_count, seq):
    # Registry coordinates use family_index * 1_000_000_000 + local_index.
    # Preserve that public identity while keeping private C names compact.
    length_offset = idx % 3
    symbol_offset = idx % 4
    idx %= 1_000_000_000
    capacity = 1 + (word_count + 7) * 4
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
                "        while (lane >= 5U) lane -= 5U;\n"
                "        unsigned threshold = 20U + lane;\n"
                "        next += aux;\n"
                "        if (value >= threshold) {\n"
                f"            next += value + TRI_MOD_{idx}; next -= threshold;\n"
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
                f"        tail = tri_reduce_{idx}(tail);\n"
                "        next += value + aux + aux + tail;\n"
            )
        else:  # pragma: no cover - _OPS is closed above.
            raise ValueError(name)
        operation_cases += "        break;\n    }\n"

    operation_tags = ", ".join(
        f"{operation_ids[name]}U" for name in seq
    )
    return (
        f"#define TRI_MOD_{idx} {mod}U\n#define TRI_WORDS_{idx} {word_count}U\n"
        f"#define TRI_CAP_{idx} {capacity}U\n#define TRI_STEPS_{idx} {len(seq)}U\n\n"
        f"static unsigned tri_reduce_{idx}(unsigned value) {{\n"
        f"    while (value >= TRI_MOD_{idx}) value -= TRI_MOD_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned tri_reduce_full_{idx}(unsigned value) {{\n"
        "    unsigned rem = 0U;\n"
        "    for (unsigned bit = 32U; bit > 0U; --bit) {\n"
        "        rem += rem + ((value >> (bit - 1U)) & 1U);\n"
        f"        if (rem >= TRI_MOD_{idx}) rem -= TRI_MOD_{idx};\n"
        "    }\n    return rem;\n}\n\n"
        f"static unsigned tri_norm_seed_{idx}(int value) {{\n"
        "    unsigned magnitude = (unsigned)value;\n"
        "    if (value < 0) magnitude = 0U - magnitude;\n"
        f"    unsigned rem = tri_reduce_full_{idx}(magnitude);\n"
        f"    if (value < 0 && rem != 0U) rem = TRI_MOD_{idx} - rem;\n"
        "    return rem;\n}\n\n"
        f"static unsigned tri_wrap_word_{idx}(unsigned value) {{\n"
        f"    while (value >= TRI_WORDS_{idx}) value -= TRI_WORDS_{idx};\n"
        "    return value;\n}\n\n"
        f"static unsigned tri_wrap_length_{idx}(unsigned value, unsigned length) {{\n"
        "    while (value >= length) value -= length;\n"
        "    return value;\n}\n\n"
        f"static unsigned tri_reduce_three_{idx}(unsigned value) {{\n"
        "    while (value >= 3U) value -= 3U;\n"
        "    return value;\n}\n\n"
        f"static unsigned tri_reduce_four_{idx}(unsigned value) {{\n"
        "    while (value >= 4U) value -= 4U;\n"
        "    return value;\n}\n\n"
        + f"struct tri_store_{idx} {{ unsigned child[TRI_CAP_{idx}][4]; unsigned prefix[TRI_CAP_{idx}]; unsigned terminal[TRI_CAP_{idx}]; unsigned nodes; }};\n"
        + f"struct tri_query_{idx} {{ unsigned matched, prefix, terminal, missing; }};\n"
        + "\n"
        + f"static unsigned tri_word_{idx}(unsigned base, unsigned slot, unsigned out[4]) {{\n"
        + f"    unsigned length = 2U + tri_reduce_three_{idx}(base + slot + {length_offset}U);\n"
        + f"    unsigned symbol = base + slot + slot + slot + {symbol_offset}U;\n"
        + f"    for (unsigned pos = 0U; pos < length; ++pos) {{ out[pos] = tri_reduce_four_{idx}(symbol); symbol += 2U; }}\n"
        + "    return length;\n}\n\n"
        + f"static unsigned tri_insert_{idx}(struct tri_store_{idx} *trie, const unsigned symbols[4], unsigned length) {{\n"
        + "    unsigned node = 0U, created = 0U;\n"
        + "    for (unsigned pos = 0U; pos < length; ++pos) {\n"
        + "        unsigned symbol = symbols[pos], next = trie->child[node][symbol];\n"
        + f"        if (next == 0U) {{ if (trie->nodes >= TRI_CAP_{idx}) return TRI_CAP_{idx} + 1U; next = trie->nodes++; trie->child[node][symbol] = next; ++created; }}\n"
        + "        node = next; ++trie->prefix[node];\n"
        + "    }\n    ++trie->terminal[node];\n    return created;\n}\n\n"
        + f"static struct tri_query_{idx} tri_query_{idx}(const struct tri_store_{idx} *trie, const unsigned symbols[4], unsigned length) {{\n"
        + f"    struct tri_query_{idx} result = {{0U, 0U, 0U, length}}; unsigned node = 0U;\n"
        + "    while (result.matched < length) { unsigned next = trie->child[node][symbols[result.matched]]; if (next == 0U) break; node = next; ++result.matched; }\n"
        + "    if (result.matched > 0U) result.prefix = trie->prefix[node];\n"
        + "    if (result.matched == length) result.terminal = trie->terminal[node];\n"
        + "    result.missing = length - result.matched;\n    return result;\n}\n\n"
        + f"static unsigned tri_audit_value_{idx}(struct tri_query_{idx} audit) {{\n"
        + "    unsigned total = audit.matched + audit.matched + audit.matched;\n"
        + "    total += audit.matched + audit.matched;\n"
        + "    total += audit.prefix + audit.prefix + audit.prefix;\n"
        + "    total += audit.terminal + audit.terminal + audit.terminal + audit.terminal;\n"
        + "    total += audit.terminal + audit.terminal + audit.terminal;\n"
        + "    total += audit.missing + audit.missing + audit.missing + audit.missing;\n"
        + "    total += audit.missing + audit.missing + audit.missing + audit.missing;\n"
        + "    total += audit.missing + audit.missing + audit.missing;\n"
        + f"    return tri_reduce_{idx}(total);\n}}\n\n"
        + f"static unsigned tri_audit_aux_{idx}(unsigned nodes, unsigned length, unsigned pos) {{\n"
        + "    unsigned total = nodes + length + length + length + length;\n"
        + "    total += length + length + length + length;\n"
        + "    total += length + length + length + length + length;\n"
        + f"    return tri_reduce_{idx}(total + pos);\n}}\n\n"
        + f"static unsigned tri_apply_{idx}(unsigned state, unsigned value, unsigned aux, unsigned pos, unsigned op) {{\n"
        + "    unsigned next = state;\n    switch (op) {\n"
        + operation_cases
        + "    default:\n        return state;\n    }\n"
        + f"    return tri_reduce_{idx}(next);\n}}\n\n"
        + f"int {fn}(int seed) {{\n"
        + f"    unsigned base = tri_norm_seed_{idx}(seed);\n"
        + f"    struct tri_store_{idx} trie = {{0}}; trie.nodes = 1U;\n"
        + "    unsigned query[4], created = 0U;\n"
        + f"    for (unsigned slot = 0U; slot < TRI_WORDS_{idx}; ++slot) {{\n"
        + f"        unsigned length = tri_word_{idx}(base, slot, query);\n"
        + f"        created = tri_insert_{idx}(&trie, query, length);\n"
        + f"        if (created > TRI_CAP_{idx}) return -1;\n    }}\n"
        + f"    unsigned state = tri_reduce_{idx}(base + trie.nodes + TRI_WORDS_{idx}), checksum = 0U;\n"
        + f"    const unsigned operations[TRI_STEPS_{idx}] = {{{operation_tags}}};\n"
        + f"    for (unsigned pos = 0U; pos < TRI_STEPS_{idx}; ++pos) {{\n"
        + f"        unsigned source = tri_wrap_word_{idx}(state + pos);\n"
        + f"        unsigned source_length = tri_word_{idx}(base, source, query);\n"
        + "        unsigned query_length;\n"
        + "        if (pos == 0U) {\n"
        + f"            unsigned query_length_0 = 1U + tri_wrap_length_{idx}(state, source_length);\n"
        + "            query_length = query_length_0;\n"
        + f"        }} else query_length = 1U + tri_wrap_length_{idx}(state + pos, source_length);\n"
        + f"        if (((state + pos) & 1U) != 0U) query[query_length - 1U] = tri_reduce_four_{idx}(query[query_length - 1U] + 1U);\n"
        + f"        struct tri_query_{idx} audit = tri_query_{idx}(&trie, query, query_length);\n"
        + f"        unsigned value = tri_audit_value_{idx}(audit);\n"
        + f"        unsigned aux = tri_audit_aux_{idx}(trie.nodes, query_length, pos);\n"
        + f"        state = tri_apply_{idx}(state, value, aux, pos, operations[pos]);\n"
        + f"        created = tri_insert_{idx}(&trie, query, query_length);\n"
        + f"        if (created > TRI_CAP_{idx}) return -1;\n"
        + f"        checksum = tri_reduce_{idx}(checksum + state + value + aux + created + trie.nodes);\n"
        + "    }\n"
        + f"    unsigned final_source = tri_wrap_word_{idx}(state + {len(seq)}U);\n"
        + f"    unsigned final_source_length = tri_word_{idx}(base, final_source, query);\n"
        + f"    unsigned final_length = 1U + tri_wrap_length_{idx}(state + {len(seq)}U, final_source_length);\n"
        + f"    if (((state + {len(seq)}U) & 1U) != 0U) query[final_length - 1U] = tri_reduce_four_{idx}(query[final_length - 1U] + 1U);\n"
        + f"    struct tri_query_{idx} final_audit = tri_query_{idx}(&trie, query, final_length);\n"
        + f"    return (int)tri_reduce_{idx}(checksum + state + trie.nodes + final_audit.matched + final_audit.prefix + final_audit.terminal + final_audit.missing);\n}}\n"
    )


def _pack(fn, code, reasoning, instruction, seeds, exps):
    assert len(seeds) == 8 and len(set(exps)) >= 2
    assertions = "\n".join("    assert(%s(%d) == %d);" % (fn, seed, exp) for seed, exp in zip(seeds, exps))
    return {"instruction": instruction, "reasoning": reasoning, "code": code,
            "testbench": "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, assertions), "topic": _TOPIC}


def gen_topic_103_tests(idx, complexity=0):
    from sample_test_entry import TestEntry
    return [TestEntry(input=seed, expected=_oracle_topic_103(seed, idx, complexity),
                      discriminates_because="trie-prefix-seed:%d" % seed)
            for seed in _seeds_for_idx(idx)]


family_topic_103.gen_tests = gen_topic_103_tests


def gen_topic_103_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    from mutation_library import FamilyContext, gen_via_mutation_lib
    seeds = _seeds_for_idx(idx)
    quad = family_topic_103(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(signature="int f_%d(int seed)" % idx, entry_fn="f_%d" % idx,
                          oracle=lambda seed: _oracle_topic_103(seed, idx, complexity),
                          sample_inputs=seeds,
                          code_mutation_hooks={
                              "missing_bounds_check": lambda code: (
                                  _remove_topic_103_first_query_length_bound(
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


family_topic_103.gen_negatives = gen_topic_103_negatives
