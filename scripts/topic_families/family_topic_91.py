"""Bounded state-machine transition audit family.

This family exists to add non-composition structural novelty under the
normalized-code-skeleton duplicate bar. It emits a small deterministic
state-machine trace: the entry function builds a bounded tape from ``seed``,
then applies a per-sample sequence of transition helpers. The selected helper
set and call order vary with ``idx``; constants and ``f_<idx>`` names alone are
not the source of novelty.

Every helper keeps its result in ``[0, mod)`` with ``mod < 100``. The entry point
reduces ``seed`` before use, so forced INT_MIN/INT_MAX probes cannot overflow.
"""

from functools import lru_cache

_TOPIC = "Control-Flow Tracing: bounded state-machine transition audit"

_OPS = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "iota",
    "kappa",
    "lambda",
    "mu",
)

def family_topic_91(idx, complexity=0):
    """Return a strict-C quadruplet for a bounded state-machine trace."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mod, tape_len = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_91(seed, idx, complexity) for seed in seeds]

    code = _emit_code(idx, fn, mod, tape_len, seq)
    reasoning = _reasoning(idx, mod, tape_len, seq)
    instruction = (
        "Implement int %s(int seed): reduce the seed modulo %d, materialize a "
        "%d-cell bounded tape, then trace the state through the transition "
        "helpers %s. Return the modular checksum of the final trace."
        % (fn, mod, tape_len, ", ".join(seq))
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _level_params(idx):
    return (43 + idx % 41, 5 + (idx // 7) % 5)


def _op_sequence(idx, length):
    x = idx
    seq = []
    for pos in range(length):
        seq.append(_OPS[(x + pos * 5) % len(_OPS)])
        x //= len(_OPS)
    return seq


def _norm(x, mod):
    return ((x % mod) + mod) % mod


def _apply_op(name, state, value, pos, mod):
    state = _norm(state, mod)
    value = _norm(value, mod)
    pos = _norm(pos, mod)
    if name == "alpha":
        return (state + value + pos) % mod
    if name == "beta":
        if (value + pos) % 2:
            return (state + value * 2 + 1) % mod
        return (state + pos + 3) % mod
    if name == "gamma":
        branch = state % 3
        if branch == 0:
            return (value + pos + 5) % mod
        if branch == 1:
            return (state + value + 7) % mod
        return (state + pos + 11) % mod
    if name == "delta":
        acc = state
        for j in range(3):
            acc = (acc + value + pos + j) % mod
        return acc
    if name == "epsilon":
        slots = [state, value, (state + value + pos) % mod]
        return (slots[0] + 2 * slots[1] + slots[2]) % mod
    if name == "zeta":
        pivot = (mod // 2) + (pos % 3)
        if value >= pivot:
            return (state + value - pivot + mod) % mod
        return (state + pivot - value) % mod
    if name == "eta":
        if state < value:
            return (value - state + pos) % mod
        if state == value:
            return (state + pos + 13) % mod
        return (state - value + pos + 17) % mod
    if name == "theta":
        acc = state
        j = 0
        while j < 2:
            acc = (acc + value + j + pos) % mod
            j += 1
        return acc
    if name == "iota":
        return ((state * 3) % mod + value + pos) % mod
    if name == "kappa":
        mix = (state + value + pos) % mod
        return (mix + (mix % 5) * 2) % mod
    if name == "lambda":
        return ((state ^ value) + pos) % mod
    if name == "mu":
        acc = state
        for j in range(4):
            if ((value + j) % 2) == 0:
                acc = (acc + j + pos) % mod
            else:
                acc = (acc + value + j) % mod
        return acc
    raise ValueError(name)


def _oracle(seed, mod, tape_len, seq):
    base = _norm(seed, mod)
    tape = [(base + i * 7 + (i % 3) * 5) % mod for i in range(tape_len)]
    state = (base + tape_len) % mod
    checksum = 0
    for pos, name in enumerate(seq):
        value = tape[(pos * 3 + state) % tape_len]
        state = _apply_op(name, state, value, pos, mod)
        checksum = (checksum + state + value + pos) % mod
    return (checksum + state) % mod


def _oracle_topic_91(seed, idx, complexity=0):
    """Canonical state-machine oracle shared by positives and mutations."""
    complexity = max(0, min(int(complexity), 3))
    mod, tape_len = _level_params(idx)
    return _oracle(seed, mod, tape_len, _op_sequence(idx, 4 + complexity))


_MISSING_BOUNDS_EXPECTATION = {"failure_kind": "missing_bounds_check"}
_SIGNED_OVERFLOW_EXPECTATION = {"failure_kind": "signed_overflow"}


def _signed_overflow_witness_oracle(seed, idx, complexity):
    """Classify only witnesses whose tape-cell offset overflows signed int."""
    _mod, tape_len = _level_params(idx)
    for cell in range(tape_len):
        offset = cell * 7 + (cell % 3) * 5
        if seed > 2147483647 - offset or seed < -2147483648 - offset:
            return dict(_SIGNED_OVERFLOW_EXPECTATION)
    return _oracle_topic_91(seed, idx, complexity)


def _delay_topic_91_tape_normalization(source, idx):
    """Add each tape-cell offset to the raw signed seed before reduction."""
    canonical = "        tape[i] = norm_%d(base + offset);\n" % idx
    assert source.count(canonical) == 1
    return source.replace(
        canonical,
        "        int tape_raw = seed;\n"
        "        tape_raw += (int)offset;\n"
        "        tape[i] = norm_seed_%d(tape_raw);\n" % idx,
        1,
    )


def _missing_bounds_witness_oracle(seed, idx, complexity):
    """Every witness executes the final, deliberately unbounded tape read."""
    return dict(_MISSING_BOUNDS_EXPECTATION)


def _remove_topic_91_final_tape_bound(source, idx, complexity):
    """Heap-back the tape, then remove the final index normalization."""
    complexity = max(0, min(int(complexity), 3))
    _mod, tape_len = _level_params(idx)
    pos = 3 + complexity
    guard = (
        "    while (tape_index_%d >= %dU) tape_index_%d -= %dU;\n"
        % (pos, tape_len, pos, tape_len)
    )
    assert source.count(guard) == 1
    declaration = "    unsigned tape[%d];\n" % tape_len
    assert source.count("#include <stddef.h>\n") == 1
    assert source.count(declaration) == 1
    assert source.count("    return (int)norm_%d(checksum + state);\n" % idx) == 1
    mutated = source.replace(
        "#include <stddef.h>\n",
        "#include <stddef.h>\n#include <stdlib.h>\n",
        1,
    ).replace(
        declaration,
        "    unsigned *tape = malloc(%dU * sizeof *tape);\n"
        "    if (tape == NULL) return -1;\n" % tape_len,
        1,
    ).replace(guard, "", 1)
    return mutated.replace(
        "    return (int)norm_%d(checksum + state);\n" % idx,
        "    int result = (int)norm_%d(checksum + state);\n"
        "    free(tape);\n"
        "    return result;\n" % idx,
        1,
    )


def _topic_91_branch_states(seed, idx, complexity):
    """Observable index, transition, and helper-branch states for one tier."""
    complexity = max(0, min(int(complexity), 3))
    mod, tape_len = _level_params(idx)
    seq = _op_sequence(idx, 4 + complexity)
    base = _norm(seed, mod)
    tape = [(base + i * 7 + (i % 3) * 5) % mod for i in range(tape_len)]
    state = (base + tape_len) % mod
    states = set()
    for pos, name in enumerate(seq):
        raw_index = pos * 3 + state
        states.add("index_wrap" if raw_index >= tape_len else "index_direct")
        value = tape[raw_index % tape_len]
        if name == "beta":
            states.add("beta_odd" if (value + pos) % 2 else "beta_even")
        elif name == "gamma":
            states.add("gamma_%d" % (state % 3))
        elif name == "zeta":
            pivot = mod // 2 + pos % 3
            states.add("zeta_high" if value >= pivot else "zeta_low")
        elif name == "eta":
            states.add(
                "eta_lt" if state < value else
                "eta_eq" if state == value else
                "eta_gt"
            )
        elif name == "mu":
            states.update(("mu_even", "mu_odd"))
        prior = state
        state = _apply_op(name, state, value, pos, mod)
        states.add("state_drop" if state < prior else "state_nondrop")
    return states


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Eight signed witnesses covering every reachable residue-domain state."""
    mod, _tape_len = _level_params(idx)
    candidates = (-2147483648, 2147483647, *range(mod))
    reachable = [set() for _ in range(4)]
    for seed in candidates:
        for level in range(4):
            reachable[level].update(_topic_91_branch_states(seed, idx, level))
    selected = [-2147483648, 2147483647]
    covered = [set() for _ in range(4)]
    outputs = [set() for _ in range(4)]
    for seed in selected:
        for level in range(4):
            covered[level].update(_topic_91_branch_states(seed, idx, level))
            outputs[level].add(_oracle_topic_91(seed, idx, level))
    while len(selected) < 8 and (
        covered != reachable or any(len(level_outputs) < 2 for level_outputs in outputs)
    ):
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                len(_topic_91_branch_states(seed, idx, level) - covered[level])
                + int(
                    len(outputs[level]) < 2
                    and _oracle_topic_91(seed, idx, level) not in outputs[level]
                )
                for level in range(4)
            ),
        )
        selected.append(best)
        for level in range(4):
            covered[level].update(_topic_91_branch_states(best, idx, level))
            outputs[level].add(_oracle_topic_91(best, idx, level))
    for seed in candidates:
        if len(selected) == 8:
            break
        if seed not in selected:
            selected.append(seed)
    assert covered == reachable
    assert all(len(level_outputs) >= 2 for level_outputs in outputs)
    return tuple(selected)


def _emit_code(idx, fn, mod, tape_len, seq):
    used = []
    for name in seq:
        if name not in used:
            used.append(name)
    helpers = "".join(_HELPERS[name](idx, mod) for name in used)
    calls = []
    for pos, name in enumerate(seq):
        calls.append(
            "    unsigned tape_index_%d = state;\n"
            "    tape_index_%d += %dU;\n"
            "    while (tape_index_%d >= %dU) tape_index_%d -= %dU;\n"
            "    value = tape[tape_index_%d];\n"
            "    state = sm_%s_%d(state, value, %dU);\n"
            "    checksum = norm_%d(checksum + state + value + %dU);\n"
            % (
                pos,
                pos,
                pos * 3,
                pos,
                tape_len,
                pos,
                tape_len,
                pos,
                name,
                idx,
                pos,
                idx,
                pos,
            )
        )
    return (
        "#include <stddef.h>\n\n"
        "#define SM_MOD_%d %d\n\n" % (idx, mod)
        + "static unsigned norm_%d(unsigned x) {\n" % idx
        + "    while (x >= (unsigned)SM_MOD_%d) {\n" % idx
        + "        x -= (unsigned)SM_MOD_%d;\n" % idx
        + "    }\n"
        + "    return x;\n"
        + "}\n\n"
        + "static unsigned norm_seed_%d(int seed) {\n" % idx
        + "    int rem = seed %% SM_MOD_%d;\n" % idx
        + "    if (rem < 0) {\n"
        + "        rem += SM_MOD_%d;\n" % idx
        + "    }\n"
        + "    return (unsigned)rem;\n"
        + "}\n\n"
        + helpers
        + "int %s(int seed) {\n" % fn
        + "    unsigned base = norm_seed_%d(seed);\n" % idx
        + "    unsigned tape[%d];\n" % tape_len
        + "    for (size_t i = 0; i < %d; ++i) {\n" % tape_len
        + "        unsigned lane = (unsigned)i;\n"
        + "        while (lane >= 3U) lane -= 3U;\n"
        + "        unsigned offset = 0U;\n"
        + "        for (size_t step = 0; step < i; ++step) offset += 7U;\n"
        + "        if (lane == 1U) offset += 5U;\n"
        + "        else if (lane == 2U) offset += 10U;\n"
        + "        tape[i] = norm_%d(base + offset);\n" % idx
        + "    }\n"
        + "    unsigned state = norm_%d(base + %dU);\n" % (idx, tape_len)
        + "    unsigned checksum = 0U;\n"
        + "    unsigned value = 0U;\n"
        + "".join(calls)
        + "    return (int)norm_%d(checksum + state);\n" % idx
        + "}\n"
    )


def _reasoning(idx, mod, tape_len, seq):
    return (
        "f_%d traces a bounded deterministic state machine over %d tape cells. "
        "The seed is first reduced by a floored modulo under SM_MOD=%d, and each "
        "tape cell, state update, and checksum is immediately reduced back into "
        "[0,%d). The transition helpers (%s) use a bounded unsigned domain, small "
        "multiplication, switch/if control flow, and fixed tiny loops; per ISO "
        "C11 6.8.4.2 and 6.8.5 their control flow is defined, and per SEI CERT "
        "INT30-C/INT32-C no signed intermediate can overflow because every value "
        "is below %d before the next reduction. Predicting the return value "
        "requires tracing the state and checksum through the listed transitions, "
        "so the testbench discriminates against a constant-return stub."
        % (idx, tape_len, mod, mod, ", ".join(seq), mod)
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


def _h_alpha(idx, mod):
    return (
        "static int sm_alpha_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    return norm_%d(state + value + pos);\n" % idx
        + "}\n\n"
    )


def _h_beta(idx, mod):
    return (
        "static int sm_beta_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    state = norm_%d(state);\n" % idx
        + "    value = norm_%d(value);\n" % idx
        + "    pos = norm_%d(pos);\n" % idx
        + "    unsigned parity = value;\n"
        + "    parity += pos;\n"
        + "    while (parity >= 2U) parity -= 2U;\n"
        + "    if (parity != 0U) {\n"
        + "        return norm_%d(state + value + value + 1U);\n" % idx
        + "    }\n"
        + "    return norm_%d(state + pos + 3U);\n" % idx
        + "}\n\n"
    )


def _h_gamma(idx, mod):
    return (
        "static int sm_gamma_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    unsigned branch = state;\n"
        + "    while (branch >= 3U) branch -= 3U;\n"
        + "    switch (branch) {\n"
        + "    case 0U: return norm_%d(value + pos + 5U);\n" % idx
        + "    case 1U: return norm_%d(state + value + 7U);\n" % idx
        + "    default: return norm_%d(state + pos + 11U);\n" % idx
        + "    }\n"
        + "}\n\n"
    )


def _h_delta(idx, mod):
    return (
        "static int sm_delta_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    unsigned acc = state;\n"
        + "    for (unsigned j = 0U; j < 3U; ++j) {\n"
        + "        acc = norm_%d(acc + value + pos + j);\n" % idx
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
    )


def _h_epsilon(idx, mod):
    return (
        "static int sm_epsilon_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    state = norm_%d(state);\n" % idx
        + "    value = norm_%d(value);\n" % idx
        + "    pos = norm_%d(pos);\n" % idx
        + "    unsigned slots[3];\n"
        + "    slots[0] = state;\n"
        + "    slots[1] = value;\n"
        + "    slots[2] = norm_%d(state + value + pos);\n" % idx
        + "    return norm_%d(slots[0] + slots[1] + slots[1] + slots[2]);\n" % idx
        + "}\n\n"
    )


def _h_zeta(idx, mod):
    return (
        "static int sm_zeta_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    unsigned lane = pos;\n"
        + "    while (lane >= 3U) lane -= 3U;\n"
        + "    unsigned pivot = ((unsigned)SM_MOD_%d / 2U) + lane;\n" % idx
        + "    if (value >= pivot) {\n"
        + "        return norm_%d(state + value - pivot + "
        "(unsigned)SM_MOD_%d);\n" %
        (idx, idx)
        + "    }\n"
        + "    return norm_%d(state + pivot - value);\n" % idx
        + "}\n\n"
    )


def _h_eta(idx, mod):
    return (
        "static int sm_eta_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    if (state < value) {\n"
        + "        return norm_%d(value - state + pos);\n" % idx
        + "    }\n"
        + "    if (state == value) {\n"
        + "        return norm_%d(state + pos + 13U);\n" % idx
        + "    }\n"
        + "    return norm_%d(state - value + pos + 17U);\n" % idx
        + "}\n\n"
    )


def _h_theta(idx, mod):
    return (
        "static int sm_theta_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    unsigned acc = state;\n"
        + "    unsigned j = 0U;\n"
        + "    while (j < 2U) {\n"
        + "        acc = norm_%d(acc + value + j + pos);\n" % idx
        + "        ++j;\n"
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
    )


def _h_iota(idx, mod):
    return (
        "static int sm_iota_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    state = norm_%d(state);\n" % idx
        + "    value = norm_%d(value);\n" % idx
        + "    pos = norm_%d(pos);\n" % idx
        + "    return norm_%d(state + state + state + value + pos);\n" % idx
        + "}\n\n"
    )


def _h_kappa(idx, mod):
    return (
        "static int sm_kappa_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    state = norm_%d(state);\n" % idx
        + "    value = norm_%d(value);\n" % idx
        + "    pos = norm_%d(pos);\n" % idx
        + "    unsigned mix = norm_%d(state + value + pos);\n" % idx
        + "    unsigned tail = mix;\n"
        + "    while (tail >= 5U) tail -= 5U;\n"
        + "    return norm_%d(mix + tail + tail);\n" % idx
        + "}\n\n"
    )


def _h_lambda(idx, mod):
    return (
        "static int sm_lambda_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    return norm_%d((state ^ value) + pos);\n" % idx
        + "}\n\n"
    )


def _h_mu(idx, mod):
    return (
        "static int sm_mu_%d(unsigned state, unsigned value, "
        "unsigned pos) {\n" % idx
        + "    unsigned acc = state;\n"
        + "    for (unsigned j = 0U; j < 4U; ++j) {\n"
        + "        unsigned parity = value;\n"
        + "        parity += j;\n"
        + "        while (parity >= 2U) parity -= 2U;\n"
        + "        if (parity == 0U) {\n"
        + "            acc = norm_%d(acc + j + pos);\n" % idx
        + "        } else {\n"
        + "            acc = norm_%d(acc + value + j);\n" % idx
        + "        }\n"
        + "    }\n"
        + "    return acc;\n"
        + "}\n\n"
    )


_HELPERS = {
    "alpha": _h_alpha,
    "beta": _h_beta,
    "gamma": _h_gamma,
    "delta": _h_delta,
    "epsilon": _h_epsilon,
    "zeta": _h_zeta,
    "eta": _h_eta,
    "theta": _h_theta,
    "iota": _h_iota,
    "kappa": _h_kappa,
    "lambda": _h_lambda,
    "mu": _h_mu,
}


def gen_topic_91_tests(idx, complexity=0):
    """Signed witnesses spanning reachable state-machine control flow."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_91(seed, idx, complexity),
            discriminates_because="state-machine-trace-seed:%d" % seed,
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_91.gen_tests = gen_topic_91_tests


def gen_topic_91_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and missing-bound negatives for state-machine traces."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_91(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_91(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "missing_bounds_check": lambda code: (
                    _remove_topic_91_final_tape_bound(code, idx, complexity)),
                "signed_overflow": lambda code: (
                    _delay_topic_91_tape_normalization(code, idx)),
            },
            oracle_mutation_hooks={
                "missing_bounds_check": lambda seed: (
                    _missing_bounds_witness_oracle(seed, idx, complexity)),
                "signed_overflow": lambda seed: (
                    _signed_overflow_witness_oracle(seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=[
            "off_by_one", "missing_bounds_check", "signed_overflow"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_91.gen_negatives = gen_topic_91_negatives
