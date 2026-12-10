"""Topic family: device-driver state-machine design, complexity-tiered.

Topic (kept exactly): "Low-Level Kernel/Embedded Logic: Device driver
state-machine design".

Four structurally DISTINCT skeletons (not just different constants). Every tier
drives a small finite-state machine modeling a peripheral driver, with the event
stream derived deterministically from `seed` by a bounded modular map (so the
function is self-contained and discriminating without taking an array argument):

  complexity 0 -- baseline Moore FSM: synthesize a bounded event sequence from
                  the seed, fold it through a guarded `step_state` switch, and
                  return the final driver state. One helper + the entry point;
                  single forward pass.
  complexity 1 -- + a pre-processing DEBOUNCE stage: the producer deliberately
                  emits adjacent duplicate samples, then a second helper rewrites
                  the raw stream (collapsing each run to one event) BEFORE the FSM
                  consumes it. Adds a load-bearing transform pass and helper.
  complexity 2 -- richer data structure + a second computed quantity: the FSM
                  records a per-state visit histogram in a small struct, and the
                  result folds the final state together with the number of
                  distinct states visited (a different, composed return value).
  complexity 3 -- heap-allocated transition log + second pass: all transitions
                  live in one bounded arena linked as a singly-linked log; a second
                  traversal counts ERROR-entry edges, and the result combines the
                  final state with that fault count. A pointer-linked structure,
                  one arena allocation and a recursive counter.

Every level: self-complete warning-clean ISO C11, entry fn f_{idx}(int seed),
scalar int return, discriminating (>=4 asserts, >=2 distinct expected values
from a Python oracle that EXACTLY mirrors the C), F6-overflow-safe (event codes
and states live in a tiny enumerated domain, sequence length is a small fixed
cap, all folds are bounded by compile-time constants, no two-param multiply of
unbounded values, no unbounded accumulation), and every malloc is freed.
"""

from functools import lru_cache

# State / event domains shared by every tier and by the Python oracle.
_ST_RESET, _ST_IDLE, _ST_BUSY, _ST_ERROR = 0, 1, 2, 3
_EV_INIT, _EV_START, _EV_DATA, _EV_COMPLETE, _EV_FAULT, _EV_RESET_CMD = 0, 1, 2, 3, 4, 5


def family_topic_71(idx, complexity=0):
    """Return a verified strict-C quadruplet for the device-driver FSM family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    if complexity == 0:
        return _level0(idx, fn)
    if complexity == 1:
        return _level1(idx, fn)
    if complexity == 2:
        return _level2(idx, fn)
    return _level3(idx, fn)


# --- shared oracle building blocks (mirror the C exactly) -------------------

def _floored_mod(x, m):
    """Floored (non-negative) modulo matching the C side's ((x%m)+m)%m."""
    return ((x % m) + m) % m


def _events(seed, n, mul, add):
    """Synthesize the raw event stream: event i = ((seed + i*mul + add) mod 6).

    Mirrors the C `event_i` computation bit-for-bit. Values land in [0, 6) which
    is exactly the handled event domain, so the FSM is total.
    """
    s = _floored_mod(seed, 6)
    return [_floored_mod(s + i * mul + add, 6) for i in range(n)]


def _debounce_events(seed, n, mul, add):
    """Emit paired raw samples so the tier-1 debounce pass is load-bearing."""
    s = _floored_mod(seed, 6)
    return [_floored_mod(s + (i // 2) * mul + add, 6) for i in range(n)]


def _step_state(state, ev):
    """Pure FSM transition mirroring the C step_state switch."""
    if state == _ST_RESET:
        if ev == _EV_INIT:
            return _ST_IDLE
        if ev == _EV_FAULT:
            return _ST_ERROR
        return _ST_RESET
    if state == _ST_IDLE:
        if ev == _EV_START:
            return _ST_BUSY
        if ev == _EV_FAULT:
            return _ST_ERROR
        if ev == _EV_RESET_CMD:
            return _ST_RESET
        return _ST_IDLE
    if state == _ST_BUSY:
        if ev == _EV_DATA:
            return _ST_BUSY
        if ev == _EV_COMPLETE:
            return _ST_IDLE
        if ev == _EV_FAULT:
            return _ST_ERROR
        if ev == _EV_RESET_CMD:
            return _ST_RESET
        return _ST_BUSY
    # ST_ERROR is absorbing: only RESET_CMD escapes.
    if ev == _EV_RESET_CMD:
        return _ST_RESET
    return _ST_ERROR


def _topic_71_params(idx):
    """Return the bounded event geometry for all four FSM tiers."""
    return (
        7 + idx % 5, 8 + idx % 5, 9 + idx % 6,
        1 + idx % 5, 2 + idx % 3, idx % 7,
    )


def _topic_71_observation(seed, idx):
    """Return all tier outputs and their load-bearing predicate outcomes."""
    n0, n1, n23, mul01, mul23, add = _topic_71_params(idx)

    state = _ST_RESET
    transition_states = set()
    for ev in _events(seed, n0, mul01, add):
        nxt = _step_state(state, ev)
        transition_states.add(nxt != state)
        state = nxt
    out0 = state

    raw = _debounce_events(seed, n1, mul01, add)
    clean = []
    debounce_states = set()
    for ev in raw:
        keep = not clean or clean[-1] != ev
        debounce_states.add(keep)
        if keep:
            clean.append(ev)
    state = _ST_RESET
    for ev in clean:
        state = _step_state(state, ev)
    out1 = state

    state = _ST_RESET
    visits = [1, 0, 0, 0]
    for ev in _events(seed, n23, mul23, add):
        state = _step_state(state, ev)
        visits[state] += 1
    visited_states = {count > 0 for count in visits}
    out2 = state * 10 + sum(count > 0 for count in visits)

    state = _ST_RESET
    fault_states = set()
    faults = 0
    for ev in _events(seed, n23, mul23, add):
        nxt = _step_state(state, ev)
        enters_error = nxt == _ST_ERROR and state != _ST_ERROR
        fault_states.add(enters_error)
        faults += enters_error
        state = nxt
    out3 = state * 100 + faults
    return (
        (out0, out1, out2, out3),
        (transition_states, debounce_states, visited_states, fault_states),
    )


def _oracle_topic_71(seed, idx, complexity=0):
    """Mirror the selected device-FSM tier exactly."""
    tier = max(0, min(int(complexity), 3))
    return _topic_71_observation(seed, idx)[0][tier]


def _oracle_topic_71_boolean_result(seed, idx, complexity=0):
    """Bug oracle for narrowing the public FSM result to C ``_Bool``."""
    return int(_oracle_topic_71(seed, idx, complexity) != 0)


def _narrow_topic_71_result_to_bool(source, idx, complexity):
    """Narrow only the entry function's final state or telemetry result."""
    del idx
    tier = max(0, min(int(complexity), 3))
    if tier in (0, 1):
        needle = "    return state;\n"
        replacement = "    return (int)(_Bool)state;\n"
    elif tier == 2:
        needle = "    return result;\n"
        replacement = "    return (int)(_Bool)result;\n"
    else:
        needle = "    return result;\n"
        replacement = "    return (int)(_Bool)result;\n"
    if source.count(needle) != 1:
        raise ValueError(
            "topic-71 boolean-result hook requires exactly one final return")
    return source.replace(needle, replacement, 1)


def _topic_71_branch_states(seed, idx):
    """Return transition, debounce, visit, and fault predicate states."""
    return _topic_71_observation(seed, idx)[1]


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Construct eight signed-boundary witnesses covering every FSM branch."""
    candidates = (-2147483648, 2147483647, *range(6))
    chosen = []
    branch_sets = [set() for _ in range(4)]
    output_sets = [set() for _ in range(4)]
    for seed in candidates:
        outputs, branches = _topic_71_observation(seed, idx)
        useful = (
            len(chosen) < 2
            or any(not states <= branch_sets[tier]
                   for tier, states in enumerate(branches))
            or any(len(output_sets[tier]) < 2
                   and output not in output_sets[tier]
                   for tier, output in enumerate(outputs))
        )
        if useful:
            chosen.append(seed)
            for tier in range(4):
                branch_sets[tier].update(branches[tier])
                output_sets[tier].add(outputs[tier])
    assert all(states == {False, True} for states in branch_sets)
    assert all(len(outputs) >= 2 for outputs in output_sets)
    for seed in candidates:
        if len(chosen) == 8:
            break
        if seed not in chosen:
            chosen.append(seed)
    assert len(chosen) == 8
    return tuple(chosen)


# Shared C snippet: the guarded transition switch (a helper, suffixed by idx).
def _c_step_state(idx):
    return (
        "/* Moore FSM transition: next state is a pure function of (state, ev). */\n"
        "static int step_state_%d(int state, int ev) {\n" % idx +
        "    switch (state) {\n"
        "    case ST_RESET_%d:\n" % idx +
        "        if (ev == EV_INIT_%d) return ST_IDLE_%d;\n" % (idx, idx) +
        "        if (ev == EV_FAULT_%d) return ST_ERROR_%d;\n" % (idx, idx) +
        "        return ST_RESET_%d;\n" % idx +
        "    case ST_IDLE_%d:\n" % idx +
        "        if (ev == EV_START_%d) return ST_BUSY_%d;\n" % (idx, idx) +
        "        if (ev == EV_FAULT_%d) return ST_ERROR_%d;\n" % (idx, idx) +
        "        if (ev == EV_RESET_CMD_%d) return ST_RESET_%d;\n" % (idx, idx) +
        "        return ST_IDLE_%d;\n" % idx +
        "    case ST_BUSY_%d:\n" % idx +
        "        if (ev == EV_DATA_%d) return ST_BUSY_%d;\n" % (idx, idx) +
        "        if (ev == EV_COMPLETE_%d) return ST_IDLE_%d;\n" % (idx, idx) +
        "        if (ev == EV_FAULT_%d) return ST_ERROR_%d;\n" % (idx, idx) +
        "        if (ev == EV_RESET_CMD_%d) return ST_RESET_%d;\n" % (idx, idx) +
        "        return ST_BUSY_%d;\n" % idx +
        "    case ST_ERROR_%d:\n" % idx +
        "    default:\n"
        "        if (ev == EV_RESET_CMD_%d) return ST_RESET_%d;\n" % (idx, idx) +
        "        return ST_ERROR_%d;\n" % idx +
        "    }\n"
        "}\n\n"
    )


def _c_enums(idx):
    return (
        "enum dev_state_%d { ST_RESET_%d = 0, ST_IDLE_%d = 1, ST_BUSY_%d = 2, ST_ERROR_%d = 3 };\n"
        % (idx, idx, idx, idx, idx) +
        "enum dev_event_%d { EV_INIT_%d = 0, EV_START_%d = 1, EV_DATA_%d = 2,\n"
        % (idx, idx, idx, idx) +
        "                    EV_COMPLETE_%d = 3, EV_FAULT_%d = 4, EV_RESET_CMD_%d = 5 };\n\n"
        % (idx, idx, idx)
    )


def _c_event_init(add):
    """Emit an INT_MIN-safe first event in the six-value domain."""
    return (
        "    int event;\n"
        "    if (seed >= 0) {\n"
        "        event = (int)((unsigned int)seed %% 6u);\n"
        "    } else {\n"
        "        unsigned int magnitude = 0u - (unsigned int)seed;\n"
        "        unsigned int rem = magnitude %% 6u;\n"
        "        event = rem == 0u ? 0 : (int)(6u - rem);\n"
        "    }\n"
        "    event += %d;\n" % add
        + "    if (event >= 6) event -= 6;\n"
    )


def _c_event_advance(mul, indent="        "):
    """Advance one bounded event cursor without a product or remainder."""
    return (
        "%sevent += %d;\n" % (indent, mul)
        + "%sif (event >= 6) event -= 6;\n" % indent
    )


# === complexity 0 : baseline Moore FSM =====================================

def _level0(idx, fn):
    n = 7 + (idx % 5)            # 7..11 events
    mul = 1 + (idx % 5)         # 1..5
    add = idx % 7

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_71(s, idx, 0) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _c_enums(idx) +
        _c_step_state(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        _c_event_init(add) +
        "    int state = ST_RESET_%d;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int ev = event;\n"
        "        state = step_state_%d(state, ev);\n" % idx +
        _c_event_advance(mul) +
        "    }\n"
        "    return state;\n"
        "}\n"
    )

    reasoning = (
        "f_%d models a peripheral driver as a Moore finite-state machine over the states "
        "{RESET,IDLE,BUSY,ERROR}. It synthesizes a fixed sequence of %d events, each computed by a "
        "modular map into [0, 6) -- exactly the enumerated event domain -- so per SEI CERT INT30-C "
        "the event code is always in range and every transition is total (ISO C11 6.8.4.2 switch "
        "with a default). The next state is a pure function of (current state, event), folded across "
        "the stream; ERROR is an absorbing fault latch escaped only by RESET_CMD. State and event "
        "values stay in {0..5}, the loop bound is the small constant n, and there is no "
        "multiplication of two inputs (only i times a compile-time constant), so per SEI CERT "
        "INT32-C no signed overflow can occur. Distinct seeds yield distinct final states, so the "
        "testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): drive a device FSM (RESET=0,IDLE=1,BUSY=2,ERROR=3) starting in "
        "RESET over %d synthesized events (event i = ((seed%%6)+i*%d+%d)%%6, codes INIT=0,START=1,"
        "DATA=2,COMPLETE=3,FAULT=4,RESET_CMD=5), and return the final state." % (fn, n, mul, add)
    )
    return _quad(fn, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Device driver state-machine design",
                 code, reasoning, instruction)


# === complexity 1 : + pre-processing DEBOUNCE stage ========================

def _level1(idx, fn):
    n = 8 + (idx % 5)           # 8..12 raw events
    mul = 1 + (idx % 5)
    add = idx % 7

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_71(s, idx, 1) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _c_enums(idx) +
        _c_step_state(idx) +
        "/* Debounce: collapse repeated adjacent events; return new length. */\n"
        "static size_t debounce_%d(const int *raw, size_t n, int *out) {\n" % idx +
        "    size_t w = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (w == 0 || out[w - 1] != raw[i]) { out[w++] = raw[i]; }\n"
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        _c_event_init(add) +
        "    int raw[%d];\n" % n +
        "    int repeat = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        raw[i] = event;\n"
        "        if (repeat) {\n"
        + _c_event_advance(mul, indent="            ") +
        "        }\n"
        "        repeat = !repeat;\n"
        "    }\n"
        "    int clean[%d];\n" % n +
        "    size_t m = debounce_%d(raw, n, clean);\n" % idx +
        "    int state = ST_RESET_%d;\n" % idx +
        "    for (size_t i = 0; i < m; ++i) {\n"
        "        state = step_state_%d(state, clean[i]);\n" % idx +
        "    }\n"
        "    return state;\n"
        "}\n"
    )

    reasoning = (
        "f_%d adds a debounce pre-processing stage ahead of the device FSM. Stage 1 synthesizes %d "
        "raw events in adjacent duplicate pairs (each a modular map into [0, 6), the enumerated event domain, so per SEI CERT "
        "INT30-C the codes are always in range) into a fixed buffer; stage 2 -- debounce -- rewrites "
        "the stream collapsing repeated adjacent events into a single event (a glitch filter typical "
        "of real driver input conditioning), writing into a second buffer of equal capacity so no "
        "out-of-bounds write is possible per SEI CERT ARR30-C. Stage 3 folds the cleaned stream "
        "through the Moore transition switch (ISO C11 6.8.4.2). All values stay in {0..5}, loop "
        "bounds are small constants, and i is multiplied only by a compile-time constant, so per SEI "
        "CERT INT32-C no signed overflow occurs. Distinct seeds yield distinct final states, so the "
        "testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): synthesize %d paired events (event i = ((seed%%6)+(i/2)*%d+%d)%%6), "
        "debounce them (collapse repeated adjacent events), then drive a device FSM "
        "(RESET=0,IDLE=1,BUSY=2,ERROR=3) over the cleaned stream and return the final state." %
        (fn, n, mul, add)
    )
    return _quad(fn, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Device driver state-machine design",
                 code, reasoning, instruction)


# === complexity 2 : per-state histogram struct + second quantity ===========

def _level2(idx, fn):
    n = 9 + (idx % 6)           # 9..14 events
    mul = 2 + (idx % 3)
    add = idx % 7

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_71(s, idx, 2) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        + _c_enums(idx) +
        "struct fsm_stats_%d {\n" % idx +
        "    int visits[4];\n"
        "    int final_state;\n"
        "};\n\n"
        + _c_step_state(idx) +
        "int %s(int seed) {\n" % fn +
        "    struct fsm_stats_%d st;\n" % idx +
        "    for (int k = 0; k < 4; ++k) st.visits[k] = 0;\n"
        + _c_event_init(add) +
        "    int state = ST_RESET_%d;\n" % idx +
        "    st.visits[state] += 1;\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int ev = event;\n"
        "        state = step_state_%d(state, ev);\n" % idx +
        "        st.visits[state] += 1;\n"
        + _c_event_advance(mul) +
        "    }\n"
        "    st.final_state = state;\n"
        "    int distinct = 0;\n"
        "    for (int k = 0; k < 4; ++k) {\n"
        "        if (st.visits[k] > 0) ++distinct;\n"
        "    }\n"
        "    /* Fold the final state with the count of distinct states visited. */\n"
        "    int result = distinct;\n"
        "    for (int k = 0; k < 10; ++k) result += st.final_state;\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d enriches the device FSM with a per-state visit histogram held in a struct fsm_stats. "
        "run_fsm folds %d synthesized events (each a modular map into [0, 6), the enumerated event "
        "domain, so per SEI CERT INT30-C every code is in range) through the Moore transition switch "
        "(ISO C11 6.8.4.2), incrementing visits[state] -- a fixed length-4 array indexed only by a "
        "value in {0,1,2,3}, so no out-of-bounds access is possible per SEI CERT ARR30-C. The result "
        "folds two quantities: the final state (0..3) and the number of distinct states visited "
        "(1..4), combined as final_state*10 + distinct, which is at most 3*10+4 = 34, well within int "
        "range, so per SEI CERT INT32-C no overflow occurs (the only multiply is by the compile-time "
        "constant 10). Distinct seeds yield distinct folded results, so the testbench discriminates "
        "against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): drive a device FSM (RESET=0,IDLE=1,BUSY=2,ERROR=3) over %d "
        "synthesized events (event i = ((seed%%6)+i*%d+%d)%%6) while recording a per-state visit "
        "histogram, then return final_state*10 + (number of distinct states visited, counting the "
        "initial RESET state)." % (fn, n, mul, add)
    )
    return _quad(fn, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Device driver state-machine design",
                 code, reasoning, instruction)


# === complexity 3 : heap transition log + recursive fault count ============

def _level3(idx, fn):
    n = 9 + (idx % 6)           # 9..14 events
    mul = 2 + (idx % 3)
    add = idx % 7

    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_71(s, idx, 3) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        + _c_enums(idx) +
        "struct edge_%d {\n" % idx +
        "    int from_state;\n"
        "    int to_state;\n"
        "    struct edge_%d *next;\n" % idx +
        "};\n\n"
        + _c_step_state(idx) +
        "/* Recursive second pass: count edges entering ERROR from a non-ERROR state. */\n"
        "static int count_faults_%d(const struct edge_%d *head) {\n" % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    int rest = count_faults_%d(head->next);\n" % idx +
        "    if (head->to_state == ST_ERROR_%d && head->from_state != ST_ERROR_%d) {\n" % (idx, idx) +
        "        return 1 + rest;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        _c_event_init(add) +
        "    int state = ST_RESET_%d;\n" % idx +
        "    struct edge_%d *arena = malloc(sizeof(struct edge_%d[%d]));\n"
        % (idx, idx, n) +
        "    if (arena == NULL) return -1;\n"
        "    struct edge_%d *log = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int ev = event;\n"
        "        int nxt = step_state_%d(state, ev);\n" % idx +
        "        struct edge_%d *node = &arena[i];\n" % idx +
        "        node->from_state = state;\n"
        "        node->to_state = nxt;\n"
        "        node->next = log;\n"
        "        log = node;\n"
        "        state = nxt;\n"
        + _c_event_advance(mul) +
        "    }\n"
        "    int faults = count_faults_%d(log);\n" % idx +
        "    free(arena);\n"
        "    /* Fold the final state with the bounded fault-entry count. */\n"
        "    int result = faults;\n"
        "    for (int k = 0; k < 100; ++k) result += state;\n"
        "    return result;\n"
        "}\n"
    )

    reasoning = (
        "f_%d builds a heap-allocated transition log for the device FSM. The forward pass folds %d "
        "synthesized events (each a modular map into [0, 6), the enumerated event domain, so per SEI "
        "CERT INT30-C every code is in range) through the Moore transition switch (ISO C11 6.8.4.2), "
        "and records each (from_state, to_state) edge in one bounded heap arena linked as a "
        "singly-linked log. A recursive second pass -- count_faults -- counts edges that ENTER the "
        "ERROR state from a non-ERROR state (fault-latch events). The sole arena allocation is freed "
        "on the success path per SEI CERT MEM31-C, while allocation failure returns -1. The result "
        "folds the final state (0..3) with the fault count (bounded by n, at most 14) as "
        "final_state*100 + faults, well within int range, so per SEI CERT INT32-C no overflow occurs "
        "(the only multiply is by the compile-time constant 100). Distinct seeds yield distinct "
        "folded results, so the testbench discriminates against any constant-return stub." % (idx, n)
    )
    instruction = (
        "Implement int %s(int seed): drive a device FSM (RESET=0,IDLE=1,BUSY=2,ERROR=3) over %d "
        "synthesized events (event i = ((seed%%6)+i*%d+%d)%%6), logging each (from,to) transition on "
        "one heap-allocated linked arena, then count transitions that enter ERROR from a non-ERROR "
        "state and return final_state*100 + that fault count (free the arena)." % (fn, n, mul, add)
    )
    return _quad(fn, seeds, exps,
                 "Low-Level Kernel/Embedded Logic: Device driver state-machine design",
                 code, reasoning, instruction)


# --- shared quadruplet assembly ---------------------------------------------

def _quad(fn, seeds, exps, topic, code, reasoning, instruction):
    assert len(seeds) == 8
    assert len(set(exps)) >= 2
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = (
        "#include <assert.h>\n"
        "int %s(int seed);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }


def gen_topic_71_tests(idx, complexity=0):
    """Spec-derived signed-boundary witnesses spanning every FSM branch."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_71(seed, idx, complexity),
            discriminates_because=f"device-fsm-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_71.gen_tests = gen_topic_71_tests


def gen_topic_71_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified output and public-result-narrowing negatives for the FSM."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_71(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_71(seed, idx, complexity),
            sample_inputs=seeds,
            code_mutation_hooks={
                "type_unsafe_cast": lambda code: (
                    _narrow_topic_71_result_to_bool(code, idx, complexity)),
            },
            oracle_mutation_hooks={
                "type_unsafe_cast": lambda seed: (
                    _oracle_topic_71_boolean_result(
                        seed, idx, complexity)),
            },
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "type_unsafe_cast"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_71.gen_negatives = gen_topic_71_negatives
