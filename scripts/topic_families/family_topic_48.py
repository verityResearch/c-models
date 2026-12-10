"""Output Prediction & Execution Tracing family: tracing control flow through
nested loops and breaks, COMPLEXITY-TIERED into four structurally distinct
skeletons (complexity 0..3, clamped internally).

Every tier's entry point f_{idx}(int seed) drives a deterministic nested-loop
trace whose result depends on exactly WHERE break statements interrupt the
nested control flow -- the classic "predict the output by tracing" task. The
seed perturbs the per-cell values so distinct seeds yield distinct traces (so a
constant-return stub fails discrimination).

  complexity 0 -- baseline: a single N x N nested loop where the INNER loop
      `break`s when a seed-derived cell value exceeds a threshold and the OUTER
      loop `break`s once a running accumulator reaches a cap. Return the
      accumulator -- a scalar determined purely by the break-driven control flow.

  complexity 1 -- + a pre-processing PASS: first build a small seed-derived
      row-weight table (a helper), THEN run the same break-driven nested trace
      but using those precomputed weights, so the trace has a distinct
      first stage feeding the second.

  complexity 2 -- a SECOND computed quantity folded in: the nested trace tracks
      BOTH a running accumulator AND the count of inner breaks taken, and folds
      them together (modularly) into the result -- a richer state threaded
      through the same nested-break structure, plus a `continue` skip arm.

  complexity 3 -- heap-allocated 2-D grid + a SECOND traversal: malloc a grid,
      fill it from the seed, run the break-driven nested trace recording the
      first (row, col) where threshold/cap stops the outer trace (origin if the
      trace completes), then make a second pass that sums a sub-region anchored
      there. The grid is always freed.

Every level is self-complete warning-clean ISO C11 under
gcc -std=c11 -Wall -Wextra -Werror -pedantic -fanalyzer and clean under
ASan/UBSan, returns a scalar int from f_{idx}(int seed), discriminates on seed
(>=3 asserts, >=2 distinct expected from a Python oracle that EXACTLY mirrors
the C), is F6-overflow-safe (all cell values bounded in [0, mod) with mod < 100,
all accumulators reduced modulo a small constant, no two-param multiply of
unbounded ints, no unbounded accumulation), and frees every malloc.
"""

from functools import lru_cache


def _params(idx, complexity):
    """Return bounded constants shared by emitted C and Python oracle."""
    complexity = max(0, min(int(complexity), 3))
    n = 4 + idx % 4
    mul = 1 + idx % 5
    add = idx % 7
    mod = 30 + idx % 20
    if complexity == 0:
        return n, mul, add, mod, 10 + idx % 15, 40 + idx % 30, None
    if complexity == 1:
        return n, mul, add, mod, 12 + idx % 14, 50 + idx % 30, None
    if complexity == 2:
        return n, mul, add, mod, 14 + idx % 12, 60 + idx % 30, 3 + idx % 4
    return n, mul, add, mod, 14 + idx % 12, 70 + idx % 30, None


def _cells(seed, idx, complexity):
    n, mul, add, mod, _, _, _ = _params(idx, complexity)
    reduced = _fmod(seed, mod)
    return [[(reduced + i * mul + j + add) % mod for j in range(n)]
            for i in range(n)]


def _oracle_topic_48(seed, idx, complexity=0):
    """Mirror all four break-driven traces from one normalized grid."""
    complexity = max(0, min(int(complexity), 3))
    n, _, _, _, threshold, cap, skipmod = _params(idx, complexity)
    grid = _cells(seed, idx, complexity)
    acc = 0
    breaks = 0
    break_i = 0
    break_j = 0
    broke_outer = False
    for i in range(n):
        for j in range(n):
            value = grid[i][j]
            if value > threshold:
                if complexity == 2:
                    breaks += 1
                    break
                if complexity == 3:
                    break_i, break_j, broke_outer = i, j, True
                break
            if complexity == 2 and value % skipmod == 0:
                continue
            acc += value
            if acc >= cap:
                if complexity == 3:
                    break_i, break_j, broke_outer = i, j, True
                break
        if acc >= cap or (complexity == 3 and broke_outer):
            break
    if complexity < 2:
        return acc
    if complexity == 2:
        return (acc + breaks * 31) % 97
    region = sum(
        grid[i][j]
        for i in range(break_i, n)
        for j in range(break_j, n)
    ) % 97
    return (acc + region) % 97


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_48(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_48(seed, idx, tier)
                != _oracle_topic_48(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_48(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 48 cannot find eight signed seeds")


def family_topic_48(idx, complexity=0):
    """Return a verified strict-C quadruplet for the nested-loop-break trace family.

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..3 (clamped); selects one of four structurally distinct code
        skeletons, progressively more elaborate, all on the execution-tracing topic.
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


# Floored (non-negative) modulo so the Python oracle matches C's truncated `%`
# for ANY seed sign; identical to `seed % m` for the family's positive seeds.
def _fmod(x, m):
    return ((x % m) + m) % m


_TOPIC = ("Output Prediction & Execution Tracing: Tracing control flow "
          "through nested loops and breaks")


# --------------------------------------------------------------------------- #
# Level 0 -- baseline single nested loop, inner break + outer break.          #
# --------------------------------------------------------------------------- #
def _level0(idx, fn):
    n, mul, add, mod, thresh, cap, _ = _params(idx, 0)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_48(seed, idx, 0) for seed in seeds]
    code = (
        "int %s(int seed) {\n" % fn +
        "    int n = %d;\n" % n +
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        for (int j = 0; j < n; ++j) {\n"
        "            int v = ((sr + i * %d + j + %d) %% %d);\n"
        % (mul, add, mod) +
        "            if (v > %d) {\n" % thresh +
        "                break;\n"
        "            }\n"
        "            acc += v;\n"
        "            if (acc >= %d) {\n" % cap +
        "                break;\n"
        "            }\n"
        "        }\n"
        "        if (acc >= %d) {\n" % cap +
        "            break;\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d traces a %dx%d nested loop whose output is determined entirely by WHERE the breaks "
        "fire. Per ISO C11 6.8.6.3 a `break` terminates only the smallest enclosing iteration "
        "statement, so the inner `break` (cell value > %d) exits the j-loop while the i-loop "
        "continues; a separate guard on the accumulator reaching the cap %d breaks the outer "
        "i-loop. Every cell value is bounded in [0, %d) by a modular map and the accumulator is "
        "bounded below cap plus one cell, so per SEI CERT INT30-C/INT32-C no signed overflow can occur. "
        "Distinct seeds shift the cell values and thus where the breaks fire, yielding distinct "
        "accumulators, so the testbench discriminates against any constant-return stub."
        % (idx, n, n, thresh, cap, mod)
    )
    instruction = (
        "Implement int %s(int seed): run a %dx%d nested loop where cell (i,j) = "
        "((seed%%%d)+i*%d+j+%d)%%%d; the inner loop breaks when a cell exceeds %d, the outer "
        "loop breaks once a running accumulator reaches %d, and the accumulator (sum of visited "
        "cells) is returned." % (fn, n, n, mod, mul, add, mod, thresh, cap)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 1 -- pre-processing pass (row-weight table) THEN break-driven trace.  #
# --------------------------------------------------------------------------- #
def _level1(idx, fn):
    n, mul, add, mod, thresh, cap, _ = _params(idx, 1)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_48(seed, idx, 1) for seed in seeds]
    code = (
        "#include <stddef.h>\n\n"
        "/* Stage 1: per-row weight precomputed before the break-driven trace. */\n"
        "static int row_weight_%d(int reduced_seed, int i) {\n" % idx +
        "    return ((reduced_seed + i * %d + %d) %% %d);\n"
        % (mul, add, mod) +
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int n = %d;\n" % n +
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int weights[%d];\n" % n +
        "    for (int i = 0; i < n; ++i) {\n"
        "        weights[i] = row_weight_%d(sr, i);\n" % idx +
        "    }\n"
        "    int acc = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        int w = weights[i];\n"
        "        for (int j = 0; j < n; ++j) {\n"
        "            int v = ((w + j) %% %d);\n" % mod +
        "            if (v > %d) {\n" % thresh +
        "                break;\n"
        "            }\n"
        "            acc += v;\n"
        "            if (acc >= %d) {\n" % cap +
        "                break;\n"
        "            }\n"
        "        }\n"
        "        if (acc >= %d) {\n" % cap +
        "            break;\n"
        "        }\n"
        "    }\n"
        "    return acc;\n"
        "}\n"
    )
    reasoning = (
        "f_%d adds a pre-processing stage: it first builds a per-row weight table "
        "(row_weight_%d, each weight bounded in [0, %d)), THEN runs the break-driven nested trace "
        "using those weights. Per ISO C11 6.8.6.3 the inner `break` (cell value > %d) leaves only "
        "the j-loop while the outer guard breaks the i-loop once the accumulator reaches the cap "
        "%d. All cell values stay in [0, %d) via the modular map and the accumulator is bounded by "
        "cap plus one cell, so per SEI CERT INT30-C/INT32-C no overflow occurs. The weight array is a fixed "
        "size-%d automatic array (no heap). Distinct seeds shift the weights and so the trace, "
        "yielding distinct accumulators, so the testbench discriminates against a constant stub."
        % (idx, idx, mod, thresh, cap, mod, n)
    )
    instruction = (
        "Implement int %s(int seed): first precompute a per-row weight table "
        "w[i]=((seed%%%d)+i*%d+%d)%%%d, then run a %dx%d nested loop where cell (i,j)=(w[i]+j)%%%d; "
        "the inner loop breaks when a cell exceeds %d, the outer loop breaks once the running "
        "accumulator reaches %d, and that accumulator is returned."
        % (fn, mod, mul, add, mod, n, n, mod, thresh, cap)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 2 -- a second computed quantity (break count) folded in + continue.   #
# --------------------------------------------------------------------------- #
def _level2(idx, fn):
    n, mul, add, mod, thresh, cap, skipmod = _params(idx, 2)
    fold = 97                   # final fold modulus (prime, keeps result bounded)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_48(seed, idx, 2) for seed in seeds]
    code = (
        "int %s(int seed) {\n" % fn +
        "    int n = %d;\n" % n +
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int acc = 0;\n"
        "    int breaks = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        for (int j = 0; j < n; ++j) {\n"
        "            int v = ((sr + i * %d + j + %d) %% %d);\n"
        % (mul, add, mod) +
        "            if (v > %d) {\n" % thresh +
        "                breaks += 1;\n"
        "                break;\n"
        "            }\n"
        "            if (v %% %d == 0) {\n" % skipmod +
        "                continue;\n"
        "            }\n"
        "            acc += v;\n"
        "            if (acc >= %d) {\n" % cap +
        "                break;\n"
        "            }\n"
        "        }\n"
        "        if (acc >= %d) {\n" % cap +
        "            break;\n"
        "        }\n"
        "    }\n"
        "    return ((acc + breaks * 31) %% %d);\n" % fold +
        "}\n"
    )
    reasoning = (
        "f_%d threads TWO computed quantities through the nested-break trace: the visited-cell "
        "accumulator AND the number of inner breaks taken (the j-loop exits early when a cell "
        "exceeds %d). It also has a `continue` arm that skips cells divisible by %d without "
        "accumulating, so the control flow combines break, continue, and the outer cap guard. Per "
        "ISO C11 6.8.6.3/6.8.6.2 a `break` exits the innermost loop and `continue` advances it; the "
        "outer guard breaks the i-loop at the cap %d. Cells are bounded in [0, %d), breaks is at "
        "most %d (one per row), so breaks*31 + acc is small and the final result is reduced modulo "
        "%d -- per SEI CERT INT30-C/INT32-C no overflow can occur. Distinct seeds change both the "
        "accumulator and the break count, yielding distinct folded results, so the testbench "
        "discriminates against any constant-return stub."
        % (idx, thresh, skipmod, cap, mod, n, fold)
    )
    instruction = (
        "Implement int %s(int seed): run a %dx%d nested loop where cell (i,j)="
        "((seed%%%d)+i*%d+j+%d)%%%d; the inner loop breaks (and increments a break counter) when a "
        "cell exceeds %d, skips cells divisible by %d via continue, and the outer loop breaks once "
        "the accumulator reaches %d; return (accumulator + 31*break_count) %% %d."
        % (fn, n, n, mod, mul, add, mod, thresh, skipmod, cap, fold)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --------------------------------------------------------------------------- #
# Level 3 -- heap 2-D grid + break-point capture + second sub-region pass.    #
# --------------------------------------------------------------------------- #
def _level3(idx, fn):
    n, mul, add, mod, thresh, cap, _ = _params(idx, 3)
    fold = 97
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_48(seed, idx, 3) for seed in seeds]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    int n = %d;\n" % n +
        "    int sr = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int *grid = malloc((size_t)n * (size_t)n * sizeof(int));\n"
        "    if (grid == NULL) return -1;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        for (int j = 0; j < n; ++j) {\n"
        "            grid[i * n + j] = ((sr + i * %d + j + %d) %% %d);\n"
        % (mul, add, mod) +
        "        }\n"
        "    }\n"
        "    int acc = 0;\n"
        "    int br_i = 0;\n"
        "    int br_j = 0;\n"
        "    int broke = 0;\n"
        "    for (int i = 0; i < n; ++i) {\n"
        "        for (int j = 0; j < n; ++j) {\n"
        "            int v = grid[i * n + j];\n"
        "            if (v > %d) {\n" % thresh +
        "                br_i = i;\n"
        "                br_j = j;\n"
        "                broke = 1;\n"
        "                break;\n"
        "            }\n"
        "            acc += v;\n"
        "            if (acc >= %d) {\n" % cap +
        "                br_i = i;\n"
        "                br_j = j;\n"
        "                broke = 1;\n"
        "                break;\n"
        "            }\n"
        "        }\n"
        "        if (broke) {\n"
        "            break;\n"
        "        }\n"
        "    }\n"
        "    int region = 0;\n"
        "    for (int i = br_i; i < n; ++i) {\n"
        "        for (int j = br_j; j < n; ++j) {\n"
        "            region = ((region + grid[i * n + j]) %% %d);\n" % fold +
        "        }\n"
        "    }\n"
        "    free(grid);\n"
        "    return ((acc + region) %% %d);\n" % fold +
        "}\n"
    )
    reasoning = (
        "f_%d allocates a heap %dx%d grid (row-major), fills it from the seed, then runs the "
        "break-driven nested trace, RECORDING the first (row, col) where a cell exceeding %d or the "
        "accumulator reaching cap %d stops the outer trace; a completed trace retains origin. A SECOND nested pass then "
        "sums, modulo %d, the sub-region anchored at that captured break point through the grid "
        "corner. Per ISO C11 6.8.6.3 each `break` exits only its innermost loop and the `broke` flag "
        "lifts the exit to the outer loop. Every cell is bounded in [0, %d) by a modular map; acc is "
        "bounded below cap plus one cell and region is reduced modulo %d, so per SEI CERT INT30-C/INT32-C no "
        "overflow occurs. The malloc'd grid is freed on every owning path; OOM returns before ownership, "
        "per SEI CERT MEM31-C. Distinct seeds move the break point and the sums, yielding distinct "
        "results, so the testbench discriminates against any constant-return stub."
        % (idx, n, n, thresh, cap, fold, mod, fold)
    )
    instruction = (
        "Implement int %s(int seed): malloc a %dx%d grid with cell (i,j)="
        "((seed%%%d)+i*%d+j+%d)%%%d, run a nested loop that stops at the first cell exceeding %d or "
        "the accumulator reaching %d (record that (i,j), or retain origin if traversal completes), then sum modulo %d the "
        "sub-region from the break point to the bottom-right corner; return (accumulator+region)%%%d. "
        "Free the grid." % (fn, n, n, mod, mul, add, mod, thresh, cap, fold, fold)
    )
    return _quad(fn, seeds, exps, code, reasoning, instruction, _TOPIC)


# --- shared quadruplet assembly ---------------------------------------------
def _quad(fn, seeds, exps, code, reasoning, instruction, topic):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 48 oracle seeds do not discriminate")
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


def gen_topic_48_tests(idx, complexity=0):
    """Spec-derived signed seeds spanning nested break traces."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_48(seed, idx, complexity),
            discriminates_because=f"nested-break-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_48.gen_tests = gen_topic_48_tests


def gen_topic_48_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for nested-loop traces."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_48(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_48(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_48.gen_negatives = gen_topic_48_negatives
