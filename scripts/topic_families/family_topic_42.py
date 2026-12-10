"""Strict-C candidate family: single-exit (MISRA 15.5 / CERT) function patterns,
COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally).

Topic: "Security-Critical C (MISRA/CERT): Single-exit function patterns for auditability"

Every tier obeys the MISRA C:2012 Rule 15.5 single-exit discipline: each function
has EXACTLY ONE `return` statement, at the end of its body, accumulating its result
into a single `result`/`status` variable through structured control flow -- no early
returns, no `goto`. This is the auditable form that simplifies CERT-style review of
post-conditions and resource cleanup (where present, the single OOM path still funnels
to the one exit via the accumulator).

  tier 0 -- baseline: derive a small fixed bounded buffer from the seed via a modular
    map, scan it with one accumulator under a per-idx acceptance rule, and return the
    verdict at the lone exit. One forward pass.

  tier 1 -- tier 0 + a pre-processing FILTER stage: a first pass marks each element
    "selected" by a predicate into a parallel flag array (helper), then a second pass
    accumulates only the selected elements -- both stages still single-exit.

  tier 2 -- richer structure + a SECOND computed quantity folded in: pack each element
    into a `struct Item {int val; int weight;}` record, compute both a weighted tally
    and a separate matched-count, then fold the two into one returned scalar at the
    single exit.

  tier 3 -- heap + singly-linked list + recursion: link one malloc'd node arena,
    traverse once to derive an
    integer mean threshold, recursively accumulate (single base-case + single tail
    return) the nodes at or below the threshold, free the arena, and return the
    folded result at the one exit.

All tiers are self-complete warning-clean ISO C11 (bare <angle-bracket> includes only),
the entry function is exactly f_{idx}(int x) returning a SCALAR int, the testbench has
>=3 asserts with >=2 distinct expected values from a Python oracle that EXACTLY mirrors
the C (floored modulo on both sides so any sign of x agrees), is F6-overflow-safe (every
buffer value is bounded in [0, mod) with mod < ~70 and counts/sums capped by the fixed
small length, so per SEI CERT INT30-C/INT32-C nothing can overflow even on the forced
INT_MAX boundary inputs), and every malloc is paired with free on every path.
"""

from functools import lru_cache


TOPIC = ("Security-Critical C (MISRA/CERT): Single-exit function patterns "
         "for auditability")


def _params(idx):
    return 6 + idx % 3, 1 + idx % 5, idx % 9, 40 + idx % 25


def _elem_val(x, idx, i):
    _n, mul, add, mod = _params(idx)
    reduced = ((x % mod) + mod) % mod
    return (reduced + i * mul + add) % mod


def _oracle_topic_42(x, idx, complexity=0):
    """Mirror all four single-exit skeletons without constructing containers."""
    complexity = max(0, min(int(complexity), 3))
    n, _mul, _add, mod = _params(idx)
    threshold = mod // 3
    if complexity == 0:
        return sum(_elem_val(x, idx, i) >= threshold for i in range(n))
    if complexity == 1:
        return sum(
            value % 7
            for i in range(n)
            if (value := _elem_val(x, idx, i)) % 2 == 0
            and value >= threshold
        )
    if complexity == 2:
        weighted = 0
        matched = 0
        for i in range(n):
            value = _elem_val(x, idx, i)
            weighted += (value % 8) * ((value + i) % 5)
            matched += value >= threshold
        return weighted + matched * 3
    total = sum(_elem_val(x, idx, i) for i in range(n))
    mean = total // n
    return sum(
        value % 9
        for i in range(n)
        if (value := _elem_val(x, idx, i)) <= mean
    )


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed witnesses discriminating every tier."""
    selected = [-2147483648, 2147483647]
    candidates = tuple(dict.fromkeys((-1, 0, 1, 3, 17, 32, 64, 113, *range(2, 256))))
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_42(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_42(seed, idx, tier)
                != _oracle_topic_42(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_42(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 42 cannot find eight signed witnesses")


def family_topic_42(idx, complexity=0):
    complexity = max(0, min(int(complexity), 3))
    fn = "f_{}".format(idx)

    n, mul, add, mod = _params(idx)
    args = _seeds_for_idx(idx)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, args)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, args)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, args)
    return _level3(idx, fn, n, mul, add, mod, args)


# --------------------------------------------------------------------------- #
# tier 0 -- baseline: one accumulator, one forward pass, one exit.            #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, args):
    thr = mod // 3

    exps = [_oracle_topic_42(a, idx, 0) for a in args]
    code = (
        "#include <stddef.h>\n\n"
        "/* MISRA C:2012 Rule 15.5: exactly one return, at the lone exit point. */\n"
        "int {fn}(int x) {{\n"
        "    int n = {n};\n"
        "    int buf[{n}];\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        int s = ((x % {mod}) + {mod}) % {mod};\n"
        "        buf[i] = (s + i * {mul} + {add}) % {mod};\n"
        "    }}\n"
        "    int result = 0;\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        if (buf[i] >= {thr}) {{\n"
        "            ++result;\n"
        "        }}\n"
        "    }}\n"
        "    return result;\n"
        "}}\n"
    ).format(fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    reasoning = (
        "f_{idx} derives a fixed buffer of {n} values from x via a floored modular map, so every "
        "element lies in [0, {mod}) and per SEI CERT INT30-C/INT32-C neither an element nor the "
        "capped count (at most {n}) can overflow -- this holds even for the forced INT_MAX "
        "boundary input. Obeying MISRA C:2012 Rule 15.5, the verdict (how many elements reach "
        "the threshold {thr}) is accumulated into one `result` variable and returned at exactly one "
        "exit point, so the post-condition is auditable at a single site (ISO C11 6.8.6.4 "
        "specifies the lone `return` converts to the function type). Distinct x yield distinct "
        "counts, so the testbench discriminates against any constant-return stub."
    ).format(idx=idx, n=n, mod=mod, thr=thr)
    instruction = (
        "Implement int {fn}(int x) under the MISRA C:2012 Rule 15.5 single-exit discipline (one "
        "return at the end, no early returns or goto): fill a buffer of {n} values "
        "((x%{mod})+i*{mul}+{add})%{mod} and return how many are >= {thr}."
    ).format(fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    return _pack(idx, fn, code, reasoning, instruction, args, exps)


# --------------------------------------------------------------------------- #
# tier 1 -- + a pre-processing FILTER stage (a second helper, two passes).    #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, args):
    thr = mod // 3

    exps = [_oracle_topic_42(a, idx, 1) for a in args]
    code = (
        "#include <stddef.h>\n\n"
        "/* Pre-processing predicate: select even-valued elements. Single exit. */\n"
        "static int select_{idx}(int v) {{\n"
        "    int sel = (v % 2 == 0) ? 1 : 0;\n"
        "    return sel;\n"
        "}}\n\n"
        "/* MISRA C:2012 Rule 15.5: exactly one return, at the lone exit point. */\n"
        "int {fn}(int x) {{\n"
        "    int n = {n};\n"
        "    int buf[{n}];\n"
        "    int flags[{n}];\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        int s = ((x % {mod}) + {mod}) % {mod};\n"
        "        buf[i] = (s + i * {mul} + {add}) % {mod};\n"
        "    }}\n"
        "    /* Stage 1: mark each element selected/not via the predicate. */\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        flags[i] = select_{idx}(buf[i]);\n"
        "    }}\n"
        "    /* Stage 2: accumulate only selected elements above the threshold. */\n"
        "    int result = 0;\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        if (flags[i] != 0 && buf[i] >= {thr}) {{\n"
        "            result += buf[i] % 7;\n"
        "        }}\n"
        "    }}\n"
        "    return result;\n"
        "}}\n"
    ).format(idx=idx, fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    reasoning = (
        "f_{idx} adds a pre-processing FILTER stage ahead of the baseline scan while keeping every "
        "function single-exit (MISRA C:2012 Rule 15.5). Stage 1 -- the select helper, itself a "
        "lone-return function -- marks even-valued elements into a parallel flag array; stage 2 "
        "accumulates (value mod 7, so each addend is in [0, 7)) only the selected elements that "
        "reach the threshold {thr}. Every buffer value is bounded in [0, {mod}) by a floored modular "
        "map and the running sum is capped by {n}*6, so per SEI CERT INT30-C/INT32-C nothing "
        "overflows even on the forced INT_MAX input (ISO C11 6.5.5 specifies the well-defined "
        "modulo). The result is returned at one exit; distinct x yield distinct sums, so the "
        "testbench discriminates against any constant-return stub."
    ).format(idx=idx, thr=thr, mod=mod, n=n)
    instruction = (
        "Implement int {fn}(int x) under MISRA C:2012 Rule 15.5 single-exit discipline: fill a "
        "buffer of {n} values ((x%{mod})+i*{mul}+{add})%{mod}, mark the even-valued ones in a first "
        "pass, then in a second pass return the sum of (value mod 7) over the marked elements that "
        "are >= {thr}."
    ).format(fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    return _pack(idx, fn, code, reasoning, instruction, args, exps)


# --------------------------------------------------------------------------- #
# tier 2 -- struct record + a SECOND computed quantity folded into result.    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, args):
    thr = mod // 3

    exps = [_oracle_topic_42(a, idx, 2) for a in args]
    code = (
        "#include <stddef.h>\n\n"
        "struct Item_{idx} {{\n"
        "    int val;\n"
        "    int weight;\n"
        "}};\n\n"
        "/* MISRA C:2012 Rule 15.5: exactly one return, at the lone exit point. */\n"
        "int {fn}(int x) {{\n"
        "    int n = {n};\n"
        "    struct Item_{idx} items[{n}];\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        int s = ((x % {mod}) + {mod}) % {mod};\n"
        "        int v = (s + i * {mul} + {add}) % {mod};\n"
        "        items[i].val = v;\n"
        "        items[i].weight = (v + i) % 5;\n"
        "    }}\n"
        "    /* Quantity 1: a weighted tally; quantity 2: a matched count. */\n"
        "    int weighted = 0;\n"
        "    int matched = 0;\n"
        "    for (int i = 0; i < n; ++i) {{\n"
        "        weighted += (items[i].val % 8) * items[i].weight;\n"
        "        if (items[i].val >= {thr}) {{\n"
        "            ++matched;\n"
        "        }}\n"
        "    }}\n"
        "    /* Fold both into one auditable result returned at the single exit. */\n"
        "    int result = weighted + matched * 3;\n"
        "    return result;\n"
        "}}\n"
    ).format(idx=idx, fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    reasoning = (
        "f_{idx} enriches the data into a `struct Item` record (value + a derived weight in [0, 5)) "
        "and folds TWO computed quantities into the returned scalar while keeping the single-exit "
        "form (MISRA C:2012 Rule 15.5). Quantity one is a weighted tally where each term is "
        "(val mod 8) * weight <= 7*4 = 28, so over {n} elements the tally is at most {n}*28; quantity "
        "two is a matched count <= {n} folded as matched*3. Every value is bounded in [0, {mod}) by a "
        "floored modular map, so per SEI CERT INT30-C/INT32-C the bounded tally and count cannot "
        "overflow even on the forced INT_MAX input (ISO C11 6.5.5 modulo, 6.8.6.4 single return). "
        "Distinct x yield distinct folds, so the testbench discriminates against any constant-return "
        "stub."
    ).format(idx=idx, n=n, mod=mod)
    instruction = (
        "Implement int {fn}(int x) under MISRA C:2012 Rule 15.5 single-exit discipline: pack {n} "
        "values ((x%{mod})+i*{mul}+{add})%{mod} into struct records each with a weight (val+i)%5, "
        "then return (sum of (val%8)*weight) + 3*(count of values >= {thr})."
    ).format(fn=fn, n=n, mod=mod, mul=mul, add=add, thr=thr)
    return _pack(idx, fn, code, reasoning, instruction, args, exps)


# --------------------------------------------------------------------------- #
# tier 3 -- heap + singly-linked list + recursion (all single-exit).         #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, args):
    exps = [_oracle_topic_42(a, idx, 3) for a in args]
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_{idx} {{\n"
        "    int value;\n"
        "    struct Node_{idx} *next;\n"
        "}};\n\n"
        "/* Traversal 1: integer mean of the list (0 for empty). Single exit. */\n"
        "static int mean_{idx}(const struct Node_{idx} *head) {{\n"
        "    int sum = 0;\n"
        "    int count = 0;\n"
        "    for (const struct Node_{idx} *cur = head; cur != NULL; cur = cur->next) {{\n"
        "        sum += cur->value;\n"
        "        ++count;\n"
        "    }}\n"
        "    int result = (count == 0) ? 0 : (sum / count);\n"
        "    return result;\n"
        "}}\n\n"
        "/* Traversal 2 (recursive): sum (value mod 9) of nodes <= thresh. Single exit. */\n"
        "static int sum_le_{idx}(const struct Node_{idx} *head, int thresh) {{\n"
        "    int result = 0;\n"
        "    if (head != NULL) {{\n"
        "        int rest = sum_le_{idx}(head->next, thresh);\n"
        "        int here = (head->value <= thresh) ? (head->value % 9) : 0;\n"
        "        result = here + rest;\n"
        "    }}\n"
        "    return result;\n"
        "}}\n\n"
        "/* MISRA C:2012 Rule 15.5: exactly one return, at the lone exit point. */\n"
        "int {fn}(int x) {{\n"
        "    int n = {n};\n"
        "    struct Node_{idx} *nodes = malloc((size_t)n * sizeof *nodes);\n"
        "    struct Node_{idx} *head = NULL;\n"
        "    int result = 0;\n"
        "    if (nodes != NULL) {{\n"
        "        for (int i = 0; i < n; ++i) {{\n"
        "            int s = ((x % {mod}) + {mod}) % {mod};\n"
        "            nodes[i].value = (s + i * {mul} + {add}) % {mod};\n"
        "            nodes[i].next = head;\n"
        "            head = &nodes[i];\n"
        "        }}\n"
        "        int thresh = mean_{idx}(head);\n"
        "        result = sum_le_{idx}(head, thresh);\n"
        "    }} else {{\n"
        "        result = -1;\n"
        "    }}\n"
        "    free(nodes);\n"
        "    return result;\n"
        "}}\n"
    ).format(idx=idx, fn=fn, n=n, mod=mod, mul=mul, add=add)
    reasoning = (
        "f_{idx} links one malloc'd arena of {n} struct Node values derived by a "
        "floored modular map (each in [0, {mod})), then makes two traversals while every function "
        "keeps the single-exit form (MISRA C:2012 Rule 15.5): traversal 1 totals the values to "
        "derive an integer mean threshold, and a recursive traversal 2 (single base case, single "
        "tail return) sums (value mod 9, each addend in [0, 9)) over the nodes at or below that "
        "threshold. The total of {n} values each < {mod} is far below INT_MAX and the capped "
        "recursive sum cannot overflow, so per SEI CERT INT30-C/INT32-C no overflow occurs even on "
        "the forced INT_MAX input (ISO C11 6.5.5 modulo, 6.8.6.4 single return). Every node is freed "
        "before the lone exit per SEI CERT MEM31-C -- the OOM case funnels to result=-1 through the "
        "same accumulator and free(NULL) is valid (no leak). Distinct x yield distinct sums, so the "
        "testbench discriminates against any constant-return stub."
    ).format(idx=idx, n=n, mod=mod)
    instruction = (
        "Implement int {fn}(int x) under MISRA C:2012 Rule 15.5 single-exit discipline: push {n} "
        "values ((x%{mod})+i*{mul}+{add})%{mod} onto a singly-linked list, compute the integer "
        "mean, then recursively return the sum of (value mod 9) over nodes whose value is <= the "
        "mean; free the node arena before the single exit."
    ).format(fn=fn, n=n, mod=mod, mul=mul, add=add)
    return _pack(idx, fn, code, reasoning, instruction, args, exps)


def _pack(idx, fn, code, reasoning, instruction, args, exps):
    if len(args) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 42 oracle inputs do not discriminate")
    asserts = "\n".join(
        "    assert({fn}({a}) == {e});".format(fn=fn, a=a, e=e)
        for a, e in zip(args, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "int {fn}(int x);\n"
        "int main(void) {{\n{asserts}\n    return 0;\n}}\n"
    ).format(fn=fn, asserts=asserts)
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": TOPIC,
    }


def gen_topic_42_tests(idx, complexity=0):
    """Spec-derived single-exit witnesses including signed boundaries."""
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_42(seed, idx, complexity),
            discriminates_because=f"single-exit-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_42.gen_tests = gen_topic_42_tests


def gen_topic_42_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for single-exit results."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    positive_quad = family_topic_42(idx, complexity)
    seeds = _seeds_for_idx(idx)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int x)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_42(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_42.gen_negatives = gen_topic_42_negatives
