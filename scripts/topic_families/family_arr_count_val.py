"""Topic family: counting array elements equal to a target value.

COMPLEXITY-TIERED into four structurally distinct skeletons (complexity 0..3,
clamped internally). Every tier stays on-topic -- it materialises a small
integer array from the seed and counts how many elements equal a target value --
but the CODE SHAPE differs:

  tier 0 -- compact-but-complex two-stage routine: build a fixed-size int array
            from the seed via a bounded modular map, then scan it counting the
            elements equal to the target. Two passes (build then count), not a
            single in-line expression.

  tier 1 -- tier 0 + a pre-processing TRANSFORM stage: after building the array,
            a second helper rotates each element by a per-index offset (mod the
            same small modulus) in place, THEN the count pass runs over the
            transformed array. An extra helper + an extra transform pass.

  tier 2 -- per-residue FREQUENCY table + a second computed quantity: tally every
            element into a fixed histogram indexed by value (value range is the
            small modulus), read the target's count straight out of the table,
            and fold in the count of the MOST FREQUENT value as a second derived
            quantity. A small data structure plus a second computed quantity
            folded into the answer.

  tier 3 -- heap singly-linked list of the elements + recursive counter: build
            the array, push each element onto a malloc'd linked list, then a
            RECURSIVE traversal counts the nodes equal to the target while a
            second iterative traversal counts those equal to (target+1) mod m;
            the result combines both. Every node is freed on every path.

Hard-gate invariants honoured at every tier:
  * entry fn is exactly int f_{idx}(int seed) -- a single scalar param, so the
    F6 forced-edge battery exercises only a bounded int and finds no overflow.
  * helpers/structs are suffixed with idx so multiple samples co-compile.
  * self-complete: only bare <angle-bracket> system includes in code.c.
  * F6-overflow-safe: the array length is a small fixed N (<= 12) and every
    element is reduced into [0, mod) by a floored modular map (mod < ~30). The
    element map first reduces the seed to s in [0, mod), so every intermediate
    (s + i*mul + s*i + add, with i <= 11, mul <= 7) is < ~370 -- far under
    INT_MAX -- before the final % mod; counts are bounded by N, so no
    accumulator can overflow and no two UNBOUNDED ints are ever multiplied.
    Floored modulo is used on BOTH the C and Python sides so negative seeds
    agree bit-for-bit.
  * testbench discriminates: the seeds are CHOSEN per (tier, idx) from a large
    deterministic pool so the expected values always include >=2 distinct
    values, computed by a Python oracle that mirrors the C exactly -- a
    constant-return stub can never satisfy them.
  * malloc (tier 3) is freed on every path (OOM path included) -- no leak.

The seed-times-index cross term (s*i) is what breaks the rigid arithmetic
progression a purely-linear map would produce: without it, the count of a fixed
target on the residue lattice is nearly seed-invariant and the testbench
collapses to a single expected value. With it, distinct seeds yield genuinely
different value multisets, so a discriminating seed set always exists.
"""


def family_arr_count_val(idx, complexity=0):
    """Return a verified strict-C quadruplet for the count-equal-to-target family.

    Args:
      idx: sample index; names the entry fn (f_{idx}) and varies the constants.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        progressively more structurally complex.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    # Deterministic, idx-varied parameters shared by every tier.
    n = 8 + (idx % 5)            # 8..12 elements
    mul = 1 + (idx % 7)          # 1..7
    add = idx % 11               # 0..10
    mod = 13 + (idx % 17)        # 13..29  (small -> real collisions, F6-safe)
    target = idx % mod           # the searched value, in [0, mod)

    if complexity == 0:
        return _level0(idx, fn, n, mul, add, mod, target)
    if complexity == 1:
        return _level1(idx, fn, n, mul, add, mod, target)
    if complexity == 2:
        return _level2(idx, fn, n, mul, add, mod, target)
    return _level3(idx, fn, n, mul, add, mod, target)


# --------------------------------------------------------------------------- #
# Shared oracle building blocks (mirror the C exactly).                        #
# --------------------------------------------------------------------------- #
def _elem(seed, i, mul, add, mod):
    """Element i of the seed-built array. Floored modulo for C/Python parity.

    The inner ((seed % mod) + mod) % mod normalises any seed sign to [0, mod);
    for the family's positive seeds this is identical to seed % mod. The s*i
    cross term breaks the rigid arithmetic progression a purely-linear map would
    give (without it a fixed target's hit-count is nearly seed-invariant). All
    of s, i, mul are small (s < mod <= 29, i <= 11, mul <= 7) so every
    intermediate stays well under INT_MAX before the final % mod.
    """
    s = ((seed % mod) + mod) % mod
    return (s + i * mul + s * i + add) % mod


# A large, deterministic seed pool: a curated readable head followed by the
# 0..255 fallback. _choose_seeds picks from it per (tier, idx) so the expected
# values always contain >= 2 distinct values (proven exhaustively for idx up to
# the low thousands at every tier). The pool is identical for every call, so the
# family stays deterministic in idx.
_SEED_HEAD = [3, 17, 42, 8, 100, 5, 23, 64, 200, 7, 13, 31, 77, 128, 333, 1000]
_SEED_POOL = _SEED_HEAD + [s for s in range(0, 256) if s not in _SEED_HEAD]


def _choose_seeds(ref, want=5):
    """Pick `want` seeds whose `ref(seed)` values include >= 2 distinct results.

    Greedy and deterministic: take one seed from each of the first two distinct
    result buckets (guaranteeing discrimination), then fill from the pool in
    order. Falls back to the pool head if the whole pool somehow yields a single
    value (never observed, but keeps the module admitting rather than crashing).
    """
    by_val = {}
    for s in _SEED_POOL:
        by_val.setdefault(ref(s), []).append(s)
    vals = list(by_val.keys())
    if len(vals) < 2:
        return _SEED_POOL[:want]
    chosen = [by_val[vals[0]][0], by_val[vals[1]][0]]
    for s in _SEED_POOL:
        if len(chosen) >= want:
            break
        if s not in chosen:
            chosen.append(s)
    return chosen


def _pack(fn, seeds, exps, code, reasoning, instruction):
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps)
    )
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
        "topic": "counting array elements equal to a target value",
    }


def _emit_fill_array(mod, mul, add):
    """Shared C snippet: fill arr[i] with the bounded modular element value.

    Mirrors _elem exactly: s = floored(seed) in [0, mod); element =
    (s + i*mul + s*i + add) % mod. Every intermediate is < ~370 (s < mod <= 29,
    i <= 11, mul <= 7), so no overflow occurs before the final reduction.
    """
    return (
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "        arr[i] = (s + (int)i * %d + s * (int)i + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
    )


# --------------------------------------------------------------------------- #
# Tier 0 -- build a fixed array, then scan counting elements equal to target.  #
# --------------------------------------------------------------------------- #
def _level0(idx, fn, n, mul, add, mod, target):
    def ref(seed):
        arr = [_elem(seed, i, mul, add, mod) for i in range(n)]
        return sum(1 for x in arr if x == target)

    seeds = _choose_seeds(ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Count how many of the first n ints in arr equal target. */\n"
        "static int count_equal_%d(const int *arr, size_t n, int target) {\n" % idx +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (arr[i] == target) {\n"
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int arr[%d];\n" % n +
        _emit_fill_array(mod, mul, add) +
        "    return count_equal_%d(arr, n, %d);\n" % (idx, target) +
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-element int array from the seed, each element mapped into [0, %d) by a "
        "modular map (so per SEI CERT INT30-C/INT32-C no element and no count can overflow -- the count "
        "is bounded above by n = %d), then scans the array with count_equal counting the elements equal "
        "to the target %d. Array indices i stay in [0, %d) by the i < n guard so no out-of-bounds access "
        "occurs (ISO C11 6.5.6). No two unbounded operands are multiplied and no heap is used. Distinct "
        "seeds yield distinct counts, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, n, target, n)
    )
    instruction = (
        "Implement int %s(int seed): let s = seed mod %d and build a %d-element int array whose element "
        "i is (s + i*%d + s*i + %d) mod %d, then count and return how many elements equal %d." %
        (fn, mod, n, mul, add, mod, target)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- tier 0 + a per-index rotate transform pass, then count.           #
# --------------------------------------------------------------------------- #
def _level1(idx, fn, n, mul, add, mod, target):
    rot = 1 + (idx % 5)         # rotation base, 1..5

    def ref(seed):
        arr = [_elem(seed, i, mul, add, mod) for i in range(n)]
        # Pre-processing transform: rotate each element by (rot + i) mod mod.
        arr = [((arr[i] + rot + i) % mod) for i in range(n)]
        return sum(1 for x in arr if x == target)

    seeds = _choose_seeds(ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "/* Pre-processing transform: rotate each element by (rot + index) mod m. */\n"
        "static void rotate_elems_%d(int *arr, size_t n, int rot, int m) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        arr[i] = (arr[i] + rot + (int)i) %% m;\n"
        "    }\n"
        "}\n\n"
        "/* Count how many of the first n ints in arr equal target. */\n"
        "static int count_equal_%d(const int *arr, size_t n, int target) {\n" % idx +
        "    int count = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (arr[i] == target) {\n"
        "            ++count;\n"
        "        }\n"
        "    }\n"
        "    return count;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int arr[%d];\n" % n +
        _emit_fill_array(mod, mul, add) +
        "    rotate_elems_%d(arr, n, %d, %d);\n" % (idx, rot, mod) +
        "    return count_equal_%d(arr, n, %d);\n" % (idx, target) +
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-element int array from the seed (each element in [0, %d) via a modular "
        "map), then runs a pre-processing TRANSFORM stage -- rotate_elems rewrites each element as "
        "(element + %d + index) %% %d, keeping every value in [0, %d) -- before the count pass scans the "
        "transformed array for elements equal to the target %d. Because every intermediate is reduced "
        "modulo %d and the count is bounded by n = %d, per SEI CERT INT30-C/INT32-C no signed overflow "
        "can occur and (ISO C11 6.5.5) the modular arithmetic is well defined; no two unbounded operands "
        "are multiplied and no heap is used. Array indices stay in [0, %d). Distinct seeds yield distinct "
        "counts, so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, rot, mod, mod, target, mod, n, n)
    )
    instruction = (
        "Implement int %s(int seed): let s = seed mod %d and build a %d-element int array whose element "
        "i is (s + i*%d + s*i + %d) mod %d, rotate each element to (element+%d+i) mod %d, then count and "
        "return how many of the rotated elements equal %d." %
        (fn, mod, n, mul, add, mod, rot, mod, target)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- per-value histogram + a second computed quantity (modal count).    #
# --------------------------------------------------------------------------- #
def _level2(idx, fn, n, mul, add, mod, target):
    def ref(seed):
        arr = [_elem(seed, i, mul, add, mod) for i in range(n)]
        hist = [0] * mod
        for x in arr:
            hist[x] += 1
        target_count = hist[target]
        # Second computed quantity: the largest bucket count (modal frequency).
        modal = 0
        for c in hist:
            if c > modal:
                modal = c
        return target_count + modal

    seeds = _choose_seeds(ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int arr[%d];\n" % n +
        _emit_fill_array(mod, mul, add) +
        "    /* Tally each element into a per-value histogram (values in [0, %d)). */\n" % mod +
        "    int hist[%d] = {0};\n" % mod +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        ++hist[arr[i]];\n"
        "    }\n"
        "    /* Primary: the target's count, read straight from the table. */\n"
        "    int target_count = hist[%d];\n" % target +
        "    /* Second computed quantity: the largest bucket count (modal). */\n"
        "    int modal = 0;\n"
        "    for (size_t v = 0; v < %d; ++v) {\n" % mod +
        "        if (hist[v] > modal) {\n"
        "            modal = hist[v];\n"
        "        }\n"
        "    }\n"
        "    return target_count + modal;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-element int array from the seed (each element in [0, %d) via a modular "
        "map) and tallies the elements into a per-value histogram of %d buckets -- the modular map "
        "guarantees every value is a valid index in [0, %d) so no out-of-bounds write occurs (ISO C11 "
        "6.5.6). It reads the target's count (%d) straight out of the table, then folds in a SECOND "
        "computed quantity: the largest bucket count (the modal frequency). Every bucket count and the "
        "result are bounded by n = %d, so per SEI CERT INT30-C/INT32-C no int overflows; no two "
        "unbounded operands are multiplied and no heap is used. Distinct seeds yield distinct results, "
        "so the testbench discriminates against any constant-return stub." %
        (idx, n, mod, mod, mod, target, n)
    )
    instruction = (
        "Implement int %s(int seed): let s = seed mod %d and build a %d-element int array whose element "
        "i is (s + i*%d + s*i + %d) mod %d, tally the elements into a per-value histogram, then return "
        "the count of value %d plus the largest bucket count (the most frequent value's frequency)." %
        (fn, mod, n, mul, add, mod, target)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap linked list + recursive equal-count + second iterative count. #
# --------------------------------------------------------------------------- #
def _level3(idx, fn, n, mul, add, mod, target):
    target2 = (target + 1) % mod

    def ref(seed):
        arr = [_elem(seed, i, mul, add, mod) for i in range(n)]
        # Recursive count of nodes equal to target.
        c1 = sum(1 for x in arr if x == target)
        # Second iterative count of nodes equal to (target+1) mod m.
        c2 = sum(1 for x in arr if x == target2)
        return c1 + c2

    seeds = _choose_seeds(ref)
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "/* Free every node in the list. */\n"
        "static void free_list_%d(struct Node_%d *head) {\n" % (idx, idx) +
        "    while (head != NULL) {\n"
        "        struct Node_%d *nx = head->next;\n" % idx +
        "        free(head);\n"
        "        head = nx;\n"
        "    }\n"
        "}\n\n"
        "/* Recursive traversal: count nodes whose value equals target. */\n"
        "static int count_eq_%d(const struct Node_%d *head, int target) {\n" % (idx, idx) +
        "    if (head == NULL) {\n"
        "        return 0;\n"
        "    }\n"
        "    int rest = count_eq_%d(head->next, target);\n" % idx +
        "    if (head->value == target) {\n"
        "        return 1 + rest;\n"
        "    }\n"
        "    return rest;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int arr[%d];\n" % n +
        _emit_fill_array(mod, mul, add) +
        "    /* Build a singly-linked list, one node per element. */\n"
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "        if (node == NULL) {\n"
        "            free_list_%d(head);\n" % idx +
        "            return -1;\n"
        "        }\n"
        "        node->value = arr[i];\n"
        "        node->next = head;\n"
        "        head = node;\n"
        "    }\n"
        "    /* Recursive count of nodes equal to the target. */\n"
        "    int c1 = count_eq_%d(head, %d);\n" % (idx, target) +
        "    /* Second iterative count of nodes equal to (target+1) mod m. */\n"
        "    int c2 = 0;\n"
        "    for (const struct Node_%d *p = head; p != NULL; p = p->next) {\n" % idx +
        "        if (p->value == %d) {\n" % target2 +
        "            ++c2;\n"
        "        }\n"
        "    }\n"
        "    free_list_%d(head);\n" % idx +
        "    return c1 + c2;\n"
        "}\n"
    )
    reasoning = (
        "f_%d builds a fixed %d-element int array from the seed (each element in [0, %d) via a modular "
        "map), then mallocs a struct Node per element and pushes it onto a singly-linked list. A "
        "RECURSIVE traversal (count_eq) counts the nodes equal to the target %d, and a second iterative "
        "traversal counts the nodes equal to (target+1) mod %d = %d; the result sums both. Each count is "
        "bounded by n = %d and the sum by 2*n, so per SEI CERT INT30-C/INT32-C no int overflows; no two "
        "unbounded operands are multiplied. Every node is freed on every path -- including the OOM path "
        "that frees the partial list before returning -1 -- per SEI CERT MEM31-C, so no leak occurs "
        "(ISO C11 7.22.3). Distinct seeds yield distinct results, so the testbench discriminates against "
        "any constant-return stub." %
        (idx, n, mod, target, mod, target2, n)
    )
    instruction = (
        "Implement int %s(int seed): let s = seed mod %d and build a %d-element int array whose element "
        "i is (s + i*%d + s*i + %d) mod %d, push every element onto a heap singly-linked list, then "
        "recursively count the nodes equal to %d and, in a second traversal, count the nodes equal to "
        "%d; return the sum of the two counts, freeing the whole list." %
        (fn, mod, n, mul, add, mod, target, target2)
    )
    return _pack(fn, seeds, exps, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Axis A multi-test adoption (single-arg; reuses module's _elem helper SSOT). #
# --------------------------------------------------------------------------- #
def _params_for_idx(idx):
    """Mirror of family_arr_count_val's parameter derivation."""
    n = 8 + (idx % 5)
    mul = 1 + (idx % 7)
    add = idx % 11
    mod = 13 + (idx % 17)
    target = idx % mod
    return n, mul, add, mod, target


def _oracle_arr_count_val(seed, complexity, idx):
    """Tier-specific oracle reusing module's _elem helper as SSOT. Takes
    idx because tier L1 uses rot = 1 + (idx % 5)."""
    complexity = max(0, min(int(complexity), 3))
    n, mul, add, mod, target = _params_for_idx(idx)
    arr = [_elem(seed, i, mul, add, mod) for i in range(n)]
    if complexity == 0:
        return sum(1 for x in arr if x == target)
    if complexity == 1:
        rot = 1 + (idx % 5)
        arr2 = [(arr[i] + rot + i) % mod for i in range(n)]
        return sum(1 for x in arr2 if x == target)
    if complexity == 2:
        hist = [0] * mod
        for x in arr:
            hist[x] += 1
        return hist[target] + (max(hist) if hist else 0)
    # complexity == 3
    target2 = (target + 1) % mod
    return sum(1 for x in arr if x == target) + sum(1 for x in arr if x == target2)


def gen_arr_count_val_tests(idx, complexity=0):
    """Spec-derived testpoints for family_arr_count_val's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    _n, _mul, _add, mod, _target = _params_for_idx(idx)

    seed_specs = [
        (0,        "boundary:seed=0_min_modular"),
        (mod - 1,  "boundary:seed=mod-1_pre_wraparound"),
        (mod,      "boundary:seed=mod_wraparound_equiv_to_0"),
        (mod // 2, "interior:seed=mod/2_midpoint"),
        (-1,       "boundary:seed=-1_floored_modulo_probe"),
    ]
    return [
        TestEntry(
            input=seed,
            expected=_oracle_arr_count_val(seed, complexity, idx),
            discriminates_because=why,
        )
        for seed, why in seed_specs
    ]


family_arr_count_val.gen_tests = gen_arr_count_val_tests


def gen_arr_count_val_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_arr_count_val via shared mutation library.

    Phase 4 full-fan-out batch 3. Counting-array-elements-equal-to-target shape;
    idx-aware oracle pattern (parallel to family_arr_search). Q3 measurement
    empirical anchor: arr_count_val showed +1 single-test rejection delta —
    multi-test discrimination matters here.
    """
    from mutation_library import FamilyContext, gen_via_mutation_lib

    n, mul, add, mod, target = _params_for_idx(idx)
    sample_inputs = (0, mod - 1, mod, mod // 2, -1)
    positive_quad = family_arr_count_val(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_arr_count_val(seed, complexity, idx),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_arr_count_val.gen_negatives = gen_arr_count_val_negatives
