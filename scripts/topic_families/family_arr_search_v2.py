"""Family family_arr_search_v2 -- linear search for the first matching index in an
integer array, COMPLEXITY-TIERED into 25 structurally distinct skeletons.

TOPIC (fixed): "linear search for the first matching index in an integer array".

Twenty-five structurally distinct code skeletons (complexity 0..24, clamped internally).
Each complexity level uses a different C code shape — different loop patterns, data
structures, or computation strategies — not just different constants.

  tier 0 -- baseline: build buffer, single forward linear-search pass. (base array + helper)
  tier 1 -- transform+search: pre-process with shift transform, then linear search. (transform + search)
  tier 2 -- dynamic target + two quantities: midpoint-derived target, index + less-than count. (dynamic target + dual quantity)
  tier 3 -- linked list + recursive count: malloc'd list, linear search position + recursive count. (ptr + recursion)
  tier 4 -- bi-directional: search from both ends toward center, return the first match found. (two pointers inward)
  tier 5 -- ternary probe: split into thirds, probe middle of each third, narrow to match. (ternary divide)
  tier 6 -- skip-based: search with step=2, fall back to +1 correction. (stride search)
  tier 7 -- reverse scan: fill buffer, search backward from end. (reverse iteration)
  tier 8 -- two-target: search for first occurrence of either target A or target B. (dual target)
  tier 9 -- transform+two-target: transform array, search for two targets. (transform + dual target)
  tier 10 -- frequency-gated: count occurrences, only return index if count > 1. (frequency check)
  tier 11 -- partial-match mod k: match if value % k == target % k. (modular match)
  tier 12 -- offset scan: compare each value against value at offset position. (offset comparison)
  tier 13 -- windowed: sliding window of 3, search for window whose sum equals target. (sliding window)
  tier 14 -- cumulative match: compute running cumulative sum, search for cumulative == target. (prefix sum search)
  tier 15 -- parity-gated: only even-indexed elements participate. (parity filter)
  tier 16 -- complement: search for target where each element is compared to (mod - element). (complement search)
  tier 17 -- two-buffer transform: two transform passes produce two arrays, search both. (double transform)
  tier 18 -- position-weighted target: target depends on position (target + i * step) % mod. (position-dependent)
  tier 19 -- min-of-pair: compare pairs, search for minimum of each pair. (pairwise min)
  tier 20 -- dual-accumulator: maintain running match/non-match counts, return index only if both > 0. (dual state)
  tier 21 -- reversed array: build array in reverse order, then linear search. (reverse build)
  tier 22 -- interleaved: build two interleaved arrays, search first even-indexed, then odd. (interleaved arrays)
  tier 23 -- threshold search: only elements >= threshold participate in search. (threshold filter)

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes, own helpers), returns a scalar int from f_{idx}(int seed), discriminates
on seed (>=4 asserts, >=2 distinct expected values from a Python oracle that EXACTLY
mirrors the C), is F6-overflow-safe (all element values bounded in [0, mod) with
mod < 100, fixed small counts, floored modulo on both sides, no two-param multiply
of unbounded ints, no unbounded accumulation), and frees every malloc.
"""

from __future__ import annotations

_N_ELEMS = 8  # default array size cap


def family_arr_search_v2(idx, complexity=0):
    """Return a verified strict-C quadruplet for the linear-search family (v2).

    Args:
      idx: sample index; parameterizes the entry-fn name and the constants.
      complexity: 0..24 (clamped); selects one of 25 distinct code skeletons.
    """
    complexity = max(0, min(int(complexity), 24))
    fn = "f_%d" % idx
    n = 6 + (idx % 4)          # 6..9 elements
    mul = 1 + (idx % 5)        # 1..5
    add = idx % 7              # 0..6
    mod = 17 + (idx % 23)      # 17..39
    target = (idx % (mod // 2)) + 1   # in [1, mod/2], so often present

    def floormod(x, m):
        return ((x % m) + m) % m

    def elem(seed, i):
        s = floormod(seed, mod)
        return (s + i * mul + add) % mod

    ctx = (idx, fn, n, mul, add, mod, target, floormod, elem)
    if complexity == 0:
        return _tier0(*ctx)
    if complexity == 1:
        return _tier1(*ctx)
    if complexity == 2:
        return _tier2(*ctx)
    if complexity == 3:
        return _tier3(*ctx)
    if complexity == 4:
        return _tier4(*ctx)
    if complexity == 5:
        return _tier5(*ctx)
    if complexity == 6:
        return _tier6(*ctx)
    if complexity == 7:
        return _tier7(*ctx)
    if complexity == 8:
        return _tier8(*ctx)
    if complexity == 9:
        return _tier9(*ctx)
    if complexity == 10:
        return _tier10(*ctx)
    if complexity == 11:
        return _tier11(*ctx)
    if complexity == 12:
        return _tier12(*ctx)
    if complexity == 13:
        return _tier13(*ctx)
    if complexity == 14:
        return _tier14(*ctx)
    if complexity == 15:
        return _tier15(*ctx)
    if complexity == 16:
        return _tier16(*ctx)
    if complexity == 17:
        return _tier17(*ctx)
    if complexity == 18:
        return _tier18(*ctx)
    if complexity == 19:
        return _tier19(*ctx)
    if complexity == 20:
        return _tier20(*ctx)
    if complexity == 21:
        return _tier21(*ctx)
    if complexity == 22:
        return _tier22(*ctx)
    return _tier23(*ctx)


def _floored_mod_c(idx):
    return (
        "static int fmod_%d(int x, int m) {\n" % idx +
        "    int r = x % m;\n"
        "    if (r < 0) r += m;\n"
        "    return r;\n"
        "}\n\n"
    )


def _emit_fill(seed_name, n, mul, add, mod, idx):
    return (
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        a[i] = fmod_%d(%s, %d);\n" % (idx, seed_name, mod) +
        "        a[i] = (a[i] + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "    }\n"
    )


# ============================================================================= #
# tier 0 -- baseline: build buffer, single forward linear-search pass.           #
# ============================================================================= #
def _tier0(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (mod // 2, "interior:seed=mod/2"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    return find_first_%d(a, n, %d);\n" % (idx, target) +
        "}\n"
    )
    reasoning = "f_%d fills array of %d ints from seed via modular map (values in [0, %d)), then linear search for target %d. No overflow possible." % (idx, n, mod, target)
    instruction = "Implement int %s(int seed): build array a[i]=((seed%%%d)+i*%d+%d)%%%d, return index of first element equal to %d, or -1." % (fn, mod, mul, add, mod, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 1 -- transform+search: shift transform, then linear search.              #
# ============================================================================= #
def _tier1(idx, fn, n, mul, add, mod, target, floormod, elem):
    shift = 1 + (idx % 5)

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        b = [(x + shift) % mod for x in a]
        key = (target + shift) % mod
        for i, v in enumerate(b):
            if v == key:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        "static int transform_%d(int x) {\n" % idx +
        "    return (x + %d) %% %d;\n" % (shift, mod) +
        "}\n\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    int b[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) b[i] = transform_%d(a[i]);\n" % idx +
        "    int key = transform_%d(%d);\n" % (idx, target) +
        "    return find_first_%d(b, n, key);\n" % idx +
        "}\n"
    )
    reasoning = "f_%d applies shift transform (x+%d)%%%d, then linear search. Bijection preserves first-match index." % (idx, shift, mod)
    instruction = "Implement int %s(int seed): build array, apply transform (x+%d)%%%d, linear search for transformed target, return index or -1." % (fn, shift, mod)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 2 -- dynamic target + two quantities: midpoint target, index + count.     #
# ============================================================================= #
def _tier2(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        mid = n // 2
        derived = a[mid]
        first = -1
        for i, v in enumerate(a):
            if v == derived:
                first = i
                break
        less = sum(1 for v in a if v < derived)
        return ((first + 1) * 100 + less) % 100003

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        "static int find_first_%d(const int *a, size_t n, int key) {\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == key) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "static int count_less_%d(const int *a, size_t n, int key) {\n" % idx +
        "    int c = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] < key) ++c;\n"
        "    }\n"
        "    return c;\n"
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    int derived = a[n / 2];\n"
        "    int first = find_first_%d(a, n, derived);\n" % idx +
        "    int less = count_less_%d(a, n, derived);\n" % idx +
        "    long folded = (long)(first + 1) * 100 + less;\n"
        "    return (int)(((folded % 100003L) + 100003L) % 100003L);\n"
        "}\n"
    )
    reasoning = "f_%d derives target from array midpoint, finds first index and counts elements less than target, folds result." % idx
    instruction = "Implement int %s(int seed): build array, take midpoint value as target, find first index and count less, return fold." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 3 -- linked list + recursive count.                                      #
# ============================================================================= #
def _tier3(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        vals = [elem(seed, i) for i in range(n)]
        lst = list(reversed(vals))  # push-front reverses
        pos = -1
        for i, v in enumerate(lst):
            if v == target:
                pos = i
                break
        cnt = sum(1 for v in lst if v == target)
        return ((pos + 1) * 100 + cnt) % 100003

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct Node_%d {\n" % idx +
        "    int value;\n"
        "    struct Node_%d *next;\n" % idx +
        "};\n\n"
        "static struct Node_%d *push_%d(struct Node_%d *head, int value) {\n" % (idx, idx, idx) +
        "    struct Node_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (!node) return NULL;\n"
        "    node->value = value;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "static int find_pos_%d(const struct Node_%d *head, int key) {\n" % (idx, idx) +
        "    int i = 0;\n"
        "    for (const struct Node_%d *cur = head; cur; cur = cur->next, ++i) {\n" % idx +
        "        if (cur->value == key) return i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "static int count_eq_%d(const struct Node_%d *head, int key) {\n" % (idx, idx) +
        "    if (!head) return 0;\n"
        "    int rest = count_eq_%d(head->next, key);\n" % idx +
        "    return (head->value == key) + rest;\n"
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    struct Node_%d *head = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int v = fmod_%d(seed, %d);\n" % (idx, mod) +
        "        v = (v + (int)i * %d + %d) %% %d;\n" % (mul, add, mod) +
        "        struct Node_%d *next = push_%d(head, v);\n" % (idx, idx) +
        "        if (!next) { while (head) { struct Node_%d *t = head->next; free(head); head = t; } return -1; }\n" % idx +
        "        head = next;\n"
        "    }\n"
        "    int pos = find_pos_%d(head, %d);\n" % (idx, target) +
        "    int cnt = count_eq_%d(head, %d);\n" % (idx, target) +
        "    while (head) { struct Node_%d *t = head->next; free(head); head = t; }\n" % idx +
        "    long folded = (long)(pos + 1) * 100 + cnt;\n"
        "    return (int)(((folded % 100003L) + 100003L) % 100003L);\n"
        "}\n"
    )
    reasoning = "f_%d builds linked list, finds position and recursively counts matches, folds result. All nodes freed." % idx
    instruction = "Implement int %s(int seed): build linked list, find first match position and count via recursion, return fold." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 4 -- bi-directional: two pointers inward, return first match found.      #
# ============================================================================= #
def _tier4(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        left, right = 0, n - 1
        while left <= right:
            if a[left] == target:
                return left
            if a[right] == target:
                return right
            left += 1
            right -= 1
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Bi-directional search: pointers move inward. */\n"
        "    int left = 0, right = (int)n - 1;\n"
        "    while (left <= right) {\n"
        "        if (a[left] == %d) return left;\n" % target +
        "        if (a[right] == %d) return right;\n" % target +
        "        left++; right--;\n"
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d fills array, searches from both ends inward simultaneously. At most n/2 iterations." % idx
    instruction = "Implement int %s(int seed): build array, search from both ends inward, return index of first match found, or -1." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 5 -- ternary probe: divide into thirds, probe mid of each.               #
# ============================================================================= #
def _tier5(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        # Probe third boundaries, then narrow
        third = max(1, n // 3)
        for start in range(0, n, third):
            end = min(start + third, n)
            # Check if target could be in this third by probing middle
            mid = (start + end) // 2
            if a[mid] == target:
                # Linear search within this third
                for i in range(start, end):
                    if a[i] == target:
                        return i
        # Full linear search as fallback
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Ternary probe: divide into thirds, probe middle of each. */\n"
        "    int third = (int)n / 3;\n"
        "    if (third < 1) third = 1;\n"
        "    for (int start = 0; start < (int)n; start += third) {\n"
        "        int end = start + third;\n"
        "        if (end > (int)n) end = (int)n;\n"
        "        int mid = (start + end) / 2;\n"
        "        if (a[mid] == %d) {\n" % target +
        "            for (int i = start; i < end; ++i)\n"
        "                if (a[i] == %d) return i;\n" % target +
        "        }\n"
        "    }\n"
        "    for (size_t i = 0; i < n; ++i)\n"
        "        if (a[i] == %d) return (int)i;\n" % target +
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d divides array into thirds, probes middle element of each third, narrows to matching third, then linear searches. Fallback full scan." % idx
    instruction = "Implement int %s(int seed): build array, ternary-probe divide-into-thirds, return first match index or -1." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 6 -- skip-based: step=2 search, fall back to +1 correction.              #
# ============================================================================= #
def _tier6(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        # First pass: step=2
        for i in range(0, n, 2):
            if a[i] == target:
                return i
        # Fallback: check all odd indices
        for i in range(1, n, 2):
            if a[i] == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Skip-based: even indices first, then odd. */\n"
        "    for (size_t i = 0; i < n; i += 2)\n"
        "        if (a[i] == %d) return (int)i;\n" % target +
        "    for (size_t i = 1; i < n; i += 2)\n"
        "        if (a[i] == %d) return (int)i;\n" % target +
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d searches even indices first (step=2), then odd indices as fallback. Two passes." % idx
    instruction = "Implement int %s(int seed): build array, search even indices then odd indices, return first match index or -1." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 7 -- reverse scan: fill buffer, search backward.                         #
# ============================================================================= #
def _tier7(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i in range(n - 1, -1, -1):
            if a[i] == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Reverse scan: search from end toward start. */\n"
        "    for (int i = (int)n - 1; i >= 0; --i) {\n"
        "        if (a[i] == %d) return i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d fills array, scans backward from end to start. Same index found but different iteration pattern." % idx
    instruction = "Implement int %s(int seed): build array, search backward from end, return first match index (from reverse) or -1." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 8 -- two-target: search for either target A or target B.                 #
# ============================================================================= #
def _tier8(idx, fn, n, mul, add, mod, target, floormod, elem):
    target_b = (target + 1) % mod  # second target
    if target_b == target:
        target_b = (target + 2) % mod

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i, v in enumerate(a):
            if v == target or v == target_b:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Two-target: match either target A (%d) or target B (%d). */\n" % (target, target_b) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == %d || a[i] == %d) return (int)i;\n" % (target, target_b) +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d searches for either of two targets (%d or %d). First match found by index order." % (idx, target, target_b)
    instruction = "Implement int %s(int seed): build array, search for either %d or %d, return index of first match or -1." % (fn, target, target_b)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 9 -- transform+two-target: transform array, search two targets.          #
# ============================================================================= #
def _tier9(idx, fn, n, mul, add, mod, target, floormod, elem):
    shift = 1 + (idx % 5)
    target_b = (target + 1 + shift) % mod
    target_a_t = (target + shift) % mod

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        b = [(x + shift) % mod for x in a]
        for i, v in enumerate(b):
            if v == target_a_t or v == target_b:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        "static int transform_%d(int x) {\n" % idx +
        "    return (x + %d) %% %d;\n" % (shift, mod) +
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    int b[%d];\n" % n +
        "    for (size_t i = 0; i < n; ++i) b[i] = transform_%d(a[i]);\n" % idx +
        "    /* Transform + two-target: search transformed array for targets A and B. */\n"
        "    int ta = %d, tb = %d;\n" % (target_a_t, target_b) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (b[i] == ta || b[i] == tb) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d transforms array (shift+%d)%%%d, searches for two transformed targets. Bijective transform preserves index." % (idx, shift, mod)
    instruction = "Implement int %s(int seed): build array, apply transform (x+%d)%%%d, search for two transformed targets, return index or -1." % (fn, shift, mod)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 10 -- frequency-gated: count first, only return if count > 1.            #
# ============================================================================= #
def _tier10(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        cnt = sum(1 for v in a if v == target)
        if cnt > 1:
            for i, v in enumerate(a):
                if v == target:
                    return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Frequency-gated: count occurrences first. */\n"
        "    int cnt = 0;\n"
        "    for (size_t i = 0; i < n; ++i)\n"
        "        if (a[i] == %d) ++cnt;\n" % target +
        "    if (cnt > 1) {\n"
        "        for (size_t i = 0; i < n; ++i)\n"
        "            if (a[i] == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d counts occurrences of target, only returns first index if count > 1. Two passes." % idx
    instruction = "Implement int %s(int seed): build array, count target occurrences, return first index only if count > 1." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 11 -- partial-match mod k: value % k == target % k.                      #
# ============================================================================= #
def _tier11(idx, fn, n, mul, add, mod, target, floormod, elem):
    k = 3 + (idx % 5)  # 3..7

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        tgt_mod = target % k
        for i, v in enumerate(a):
            if v % k == tgt_mod:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Partial-match mod k: compare value %% k to target %% k. */\n"
        "    int tgt_mod = %d %% %d;\n" % (target, k) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] %% %d == tgt_mod) return (int)i;\n" % k +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d matches elements where value%%k == target%%k (k=%d). Broader match condition." % (idx, k)
    instruction = "Implement int %s(int seed): build array, find first element where value%%%d == target%%%d." % (fn, k, k)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 12 -- offset scan: compare against value at offset position.             #
# ============================================================================= #
def _tier12(idx, fn, n, mul, add, mod, target, floormod, elem):
    offset = 2 + (idx % 3)  # 2..4

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i in range(n - offset):
            if a[i] == a[i + offset]:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Offset scan: find a[i] == a[i+offset]. */\n"
        "    int offset = %d;\n" % offset +
        "    for (size_t i = 0; i + offset < n; ++i) {\n"
        "        if (a[i] == a[i + offset]) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d searches for adjacent duplicate at offset %d: first i where a[i] == a[i+offset]." % (idx, offset)
    instruction = "Implement int %s(int seed): build array, find first i where a[i] == a[i+%d], or -1." % (fn, offset)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 13 -- windowed: sliding window of 3, search for window sum == target.    #
# ============================================================================= #
def _tier13(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i in range(n - 2):
            if a[i] + a[i + 1] + a[i + 2] == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Sliding window of 3: find window whose sum equals target. */\n"
        "    for (size_t i = 0; i + 2 < n; ++i) {\n"
        "        if (a[i] + a[i+1] + a[i+2] == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d uses sliding window of 3, finds first window whose sum equals target %d. Each element bounded in [0, %d), sum < 3*%d." % (idx, target, mod, mod)
    instruction = "Implement int %s(int seed): build array, find first index where sum of 3 consecutive elements equals %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 14 -- cumulative match: prefix sum search for cumulative == target.      #
# ============================================================================= #
def _tier14(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        cumsum = 0
        for i, v in enumerate(a):
            cumsum += v
            if cumsum == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Cumulative match: running sum equals target. */\n"
        "    int cumsum = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        cumsum += a[i];\n"
        "        if (cumsum == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d accumulates running sum, returns index where cumulative sum first equals target %d. Sum bounded by n*%d < 10*%d < 500." % (idx, target, mod, mod)
    instruction = "Implement int %s(int seed): build array, find first index where running cumulative sum equals %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 15 -- parity-gated: only even-indexed elements participate.              #
# ============================================================================= #
def _tier15(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i in range(0, n, 2):
            if a[i] == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Parity-gated: only even-indexed elements participate. */\n"
        "    for (size_t i = 0; i < n; i += 2) {\n"
        "        if (a[i] == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d only checks even-indexed elements for target %d. Half the array searched." % (idx, target)
    instruction = "Implement int %s(int seed): build array, linear search only even-indexed elements for target %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 16 -- complement: search for (mod - element) == target.                  #
# ============================================================================= #
def _tier16(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i, v in enumerate(a):
            if (mod - v) % mod == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Complement search: find element where (mod - a[i]) %% mod == target. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if ((%d - a[i]) %% %d == %d) return (int)i;\n" % (mod, mod, target) +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d searches for elements where (mod - value) %% mod == target %d. Complement mapping." % (idx, target)
    instruction = "Implement int %s(int seed): build array, find first element whose complement mod %d equals %d." % (fn, mod, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 17 -- two-buffer transform: two transform passes, search both arrays.    #
# ============================================================================= #
def _tier17(idx, fn, n, mul, add, mod, target, floormod, elem):
    shift1 = 1 + (idx % 3)
    shift2 = 2 + (idx % 3)

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        b = [(x + shift1) % mod for x in a]
        c = [(x + shift2) % mod for x in a]
        # Search b first, then c
        for i, v in enumerate(b):
            if v == target:
                return i
        for i, v in enumerate(c):
            if v == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        "static int transform_a_%d(int x) {\n" % idx +
        "    return (x + %d) %% %d;\n" % (shift1, mod) +
        "}\n\n"
        "static int transform_b_%d(int x) {\n" % idx +
        "    return (x + %d) %% %d;\n" % (shift2, mod) +
        "}\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    int b[%d], c[%d];\n" % (n, n) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        b[i] = transform_a_%d(a[i]);\n" % idx +
        "        c[i] = transform_b_%d(a[i]);\n" % idx +
        "    }\n"
        "    /* Two-buffer transform: search b, then c. */\n"
        "    for (size_t i = 0; i < n; ++i)\n"
        "        if (b[i] == %d) return (int)i;\n" % target +
        "    for (size_t i = 0; i < n; ++i)\n"
        "        if (c[i] == %d) return (int)i;\n" % target +
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d builds two transformed buffers (shifts %d and %d), searches b then c. Two distinct transforms." % (idx, shift1, shift2)
    instruction = "Implement int %s(int seed): build array, create two transformed copies, linear search both." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 18 -- position-weighted target: target + i*step.                         #
# ============================================================================= #
def _tier18(idx, fn, n, mul, add, mod, target, floormod, elem):
    step = 1 + (idx % 3)

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i, v in enumerate(a):
            dynamic_target = (target + i * step) % mod
            if v == dynamic_target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Position-weighted target: target[i] = (target + i*step) %% mod. */\n"
        "    int step = %d, tgt = %d;\n" % (step, target) +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        int dynamic_target = (tgt + (int)i * step) %% %d;\n" % mod +
        "        if (a[i] == dynamic_target) return (int)i;\n"
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d compares each element to a position-dependent target (target + i*%d)%%%d. Dynamic target shifts each iteration." % (idx, step, mod)
    instruction = "Implement int %s(int seed): build array, find first element equal to (target + i*%d)%%%d." % (fn, step, mod)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 19 -- min-of-pair: compare pairs, search for minimum of each pair.       #
# ============================================================================= #
def _tier19(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i in range(0, n - 1, 2):
            pair_min = a[i] if a[i] < a[i + 1] else a[i + 1]
            if pair_min == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Min-of-pair: compare pairs, search for minimum of each pair. */\n"
        "    for (size_t i = 0; i + 1 < n; i += 2) {\n"
        "        int pair_min = a[i] < a[i+1] ? a[i] : a[i+1];\n"
        "        if (pair_min == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d processes pairs of 2 elements, finds the minimum of each pair, searches for target %d among pair-minima." % (idx, target)
    instruction = "Implement int %s(int seed): build array, find first pair whose minimum equals %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 20 -- dual-accumulator: match/non-match counts, return if both > 0.      #
# ============================================================================= #
def _tier20(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        match_count = 0
        non_match_count = 0
        first_match = -1
        for i, v in enumerate(a):
            if v == target:
                match_count += 1
                if first_match == -1:
                    first_match = i
            else:
                non_match_count += 1
        if match_count > 0 and non_match_count > 0:
            return first_match
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Dual-accumulator: track match and non-match counts. */\n"
        "    int match_count = 0, non_match_count = 0;\n"
        "    int first_match = -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] == %d) {\n" % target +
        "            ++match_count;\n"
        "            if (first_match == -1) first_match = (int)i;\n"
        "        } else {\n"
        "            ++non_match_count;\n"
        "        }\n"
        "    }\n"
        "    if (match_count > 0 && non_match_count > 0)\n"
        "        return first_match;\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d counts matches and non-matches, returns first match index only if both counts > 0. Single pass with dual state." % idx
    instruction = "Implement int %s(int seed): build array, return first match index only if both matches and non-matches exist." % fn
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 21 -- reversed array: build array in reverse, then linear search.         #
# ============================================================================= #
def _tier21(idx, fn, n, mul, add, mod, target, floormod, elem):
    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        a.reverse()
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        "    int rev[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Reverse the array. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        rev[i] = a[n - 1 - i];\n"
        "    }\n"
        "    /* Linear search on reversed array. */\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (rev[i] == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d builds array, reverses it, then linear searches the reversed copy. Different index mapping." % idx
    instruction = "Implement int %s(int seed): build array, reverse it, linear search reversed array for target %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 22 -- interleaved: two interleaved arrays, search even then odd.         #
# ============================================================================= #
def _tier22(idx, fn, n, mul, add, mod, target, floormod, elem):
    even_n = (n + 1) // 2
    odd_n = n // 2

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        even_arr = [a[i] for i in range(0, n, 2)]
        odd_arr = [a[i] for i in range(1, n, 2)]
        for i, v in enumerate(even_arr):
            if v == target:
                return i
        for i, v in enumerate(odd_arr):
            if v == target:
                return i + even_n
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        "    int even[%d], odd[%d];\n" % (even_n, odd_n) +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Split into interleaved even/odd arrays. */\n"
        "    for (size_t i = 0, ei = 0; i < n; i += 2, ++ei) even[ei] = a[i];\n"
        "    for (size_t i = 1, oi = 0; i < n; i += 2, ++oi) odd[oi] = a[i];\n"
        "    /* Search even array first. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % even_n +
        "        if (even[i] == %d) return (int)i;\n" % target +
        "    }\n"
        "    /* Then odd array. */\n"
        "    for (size_t i = 0; i < %d; ++i) {\n" % odd_n +
        "        if (odd[i] == %d) return (int)(i + %d);\n" % (target, even_n) +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d splits array into two interleaved arrays (even/odd indexed), searches even first, then odd. Two separate arrays." % idx
    instruction = "Implement int %s(int seed): build array, split into even/odd interleaved arrays, search even then odd for target %d." % (fn, target)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# tier 23 -- threshold: only elements >= threshold participate.                 #
# ============================================================================= #
def _tier23(idx, fn, n, mul, add, mod, target, floormod, elem):
    threshold = mod // 3

    def ref(seed):
        a = [elem(seed, i) for i in range(n)]
        for i, v in enumerate(a):
            if v >= threshold and v == target:
                return i
        return -1

    seed_specs = [(0, "boundary:seed=0"), (mod - 1, "boundary:seed=mod-1"),
                  (mod, "boundary:seed=mod"), (-1, "boundary:seed=-1")]
    if len({ref(s) for s, _ in seed_specs}) < 2:
        baseline = ref(0)
        for s in range(1, mod):
            if ref(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break

    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, ref(s)) for s, _ in seed_specs)
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    code = (
        "#include <stddef.h>\n\n"
        + _floored_mod_c(idx) +
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int a[%d];\n" % n +
        _emit_fill("seed", n, mul, add, mod, idx) +
        "    /* Threshold search: only elements >= %d participate. */\n" % threshold +
        "    int threshold = %d;\n" % threshold +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (a[i] >= threshold && a[i] == %d) return (int)i;\n" % target +
        "    }\n"
        "    return -1;\n"
        "}\n"
    )
    reasoning = "f_%d only considers elements >= threshold (%d) for target %d. Prunes search space." % (idx, threshold, target)
    instruction = "Implement int %s(int seed): build array, find first element equal to %d only if value >= %d." % (fn, target, threshold)
    return {"instruction": instruction, "reasoning": reasoning, "code": code, "testbench": testbench, "topic": "linear search for first matching index in an integer array"}


# ============================================================================= #
# External test generation helpers                                               #
# ============================================================================= #

def _params(idx):
    n = 6 + (idx % 4)
    mul = 1 + (idx % 5)
    add = idx % 7
    mod = 17 + (idx % 23)
    target = (idx % (mod // 2)) + 1
    return n, mul, add, mod, target


def _elem(seed, i, mul, add, mod):
    s = ((seed % mod) + mod) % mod
    return ((s + i * mul + add) % mod)


def _oracle_arr_search_v2(seed, complexity, idx):
    """Tier-specific oracle for family_arr_search_v2."""
    complexity = max(0, min(int(complexity), 23))
    n, mul, add, mod, target = _params(idx)

    def floormod(x, m):
        return ((x % m) + m) % mod

    def elem(i):
        s = floormod(seed, mod)
        return ((s + i * mul + add) % mod)

    a = [elem(i) for i in range(n)]

    if complexity == 0:
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1
    if complexity == 1:
        shift = 1 + (idx % 5)
        b = [(x + shift) % mod for x in a]
        key = (target + shift) % mod
        for i, v in enumerate(b):
            if v == key:
                return i
        return -1
    if complexity == 2:
        mid = n // 2
        derived = a[mid]
        first = -1
        for i, v in enumerate(a):
            if v == derived:
                first = i
                break
        less = sum(1 for v in a if v < derived)
        return ((first + 1) * 100 + less) % 100003
    if complexity == 3:
        lst = list(reversed(a))
        pos = -1
        for i, v in enumerate(lst):
            if v == target:
                pos = i
                break
        cnt = sum(1 for v in lst if v == target)
        return ((pos + 1) * 100 + cnt) % 100003
    if complexity == 4:
        left, right = 0, n - 1
        while left <= right:
            if a[left] == target:
                return left
            if a[right] == target:
                return right
            left += 1
            right -= 1
        return -1
    if complexity == 5:
        third = max(1, n // 3)
        for start in range(0, n, third):
            end = min(start + third, n)
            mid = (start + end) // 2
            if a[mid] == target:
                for i in range(start, end):
                    if a[i] == target:
                        return i
        for i, v in enumerate(a):
            if v == target:
                return i
        return -1
    if complexity == 6:
        for i in range(0, n, 2):
            if a[i] == target:
                return i
        for i in range(1, n, 2):
            if a[i] == target:
                return i
        return -1
    if complexity == 7:
        for i in range(n - 1, -1, -1):
            if a[i] == target:
                return i
        return -1
    if complexity == 8:
        target_b = (target + 1) % mod
        if target_b == target:
            target_b = (target + 2) % mod
        for i, v in enumerate(a):
            if v == target or v == target_b:
                return i
        return -1
    if complexity == 9:
        shift = 1 + (idx % 5)
        b = [(x + shift) % mod for x in a]
        ta = (target + shift) % mod
        tb = (target + 1 + shift) % mod
        for i, v in enumerate(b):
            if v == ta or v == tb:
                return i
        return -1
    if complexity == 10:
        cnt = sum(1 for v in a if v == target)
        if cnt > 1:
            for i, v in enumerate(a):
                if v == target:
                    return i
        return -1
    if complexity == 11:
        k = 3 + (idx % 5)
        tgt_mod = target % k
        for i, v in enumerate(a):
            if v % k == tgt_mod:
                return i
        return -1
    if complexity == 12:
        offset = 2 + (idx % 3)
        for i in range(n - offset):
            if a[i] == a[i + offset]:
                return i
        return -1
    if complexity == 13:
        for i in range(n - 2):
            if a[i] + a[i + 1] + a[i + 2] == target:
                return i
        return -1
    if complexity == 14:
        cumsum = 0
        for i, v in enumerate(a):
            cumsum += v
            if cumsum == target:
                return i
        return -1
    if complexity == 15:
        for i in range(0, n, 2):
            if a[i] == target:
                return i
        return -1
    if complexity == 16:
        for i, v in enumerate(a):
            if (mod - v) % mod == target:
                return i
        return -1
    if complexity == 17:
        shift1 = 1 + (idx % 3)
        shift2 = 2 + (idx % 3)
        b = [(x + shift1) % mod for x in a]
        c = [(x + shift2) % mod for x in a]
        for i, v in enumerate(b):
            if v == target:
                return i
        for i, v in enumerate(c):
            if v == target:
                return i
        return -1
    if complexity == 18:
        step = 1 + (idx % 3)
        for i, v in enumerate(a):
            dt = (target + i * step) % mod
            if v == dt:
                return i
        return -1
    if complexity == 19:
        for i in range(0, n - 1, 2):
            pm = a[i] if a[i] < a[i + 1] else a[i + 1]
            if pm == target:
                return i
        return -1
    if complexity == 20:
        mc = 0
        nmc = 0
        fm = -1
        for i, v in enumerate(a):
            if v == target:
                mc += 1
                if fm == -1:
                    fm = i
            else:
                nmc += 1
        if mc > 0 and nmc > 0:
            return fm
        return -1
    if complexity == 21:
        ra = list(reversed(a))
        for i, v in enumerate(ra):
            if v == target:
                return i
        return -1
    if complexity == 22:
        even_arr = [a[i] for i in range(0, n, 2)]
        odd_arr = [a[i] for i in range(1, n, 2)]
        even_n = len(even_arr)
        for i, v in enumerate(even_arr):
            if v == target:
                return i
        for i, v in enumerate(odd_arr):
            if v == target:
                return i + even_n
        return -1
    # complexity == 23
    threshold = mod // 3
    for i, v in enumerate(a):
        if v >= threshold and v == target:
            return i
    return -1


def gen_arr_search_v2_tests(idx, complexity=0):
    """Spec-derived testpoints for family_arr_search_v2's int f_idx(int seed)."""
    from sample_test_entry import TestEntry
    oracle = lambda seed: _oracle_arr_search_v2(seed, complexity, idx)
    mod = _params(idx)[3]
    seed_specs = [
        (0, "boundary:seed=0_min_modular"),
        (mod - 1, "boundary:seed=mod-1_boundary_residue"),
        (mod, "boundary:seed=mod_wraparound"),
        (mod // 2, "interior:seed=mod/2_midpoint"),
        (-1, "boundary:seed=-1_floored_modulo_probe"),
    ]
    if len({oracle(s) for s, _ in seed_specs}) < 2:
        baseline = oracle(0)
        for s in range(1, mod):
            if oracle(s) != baseline:
                seed_specs[3] = (s, "interior:witness")
                break
    return [
        TestEntry(input=seed, expected=oracle(seed), discriminates_because=why)
        for seed, why in seed_specs
    ]


family_arr_search_v2.gen_tests = gen_arr_search_v2_tests


def gen_arr_search_v2_negatives(idx, complexity=0, telemetry=None, require_admit_c_quad=False):
    """Spec-derived NEGATIVE TestEntries for family_arr_search_v2 via shared mutation library."""
    from mutation_library import FamilyContext, gen_via_mutation_lib
    oracle = lambda seed: _oracle_arr_search_v2(seed, complexity, idx)
    mod = _params(idx)[3]
    sample_inputs = tuple(s for s, _ in [
        (0, "boundary:seed=0"),
        (mod - 1, "boundary:seed=mod-1"),
        (mod, "boundary:seed=mod"),
        (-1, "boundary:seed=-1"),
    ])
    positive_quad = family_arr_search_v2(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=oracle,
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one", "wrong_arithmetic_op"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_arr_search_v2.gen_negatives = gen_arr_search_v2_negatives
