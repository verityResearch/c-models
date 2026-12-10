def phase2_binary_search(idx, complexity=0):
    """Complexity-tiered sorted-array binary-search family.

    All four levels share the *topic* (binary search over a sorted sequence) but are
    structurally DISTINCT programs (different code skeletons, not just constants):

      L0 -- flat int array a[i] = base + i*step, one binary-search helper.
      L1 -- build a flat array, run a TRANSFORM pre-pass (saturating offset), THEN
            binary-search the transformed array (extra processing stage + helper).
      L2 -- array of STRUCTs {key, tag}; a key-compare helper drives the search and the
            result mixes the matched element's tag (richer data structure, payload return).
      L3 -- heap-allocated array, a DEDUP second pass collapses adjacent duplicates, then
            binary-search the deduped prefix (malloc/free + multi-stage pipeline).

    Every level: self-complete ISO C11, entry fn ``f_<idx>(int seed)`` returns a scalar int,
    discriminates on the seed (>=3 asserts, >=2 distinct expecteds from a Python oracle that
    exactly mirrors the C), F6-safe (all values small/bounded, no two-param multiply, no
    unbounded accumulation), and frees every malloc.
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


def _level0(idx, fn):
    """L0: flat sorted int array + a single binary-search helper (original skeleton)."""
    n = 8 + (idx % 5)            # 8..12 elements
    step = 2 + (idx % 4)        # 2..5 (strictly increasing)
    base = 3 + (idx % 7)        # 3..9 (small positive offset)

    def ref(seed):
        a = [base + i * step for i in range(n)]
        span = base + n * step      # one past the last element's value
        target = (seed % span)
        lo, hi = 0, n - 1
        while lo <= hi:
            mid = lo + (hi - lo) // 2
            if a[mid] == target:
                return mid
            if a[mid] < target:
                lo = mid + 1
            else:
                hi = mid - 1
        return -1

    # Seeds == actual element values (target = seed % span returns the value itself for any
    # element value, since elements are < span) so distinct seeds HIT distinct slots; the last
    # seed sits just past the final element -> a guaranteed MISS. Keeps the code skeleton
    # byte-identical to the original (seeds only shape the testbench asserts, not the C).
    seeds = [base, base + step, base + (n // 2) * step,
             base + (n - 1) * step, base + (n - 1) * step + 1]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static int binary_search_%d(const int *a, size_t k, int target) {\n" % idx +
        "    size_t lo = 0;\n"
        "    size_t hi = k;\n"
        "    while (lo < hi) {\n"
        "        size_t mid = lo + (hi - lo) / 2;\n"
        "        if (a[mid] == target) {\n"
        "            return (int)mid;\n"
        "        }\n"
        "        if (a[mid] < target) {\n"
        "            lo = mid + 1;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int a[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        a[i] = %d + (int)i * %d;\n" % (base, step) +
        "    }\n"
        "    int span = %d + %d * %d;\n" % (base, n, step) +
        "    int target = seed %% span;\n"
        "    return binary_search_%d(a, %d, target);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d builds a strictly increasing array a[i] = %d + i*%d (all values bounded "
        "well below INT_MAX, so per SEI CERT INT32-C no signed overflow occurs), derives "
        "a target = seed %% %d from the seed, and runs a half-open binary search whose "
        "midpoint lo + (hi-lo)/2 cannot overflow the size_t index domain (ISO C11 6.5.6 "
        "additive operators on unsigned types). It returns the matching index or -1. "
        "Distinct seeds map to distinct targets and thus distinct return indices, so the "
        "testbench discriminates against any constant-return stub."
        % (idx, base, step, base + n * step)
    )

    instruction = (
        "Implement int %s(int seed): build the sorted array a[i] = %d + i*%d for "
        "i in 0..%d, compute target = seed %% %d, binary-search the array for target, "
        "and return its index or -1 if absent."
        % (fn, base, step, n - 1, base + n * step)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps,
                     "Searching: sorted-array binary search (phase2 algorithmic, L0)")


def _level1(idx, fn):
    """L1: build array -> TRANSFORM pre-pass (saturating offset) -> binary search.

    Structurally distinct from L0: a second helper (`transform_%d`) runs a full pass over
    the array BEFORE the search, and the search runs over the transformed values. The offset
    is applied with a saturating clamp so no value can overflow int (F6-safe).
    """
    n = 9 + (idx % 4)            # 9..12 elements
    step = 2 + (idx % 3)        # 2..4
    base = 1 + (idx % 5)        # 1..5
    off = 1 + (idx % 6)         # 1..6 transform offset

    cap = 1000                  # saturating cap (well below INT_MAX)

    def transform(v):
        w = v + off
        if w > cap:
            w = cap
        return w

    def ref(seed):
        a = [base + i * step for i in range(n)]
        b = [transform(x) for x in a]   # second pass; monotone, stays strictly increasing
        # Index selector: sel in 0..n-1 picks the element at that slot (guaranteed HIT
        # returning sel); sel == n picks a value above every element (guaranteed MISS).
        sel = seed % (n + 1)
        target = b[sel] if sel < n else b[n - 1] + 1
        lo, hi = 0, n
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if b[mid] == target:
                return mid
            if b[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return -1

    seeds = [0, 3, 6, 9, n]      # spread across slots + one guaranteed miss
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "static int transform_%d(int v) {\n" % idx +
        "    int w = v + %d;\n" % off +
        "    if (w > %d) {\n" % cap +
        "        w = %d;\n" % cap +
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "static int search_%d(const int *b, size_t k, int target) {\n" % idx +
        "    size_t lo = 0;\n"
        "    size_t hi = k;\n"
        "    while (lo < hi) {\n"
        "        size_t mid = lo + (hi - lo) / 2;\n"
        "        if (b[mid] == target) {\n"
        "            return (int)mid;\n"
        "        }\n"
        "        if (b[mid] < target) {\n"
        "            lo = mid + 1;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int b[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int v = %d + (int)i * %d;\n" % (base, step) +
        "        b[i] = transform_%d(v);\n" % idx +
        "    }\n"
        "    size_t sel = (size_t)(seed %% %d);\n" % (n + 1) +
        "    int target = (sel < %d) ? b[sel] : b[%d] + 1;\n" % (n, n - 1) +
        "    return search_%d(b, %d, target);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d composes TWO stages. Stage 1 builds a strictly increasing array a[i] = %d + i*%d "
        "(bounded well below INT_MAX, SEI CERT INT32-C: no signed overflow). Stage 2 applies a "
        "monotone saturating transform w = min(v + %d, %d) over the whole array, preserving sort "
        "order, so binary search remains valid. A selector sel = seed %% %d either targets the "
        "element at slot sel (a guaranteed hit) or, when sel == %d, a value above every element (a "
        "guaranteed miss). The half-open binary search midpoint lo + (hi-lo)/2 is computed in the "
        "unsigned size_t index domain (ISO C11 6.5.6) and cannot overflow; it returns the matching "
        "index or -1, so the testbench discriminates against any constant-return stub."
        % (idx, base, step, off, cap, n + 1, n)
    )

    instruction = (
        "Implement int %s(int seed): build a[i] = %d + i*%d for i in 0..%d, apply the saturating "
        "transform w = min(v + %d, %d) to every element, then binary-search the transformed "
        "(still sorted) array; pick target by selector sel = seed %% %d (slot sel for sel < %d, "
        "else a value past the end), and return the matching index or -1."
        % (fn, base, step, n - 1, off, cap, n + 1, n)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps,
                     "Searching: transform-then-binary-search pipeline (phase2 algorithmic, L1)")


def _level2(idx, fn):
    """L2: array of STRUCTs {key, tag}; key-compare helper drives the search.

    Structurally distinct: the data is a struct array (not a flat int array), a dedicated
    comparison helper compares against a struct's key, and on a hit the return mixes the
    matched element's `tag` payload (so the return is payload-derived, not a bare index).
    """
    n = 8 + (idx % 5)            # 8..12 elements
    step = 2 + (idx % 4)        # 2..5
    base = 2 + (idx % 6)        # 2..7
    tag0 = 1 + (idx % 9)        # 1..9 starting tag

    def ref(seed):
        # parallel struct fields: key strictly increasing, tag = tag0 + 2*i (bounded)
        keys = [base + i * step for i in range(n)]
        tags = [tag0 + 2 * i for i in range(n)]
        # selector: sel in 0..n-1 targets keys[sel] (HIT); sel == n targets a value above
        # every key (MISS).
        sel = seed % (n + 1)
        target = keys[sel] if sel < n else keys[n - 1] + 1
        lo, hi = 0, n
        found = -1
        while lo < hi:
            mid = lo + (hi - lo) // 2
            c = (keys[mid] > target) - (keys[mid] < target)  # mirror cmp helper: -1/0/1
            if c == 0:
                found = mid
                break
            if c < 0:
                lo = mid + 1
            else:
                hi = mid
        if found < 0:
            return -1
        # payload-derived scalar: index*100 + tag
        return found * 100 + tags[found]

    seeds = [0, 2, 5, 7, n]      # spread across slots + one guaranteed miss
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n\n"
        "struct kv_%d {\n" % idx +
        "    int key;\n"
        "    int tag;\n"
        "};\n\n"
        "static int cmp_key_%d(const struct kv_%d *e, int target) {\n" % (idx, idx) +
        "    if (e->key > target) {\n"
        "        return 1;\n"
        "    }\n"
        "    if (e->key < target) {\n"
        "        return -1;\n"
        "    }\n"
        "    return 0;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct kv_%d items[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        items[i].key = %d + (int)i * %d;\n" % (base, step) +
        "        items[i].tag = %d + 2 * (int)i;\n" % tag0 +
        "    }\n"
        "    size_t sel = (size_t)(seed %% %d);\n" % (n + 1) +
        "    int target = (sel < %d) ? items[sel].key : items[%d].key + 1;\n" % (n, n - 1) +
        "    size_t lo = 0;\n"
        "    size_t hi = %d;\n" % n +
        "    int found = -1;\n"
        "    while (lo < hi) {\n"
        "        size_t mid = lo + (hi - lo) / 2;\n"
        "        int c = cmp_key_%d(&items[mid], target);\n" % idx +
        "        if (c == 0) {\n"
        "            found = (int)mid;\n"
        "            break;\n"
        "        }\n"
        "        if (c < 0) {\n"
        "            lo = mid + 1;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    if (found < 0) {\n"
        "        return -1;\n"
        "    }\n"
        "    return found * 100 + items[found].tag;\n"
        "}\n"
    )

    reasoning = (
        "f_%d searches an array of structs {key, tag} where key = %d + i*%d (strictly "
        "increasing) and tag = %d + 2*i; all values are small and bounded, so per SEI CERT "
        "INT32-C no signed overflow occurs. A comparison helper cmp_key returns -1/0/1 against "
        "the struct's key, driving a half-open binary search whose midpoint lo + (hi-lo)/2 stays "
        "in the unsigned size_t index domain (ISO C11 6.5.6). A selector sel = seed %% %d targets "
        "the key at slot sel (a hit) or, when sel == %d, a value above every key (a miss). On a hit "
        "it returns a payload-derived scalar index*100 + tag (index < %d and tag < %d keep the "
        "product and sum bounded); on a miss it returns -1. Distinct seeds select distinct elements "
        "and thus distinct returns, so the testbench discriminates against any constant-return stub."
        % (idx, base, step, tag0, n + 1, n, n, tag0 + 2 * n)
    )

    instruction = (
        "Implement int %s(int seed): build a struct array of {key = %d + i*%d, tag = %d + 2*i} "
        "for i in 0..%d, pick a target key by selector sel = seed %% %d (slot sel for sel < %d, "
        "else a value past the end), binary-search by key using a cmp helper, and return "
        "index*100 + tag for the matched element, or -1 if absent."
        % (fn, base, step, tag0, n - 1, n + 1, n)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps,
                     "Searching: struct-array keyed binary search with payload (phase2 algorithmic, L2)")


def _level3(idx, fn):
    """L3: heap array -> DEDUP second pass -> binary-search the deduped prefix.

    Structurally distinct: the working array is malloc'd, a dedup pass collapses adjacent
    duplicates in place (compacting to a prefix of length m <= n), and the binary search runs
    over only the deduped prefix. Every malloc is freed before return on every path.
    """
    n = 10 + (idx % 4)          # 10..13 raw elements
    step = 1 + (idx % 3)        # 1..3
    base = 1 + (idx % 4)        # 1..4
    dgroup = 2 + (idx % 3)      # 2..4: integer-divide keys to create duplicates

    def build_raw():
        # raw[i] = base + (i // dgroup) * step  -> runs of equal values (sorted, non-decreasing)
        return [base + (i // dgroup) * step for i in range(n)]

    def dedup(raw):
        out = []
        for x in raw:
            if not out or out[-1] != x:
                out.append(x)
        return out

    def ref(seed):
        raw = build_raw()
        ded = dedup(raw)
        m = len(ded)
        # selector over the deduped prefix: sel in 0..m-1 hits ded[sel]; sel == m misses.
        sel = seed % (m + 1)
        target = ded[sel] if sel < m else ded[m - 1] + 1
        lo, hi = 0, m
        while lo < hi:
            mid = lo + (hi - lo) // 2
            if ded[mid] == target:
                return mid
            if ded[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        return -1

    # Choose seeds spread across the deduped prefix + one guaranteed miss (m = dedup length).
    _m = len(dedup(build_raw()))
    seeds = [0, 1, _m // 2, _m - 1, _m]
    exps = [ref(s) for s in seeds]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "static size_t dedup_%d(int *a, size_t k) {\n" % idx +
        "    if (k == 0) {\n"
        "        return 0;\n"
        "    }\n"
        "    size_t m = 1;\n"
        "    for (size_t i = 1; i < k; ++i) {\n"
        "        if (a[i] != a[m - 1]) {\n"
        "            a[m] = a[i];\n"
        "            ++m;\n"
        "        }\n"
        "    }\n"
        "    return m;\n"
        "}\n\n"
        "static int search_%d(const int *a, size_t k, int target) {\n" % idx +
        "    size_t lo = 0;\n"
        "    size_t hi = k;\n"
        "    while (lo < hi) {\n"
        "        size_t mid = lo + (hi - lo) / 2;\n"
        "        if (a[mid] == target) {\n"
        "            return (int)mid;\n"
        "        }\n"
        "        if (a[mid] < target) {\n"
        "            lo = mid + 1;\n"
        "        } else {\n"
        "            hi = mid;\n"
        "        }\n"
        "    }\n"
        "    return -1;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *a = malloc(n * sizeof(int));\n"
        "    if (a == NULL) {\n"
        "        return -2;\n"
        "    }\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        a[i] = %d + (int)(i / %d) * %d;\n" % (base, dgroup, step) +
        "    }\n"
        "    size_t m = dedup_%d(a, n);\n" % idx +
        "    size_t sel = (size_t)seed %% (m + 1);\n"
        "    int target = (sel < m) ? a[sel] : a[m - 1] + 1;\n"
        "    int res = search_%d(a, m, target);\n" % idx +
        "    free(a);\n"
        "    return res;\n"
        "}\n"
    )

    reasoning = (
        "f_%d is a three-stage pipeline over a heap array. Stage 1 mallocs n = %d ints and fills "
        "a[i] = %d + (i/%d)*%d, a non-decreasing sequence with runs of equal values (all bounded "
        "well below INT_MAX, SEI CERT INT32-C: no signed overflow). Stage 2 dedups adjacent "
        "duplicates in place, compacting to a sorted (now strictly increasing) prefix of length m. "
        "Stage 3 picks a target by selector sel = seed %% (m+1) -- ded[sel] for sel < m (a hit) or a "
        "value above the prefix when sel == m (a miss) -- and binary-searches the prefix; the "
        "half-open midpoint lo + (hi-lo)/2 stays in the unsigned size_t index domain (ISO C11 6.5.6). "
        "The single malloc is freed on every return path (CWE-401 no leak). Distinct seeds map to "
        "distinct deduped slots and thus distinct returns, so the testbench discriminates against "
        "any constant-return stub."
        % (idx, n, base, dgroup, step)
    )

    instruction = (
        "Implement int %s(int seed): malloc an array of %d ints set to a[i] = %d + (i/%d)*%d "
        "(sorted with duplicate runs), dedup adjacent duplicates in place to a strictly increasing "
        "prefix of length m, then pick a target by selector sel = seed %% (m+1) (ded[sel] for "
        "sel < m, else a value past the end) and binary-search the prefix; return its index or -1, "
        "freeing the array first."
        % (fn, n, base, dgroup, step)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps,
                     "Searching: malloc + dedup + binary search pipeline (phase2 algorithmic, L3)")


def _assemble(fn, code, reasoning, instruction, seeds, exps, topic):
    """Build the quadruplet dict + a discriminating testbench (>=3 asserts, >=2 distinct exps)."""
    asserts = "\n".join(
        "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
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
