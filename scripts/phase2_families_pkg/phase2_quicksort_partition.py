"""Complexity-tiered quicksort-partition family.

All four levels share the *topic* (partitioning a seed-filled sequence around a
pivot) but are structurally DISTINCT programs (different code skeletons, not just
different constants):

  L0 -- flat int array, ONE Lomuto partition pass around the last element as
        pivot via a static swap + partition helper; return the final pivot index.
  L1 -- build a flat array, run a TRANSFORM pre-pass (saturating offset) over the
        whole array, THEN Lomuto-partition the transformed array (extra processing
        stage + extra helper); return the pivot index.
  L2 -- array of STRUCTs {key, tag}; a struct-aware Lomuto partition swaps whole
        records and the result MIXES the matched pivot record's tag payload (richer
        data structure, payload-derived scalar return).
  L3 -- heap-allocated array, a HOARE two-pointer partition (a genuinely different
        partition skeleton) splits the array, then a second pass COUNTS elements
        strictly below the pivot value; malloc/free + multi-stage pipeline.

Every level: self-complete ISO C11, entry fn ``f_<idx>(int seed)`` returns a
scalar int (L0 returns size_t), discriminates on the seed (>=3 asserts, >=2
distinct expecteds from a Python oracle that exactly mirrors the C), F6-safe (all
values small/bounded, no two-param multiply, no unbounded accumulation), and frees
every malloc.
"""


def phase2_quicksort_partition(idx, complexity=0):
    """Dispatch to one of four structurally distinct partition skeletons."""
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
    """L0: flat int array + one Lomuto partition pass (original skeleton)."""
    n = 6 + (idx % 4)            # 6..9 elements
    mul = 1 + (idx % 9)         # 1..9
    add = idx % 13              # 0..12
    mod = 50 + (idx % 50)       # 50..99

    def ref(seed):
        a = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        pivot = a[n - 1]
        store = 0
        for j in range(n - 1):
            if a[j] < pivot:
                a[store], a[j] = a[j], a[store]
                store += 1
        a[store], a[n - 1] = a[n - 1], a[store]
        return store

    seeds, exps = _pick_seeds(ref)

    code = (
        "#include <stddef.h>\n\n"
        "static void swap_%d(int *a, size_t i, size_t j) {\n" % idx +
        "    int t = a[i];\n"
        "    a[i] = a[j];\n"
        "    a[j] = t;\n"
        "}\n\n"
        "static size_t partition_%d(int *a, size_t k) {\n" % idx +
        "    int pivot = a[k - 1];\n"
        "    size_t store = 0;\n"
        "    for (size_t j = 0; j + 1 < k; ++j) {\n"
        "        if (a[j] < pivot) {\n"
        "            swap_%d(a, store, j);\n" % idx +
        "            ++store;\n"
        "        }\n"
        "    }\n"
        "    swap_%d(a, store, k - 1);\n" % idx +
        "    return store;\n"
        "}\n\n"
        "size_t %s(int seed) {\n" % fn +
        "    int a[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i)\n" % n +
        "        a[i] = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "    return partition_%d(a, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d fills a %d-element array from the seed via a bounded modular map (every "
        "value lies in [0, %d), so per SEI CERT INT32-C no signed overflow can occur), "
        "then performs one Lomuto partition pass around the last element as pivot, "
        "swapping smaller elements forward (ISO C11 6.5.8 relational comparison drives "
        "the branch) and returning the final pivot store index. Distinct seeds yield "
        "distinct pivot indices, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod)
    )

    instruction = (
        "Implement size_t %s(int seed): fill a %d-int array with "
        "((seed%%%d)+i*%d+%d)%%%d, run one Lomuto partition pass around the last "
        "element as pivot, and return the final pivot index."
        % (fn, n, mod, mul, add, mod)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps, "size_t",
                     "quicksort partition (phase2 algorithmic, L0)")


def _level1(idx, fn):
    """L1: build array -> TRANSFORM pre-pass (saturating offset) -> Lomuto partition.

    Structurally distinct from L0: a second helper (`transform_%d`) runs a full pass
    over the array BEFORE partitioning, and the partition runs over the transformed
    values. The offset is applied with a saturating clamp so no value can overflow int.
    """
    n = 7 + (idx % 4)            # 7..10 elements
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 40 + (idx % 40)       # 40..79
    off = 1 + (idx % 6)         # 1..6 transform offset
    cap = 1000                  # saturating cap (well below INT_MAX)

    def transform(v):
        w = v + off
        if w > cap:
            w = cap
        return w

    def ref(seed):
        a = [transform((((seed % mod) + i * mul + add) % mod)) for i in range(n)]
        pivot = a[n - 1]
        store = 0
        for j in range(n - 1):
            if a[j] < pivot:
                a[store], a[j] = a[j], a[store]
                store += 1
        a[store], a[n - 1] = a[n - 1], a[store]
        return store

    seeds, exps = _pick_seeds(ref)

    code = (
        "#include <stddef.h>\n\n"
        "static int transform_%d(int v) {\n" % idx +
        "    int w = v + %d;\n" % off +
        "    if (w > %d) {\n" % cap +
        "        w = %d;\n" % cap +
        "    }\n"
        "    return w;\n"
        "}\n\n"
        "static void swap_%d(int *a, size_t i, size_t j) {\n" % idx +
        "    int t = a[i];\n"
        "    a[i] = a[j];\n"
        "    a[j] = t;\n"
        "}\n\n"
        "static size_t partition_%d(int *a, size_t k) {\n" % idx +
        "    int pivot = a[k - 1];\n"
        "    size_t store = 0;\n"
        "    for (size_t j = 0; j + 1 < k; ++j) {\n"
        "        if (a[j] < pivot) {\n"
        "            swap_%d(a, store, j);\n" % idx +
        "            ++store;\n"
        "        }\n"
        "    }\n"
        "    swap_%d(a, store, k - 1);\n" % idx +
        "    return store;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    int a[%d];\n" % n +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        int v = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "        a[i] = transform_%d(v);\n" % idx +
        "    }\n"
        "    return (int)partition_%d(a, %d);\n" % (idx, n) +
        "}\n"
    )

    reasoning = (
        "f_%d composes TWO stages. Stage 1 fills a %d-element array from the seed via a "
        "bounded modular map (values in [0, %d)) and then applies a saturating transform "
        "w = min(v + %d, %d) to every element in a separate pass; all values stay well below "
        "INT_MAX, so per SEI CERT INT32-C no signed overflow occurs. Stage 2 performs one "
        "Lomuto partition pass around the last (transformed) element as pivot (ISO C11 6.5.8 "
        "relational comparison drives the branch) and returns the final pivot index. Distinct "
        "seeds yield distinct pivot indices, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod, off, cap)
    )

    instruction = (
        "Implement int %s(int seed): fill a %d-int array with ((seed%%%d)+i*%d+%d)%%%d, apply "
        "the saturating transform w = min(v + %d, %d) to every element, then run one Lomuto "
        "partition pass around the last element as pivot and return the final pivot index."
        % (fn, n, mod, mul, add, mod, off, cap)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps, "int",
                     "quicksort partition: transform-then-partition pipeline (phase2 algorithmic, L1)")


def _level2(idx, fn):
    """L2: array of STRUCTs {key, tag}; struct-aware Lomuto partition, payload return.

    Structurally distinct: the data is a struct array (not a flat int array), whole
    records are swapped during partitioning, and on completion the return MIXES the
    pivot's final index with the record's tag payload (a payload-derived scalar, not a
    bare index).
    """
    n = 6 + (idx % 4)            # 6..9 elements
    mul = 1 + (idx % 9)         # 1..9
    add = idx % 13              # 0..12
    mod = 50 + (idx % 50)       # 50..99
    tag0 = 1 + (idx % 9)        # 1..9 starting tag

    def ref(seed):
        keys = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        tags = [tag0 + 2 * i for i in range(n)]
        recs = list(zip(keys, tags))
        pivot = recs[n - 1][0]
        store = 0
        for j in range(n - 1):
            if recs[j][0] < pivot:
                recs[store], recs[j] = recs[j], recs[store]
                store += 1
        recs[store], recs[n - 1] = recs[n - 1], recs[store]
        # payload-derived scalar: pivot index * 100 + the pivot record's tag
        return store * 100 + recs[store][1]

    seeds, exps = _pick_seeds(ref)

    code = (
        "#include <stddef.h>\n\n"
        "struct rec_%d {\n" % idx +
        "    int key;\n"
        "    int tag;\n"
        "};\n\n"
        "static void swap_%d(struct rec_%d *a, size_t i, size_t j) {\n" % (idx, idx) +
        "    struct rec_%d t = a[i];\n" % idx +
        "    a[i] = a[j];\n"
        "    a[j] = t;\n"
        "}\n\n"
        "static size_t partition_%d(struct rec_%d *a, size_t k) {\n" % (idx, idx) +
        "    int pivot = a[k - 1].key;\n"
        "    size_t store = 0;\n"
        "    for (size_t j = 0; j + 1 < k; ++j) {\n"
        "        if (a[j].key < pivot) {\n"
        "            swap_%d(a, store, j);\n" % idx +
        "            ++store;\n"
        "        }\n"
        "    }\n"
        "    swap_%d(a, store, k - 1);\n" % idx +
        "    return store;\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    struct rec_%d items[%d];\n" % (idx, n) +
        "    for (size_t i = 0; i < %d; ++i) {\n" % n +
        "        items[i].key = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "        items[i].tag = %d + 2 * (int)i;\n" % tag0 +
        "    }\n"
        "    size_t store = partition_%d(items, %d);\n" % (idx, n) +
        "    return (int)store * 100 + items[store].tag;\n"
        "}\n"
    )

    reasoning = (
        "f_%d partitions an array of structs {key, tag} where key = ((seed%%%d)+i*%d+%d)%%%d "
        "(bounded in [0, %d)) and tag = %d + 2*i; all values are small and bounded, so per SEI "
        "CERT INT32-C no signed overflow occurs. A struct-aware Lomuto partition swaps whole "
        "records around the last element's key as pivot (ISO C11 6.5.8 relational comparison "
        "drives the branch). On completion it returns a payload-derived scalar store*100 + tag "
        "of the pivot record (store < %d and tag < %d keep the product and sum bounded). Distinct "
        "seeds yield distinct pivot placements and tags, so the testbench discriminates against "
        "any constant-return stub."
        % (idx, mod, mul, add, mod, mod, tag0, n, tag0 + 2 * n)
    )

    instruction = (
        "Implement int %s(int seed): build a struct array of {key = ((seed%%%d)+i*%d+%d)%%%d, "
        "tag = %d + 2*i} for i in 0..%d, run one Lomuto partition pass by key around the last "
        "record as pivot (swapping whole records), and return store*100 + tag of the pivot record."
        % (fn, mod, mul, add, mod, tag0, n - 1)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps, "int",
                     "quicksort partition: struct-record partition with payload (phase2 algorithmic, L2)")


def _level3(idx, fn):
    """L3: heap array -> HOARE two-pointer partition -> COUNT below pivot value.

    Structurally distinct: the working array is malloc'd, partitioning uses the Hoare
    two-pointer scheme (a genuinely different partition skeleton from Lomuto), and a
    SECOND pass counts how many elements are strictly below the pivot value. Every malloc
    is freed before return on every path.
    """
    n = 8 + (idx % 4)            # 8..11 elements
    mul = 1 + (idx % 7)         # 1..7
    add = idx % 11              # 0..10
    mod = 40 + (idx % 40)       # 40..79

    def ref(seed):
        a = [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
        pivot = a[0]            # Hoare scheme: first element as pivot
        i = -1
        j = n
        while True:
            i += 1
            while a[i] < pivot:
                i += 1
            j -= 1
            while a[j] > pivot:
                j -= 1
            if i >= j:
                split = j
                break
            a[i], a[j] = a[j], a[i]
        # second pass: count elements strictly below the pivot VALUE
        below = 0
        for x in a:
            if x < pivot:
                below += 1
        return split * 100 + below

    seeds, exps = _pick_seeds(ref)

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "static void swap_%d(int *a, size_t i, size_t j) {\n" % idx +
        "    int t = a[i];\n"
        "    a[i] = a[j];\n"
        "    a[j] = t;\n"
        "}\n\n"
        "static size_t hoare_%d(int *a, size_t k) {\n" % idx +
        "    int pivot = a[0];\n"
        "    size_t i = 0;\n"
        "    size_t j = k - 1;\n"
        "    for (;;) {\n"
        "        while (a[i] < pivot) {\n"
        "            ++i;\n"
        "        }\n"
        "        while (a[j] > pivot) {\n"
        "            --j;\n"
        "        }\n"
        "        if (i >= j) {\n"
        "            return j;\n"
        "        }\n"
        "        swap_%d(a, i, j);\n" % idx +
        "        ++i;\n"
        "        --j;\n"
        "    }\n"
        "}\n\n"
        "int %s(int seed) {\n" % fn +
        "    size_t n = %d;\n" % n +
        "    int *a = malloc(n * sizeof(int));\n"
        "    if (a == NULL) {\n"
        "        return -1;\n"
        "    }\n"
        "    for (size_t t = 0; t < n; ++t) {\n"
        "        a[t] = (((seed %% %d) + (int)t * %d + %d) %% %d);\n" % (mod, mul, add, mod) +
        "    }\n"
        "    int pivot = a[0];\n"
        "    size_t split = hoare_%d(a, n);\n" % idx +
        "    int below = 0;\n"
        "    for (size_t t = 0; t < n; ++t) {\n"
        "        if (a[t] < pivot) {\n"
        "            ++below;\n"
        "        }\n"
        "    }\n"
        "    free(a);\n"
        "    return (int)split * 100 + below;\n"
        "}\n"
    )

    reasoning = (
        "f_%d is a multi-stage pipeline over a heap array. Stage 1 mallocs n = %d ints and "
        "fills a[t] = ((seed%%%d)+t*%d+%d)%%%d, every value bounded in [0, %d), so per SEI CERT "
        "INT32-C no signed overflow occurs. Stage 2 runs a Hoare two-pointer partition around the "
        "first element as pivot (i scans up while a[i] < pivot, j scans down while a[j] > pivot, "
        "swapping crossed pairs per ISO C11 6.5.8); because the pivot value itself is present the "
        "inner scans cannot run off either end. Stage 3 counts elements strictly below the pivot "
        "value in a second pass and returns split*100 + below (split < %d and below < %d keep both "
        "bounded). The single malloc is freed on every return path (CWE-401 no leak). Distinct "
        "seeds yield distinct splits and counts, so the testbench discriminates against any "
        "constant-return stub."
        % (idx, n, mod, mul, add, mod, mod, n, n)
    )

    instruction = (
        "Implement int %s(int seed): malloc %d ints set to a[t] = ((seed%%%d)+t*%d+%d)%%%d, run a "
        "Hoare two-pointer partition around the first element as pivot to get the split index, then "
        "count elements strictly below the pivot value; return split*100 + count, freeing the array first."
        % (fn, n, mod, mul, add, mod)
    )
    return _assemble(fn, code, reasoning, instruction, seeds, exps, "int",
                     "quicksort partition: malloc + Hoare partition + count pipeline (phase2 algorithmic, L3)")


def _pick_seeds(ref):
    """Pick >=3 seeds yielding >=2 distinct expected values (discriminating testbench).

    Scans a deterministic candidate pool greedily for distinct outputs, widens the search
    if the pool collapses, and pads to >=3 asserts. Returns (seeds, expecteds).
    """
    pool = [3, 17, 42, 8, 99, 5, 23, 61, 7, 31, 88, 13, 2, 50, 71, 19]
    chosen, seen = [], set()
    for s in pool:
        v = ref(s)
        if v not in seen:
            chosen.append(s)
            seen.add(v)
        if len(seen) >= 3 and len(chosen) >= 3:
            break
    # Guarantee at least two distinct expected values: widen if the pool collapsed.
    if len(seen) < 2:
        s = 0
        while len(seen) < 2 and s < 100000:
            v = ref(s)
            if v not in seen:
                chosen.append(s)
                seen.add(v)
            s += 1
    # Ensure at least 3 asserts total (pad with fresh seeds if needed).
    extra = 0
    while len(chosen) < 3 and extra < 100000:
        if extra not in chosen:
            chosen.append(extra)
        extra += 1
    exps = [ref(s) for s in chosen]
    return chosen, exps


def _assemble(fn, code, reasoning, instruction, seeds, exps, ret_type, topic):
    """Build the quadruplet dict + a discriminating testbench (>=3 asserts, >=2 distinct exps)."""
    if ret_type == "size_t":
        asserts = "\n".join(
            "    assert(%s(%d) == (size_t)%d);" % (fn, s, e) for s, e in zip(seeds, exps))
        proto = "#include <stddef.h>\n" "size_t %s(int seed);\n" % fn
    else:
        asserts = "\n".join(
            "    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
        proto = "int %s(int seed);\n" % fn
    testbench = (
        "#include <assert.h>\n" + proto +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": topic,
    }
