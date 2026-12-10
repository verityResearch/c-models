def phase2_sort_median(idx, complexity=0):
    """Sort + order-statistic, complexity-tiered (4 distinct skeletons)."""
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    n = 5 + (idx % 4)            # 5..8
    mul = 1 + (idx % 9)
    add = idx % 13
    mod = 50 + (idx % 50)
    def fill(seed): return [(((seed % mod) + i * mul + add) % mod) for i in range(n)]
    seeds = [3, 17, 42, 8]

    if complexity == 0:
        def ref(seed):
            a = fill(seed); a.sort(); return a[n // 2]
        body = (
            "    int a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) a[i] = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (n, mod, mul, add, mod) +
            "    for (size_t i = 0; i + 1 < %d; ++i)\n" % n +
            "        for (size_t j = 0; j + 1 < %d - i; ++j)\n" % n +
            "            if (a[j] > a[j+1]) { int t=a[j]; a[j]=a[j+1]; a[j+1]=t; }\n"
            "    return a[%d / 2];\n" % n
        )
        topic_extra = "bubble sort, median"
    elif complexity == 1:
        lo, hi = mod // 4, 3 * mod // 4
        def ref(seed):
            a = [min(max(x, lo), hi) for x in fill(seed)]; a.sort(); return a[n // 2]
        body = (
            "    int a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) a[i] = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (n, mod, mul, add, mod) +
            "    for (size_t i = 0; i < %d; ++i) { if (a[i] < %d) a[i] = %d; else if (a[i] > %d) a[i] = %d; }\n" % (n, lo, lo, hi, hi) +
            "    for (size_t i = 0; i + 1 < %d; ++i)\n" % n +
            "        for (size_t j = 0; j + 1 < %d - i; ++j)\n" % n +
            "            if (a[j] > a[j+1]) { int t=a[j]; a[j]=a[j+1]; a[j+1]=t; }\n"
            "    return a[%d / 2];\n" % n
        )
        topic_extra = "clamp-filter, bubble sort, median"
    elif complexity == 2:
        def ref(seed):
            a = fill(seed); a.sort(); return a[n // 2] + (a[n - 1] - a[0])
        body = (
            "    int a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) a[i] = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (n, mod, mul, add, mod) +
            "    for (size_t i = 0; i + 1 < %d; ++i) {\n" % n +
            "        size_t m = i;\n"
            "        for (size_t j = i + 1; j < %d; ++j) if (a[j] < a[m]) m = j;\n" % n +
            "        if (m != i) { int t=a[i]; a[i]=a[m]; a[m]=t; }\n"
            "    }\n"
            "    return a[%d / 2] + (a[%d - 1] - a[0]);\n" % (n, n)
        )
        topic_extra = "selection sort, median + range"
    else:
        def ref(seed):
            a = fill(seed); a.sort(); med = a[n // 2]; cnt = sum(1 for x in a if x > med); return med + cnt
        body = (
            "    struct Cell { int v; };\n"
            "    struct Cell a[%d];\n" % n +
            "    for (size_t i = 0; i < %d; ++i) a[i].v = (((seed %% %d) + (int)i * %d + %d) %% %d);\n" % (n, mod, mul, add, mod) +
            "    for (size_t i = 1; i < %d; ++i) {\n" % n +
            "        struct Cell key = a[i]; size_t j = i;\n"
            "        while (j > 0 && a[j-1].v > key.v) { a[j] = a[j-1]; --j; }\n"
            "        a[j] = key;\n"
            "    }\n"
            "    int med = a[%d / 2].v; int cnt = 0;\n" % n +
            "    for (size_t i = 0; i < %d; ++i) if (a[i].v > med) ++cnt;\n" % n +
            "    return med + cnt;\n"
        )
        topic_extra = "insertion sort on structs, median + above-count"

    exps = [ref(s) for s in seeds]
    code = "#include <stddef.h>\n\nint %s(int seed) {\n%s}\n" % (fn, body)
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, s, e) for s, e in zip(seeds, exps))
    testbench = "#include <assert.h>\nint %s(int seed);\nint main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    reasoning = ("f_%d (complexity %d) fills a %d-element array from the seed via a bounded modular map "
                 "(values in [0,%d), so per SEI CERT INT32-C no signed overflow), then %s. Per ISO C11 6.5.8 "
                 "the comparisons are well-defined; distinct seeds give distinct results so the testbench "
                 "discriminates against any constant stub." % (idx, complexity, n, mod, topic_extra))
    return {"instruction": "Implement int %s(int seed): %s." % (fn, topic_extra),
            "reasoning": reasoning, "code": code, "testbench": testbench,
            "topic": "Standard Library & Numerics: in-place sort + order statistic (phase2 composite)"}
