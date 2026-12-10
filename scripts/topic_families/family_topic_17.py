"""X-Macros for code generation and maintenance, COMPLEXITY-TIERED into four
structurally distinct skeletons (complexity 0..3, clamped internally).

The unifying idiom across every tier is the X-Macro: one canonical list of
(symbol, value) pairs is declared once via `#define <TBL>(X) X(...) X(...) ...`
and then expanded SEVERAL different ways from that single source of truth. Each
tier expands it more elaborately, so the generated artefacts grow with the
complexity level:

  Level 0 -- the original two-expansion lookup: expand the ONE list once to an
    `enum` of symbolic ids and once to a constant {id,value} table, then scan
    the generated table for the queried id and return a small scalar (value,
    rank, successor-sum, or position depending on idx). One enum + one table +
    a single scan; multi-step but single forward pass.

  Level 1 -- + a generated PREDICATE/aggregate pass (a THIRD expansion): the
    same list is also expanded into a generated accumulator that, in a separate
    helper, folds every entry whose value satisfies a generated predicate, then
    that aggregate is combined with the level-0 lookup. Adds a second helper and
    a filter/transform stage absent at level 0.

  Level 2 -- a richer generated data structure + a SECOND computed quantity: the
    list is expanded into a {id,value,weight} record (a third generated column
    derived per entry) and into a generated "category" enum; f folds a weighted
    quantity over the table AND the level-0 lookup and combines both. More
    generated columns, two folded results, a different control-flow shape.

  Level 3 -- a heap-allocated generated table + two passes: the X-Macro list is
    expanded to size and populate a malloc'd record array, then a first pass
    computes a modular running checksum over the table and a second pass
    re-walks it to combine the checksum with the queried entry. Every malloc is
    freed on every path. The most elaborate variant.

Every level is self-complete warning-clean ISO C11 (only bare <angle-bracket>
system includes, all helpers idx-suffixed), returns a scalar int from
f_{idx}(int q), discriminates on q (>=2 distinct expected values from a Python
oracle that EXACTLY mirrors the C, including floored modulo), and is
F6-overflow-safe (all generated values bounded in a small range < 1000, every
fold reduced modulo a small modulus, no unbounded multiply or accumulation).
"""


def family_topic_17(idx, complexity=0):
    """Return a verified strict-C quadruplet for the X-Macro family.

    Args:
      idx: sample index; parameterizes the entry-fn name, the generated table
        contents, and the per-idx selector so bodies are globally unique.
      complexity: 0..3 (clamped); selects one of four distinct code skeletons,
        each expanding the single X-Macro list progressively more elaborately.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    sel, names, values, ids = _params(idx)  # enum ids are list positions

    # Macro / type / enum identifiers are idx-unique so multiple candidates can
    # co-compile in one TU without macro or tag collisions.
    tbl = "ITEM_TABLE_%d" % idx

    # The X-Macro list: the single source of truth, expanded several ways below.
    table_def = "#define %s(X) \\\n" % tbl
    table_def += " \\\n".join("    X(%s, %d)" % (nm, val)
                              for nm, val in zip(names, values)) + "\n"

    ctx = {
        "idx": idx, "fn": fn, "sel": sel, "ids": ids,
        "tbl": tbl, "table_def": table_def,
        "_ref": lambda q: _oracle_topic_17(q, idx, complexity),
    }

    if complexity == 0:
        return _level0(ctx)
    if complexity == 1:
        return _level1(ctx)
    if complexity == 2:
        return _level2(ctx)
    return _level3(ctx)


# Floored modulo so the C `(((x % m) + m) % m)` and Python agree for any sign.
def _fmod(x, m):
    return ((x % m) + m) % m


_NAMES = ("ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA")


def _params(idx):
    """Return selector and immutable X-Macro rows for one sample index."""
    values = tuple(1 + ((idx * 7 + i * 11 + 3) % 30) for i in range(len(_NAMES)))
    return idx % 4, _NAMES, values, tuple(range(len(_NAMES)))


def _oracle_topic_17(q, idx, complexity=0):
    """Mirror all X-Macro tiers, including selector-specific missing sentinels."""
    complexity = max(0, min(int(complexity), 3))
    sel, _names, values, ids = _params(idx)
    base = _lookup_ref(sel, ids, values, q)
    if q not in ids or complexity == 0:
        return base
    if complexity == 1:
        aggregate = sum(value for value in values if value % 2 == 0)
        return _fmod(base + aggregate, 100)
    if complexity == 2:
        weighted = sum(
            value * (i + 1) for i, value in enumerate(values) if value % 2 == 0
        )
        return _fmod(base + weighted, 1000)
    checksum = sum(value + i for i, value in enumerate(values))
    return _fmod(base + checksum, 1000)


# Selector-specific scalar over the generated table given the queried id `q`.
# Mirrors the C `summary_*` exactly. Returns -1 / 0 sentinels for out-of-range.
def _lookup_ref(sel, ids, vals, q):
    found = None
    for i, the_id in enumerate(ids):
        if the_id == q:
            found = i
    if sel == 0:
        return vals[found] if found is not None else -1
    if sel == 1:
        if found is None:
            return -1
        qv = vals[found]
        return sum(1 for v in vals if v <= qv)
    if sel == 2:
        if found is None:
            return -1
        j = (found + 1) % len(ids)
        return vals[found] + vals[j]
    return (found + 1) if found is not None else 0


# C snippet that, given an int q and an array `tbl` of records with `.id`/`.value`,
# computes the selector scalar. Used by every tier so they share the lookup idiom.
def _lookup_body_c(sel):
    if sel == 0:
        return (
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { return tbl[i].value; }\n"
            "    }\n"
            "    return -1;\n"
        )
    if sel == 1:
        return (
            "    int qv = -1;\n"
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { qv = tbl[i].value; }\n"
            "    }\n"
            "    if (qv < 0) { return -1; }\n"
            "    int cnt = 0;\n"
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if (tbl[i].value <= qv) { cnt++; }\n"
            "    }\n"
            "    return cnt;\n"
        )
    if sel == 2:
        return (
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) {\n"
            "            size_t j = (i + 1) % TBL_N;\n"
            "            return tbl[i].value + tbl[j].value;\n"
            "        }\n"
            "    }\n"
            "    return -1;\n"
        )
    return (
        "    for (size_t i = 0; i < TBL_N; i++) {\n"
        "        if ((int)tbl[i].id == q) { return (int)(i + 1); }\n"
        "    }\n"
        "    return 0;\n"
    )


def _selector_desc(sel):
    if sel == 0:
        return ("the value associated with enum id `q` via the X-Macro-generated "
                "lookup table (-1 if out of range)")
    if sel == 1:
        return ("the number of generated table entries whose value is <= the value "
                "of the queried id `q` (-1 if out of range)")
    if sel == 2:
        return ("the sum of the queried id `q`'s value and the value of the next id "
                "in the generated table, wrapping at the end (-1 if out of range)")
    return ("the 1-based position of the queried id `q` in the generated table "
            "(0 if not present)")


def _testbench_queries(idx, ids):
    """Queries that produce >= 2 distinct expected values across selectors.

    Probe several valid ids plus out-of-range ids so a constant stub cannot
    satisfy all asserts. De-duped, deterministic in idx.
    """
    n = len(ids)
    base = [0, n // 2, n - 1, n + 3, -1, 1 + (idx % (n - 1))]
    seen = set()
    qs = []
    for q in base:
        if q not in seen:
            seen.add(q)
            qs.append(q)
    return qs


def _pack(ctx, body_block, desc, reasoning, extra_top=""):
    """Assemble the quadruplet from a per-tier function body and reasoning.

    body_block is the COMPLETE body of f (the table definition + logic). The
    standard X-Macro enum + record-struct preamble (expansions 1 and the record
    type) is emitted once here so every tier shares the generation idiom; tiers
    add their own extra generated artefacts via extra_top.
    """
    idx, fn, tbl = ctx["idx"], ctx["fn"], ctx["tbl"]
    table_def = ctx["table_def"]
    code = (
        "#include <stddef.h>\n"
        "%s"  # tier-specific extra system includes (e.g. stdlib for malloc)
        "\n"
        "%s\n"  # the X-Macro list (single source of truth)
        "/* Expansion 1: generate symbolic enum ids from the single list. */\n"
        "enum item_id_%d {\n"
        "#define X(name, val) ID_##name,\n"
        "    %s(X)\n"
        "#undef X\n"
        "    ID_COUNT_%d\n"
        "};\n\n"
        "%s"  # extra_top: tier-specific generated artefacts (more expansions)
        "int %s(int q) {\n"
        "%s"
        "}\n"
    ) % (ctx.get("_inc", ""), table_def, idx, tbl, idx, extra_top, fn, body_block)

    qs = _testbench_queries(idx, ctx["ids"])
    exps = [(q, ctx["_ref"](q)) for q in qs]
    asserts = "\n".join("    assert(%s(%d) == %d);" % (fn, q, e) for q, e in exps)
    testbench = (
        "#include <assert.h>\n\n"
        "int %s(int q);\n\n"
        "int main(void) {\n%s\n    return 0;\n}\n" % (fn, asserts)
    )
    instruction = (
        "Implement a C11 function named %s with signature `int %s(int q)`. "
        "Use the X-Macro idiom: declare a single canonical list of (symbol, value) "
        "pairs once with `#define %s(X) X(...) ...`, then expand that ONE list "
        "multiple times to generate the supporting artefacts. %s" % (fn, fn, tbl, desc)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": "Preprocessor & Metaprogramming: X-Macros for code generation and maintenance",
    }


# --------------------------------------------------------------------------- #
# Level 0 -- two-expansion lookup: enum + {id,value} table + one scan.         #
# --------------------------------------------------------------------------- #
def _level0(ctx):
    idx, tbl, sel = ctx["idx"], ctx["tbl"], ctx["sel"]

    body = (
        "    /* Expansion 2: generate the lookup table from the SAME list. */\n"
        "    static const struct { enum item_id_%d id; int value; } tbl[] = {\n"
        "#define X(name, val) { ID_##name, (val) },\n"
        "        %s(X)\n"
        "#undef X\n"
        "    };\n"
        "    enum { TBL_N = sizeof tbl / sizeof tbl[0] };\n"
        "%s"
    ) % (idx, tbl, _lookup_body_c(sel))

    desc = ("Expand it once to an `enum` of ids (0,1,2,... in list order) and once "
            "to a constant {id, value} lookup table, then return %s." % _selector_desc(sel))
    reasoning = (
        "f_%d uses the X-Macro idiom: ISO C11 6.10.3.5 (scope of macro definitions) "
        "guarantees the function-like macro %s expands at every invocation until "
        "`#undef`, so the same list deterministically generates both the enum and the "
        "constant {id,value} table from identical tokens -- removing the drift that "
        "hand-maintained parallel lists suffer. The single scan over the fixed-length "
        "generated table uses a size_t index against `sizeof tbl / sizeof tbl[0]` (ISO "
        "C11 6.5.3.4) avoiding any signed/unsigned mismatch (CERT INT02-C). Every "
        "generated value is a small positive constant in [1,30] and the reductions are "
        "bounded counts/sums over six entries, so per SEI CERT INT32-C no signed "
        "overflow is reachable. Distinct queries yield distinct results so the "
        "testbench discriminates against any constant-return stub." % (idx, tbl)
    )
    return _pack(ctx, body, desc, reasoning)


# --------------------------------------------------------------------------- #
# Level 1 -- + a THIRD expansion: generated predicate/aggregate fold stage.    #
# --------------------------------------------------------------------------- #
def _level1(ctx):
    idx, tbl, sel = ctx["idx"], ctx["tbl"], ctx["sel"]

    # extra_top: a generated helper that folds the kept entries. The macro list
    # is expanded a THIRD time, inside this helper, into a sequence of guarded
    # accumulation statements -- code generation of the fold body itself.
    extra_top = (
        "/* Expansion 3: generate a predicate-guarded fold over the SAME list. */\n"
        "static int kept_aggregate_%d(void) {\n"
        "    int agg = 0;\n"
        "#define X(name, val) if (((val) %% 2) == 0) { agg = (((agg + (val)) %% 100) + 100) %% 100; }\n"
        "    %s(X)\n"
        "#undef X\n"
        "    return agg;\n"
        "}\n\n"
    ) % (idx, tbl)

    body = (
        "    /* Expansion 2: generate the lookup table from the SAME list. */\n"
        "    static const struct { enum item_id_%d id; int value; } tbl[] = {\n"
        "#define X(name, val) { ID_##name, (val) },\n"
        "        %s(X)\n"
        "#undef X\n"
        "    };\n"
        "    enum { TBL_N = sizeof tbl / sizeof tbl[0] };\n"
        "    int base = -2;\n"
        "%s"  # sets `base` via an inlined lookup (returns into base)
        "%s"
        "    int agg = kept_aggregate_%d();\n"
        "    return (((base + agg) %% 100) + 100) %% 100;\n"
    ) % (idx, tbl, _lookup_into_base_c(sel), _missing_guard_c(sel), idx)

    desc = ("Expand it to an `enum`, to a {id, value} lookup table, AND to a "
            "predicate-guarded fold helper (a third expansion that sums every "
            "even-valued entry, reduced mod 100). Return (the level-0 lookup value "
            "+ that fold) mod 100, or the lookup's selector-specific sentinel if "
            "`q` is out of range. The level-0 lookup computes %s." % _selector_desc(sel))
    reasoning = (
        "f_%d expands the single X-Macro list %s THREE ways (ISO C11 6.10.3.5): an "
        "enum, a constant {id,value} table, and a generated predicate-guarded fold "
        "(kept_aggregate) whose accumulation body is itself emitted by the macro. "
        "Stage 1 looks up the queried id's selector scalar over the generated table; "
        "stage 2 folds every even-valued generated entry, each step reduced with the "
        "floored modulo `((x %% 100) + 100) %% 100` so the aggregate stays in [0,100). "
        "The final result is `(base + agg) %% 100`, also floored, so per SEI CERT "
        "INT30-C/INT32-C no signed overflow can occur (every value is in [1,30] and "
        "every running total is held in [0,100)). The matching Python oracle uses the "
        "identical floored modulo so C and Python agree bit-for-bit. Distinct queries "
        "yield distinct results, so the testbench discriminates against any "
        "constant-return stub." % (idx, tbl)
    )
    return _pack(ctx, body, desc, reasoning, extra_top=extra_top)


def _lookup_into_base_c(sel):
    """Lookup body that ASSIGNS the selector scalar into `base` (no early return).

    Used by tiers that need to combine the lookup with another quantity.
    """
    if sel == 0:
        return (
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { base = tbl[i].value; }\n"
            "    }\n"
            "    if (base == -2) { base = -1; }\n"
        )
    if sel == 1:
        return (
            "    int qv = -1;\n"
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { qv = tbl[i].value; }\n"
            "    }\n"
            "    if (qv < 0) { base = -1; }\n"
            "    else {\n"
            "        int cnt = 0;\n"
            "        for (size_t i = 0; i < TBL_N; i++) {\n"
            "            if (tbl[i].value <= qv) { cnt++; }\n"
            "        }\n"
            "        base = cnt;\n"
            "    }\n"
        )
    if sel == 2:
        return (
            "    base = -1;\n"
            "    for (size_t i = 0; i < TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) {\n"
            "            size_t j = (i + 1) % TBL_N;\n"
            "            base = tbl[i].value + tbl[j].value;\n"
            "        }\n"
            "    }\n"
        )
    return (
        "    base = 0;\n"
        "    for (size_t i = 0; i < TBL_N; i++) {\n"
        "        if ((int)tbl[i].id == q) { base = (int)(i + 1); }\n"
        "    }\n"
    )


def _missing_guard_c(sel, cleanup=""):
    """Preserve each selector's missing sentinel before adding tier quantities."""
    condition = "base == 0" if sel == 3 else "base < 0"
    return "    if (%s) { %sreturn base; }\n" % (condition, cleanup)


# --------------------------------------------------------------------------- #
# Level 2 -- richer generated record (+weight column, +category enum) and a    #
#            SECOND computed quantity folded into the result.                  #
# --------------------------------------------------------------------------- #
def _level2(ctx):
    idx, tbl, sel = ctx["idx"], ctx["tbl"], ctx["sel"]

    # extra_top: a generated 3-column record type AND a generated category enum.
    # We need an index counter at expansion time; X-Macro can't count, so the
    # weight is computed at run time from the row's stored index. We expand the
    # list into a {id, value, weight-seed} table where weight = value*(idx_in_tbl+1)
    # is computed in the fold loop using the loop index.
    extra_top = (
        "/* The richer generated record: id + value + a derived weight column. */\n"
        "struct item_rec3_%d { enum item_id_%d id; int value; int weight; };\n\n"
    ) % (idx, idx)

    body = (
        "    /* Expansion 2: generate the 3-column table; weight filled below. */\n"
        "    struct item_rec3_%d tbl[] = {\n"
        "#define X(name, val) { ID_##name, (val), 0 },\n"
        "        %s(X)\n"
        "#undef X\n"
        "    };\n"
        "    enum { TBL_N = sizeof tbl / sizeof tbl[0] };\n"
        "    /* Derive the weight column: weight = value * (position + 1). */\n"
        "    for (size_t i = 0; i < TBL_N; i++) {\n"
        "        tbl[i].weight = tbl[i].value * (int)(i + 1);\n"
        "    }\n"
        "    /* Second quantity: floored-mod sum of weights over even-valued rows. */\n"
        "    int wsum = 0;\n"
        "    for (size_t i = 0; i < TBL_N; i++) {\n"
        "        if ((tbl[i].value %% 2) == 0) {\n"
        "            wsum = (((wsum + tbl[i].weight) %% 1000) + 1000) %% 1000;\n"
        "        }\n"
        "    }\n"
        "    int base = -2;\n"
        "%s"
        "%s"
        "    return (((base + wsum) %% 1000) + 1000) %% 1000;\n"
    ) % (idx, tbl, _lookup_into_base_c(sel), _missing_guard_c(sel))

    desc = ("Expand it to an `enum` and to a RICHER {id, value, weight} record "
            "table (the weight column is derived per row as value*(position+1)). "
            "Compute a second quantity -- the floored-mod-1000 sum of weights over "
            "even-valued rows -- and return (the level-0 lookup + that weighted sum) "
            "mod 1000, or the lookup's selector-specific sentinel if `q` is out "
            "of range. The level-0 lookup computes %s." % _selector_desc(sel))
    reasoning = (
        "f_%d expands the single X-Macro list %s (ISO C11 6.10.3.5) into an enum and "
        "into a richer three-column record {id, value, weight}; the weight column is a "
        "second derived quantity computed as value*(position+1). Each value is in "
        "[1,30] and the position is in [0,5], so the weight multiply is bounded by "
        "30*6 = 180 -- well inside int (per SEI CERT INT30-C/INT32-C no overflow). The "
        "weighted fold sums weights over even-valued rows, every step reduced with the "
        "floored modulo `((x %% 1000) + 1000) %% 1000` so it stays in [0,1000); the "
        "final `(base + wsum) %% 1000` is floored too. The Python oracle uses the same "
        "floored modulo so C and Python agree bit-for-bit. Distinct queries yield "
        "distinct results, so the testbench discriminates against any constant-return "
        "stub." % (idx, tbl)
    )
    return _pack(ctx, body, desc, reasoning, extra_top=extra_top)


# --------------------------------------------------------------------------- #
# Level 3 -- heap-allocated generated table + two passes.                      #
# --------------------------------------------------------------------------- #
def _level3(ctx):
    idx, tbl, sel = ctx["idx"], ctx["tbl"], ctx["sel"]
    ctx["_inc"] = "#include <stdlib.h>\n"

    # extra_top: generated record type for the heap table.
    extra_top = (
        "/* The generated heap record. */\n"
        "struct item_rec_%d { enum item_id_%d id; int value; };\n\n"
    ) % (idx, idx)

    body = (
        "    enum { TBL_N = (int)ID_COUNT_%d };\n"
        "    struct item_rec_%d *tbl = malloc((size_t)TBL_N * sizeof *tbl);\n"
        "    if (tbl == NULL) { return -1; }\n"
        "    /* Expansion 2: populate the heap table from the SAME list. */\n"
        "    size_t wpos = 0;\n"
        "#define X(name, val) tbl[wpos].id = ID_##name; tbl[wpos].value = (val); wpos++;\n"
        "    %s(X)\n"
        "#undef X\n"
        "    /* Pass 1: modular running checksum over the populated table. */\n"
        "    int chk = 0;\n"
        "    for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
        "        chk = (((chk + tbl[i].value + (int)i) %% 1000) + 1000) %% 1000;\n"
        "    }\n"
        "    /* Pass 2: re-walk to look up the queried id's selector scalar. */\n"
        "    int base = -2;\n"
        "%s"
        "%s"
        "    int result = (((base + chk) %% 1000) + 1000) %% 1000;\n"
        "    free(tbl);\n"
        "    return result;\n"
    ) % (idx, idx, tbl, _lookup_into_base_heap_c(sel),
         _missing_guard_c(sel, "free(tbl); "))

    desc = ("Expand it to an `enum` (whose generated ID_COUNT sizes the table) and "
            "use it to populate a malloc'd record array, then make TWO passes: pass 1 "
            "computes a modular running checksum (sum of value+position, mod 1000) over "
            "the heap table, pass 2 re-walks it for the queried id's lookup scalar. "
            "Return (lookup + checksum) mod 1000, or the lookup's selector-specific "
            "sentinel if `q` is out of range, freeing the table on every path. The "
            "level-0 lookup computes "
            "%s." % _selector_desc(sel))
    reasoning = (
        "f_%d expands the single X-Macro list %s (ISO C11 6.10.3.5) into an enum -- whose "
        "generated ID_COUNT sizes a heap record array -- and into a populate-the-array "
        "expansion, then makes two passes over the malloc'd table: pass 1 accumulates a "
        "modular running checksum `((chk + value + i) %% 1000)` (floored), pass 2 re-walks "
        "the table for the queried id's selector scalar. Every generated value is in "
        "[1,30], the position in [0,5], and every running total is held in [0,1000) by the "
        "floored modulo `((x %% 1000) + 1000) %% 1000`, so per SEI CERT INT30-C/INT32-C no "
        "signed overflow is reachable; there is no unbounded multiply or accumulation. The "
        "malloc'd table is freed on every return path including the OOM and out-of-range "
        "paths per SEI CERT MEM31-C (no leak). The Python oracle uses the identical floored "
        "modulo so C and Python agree bit-for-bit. Distinct queries yield distinct results, "
        "so the testbench discriminates against any constant-return stub." % (idx, tbl)
    )
    return _pack(ctx, body, desc, reasoning, extra_top=extra_top)


def _lookup_into_base_heap_c(sel):
    """Lookup-into-base for the heap table (frees nothing; caller owns tbl)."""
    if sel == 0:
        return (
            "    for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { base = tbl[i].value; }\n"
            "    }\n"
            "    if (base == -2) { base = -1; }\n"
        )
    if sel == 1:
        return (
            "    int qv = -1;\n"
            "    for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) { qv = tbl[i].value; }\n"
            "    }\n"
            "    if (qv < 0) { base = -1; }\n"
            "    else {\n"
            "        int cnt = 0;\n"
            "        for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
            "            if (tbl[i].value <= qv) { cnt++; }\n"
            "        }\n"
            "        base = cnt;\n"
            "    }\n"
        )
    if sel == 2:
        return (
            "    base = -1;\n"
            "    for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
            "        if ((int)tbl[i].id == q) {\n"
            "            size_t j = (i + 1) % (size_t)TBL_N;\n"
            "            base = tbl[i].value + tbl[j].value;\n"
            "        }\n"
            "    }\n"
        )
    return (
        "    base = 0;\n"
        "    for (size_t i = 0; i < (size_t)TBL_N; i++) {\n"
        "        if ((int)tbl[i].id == q) { base = (int)(i + 1); }\n"
        "    }\n"
    )


def gen_topic_17_tests(idx, complexity=0):
    """Spec-derived valid and missing-id probes for X-Macro selectors."""
    from sample_test_entry import TestEntry

    _sel, _names, _values, ids = _params(idx)
    return [
        TestEntry(
            input=query,
            expected=_oracle_topic_17(query, idx, complexity),
            discriminates_because=f"x-macro-query:{query}",
        )
        for query in _testbench_queries(idx, ids)
    ]


family_topic_17.gen_tests = gen_topic_17_tests


def gen_topic_17_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for X-Macro outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    _sel, _names, _values, ids = _params(idx)
    sample_inputs = tuple(_testbench_queries(idx, ids))
    positive_quad = family_topic_17(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="int f_%d(int q)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda query: _oracle_topic_17(query, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_17.gen_negatives = gen_topic_17_negatives
