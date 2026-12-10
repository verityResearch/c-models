"""Strict-C candidate family for the topic:
"C Code Archaeology: Identifying 'Logical Rot' in 20-year-old subsystems".

COMPLEXITY-TIERED into four structurally-distinct skeletons (complexity 0..3,
clamped internally). The unifying domain conceit is a 20-year-old subsystem's
internal "revision ledger": a record per revision carrying a version number and
the year it was last touched. "Logical rot" is a record that VIOLATES the
subsystem's long-documented monotonic invariant -- a revision whose version
fails to strictly advance past the running maximum version seen so far (a stall
or regression the original authors assumed could never happen).

  tier 0 -- baseline scan: build the ledger into a static array, walk it once
            maintaining the running maximum, count the rotted records whose year
            is >= the caller's `cutoff_year`. One pass, one scalar summary.

  tier 1 -- + a pre-processing CLASSIFY pass and a post-processing helper: a
            first pass tags each record's rot-kind (0=ok, 1=stall, 2=regress)
            into a parallel array via a helper, then a second pass counts only
            tagged records in the requested era. Two stages + a classifier
            helper absent at tier 0.

  tier 2 -- a richer record struct + a SECOND computed quantity folded in: each
            record becomes a struct {version, year, severity}; the scan computes
            BOTH the rot count and a bounded "rot-severity score" (each rotted
            record contributes its severity, the running total kept in [0, mod)
            by floored modular reduction), and the result encodes count*mod +
            score so a single scalar carries two facts. A different shape and an
            extra dimension.

  tier 3 -- heap-allocated linked ledger + recursive audit: the ledger is parsed
            into malloc'd `struct RotNode`s, then a RECURSIVE traversal counts
            the rotted records (relative to a forward running maximum threaded
            through the recursion) whose year is >= cutoff. Pointer-linked
            structure, a node builder, recursive accumulator, and explicit free
            walk -- the most elaborate variant.

Every tier is self-complete warning-clean ISO C11 (bare <angle-bracket>
includes only), entry fn f_{idx}(int cutoff_year) returning a scalar long,
discriminates on cutoff_year (>=3 asserts, >=2 distinct expected values from a
Python oracle that EXACTLY mirrors the C), and is F6-overflow-safe: the ledger
is built internally with versions/years/severities bounded by small constants,
the cutoff_year parameter feeds ONLY into comparisons (so any forced edge such
as INT_MAX cannot overflow), every accumulator is bounded by the fixed ledger
length or kept in [0, mod) by floored modular reduction, and tier 3 frees every
node on every path.
"""


def family_topic_15(idx, complexity=0):
    """Return a verified strict-C quadruplet for the logical-rot family.

    Args:
      idx: sample index; parameterizes the entry-fn name and all constants so
        every emitted body is globally unique.
      complexity: 0..3 (clamped); selects one of four structurally-distinct,
        progressively more elaborate code skeletons.
    """
    complexity = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx

    span, mod, versions, years, severities, cutoffs = _ledger(idx)

    ctx = {
        "idx": idx,
        "fn": fn,
        "span": span,
        "mod": mod,
        "versions": versions,
        "years": years,
        "severities": severities,
        "cutoffs": cutoffs,
        "exps": [_oracle_topic_15(cutoff, idx, complexity) for cutoff in cutoffs],
        "topic": "C Code Archaeology: Identifying 'Logical Rot' in 20-year-old subsystems",
    }

    if complexity == 0:
        return _level0(ctx)
    if complexity == 1:
        return _level1(ctx)
    if complexity == 2:
        return _level2(ctx)
    return _level3(ctx)


def _ledger(idx):
    """Return deterministic ledger data and signed-int boundary cutoffs."""
    base = 100 + (idx % 7)
    span = 6 + (idx % 4)
    mod = 17 + (idx % 13)
    versions = []
    value = base
    for i in range(span):
        if i > 0 and (i % 3) == (idx % 3):
            versions.append(versions[-1])
        elif i > 0 and (i % 4) == ((idx + 1) % 4):
            versions.append(max(0, versions[-1] - 1))
        else:
            value += 1 + (i % 2)
            versions.append(value)
    years = [1995 + ((idx * 3 + i * 2) % 15) for i in range(span)]
    severities = [1 + ((idx + i * 5) % (mod - 1)) for i in range(span)]
    ordered_years = sorted(set(years))
    cutoffs = [-2147483648, ordered_years[len(ordered_years) // 2], 2147483647]
    return span, mod, tuple(versions), tuple(years), tuple(severities), tuple(cutoffs)


def _topic_15_kinds(idx):
    """Classify every ledger row as advance, stall, or regression."""
    _span, _mod, versions, _years, _severities, _cutoffs = _ledger(idx)
    running_max = -1
    kinds = []
    for version in versions:
        if version > running_max:
            kinds.append(0)
            running_max = version
        elif version == running_max:
            kinds.append(1)
        else:
            kinds.append(2)
    return tuple(kinds)


def _oracle_topic_15(cutoff, idx, complexity=0):
    """Mirror logical-rot count and optional severity encoding."""
    complexity = max(0, min(int(complexity), 3))
    _span, mod, versions, years, severities, _cutoffs = _ledger(idx)
    running_max = -1
    count = 0
    score = 0
    for version, year, severity in zip(versions, years, severities):
        if version <= running_max:
            if year >= cutoff:
                count += 1
                score = (score + severity) % mod
        else:
            running_max = version
    return count * mod + score if complexity == 2 else count


# --------------------------------------------------------------------------- #
# Shared C emitters / helpers.                                                 #
# --------------------------------------------------------------------------- #
def _rec_inits_2(versions, years):
    """`{ version, year }` initializer rows."""
    return ",\n".join(
        "        { %d, %d }" % (versions[i], years[i]) for i in range(len(versions))
    )


def _rec_inits_3(versions, years, severities):
    """`{ version, year, severity }` initializer rows."""
    return ",\n".join(
        "        { %d, %d, %d }" % (versions[i], years[i], severities[i])
        for i in range(len(versions))
    )


def _pack(ctx, code, reasoning, instruction):
    fn = ctx["fn"]
    cutoffs = ctx["cutoffs"]
    exps = ctx["exps"]
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, c, e) for c, e in zip(cutoffs, exps)
    )
    testbench = (
        "#include <assert.h>\n"
        "long %s(int cutoff_year);\n" % fn +
        "int main(void) {\n%s\n    return 0;\n}\n" % asserts
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": testbench,
        "topic": ctx["topic"],
    }


# --------------------------------------------------------------------------- #
# Tier 0 -- baseline single-pass scan.                                         #
# --------------------------------------------------------------------------- #
def _level0(ctx):
    idx, fn, span = ctx["idx"], ctx["fn"], ctx["span"]
    versions, years = ctx["versions"], ctx["years"]

    code = (
        "#include <stddef.h>\n\n"
        "typedef struct {\n"
        "    int version;\n"
        "    int year;\n"
        "} RevRecord_%d;\n\n" % idx +
        "long %s(int cutoff_year) {\n" % fn +
        "    static const RevRecord_%d ledger[] = {\n" % idx +
        _rec_inits_2(versions, years) + "\n"
        "    };\n"
        "    const size_t n = sizeof(ledger) / sizeof(ledger[0]);\n"
        "    int running_max = -1;\n"
        "    long rot = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (ledger[i].version <= running_max) {\n"
        "            if (ledger[i].year >= cutoff_year) {\n"
        "                rot += 1;\n"
        "            }\n"
        "        } else {\n"
        "            running_max = ledger[i].version;\n"
        "        }\n"
        "    }\n"
        "    return rot;\n"
        "}\n"
    )

    reasoning = (
        "f_%d walks a fixed %d-record revision ledger left to right maintaining the running maximum "
        "version and counting each record that fails to strictly exceed it (logical rot) within the "
        "requested era (year >= cutoff_year). Per ISO C11 6.7.2.1 the RevRecord struct lays out its "
        "members in declaration order so reading each version/year is well defined, and per ISO C11 "
        "6.5.8 the relational comparisons are well defined for all int operands -- the cutoff_year "
        "parameter is used ONLY in a comparison, so even a forced edge such as INT_MAX cannot "
        "overflow. The rot count is bounded by the fixed array length %d, so per SEI CERT INT32-C no "
        "signed overflow can occur and per ARR30-C every index stays in bounds; no products or sums "
        "of record values are formed. Distinct cutoffs yield distinct rot counts so the testbench "
        "discriminates against any constant-return stub." % (idx, span, span)
    )
    instruction = (
        "Implement long %s(int cutoff_year): build a static ledger of %d revision records "
        "(version, year) for a legacy subsystem, scan it once maintaining the running maximum "
        "version, and return the number of 'logically rotted' records -- those whose version fails "
        "to strictly advance past the running maximum -- whose year is at least cutoff_year." %
        (fn, span)
    )
    return _pack(ctx, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 1 -- classify pass (helper) + filtered-count pass.                       #
# --------------------------------------------------------------------------- #
def _level1(ctx):
    idx, fn, span = ctx["idx"], ctx["fn"], ctx["span"]
    versions, years = ctx["versions"], ctx["years"]

    code = (
        "#include <stddef.h>\n\n"
        "typedef struct {\n"
        "    int version;\n"
        "    int year;\n"
        "} RevRecord_%d;\n\n" % idx +
        "/* Tag a record against the running maximum: 0=ok, 1=stall, 2=regression. */\n"
        "static int classify_rot_%d(int prev_max, int ver) {\n" % idx +
        "    if (ver > prev_max) return 0;\n"
        "    if (ver == prev_max) return 1;\n"
        "    return 2;\n"
        "}\n\n"
        "long %s(int cutoff_year) {\n" % fn +
        "    static const RevRecord_%d ledger[] = {\n" % idx +
        _rec_inits_2(versions, years) + "\n"
        "    };\n"
        "    const size_t n = sizeof(ledger) / sizeof(ledger[0]);\n"
        "    int kinds[%d];\n" % span +
        "    /* Stage 1: classify each record's rot-kind against the running maximum. */\n"
        "    int running_max = -1;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        kinds[i] = classify_rot_%d(running_max, ledger[i].version);\n" % idx +
        "        if (ledger[i].version > running_max) {\n"
        "            running_max = ledger[i].version;\n"
        "        }\n"
        "    }\n"
        "    /* Stage 2: count tagged (rotted) records in the requested era. */\n"
        "    long rot = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (kinds[i] != 0 && ledger[i].year >= cutoff_year) {\n"
        "            rot += 1;\n"
        "        }\n"
        "    }\n"
        "    return rot;\n"
        "}\n"
    )

    reasoning = (
        "f_%d runs a two-stage archaeology over a fixed %d-record ledger. Stage 1 calls a classifier "
        "helper that tags each record against the running maximum version as ok/stall/regression and "
        "advances the maximum; stage 2 counts the tagged (rotted) records whose year is >= "
        "cutoff_year. Per ISO C11 6.7.2.1 struct members are read in declaration order and per ISO "
        "C11 6.5.8 the relational comparisons are well defined for all int operands -- cutoff_year is "
        "used ONLY in a comparison so a forced edge such as INT_MAX cannot overflow. The kinds array "
        "is indexed in [0, %d) per SEI CERT ARR30-C and the rot count is bounded by the fixed length "
        "%d so per SEI CERT INT32-C no signed overflow occurs; no products or running sums of record "
        "values are formed. Distinct cutoffs yield distinct counts so the testbench discriminates "
        "against any constant-return stub." % (idx, span, span, span)
    )
    instruction = (
        "Implement long %s(int cutoff_year): scan a static ledger of %d revision records (version, "
        "year). First classify each record against the running maximum version (ok / stall / "
        "regression), then return the number of rotted records (stall or regression) whose year is "
        "at least cutoff_year." % (fn, span)
    )
    return _pack(ctx, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 2 -- richer struct + a second computed quantity folded into one scalar.  #
# --------------------------------------------------------------------------- #
def _level2(ctx):
    idx, fn, span, mod = ctx["idx"], ctx["fn"], ctx["span"], ctx["mod"]
    versions, years, severities = ctx["versions"], ctx["years"], ctx["severities"]

    code = (
        "#include <stddef.h>\n\n"
        "typedef struct {\n"
        "    int version;\n"
        "    int year;\n"
        "    int severity;\n"
        "} RevRecord_%d;\n\n" % idx +
        "long %s(int cutoff_year) {\n" % fn +
        "    static const RevRecord_%d ledger[] = {\n" % idx +
        _rec_inits_3(versions, years, severities) + "\n"
        "    };\n"
        "    const size_t n = sizeof(ledger) / sizeof(ledger[0]);\n"
        "    const int mod = %d;\n" % mod +
        "    int running_max = -1;\n"
        "    long rot = 0;\n"
        "    int score = 0;\n"
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        if (ledger[i].version <= running_max) {\n"
        "            if (ledger[i].year >= cutoff_year) {\n"
        "                rot += 1;\n"
        "                score = (score + ledger[i].severity) % mod;\n"
        "            }\n"
        "        } else {\n"
        "            running_max = ledger[i].version;\n"
        "        }\n"
        "    }\n"
        "    /* Fold both facts into one scalar: count in the high part, score in [0, mod). */\n"
        "    return rot * (long)mod + (long)score;\n"
        "}\n"
    )

    reasoning = (
        "f_%d scans a fixed %d-record ledger whose records additionally carry a per-record severity "
        "in [1, %d). The single pass computes BOTH the rot count and a bounded rot-severity score: "
        "each rotted record in the requested era contributes its severity, kept in [0, %d) by the "
        "reduction score = (score + severity) %% %d after each add, so the running score never leaves "
        "[0, %d) and cannot overflow. The two facts are folded into one scalar as rot*%d + score; "
        "rot is bounded by the fixed length %d and score < %d, so rot*%d + score is at most %d*%d + "
        "%d, far inside long range -- per SEI CERT INT32-C/INT30-C no overflow occurs and the "
        "cutoff_year parameter is used ONLY in a comparison (ISO C11 6.5.8) so a forced edge such as "
        "INT_MAX cannot overflow. Per ISO C11 6.7.2.1 members are read in declaration order and per "
        "ARR30-C indices stay in bounds. Distinct cutoffs yield distinct folded results so the "
        "testbench discriminates against any constant-return stub." %
        (idx, span, mod, mod, mod, mod, mod, span, mod, mod, span, mod, mod)
    )
    instruction = (
        "Implement long %s(int cutoff_year): scan a static ledger of %d revision records (version, "
        "year, severity). In one pass count the rotted records (version not advancing past the "
        "running maximum) whose year is >= cutoff_year AND accumulate their severity modulo %d into "
        "a bounded score, then return count*%d + score." % (fn, span, mod, mod)
    )
    return _pack(ctx, code, reasoning, instruction)


# --------------------------------------------------------------------------- #
# Tier 3 -- heap linked ledger + recursive audit.                               #
# --------------------------------------------------------------------------- #
def _level3(ctx):
    idx, fn, span = ctx["idx"], ctx["fn"], ctx["span"]
    versions, years = ctx["versions"], ctx["years"]

    code = (
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n\n"
        "struct RotNode_%d {\n" % idx +
        "    int version;\n"
        "    int year;\n"
        "    struct RotNode_%d *next;\n" % idx +
        "};\n\n" +
        "/* Allocate a node holding (version, year), linked before old head; NULL on OOM. */\n"
        "static struct RotNode_%d *push_%d(struct RotNode_%d *head, int version, int year) {\n"
        % (idx, idx, idx) +
        "    struct RotNode_%d *node = malloc(sizeof *node);\n" % idx +
        "    if (node == NULL) return NULL;\n"
        "    node->version = version;\n"
        "    node->year = year;\n"
        "    node->next = head;\n"
        "    return node;\n"
        "}\n\n"
        "/* Recursive audit: thread the forward running maximum, counting rotted\n"
        "   records (version <= running max) whose year >= cutoff_year. */\n"
        "static long count_rot_%d(const struct RotNode_%d *head, int running_max, int cutoff_year) {\n"
        % (idx, idx) +
        "    if (head == NULL) return 0;\n"
        "    if (head->version <= running_max) {\n"
        "        long here = (head->year >= cutoff_year) ? 1 : 0;\n"
        "        return here + count_rot_%d(head->next, running_max, cutoff_year);\n" % idx +
        "    }\n"
        "    return count_rot_%d(head->next, head->version, cutoff_year);\n" % idx +
        "}\n\n"
        "long %s(int cutoff_year) {\n" % fn +
        "    static const int versions[] = {\n        %s\n    };\n" %
        ", ".join(str(x) for x in versions) +
        "    static const int years[] = {\n        %s\n    };\n" %
        ", ".join(str(x) for x in years) +
        "    const size_t n = sizeof(versions) / sizeof(versions[0]);\n"
        "    /* Build the linked ledger in original record order (append at tail). */\n"
        "    struct RotNode_%d *head = NULL;\n" % idx +
        "    struct RotNode_%d *tail = NULL;\n" % idx +
        "    for (size_t i = 0; i < n; ++i) {\n"
        "        struct RotNode_%d *node = push_%d(NULL, versions[i], years[i]);\n" % (idx, idx) +
        "        if (node == NULL) {\n"
        "            while (head != NULL) {\n"
        "                struct RotNode_%d *tmp = head->next;\n" % idx +
        "                free(head);\n"
        "                head = tmp;\n"
        "            }\n"
        "            return -1;\n"
        "        }\n"
        "        if (head == NULL) { head = node; tail = node; }\n"
        "        else { tail->next = node; tail = node; }\n"
        "    }\n"
        "    /* Recursive rot count threading the forward running maximum. */\n"
        "    long rot = count_rot_%d(head, -1, cutoff_year);\n" % idx +
        "    while (head != NULL) {\n"
        "        struct RotNode_%d *tmp = head->next;\n" % idx +
        "        free(head);\n"
        "        head = tmp;\n"
        "    }\n"
        "    return rot;\n"
        "}\n"
    )

    reasoning = (
        "f_%d parses a fixed %d-record ledger into malloc'd `struct RotNode`s linked in original "
        "record order, then runs one RECURSIVE audit that threads a forward "
        "running maximum and counts the rotted records (version <= running maximum) whose year >= "
        "cutoff_year. Per ISO C11 6.7.2.1 struct members are accessed in declaration order and per "
        "ISO C11 6.5.8 the relational comparisons are well defined for all int operands -- "
        "cutoff_year is used ONLY in comparisons so a forced edge such as INT_MAX cannot overflow. "
        "The recursion depth and the rot count are bounded by the fixed length %d so per SEI CERT "
        "INT32-C no signed overflow occurs; no products or sums of record values are formed. Every "
        "node is freed before return, including on the OOM path, per SEI CERT MEM31-C so there is no "
        "leak. Distinct cutoffs yield distinct counts so the testbench discriminates against any "
        "constant-return stub." % (idx, span, span)
    )
    instruction = (
        "Implement long %s(int cutoff_year): parse a %d-record revision ledger (version, year) into "
        "a singly-linked list, then recursively count "
        "the rotted records -- those whose version fails to strictly advance past the running maximum "
        "-- whose year is at least cutoff_year, freeing every node before returning." % (fn, span)
    )
    return _pack(ctx, code, reasoning, instruction)


def gen_topic_15_tests(idx, complexity=0):
    """Spec-derived midpoint and signed-int boundary cutoff probes."""
    from sample_test_entry import TestEntry

    _span, _mod, _versions, _years, _severities, cutoffs = _ledger(idx)
    return [
        TestEntry(
            input=cutoff,
            expected=_oracle_topic_15(cutoff, idx, complexity),
            discriminates_because=f"logical-rot-cutoff:{cutoff}",
        )
        for cutoff in cutoffs
    ]


family_topic_15.gen_tests = gen_topic_15_tests


def gen_topic_15_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    """Verified off-by-one negatives for logical-rot outputs."""
    from mutation_library import FamilyContext, gen_via_mutation_lib

    _span, _mod, _versions, _years, _severities, cutoffs = _ledger(idx)
    sample_inputs = tuple(cutoffs)
    positive_quad = family_topic_15(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int cutoff_year)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda cutoff: _oracle_topic_15(cutoff, idx, complexity),
            sample_inputs=sample_inputs,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=sample_inputs,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_15.gen_negatives = gen_topic_15_negatives
