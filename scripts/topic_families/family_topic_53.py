"""Systems & POSIX process-creation family, complexity-tiered.

Every tier uses fork(), execl(), and waitpid() through a shared, fail-closed
helper. Child exit codes are bounded away from the exec-failure sentinel 127;
the parent retries waitpid() on EINTR and accepts only its exact child exiting
normally. Tiers add distinct post-wait structures: one status, a two-status
transform, a three-record weighted fold, then a four-node arena with iterative
mean and recursive selection. Generated programs are POSIX C11 and return long.
"""

from functools import lru_cache


_TOPIC = "Systems & POSIX: Process Creation (fork/exec/wait)"


def _params(idx):
    return 1 + idx % 7, idx % 11, 101 + idx % 19


def _statuses(seed, idx, count):
    mul, add, mod = _params(idx)
    reduced = ((seed % mod) + mod) % mod
    return [1 + (reduced + i * mul + add) % 120 for i in range(count)]


def _oracle_topic_53(seed, idx, complexity=0):
    """Mirror every successful child-status pipeline."""
    tier = max(0, min(int(complexity), 3))
    statuses = _statuses(seed, idx, tier + 1)
    if tier == 0:
        return statuses[0]
    if tier == 1:
        return (statuses[0] * 3 + statuses[1]) % 251
    if tier == 2:
        weighted = sum(value * (i + 1) for i, value in enumerate(statuses))
        return (weighted + max(statuses) * 7) % 997
    mean = sum(statuses) // len(statuses)
    return sum(value for value in statuses if value <= mean)


@lru_cache(maxsize=None)
def _seeds_for_idx(idx):
    """Return exactly eight signed seeds discriminating all process tiers."""
    selected = [-2147483648, 2147483647]
    candidates = (-2147483647, 2147483646, -100, -42, -17, -8, -3, -1,
                  0, 1, 3, 8, 17, 42, 100)
    unresolved = {
        tier for tier in range(4)
        if len({_oracle_topic_53(seed, idx, tier) for seed in selected}) < 2
    }
    while unresolved:
        best = max(
            (seed for seed in candidates if seed not in selected),
            key=lambda seed: sum(
                _oracle_topic_53(seed, idx, tier)
                != _oracle_topic_53(selected[0], idx, tier)
                for tier in unresolved
            ),
        )
        selected.append(best)
        unresolved = {
            tier for tier in unresolved
            if len({_oracle_topic_53(seed, idx, tier) for seed in selected}) < 2
        }
    for seed in candidates:
        if len(selected) == 8:
            return tuple(selected)
        if seed not in selected:
            selected.append(seed)
    raise ValueError("topic 53 cannot find eight signed seeds")


def _preamble(idx):
    return (
        "#define _POSIX_C_SOURCE 200809L\n"
        "#include <errno.h>\n"
        "#include <stddef.h>\n"
        "#include <stdio.h>\n"
        "#include <stdlib.h>\n"
        "#include <sys/types.h>\n"
        "#include <sys/wait.h>\n"
        "#include <unistd.h>\n\n"
        "/* Fork, replace the child image, and reap exactly that child. */\n"
        "static int spawn_exit_%d(int code) {\n" % idx +
        "    char command[32];\n"
        "    int written = snprintf(command, sizeof command, \"exit %d\", code);\n"
        "    if (written < 0 || (size_t)written >= sizeof command) return -1;\n"
        "    pid_t child = fork();\n"
        "    if (child < 0) return -1;\n"
        "    if (child == 0) {\n"
        "        (void)execl(\"/bin/sh\", \"sh\", \"-c\", command, (char *)NULL);\n"
        "        _exit(127);\n"
        "    }\n"
        "    int status = 0;\n"
        "    pid_t waited;\n"
        "    do { waited = waitpid(child, &status, 0); }\n"
        "    while (waited < 0 && errno == EINTR);\n"
        "    if (waited != child || !WIFEXITED(status)) return -1;\n"
        "    int result = WEXITSTATUS(status);\n"
        "    return result == 127 ? -1 : result;\n"
        "}\n\n"
    )


def _status_fill(idx, count, mul, add, mod):
    return (
        "    int s = ((seed %% %d) + %d) %% %d;\n" % (mod, mod, mod) +
        "    int statuses[%d];\n" % count +
        "    for (size_t i = 0; i < %d; ++i) {\n" % count +
        "        int requested = 1 + (s + (int)i * %d + %d) %% 120;\n" % (mul, add) +
        "        statuses[i] = spawn_exit_%d(requested);\n" % idx +
        "        if (statuses[i] < 0) return -1;\n"
        "    }\n"
    )


def family_topic_53(idx, complexity=0):
    """Return one verified fork/exec/wait quadruplet."""
    tier = max(0, min(int(complexity), 3))
    fn = "f_%d" % idx
    mul, add, mod = _params(idx)
    seeds = _seeds_for_idx(idx)
    exps = [_oracle_topic_53(seed, idx, tier) for seed in seeds]
    count = tier + 1
    body = _status_fill(idx, count, mul, add, mod)

    if tier == 0:
        post = "    return (long)statuses[0];\n"
        shape = "returns the exact normal exit status of one replaced child"
    elif tier == 1:
        post = (
            "    long transformed = (long)statuses[0] * 3L + (long)statuses[1];\n"
            "    return transformed % 251L;\n"
        )
        shape = "combines two sequential child statuses through a bounded transform"
    elif tier == 2:
        post = (
            "    struct Rec_%d { int status; int weight; };\n" % idx +
            "    struct Rec_%d records[3];\n" % idx +
            "    long weighted = 0;\n"
            "    int maximum = 0;\n"
            "    for (size_t i = 0; i < 3; ++i) {\n"
            "        records[i].status = statuses[i];\n"
            "        records[i].weight = (int)i + 1;\n"
            "        weighted += (long)records[i].status * records[i].weight;\n"
            "        if (records[i].status > maximum) maximum = records[i].status;\n"
            "    }\n"
            "    return (weighted + (long)maximum * 7L) % 997L;\n"
        )
        shape = "records three statuses and folds weighted and maximum quantities"
    else:
        post = (
            "    struct Node_%d *nodes = malloc(4 * sizeof *nodes);\n" % idx +
            "    if (nodes == NULL) return -1;\n"
            "    struct Node_%d *head = NULL;\n" % idx +
            "    for (size_t i = 0; i < 4; ++i) {\n"
            "        nodes[i].status = statuses[i];\n"
            "        nodes[i].next = head;\n"
            "        head = &nodes[i];\n"
            "    }\n"
            "    int mean = list_mean_%d(head);\n" % idx +
            "    int total = sum_le_%d(head, mean);\n" % idx +
            "    free(nodes);\n"
            "    return (long)total;\n"
        )
        shape = "links four statuses in one arena, then applies iterative and recursive traversals"

    structs = ""
    if tier == 3:
        structs = (
            "struct Node_%d { int status; struct Node_%d *next; };\n\n" % (idx, idx) +
            "static int list_mean_%d(const struct Node_%d *head) {\n" % (idx, idx) +
            "    int total = 0; int count = 0;\n"
            "    for (const struct Node_%d *cur = head; cur != NULL; cur = cur->next) {\n" % idx +
            "        total += cur->status; ++count;\n"
            "    }\n"
            "    return count == 0 ? 0 : total / count;\n"
            "}\n\n"
            "static int sum_le_%d(const struct Node_%d *head, int mean) {\n" % (idx, idx) +
            "    if (head == NULL) return 0;\n"
            "    int rest = sum_le_%d(head->next, mean);\n" % idx +
            "    return head->status <= mean ? head->status + rest : rest;\n"
            "}\n\n"
        )

    code = (
        _preamble(idx) + structs +
        "long %s(int seed) {\n" % fn + body + post + "}\n"
    )
    reasoning = (
        "f_%d maps every signed seed into %d bounded child exit status%s, then %s. "
        "Each child is created by fork(), replaced by execl(), and reaped by an exact-pid "
        "waitpid() loop that retries EINTR. Exit 127 is reserved for exec failure and rejected. "
        "All statuses are in [1, 120], all folds are bounded, and every child is reaped before "
        "another is created; no zombie or arithmetic overflow remains."
        % (idx, count, "es" if count != 1 else "", shape)
    )
    instruction = (
        "Implement long %s(int seed): derive %d bounded status%s, run each through a "
        "fork()/execl()/waitpid() child, reject process or exec failures, then %s."
        % (fn, count, "es" if count != 1 else "", shape)
    )
    return _pack(fn, code, reasoning, instruction, seeds, exps)


def _pack(fn, code, reasoning, instruction, seeds, exps):
    if len(seeds) != 8 or len(set(exps)) < 2:
        raise ValueError("topic 53 oracle seeds do not discriminate")
    asserts = "\n".join(
        "    assert(%s(%d) == %dL);" % (fn, seed, expected)
        for seed, expected in zip(seeds, exps)
    )
    return {
        "instruction": instruction,
        "reasoning": reasoning,
        "code": code,
        "testbench": (
            "#include <assert.h>\n"
            "long %s(int seed);\n" % fn +
            "int main(void) {\n%s\n    return 0;\n}\n" % asserts
        ),
        "topic": _TOPIC,
    }


def gen_topic_53_tests(idx, complexity=0):
    from sample_test_entry import TestEntry

    return [
        TestEntry(
            input=seed,
            expected=_oracle_topic_53(seed, idx, complexity),
            discriminates_because=f"process-status-seed:{seed}",
        )
        for seed in _seeds_for_idx(idx)
    ]


family_topic_53.gen_tests = gen_topic_53_tests


def gen_topic_53_negatives(
    idx, complexity=0, telemetry=None, require_admit_c_quad=False,
):
    from mutation_library import FamilyContext, gen_via_mutation_lib

    seeds = _seeds_for_idx(idx)
    positive_quad = family_topic_53(idx, complexity)
    return gen_via_mutation_lib(
        ctx=FamilyContext(
            signature="long f_%d(int seed)" % idx,
            entry_fn="f_%d" % idx,
            oracle=lambda seed: _oracle_topic_53(seed, idx, complexity),
            sample_inputs=seeds,
            original_code=positive_quad["code"],
            positive_quad=positive_quad,
        ),
        applicable_modes=["off_by_one"],
        test_inputs=seeds,
        telemetry=telemetry,
        require_admit_c_quad=require_admit_c_quad,
    )


family_topic_53.gen_negatives = gen_topic_53_negatives
