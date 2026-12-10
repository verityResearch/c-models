#!/usr/bin/env python3
"""Independent checker for the critical-path regold family (no LLM): re-solve each puzzle from the PROMPT by a separate
bounded enumeration over every admissible duration tuple and confirm the filed label.

Each unknown-duration task ranges over 1..K (stated in the prompt); known durations are fixed. Enumerate every tuple that
satisfies the Facts, schedule by prerequisites (earliest/latest start, project length, zero-slack critical tasks), evaluate the
question over survivors, derive must_be_true / must_be_false / cannot_tell. Mismatch => fail.

    python3 scripts/verifiers/regold_cp_check.py <dir>   exit 1 on any mismatch/parse failure."""
from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path


def parse(prompt: str):
    K = int(re.search(r"whole number of days from \d+ to (\d+)", prompt).group(1))
    tasks = {}  # name -> (dur or None, [prereqs])
    block = re.search(r"Tasks:\n(.*?)\nFacts:", prompt, re.S).group(1)
    for line in block.splitlines():
        line = re.sub(r"^\d+\.\s*", "", line).strip().rstrip(".")
        if not line:
            continue
        name, rest = line.split(":", 1)
        name = name.strip()
        rest = rest.strip()
        dm = re.match(r"(\d+) days", rest)
        dur = int(dm.group(1)) if dm else None  # else "duration unknown"
        pm = re.search(r"after (.+)$", rest)
        pre = [x.strip() for x in re.split(r",| and ", pm.group(1))] if pm else []
        pre = [x for x in pre if x]
        tasks[name] = (dur, pre)
    facts = []
    fb = re.search(r"Facts:\n(.*?)\nQuestion:", prompt, re.S)
    if fb:
        for line in fb.group(1).splitlines():
            line = re.sub(r"^\d+\.\s*", "", line).strip().rstrip(".")
            if line:
                facts.append(parse_fact(line))
    q = re.search(r"certain that (.+?), certain that this is not so", prompt).group(1)
    return K, tasks, facts, q


def parse_fact(s: str):
    m = re.fullmatch(r"(\w+) lasts at most (\d+) days", s)
    if m:
        a, n = m.group(1), int(m.group(2)); return lambda d: d[a] <= n
    m = re.fullmatch(r"(\w+) lasts at least (\d+) days", s)
    if m:
        a, n = m.group(1), int(m.group(2)); return lambda d: d[a] >= n
    m = re.fullmatch(r"(\w+) lasts longer than (\w+)", s)
    if m:
        a, b = m.group(1), m.group(2); return lambda d: d[a] > d[b]
    m = re.fullmatch(r"(\w+) and (\w+) together last exactly (\d+) days", s)
    if m:
        a, b, n = m.group(1), m.group(2), int(m.group(3)); return lambda d: d[a] + d[b] == n
    raise ValueError(f"unparsable fact: {s!r}")


def schedule(tasks, dur):
    """Return (project_length, set of zero-slack task names) for a fixed duration assignment."""
    order = []
    seen = set()

    def visit(t):
        if t in seen:
            return
        seen.add(t)
        for p in tasks[t][1]:
            visit(p)
        order.append(t)

    for t in tasks:
        visit(t)
    ES, EF = {}, {}
    for t in order:
        ES[t] = max((EF[p] for p in tasks[t][1]), default=0)
        EF[t] = ES[t] + dur[t]
    proj = max(EF.values())
    succ = {t: [] for t in tasks}
    for t in tasks:
        for p in tasks[t][1]:
            succ[p].append(t)
    LF, LS = {}, {}
    for t in reversed(order):
        LF[t] = min((LS[s] for s in succ[t]), default=proj)
        LS[t] = LF[t] - dur[t]
    crit = {t for t in tasks if LS[t] - ES[t] == 0}
    return proj, crit


def eval_q(q, proj, crit):
    m = re.fullmatch(r"(\w+) is on a critical path", q)
    if m:
        return m.group(1) in crit
    m = re.fullmatch(r"the whole project takes at most (\d+) days", q)
    if m:
        return proj <= int(m.group(1))
    m = re.fullmatch(r"the whole project takes exactly (\d+) days", q)
    if m:
        return proj == int(m.group(1))
    raise ValueError(f"unparsable question: {q!r}")


def label(prompt: str) -> str:
    K, tasks, facts, q = parse(prompt)
    unknown = [t for t in tasks if tasks[t][0] is None]
    fixed = {t: tasks[t][0] for t in tasks if tasks[t][0] is not None}
    holds = []
    for combo in itertools.product(range(1, K + 1), repeat=len(unknown)):
        dur = dict(fixed)
        dur.update(zip(unknown, combo))
        if not all(f(dur) for f in facts):
            continue
        proj, crit = schedule(tasks, dur)
        holds.append(eval_q(q, proj, crit))
    if not holds:
        return "INCONSISTENT"
    if all(holds):
        return "must_be_true"
    if not any(holds):
        return "must_be_false"
    return "cannot_tell"


def main(argv=None) -> int:
    d = Path((argv or sys.argv[1:])[0])
    bad = n = 0
    for sp in ("train", "eval"):
        f = d / f"{sp}.jsonl"
        if not f.exists():
            continue
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            try:
                got = label(r["prompt"])
            except Exception as e:
                got = f"EXC {e}"
            if got != r["answer"]:
                bad += 1
                if bad <= 5:
                    print(f"MISMATCH {sp} {r['id'][:24]} answer={r['answer']} checker={got}")
    print(f"regold critical-path independent check: {n - bad}/{n} agree, mismatches {bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
