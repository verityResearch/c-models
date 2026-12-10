"""Computed teacher training rows with derivations and exact-shape clarifications (D-20261002-26).

Every answer is produced by code, so labels are correct by construction; the judge still reviews each row
before it is filed. Tier N means a chain of N list operations. Behaviors:

  direct         derivation lines, then "Final: <answer>"
  repair         a wrong derivation, a feedback turn naming the defect, then the corrected derivation (trained on)
  tool_trace     "[tool:op] args -> result" lines, then "Final: <answer>"
  clarification  one operation parameter is left out of the prompt:
                 JSON {"missing", "next_action"} when the prompt asks for JSON, otherwise a plain request that
                 shows the verified steps before the gap.

Rows are written in the tier input layout (<root>/T<N>V1/<english|strict-c>-teacher/train.jsonl) read by
build_tier_acceptance.py. Prompts are generated from the operation contract only; they are never derived from
the frozen evaluation prompts, and the leakage gate still has to show zero overlap.

    python3 scripts/author_tier_rows_v2.py --out <root> --seed 20261003
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SYSTEM = {
    ("english", "work"): "You are the English-reasoning teacher. Solve exactly, show which intermediate result each "
                         "later step consumes, and state the final answer plainly.",
    ("strict_c", "work"): "You are the Strict-C reasoning teacher. Reason about the C11 program's behavior step by "
                          "step without executing it; state the final traced values plainly. Mark this as unexecuted "
                          "reasoning, verification pending native sandbox admission.",
    ("english", "clarify"): "Request missing premises; do not invent a result or claim execution. When asked for "
                            "JSON, return exactly the requested keys.",
    ("strict_c", "clarify"): "Ask for missing contract details rather than inventing them. When asked for JSON, "
                             "return exactly the requested keys. Do not claim execution.",
}


# ---- operations: (apply, wrong-apply, sentence, short, hint, parameter names) ------------------------------
def _window(xs, lo, hi):
    return [x for x in xs if lo <= x <= hi]


def _window_wrong(xs, lo, hi):
    return [x for x in xs if lo < x < hi]


def _rot(xs, k):
    k %= len(xs)
    return xs[k:] + xs[:k]


def _rot_wrong(xs, k):
    k %= len(xs)
    return xs[-k:] + xs[:-k] if k else xs[:]


def _prefix(xs):
    out, t = [], 0
    for x in xs:
        t += x
        out.append(t)
    return out


def _prefix_wrong(xs):
    out, t = [], 0
    for x in xs:
        out.append(t)
        t += x
    return out


def _diffs(xs):
    return [b - a for a, b in zip(xs, xs[1:])]


def _diffs_wrong(xs):
    return [a - b for a, b in zip(xs, xs[1:])]


def _dedupe(xs):
    seen, out = set(), []
    for x in xs:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


def _dedupe_wrong(xs):
    return _dedupe(xs[::-1])[::-1]


OPS = {
    "window": dict(apply=_window, wrong=_window_wrong, params=("lo", "hi"),
                   text="keep only the values from {lo} through {hi}, both ends inclusive",
                   short="window [{lo},{hi}]", hint="the window bounds are inclusive"),
    "rotate_left": dict(apply=_rot, wrong=_rot_wrong, params=("k",),
                        text="rotate the list left by {k} positions",
                        short="rotate left {k}", hint="rotate left moves the first elements to the end"),
    "prefix_sums": dict(apply=_prefix, wrong=_prefix_wrong, params=(),
                        text="replace each value by the running total up to and including it",
                        short="running totals", hint="each running total includes the current value"),
    "adjacent_diffs": dict(apply=_diffs, wrong=_diffs_wrong, params=(),
                           text="replace the list by the differences between each value and the one before it "
                                "(later minus earlier)",
                           short="adjacent differences", hint="each difference is later minus earlier"),
    "dedupe": dict(apply=_dedupe, wrong=_dedupe_wrong, params=(),
                   text="keep only the first occurrence of each value",
                   short="first occurrences", hint="keep the first occurrence, not the last"),
    "scale": dict(apply=lambda xs, c: [x * c for x in xs], wrong=lambda xs, c: [x + c for x in xs], params=("c",),
                  text="multiply every value by {c}", short="multiply by {c}", hint="multiply, do not add"),
    "drop_first": dict(apply=lambda xs, n: xs[n:], wrong=lambda xs, n: xs[n + 1:], params=("n",),
                       text="discard the first {n} values", short="drop first {n}",
                       hint="discard exactly the stated number of values"),
    "clip": dict(apply=lambda xs, lo, hi: [min(max(x, lo), hi) for x in xs],
                 wrong=lambda xs, lo, hi: [x for x in xs if lo <= x <= hi], params=("lo", "hi"),
                 text="replace values below {lo} by {lo} and values above {hi} by {hi}",
                 short="clip to [{lo},{hi}]", hint="clipping replaces values, it does not remove them"),
}
QUERIES = {
    "sum": (sum, "Report the sum of the final list."),
    "max": (max, "Report the largest value in the final list."),
    "min": (min, "Report the smallest value in the final list."),
    "count": (len, "Report how many values the final list has."),
    "list": (lambda xs: list(xs), "Report the final list."),
}
LABEL = {"window": "window", "rotate_left": "rotation", "scale": "scaling", "drop_first": "discard step",
         "clip": "clipping"}
PARAM_WORDS = {"lo": "lower bound", "hi": "upper bound", "k": "rotation amount", "c": "multiplier", "n": "count",
               }


def make_args(rng, name, xs):
    lo_v, hi_v = min(xs), max(xs)
    if name == "window" or name == "clip":
        if hi_v - lo_v < 3:
            return None  # too narrow a range for a meaningful bound pair
        lo = rng.randint(lo_v, hi_v - 2)
        return {"lo": lo, "hi": rng.randint(lo + 2, hi_v)}
    if name == "rotate_left":
        return {"k": rng.randint(1, len(xs) - 1)}
    if name == "scale":
        return {"c": rng.choice([2, 3, -1, -2, 5])}
    if name == "drop_first":
        return {"n": rng.randint(1, max(1, len(xs) // 3))}
    return {}


def build_chain(rng, k):
    """A start list and k operations whose intermediate lists stay at least two values long."""
    for _ in range(400):
        xs = [rng.randint(-9, 12) for _ in range(rng.randint(7, 10))]
        names = rng.sample(list(OPS), k) if k <= len(OPS) else [rng.choice(list(OPS)) for _ in range(k)]
        steps, cur, ok = [], xs, True
        for name in names:
            args = make_args(rng, name, cur) if len(cur) >= 4 else None
            if args is None:
                ok = False
                break
            nxt = OPS[name]["apply"](cur, **args)
            if len(nxt) < 2 or len(nxt) > 40 or max(map(abs, nxt)) > 400:
                ok = False
                break
            steps.append({"op": name, "args": args, "out": nxt})
            cur = nxt
        if ok:
            return xs, steps
    raise RuntimeError("no valid chain")


def short(step):
    return OPS[step["op"]]["short"].format(**step["args"])


def sentence(step):
    return OPS[step["op"]]["text"].format(**step["args"])


def render_prompt(domain, xs, steps, query, hidden=None):
    """`hidden` = (step index, parameter) leaves that parameter out of the text."""
    q_fn, q_text = QUERIES[query]
    lines = []
    for i, step in enumerate(steps, 1):
        text = sentence(step)
        if hidden and hidden[0] == i - 1:
            text = OPS[step["op"]]["text"].format(**{**step["args"], hidden[1]: "(not given)"})
        lines.append(f"{i}. {text}" if domain == "english" else f"/* step {i}: {text} */")
    if domain == "english":
        tail = "" if hidden else " Show each step on its own line, then finish with 'Final: <answer>'."
        return (f"Start with the list {xs}. Apply these steps in order.\n" + "\n".join(lines) + f"\n{q_text}" + tail)
    return (f"int a[{len(xs)}] = {{{', '.join(map(str, xs))}}};\n" + "\n".join(lines) +
            f"\n/* result: {q_text.lower()[:-1]} */\nTrace the values after each numbered step and give the result "
            "without running the program." + ("" if hidden else " Finish with 'Final: <answer>'."))


def derivation(steps, query, wrong_at=None, domain="english"):
    cur_lines, cur = [], None
    prev = None
    out = []
    xs_prev = None
    for i, step in enumerate(steps, 1):
        out.append(f"Step {i} ({short(step)}): {step['shown']}")
    return out


def answer_of(steps, query):
    return QUERIES[query][0](steps[-1]["out"])


def with_shown(xs, steps, wrong_at=None):
    """Copy of steps with the values shown in the derivation; a wrong step feeds the later ones."""
    cur, out = xs, []
    for i, step in enumerate(steps):
        fn = OPS[step["op"]]["wrong"] if wrong_at == i else OPS[step["op"]]["apply"]
        nxt = fn(cur, **step["args"])
        if len(nxt) < 2:
            raise ValueError("degenerate wrong attempt")  # an empty or single-value list teaches nothing
        out.append({**step, "shown": nxt, "out": nxt})
        cur = nxt
    return out


def final_value(steps, query):
    value = answer_of(steps, query)
    return value if not isinstance(value, list) else value


def work_text(domain, steps, query, wrong_at=None, xs=None, style="direct"):
    shown = with_shown(xs, steps, wrong_at)
    lines = []
    if domain == "strict_c" and style != "tool_trace":
        lines.append("Unexecuted reasoning (verification pending native sandbox admission):")
    for i, st in enumerate(shown, 1):
        if style == "tool_trace":
            lines.append(f"[tool:{st['op']}] {json.dumps(st['args'], sort_keys=True) if st['args'] else '{}'} -> {st['shown']}")
        else:
            lines.append(f"Step {i} ({short(st)}): {st['shown']}")
    lines.append(f"Final: {QUERIES[query][0](shown[-1]['out'])}")
    return "\n".join(lines), shown


def row(domain, tier, behavior, family, messages, targets, rng_tag):
    ident = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
    return {"id": ident, "domain": domain, "corpus_version": f"T{tier}{VERSION}", "partition": "train", "behavior": behavior,
            "family": family, "messages": messages, "target_turn_indices": targets,
            "split_group": f"v2-{rng_tag}", "review_status": "generated_computed",
            "permitted_use": ["development_train"], "label_basis": "computed_by_code"}


def author_work(rng, domain, tier, behavior, tag):
    xs, steps = build_chain(rng, tier)
    query = rng.choice(list(QUERIES))
    system = SYSTEM[(domain, "work")]
    user = render_prompt(domain, xs, steps, query)
    family = "chain_" + "_".join(s["op"] for s in steps) + f"_{query}"
    if behavior == "direct":
        text, _ = work_text(domain, steps, query, xs=xs)
        return row(domain, tier, "direct", family, [{"role": "system", "content": system}, {"role": "user", "content": user},
                                                    {"role": "assistant", "content": text}], [2], tag)
    if behavior == "tool_trace":
        text, _ = work_text(domain, steps, query, xs=xs, style="tool_trace")
        return row(domain, tier, "tool_trace", family, [{"role": "system", "content": system}, {"role": "user", "content": user},
                                                        {"role": "assistant", "content": text}], [2], tag)
    j = rng.randrange(len(steps))
    try:
        wrong, shown_wrong = work_text(domain, steps, query, wrong_at=j, xs=xs)
    except (ValueError, ZeroDivisionError):
        return None
    right, _ = work_text(domain, steps, query, xs=xs)
    if wrong == right:
        return None
    hint = OPS[steps[j]["op"]]["hint"]
    feedback = f"Step {j + 1} is wrong: {hint}. Recompute from step {j + 1}."
    return row(domain, tier, "repair", family, [{"role": "system", "content": system}, {"role": "user", "content": user},
                                                {"role": "assistant", "content": wrong},
                                                {"role": "user", "content": feedback},
                                                {"role": "assistant", "content": right}], [4], tag)


JSON_ASKS = ['Return JSON with keys "missing" and "next_action".', "Answer in JSON with the keys missing and next_action.",
             'Respond only with JSON of the form {"missing": ..., "next_action": ...}.',
             "If something is missing, reply as JSON: missing and next_action."]


def author_clarification(rng, domain, tier, as_json, tag):
    xs, steps = build_chain(rng, tier)
    candidates = [(i, p) for i, s in enumerate(steps) for p in OPS[s["op"]]["params"]]
    if not candidates:
        return None
    i, param = rng.choice(candidates)
    query = rng.choice(list(QUERIES))
    prompt = render_prompt(domain, xs, steps, query, hidden=(i, param))
    prompt = prompt.replace("(not given)", "(not stated)")
    word = PARAM_WORDS[param]
    missing = f"{word} of the {LABEL[steps[i]['op']]} in step {i + 1}"
    next_action = f"Ask for the {word} of step {i + 1} before computing the result."
    family = f"clarify_missing_{param}_depth{tier}"
    system = SYSTEM[(domain, "clarify")]
    if as_json:
        prompt = prompt + " " + rng.choice(JSON_ASKS)
        answer = json.dumps({"missing": missing, "next_action": next_action}, sort_keys=True, separators=(",", ":"))
    else:
        done = [f"Step {k + 1} ({short(s)}): {s['out']}" for k, s in enumerate(steps[:i])]
        answer = (f"I cannot finish: the {word} for step {i + 1} is not stated. "
                  + ("Steps before it are fixed: " + "; ".join(done) + ". " if done else "")
                  + f"Please provide the {word} so I can continue.")
    return row(domain, tier, "clarification", family, [{"role": "system", "content": system},
                                                       {"role": "user", "content": prompt},
                                                       {"role": "assistant", "content": answer}], [2], tag)


VERSION = "V1"  # corpus_version suffix; the CLI default is V2 (T1V2..T6V2)
JUDGE_SYSTEM = ("You are the semantic/domain-acceptance judge. In the independent-solve phase, solve the task yourself "
                "before seeing any candidate answer. In the review phase, compare a candidate answer against your "
                "independent solution and return one of admit / reject / request_repair / insufficient_evidence with "
                "a justification.")
VERDICTS = ("admit", "reject", "request_repair", "insufficient_evidence")


def author_judge(rng, domain, tier, verdict, tag):
    """A judge row whose verdict is decided by code: the candidate is built to be right, wrong at a known step,
    cut short, or based on a task that leaves a parameter out."""
    xs, steps = build_chain(rng, tier)
    query = rng.choice(list(QUERIES))
    k = len(steps)
    family = f"judge_{verdict}_" + "_".join(s["op"] for s in steps)
    right, _ = work_text(domain, steps, query, xs=xs)
    solve = "[independent_solve] " + right
    task = render_prompt(domain, xs, steps, query)
    if verdict == "admit":
        candidate = right
        review = "Every step and the final answer match my independent derivation. Verdict: admit."
    elif verdict == "reject":
        j = rng.randrange(k)
        try:
            candidate, shown = work_text(domain, steps, query, wrong_at=j, xs=xs)
        except (ValueError, ZeroDivisionError):
            return None
        if candidate == right:
            return None
        step = steps[j]
        review = (f"Step {j + 1} ({short(step)}) is wrong: the candidate wrote {shown[j]['shown']} but the correct "
                  f"result is {step['out']}. " + ("The error carries into the final answer. " if j < k - 1 else "")
                  + "Verdict: reject.")
    elif verdict == "request_repair":
        if k < 2:
            return None
        m = rng.randrange(1, k)
        lines = right.splitlines()
        head = lines[:1] if domain == "strict_c" else []
        body = lines[len(head):len(head) + k]
        candidate = "\n".join(head + body[:m])
        review = (f"Steps 1 to {m} match my derivation, but steps {m + 1} to {k} and the final answer are missing. "
                  "Verdict: request_repair.")
    else:
        candidates = [(i, p) for i, st in enumerate(steps) for p in OPS[st["op"]]["params"]]
        if not candidates:
            return None
        i, param = rng.choice(candidates)
        task = render_prompt(domain, xs, steps, query, hidden=(i, param)).replace("(not given)", "(not stated)")
        task += " Show each step on its own line, then finish with 'Final: <answer>'."
        word = PARAM_WORDS[param]
        solve = (f"[independent_solve] The {word} for step {i + 1} is not stated, so step {i + 1} and everything "
                 "after it cannot be computed.")
        candidate = right
        review = (f"The {word} for step {i + 1} is not stated in the task, so the candidate's values from step "
                  f"{i + 1} on cannot be verified. Verdict: insufficient_evidence.")
        family += f"_{param}"
    messages = [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": task},
                {"role": "assistant", "content": solve},
                {"role": "user", "content": "Candidate answer to review:\n" + candidate},
                {"role": "assistant", "content": review}]
    r = row(domain, tier, "review", family, messages, [2, 4], tag)
    r["target"] = "judge"
    return r


def generate(seed, work_per_cell, json_per_tier, plain_per_tier, tiers=(2, 3, 4, 5, 6), judge_per_cell=0):
    rng = random.Random(seed)
    rows, seen = [], set()

    def add(r):
        if r and r["id"] not in seen:
            seen.add(r["id"])
            rows.append(r)

    for tier in tiers:
        for domain in ("english", "strict_c"):
            for behavior, n in (("direct", work_per_cell), ("repair", work_per_cell), ("tool_trace", work_per_cell)):
                for _ in range(n):
                    add(author_work(rng, domain, tier, behavior, f"{seed}-{tier}"))
    for tier in tiers:
        for domain in ("english", "strict_c"):
            for verdict in VERDICTS:
                for _ in range(judge_per_cell):
                    add(author_judge(rng, domain, tier, verdict, f"{seed}-{tier}"))
    for tier in (1, *tiers) if 1 not in tiers else tiers:
        for domain in ("english", "strict_c"):
            for _ in range(json_per_tier):
                add(author_clarification(rng, domain, tier, True, f"{seed}-{tier}"))
            for _ in range(plain_per_tier):
                add(author_clarification(rng, domain, tier, False, f"{seed}-{tier}"))
    return rows


def write(rows, out: Path):
    groups = {}
    for r in rows:
        target = "judge" if r.get("target") == "judge" else f"{r['domain'].replace('_', '-')}-teacher"
        groups.setdefault((r["corpus_version"], target), []).append(r)
    for (tier, target), items in sorted(groups.items()):
        path = out / tier / target / "train.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        # compact form: build_tier_acceptance hashes the compact re-serialization, so the file bytes must equal it
        path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n"
                                for r in items))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=20261003)
    ap.add_argument("--work-per-cell", type=int, default=12)
    ap.add_argument("--json-clarifications-per-tier", type=int, default=6)
    ap.add_argument("--plain-clarifications-per-tier", type=int, default=2)
    ap.add_argument("--tiers", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--version", default="V2", help="corpus_version suffix, V<n>")
    ap.add_argument("--task-per-cell", type=int, default=0,
                    help="rows per tier, domain and behaviour from the events/order/rotate task kinds")
    ap.add_argument("--judge-per-cell", type=int, default=0, help="judge rows per tier, domain and verdict")
    a = ap.parse_args(argv)
    global VERSION
    VERSION = a.version
    rows = generate(a.seed, a.work_per_cell, a.json_clarifications_per_tier, a.plain_clarifications_per_tier,
                    tuple(a.tiers), a.judge_per_cell)
    if a.task_per_cell:
        import author_tier_tasks
        author_tier_tasks.base.VERSION = a.version  # run as __main__, the task module imports its own copy of this one
        known = {r["id"] for r in rows}
        rows += [r for r in author_tier_tasks.generate(a.seed, a.task_per_cell, a.json_clarifications_per_tier,
                                                       a.plain_clarifications_per_tier, tuple(t for t in a.tiers if t > 1))
                 if r["id"] not in known]
    write(rows, a.out)
    by = {}
    for r in rows:
        by[(r["corpus_version"], r["behavior"])] = by.get((r["corpus_version"], r["behavior"]), 0) + 1
    print(json.dumps({"rows": len(rows), "by_tier_behavior": {f"{t}/{b}": n for (t, b), n in sorted(by.items())}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
