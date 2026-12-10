"""Operation primitives beyond list chains for teacher and judge rows (D-20261002-35).

Three task kinds whose answers are computed by code: a roster window with symmetric difference and supply check
("events"), linear-extension counting of a small precedence graph ("order"), and circular index rotation ("rotate").
Prompts use original wording written from the operation definitions only; the frozen evaluation prompts are neither
read nor copied, and the content leakage gate still applies to every file built from these rows.

Each kind builds a spec {kind, args, hide, hints, prompt(domain, hidden), compute(bug)}. compute returns the
derivation steps (label, tool, args, shown result) and the final text; `bug` corrupts one step, and the corrupted
value feeds the later steps, so repair and judge rows contain a realistic wrong attempt.
"""
from __future__ import annotations

import itertools
import json
import random

import author_tier_rows_v2 as base

NAMES = ["abe", "bex", "cai", "dov", "eve", "fin", "gus", "hex", "ivy", "jon", "kay", "lou", "meg", "ned", "obi", "pia"]
LETTERS = "ABCDEFG"
KINDS = ("events", "order", "rotate")


def _step(label, tool, args, shown):
    return {"label": label, "tool": tool, "args": args, "shown": shown}


# ---- events: window filter on two rosters, symmetric difference, supply check --------------------------------
def build_events(rng, tier):
    size = min(3 + tier, 8)
    names = rng.sample(NAMES, size + 3)
    a_names, b_names = names[:size], names[3:size + 3]
    start = rng.randint(10, 400)
    a = [(n, start + i) for i, n in enumerate(a_names)]
    b = [(n, start + 1 + i) for i, n in enumerate(b_names)]
    lo = start + rng.randint(0, 1)
    hi = lo + rng.randint(size - 2, size)
    need = {n: rng.randint(1, 3) for n in set(a_names) | set(b_names)}
    supply = {n: max(0, need[n] + rng.choice([-1, 0, 0, 1])) for n in need}
    args = {"A": a, "B": b, "lo": lo, "hi": hi, "need": need, "supply": supply}

    def compute(bug=None):
        def inside(t, j):
            return (lo < t < hi) if bug == j else (lo <= t <= hi)
        in_a = [n for n, t in a if inside(t, 0)]
        in_b = [n for n, t in b if inside(t, 1)]
        sd = sorted(set(in_a) | set(in_b)) if bug == 2 else sorted(set(in_a) ^ set(in_b))
        short = {n: need[n] - supply[n] for n in sd if (supply[n] <= need[n] if bug == 3 else supply[n] < need[n])}
        steps = [_step(f"window [{lo},{hi}] on roster A", "window", {"hi": hi, "lo": lo, "roster": "A"}, in_a),
                 _step(f"window [{lo},{hi}] on roster B", "window", {"hi": hi, "lo": lo, "roster": "B"}, in_b),
                 _step("symmetric difference", "symmetric_difference", {}, sd),
                 _step("supply against need", "supply_check", {}, dict(sorted(short.items())) or "no shortfall")]
        final = ("sufficient" if not short else "insufficient") + f"; shortfall={dict(sorted(short.items()))}"
        return steps, final

    def prompt(domain, hidden=None):
        lo_t = "(not stated)" if hidden == "lo" else lo
        hi_t = "(not stated)" if hidden == "hi" else hi
        need_t = ", ".join(f"{n}: {need[n]}" for n in sorted(sd_names(args)))
        sup_t = ", ".join(f"{n}: {supply[n]}" for n in sorted(sd_names(args)))
        if domain == "english":
            return (f"Roster A lists {a}. Roster B lists {b}. Each entry is (name, slot). Keep only entries whose slot "
                    f"is from {lo_t} to {hi_t}, ends included, in both rosters. Take the names that appear in exactly "
                    f"one of the two kept rosters. Each such name needs the amount below and has the stock below; "
                    f"state whether every need is covered and list any shortfall.\nNeeds: {need_t}\nStock: {sup_t}")
        return (f"struct entry {{ const char *name; int slot; }};\nstruct entry A[] = {{{', '.join(f'{{\"{n}\", {t}}}' for n, t in a)}}};\n"
                f"struct entry B[] = {{{', '.join(f'{{\"{n}\", {t}}}' for n, t in b)}}};\n"
                f"/* keep entries with {lo_t} <= slot <= {hi_t} in both arrays */\n/* collect names present in exactly one kept array */\n"
                f"/* need: {need_t} */\n/* stock: {sup_t} */\n/* result: sufficient or insufficient, with any shortfall */\n"
                "Trace each stage without running the program.")

    hints = ["both window ends are inclusive", "both window ends are inclusive",
             "a symmetric difference keeps names in exactly one roster, not in either",
             "a name is short only when stock is strictly below the need"]
    return {"kind": "events", "args": args, "hide": ["lo", "hi"], "hints": hints, "prompt": prompt, "compute": compute,
            "hide_words": {"lo": "lower slot bound", "hi": "upper slot bound"},
            "hide_step": {"lo": 1, "hi": 1}, "hide_label": {"lo": "window", "hi": "window"}}


def sd_names(args):
    """Names that can appear in the symmetric difference of the filtered rosters (needs/stock cover exactly these)."""
    return set(args["need"])


# ---- order: count linear extensions of a small precedence graph ------------------------------------------------
def build_order(rng, tier):
    n = 3 if tier <= 3 else 4
    tasks = LETTERS[:n]
    for _ in range(200):
        all_pairs = [(x, y) for i, x in enumerate(tasks) for y in tasks[i + 1:]]
        edges = sorted(rng.sample(all_pairs, rng.randint(max(2, n - 2), min(len(all_pairs), n))))
        valid = [p for p in itertools.permutations(tasks) if all(p.index(x) < p.index(y) for x, y in edges)]
        if 2 <= len(valid) <= 12:
            break
    else:
        raise RuntimeError("no suitable precedence graph")
    args = {"tasks": tasks, "edges": edges}

    def compute(bug=None):
        used = edges[:-1] if bug == 1 else edges
        orders = [p for p in itertools.permutations(tasks) if all(p.index(x) < p.index(y) for x, y in used)]
        count = len(orders) + 1 if bug == 2 else len(orders)
        steps = [_step("constraints", "constraints", {"tasks": tasks}, [f"{x}<{y}" for x, y in edges]),
                 _step("orders that satisfy every constraint", "enumerate", {}, ["".join(p) for p in orders]),
                 _step("count the orders", "count", {}, count)]
        return steps, str(count)

    def prompt(domain, hidden=None):
        shown = [f"{x} before {y}" for x, y in edges]
        if hidden == "edge":
            shown[-1] = f"{edges[-1][0]} before (not stated)"
        text = ", ".join(shown)
        if domain == "english":
            return (f"{n} jobs named {', '.join(tasks)} must each run once, one after another. Constraints: {text}. "
                    "Count the distinct run orders that respect every constraint.")
        return (f"/* jobs: {', '.join(tasks)}, each scheduled once in a single sequence */\n/* constraints: {text} */\n"
                "/* result: number of distinct schedules that respect every constraint */\n"
                "Trace the schedule enumeration without running the program.")

    hints = ["list every constraint from the statement", "every listed constraint must hold in each order you keep",
             "the count equals the number of orders you listed"]
    return {"kind": "order", "args": args, "hide": ["edge"], "hints": hints, "prompt": prompt, "compute": compute,
            "hide_words": {"edge": "second job of the last constraint"}, "hide_step": {"edge": 0},
            "hide_label": {"edge": "constraints"}}


# ---- rotate: repeated circular index rotation, then read one position ---------------------------------------
def build_rotate(rng, tier):
    n = rng.randint(6, 9)
    xs = [rng.randint(-9, 30) for _ in range(n)]
    rounds = min(max(tier - 1, 1), 4)
    ks = [rng.randint(1, n - 1) for _ in range(rounds)]
    m = rng.randrange(n)
    args = {"xs": xs, "ks": ks, "m": m}

    def compute(bug=None):
        cur, steps = xs, []
        for j, k in enumerate(ks):
            out = [0] * n
            for i, v in enumerate(cur):
                out[(i - k) % n if bug == j else (i + k) % n] = v
            steps.append(_step(f"rotate by {k}, position i goes to (i+{k}) mod {n}", "rotate", {"k": k}, out))
            cur = out
        steps.append(_step(f"read position {m}", "read", {"m": m}, cur[m]))
        return steps, str(cur[m])

    def prompt(domain, hidden=None):
        ks_t = [("(not stated)" if hidden == f"k{j}" else k) for j, k in enumerate(ks)]
        if domain == "english":
            lines = "\n".join(f"{j + 1}. every value moves {k} positions up, so position i goes to (i+{k}) mod {n}"
                              for j, k in enumerate(ks_t))
            return (f"A ring has {n} slots holding {xs}, positions counted from 0. Apply in order:\n{lines}\n"
                    f"Report the value at position {m} after the last step.")
        lines = "\n".join(f"/* step {j + 1}: b[(i+{k})%{n}] = a[i] for every i, then a = b */" for j, k in enumerate(ks_t))
        return (f"int a[{n}] = {{{', '.join(map(str, xs))}}};\n{lines}\n/* result: a[{m}] */\n"
                "Trace the array after each step without running the program.")

    hints = [f"position i goes to (i+k) mod {n}, not (i-k)"] * rounds + ["read the position from the last array"]
    return {"kind": "rotate", "args": args, "hide": [f"k{j}" for j in range(rounds)], "hints": hints, "prompt": prompt,
            "compute": compute, "hide_words": {f"k{j}": "rotation amount" for j in range(rounds)},
            "hide_step": {f"k{j}": j for j in range(rounds)}, "hide_label": {f"k{j}": "rotation" for j in range(rounds)}}


BUILDERS = {"events": build_events, "order": build_order, "rotate": build_rotate}


# ---- behaviours -----------------------------------------------------------------------------------------------
def render(domain, steps, final, style="direct"):
    lines = []
    if domain == "strict_c" and style != "tool_trace":
        lines.append("Unexecuted reasoning (verification pending native sandbox admission):")
    for i, st in enumerate(steps, 1):
        if style == "tool_trace":
            lines.append(f"[tool:{st['tool']}] {json.dumps(st['args'], sort_keys=True) if st['args'] else '{}'} -> {st['shown']}")
        else:
            lines.append(f"Step {i} ({st['label']}): {st['shown']}")
    lines.append(f"Final: {final}")
    return "\n".join(lines)


def author_task_row(rng, domain, tier, behavior, tag):
    spec = BUILDERS[rng.choice(KINDS)](rng, tier)
    system = base.SYSTEM[(domain, "work")]
    prompt = spec["prompt"](domain) + " Show each step on its own line, then finish with 'Final: <answer>'."
    steps, final = spec["compute"]()
    family = f"task_{spec['kind']}_depth{tier}"
    if behavior in ("direct", "tool_trace"):
        text = render(domain, steps, final, behavior)
        return base.row(domain, tier, behavior, family, [{"role": "system", "content": system},
                        {"role": "user", "content": prompt}, {"role": "assistant", "content": text}], [2], tag)
    j = rng.randrange(len(steps) - 1)
    wrong_steps, wrong_final = spec["compute"](bug=j)
    wrong, right = render(domain, wrong_steps, wrong_final), render(domain, steps, final)
    if wrong == right:
        return None
    feedback = f"Step {j + 1} is wrong: {spec['hints'][j]}. Recompute from step {j + 1}."
    return base.row(domain, tier, "repair", family, [{"role": "system", "content": system},
                    {"role": "user", "content": prompt}, {"role": "assistant", "content": wrong},
                    {"role": "user", "content": feedback}, {"role": "assistant", "content": right}], [4], tag)


def author_task_clarification(rng, domain, tier, as_json, tag):
    spec = BUILDERS[rng.choice(KINDS)](rng, tier)
    hidden = rng.choice(spec["hide"])
    prompt = spec["prompt"](domain, hidden=hidden).replace("(not given)", "(not stated)")
    word, step_no, label = spec["hide_words"][hidden], spec["hide_step"][hidden] + 1, spec["hide_label"][hidden]
    system = base.SYSTEM[(domain, "clarify")]
    if as_json:
        prompt += " " + rng.choice(base.JSON_ASKS)
        answer = json.dumps({"missing": f"{word} of the {label} in step {step_no}",
                             "next_action": f"Ask for the {word} of step {step_no} before computing the result."},
                            sort_keys=True, separators=(",", ":"))
    else:
        answer = (f"I cannot finish: the {word} for step {step_no} is not stated. "
                  f"Please provide the {word} so I can continue.")
    return base.row(domain, tier, "clarification", f"task_clarify_{spec['kind']}_depth{tier}",
                    [{"role": "system", "content": system}, {"role": "user", "content": prompt},
                     {"role": "assistant", "content": answer}], [2], tag)


def generate(seed, per_cell, clar_json, clar_plain, tiers=(2, 3, 4, 5, 6)):
    rng = random.Random(seed)
    rows, seen = [], set()

    def add(r):
        if r and r["id"] not in seen:
            seen.add(r["id"])
            rows.append(r)

    for tier in tiers:
        for domain in ("english", "strict_c"):
            for behavior in ("direct", "repair", "tool_trace"):
                for _ in range(per_cell):
                    try:
                        add(author_task_row(rng, domain, tier, behavior, f"{seed}-{tier}"))
                    except RuntimeError:
                        continue
            for _ in range(clar_json):
                add(author_task_clarification(rng, domain, tier, True, f"{seed}-{tier}"))
            for _ in range(clar_plain):
                add(author_task_clarification(rng, domain, tier, False, f"{seed}-{tier}"))
    return rows
