"""Independent verifier for computed teacher and judge rows (D-20261002-36).

Reads only a row's prompt text and its target turns. It re-parses the task from the prompt, recomputes every step with
its own operation code (not the generator's), and checks the target turns against the result: derivation lines, the
`Final:` answer, tool traces, the wrong-then-corrected repair shape, the clarification contract and the verdict of a
judge row. A row is accepted only if every check holds; anything it cannot parse is rejected, never guessed.

    python3 scripts/verify_computed_rows.py --inventory inv.json --out accepted.dump [--report report.json]
"""
from __future__ import annotations

import argparse
import ast
import itertools
import json
import re
import sys
from pathlib import Path

QUERY_TEXT = {"Report the sum of the final list.": "sum", "Report the largest value in the final list.": "max",
              "Report the smallest value in the final list.": "min", "Report how many values the final list has.": "count",
              "Report the final list.": "list"}
QUERY_FN = {"sum": sum, "max": max, "min": min, "count": len, "list": lambda xs: list(xs)}
NAMES = {"window": r"keep only the values from (-?\d+) through (-?\d+), both ends inclusive",
         "rotate_left": r"rotate the list left by (\d+) positions",
         "prefix_sums": r"replace each value by the running total up to and including it",
         "adjacent_diffs": r"replace the list by the differences between each value and the one before it \(later minus earlier\)",
         "dedupe": r"keep only the first occurrence of each value",
         "scale": r"multiply every value by (-?\d+)",
         "drop_first": r"discard the first (\d+) values",
         "clip": r"replace values below (-?\d+) by -?\d+ and values above (-?\d+) by -?\d+"}
SHORT = {"window": "window [{0},{1}]", "rotate_left": "rotate left {0}", "prefix_sums": "running totals",
         "adjacent_diffs": "adjacent differences", "dedupe": "first occurrences", "scale": "multiply by {0}",
         "drop_first": "drop first {0}", "clip": "clip to [{0},{1}]"}
TOOL_ARGS = {"window": ("lo", "hi"), "rotate_left": ("k",), "scale": ("c",), "drop_first": ("n",), "clip": ("lo", "hi")}


class Reject(Exception):
    pass


def need(cond, why):
    if not cond:
        raise Reject(why)


# ---- independent operation code ------------------------------------------------------------------------------
def op_apply(name, args, xs):
    if name == "window":
        return [x for x in xs if args[0] <= x <= args[1]]
    if name == "rotate_left":
        k = args[0] % len(xs)
        return xs[k:] + xs[:k]
    if name == "prefix_sums":
        out, t = [], 0
        for x in xs:
            t += x
            out.append(t)
        return out
    if name == "adjacent_diffs":
        return [xs[i] - xs[i - 1] for i in range(1, len(xs))]
    if name == "dedupe":
        seen, out = set(), []
        for x in xs:
            if x not in seen:
                seen.add(x)
                out.append(x)
        return out
    if name == "scale":
        return [x * args[0] for x in xs]
    if name == "drop_first":
        return xs[args[0]:]
    if name == "clip":
        return [args[0] if x < args[0] else args[1] if x > args[1] else x for x in xs]
    raise Reject(f"unknown operation {name}")


def parse_op(text):
    for name, pattern in NAMES.items():
        m = re.fullmatch(pattern, text.strip())
        if m:
            return name, [int(g) for g in m.groups()]
    raise Reject(f"unrecognised step text: {text[:60]}")


# ---- parsing the task from the prompt --------------------------------------------------------------------------
def parse_chain(domain, user):
    if domain == "english":
        m = re.match(r"Start with the list (\[[^\]]*\])\. Apply these steps in order\.\n(.*)\n(Report[^\n]*?\.)( Show each|$)", user, re.S)
        need(m, "chain prompt shape")
        xs, steps, q = ast.literal_eval(m.group(1)), [re.sub(r"^\d+\. ", "", s) for s in m.group(2).split("\n")], m.group(3)
    else:
        m = re.match(r"int a\[(\d+)\] = \{([^}]*)\};\n(.*)\n/\* result: ([^*]*) \*/\n", user, re.S)
        need(m, "chain prompt shape")
        xs = [int(v) for v in m.group(2).split(",")]
        need(len(xs) == int(m.group(1)), "array length")
        steps = [re.fullmatch(r"/\* step \d+: (.*) \*/", s).group(1) for s in m.group(3).split("\n")]
        q = next((k for k in QUERY_TEXT if k.lower()[:-1] == m.group(4)), None)
        need(q, "query text")
    need(q in QUERY_TEXT, "query text")
    return {"kind": "chain", "xs": xs, "ops": [parse_op(s) for s in steps], "query": QUERY_TEXT[q]}


def solve_chain(t):
    cur, shown = t["xs"], []
    for name, args in t["ops"]:
        cur = op_apply(name, args, cur)
        shown.append(cur)
    return shown, str(QUERY_FN[t["query"]](cur))


def parse_events(domain, user):
    if domain == "english":
        m = re.match(r"Roster A lists (\[.*?\])\. Roster B lists (\[.*?\])\. Each entry is \(name, slot\)\. Keep only entries "
                     r"whose slot is from (-?\d+) to (-?\d+), ends included.*?\nNeeds: ([^\n]*)\nStock: ([^\n]*)", user, re.S)
        need(m, "events prompt shape")
        a, b = ast.literal_eval(m.group(1)), ast.literal_eval(m.group(2))
        lo, hi, needs, stock = int(m.group(3)), int(m.group(4)), m.group(5), m.group(6)
    else:
        m = re.match(r"struct entry \{ const char \*name; int slot; \};\nstruct entry A\[\] = \{(.*?)\};\nstruct entry B\[\] = \{(.*?)\};\n"
                     r"/\* keep entries with (-?\d+) <= slot <= (-?\d+) in both arrays \*/.*?/\* need: ([^*]*) \*/\n/\* stock: ([^*]*) \*/", user, re.S)
        need(m, "events prompt shape")
        pair = r'\{"([a-z]+)", (-?\d+)\}'
        a = [(n, int(s)) for n, s in re.findall(pair, m.group(1))]
        b = [(n, int(s)) for n, s in re.findall(pair, m.group(2))]
        lo, hi, needs, stock = int(m.group(3)), int(m.group(4)), m.group(5).strip(), m.group(6).strip()
    table = lambda s: {k.strip(): int(v) for k, v in (p.split(":") for p in s.split(","))}
    return {"kind": "events", "A": a, "B": b, "lo": lo, "hi": hi, "need": table(needs), "supply": table(stock)}


def solve_events(t):
    ia = [n for n, s in t["A"] if t["lo"] <= s <= t["hi"]]
    ib = [n for n, s in t["B"] if t["lo"] <= s <= t["hi"]]
    sd = sorted(set(ia).symmetric_difference(ib))
    short = {n: t["need"][n] - t["supply"][n] for n in sd if t["supply"][n] < t["need"][n]}
    shown = [ia, ib, sd, dict(sorted(short.items())) or "no shortfall"]
    return shown, ("sufficient" if not short else "insufficient") + f"; shortfall={dict(sorted(short.items()))}"


def parse_order(domain, user):
    if domain == "english":
        m = re.match(r"(\d+) jobs named ([A-G, ]+) must each run once, one after another\. Constraints: ([^.]*)\. Count", user)
    else:
        m = re.match(r"/\* jobs: ([A-G, ]+), each scheduled once in a single sequence \*/\n/\* constraints: ([^*]*) \*/", user)
    need(m, "order prompt shape")
    names, text = (m.group(2), m.group(3)) if domain == "english" else (m.group(1), m.group(2))
    tasks = [x.strip() for x in names.split(",")]
    edges = [tuple(re.fullmatch(r"([A-G]) before ([A-G])", c.strip()).groups()) for c in text.split(",")]
    return {"kind": "order", "tasks": tasks, "edges": edges}


def solve_order(t):
    orders = ["".join(p) for p in itertools.permutations(t["tasks"])
              if all("".join(p).index(x) < "".join(p).index(y) for x, y in t["edges"])]
    return [[f"{x}<{y}" for x, y in t["edges"]], orders, len(orders)], str(len(orders))


def parse_rotate(domain, user):
    if domain == "english":
        m = re.match(r"A ring has (\d+) slots holding (\[[^\]]*\]), positions counted from 0\. Apply in order:\n(.*)\nReport the value at position (\d+) after", user, re.S)
        need(m, "rotate prompt shape")
        n, xs, ks, pos = int(m.group(1)), ast.literal_eval(m.group(2)), [int(k) for k in re.findall(r"moves (\d+) positions up", m.group(3))], int(m.group(4))
    else:
        m = re.match(r"int a\[(\d+)\] = \{([^}]*)\};\n(.*)\n/\* result: a\[(\d+)\] \*/", user, re.S)
        need(m, "rotate prompt shape")
        n, xs, pos = int(m.group(1)), [int(v) for v in m.group(2).split(",")], int(m.group(4))
        ks = [int(k) for k in re.findall(r"b\[\(i\+(\d+)\)%\d+\] = a\[i\]", m.group(3))]
    need(ks and len(xs) == n, "rotate shape")
    return {"kind": "rotate", "xs": xs, "ks": ks, "m": pos}


def solve_rotate(t):
    cur, shown, n = t["xs"], [], len(t["xs"])
    for k in t["ks"]:
        out = [0] * n
        for i, v in enumerate(cur):
            out[(i + k) % n] = v
        shown.append(out)
        cur = out
    shown.append(cur[t["m"]])
    return shown, str(cur[t["m"]])


SUFFIX = " Show each step on its own line, then finish with 'Final: <answer>'."


def parse_task(domain, user):
    if "(not stated)" in user:
        raise Reject("task has an omitted parameter")
    user = user.removesuffix(SUFFIX)
    for parser in (parse_chain, parse_events, parse_order, parse_rotate):
        try:
            return parser(domain, user)
        except (Reject, AttributeError, ValueError, SyntaxError):
            continue
    raise Reject("prompt matches no known task shape")


def solve(t):
    return {"chain": solve_chain, "events": solve_events, "order": solve_order, "rotate": solve_rotate}[t["kind"]](t)


# ---- checking target turns -------------------------------------------------------------------------------------
LINE = re.compile(r"Step (\d+) \((.*)\): (.*)")
TOOL = re.compile(r"\[tool:([a-z_]+)\] (\{.*?\}) -> (.*)")


def step_values(text, style):
    out, final = [], None
    for line in text.splitlines():
        if line.startswith("Final:"):
            final = line[len("Final:"):].strip()
        elif style == "tool_trace":
            m = TOOL.fullmatch(line)
            need(m, "tool trace line shape")
            out.append(m.group(3))
        elif LINE.fullmatch(line):
            out.append(LINE.fullmatch(line).group(3))
        else:
            need(line.startswith("Unexecuted reasoning"), f"unexpected line: {line[:50]}")
    need(final is not None, "no Final: line")
    return out, final


def check_work(domain, task, text, style="direct"):
    shown, final = solve(task)
    values, got = step_values(text, style)
    need(got == final, f"Final {got!r} != recomputed {final!r}")
    need([str(v) for v in values] == [str(v) for v in shown], "derivation values differ from the recomputation")
    if style == "tool_trace":
        need(text.count("[tool:") == len(shown), "tool trace length")
    return True


def check_clarification(domain, user, answer):
    need("(not stated)" in user, "clarification prompt has no omitted parameter")
    asks_json = "json" in user.lower()
    if asks_json:
        obj = json.loads(answer)
        need(set(obj) == {"missing", "next_action"} and all(isinstance(v, str) and v for v in obj.values()), "JSON contract")
        need(answer == json.dumps(obj, sort_keys=True, separators=(",", ":")), "JSON not compact")
        need(obj["next_action"].startswith("Ask for the "), "next_action wording")
    else:
        need("not stated" in answer and "Please provide" in answer, "plain clarification wording")
    need("Final:" not in answer, "a clarification must not give a final answer")
    return True


ROLE_BY_OPERATOR = (("<=", "comparison bound"), (">=", "comparison bound"), ("==", "comparison bound"), ("!=", "comparison bound"),
                    ("<", "comparison bound"), (">", "comparison bound"), ("%", "divisor of the modulo"), ("*", "multiplier"),
                    ("/", "divisor of the division"), ("+", "addend"), ("-", "subtrahend"))


def check_c_clarification(row):
    """Strict-C program clarification (author_c_clarifications): exactly one masked constant, and the answer names the
    constant's role, its line number and the exact masked line, all re-derived here from the prompt text."""
    msgs = row["messages"]
    user, answer = msgs[1]["content"], msgs[2]["content"]
    program, sep, tail = user.partition("\n\nWhat does")
    need(sep and user.count("(not stated)") == 1 and program.count("(not stated)") == 1, "exactly one masked constant in the program")
    at = program.index("(not stated)")
    line_no = program[:at].count("\n") + 1
    line = program.split("\n")[line_no - 1].strip()
    before = program[:at].rstrip()
    role = None
    for op, name in ROLE_BY_OPERATOR:
        if before.endswith(op) and not before.endswith(("++", "--")):
            role = name
            break
    if role is None:
        m = re.search(r"(\w+)\s*=$", before)
        need(m and not before.endswith(("==", "<=", ">=", "!=")), "the masked constant has no nameable role")
        role = f"value assigned to `{m.group(1)}`"
    call = re.search(r"f_\d+", tail)
    need(call, "question line names the function")
    call = call.group()
    if "json" in tail.lower() or any(a in user for a in ("missing and next_action", '"missing"')):
        obj = json.loads(answer)
        need(set(obj) == {"missing", "next_action"} and answer == json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "JSON contract")
        need(obj["missing"] == f"the {role} on line {line_no}: `{line}`", "missing names the role, line and exact masked line")
        need(obj["next_action"] == f"Ask for the {role} on line {line_no} of {call} before tracing it.", "next_action wording")
    else:
        need(answer == f"I cannot trace {call}: the {role} on line {line_no} is not stated (`{line}`). "
                       "Please provide it and I will trace the function for the given input step by step.", "plain answer names role, line and masked line")
    need("Final:" not in answer, "a clarification must not give a final answer")
    return True


def check_i_clarification(row):
    """Instruction-level strict-C clarification (author_instruction): exactly one masked number in the instruction; the role,
    the six-word fragment around the mask and the function name are re-derived here from the prompt text only."""
    msgs = row["messages"]
    user, answer = msgs[1]["content"], msgs[2]["content"]
    ask = next((a for a in ("Return JSON with keys \"missing\" and \"next_action\".", "Answer in JSON with the keys missing and next_action.",
                           "Respond only with JSON of the form {\"missing\": ..., \"next_action\": ...}.",
                           "If something is missing, reply as JSON: missing and next_action.") if user.endswith(" " + a)), None)
    text = user[: -len(ask) - 1] if ask else user
    need(text.count("(not stated)") == 1, "exactly one masked number")
    at = text.index("(not stated)")
    left, right = text[:at].rstrip().lower(), text[at + len("(not stated)"):]
    if left.endswith(("modulo", " mod", "%", "modulus")):
        role = "modulus"
    elif left.endswith(("depth-", "depth ")):
        role = "depth"
    elif left.endswith((">=", "<=", ">", "<", "at most", "at least", "threshold")):
        role = "threshold"
    elif re.match(r"-[a-z]+", right) and left.endswith((" a", " an", "build", "of")):
        role = re.match(r"-([a-z]+)", right).group(1) + " count"
    elif left.endswith("build") and re.match(r"\s+[a-z]", right):
        role = "element count"
    else:
        raise Reject("the masked number has no nameable role")
    frag = " ".join(text[:at].split()[-6:] + ["(not stated)"] + right.split()[:6]).strip()
    fn = re.search(r"f_\d+", text)
    fn = fn.group() if fn else "the function"
    if ask:
        obj = json.loads(answer)
        need(set(obj) == {"missing", "next_action"} and answer == json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False), "JSON contract")
        need(obj["missing"] == f"the {role}: `{frag}`", "missing names the role and the exact fragment")
        need(obj["next_action"] == f"Ask for the {role} before implementing {fn}.", "next_action wording")
    else:
        need(answer == f"I cannot implement {fn} yet: the {role} is not stated (`{frag}`). Please provide it so I can write the function.", "plain answer")
    need("Final:" not in answer, "a clarification must not give a final answer")
    return True


def verify_teacher_row(row):
    msgs, targets, behavior = row["messages"], row["target_turn_indices"], row["behavior"]
    domain = row["domain"]
    need(all(msgs[i]["role"] == "assistant" for i in targets), "target is not an assistant turn")
    user = msgs[1]["content"]
    if behavior == "clarification":
        if str(row.get("family", "")).startswith("cclar_"):
            return check_c_clarification(row)
        if str(row.get("family", "")).startswith("iclar_"):
            return check_i_clarification(row)
        return check_clarification(domain, user, msgs[targets[0]]["content"])
    task = parse_task(domain, user)
    if behavior in ("direct", "tool_trace"):
        need(targets == [2], "target index")
        return check_work(domain, task, msgs[2]["content"], behavior)
    if behavior == "repair":
        need(targets == [4] and [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant"], "repair shape")
        check_work(domain, task, msgs[4]["content"])
        wrong = msgs[2]["content"]
        need(wrong != msgs[4]["content"], "first attempt equals the corrected one")
        try:
            check_work(domain, task, wrong)
            raise Reject("the first attempt is also correct")
        except Reject as e:
            need(str(e) != "the first attempt is also correct", "the first attempt is also correct")
        m = re.match(r"Step (\d+) is wrong: .*\. Recompute from step \1\.", msgs[3]["content"])
        need(m, "feedback shape")
        j = int(m.group(1)) - 1
        wrong_vals, _ = step_values(wrong, "direct")
        right_vals, _ = step_values(msgs[4]["content"], "direct")
        need(all(str(a) == str(b) for a, b in zip(wrong_vals[:j], right_vals[:j])) and str(wrong_vals[j]) != str(right_vals[j]),
             "the named step is not the first wrong one")
        return True
    raise Reject(f"unsupported behaviour {behavior}")


def verify_judge_row(row):
    msgs = row["messages"]
    need([m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant"], "judge shape")
    domain = row["domain"]
    task_text, solve_text, cand_text, review = (msgs[i]["content"] for i in (1, 2, 3, 4))
    verdict = re.search(r"Verdict: (admit|reject|request_repair|insufficient_evidence)\.", review)
    need(verdict, "no verdict in the review")
    verdict = verdict.group(1)
    candidate = cand_text.removeprefix("Candidate answer to review:\n")
    need(candidate != cand_text, "candidate prefix")
    if verdict == "insufficient_evidence":
        need("(not stated)" in task_text and "is not stated" in solve_text, "insufficient_evidence needs an omitted parameter")
        return True
    task = parse_task(domain, task_text.split(" Show each step")[0] + " Show each step on its own line, then finish with 'Final: <answer>'.")
    shown, final = solve(task)
    right = solve_text.removeprefix("[independent_solve] ")
    check_work(domain, task, right)  # the independent solve is itself correct
    try:
        check_work(domain, task, candidate)
        candidate_ok = True
    except Reject:
        candidate_ok = False
    if verdict == "admit":
        need(candidate_ok, "admit but the candidate is wrong")
    elif verdict == "reject":
        need(not candidate_ok and "Final:" in candidate, "reject but the candidate is correct or has no answer")
        m = re.search(r"Step (\d+) \(", review)
        need(m, "reject review names no step")
        j = int(m.group(1)) - 1
        vals, _ = step_values(candidate, "direct")
        need(str(vals[j]) != str(shown[j]) and all(str(a) == str(b) for a, b in zip(vals[:j], shown[:j])), "named step is not the first wrong one")
    else:  # request_repair: a correct prefix that stops before the answer
        need("Final:" not in candidate, "request_repair candidate already has an answer")
        lines = [l for l in candidate.splitlines() if LINE.fullmatch(l)]
        need(0 < len(lines) < len(shown), "request_repair candidate is not a proper prefix")
        need(all(LINE.fullmatch(l).group(3) == str(v) for l, v in zip(lines, shown)), "request_repair prefix is wrong")
    return True


def verify_row(row):
    """Raise Reject unless the whole row checks out; returns True otherwise."""
    return verify_judge_row(row) if row.get("target") == "judge" else verify_teacher_row(row)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--input-root", type=Path, required=True, help="tier input layout (T<n>V<m>/<target>/train.jsonl)")
    ap.add_argument("--report", type=Path)
    a = ap.parse_args(argv)
    results, reasons = {"accepted": 0, "rejected": 0}, {}
    for path in sorted(a.input_root.glob("T[1-9]V[0-9]*/*/train.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            try:
                verify_row(row)
                results["accepted"] += 1
            except (Reject, KeyError, ValueError, IndexError, TypeError) as e:
                results["rejected"] += 1
                reasons[str(e)[:80]] = reasons.get(str(e)[:80], 0) + 1
    print(json.dumps({**results, "reasons": reasons}))
    if a.report:
        a.report.write_text(json.dumps({**results, "reasons": reasons}, indent=1))
    return 0 if not results["rejected"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
