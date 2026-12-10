"""Twin-aware strict-C clarification rows (D-20261002-53).

One clarification row per distinct base program, not one per JSON/plain twin. For each program a numeric constant is
masked as `(not stated)` only if its value occurs exactly once among the program's numeric literals, so no other line
reveals it. WHICH constant is masked varies from program to program (chosen by hash), the ask is a JSON request for half of
the programs and plain for the other half, and the response names the constant's role and quotes the exact masked line, so
answers differ with the program. Roles come from the operator right before the constant:
% divisor, * multiplier, + addend, - subtrahend, / divisor of the division, a comparison operator comparison bound,
a single = value assigned to the variable.

    python3 scripts/author_c_clarifications.py --src <normalized dir> --out <dir> --count 400
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_teacher_datasets_from_release import JSON_ASK_LINES, problem_key  # noqa: E402

SYSTEM = ("Ask for missing contract details rather than inventing them. When asked for JSON, return exactly the "
          "requested keys. Do not claim execution.")
MASK = "(not stated)"
LITERAL = re.compile(r"(?<![\w.])\d+(?![\w.])")
COMPARISON = ("<=", ">=", "==", "!=", "<", ">")


def role_before(prefix: str):
    """Role of a constant from the text just before it, or None when it cannot be named without guessing."""
    p = prefix.rstrip()
    if not p:
        return None
    for op in COMPARISON:
        if p.endswith(op):
            return "comparison bound"
    if p.endswith("%"):
        return "divisor of the modulo"
    if p.endswith("*"):
        return "multiplier"
    if p.endswith("/"):
        return "divisor of the division"
    if p.endswith("+") and not p.endswith("++"):
        return "addend"
    if p.endswith("-") and not p.endswith("--"):
        return "subtrahend"
    m = re.search(r"(\w+)\s*=$", p)
    if m and not p.endswith(("==", "<=", ">=", "!=")):
        return f"value assigned to `{m.group(1)}`"
    return None


def candidates(source: str):
    """(offset, role) of every constant whose value occurs once among the program's numeric literals and has a role."""
    lines = source.split("\n")
    in_comment, spans = False, []
    for line in lines:                      # skip comment text and #include lines
        stripped = line.strip()
        spans.append(stripped.startswith(("#", "/*", "//", "*")))
    values = {}
    for m in LITERAL.finditer(source):
        values.setdefault(m.group(), []).append(m.start())
    out, offset = [], 0
    for number, line in enumerate(lines):
        if not spans[number]:
            for m in LITERAL.finditer(line):
                at = offset + m.start()
                if len(values[m.group()]) == 1:
                    role = role_before(source[max(0, at - 24):at])
                    if role and m.group() not in ("0", "1"):
                        out.append((at, role))
        offset += len(line) + 1
    return out


def author(row: dict, count_index: int = 0):
    """A clarification row for one base program (a direct family row), or None when no constant qualifies."""
    user = row["messages"][1]["content"]
    source, sep, tail = user.partition("\n\nWhat does")
    if not sep:
        return None
    options = candidates(source)
    if not options:
        return None
    h = int(hashlib.sha256(problem_key(row["messages"]).encode()).hexdigest(), 16)
    at, role = options[h % len(options)]
    m = LITERAL.match(source, at)
    masked = source[:at] + MASK + source[m.end():]
    line_no = masked[:at].count("\n") + 1
    line = masked.split("\n")[line_no - 1].strip()
    call = re.search(r"f_\d+", tail).group()
    as_json = (h >> 8) % 2 == 0
    prompt = masked + "\n\nWhat does" + tail
    if as_json:
        prompt = prompt.rstrip("\n") + " " + JSON_ASK_LINES[(h >> 16) % len(JSON_ASK_LINES)]
        answer = json.dumps({"missing": f"the {role} on line {line_no}: `{line}`",
                             "next_action": f"Ask for the {role} on line {line_no} of {call} before tracing it."},
                            sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    else:
        answer = (f"I cannot trace {call}: the {role} on line {line_no} is not stated (`{line}`). "
                  "Please provide it and I will trace the function for the given input step by step.")
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer}]
    ident = hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest()
    return {"id": ident, "domain": "strict_c", "corpus_version": row["corpus_version"], "partition": "train",
            "behavior": "clarification", "family": "cclar_" + str(row.get("family", "")).replace("family_", ""),
            "structure_id": "cclar:" + hashlib.sha256(problem_key(row["messages"]).encode()).hexdigest()[:16],
            "messages": messages, "target_turn_indices": [2], "split_group": "v2-cclar",
            "review_status": "generated_computed", "permitted_use": ["development_train"], "label_basis": "computed_by_code"}


# ---- instruction-level clarifications over analyzer-admitted programs (D-20261002-54) ----
NUMBER = re.compile(r"(?<![\w.])\d+(?![\w.])")
STOP_NOUN = {"to", "and", "or", "of", "the", "a", "in", "is", "as", "mod", "modulo"}


def instruction_role(text: str, start: int, end: int):
    """Role of the number at text[start:end] from the words around it, or None."""
    left, right = text[:start].rstrip().lower(), text[end:]
    if left.endswith(("modulo", " mod", "%", "modulus")):
        return "modulus"
    if left.endswith(("depth-", "depth ")):
        return "depth"
    if left.endswith((">=", "<=", ">", "<", "at most", "at least", "threshold")):
        return "threshold"
    m = re.match(r"-([a-z]+)", right)
    if m and left.endswith((" a", " an", "build", "of")):
        return f"{m.group(1)} count"
    if left.endswith("build") and re.match(r"\s+[a-z]", right):
        return "element count"
    return None


def instruction_candidates(text: str):
    values = collections.Counter(m.group() for m in NUMBER.finditer(text))
    out = []
    for m in NUMBER.finditer(text):
        if values[m.group()] == 1:
            role = instruction_role(text, m.start(), m.end())
            if role:
                out.append((m.start(), m.end(), role))
    return out


def fragment(masked: str, at: int) -> str:
    """Six words either side of the mask, cut at word boundaries."""
    before, after = masked[:at].split(), masked[at + len(MASK):].split()
    return " ".join(before[-6:] + [MASK] + after[:6]).strip()


def instruction_template(text: str) -> str:
    """The instruction with digits blanked and the helper list dropped: rows sharing it differ only in constants and helpers."""
    t = re.sub(r"\s+", " ", text).strip().lower()
    return re.sub(r"apply .*?, and return", "apply <helpers>, and return", re.sub(r"\d+", "N", t))


def author_instruction(row: dict):
    """A clarification row for one analyzer-admitted program: one number in its instruction becomes `(not stated)`."""
    text = row["candidate"]["instruction"]
    options = instruction_candidates(text)
    if not options:
        return None
    h = int(hashlib.sha256(text.encode()).hexdigest(), 16)
    start, end, role = options[h % len(options)]
    masked = text[:start] + MASK + text[end:]
    frag = fragment(masked, start)
    fn = re.search(r"f_\d+", text)
    fn = fn.group() if fn else "the function"
    prompt = masked
    if (h >> 8) % 2 == 0:
        prompt = masked + " " + JSON_ASK_LINES[(h >> 16) % len(JSON_ASK_LINES)]
        answer = json.dumps({"missing": f"the {role}: `{frag}`", "next_action": f"Ask for the {role} before implementing {fn}."},
                            sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    else:
        answer = f"I cannot implement {fn} yet: the {role} is not stated (`{frag}`). Please provide it so I can write the function."
    words = len(text.split())
    tier = "T1V2" if words <= 30 else "T2V2" if words <= 32 else "T3V2" if words <= 36 else "T4V2"
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return {"id": hashlib.sha256(json.dumps(messages, sort_keys=True).encode()).hexdigest(), "domain": "strict_c",
            "corpus_version": tier, "partition": "train", "behavior": "clarification", "family": "iclar_" + role.replace(" ", "_"),
            "structure_id": "iclar:" + str(row.get("structure_key") or hashlib.sha256(text.encode()).hexdigest())[:16],
            "messages": messages, "target_turn_indices": [2], "split_group": "v2-iclar", "review_status": "generated_computed",
            "permitted_use": ["development_train"], "label_basis": "computed_by_code"}


def generate_instruction(rows, count: int):
    """Round robin over (role, tier) so the roles are spread; one row per analyzer-admitted program, hash order inside a group."""
    authored = []
    for r in rows:
        x = author_instruction(r)
        if x:
            x["_template"] = instruction_template(r["candidate"]["instruction"])
            authored.append(x)
    groups = {}
    for x in authored:
        groups.setdefault((x["family"], x["corpus_version"]), []).append(x)
    for g in groups.values():
        # first row of every instruction template before any template repeats, so the selection spreads over templates
        seen = collections.Counter()
        keyed = []
        for x in sorted(g, key=lambda x: x["id"]):
            keyed.append((seen[x["_template"]], x["id"], x))
            seen[x["_template"]] += 1
        g[:] = [x for _, _, x in sorted(keyed, key=lambda k: (k[0], k[1]))]
    out, i = [], 0
    while len(out) < count and any(i < len(g) for g in groups.values()):
        for key in sorted(groups):
            if i < len(groups[key]) and len(out) < count:
                out.append(groups[key][i])
        i += 1
    for x in out:
        x.pop("_template", None)
    return out, len(authored)


def generate(rows, count: int):
    """One row per distinct base program, stratified over family and tier by hash order, at most `count` rows."""
    by_problem = {}
    for r in rows:
        if r.get("behavior") == "direct":
            by_problem.setdefault(problem_key(r["messages"]), r)
    authored = [x for x in (author(r) for r in by_problem.values()) if x]
    groups = {}
    for x in authored:
        groups.setdefault((x["family"], x["corpus_version"]), []).append(x)
    for g in groups.values():
        g.sort(key=lambda x: x["id"])
    out, i = [], 0
    while len(out) < count and any(i < len(g) for g in groups.values()):   # round robin: every family and tier is represented
        for key in sorted(groups):
            if i < len(groups[key]) and len(out) < count:
                out.append(groups[key][i])
        i += 1
    return out, len(by_problem), len(authored)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=Path, help="normalized family rows: <src>/T<n>V<m>/strict-c-teacher/train.jsonl")
    ap.add_argument("--instructions", type=Path, help="analyzer-admitted inventory JSON (instruction-level clarifications)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, default=400)
    a = ap.parse_args(argv)
    if a.instructions:
        inv = json.loads(a.instructions.read_text())["rows"]
        rows_out, eligible = generate_instruction(inv, a.count)
        problems = len(inv)
    else:
        rows = [json.loads(l) for p in sorted(a.src.glob("T*V*/strict-c-teacher/train.jsonl")) for l in p.read_text().splitlines() if l.strip()]
        rows_out, problems, eligible = generate(rows, a.count)
    groups = {}
    for r in rows_out:
        groups.setdefault(r["corpus_version"], []).append(r)
    for tier, items in sorted(groups.items()):
        path = a.out / tier / "strict-c-teacher" / "train.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n" for r in items))
    print(json.dumps({"base_programs": problems, "programs_with_a_maskable_constant": eligible, "rows": len(rows_out),
                      "by_tier": {k: len(v) for k, v in sorted(groups.items())}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
