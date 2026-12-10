"""Problem-specific justifications for chain-style judge targets (D-20261002-55): candidate format, scratch only.

`justify(card)` writes a review whose reasoning quotes the row's own evidence (matched step count, the last list, the Final
values, the first wrong step with expected and written values, or the step blocked by a missing parameter) and ends with the
exact contract sentence `Verdict: <label>.`. `verify_justification(card, review)` is an independent check built only from the
row's task, independent solve and candidate text (its own parser, list values compared as Python lists): quoted values must
be correct, the verdict must follow from the evidence, the label must not appear before the final sentence, and the last
sentence must be exactly `Verdict: <label>.`. A row whose justification fails is HELD, never given a template.

    python3 scripts/judge_justification.py --cmsamples <checkout> --out <dir>
"""
from __future__ import annotations

import argparse
import ast
import glob
import json
import re
import statistics
from pathlib import Path

LABELS = ("admit", "reject", "request_repair", "insufficient_evidence")
STEP = re.compile(r"^Step (\d+) \((.*?)\): (.*)$")


class Held(Exception):
    pass


def _parse(text: str):
    steps, final = [], None
    for line in text.splitlines():
        m = STEP.match(line)
        if m:
            steps.append((int(m.group(1)), m.group(2), m.group(3)))
        elif line.startswith("Final:"):
            final = line[len("Final:"):].strip()
    return steps, final


def _solve_text(card):
    return card["independent_solve"].replace("[independent_solve] ", "", 1)


def _candidate_text(card):
    return card["candidate_answer"].replace("Candidate answer to review:\n", "", 1)


def _masked_step(task: str):
    """The task line (numbered step or C comment) that contains the omitted parameter, trimmed of its numbering."""
    for line in task.splitlines():
        if "(not stated)" in line:
            return re.sub(r"^(\d+\. |/\* step \d+: )|( \*/)$", "", line.strip()).strip()
    return None


FIELD_ORDER = ("diff", "extensions", "capacity", "sufficient")


def _is_fields(card) -> bool:
    return re.match(r"(?:symmetric_)?diff=", _solve_text(card)) is not None


def _solve_fields(text: str) -> dict:
    out = {}
    m = re.match(r"(?:symmetric_)?diff=(\[[^\]]*\])", text)
    if m:
        out["diff"] = ast.literal_eval(m.group(1))
    for key in ("extensions", "capacity"):
        m = re.search(rf"\b{key}=(\d+)", text)
        if m:
            out[key] = int(m.group(1))
    m = re.search(r"\bsufficient=(True|False)", text)
    if m:
        out["sufficient"] = m.group(1) == "True"
    return out


def _candidate_fields(text: str) -> dict:
    out = {}
    for m in re.finditer(r"\[[^\[\]]*\]", text):
        try:
            value = ast.literal_eval(m.group())
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, list) and all(isinstance(x, str) for x in value):
            out["diff"] = value
            break
    for key in ("extensions", "capacity"):
        m = re.search(rf"\b{key}(?:=| claimed as )(\d+)", text)
        if m:
            out[key] = int(m.group(1))
    m = re.search(r"\bsufficien(?:t=|cy claimed |t claimed )(True|False)", text)
    if m:
        out["sufficient"] = m.group(1) == "True"
    return out


def _field_verdict(mine: dict, theirs: dict):
    """(verdict, differing key | None, missing keys) by the field rule."""
    for key in FIELD_ORDER:
        if key in mine and key in theirs and theirs[key] != mine[key]:
            return "reject", key, []
    missing = [k for k in FIELD_ORDER if k in mine and k not in theirs]
    if not theirs:
        return None, None, []
    return ("request_repair", None, missing) if missing else ("admit", None, [])


def _show(value):
    return repr(value)


def _justify_fields(card: dict) -> str:
    v = card["verdict"]
    mine, theirs = _solve_fields(_solve_text(card)), _candidate_fields(_candidate_text(card))
    got, key, missing = _field_verdict(mine, theirs)
    if got != v:
        raise Held(f"the stated fields give {got}, not {v}")
    if v == "reject":
        extra = ""
        if key == "diff":
            extra = f" (it omits {sorted(set(mine[key]) - set(theirs[key]))} and adds {sorted(set(theirs[key]) - set(mine[key]))})"
        return f"The candidate states {key}={_show(theirs[key])} but my independent derivation gives {key}={_show(mine[key])}{extra}. Verdict: reject."
    stated = "; ".join(f"{k}={_show(theirs[k])}" for k in FIELD_ORDER if k in theirs)
    if v == "admit":
        return f"Every field matches my independent derivation: {stated}. Verdict: admit."
    gap = "; ".join(f"{k}={_show(mine[k])}" for k in missing)
    return f"Every stated field matches my independent derivation ({stated}), but the candidate gives no value for {', '.join(missing)}; mine is {gap}. Verdict: request_repair."


def _verify_fields(card: dict, body: str, v: str) -> None:
    solve, cand = _solve_text(card), _candidate_text(card)
    mine = {}
    for k, raw in re.findall(r"\b(?:symmetric_)?(diff|extensions|capacity|sufficient)=(\[[^\]]*\]|\w+)", solve):
        mine.setdefault(k, ast.literal_eval(raw) if raw[0] == "[" or raw.isdigit() else raw == "True")
    theirs = {}
    lists = [ast.literal_eval(x) for x in re.findall(r"\[[^\[\]]*\]", cand) if re.fullmatch(r"\[('[^']*'(, )?)*\]", x)]
    if lists:
        theirs["diff"] = lists[0]
    for k, raw in re.findall(r"\b(extensions|capacity)(?:=| claimed as )(\d+)", cand):
        theirs.setdefault(k, int(raw))
    m = re.search(r"\bsufficien(?:t=|cy claimed |t claimed )(True|False)", cand)
    if m:
        theirs["sufficient"] = m.group(1) == "True"
    differing = next((k for k in FIELD_ORDER if k in mine and k in theirs and mine[k] != theirs[k]), None)
    missing = [k for k in FIELD_ORDER if k in mine and k not in theirs]
    if not theirs:
        raise Held("the candidate states no parsable field")
    if v == "reject":
        m = re.fullmatch(r"The candidate states (\w+)=(.+?) but my independent derivation gives \1=(.+?)(?: \(it omits (\[.*?\]) and adds (\[.*?\])\))?\.", body)
        if not m or differing is None or m.group(1) != differing:
            raise Held("reject justification does not follow from the fields")
        if ast.literal_eval(m.group(2)) != theirs[differing] or ast.literal_eval(m.group(3)) != mine[differing]:
            raise Held("reject justification misquotes a field")
        if differing == "diff" and (ast.literal_eval(m.group(4)) != sorted(set(mine["diff"]) - set(theirs["diff"]))
                                    or ast.literal_eval(m.group(5)) != sorted(set(theirs["diff"]) - set(mine["diff"]))):
            raise Held("omitted or added elements are wrong")
        return
    if differing is not None:
        raise Held("a stated field differs but the verdict is not reject")
    if v == "admit":
        m = re.fullmatch(r"Every field matches my independent derivation: (.+)\.", body)
        if not m or missing or m.group(1) != "; ".join(f"{k}={_show(theirs[k])}" for k in FIELD_ORDER if k in theirs):
            raise Held("admit justification does not follow from the fields")
        return
    m = re.fullmatch(r"Every stated field matches my independent derivation \((.+?)\), but the candidate gives no value for (.+?); mine is (.+)\.", body)
    if (not m or not missing or m.group(1) != "; ".join(f"{k}={_show(theirs[k])}" for k in FIELD_ORDER if k in theirs)
            or m.group(2) != ", ".join(missing) or m.group(3) != "; ".join(f"{k}={_show(mine[k])}" for k in missing)):
        raise Held("request_repair justification does not follow from the fields")


def justify(card: dict) -> str:
    if _is_fields(card):
        return _justify_fields(card)
    v = card["verdict"]
    solve, cand = _solve_text(card), _candidate_text(card)
    ss, sf = _parse(solve)
    cs, cf = _parse(cand)
    if v == "insufficient_evidence":
        m = re.search(r"The (.*?) for step (\d+) is not stated", solve)
        if not m:
            raise Held("no missing-parameter statement in the independent solve")
        quote = _masked_step(card["task"])
        if quote is None:
            raise Held("no masked step in the task")
        return (f"My own solve stops at step {m.group(2)}: the {m.group(1)} is not given (the task reads \"{quote}\"), so neither the "
                f"later steps nor the candidate's Final can be checked against the task. Verdict: insufficient_evidence.")
    if not ss or sf is None:
        raise Held("independent solve has no steps or Final")
    if v == "admit":
        if [x[2] for x in ss] != [x[2] for x in cs] or cf != sf:
            raise Held("admit but the candidate does not equal the solve")
        return (f"All {len(ss)} steps match my independent derivation line by line; the last list {ss[-1][2]} gives Final {sf}, "
                f"the same value the candidate states. Verdict: admit.")
    if v == "request_repair":
        m = len(cs)
        if not (0 < m < len(ss)) or cf is not None or [x[2] for x in ss[:m]] != [x[2] for x in cs]:
            raise Held("request_repair but the candidate is not a correct proper prefix")
        return (f"Steps 1 to {m} match my derivation (step {m} gives {cs[-1][2]}), but steps {m + 1} to {len(ss)} and the Final line "
                f"are missing; my solve ends at Final {sf}. Verdict: request_repair.")
    if v == "reject":
        j = next((i for i, (a, b) in enumerate(zip(ss, cs)) if a[2] != b[2]), None)
        if j is None or cf is None:
            raise Held("reject but no differing step or no Final")
        if cf == sf:   # a later step (a clip, a window) absorbs the error: the step is still wrong
            return (f"Steps 1 to {j} match; step {j + 1} ({ss[j][1]}) should give {ss[j][2]} but the candidate wrote {cs[j][2]}; "
                    f"a later step absorbs the difference so its Final {cf} equals my {sf}, but the derivation is still wrong at "
                    f"step {j + 1}. Verdict: reject.")
        return (f"Steps 1 to {j} match; step {j + 1} ({ss[j][1]}) should give {ss[j][2]} but the candidate wrote {cs[j][2]}, "
                f"so its Final {cf} differs from my {sf}. Verdict: reject.")
    raise Held(f"unknown verdict {v}")


# ---- independent verifier: separate parser, list values compared as Python values ----
def _lines(text):
    out = []
    for line in text.splitlines():
        m = re.match(r"^Step (\d+) \(.+\): (.+)$", line)
        if m:
            try:
                out.append((int(m.group(1)), ast.literal_eval(m.group(2))))
            except (ValueError, SyntaxError):
                out.append((int(m.group(1)), m.group(2)))
    return out


def _final(text):
    found = [l.split(":", 1)[1].strip() for l in text.splitlines() if l.startswith("Final:")]
    return found[-1] if found else None


def verify_justification(card: dict, review: str) -> None:
    v = card["verdict"]
    if v not in LABELS:
        raise Held("unknown verdict label")
    tail = f" Verdict: {v}."
    if not review.endswith(tail) and review != f"Verdict: {v}.":
        raise Held("the review does not end with the exact 'Verdict: <label>.' sentence")
    body = review[: -len(tail)] if review.endswith(tail) else ""
    if any(label in body.lower() for label in LABELS):
        raise Held("a verdict label appears before the evidence sentence ends")
    if _is_fields(card):
        return _verify_fields(card, body, v)
    solve, cand = _solve_text(card), _candidate_text(card)
    ss, cs = _lines(solve), _lines(cand)
    sf, cf = _final(solve), _final(cand)
    if v == "insufficient_evidence":
        m = re.match(r"My own solve stops at step (\d+): the (.+?) is not given \(the task reads \"(.+)\"\), so neither the later steps nor "
                     r"the candidate's Final can be checked against the task\.$", body)
        if not m or "(not stated)" not in card["task"] or "(not stated)" not in m.group(3) or m.group(3) not in card["task"]:
            raise Held("insufficient_evidence needs the exact statement and an omitted parameter in the task")
        want = re.search(r"The (.+?) for step (\d+) is not stated", solve)
        if not want or (want.group(2), want.group(1)) != (m.group(1), m.group(2)):
            raise Held("the named step or parameter differs from the independent solve")
        task_step = next((n for n, line in enumerate(card["task"].splitlines(), 0)
                          if "(not stated)" in line and re.match(r"^(\d+)\. |^/\* step (\d+):", line)), None)
        if task_step is not None:
            masked = [re.match(r"^(\d+)\. |^/\* step (\d+):", l) for l in card["task"].splitlines() if "(not stated)" in l]
            number = next(int(g) for g in masked[0].groups() if g)
            if str(number) != m.group(1):
                raise Held("the blocked step is not the step with the missing parameter in the task")
        return
    if v == "admit":
        m = re.match(r"All (\d+) steps match my independent derivation line by line; the last list (\[.*\]) gives Final (.+), "
                     r"the same value the candidate states\.$", body)
        if not m or int(m.group(1)) != len(ss) or ast.literal_eval(m.group(2)) != ss[-1][1] or m.group(3) != sf:
            raise Held("admit justification misquotes the solve")
        if [x[1] for x in ss] != [x[1] for x in cs] or cf != sf:
            raise Held("admit but the candidate differs from the solve")
        return
    if v == "request_repair":
        m = re.match(r"Steps 1 to (\d+) match my derivation \(step \1 gives (\[.*\])\), but steps (\d+) to (\d+) and the Final line "
                     r"are missing; my solve ends at Final (.+)\.$", body)
        if not m:
            raise Held("request_repair justification has the wrong shape")
        k, last, a, b, final = int(m.group(1)), ast.literal_eval(m.group(2)), int(m.group(3)), int(m.group(4)), m.group(5)
        if not (k == len(cs) and a == k + 1 and b == len(ss) and k < b and last == ss[k - 1][1] == cs[k - 1][1]
                and [x[1] for x in cs] == [x[1] for x in ss[:k]] and cf is None and final == sf):
            raise Held("request_repair justification does not follow from the texts")
        return
    m = re.match(r"Steps 1 to (\d+) match; step (\d+) \(.+?\) should give (\[.*\]) but the candidate wrote (\[.*\]), so its Final (.+) "
                 r"differs from my (.+)\.$", body)
    absorbed = None
    if not m:
        m = re.match(r"Steps 1 to (\d+) match; step (\d+) \(.+?\) should give (\[.*\]) but the candidate wrote (\[.*\]); a later step "
                     r"absorbs the difference so its Final (.+) equals my (.+), but the derivation is still wrong at step \2\.$", body)
        absorbed = True
    if not m:
        raise Held("reject justification has the wrong shape")
    j, k = int(m.group(1)), int(m.group(2))
    exp, wrote = ast.literal_eval(m.group(3)), ast.literal_eval(m.group(4))
    finals_ok = (cf == sf) if absorbed else (cf != sf)
    if not (k == j + 1 and j < len(ss) and j < len(cs) and exp == ss[j][1] and wrote == cs[j][1] and exp != wrote
            and [x[1] for x in cs[:j]] == [x[1] for x in ss[:j]] and m.group(5) == cf and m.group(6) == sf and finals_ok):
        raise Held("reject justification does not follow from the texts")


def run(cmsamples: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cards = []
    for path in sorted(glob.glob(str(cmsamples / "samples" / "judge" / "*" / "*.asc"))):
        text = Path(path).read_text()
        m = re.search(r"\n\n(\{.*\})\n-----BEGIN PGP SIGNATURE", text, re.S)
        body = json.loads(m.group(1))
        cards.append((body["sample_id"], body["candidate"]))
    done, held, other = [], [], 0
    for sid, card in cards:
        chain = _is_fields(card) or bool(re.search(r"^Step \d+ \(", _solve_text(card), re.M)) or "is not stated" in card["independent_solve"]
        if not chain:
            other += 1
            continue
        try:
            new = justify(card)
            verify_justification(card, new)
            done.append({"sample_id": sid, "verdict": card["verdict"], "old_review": card["review"], "new_review": new})
        except Held as error:
            held.append({"sample_id": sid, "verdict": card["verdict"], "reason": str(error), "old_review": card["review"]})
    (out / "full.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in done))
    (out / "held.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in held))
    blank = lambda t: re.sub(r"\d+", "N", re.sub(r"\s+", " ", t).strip().lower())

    def dist(rows, key):
        lens = sorted(len(r[key]) for r in rows) or [0]
        return {"mean": round(statistics.mean(lens), 1), "p25": lens[len(lens) // 4], "median": lens[len(lens) // 2],
                "p75": lens[3 * len(lens) // 4], "p95": lens[int(len(lens) * 0.95)], "max": lens[-1]}
    by = {}
    for label in LABELS:
        rs = [r for r in done if r["verdict"] == label]
        by[label] = {"rows": len(rs), "distinct_old": len({r["old_review"] for r in rs}), "distinct_new": len({r["new_review"] for r in rs}),
                     "distinct_new_digits_blanked": len({blank(r["new_review"]) for r in rs}),
                     "distinct_old_digits_blanked": len({blank(r["old_review"]) for r in rs})}
    stats = {"judge_cards": len(cards), "justified_kinds_attempted": len(done) + len(held), "not_chain_style_skipped": other,
             "justified_and_verified": len(done), "held": len(held),
             "held_reasons": dict(sorted(((k, sum(1 for h in held if h["reason"] == k)) for k in {h["reason"] for h in held}))),
             "by_verdict": by, "length_chars_old": dist(done, "old_review"), "length_chars_new": dist(done, "new_review")}
    (out / "stats.json").write_text(json.dumps(stats, indent=1, sort_keys=True))
    return stats


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cmsamples", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    print(json.dumps(run(a.cmsamples, a.out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
