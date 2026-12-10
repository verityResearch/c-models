#!/usr/bin/env python3
"""Think-block training targets from cmSamples training cards (owner R6, 2026-10-09: "thinking on, by default, always"; D-20261002-125).

    python3 scripts/think_transform.py --repo ~/cmSamples --out DIR [--domain english] [--limit N] [--use train]

Reads every catalogue row whose training card says use=train (training_eligible), rewrites each TARGET assistant turn as

    <think>\\n{reasoning}\\n</think>\\n{answer}

and writes DIR/rows.jsonl, DIR/rejected.jsonl (rows that cannot be transformed or fail the gate) and DIR/manifest.json (counts per
family and format, sha256 of rows.jsonl). Output row: {sample_id, domain, trainer_domain (english|strict_c|smart_contract; teacher by category prefix, judge -> strict_c), category, use, messages, target_turn_indices, think, answer}.
`messages` are the training-card messages with each target assistant turn replaced by its think form; history assistant turns are left
raw (the Qwen3 template strips earlier think blocks). Formats (first match wins):
  puzzle     "Answer: X\\nJustification: J"            -> think = J,           answer = "Answer: X"
  derivation "Derivation: ..." (admit) | "Counter-model ..." (reject) | "The argument is valid, but ... faulty ..." (request_repair)
                                                       -> think = response,    answer = "Verdict: admit|reject|request_repair."
  trace      "Working: ...\\n...\\n\\nFinal: V"          -> think = Working part, answer = "Final: V"
  judge      messages [sys, task, solve, candidate, "Verdict: ..."] collapsed to [sys, task+candidate, target]; think = solve + review
             reason, answer = "Verdict: admit|reject|request-repair|insufficient-evidence." (+ failure kind if any)
  review     historic review text -> think = review text, answer = its verdict line (when it ends with one)
Gate (a row failing any check goes to rejected.jsonl, never into rows.jsonl): think non-empty after strip, >= 30 characters, not
equal to / contained in the answer, not a restatement of the answer (no more than the answer's words plus <=2); no target turn without
a think block; train prompts must not appear among evaluation_only prompts of the same catalogue (leakage)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "verifiers"))
import derivation_logic as DL  # noqa: E402


def load_payload(path: Path) -> dict:
    text = path.read_text()
    body = text.split("\n\n", 1)[1].split("-----BEGIN PGP SIGNATURE")[0]
    return json.loads(body)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def split_target(text: str):
    """Return (format, think, answer) or None."""
    m = re.fullmatch(r"<think>\n(.+?)\n</think>\n(Answer: .+)", text, re.S)   # smart_contract rows are filed as think-rows already
    if m:
        return "think", m.group(1).strip(), m.group(2).strip()
    m = re.fullmatch(r"Answer: (\S+)\nJustification: (.+)", text, re.S)
    if m:
        return "puzzle", m.group(2).strip(), f"Answer: {m.group(1)}"
    if text.startswith("Derivation:\n"):
        return "derivation", text.strip(), "Verdict: admit."
    if text.startswith("Counter-model over"):
        return "derivation", text.strip(), "Verdict: reject."
    if text.startswith("The argument is valid, but the given derivation is faulty"):
        return "derivation", text.strip(), "Verdict: request_repair."
    m = re.fullmatch(r"(Working:.*?)\n+(Final: .+)", text, re.S)
    if m:
        return "trace", m.group(1).strip(), m.group(2).strip()
    text = re.sub(r"\s*This conclusion is stated for the .*? scenario frame\.?\s*$", "", text, flags=re.S).strip()
    if re.match(r"1\. .+\((premise|from lines? [\d, ]+)\)", text) and re.search(r"^\d+\. .*\((premise|from lines? [\d, ]+)\)$", text, re.M):
        return "derivation", text, "Verdict: admit."                 # bare numbered derivation = an admitted derivation
    m = re.fullmatch(r"(Valid|Invalid|VALID|INVALID|Yes|No)\b[.\s:\-—]+(.{30,})", text, re.S)   # label first, reasoning after
    if m:
        return "generic", m.group(2).strip(), m.group(1)
    m = re.fullmatch(r"(.{30,}?)\n+(Therefore .+|The (?:rule|clause set|argument) (?:accepts|rejects|entails|does not entail).*)", text, re.S)   # working, then a closing line
    if m:
        return "generic", m.group(1).strip(), m.group(2).strip()
    m = re.fullmatch(r"(.{30,}?)\s+(Answer: .+)", text, re.S)
    if m:
        return "generic", m.group(1).strip(), m.group(2).strip()
    m = re.fullmatch(r"(Task A finishes at .*?\. All three are finished by \d+:\d+\.)\n+(.{30,})", text, re.S)   # scheduling: conclusion first, working after
    if m:
        return "generic", m.group(2).strip(), m.group(1).strip()
    return None


def derivation_trace(user: str, response: str):
    """Per-step verification trace for a derivation-judge row (premises [+ derivation] -> admit | reject | request_repair).

    The derivation is IN the prompt, so copying it into the think block would only restate the prompt (such rows were dropped from
    the first English run). The trace instead re-checks every derived line against the lines it cites, or evaluates the stated
    countermodel, and the verdict is recomputed independently: a row whose stored label disagrees returns ("mismatch", reason).
    Returns (think, answer), ("mismatch", reason) or None when the prompt is not in this layout."""
    m = re.match(r"Premises:\n((?:- .*\n?)+)Conclusion: (.*?)\.(?:\nDerivation:\n(.*))?\s*$", user, re.S)
    if not m:
        return None
    if not (response.startswith(("Counter-model", "Derivation:", "The argument is valid, but the given derivation is faulty"))
            or re.match(r"1\. .+\((premise|from lines? [\d, ]+)\)", response)):
        return None                       # a Premises/Conclusion prompt answered in another format (e.g. 'Answer: admit' + justification)
    # From here the prompt IS in the derivation-judge layout: anything unparsable or unverifiable must DROP the row (never fall back to
    # the unverified copy path).
    try:
        return _derivation_trace(m, response)
    except (ValueError, DL.TooBig) as err:
        return ("mismatch", f"unverifiable: {err}")


def _derivation_trace(m, response: str):
    prem_text = re.findall(r"^- (.*)$", m.group(1), re.M)
    prem = [DL.parse(x) for x in prem_text]
    concl_text = m.group(2)
    concl = DL.parse(concl_text)
    stored = ("reject" if response.startswith("Counter-model") else
              "request_repair" if response.startswith("The argument is valid, but the given derivation is faulty") else "admit")
    all_terms = set().union(*[DL.formula_terms(f) for f in prem + [concl]])
    if stored == "reject":
        arities = {name: ar for f in prem + [concl] for name, ar in DL.preds(f)}
        model = DL.parse_countermodel(response, arities)
        if not model or m.group(3):
            return ("mismatch", "the stated countermodel cannot be parsed or is inconsistent")
        truths = [DL.holds_in_countermodel(f, model, all_terms) for f in prem]
        if not all(truths) or DL.holds_in_countermodel(concl, model, all_terms):
            return ("mismatch", "countermodel does not satisfy the premises and falsify the conclusion")
        stated = re.search(r"domain: (.*?)\. Premises hold", response, re.S).group(1)
        lines = [f"Test the stated countermodel against the argument. Model: {stated}."]
        lines += [f"Premise {i + 1}, {t}: true in the model." for i, t in enumerate(prem_text)]
        lines += [f"Conclusion {concl_text}: false in the model.",
                  "All premises hold while the conclusion fails, so the conclusion does not follow from the premises and the argument is invalid."]
        return "\n".join(lines), "Verdict: reject."
    if not m.group(3):
        return ("mismatch", "no derivation in the prompt")
    steps = []
    for ln in m.group(3).strip().split("\n"):
        mm = re.fullmatch(r"(\d+)\. (.*) \((premise|from lines? (\d[\d, ]*))\)", ln.strip())
        if not mm:
            return ("mismatch", f"unparsable derivation line: {ln.strip()[:60]}")
        steps.append((int(mm.group(1)), mm.group(2), None if mm.group(3) == "premise" else [int(x) for x in re.findall(r"\d+", mm.group(4))]))
    parsed, bad, lines, premise_lines = {}, [], [], []
    if True:
        for k, text, refs in steps:
            f = DL.parse(text)
            parsed[k] = f
            if refs is None:
                if f not in prem:
                    return ("mismatch", f"line {k} is marked premise but is not one")
                premise_lines.append(k)
                continue
            if not all(r in parsed and r < k for r in refs):
                return ("mismatch", f"line {k} cites a line that does not precede it")
            ok = DL.entails([parsed[r] for r in refs], f)
            if not ok:
                bad.append(k)
            cited = ", ".join(str(r) for r in refs)
            lines.append(f"Line {k}, {text}, cites {'line' if len(refs) == 1 else 'lines'} {cited}: "
                         + (("entailed by it" if len(refs) == 1 else "entailed by them") + ", so the step is valid." if ok else ("NOT entailed by it" if len(refs) == 1 else "NOT entailed by them") + ", so the step is faulty."))
    if not steps or parsed[steps[-1][0]] != concl:
        return ("mismatch", "the last line is not the conclusion")
    head = (f"Check every derived line against the lines it cites. {'Line' if len(premise_lines) == 1 else 'Lines'} " + ", ".join(map(str, premise_lines)) + (" restates a premise." if len(premise_lines) == 1 else " restate premises.")) if premise_lines else "Check every derived line against the lines it cites."
    if not bad:
        verdict, tail = "admit", "Every derived line follows from the lines it cites and the last line is the conclusion, so the derivation is correct."
    elif len(bad) == 1 and DL.entails(prem, concl):
        verdict = "request_repair"
        tail = (f"Line {bad[0]} is the first step that does not follow from its cited lines. The premises do entail the conclusion "
                f"(checked over every model of the problem), so the argument is valid but the derivation must be repaired at line {bad[0]}.")
    else:
        return ("mismatch", "the derivation is neither correct nor a single faulty step of a valid argument")
    if verdict != stored:
        return ("mismatch", f"stored label {stored} disagrees with the independent re-check ({verdict})")
    return "\n".join([head] + lines + [tail]), f"Verdict: {verdict}."


def gate(think: str, answer: str, minimum: int = 30):
    t = think.strip()
    if not t:
        return "empty think"
    if len(t) < minimum:
        return f"think shorter than {minimum} characters"
    nt, na = norm(t), norm(answer)
    if nt == na or nt in na:
        return "think equals / is contained in the answer"
    extra = set(nt.split()) - set(na.split())
    if len(extra) <= 2:
        return "think only restates the answer"
    return None


_BARE_LABEL = re.compile(r"(Valid|Invalid|VALID|INVALID|Yes|No)")


def answer_line(answer: str, fmt: str) -> str:
    """Opt-in (--answer-line, D-20261002-140): a 'generic' target whose whole answer is a bare label (`Invalid`, `VALID`, `Yes`) becomes
    `Answer: <label>`, so it carries the line the strict scorer reads. Rows that already have an Answer/Verdict/Final line, and free-text
    closers (`Therefore ... evaluates to True.`), are left untouched."""
    if fmt == "generic" and _BARE_LABEL.fullmatch(answer.strip()):
        return f"Answer: {answer.strip()}"
    return answer


def parse_answer(answer: str):
    """`Verdict: admit.` -> ("Verdict", "admit"); `Final: 0` -> ("Final", "0"); a bare label (`Invalid`) -> ("Answer", "Invalid");
    free text -> None. The trailing period of a verdict line is not part of the value (the scorer's norm strips it too)."""
    a = answer.strip()
    m = re.match(r"(Answer|Verdict|Final):\s*(\S.*?)\.?\s*$", a, re.S)
    if m:
        return m.group(1), m.group(2).strip()
    if _BARE_LABEL.fullmatch(a):
        return "Answer", a
    return None


def derive_gold(user: str, response: str):
    """The gold the TRAINING TARGET would carry for one (prompt, stored response) pair, derived exactly as transform_card does, so an
    eval row built from a payload scores against what the model is trained to emit (agent, 2026-10-15: 16 categories whose signed
    payload closer is counter-model prose or bare derivation lines have a semantic, not lexical, verdict).
    Returns (key, value) e.g. ("Verdict", "admit"), or None when the row would not be trained (mismatch with the independent
    re-check, unverifiable, unrecognised format, gate failure) or its answer is free text with no label."""
    trace = derivation_trace(user, response)
    if isinstance(trace, tuple) and trace[0] == "mismatch":
        return None
    parts = ("derivation", trace[0], trace[1]) if trace else split_target(response)
    if not parts:
        return None
    fmt, think, answer = parts
    if gate(think, answer, 80 if fmt == "generic" else 30):
        return None
    return parse_answer(answer)


def transform_card(card: dict, category: str, with_answer_line: bool = False):
    msgs = [dict(m) for m in card["messages"]]
    targets = card["target_turn_indices"]
    if msgs and msgs[-1]["role"] == "assistant" and msgs[-1]["content"].startswith("Verdict:") and len(targets) == 2 and len(msgs) == 5:
        # judge: [sys, task, solve, candidate, verdict] -> [sys, task+candidate, target]
        sys_m, task, solve, cand, verdict = msgs
        head = verdict["content"].split("\n", 1)[0]
        m = re.match(r"(Verdict: (?:admit|reject|request-repair|insufficient-evidence))\.?\s*(.*)", verdict["content"], re.S)
        if not m:
            return None, "judge verdict not parseable"
        answer = m.group(1) + ("." if not m.group(2) or True else "")
        reason = m.group(2).strip()
        think = (solve["content"].replace("[independent_solve]", "").strip() + ("\n" + reason if reason else "")).strip()
        err = gate(think, answer)
        if err:
            return None, err
        out = [sys_m, {"role": "user", "content": task["content"] + "\n\n" + cand["content"]},
               {"role": "assistant", "content": f"<think>\n{think}\n</think>\n{answer}"}]
        return {"messages": out, "target_turn_indices": [2], "think": think, "answer": answer, "format": "judge"}, None
    thinks, answers, fmts = [], [], []
    for i in targets:
        user = next((m["content"] for m in reversed(msgs[:i]) if m["role"] == "user"), "")
        trace = derivation_trace(user, msgs[i]["content"])
        if isinstance(trace, tuple) and trace[0] == "mismatch":
            return None, trace[1]
        parts = ("derivation", trace[0], trace[1]) if trace else split_target(msgs[i]["content"])
        if not parts:
            return None, f"unrecognised target format in turn {i}"
        fmt, think, answer = parts
        err = gate(think, answer, 80 if fmt == "generic" else 30)
        if err:
            return None, err
        if with_answer_line:
            answer = answer_line(answer, fmt)
        msgs[i]["content"] = f"<think>\n{think}\n</think>\n{answer}"
        thinks.append(think); answers.append(answer); fmts.append(fmt)
    return {"messages": msgs, "target_turn_indices": targets, "think": thinks[-1], "answer": answers[-1], "format": fmts[-1]}, None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--domain", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--answer-line", action="store_true",
                    help="prefix bare-label generic answers (Invalid/VALID/Yes/No) with `Answer: `; default off so existing corpora and shas reproduce")
    ap.add_argument("--exclude-ids", type=Path, action="append", default=None,
                    help="owner exclusion lists (D-20261002-69, -74); default: the two strict-C reports plus the English held-out list (D-20261002-142) under docs/reports. Matched on the trailing "
                         "hash of the sample id, because re-categorisation (D-123) renamed ids (teacher/strict-c-direct/H -> strict_c/teacher-direct/H)")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parent.parent
    lists = a.exclude_ids if a.exclude_ids is not None else [root / "docs/reports/excluded_samples_fabricated_working_20261006.json",
                                                              root / "docs/reports/excluded_samples_generic_working_v2_20261006.json",
                                                              root / "docs/reports/excluded_samples_heldout_en_20261015.json"]   # D-20261002-142: English held-out slice (370 ids)
    excluded = {sid.split("/")[-1] for f in lists for sid in json.loads(f.read_text())["sample_ids"]}
    rows, rej = [], []
    eval_prompts, cat = set(), []
    for line in (a.repo / "catalog" / "catalog.jsonl").read_text().splitlines():
        r = json.loads(line)
        if a.domain and r["domain"] != a.domain:
            continue
        cat.append(r)
    stats = Counter()
    for r in cat:
        if a.limit and stats["seen"] >= a.limit:
            break
        stats["seen"] += 1
        if r["sample_id"].split("/")[-1] in excluded:
            rej.append({"sample_id": r["sample_id"], "category": r["category"], "reason": "owner exclusion list (D-20261002-69 / -74)"})
            stats["excluded"] += 1
            continue
        card = load_payload(a.repo / r["path"]).get("training_card")
        if not card:
            continue
        if card.get("use") != "train":
            for m in card["messages"]:
                if m["role"] == "user":
                    eval_prompts.add(norm(m["content"]))
            continue
        out, err = transform_card(card, r["category"], a.answer_line)
        if err:
            rej.append({"sample_id": r["sample_id"], "category": r["category"], "reason": err})
            stats["rejected"] += 1
            continue
        users = [norm(m["content"]) for m in out["messages"] if m["role"] == "user"]
        trainer_domain = r["domain"]
        if trainer_domain == "teacher":          # teacher rows are domain-agnostic sample writers: strict-c-* / english-* categories
            trainer_domain = "strict_c" if r["category"].startswith("strict-c") else "english" if r["category"].startswith("english") else None
        elif trainer_domain == "judge":           # all judge rows are strict-C admission verdicts
            trainer_domain = "strict_c"
        if trainer_domain not in ("english", "strict_c", "smart_contract"):
            rej.append({"sample_id": r["sample_id"], "category": r["category"], "reason": "no trainer domain (english|strict_c|smart_contract)"})
            stats["rejected"] += 1
            continue
        rows.append({"sample_id": r["sample_id"], "domain": r["domain"], "trainer_domain": trainer_domain, "category": r["category"], "use": "train", **out, "_users": users})
        stats[out["format"]] += 1
    leaked = 0
    final = []
    for row in rows:
        if any(u in eval_prompts for u in row.pop("_users")):
            rej.append({"sample_id": row["sample_id"], "category": row["category"], "reason": "prompt also appears in an evaluation_only row"})
            leaked += 1
            continue
        final.append(row)
    body = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in final)
    (a.out / "rows.jsonl").write_text(body)
    (a.out / "rejected.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rej))
    man = {"rows": len(final), "rejected": len(rej), "leaked": leaked, "excluded_by_owner_lists": stats["excluded"], "formats": {k: v for k, v in stats.items() if k not in ("seen", "rejected", "excluded")},
           "rejected_reasons": dict(Counter(x["reason"] for x in rej)), "rows_sha256": hashlib.sha256(body.encode()).hexdigest(),
           "schema": "think-rows/1", "answer_line": bool(a.answer_line)}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps(man))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
