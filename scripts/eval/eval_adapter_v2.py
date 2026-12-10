#!/usr/bin/env python3
"""eval_adapter_v2: the live scorer's request/metrics UNCHANGED (ok, ok_lenient, has_answer_line, ...), plus additive fields and a prime flag.
  New row fields: pred_last, ok_last, pred_common, ok_common, ok_set (comma lists only). New aggregate fields: acc_last, acc_common, acc_set.
  --prime: prepend a format instruction to the system message so the BASE is asked for an `Answer:` line (the row set stays byte-identical).
Usage as the live scorer: eval_adapter_v2.py EVAL.jsonl BASE_URL KEYFILE OUT.json [--lora-id 0 --lora-scale 1.0] [--max-tokens 2048] [--threads 1] [--limit N] [--prime]"""
import argparse, collections as C, concurrent.futures as cf, json, re, sys, time, urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import answer_metrics as M

PRIME = ("Output format: finish with exactly one last line of the form `Answer: <value>` (for fixed labels use the label verbatim, e.g. "
         "`Answer: must_be_true`) and write nothing after it.")
ANS = re.compile(r"^(?:Answer|Verdict|Final):\s*(.+)\Z", re.M | re.S)  # live scorer's regex, kept verbatim for ok/ok_lenient
norm = lambda s: re.sub(r"[\s.]+$", "", " ".join(s.split()).lower())
ALTS = {"must_be_true", "must_be_false", "cannot_tell", "valid", "invalid", "satisfiable", "unsatisfiable", "admit", "reject", "request_repair", "compatible", "incompatible"}


def lenient(txt, gold):
    tail = txt[-400:].lower(); g = norm(gold)
    if not g or g not in tail: return False
    alts = ALTS - {g}
    return not any(re.search(r"\b" + re.escape(x) + r"\b", tail) for x in alts if x not in g and g not in x)


def primed(messages):
    out = [dict(m) for m in messages]
    if out and out[0].get("role") == "system":
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + PRIME
    else:
        out.insert(0, {"role": "system", "content": PRIME})
    return out


def score(r, txt, vocab):
    mm = ANS.search(txt); pred = mm.group(1) if mm else None
    strict = pred is not None and norm(pred) == norm(r["gold"]); len_ok = strict or (pred is None and lenient(txt, r["gold"]))
    last = M.last_answer(txt); common = M.common_label(txt, vocab); se = M.set_equal(last, r["gold"])
    return {"pred": pred, "ok": strict, "ok_lenient": len_ok, "has_answer_line": pred is not None, "pred_last": last,
            "ok_last": last is not None and M.label_key(last) == M.label_key(r["gold"]), "pred_common": common,
            "ok_common": common is not None and common == M.label_key(r["gold"]), "ok_set": se}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("eval"); ap.add_argument("url"); ap.add_argument("keyfile"); ap.add_argument("out")
    ap.add_argument("--lora-id", type=int, default=0); ap.add_argument("--lora-scale", type=float); ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--threads", type=int, default=1); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--model", default="x")
    ap.add_argument("--prime", action="store_true"); a = ap.parse_args()
    key = open(a.keyfile).read().strip(); rows = [json.loads(l) for l in open(a.eval)]
    if a.limit: rows = rows[:a.limit]
    vocab = M.closed_vocab([r["gold"] for r in rows])

    def one(r):
        body = {"model": a.model, "messages": primed(r["messages"]) if a.prime else r["messages"], "max_tokens": a.max_tokens, "temperature": 0, "seed": 1}
        if a.lora_scale is not None: body["lora"] = [{"id": a.lora_id, "scale": a.lora_scale}]
        req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer " + key})
        t = time.time()
        try: d = json.load(urllib.request.urlopen(req, timeout=900))
        except Exception as e: return {"id": r["id"], "error": str(e)[:200]}
        m = d["choices"][0]["message"]; txt = m.get("content") or ""; th = m.get("reasoning_content") or ""
        return {"id": r["id"], "set": r["set"], "category": r["category"], "gold": r["gold"], **score(r, txt, vocab), "has_think": bool(th.strip()),
                "completion_tokens": d["usage"]["completion_tokens"], "finish": d["choices"][0]["finish_reason"], "s": round(time.time() - t, 1)}
    with cf.ThreadPoolExecutor(a.threads) as ex: res = list(ex.map(one, rows))
    good = [x for x in res if "error" not in x]
    def rate(items, k):
        v = [x[k] for x in items if x.get(k) is not None]
        return round(sum(v) / len(v), 4) if v else None
    def agg(items):
        n = len(items)
        return {"n": n, "acc": rate(items, "ok"), "acc_lenient": rate(items, "ok_lenient"), "acc_last": rate(items, "ok_last"), "acc_common": rate(items, "ok_common"),
                "acc_set": rate(items, "ok_set"), "answer_line": rate(items, "has_answer_line"), "think": rate(items, "has_think"),
                "mean_tokens": round(sum(x["completion_tokens"] for x in items) / n, 1) if n else None, "truncated": sum(x["finish"] == "length" for x in items)}
    rep = {"config": vars(a) | {"keyfile": "<redacted>"}, "vocab": vocab, "errors": len(res) - len(good), "overall": agg(good),
           "by_set": {k: agg([x for x in good if x["set"] == k]) for k in sorted({x["set"] for x in good})},
           "by_category": {k: agg([x for x in good if x["category"] == k]) for k in sorted({x["category"] for x in good})}, "rows": res}
    json.dump(rep, open(a.out, "w"), indent=1); print(json.dumps({"overall": rep["overall"], "by_set": rep["by_set"], "errors": rep["errors"]}))


if __name__ == "__main__":
    main()
