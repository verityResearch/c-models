#!/usr/bin/env python3
"""self_distill_sample: English recipe option A (D-20261002-154). Rejection-sample the UNTRAINED base on the prompts of a think-* train set.

For each source row: ask the base (llama-server, no LoRA, `Answer:` format primer as in eval_adapter_v2 --prime) for a reasoning + answer,
keep it only if it finished normally, has a think block, ends in an answer line equal to the row's gold (the source row's last answer line),
and fits the trainer context (--max-tokens). Kept rows are written in the source row's format with the base's own reasoning as the target,
so the SFT targets are base-length and in-distribution. Resumable: ids already in --out or --rejects are skipped.
Usage: self_distill_sample.py SRC.jsonl URL OUT.jsonl REJECTS.jsonl [--threads 4] [--max-tokens 1900] [--limit N] [--temperature 0.6]"""
import argparse, concurrent.futures as cf, json, sys, threading, time, urllib.request
from pathlib import Path
sys.path[:0] = [str(Path(__file__).resolve().parent / "eval"), str(Path(__file__).resolve().parent)]
import answer_metrics as M
from eval_adapter_v2 import primed


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("url"); ap.add_argument("out"); ap.add_argument("rejects")
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--max-tokens", type=int, default=1900); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.6); ap.add_argument("--top-p", type=float, default=0.95); ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.src)]
    if a.limit: rows = rows[:a.limit]
    vocab = {}  # per-category label set from the source golds: the training prompts do not name the labels, the base cannot guess them
    for r in rows:
        g = M.last_answer(r["messages"][-1]["content"])
        if g: vocab.setdefault(r["category"], set()).add(M.label_key(g).replace(" ", "_"))
    done = set()
    for p in (a.out, a.rejects):
        if Path(p).exists(): done |= {json.loads(l)["id"] for l in open(p) if l.strip()}
    todo = [r for r in rows if r["id"] not in done]; lock = threading.Lock(); t0 = time.time(); n = [0, 0]
    fo, fr = open(a.out, "a"), open(a.rejects, "a")

    def one(r):
        gold = M.last_answer(r["messages"][-1]["content"]); msgs = primed(r["messages"][:-1]); v = sorted(vocab.get(r["category"], ()))
        if 0 < len(v) <= 8: msgs[0]["content"] += " The answer must be exactly one of: " + ", ".join(v) + "."
        body = {"model": "x", "messages": msgs, "max_tokens": a.max_tokens, "temperature": a.temperature, "top_p": a.top_p, "seed": a.seed}
        req = urllib.request.Request(a.url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json", "Authorization": "Bearer x"})
        try: d = json.load(urllib.request.urlopen(req, timeout=1800))
        except Exception as e: return r, "error:" + str(e)[:100], None, 0, (None, None)
        ch = d["choices"][0]; m = ch["message"]; txt = (m.get("content") or "").strip(); th = (m.get("reasoning_content") or "").strip()
        pred = M.last_answer(txt); tok = d["usage"]["completion_tokens"]
        if ch["finish_reason"] != "stop": why = "length"
        elif not th: why = "no_think"
        elif gold is None or pred is None: why = "no_answer_line"
        elif M.label_key(pred) != M.label_key(gold): why = "wrong"
        else: why = None
        return r, why, "<think>\n" + th + "\n</think>\n" + txt, tok, (gold, pred)

    def finish(res):
        r, why, target, tok, gp = res
        with lock:
            if why is None:
                row = dict(r); row["messages"] = r["messages"][:-1] + [{"role": "assistant", "content": target}]
                row["self_distilled"] = {"completion_tokens": tok, "temperature": a.temperature, "seed": a.seed}
                fo.write(json.dumps(row, ensure_ascii=False) + "\n"); fo.flush(); n[0] += 1
            else:
                fr.write(json.dumps({"id": r["id"], "category": r["category"], "why": why, "tokens": tok, "gold": gp[0], "pred": gp[1]}) + "\n"); fr.flush(); n[1] += 1
            if (n[0] + n[1]) % 25 == 0: print(f"{n[0]} kept / {n[1]} rejected of {len(todo)} in {int(time.time() - t0)}s", flush=True)

    with cf.ThreadPoolExecutor(a.threads) as ex:
        for f in cf.as_completed([ex.submit(one, r) for r in todo]): finish(f.result())
    print(json.dumps({"kept": n[0], "rejected": n[1], "seconds": int(time.time() - t0)}))


if __name__ == "__main__":
    main()
