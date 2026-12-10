#!/usr/bin/env python3
"""In-distribution evaluation controls for the 13 exact-answer families (mwDev's audit, 2026-10-10).

The filed eval shares are deliberately harder and use unseen formats (an out-of-distribution test). This script builds, per family,
`N` extra evaluation rows drawn from the TRAIN generators at TRAIN difficulty with a new seed, excluding every train prompt, so a trained
model's in-distribution accuracy can be measured separately. Usage: make_indist_eval.py OUTROOT [N=40]; writes OUTROOT/train-<family>-1/
{train.jsonl (empty), eval.jsonl}. Filed evaluation-only, category <family>-indist."""
import importlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
N = int(sys.argv[2]) if len(sys.argv) > 2 else 40
OUT = sys.argv[1]
SEED_SHIFT = 5000


def run(name, family, train_call, indist_call):
    mod = importlib.import_module(name)
    seen = set()
    train_call(mod, seen)                       # regenerate the train prompts deterministically so they are excluded
    rows = indist_call(mod, seen)
    d = os.path.join(OUT, f"train-{family}-1")
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, "train.jsonl"), "w").close()
    open(os.path.join(d, "eval.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in rows))
    print(family, len(rows))


S = SEED_SHIFT
run("gen_stack_queue", "stack-queue", lambda m, s: m.build(20261500, m.TRAIN_WORDS, 600, 4, 8, s), lambda m, s: m.build(20261500 + S, m.TRAIN_WORDS, N, 4, 8, s))
run("gen_clock", "clock-arith", lambda m, s: m.build(20261600, 600, False, s), lambda m, s: m.build(20261600 + S, N, False, s))
run("gen_perm", "permutation-tracking", lambda m, s: m.build(20261610, m.TW, 600, 4, 6, 3, 6, s), lambda m, s: m.build(20261610 + S, m.TW, N, 4, 6, 3, 6, s))
run("gen_stredit", "string-edit", lambda m, s: m.build(20261620, m.TW, 600, 3, 5, s), lambda m, s: m.build(20261620 + S, m.TW, N, 3, 5, s))
run("gen_bitops", "bitops-8", lambda m, s: m.build(20261700, 600, False, s), lambda m, s: m.build(20261700 + S, N, False, s))
run("gen_roman", "roman-numerals", lambda m, s: m.build(20261710, 600, False, s), lambda m, s: m.build(20261710 + S, N, False, s))
run("gen_rle", "run-length", lambda m, s: m.build(20261720, 600, False, s), lambda m, s: m.build(20261720 + S, N, False, s))
run("gen_baseconv", "base-conversion", lambda m, s: m.build(20261800, 600, False, s), lambda m, s: m.build(20261800 + S, N, False, s))
run("gen_sortpass", "sort-passes", lambda m, s: m.build(20261810, 600, False, s), lambda m, s: m.build(20261810 + S, N, False, s))
run("gen_modular", "modular-arith", lambda m, s: m.build(20261820, 600, False, s), lambda m, s: m.build(20261820 + S, N, False, s))
run("gen_ledger", "ledger-balances", lambda m, s: m.build(20261900, m.TN, 600, False, s), lambda m, s: m.build(20261900 + S, m.TN, N, False, s))
run("gen_dates", "date-arith", lambda m, s: m.build(20261910, 600, False, s), lambda m, s: m.build(20261910 + S, N, False, s))
run("gen_slots", "meeting-slots", lambda m, s: m.build(20261920, 600, False, s), lambda m, s: m.build(20261920 + S, N, False, s))
