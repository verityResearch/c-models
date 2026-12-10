# english_families — exact-answer procedure families written by cmDev (2026-10-09)

Thirteen small generator + verifier pairs: stack-queue, clock-arith, permutation-tracking, string-edit, bitops-8, roman-numerals, run-length, base-conversion, sort-passes, modular-arith, ledger-balances, date-arith, meeting-slots.
Each `gen_*.py OUTDIR [train] [eval]` writes `train.jsonl` / `eval.jsonl` (prompt, answer, justification trace); the eval share uses a disjoint
vocabulary or harder variants (wording-disjoint holdout). Each `verify_*.py` re-implements the procedure independently (different code path:
`deque`, `datetime`, `itertools.groupby`, integer ops, digit tables) and re-derives every answer from the prompt text alone.
Filed as category `<family>` via `scripts/english_train_to_dump.py` (train training-eligible, eval evaluation-only; D-20261002-125).
Run from a scratch directory; paths inside the verifiers point at `/tmp/cmqwen-families/train-<family>-1/`.
