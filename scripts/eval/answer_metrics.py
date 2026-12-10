"""Additive answer metrics for think-* adapter evals (D-20261002-137). Nothing here redefines ok/ok_lenient of the live scorer
(/mnt/slate-data/training/eval_adapter.py, untracked); these are NEW fields computed from the same completion text.

  last_answer(txt)            -> value of the LAST `Answer|Verdict|Final:` line, single line (regex of the live scorer is greedy to \\Z and
                                 so fails on a trailing sentence, two answer lines, or spaces instead of underscores)
  label_key(s)                -> comparison key: lowercased, spaces/underscores unified, trailing punctuation stripped
  common_label(txt, vocab)    -> format-independent label: the last answer line when present, else the LAST vocab label occurring in the final
                                 600 chars (same rule for base and adapter, so base and adapter become comparable).
                                 CAVEAT: the vocabulary is the eval's distinct golds and exists only when there are <= 24 of them
                                 (closed-label evals such as en-wide13 / val-en390); on an open-vocabulary eval (en-wide54 has 71 distinct
                                 golds) there is no vocab, so ok_common degenerates to ok_last. An acc_common equal to acc_last means the
                                 fallback is inert, not that base and adapter are comparable; use --prime for those evals.
  set_equal(pred, gold)       -> comma-separated lists compared as sets (open-ended selector lists scored by exact string otherwise)
"""
import re

_ANS = re.compile(r"^[ \t]*(?:Answer|Verdict|Final)[ \t]*:[ \t]*(.*?)[ \t]*$", re.M | re.I)


def last_answer(txt):
    m = None
    for m in _ANS.finditer(txt or ""):
        pass
    return m.group(1) if m and m.group(1).strip() else None


def label_key(s):
    s = " ".join((s or "").replace("_", " ").split()).lower()
    return re.sub(r"[\s.`*]+$", "", re.sub(r"^[\s`*]+", "", s))


def common_label(txt, vocab=None):
    a = last_answer(txt)
    if a is not None:
        return label_key(a)
    if not vocab:
        return None
    tail = label_key((txt or "")[-600:])
    best, pos = None, -1
    for v in vocab:
        k = label_key(v)
        if not k:
            continue
        for m in re.finditer(r"(?<![a-z0-9])" + re.escape(k) + r"(?![a-z0-9])", tail):
            if m.start() >= pos:
                best, pos = k, m.start()
    return best


def set_equal(pred, gold):
    if pred is None or "," not in (gold or ""):
        return None
    p = {label_key(x) for x in pred.split(",") if x.strip()}
    g = {label_key(x) for x in gold.split(",") if x.strip()}
    return p == g


def closed_vocab(golds, limit=24):
    d = sorted({g for g in golds if g})
    return d if 0 < len(d) <= limit else None
