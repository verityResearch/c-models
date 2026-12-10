#!/usr/bin/env python3
"""Deterministic claim checks for the strict-C coop judge (no LLM, no sandbox): reject rows whose own text is provably inconsistent
BEFORE any model or container time is spent, and cap near-identical template twins.

Each check reads {instruction, code, testbench, evidence} and returns a short reason or None. They encode defect classes the LLM
judges kept finding by reading (D-20261002-130 add.4): they are reject-only, never rescue a row, and are precision-checked against the
LLM verdicts (see tests/measure in the ledger addendum).

  claim_defect(row)  -> reason | None   (hard reject)
  twin_key(row)      -> str             (structural key: numbers/identifiers stripped; the caller caps members per key)
"""
from __future__ import annotations

import collections
import hashlib
import re

# "Distinct seeds/inputs ... distinct <result>" in one sentence, any verb in between ("yield", "select ... with", "set ... and yield" ...)
_CLAIM = re.compile(r"\b[Dd]istinct\s+(?:seeds?|inputs?|values?|x|arguments?|strings?)\b[^.;]{0,120}?\bdistinct\b")
# assert(f(<any literal or string>) == <expected token>)
_ASSERT = re.compile(r"assert\(\s*\w+\(\s*(.+?)\s*\)\s*==\s*(-?\w+)\s*\)")
_BANNED = re.compile(r"\bno\s+((?:[*/%]\s*)+)")


def _strip(code: str) -> str:
    """Remove comments and string/char literals so operator tests only see real code."""
    code = re.sub(r"/\*.*?\*/", " ", code, flags=re.S)
    code = re.sub(r"//[^\n]*", " ", code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    code = re.sub(r"'(?:\\.|[^'\\])+'", "' '", code)
    return re.sub(r"^\s*#.*$", " ", code, flags=re.M)


def claim_defect(row: dict) -> str | None:
    ins, code = row.get("instruction", "") or "", row.get("code", "") or ""
    tb, ev = row.get("testbench", "") or "", row.get("evidence", "") or ""
    c = _strip(code)
    # 1. "distinct seeds yield distinct X" contradicted by the row's own testbench (two seeds, same expected value)
    if _CLAIM.search(ev):
        by = collections.defaultdict(set)
        for arg, val in _ASSERT.findall(tb):
            by[val].add(arg)
        if any(len(s) > 1 for s in by.values()):
            return "evidence claims distinct seeds give distinct results, testbench has two seeds with the same value"
    # 2. instruction forbids operators the code uses ('no * / %' style constraints)
    m = _BANNED.search(ins)
    if m:
        banned = set(re.findall(r"[*/%]", m.group(1)))
        if "%" in banned and re.search(r"%", c):
            return "instruction bans %, code uses it"
        if "/" in banned and re.search(r"[\w)\]]\s*/\s*[\w(]", c):
            return "instruction bans /, code uses it"
        if "*" in banned and re.search(r"[\w)\]]\s*\*\s*\d", c):
            return "instruction bans *, code multiplies"
    # 3. evidence describes memory management / a clock the code does not have
    if re.search(r"\b(freed|leak|released)\b", ev, re.I) and not re.search(r"\b(malloc|calloc|realloc|free)\b", c):
        return "evidence describes freeing or a leak, code never allocates"
    if re.search(r"clock_gettime|CLOCK_MONOTONIC", ev) and not re.search(r"clock_gettime|CLOCK_MONOTONIC", c):
        return "evidence claims a clock reading, code reads none"
    # 4. evidence claims values lie in [0,N) and the code applies THE SAME modulus N straight to the (possibly negative) seed
    for n in set(re.findall(r"\[0,\s*(\d+)\)", ev)):
        if re.search(rf"\bseed\s*%\s*{n}\b", c) and not re.search(rf"\+\s*{n}\s*\)\s*%\s*{n}", c):
            return f"evidence claims a [0,{n}) range, code takes seed % {n} unfloored (negative seeds go negative)"
    return None


def twin_key(row: dict) -> str:
    """Structural fingerprint: same shape, different constants/identifiers -> same key."""
    code = _strip(row.get("code", "") or "")
    code = re.sub(r"\b\d+[uUlL]*\b", "N", code)
    code = re.sub(r"\b[A-Za-z_]\w*\b", lambda m: m.group(0) if m.group(0) in _KEYWORDS else "id", code)
    code = re.sub(r"\s+", " ", code).strip()
    ins = re.sub(r"\b\d+\b", "N", row.get("instruction", "") or "")
    ins = re.sub(r"\bf_\d+\b", "f", ins)
    return hashlib.sha1((code + "|" + re.sub(r"\s+", " ", ins)).encode()).hexdigest()[:16]


_KEYWORDS = {"int", "unsigned", "long", "short", "char", "void", "if", "else", "for", "while", "do", "return", "static", "const", "struct", "size_t",
             "uint8_t", "uint16_t", "uint32_t", "uint64_t", "int8_t", "int16_t", "int32_t", "int64_t", "sizeof", "NULL", "malloc", "calloc",
             "realloc", "free", "switch", "case", "break", "default", "typedef", "enum", "union", "volatile", "atomic_int", "include"}
