#!/usr/bin/env python3
"""Pre-judge cross-corpus dedupe for Strict-C candidates (Tier0, stdlib only).

Drops candidates that already exist in any reference corpus before judging or
inference. Identity reuses ``sample_key_from_quad`` (admission dedup key over
instruction/code/testbench) plus a SHA-256 of the stripped code, so both exact
quad repeats and code-only repeats (e.g. converted ``<thought>`` rows, which no
longer carry the testbench) are caught.

Corpora:
  --verified-dir   strict_c_pipeline/data/verified (*.json / *.jsonl): quadruplet
                   rows and converted rows whose text holds ``<thought>...``.
  --prior-glob     prior batch candidates/judged.json files (glob, repeatable).
  --accepted-git   bare git repo of the owner-signed accepted corpus; read
                   read-only via ``git --git-dir=<repo> show HEAD:current/samples.jsonl``
                   (example: ~/localSQL/accepted.git). Never copied to disk.

Emits the filtered candidates and a JSON receipt with per-corpus hit counts.
Fails closed: unreadable corpora or malformed rows abort with exit 2.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Set, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from admit_output_candidates import item_quad, sample_key_from_quad  # noqa: E402
from dedupe_identity import canonical_json  # noqa: E402
from cmsamples_index import load_index  # noqa: E402

RECEIPT_SCHEMA = "strict-c-pre-judge-dedupe-receipt-v1"
_FENCE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.S)

Index = Tuple[Set[str], Set[str], int]


class DedupeError(RuntimeError):
    pass


def code_sha(code: str) -> str:
    if not isinstance(code, str):
        raise DedupeError(f"code must be str, got {type(code).__name__}")
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def _row_text(row: Dict[str, Any]) -> Optional[str]:
    for field in ("text", "output", "response", "completion"):
        v = row.get(field)
        if isinstance(v, str) and "<thought>" in v:
            return v
    msgs = row.get("messages")
    if isinstance(msgs, list):
        for m in reversed(msgs):
            if (isinstance(m, dict) and isinstance(m.get("content"), str)
                    and "<thought>" in m["content"]):
                return m["content"]
    return None


def thought_row_code(text: str) -> Optional[str]:
    """Extract the code payload that follows ``</thought>`` in a converted row."""
    tail = text.split("</thought>", 1)[1] if "</thought>" in text else ""
    m = _FENCE.search(tail)
    code = m.group(1) if m else tail
    return code if code.strip() else None


def row_keys(row: Any) -> Tuple[Optional[str], Optional[str]]:
    """Return (dedup key, code sha) for a corpus row; either may be None."""
    if not isinstance(row, dict):
        raise DedupeError(f"corpus row must be an object, got {type(row).__name__}")
    text = _row_text(row)
    if text is not None and "quadruplet" not in row and "code" not in row:
        code = thought_row_code(text)
        return None, (code_sha(code) if code else None)
    try:
        quad = item_quad(row)
        key = sample_key_from_quad(quad)
    except ValueError as exc:
        raise DedupeError(str(exc)) from exc
    code = quad.get("code", "")
    return key, (code_sha(code) if code.strip() else None)


def _iter_json_text(text: str, origin: str) -> Iterator[Any]:
    if not text.strip():
        return
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, list):
        yield from data
        return
    if isinstance(data, dict):
        for k in ("candidates", "samples", "items", "judged"):
            if isinstance(data.get(k), list):
                yield from data[k]
                return
        yield data
        return
    for n, line in enumerate(text.splitlines(), 1):
        if line.strip():
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise DedupeError(f"{origin}:{n}: invalid JSON: {exc}") from exc


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise DedupeError(f"cannot read {path}: {exc}") from exc


def verified_rows(root: Path) -> Iterator[Any]:
    if not root.is_dir():
        raise DedupeError(f"verified dir not found: {root}")
    for p in sorted(list(root.rglob("*.json")) + list(root.rglob("*.jsonl"))):
        yield from _iter_json_text(_read(p), str(p))


def prior_rows(patterns: Iterable[str]) -> Iterator[Any]:
    for pat in patterns:
        matches = sorted(glob.glob(os.path.expanduser(pat), recursive=True))
        if not matches:
            raise DedupeError(f"prior glob matched nothing: {pat}")
        for m in matches:
            yield from _iter_json_text(_read(Path(m)), m)


def accepted_rows(git_dir: str,
                  ref_path: str = "HEAD:current/samples.jsonl") -> Iterator[Any]:
    """Stream the accepted corpus from a bare repo; read-only, no disk copy."""
    proc = subprocess.run(
        ["git", f"--git-dir={os.path.expanduser(git_dir)}", "show", ref_path],
        capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise DedupeError(f"git show {ref_path} failed: {proc.stderr.strip()}")
    yield from _iter_json_text(proc.stdout, f"{git_dir}:{ref_path}")


def build_index(rows: Iterable[Any]) -> Index:
    keys: Set[str] = set()
    codes: Set[str] = set()
    n = 0
    for row in rows:
        n += 1
        k, c = row_keys(row)
        if k:
            keys.add(k)
        if c:
            codes.add(c)
    return keys, codes, n


def dedupe(candidates: List[Any],
           corpora: Dict[str, Index]) -> Tuple[List[Any], Dict[str, Any]]:
    kept: List[Any] = []
    seen_k: Set[str] = set()
    seen_c: Set[str] = set()
    hits = {name: {"rows": idx[2], "key_hits": 0, "code_hits": 0, "dropped": 0}
            for name, idx in corpora.items()}
    intra = 0
    for cand in candidates:
        k, c = row_keys(cand)
        hit_any = False
        for name, (keys, codes, _) in corpora.items():
            kh = k is not None and k in keys
            ch = c is not None and c in codes
            hits[name]["key_hits"] += int(kh)
            hits[name]["code_hits"] += int(ch)
            if kh or ch:
                hits[name]["dropped"] += 1
                hit_any = True
        if hit_any:
            continue
        if (k and k in seen_k) or (c and c in seen_c):
            intra += 1
            continue
        if k:
            seen_k.add(k)
        if c:
            seen_c.add(c)
        kept.append(cand)
    receipt = {
        "schema": RECEIPT_SCHEMA,
        "candidates_in": len(candidates),
        "candidates_out": len(kept),
        "intra_batch_duplicates": intra,
        "corpora": hits,
    }
    return kept, receipt


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Pre-judge cross-corpus dedupe.")
    ap.add_argument("--candidates", required=True, help="candidates JSON/JSONL")
    ap.add_argument("--out", required=True, help="filtered candidates JSONL")
    ap.add_argument("--receipt", required=True, help="JSON receipt path")
    ap.add_argument("--verified-dir", help="e.g. strict_c_pipeline/data/verified")
    ap.add_argument("--prior-glob", action="append", default=[],
                    help="e.g. 'runs/*/judged.json' (repeatable)")
    ap.add_argument("--accepted-git",
                    help="bare repo, example: ~/localSQL/accepted.git")
    ap.add_argument('--cmsamples', help='cmSamples clone (catalog/catalog.jsonl)')
    args = ap.parse_args(argv)
    try:
        corpora: Dict[str, Index] = {}
        if args.verified_dir:
            corpora["verified"] = build_index(verified_rows(Path(args.verified_dir)))
        if args.prior_glob:
            corpora["prior_batches"] = build_index(prior_rows(args.prior_glob))
        if args.accepted_git:
            corpora["accepted"] = build_index(accepted_rows(args.accepted_git))
        if args.cmsamples:
            cm = load_index(Path(args.cmsamples))
            corpora['cmsamples'] = (set(cm.content_keys), set(), len(cm.rows))
        if not corpora:
            raise DedupeError("no reference corpus given; refusing pass-through")
        cpath = Path(args.candidates)
        candidates = list(_iter_json_text(_read(cpath), str(cpath)))
        kept, receipt = dedupe(candidates, corpora)
    except DedupeError as exc:
        print(f"dedupe_candidates: FAIL: {exc}", file=sys.stderr)
        return 2
    body = "".join(json.dumps(c, ensure_ascii=False) + "\n"
                   for c in kept).encode("utf-8")
    _atomic_write(Path(args.out), body)
    receipt["candidates_sha256"] = hashlib.sha256(cpath.read_bytes()).hexdigest()
    receipt["out_sha256"] = hashlib.sha256(body).hexdigest()
    _atomic_write(Path(args.receipt), canonical_json(receipt) + b"\n")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
