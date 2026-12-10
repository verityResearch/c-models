#!/usr/bin/env python3
"""DECISIONS.md sanity: unique IDs and fail-closed append-only checks.

Use ``--cached`` from pre-commit so staged rewrites are checked before HEAD
moves.  CI supplies ``--base`` with ``--require-base`` so a missing comparison
commit cannot silently retire append-only enforcement.
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

LEDGER = "docs/project/DECISIONS.md"
ID_RE = re.compile(r"^## (D-\d{8}-\d{2}) ")


def parse_ids(text: str) -> list:
    return [m.group(1) for line in text.splitlines() if (m := ID_RE.match(line))]


def duplicate_ids(ids: list) -> list:
    return sorted({i for i in ids if ids.count(i) > 1})


def removed_lines(diff_text: str) -> list:
    return [l for l in diff_text.splitlines()
            if l.startswith("-") and not l.startswith("---")]


def _git(args: list[str], *, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(args, text=True, capture_output=True)
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"{' '.join(args)} failed: {detail}")
    return result


def _revision_exists(revision: str) -> bool:
    return _git(
        ["git", "rev-parse", "--quiet", "--verify", f"{revision}^{{commit}}"],
        check=False,
    ).returncode == 0


def _ledger_at(revision: str) -> str:
    return _git(["git", "show", f"{revision}:{LEDGER}"]).stdout


def _cached_ledger() -> str:
    return _git(["git", "show", f":{LEDGER}"]).stdout


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument("--cached", action="store_true")
    modes.add_argument("--base", default=None)
    ap.add_argument("--head", default="HEAD")
    ap.add_argument("--require-base", action="store_true")
    args = ap.parse_args(argv)

    if args.require_base and args.base is None:
        print("ERROR --require-base requires --base")
        return 1
    try:
        if args.cached:
            ledger_text = _cached_ledger()
            diff = _git([
                "git", "diff", "--cached", "--unified=0", "--", LEDGER,
            ]).stdout
        elif args.base is not None:
            if not _revision_exists(args.base) or not _revision_exists(args.head):
                message = (
                    f"base/head unavailable: base={args.base!r}, "
                    f"head={args.head!r}")
                if args.require_base:
                    print(f"ERROR {message}; append-only check failed closed")
                    return 1
                print(f"WARN {message}; checking IDs without append-only diff")
                ledger = Path(LEDGER)
                if not ledger.exists():
                    print(f"ERROR {LEDGER} missing")
                    return 1
                ledger_text = ledger.read_text(encoding="utf-8")
                diff = ""
            else:
                ledger_text = _ledger_at(args.head)
                diff = _git([
                    "git", "diff", "--unified=0", args.base, args.head,
                    "--", LEDGER,
                ]).stdout
        else:
            ledger = Path(LEDGER)
            if not ledger.exists():
                print(f"ERROR {LEDGER} missing")
                return 1
            ledger_text = ledger.read_text(encoding="utf-8")
            diff = ""
    except RuntimeError as exc:
        print(f"ERROR decision-ledger check failed closed: {exc}")
        return 1

    ids = parse_ids(ledger_text)
    dupes = duplicate_ids(ids)
    if dupes:
        print(f"ERROR duplicate decision ids: {dupes}")
        return 1

    removed = removed_lines(diff)
    if removed:
        print("ERROR DECISIONS.md is append-only; to change course, append a "
              "new entry with 'Supersedes:'. Removed/modified lines:")
        for l in removed[:20]:
            print(" ", l)
        return 1
    print(f"DECISIONS.md ok ({len(ids)} entries)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
