#!/usr/bin/env python3
"""Docs integrity checker for c-models.

Checks the curated docs (NOT generated reports):
  A. Every relative markdown link under the curated doc trees resolves.
  B. Every curated doc is reachable from docs/project/INDEX.md
     (linked directly, or lives under a directory INDEX links).
  C. Every curated doc carries a status header within its first 10 lines:
         > Status: <current|doctrine|historical|deprecated> (verified YYYY-MM-DD)
     `current`/`doctrine` docs older than --stale-days produce warnings.

Exit 1 on errors; warnings alone exit 0.
"""
import argparse
import datetime
import json
import re
import sys
from pathlib import Path

CURATED_GLOBS = [
    "docs/project/*.md",
    "docs/project/monuments/*.md",
    "docs/reference/*.md",
    "docs/reference/catalog/*.md",
    "docs/reference/playbooks/*.md",
    "docs/operations/*.md",
    "docs/development/*.md",
    "docs/roadmap/*.md",
]
# Link resolution is checked more broadly (includes track folders), but still
# excludes generated material (reports/, superpowers/, codex_resume session logs).
LINK_SCAN_DIRS = [
    "docs/project",
    "docs/reference",
    "docs/operations",
    "docs/development",
    "docs/roadmap",
]
LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")
STATUS_RE = re.compile(
    r"^> Status: (current|doctrine|historical|deprecated) "
    r"\(verified (\d{4}-\d{2}-\d{2})\)\s*$"
)
RESUME_STATE = Path("docs/operations/codex_resume/PIPELINE_STATE.json")


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def check_resume_state(root: Path, errors: list[str]) -> None:
    """Reject malformed or ambiguous machine-readable resume state."""

    path = root / RESUME_STATE
    try:
        payload = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"non-finite JSON value: {value}")
            ),
        )
        if type(payload) is not dict:
            raise ValueError("top-level value is not an object")
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
        errors.append(f"invalid resume state: {RESUME_STATE}: {exc}")


def curated_files(root: Path) -> list[Path]:
    return sorted({p for g in CURATED_GLOBS for p in root.glob(g)})


def link_targets(md: Path):
    text = md.read_text(encoding="utf-8", errors="replace")
    for m in LINK_RE.finditer(text):
        target = m.group(1).split()[0].split("#")[0]
        if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        yield target


def resolve_doc_target(root: Path, base: Path, target: str) -> Path:
    return (root / target.lstrip("/")) if target.startswith("/") else (base / target)


def check_links(root: Path, errors: list) -> None:
    for d in LINK_SCAN_DIRS:
        base = root / d
        if not base.is_dir():
            continue
        for md in sorted(base.rglob("*.md")):
            for t in link_targets(md):
                resolved = resolve_doc_target(root, md.parent, t)
                if not resolved.exists():
                    errors.append(f"broken link: {md.relative_to(root)} -> {t}")


def check_index(root: Path, files: list, errors: list) -> None:
    index = root / "docs/project/INDEX.md"
    if not index.exists():
        errors.append("missing docs/project/INDEX.md")
        return
    covered = {resolve_doc_target(root, index.parent, t).resolve()
               for t in link_targets(index)}
    for f in files:
        r = f.resolve()
        if r == index.resolve():
            continue
        if r in covered or any(str(r).startswith(str(c) + "/") for c in covered):
            continue
        errors.append(f"not reachable from INDEX.md: {f.relative_to(root)}")


def check_status(files: list, today: datetime.date, stale_days: int,
                 errors: list, warnings: list, root=None) -> None:
    for f in files:
        head = f.read_text(encoding="utf-8", errors="replace").splitlines()[:10]
        match = None
        for line in head:
            match = STATUS_RE.match(line)
            if match:
                break
        if not match:
            rel = f.relative_to(root) if root else f
            errors.append(f"missing status header: {rel}")
            continue
        kind, date_s = match.group(1), match.group(2)
        if kind in ("current", "doctrine"):
            age = (today - datetime.date.fromisoformat(date_s)).days
            if age > stale_days:
                rel = f.relative_to(root) if root else f
                warnings.append(f"stale ({age}d, verify or demote to historical): {rel}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--today", default=None, help="YYYY-MM-DD override (for tests)")
    ap.add_argument("--stale-days", type=int, default=90)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()
    today = (datetime.date.fromisoformat(args.today)
             if args.today else datetime.date.today())

    errors, warnings = [], []
    files = curated_files(root)
    check_links(root, errors)
    check_index(root, files, errors)
    check_status(files, today, args.stale_days, errors, warnings, root)
    check_resume_state(root, errors)

    for w in warnings:
        print(f"WARN {w}")
    for e in errors:
        print(f"ERROR {e}")
    print(f"{len(files)} curated docs, {len(errors)} errors, {len(warnings)} warnings")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
