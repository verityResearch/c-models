#!/usr/bin/env python3
"""PreToolUse hook: block Edit/Write to governance artifacts.

Exit 2 + stderr = block (Claude sees the reason). Exit 0 = allow.
Fail-open on any parsing problem — a broken hook must not brick the session.
Deliberate edits: record a DECISIONS.md entry, then re-run the edit with
CMODELS_ALLOW_PROTECTED=1.
"""
import json
import os
import sys
from pathlib import Path

PROTECTED_PREFIXES = ("archive/", "docs/project/monuments/", "/home/user/.claude/plugins/","/home/user/.codex/plugins")
PROTECTED_FILES = ("docs/project/DOXASTELE.json","/home/user/c-models/scripts/hooks/protect_paths.py")
REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    if os.environ.get("CMODELS_ALLOW_PROTECTED") == "1":
        return 0
    try:
        data = json.load(sys.stdin)
        file_path = (data.get("tool_input") or {}).get("file_path") or ""
        if not file_path:
            return 0
        rel = str(Path(file_path).resolve().relative_to(REPO_ROOT))
    except Exception:
        return 0
    if rel.startswith(PROTECTED_PREFIXES) or rel in PROTECTED_FILES:
        print(
            f"BLOCKED: {rel} is a protected governance artifact "
            "(monuments/DOXASTELE/archive are append-never surfaces). "
            "If this edit is deliberate: append a docs/project/DECISIONS.md "
            "entry first, then retry with CMODELS_ALLOW_PROTECTED=1.",
            file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
