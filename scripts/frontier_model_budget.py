"""Model-scoped call accounting; uncapped models still retain every reservation."""
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
import sqlite3

import teacher_judge_workflow as shared

UNCAPPED_MODELS = frozenset({'sonnet', 'opus'})


def reserve_uncapped(role: str, model: str, work: Path) -> int:
    """Log an explicitly authorized Sonnet/Opus attempt without spending GPT slots."""
    if role not in ('teacher', 'judge') or model not in UNCAPPED_MODELS:
        raise ValueError('Unknown role or uncapped model')
    if shared.BUDGET_PATH.is_symlink() or not shared.BUDGET_PATH.is_file():
        raise ValueError('Existing regular call ledger required')
    with closing(sqlite3.connect(shared.BUDGET_PATH, timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS uncapped_calls ('
                   'number INTEGER PRIMARY KEY, role TEXT NOT NULL, model TEXT NOT NULL, '
                   'work TEXT UNIQUE NOT NULL, reserved_at TEXT NOT NULL)')
        cursor = db.execute('INSERT INTO uncapped_calls(role,model,work,reserved_at) VALUES (?,?,?,?)',
            (role, model, str(work.absolute()), datetime.now(timezone.utc).isoformat()))
        return cursor.lastrowid
