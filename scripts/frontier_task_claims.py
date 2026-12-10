"""Exact task claims in the existing call ledger, before model expenditure."""
from contextlib import closing
from pathlib import Path
import sqlite3
from cli_judge_receipt import digest


def claim_tasks(ledger, run, tasks):
    if not Path(ledger).is_file() or Path(ledger).is_symlink():
        raise ValueError('Existing regular call ledger required')
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 40:
        raise ValueError('Expected bounded task list')
    rows = []
    for task in tasks:
        if (task.get('domain') not in ('english', 'strict_c', 'teacher', 'judge') or task.get('partition') not in ('train', 'review')
                or not isinstance(task.get('id'), str) or not task['id']
                or not isinstance(task.get('instruction'), str) or not task['instruction'].strip()):
            raise ValueError('Explicit training task required')
        key = digest({'domain': task['domain'], 'instruction': task['instruction'].strip()})
        if task['partition'] == 'review':
            candidate_sha = task.get('historical_candidate_sha256', '')
            if (task.get('training_eligible') is not False or len(candidate_sha) != 64
                    or any(c not in '0123456789abcdef' for c in candidate_sha)):
                raise ValueError('Historical review requires candidate pin and no training eligibility')
            key = digest({'purpose': 'historical_review', 'domain': task['domain'],
                          'candidate_sha256': candidate_sha})
        rows.append((key, str(Path(run).absolute()), task['id'], digest(task)))
    if len({r[0] for r in rows}) != len(rows) or len({r[2] for r in rows}) != len(rows):
        raise ValueError('Duplicate task identity within batch')
    with closing(sqlite3.connect(ledger, timeout=30)) as db, db:
        db.execute('BEGIN IMMEDIATE')
        db.execute('CREATE TABLE IF NOT EXISTS frontier_task_claims (task_key TEXT PRIMARY KEY, run TEXT NOT NULL, task_id TEXT NOT NULL, task_sha TEXT NOT NULL, UNIQUE(run,task_id))')
        existing = db.execute('SELECT task_key,run,task_id,task_sha FROM frontier_task_claims WHERE run=?', (rows[0][1],)).fetchall()
        if existing:
            if set(existing) != set(rows):
                raise ValueError('Run task manifest changed')
            return {'claimed': len(rows), 'existing': True}
        db.executemany('INSERT INTO frontier_task_claims VALUES (?,?,?,?)', rows)
    return {'claimed': len(rows), 'existing': False}


def require_claim(ledger, run, task_id):
    if not Path(ledger).is_file() or Path(ledger).is_symlink():
        raise ValueError('Existing regular call ledger required')
    with closing(sqlite3.connect(f'file:{Path(ledger).absolute()}?mode=ro', uri=True)) as db:
        found = db.execute('SELECT 1 FROM frontier_task_claims WHERE run=? AND task_id=?',
                           (str(Path(run).absolute()), task_id)).fetchone()
    if found is None:
        raise ValueError('Task must be claimed before reserving calls')
