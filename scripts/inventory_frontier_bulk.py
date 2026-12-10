"""Inventory historical JSONL without judging, repairing, or assigning eligibility."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from audit_frontier_sources import strict_json
from prepare_frontier_history import project_candidate


def encoded(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'))


def inventory(roots, output):
    """Preserve file/row provenance in a fresh private, disk-backed exact index."""
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    database = sqlite3.connect(output / 'inventory.sqlite3')
    database.executescript('''
        CREATE TABLE candidates (id TEXT PRIMARY KEY, domain TEXT, candidate TEXT);
        CREATE TABLE origins (candidate_id TEXT, path TEXT, line INTEGER, row_sha256 TEXT);
        CREATE TABLE files (path TEXT PRIMARY KEY, domain TEXT, sha256 TEXT, bytes INTEGER,
                            rows INTEGER, issues TEXT);
    ''')
    files, totals = [], Counter()
    try:
        for domain, root in roots:
            root = Path(root).resolve(strict=True)
            for path in sorted(root.rglob('*.jsonl')):
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError(f'Symlink source not supported: {path}')
                before = path.stat()
                digest, rows, size, issues = hashlib.sha256(), 0, 0, Counter()
                with path.open('rb') as stream:
                    for number, raw in enumerate(stream, 1):
                        digest.update(raw)
                        size += len(raw)
                        if not raw.strip():
                            issues['blank'] += 1
                            continue
                        rows += 1
                        try:
                            source = strict_json(raw)
                            if not isinstance(source, dict):
                                raise ValueError('Not an object')
                        except (ValueError, UnicodeError):
                            issues['malformed_or_nonobject'] += 1
                            continue
                        try:
                            candidate, _ = project_candidate(domain, source)
                        except (ValueError, TypeError, KeyError):
                            issues['unprojectable_object'] += 1
                            continue
                        identity = hashlib.sha256(encoded({'domain': domain,
                            'candidate': candidate}).encode()).hexdigest()
                        database.execute('INSERT OR IGNORE INTO candidates VALUES (?,?,?)',
                                         (identity, domain, encoded(candidate)))
                        database.execute('INSERT INTO origins VALUES (?,?,?,?)',
                            (identity, str(path), number, hashlib.sha256(raw.rstrip(b'\r\n')).hexdigest()))
                        issues['projected_occurrences'] += 1
                after = path.stat()
                if (before.st_ino, before.st_size, before.st_mtime_ns) != (after.st_ino, after.st_size, after.st_mtime_ns):
                    raise ValueError(f'Source changed while reading: {path}')
                record = {'path': str(path), 'domain': domain, 'sha256': digest.hexdigest(),
                          'bytes': size, 'rows': rows, 'issues': dict(issues)}
                database.execute('INSERT INTO files VALUES (?,?,?,?,?,?)',
                    (str(path), domain, record['sha256'], size, rows, encoded(dict(issues))))
                database.commit()
                files.append(record)
                totals.update(issues)
        counts = dict(database.execute('SELECT domain, count(*) FROM candidates GROUP BY domain'))
        report = {'schema_version': 1, 'status': 'inventory_only', 'files': files,
                  'totals': dict(totals), 'unique_projected_candidates': counts,
                  'projected_judge_call_upper_bound': sum(2*((n+3)//4) for n in counts.values()),
                  'budget_scope': 'Projected rows only; excludes unresolved schemas, repairs and retries.',
                  'scope': 'Exact content only; no semantic dedup or shape/domain verification.',
                  'training_eligible': False,
                  'next_action': 'Review unprojectable schemas, exposure and splits before selecting bounded replay shards.'}
        (output / 'manifest.json').write_text(json.dumps(report, indent=2, sort_keys=True)+'\n')
        return report
    finally:
        database.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', nargs=2, action='append', required=True, metavar=('DOMAIN', 'PATH'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if any(domain not in ('english', 'strict_c') for domain, _ in args.root):
        parser.error('Domains must be english or strict_c')
    report = inventory(args.root, args.output)
    print(encoded({key: value for key, value in report.items() if key != 'files'}))


if __name__ == '__main__':
    main()
