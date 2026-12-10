#!/usr/bin/env python3
"""Build complete English-core and Strict-C structural dedupe identities."""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import signal
import sqlite3

from frontier_acceptance import domain_content_key


SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE candidate_keys (
  candidate_id TEXT PRIMARY KEY, domain TEXT NOT NULL, content_key TEXT NOT NULL,
  representative_id TEXT NOT NULL, is_representative INTEGER NOT NULL
  CHECK(is_representative IN (0,1)));
CREATE INDEX candidate_keys_content ON candidate_keys(content_key);
"""


def _strict_key(item):
    identity, raw = item
    from gem_pipeline.src_root_loader import activate_src_root
    activate_src_root("strict_c_pipeline")
    from src.verification.structural_dedup import candidate_structural_key, _digest
    candidate = json.loads(raw)

    class ParseDeadline(Exception):
        pass

    def expired(signum, frame):
        raise ParseDeadline("Strict-C structural parse deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 0.5)
    try:
        return identity, candidate_structural_key(candidate), False
    except ParseDeadline:
        return identity, _digest({"domain": "strict_c", "candidate": candidate}), True
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def _strict_rows(source):
    """Open the read connection in the pool feeder thread that consumes it."""
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as incoming:
        yield from incoming.execute(
            "SELECT id,candidate FROM candidates WHERE domain='strict_c' ORDER BY id")


def build(source: Path, output: Path, *, workers: int) -> dict:
    if output.exists() or output.is_symlink():
        raise ValueError("Fresh output database required")
    if not 1 <= workers <= 32:
        raise ValueError("workers must be from 1 through 32")
    source = source.resolve(strict=True)
    representatives = {}
    rows = Counter()
    aliases = Counter()
    parse_deadlines = 0
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as incoming, \
            sqlite3.connect(output) as catalog:
        catalog.execute("PRAGMA journal_mode=WAL")
        catalog.execute("PRAGMA synchronous=FULL")
        catalog.executescript(SCHEMA)

        def record(identity, domain, key):
            representative = representatives.setdefault(key, identity)
            is_representative = int(representative == identity)
            catalog.execute("INSERT INTO candidate_keys VALUES (?,?,?,?,?)",
                            (identity, domain, key, representative, is_representative))
            rows[domain] += 1
            aliases[domain] += 1 - is_representative
            if sum(rows.values()) % 10000 == 0:
                catalog.commit()

        for identity, raw in incoming.execute(
                "SELECT id,candidate FROM candidates WHERE domain='english' ORDER BY id"):
            candidate = json.loads(raw)
            record(identity, "english", domain_content_key(
                {"domain": "english", "candidate": candidate}))

        query = _strict_rows(source)
        if workers == 1:
            results = map(_strict_key, query)
            for identity, key, timed_out in results:
                parse_deadlines += int(timed_out)
                record(identity, "strict_c", key)
        else:
            context = multiprocessing.get_context("spawn")
            with context.Pool(workers) as pool:
                for identity, key, timed_out in pool.imap_unordered(
                        _strict_key, query, chunksize=16):
                    parse_deadlines += int(timed_out)
                    record(identity, "strict_c", key)

        result = {
            "schema_version": 2,
            "key_version": "domain-dedupe-v2",
            "source": str(source),
            "workers": workers,
            "rows_by_domain": dict(sorted(rows.items())),
            "aliases_by_domain": dict(sorted(aliases.items())),
            "strict_c_parse_deadlines": parse_deadlines,
            "representatives_by_domain": {
                domain: rows[domain] - aliases[domain] for domain in sorted(rows)},
            "scope": ("English core-v1 plus Strict-C pycparser-2.23 structural keys; "
                      "unsupported Strict-C inputs retain exact candidate identity."),
        }
        catalog.executemany("INSERT INTO metadata VALUES (?,?)",
                            ((key, json.dumps(value, sort_keys=True))
                             for key, value in result.items()))
        catalog.commit()
        if catalog.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Output catalog failed SQLite quick_check")
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = build(args.source, args.output, workers=args.workers)
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
