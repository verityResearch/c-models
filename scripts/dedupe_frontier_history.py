#!/usr/bin/env python3
"""Build a lossless dedupe catalog for the complete historical JSONL inventory."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3

from frontier_acceptance import ENGLISH_CORE_KEY_VERSION, domain_family_key


SCHEMA = """
CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE candidate_keys (
  candidate_id TEXT PRIMARY KEY, domain TEXT NOT NULL, content_key TEXT NOT NULL,
  representative_id TEXT NOT NULL, is_representative INTEGER NOT NULL CHECK(is_representative IN (0,1)));
CREATE INDEX candidate_keys_content ON candidate_keys(content_key);
CREATE TABLE raw_representatives (
  row_sha256 TEXT PRIMARY KEY, domain TEXT NOT NULL, path TEXT NOT NULL, line INTEGER NOT NULL);
CREATE TABLE raw_aliases (
  path TEXT NOT NULL, line INTEGER NOT NULL, domain TEXT NOT NULL, row_sha256 TEXT NOT NULL,
  representative_path TEXT NOT NULL, representative_line INTEGER NOT NULL,
  PRIMARY KEY(path,line));
CREATE INDEX raw_aliases_sha ON raw_aliases(row_sha256);
"""


def build(source: Path, output: Path) -> dict:
    if output.exists() or output.is_symlink():
        raise ValueError("Fresh output database required")
    source = source.resolve(strict=True)
    with sqlite3.connect(f"file:{source}?mode=ro", uri=True) as incoming, \
            sqlite3.connect(output) as catalog:
        catalog.execute("PRAGMA journal_mode=WAL")
        catalog.execute("PRAGMA synchronous=FULL")
        catalog.executescript(SCHEMA)
        representatives = {}
        projected = Counter()
        aliases = Counter()
        for identity, domain, raw in incoming.execute(
                "SELECT id,domain,candidate FROM candidates ORDER BY id"):
            candidate = json.loads(raw)
            key = domain_family_key({"domain": domain, "candidate": candidate})
            representative = representatives.setdefault(key, identity)
            is_representative = int(representative == identity)
            catalog.execute("INSERT INTO candidate_keys VALUES (?,?,?,?,?)",
                            (identity, domain, key, representative, is_representative))
            projected[domain] += 1
            aliases[domain] += 1 - is_representative
        catalog.commit()

        raw_rows = raw_aliases = 0
        raw_unique = Counter()
        for path_text, domain, expected_hash, expected_rows in incoming.execute(
                "SELECT path,domain,sha256,rows FROM files ORDER BY path"):
            path = Path(path_text)
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing or unsafe source file: {path}")
            digest = hashlib.sha256()
            observed_rows = 0
            with path.open("rb") as stream:
                for line_number, raw_line in enumerate(stream, 1):
                    digest.update(raw_line)
                    payload = raw_line.rstrip(b"\r\n")
                    if not payload.strip():
                        continue
                    value = json.loads(payload)
                    if not isinstance(value, dict):
                        raise ValueError(f"Expected object at {path}:{line_number}")
                    observed_rows += 1
                    raw_rows += 1
                    row_hash = hashlib.sha256(payload).hexdigest()
                    representative = catalog.execute(
                        "SELECT path,line FROM raw_representatives WHERE row_sha256=?",
                        (row_hash,)).fetchone()
                    if representative is None:
                        catalog.execute("INSERT INTO raw_representatives VALUES (?,?,?,?)",
                                        (row_hash, domain, path_text, line_number))
                        raw_unique[domain] += 1
                    else:
                        catalog.execute("INSERT INTO raw_aliases VALUES (?,?,?,?,?,?)",
                                        (path_text, line_number, domain, row_hash,
                                         representative[0], representative[1]))
                        raw_aliases += 1
                    if raw_rows % 10000 == 0:
                        catalog.commit()
            if digest.hexdigest() != expected_hash or observed_rows != expected_rows:
                raise ValueError(f"Source changed during cataloging: {path}")
        result = {
            "schema_version": 1,
        "key_version": ENGLISH_CORE_KEY_VERSION,
            "source": str(source),
            "projected_candidates": sum(projected.values()),
            "projected_by_domain": dict(sorted(projected.items())),
            "projected_aliases_by_domain": dict(sorted(aliases.items())),
            "projected_representatives": sum(projected.values()) - sum(aliases.values()),
            "raw_rows": raw_rows,
            "raw_representatives_by_domain": dict(sorted(raw_unique.items())),
            "raw_aliases": raw_aliases,
            "scope": "All source objects indexed; English projected candidates use matched-envelope core identity, Strict-C projected candidates remain exact, and all raw rows use exact bytes.",
        }
        catalog.executemany("INSERT INTO metadata VALUES (?,?)",
                            ((key, json.dumps(value, sort_keys=True)) for key, value in result.items()))
        catalog.commit()
        if catalog.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Output catalog failed SQLite quick_check")
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = build(args.source, args.output)
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
