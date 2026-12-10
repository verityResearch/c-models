#!/usr/bin/env python3
"""Apply envelope-aware English deduplication to a stopped historical queue."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sqlite3

from frontier_acceptance import ENGLISH_FAMILY_KEY_VERSION, domain_family_key


def migrate(database: Path, *, apply: bool) -> dict:
    with sqlite3.connect(database) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA synchronous=FULL")
        jobs = connection.execute(
            "SELECT number,inventory,phase FROM jobs ORDER BY number").fetchall()
        representatives = {}
        aliases = []
        updates = []
        deleted_jobs = []
        counts = Counter()
        for job in jobs:
            inventory = json.loads(job["inventory"])
            retained = []
            for record in inventory.get("records", []):
                if record["domain"] != "english":
                    retained.append(record)
                    continue
                key = domain_family_key(record)
                representative = representatives.get(key)
                if representative is None:
                    representatives[key] = record["id"]
                    retained.append(record)
                    continue
                aliases.append((record["id"], key, representative,
                                json.dumps(record, sort_keys=True, separators=(",", ":"))))
                counts[job["phase"]] += 1
                if job["phase"] != "queued":
                    retained.append(record)
            if job["phase"] == "queued" and len(retained) != len(inventory.get("records", [])):
                if retained:
                    removed = len(inventory["records"]) - len(retained)
                    inventory["records"] = retained
                    inventory["mechanical_duplicates_removed"] = (
                        inventory.get("mechanical_duplicates_removed", 0)
                        + removed)
                    updates.append((json.dumps(inventory, sort_keys=True, separators=(",", ":")),
                                    job["number"]))
                else:
                    deleted_jobs.append(job["number"])
        result = {
            "schema_version": 1,
            "key_version": ENGLISH_FAMILY_KEY_VERSION,
            "jobs_examined": len(jobs),
            "aliases": len(aliases),
            "aliases_by_phase": dict(sorted(counts.items())),
            "queued_records_removed": counts["queued"],
            "queued_jobs_deleted": len(deleted_jobs),
            "applied": apply,
        }
        if not apply:
            return result
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("CREATE TABLE IF NOT EXISTS dedupe_aliases ("
                           "id TEXT PRIMARY KEY, content_key TEXT NOT NULL, "
                           "representative_id TEXT NOT NULL, record TEXT NOT NULL)")
        connection.executemany("INSERT OR REPLACE INTO dedupe_aliases VALUES (?,?,?,?)",
                               aliases)
        connection.executemany("UPDATE jobs SET inventory=? WHERE number=?", updates)
        connection.executemany("DELETE FROM jobs WHERE number=?",
                               ((number,) for number in deleted_jobs))
        connection.commit()
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    result = migrate(args.database.resolve(strict=True), apply=args.apply)
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    if args.report:
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
