#!/usr/bin/env python3
"""Build a restore-manifest.json from an aimp SQLite archive without restoring blobs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sqlite3
import time


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("database", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("--import-id", type=int, default=1)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    database = args.database.expanduser().resolve()
    runtime = args.runtime.expanduser().resolve()
    output = (args.output or runtime / "restore-manifest.json").expanduser().resolve()
    with sqlite3.connect(database) as db:
        version = db.execute("SELECT max(schema_version) FROM archive_schema").fetchone()[0]
        row = db.execute(
            "SELECT instance_root, format FROM imports WHERE import_id = ?", (args.import_id,)
        ).fetchone()
        if row is None:
            raise SystemExit(f"unknown import_id: {args.import_id}")
        primary_root, archive_format = row
        source_roots = [r[0] for r in db.execute(
            "SELECT DISTINCT source_root FROM instance_files WHERE import_id = ? ORDER BY source_root",
            (args.import_id,),
        )]
        destinations = {primary_root: runtime}
        for source_root in source_roots:
            if source_root != primary_root:
                stable = hashlib.sha256(source_root.encode()).hexdigest()[:16]
                destinations[source_root] = runtime / "associated" / stable
        files = []
        for source_root, relative, kind, digest in db.execute(
            "SELECT source_root, relative_path, kind, sha256 "
            "FROM instance_files WHERE import_id = ? ORDER BY source_root, relative_path",
            (args.import_id,),
        ):
            size, = db.execute("SELECT size FROM files WHERE sha256 = ?", (digest,)).fetchone()
            files.append({
                "source_root": source_root,
                "path": str(destinations[source_root] / relative),
                "relative_path": relative,
                "kind": kind,
                "sha256": digest,
                "size": size,
            })
        imports = [dict(zip(("import_id", "instance_root", "format", "file_count", "total_bytes"), r))
                   for r in db.execute(
                       "SELECT import_id, instance_root, format, file_count, total_bytes "
                       "FROM imports ORDER BY import_id")]
    manifest = {
        "schema_version": version,
        "format": archive_format,
        "manifest_kind": "metadata-only archive projection",
        "archive_database": str(database),
        "import_id": args.import_id,
        "restored_at": time.time(),
        "primary_source_root": primary_root,
        "source_roots": {source: str(destination) for source, destination in destinations.items()},
        "archive_imports": imports,
        "file_count": len(files),
        "total_bytes": sum(item["size"] for item in files),
        "files": files,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in
                      ("archive_database", "import_id", "file_count", "total_bytes")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
