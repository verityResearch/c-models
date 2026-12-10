"""Read-only access to the cmSamples catalog (D-20261002-10).

cmSamples (TonyRHouston/cmSamples) is the canonical accepted-sample store. Use this module
to dedupe against it and to read verified samples:

    idx = load_index(repo)                 # catalog rows + content/family key sets
    idx.has_content(key) / idx.family_count(domain, key)
    body = read_sample(repo, row)          # gpg-verified, sha256-checked sample JSON
"""
from __future__ import annotations

import collections
import hashlib
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CmSamplesIndex:
    rows: list[dict]
    content_keys: set = field(default_factory=set)
    family_counts: collections.Counter = field(default_factory=collections.Counter)
    categories: collections.Counter = field(default_factory=collections.Counter)

    def has_content(self, key: str) -> bool:
        return key in self.content_keys

    def family_count(self, domain: str, key: str) -> int:
        return self.family_counts[(domain, key)]


def load_index(repo: Path) -> CmSamplesIndex:
    rows = [json.loads(line) for line in (Path(repo) / "catalog" / "catalog.jsonl").read_text().splitlines() if line]
    return CmSamplesIndex(rows=rows, content_keys={r["content_key"] for r in rows},
                          family_counts=collections.Counter((r.get("domain"), r.get("family_key")) for r in rows),
                          categories=collections.Counter((r.get("domain"), r.get("target")) for r in rows))


def read_payload(repo: Path, row: dict, gpg_home: str | None = None) -> bytes:
    """Exact clear-signed payload bytes after a good signature and a catalog sha256 match."""
    return _verified(repo, row, gpg_home)


def read_sample(repo: Path, row: dict, gpg_home: str | None = None) -> dict:
    """Return the sample body after a good GPG signature and a sha256 match with the catalog."""
    return json.loads(_verified(repo, row, gpg_home))


def _verified(repo: Path, row: dict, gpg_home: str | None = None) -> bytes:
    path = Path(repo) / row["path"]
    env = None
    if gpg_home:
        import os
        env = {**os.environ, "GNUPGHOME": gpg_home}
    proc = subprocess.run(["gpg", "--batch", "--status-fd", "2", "--decrypt", str(path)],
                          capture_output=True, env=env)
    if proc.returncode != 0 or b"[GNUPG:] GOODSIG" not in proc.stderr:
        raise ValueError(f"bad or missing signature: {path}")
    if hashlib.sha256(proc.stdout).hexdigest() != row["sample_sha256"]:
        raise ValueError(f"sample sha256 does not match catalog: {path}")
    return proc.stdout
