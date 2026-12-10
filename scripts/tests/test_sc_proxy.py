"""Smoke coverage for the parallel upgrade-compat proxy generator."""
import sys
import hashlib
import json
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generators"))
pytest.importorskip("eth")
try:
    import sc_proxy as g
    g.eo.solc_sha("0.8.24")
except Exception as exc:
    pytest.skip(f"sc-oracle assets unavailable: {exc}", allow_module_level=True)


def test_small_generation_is_deterministic_and_disjoint():
    first, drops = g.generate_family("upgrade-compat", 20261010, 2, 1)
    second, _ = g.generate_family("upgrade-compat", 20261010, 2, 1)
    assert first == second
    assert len(first["train"]) == 2 and len(first["eval"]) == 1
    for key in ("contract_id", "canonical_sha256"):
        assert not ({row[key] for row in first["train"]} & {row[key] for row in first["eval"]})
    report = g.audit("upgrade-compat", first, 20261010, drops)
    assert report["disjoint"]["contract_id"] and report["disjoint"]["canonical_sha256"]
    assert all(row["target"].startswith("<think>\n") for row in first["train"] + first["eval"])


def test_proxy_artifact_writer_emits_verified_manifest(tmp_path):
    rows, drops = g.generate_family("upgrade-compat", 20261010, 1, 1)
    output = g.write_family("upgrade-compat", rows, drops, 20261010, tmp_path)
    assert (output / "train.jsonl").is_file() and (output / "eval.jsonl").is_file()
    assert json.loads((output / "audit.json").read_text())["disjoint"]["contract_id"]
    manifest = {name: digest for digest, name in
                (line.split("  ", 1) for line in (output / "SHA256SUMS").read_text().splitlines())}
    for name, digest in manifest.items():
        assert hashlib.sha256((output / name).read_bytes()).hexdigest() == digest
