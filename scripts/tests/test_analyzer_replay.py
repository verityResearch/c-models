"""Replay drivers refuse unpinned inputs and analyze saved sources without native code."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audits"))
from analyzer_replay import (  # noqa: E402
    PINNED_PARSER, ReplayRefused, load_inventory, require_pinned_parser, roots, source_pins)
from analyzer_replay import caps_parity, catalog_census, reclass, replay_complete  # noqa: E402

SAFE = "int f(int x) { return (x % 7 + 7) % 7; }"
UNSAFE = "int f(int x) { return x + 1; }"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _inventory(tmp_path: Path, codes):
    records = [{"key": _sha(code), "candidate": {"code": code},
                "origins": [], "observations": [{"status": "oracle_unavailable"}]} for code in codes]
    doc = {"cutoff_utc": "2026-09-18T00:00:00Z", "scope": "test", "records": records, "errors": [],
           "old_rows": 0, "new_rows": len(records), "result_files_scanned": 0}
    path = tmp_path / "inventory.json"
    raw = json.dumps(doc).encode()
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest(), records


def _snapshot(tmp_path: Path, records):
    old = tmp_path / "old"
    (old / "rows").mkdir(parents=True)
    for r in records:
        code = r["candidate"]["code"]
        (old / "rows" / (r["key"] + ".json")).write_text(json.dumps({
            "key": r["key"], "code_sha256": _sha(code), "active_source": code,
            "active_source_sha256": _sha(code), "roots": [], "functions": [], "statuses": ["oracle_unavailable"]}))
    (old / "summary.json").write_text(json.dumps({"complete_roots": 0}))
    return old


def test_pinned_parser_is_required():
    assert require_pinned_parser() == PINNED_PARSER


def test_inventory_refuses_a_different_digest(tmp_path):
    path, digest, _ = _inventory(tmp_path, [SAFE])
    assert load_inventory(path, digest)["records"]
    with pytest.raises(ReplayRefused):
        load_inventory(path, "0" * 64)


def test_roots_prove_safe_and_decline_unsafe():
    proved, error = roots(SAFE)
    assert error is None and proved[0]["return_bounds"] == [0, 6]
    declined, error = roots(UNSAFE)
    assert error is None and "blocker" in declined[0]
    assert roots("int f(int x) { return @; }")[0] is None


def test_analyze_reuses_a_verified_snapshot_and_never_preprocesses(tmp_path, monkeypatch):
    _path, _digest, records = _inventory(tmp_path, [SAFE])
    old = _snapshot(tmp_path, records)
    monkeypatch.setenv("STRICT_C_STATE_PROOF", "1")
    result = replay_complete.analyze(records[0], old / "rows", None)
    assert result["preprocessing"] == "reused_hash_verified_snapshot"
    assert result["roots"][0]["return_bounds"] == [0, 6]
    assert result["roots"][0]["reachable_proof_wired"] is True


def test_analyze_without_snapshot_or_image_records_an_error(tmp_path):
    _path, _digest, records = _inventory(tmp_path, [SAFE])
    result = replay_complete.analyze(records[0], None, None)
    assert result["error"] == "no_snapshot_and_no_image"


def test_analyze_refuses_a_tampered_snapshot(tmp_path):
    _path, _digest, records = _inventory(tmp_path, [SAFE])
    old = _snapshot(tmp_path, records)
    row = old / "rows" / (records[0]["key"] + ".json")
    doc = json.loads(row.read_text())
    doc["active_source"] = UNSAFE
    row.write_text(json.dumps(doc))
    result = replay_complete.analyze(records[0], old / "rows", None)
    assert "digest mismatch" in result["error"]


def test_caps_parity_reports_gains_and_no_losses(tmp_path, monkeypatch):
    path, digest, records = _inventory(tmp_path, [SAFE, UNSAFE])
    old = _snapshot(tmp_path, records)
    monkeypatch.setenv("STRICT_C_STATE_PROOF", "1")
    out = tmp_path / "out"
    rc = caps_parity.main(["--inventory", str(path), "--inventory-sha256", digest, "--baseline", str(old),
                           "--out", str(out), "--expect-rows", "2", "--workers", "1"])
    assert rc == 0
    receipt = json.loads((out / "caps-parity.json").read_text())
    assert receipt["complete_roots"] == 1 and receipt["lost_proofs"] == []
    assert len(receipt["differing_rows"]) == 2
    assert set(receipt["source_pins"]) == set(source_pins())


def test_reclass_census_and_contract_drift(tmp_path):
    _path, _digest, records = _inventory(tmp_path, [SAFE, UNSAFE])
    old = _snapshot(tmp_path, records)
    residual = reclass.census(old / "rows")
    assert [r["root"] for r in residual] == ["f"]
    doc = reclass.contract_document(2, residual)
    assert doc["non_proved"] == 1 and doc["proved_roots_rows"] == 1
    assert reclass.drift(doc, doc) == []
    changed = json.loads(json.dumps(doc))
    changed["residual"][0]["blocker"] = "something else"
    assert reclass.drift(changed, doc)


def test_catalog_census_pins_counts(tmp_path):
    catalog = tmp_path / "catalog"
    (catalog / "rows").mkdir(parents=True)
    for code, statuses in ((SAFE, ["oracle_unavailable"]), (UNSAFE, ["oracle_fail"])):
        (catalog / "rows" / (_sha(code) + ".json")).write_text(json.dumps({
            "key": _sha(code), "statuses": statuses, "active_source": code, "active_source_sha256": _sha(code)}))
    assert catalog_census.main(["--catalog", str(catalog), "--expect-rows", "2",
                                "--expect-oracle-fail", "1", "--expect-complete", "1"]) == 0
    assert catalog_census.main(["--catalog", str(catalog), "--expect-complete", "2"]) == 1
