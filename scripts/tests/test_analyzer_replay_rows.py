"""Row replay verifies sources before analysis; fixture verdicts match the stored baseline."""
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audits"))
from analyzer_replay import ReplayRefused  # noqa: E402
from analyzer_replay import baseline_fixtures, replay_rows  # noqa: E402
from analyzer_replay.tracing import traced_roots  # noqa: E402

SAFE = "int f_safe(int x) { return (x % 7 + 7) % 7; }"
UNSAFE = "int f_unsafe(int x) { return x + 1; }"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _evidence(tmp_path: Path, codes, tamper: str | None = None):
    records = [{"key": _sha(c), "candidate": {"code": c}, "origins": [],
                "observations": [{"status": "oracle_unavailable"}]} for c in codes]
    raw = json.dumps({"records": records, "errors": []}).encode()
    inv = tmp_path / "inventory.json"
    inv.write_bytes(raw)
    rows = tmp_path / "rows"
    rows.mkdir()
    for r in records:
        code = r["candidate"]["code"]
        active = tamper if tamper and code == codes[0] else code
        (rows / (r["key"] + ".json")).write_text(json.dumps({
            "code_sha256": _sha(code), "active_source": active, "active_source_sha256": _sha(code)}))
    return inv, hashlib.sha256(raw).hexdigest(), rows


def _run(args, capsys):
    assert replay_rows.main(args) == 0
    return json.loads(capsys.readouterr().out)


def test_replay_selected_rows_offline(tmp_path, capsys):
    inv, digest, rows = _evidence(tmp_path, [SAFE, UNSAFE])
    out = _run(["--inventory", str(inv), "--inventory-sha256", digest, "--rows", str(rows),
                "--match", "f_safe"], capsys)
    (row,) = out["rows"].values()
    assert row["roots"][0]["return_bounds"] == [0, 6]
    assert row["active_source_sha256"] == _sha(SAFE)


def test_refusal_trace_records_blocker(tmp_path, capsys):
    inv, digest, rows = _evidence(tmp_path, [UNSAFE])
    out = _run(["--inventory", str(inv), "--inventory-sha256", digest, "--rows", str(rows),
                "--key", _sha(UNSAFE), "--trace", "refusal"], capsys)
    (row,) = out["rows"].values()
    assert "blocker" in row["roots"][0] and row["events"]


def test_tampered_snapshot_refuses_before_replay(tmp_path):
    inv, digest, rows = _evidence(tmp_path, [SAFE], tamper=UNSAFE)
    with pytest.raises(ReplayRefused, match="active-source digest"):
        replay_rows.main(["--inventory", str(inv), "--inventory-sha256", digest,
                          "--rows", str(rows), "--match", "f_"])


def test_wrong_inventory_digest_and_unknown_key_refuse(tmp_path):
    inv, digest, rows = _evidence(tmp_path, [SAFE])
    with pytest.raises(ReplayRefused):
        replay_rows.main(["--inventory", str(inv), "--inventory-sha256", "0" * 64,
                          "--rows", str(rows), "--match", "f_"])
    with pytest.raises(ReplayRefused, match="not in inventory"):
        replay_rows.main(["--inventory", str(inv), "--inventory-sha256", digest,
                          "--rows", str(rows), "--key", "f" * 64])


def test_pin_sha_mismatch_refuses():
    with pytest.raises(ReplayRefused):
        replay_rows.require_pinned_checkout("0" * 40)


def test_out_is_create_only(tmp_path, capsys):
    inv, digest, rows = _evidence(tmp_path, [SAFE])
    out = tmp_path / "out.json"
    out.write_text("{}")
    with pytest.raises(FileExistsError):
        replay_rows.main(["--inventory", str(inv), "--inventory-sha256", digest,
                          "--rows", str(rows), "--match", "f_", "--out", str(out)])


def test_join_trace_records_allocation_refusal():
    code = (baseline_fixtures.FIXTURES / "b_data_trip_list.c").read_text()
    proved, error, events = traced_roots(code, "join")
    assert error is None and proved[0]["blocker"] == "incompatible allocation histories"
    assert events and events[0]["sizes"] == [1, 2]


def test_nine_fixtures_match_stored_baseline(capsys):
    assert len(list(baseline_fixtures.FIXTURES.glob("*.c"))) == 9
    assert baseline_fixtures.main([]) == 0
    assert json.loads(capsys.readouterr().out)["matches"] is True


def test_baseline_diff_reports_drift():
    expected = json.loads(baseline_fixtures.BASELINE.read_text())
    actual = dict(expected)
    actual["g_cursor_join.c"] = {**actual["g_cursor_join.c"], "error": "x"}
    del actual["a_const_trip_list.c"]
    problems = baseline_fixtures.diff(actual, expected)
    assert any("missing from run" in p for p in problems)
    assert any(p.startswith("g_cursor_join.c") for p in problems)
