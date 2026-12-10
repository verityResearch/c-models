"""Tests for scripts/f6_census.py (engine mocked; no C execution)."""
import importlib.util
import json
import types
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "f6_census", Path(__file__).resolve().parents[1] / "f6_census.py")
f6 = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(f6)


def _rows(tmp_path, rows):
    p = tmp_path / "rows.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


class FakeEngine:
    def __init__(self, container_mode=None):
        self.container_mode = container_mode


def fake_mod(verdict_for):
    def check(code, reasoning, verifier, testbench="", *, instruction=""):
        assert verifier.container_mode is True
        v = verdict_for(code)
        return v, ([{"fired": True, "boundary_key": "int_max"}] if v != "clear" else [])
    return types.SimpleNamespace(VerificationEngine=FakeEngine,
                                 _forced_edge_overflow_check=check)


REJ = {"id": "a", "code": "A", "verification": {"failure_kind": "forced_edge_unsupported"}}
ADM = {"id": "b", "code": "B", "verification": {"passed": True}}
OTHER = {"id": "c", "code": "C", "verification": {"failure_kind": "compile"}}


def test_fail_closed_without_docker(monkeypatch, tmp_path):
    monkeypatch.setattr(f6.shutil, "which", lambda _n: None)
    monkeypatch.setattr(f6, "load_pipeline", lambda _r: fake_mod(lambda c: "clear"))
    assert f6.main(["reasons", "--input", _rows(tmp_path, [REJ])]) == 2


def test_reasons_counts_only_f6_rejects(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(f6, "require_docker", lambda: None)
    monkeypatch.setattr(f6, "load_pipeline", lambda _r: fake_mod(lambda c: "wrong_code"))
    assert f6.main(["reasons", "--input", _rows(tmp_path, [REJ, ADM, OTHER])]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"rows": 1, "verdicts": {"wrong_code": 1}, "reasons": {"int_max": 1}}


def test_recheck_flags_reject_to_admit(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(f6, "require_docker", lambda: None)
    monkeypatch.setattr(f6, "pinned_pipeline", lambda root, sha: sha)
    mods = {"old": fake_mod(lambda c: "wrong_code"), "new": fake_mod(lambda c: "clear")}
    monkeypatch.setattr(f6, "load_pipeline", lambda sha: mods[sha])
    rc = f6.main(["recheck", "--input", _rows(tmp_path, [REJ, ADM, OTHER]),
                  "--old-root", ".", "--old-sha", "old", "--new-root", ".", "--new-sha", "new",
                  "--mode", "tightening"])
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["monotone"] is False
    assert out["transitions"] == {"reject->admit": 2}
    assert [n["id"] for n in out["non_monotone"]] == ["a", "b"]


def test_recheck_monotone(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(f6, "require_docker", lambda: None)
    monkeypatch.setattr(f6, "pinned_pipeline", lambda root, sha: sha)
    mods = {"old": fake_mod(lambda c: "clear"), "new": fake_mod(lambda c: "wrong_code")}
    monkeypatch.setattr(f6, "load_pipeline", lambda sha: mods[sha])
    rc = f6.main(["recheck", "--input", _rows(tmp_path, [REJ]),
                  "--old-root", ".", "--old-sha", "old", "--new-root", ".", "--new-sha", "new",
                  "--mode", "tightening"])
    assert rc == 0 and json.loads(capsys.readouterr().out)["monotone"] is True


def test_pinned_pipeline_rejects_sha_mismatch_and_dirty(monkeypatch):
    monkeypatch.setattr(f6, "git_head", lambda root: ("abc", False))
    with pytest.raises(SystemExit):
        f6.pinned_pipeline(".", "def")
    monkeypatch.setattr(f6, "git_head", lambda root: ("abc", True))
    with pytest.raises(SystemExit):
        f6.pinned_pipeline(".", "abc")


def test_gap_census_offline(monkeypatch, tmp_path, capsys):
    class Unsupported(ValueError):
        pass

    def parsed(code):
        if code == "bad":
            raise Unsupported("requires bounded compiler-active text")
        return {"f": 1, "g": 2}

    def prove(code, name):
        if name == "g":
            raise Unsupported("loop")

    state = types.SimpleNamespace(parsed_functions=parsed, prove_function_state=prove)
    monkeypatch.setattr(f6, "load_pipeline", lambda _r: None)
    monkeypatch.setattr(f6.importlib, "import_module", lambda _n: state)
    monkeypatch.setattr(f6, "make_engine", lambda _m: pytest.fail("no execution"))
    assert f6.main(["gap-census", "--input",
                    _rows(tmp_path, [{"code": "ok"}, {"code": "bad"}])]) == 0
    out = json.loads(capsys.readouterr().out)["outcomes"]
    assert out == {"proved": 1, "Unsupported:loop": 1,
                   "parse:Unsupported:requires bounded compiler-active text": 1}


def _recheck(monkeypatch, tmp_path, rows, old, new, mode, extra=()):
    monkeypatch.setattr(f6, "require_docker", lambda: None)
    monkeypatch.setattr(f6, "pinned_pipeline", lambda root, sha: sha)
    mods = {"old": fake_mod(old), "new": fake_mod(new)}
    monkeypatch.setattr(f6, "load_pipeline", lambda sha: mods[sha])
    return f6.main(["recheck", "--input", _rows(tmp_path, rows), "--old-root", ".", "--old-sha", "old",
                    "--new-root", ".", "--new-sha", "new", "--mode", mode, *extra])


def test_recheck_extension_flags_lost_admit(monkeypatch, tmp_path, capsys):
    rc = _recheck(monkeypatch, tmp_path, [ADM], lambda c: "clear", lambda c: "unsupported", "extension")
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["monotone"] is False and len(out["lost_admits"]) == 1


def test_recheck_extension_allows_new_admit(monkeypatch, tmp_path, capsys):
    rc = _recheck(monkeypatch, tmp_path, [REJ], lambda c: "unsupported", lambda c: "clear", "extension")
    out = json.loads(capsys.readouterr().out)
    assert rc == 0 and out["monotone"] is True and len(out["new_admits"]) == 1


def test_recheck_unknown_fails_closed(monkeypatch, tmp_path, capsys):
    rc = _recheck(monkeypatch, tmp_path, [ADM], lambda c: "clear", lambda c: "infrastructure_error", "extension")
    out = json.loads(capsys.readouterr().out)
    assert rc == 1 and out["lost_admits"] == [] and len(out["unknown"]) == 1


def test_recheck_unknown_allowed_when_requested(monkeypatch, tmp_path, capsys):
    rc = _recheck(monkeypatch, tmp_path, [ADM], lambda c: "clear", lambda c: "infrastructure_error",
                  "extension", ("--allow-unknown",))
    assert rc == 0


def test_is_f6_reject_is_exact():
    assert f6.is_f6_reject({"verification": {"failure_kind": "forced_edge_unsupported"}})
    assert not f6.is_f6_reject({"verification": {"failure_kind": "not_forced_edge_related"}})


def test_load_rows_reads_judged_and_accepted_shapes(tmp_path):
    judged = tmp_path / "judged.json"
    judged.write_text(json.dumps({"schema_version": 2, "samples": [
        {"quadruplet": {"instruction": "i", "code": "int f(void){return 0;}", "testbench": "t",
                        "reasoning": "r"}, "verification": {"success": True}}]}))
    rows = f6.load_rows(judged)
    assert len(rows) == 1 and rows[0]["code"].startswith("int f") and f6.is_admit(rows[0])
    acc = tmp_path / "acc.jsonl"
    acc.write_text(json.dumps({"id": "x", "candidate": {"instruction": "i", "code": "int g(void){return 1;}",
                                                          "testbench": "t", "evidence": "e"}}) + "\n")
    rows = f6.load_rows(acc)
    assert rows[0]["reasoning"] == "e"


def test_load_rows_joins_audit_log_to_candidate_lines(tmp_path):
    cands = tmp_path / "cands.jsonl"
    cands.write_text(json.dumps({"instruction": "i", "code": "int f(void){return 0;}", "testbench": "t"}) + "\n"
                     + json.dumps({"instruction": "j", "code": "int g(void){return 1;}", "testbench": "t"}) + "\n")
    audit = tmp_path / "audit.jsonl"
    audit.write_text("\n".join(json.dumps(r) for r in [
        {"path": str(cands), "line": 2, "failure_kind": "forced_edge_unsupported", "admitted": False, "sample_key": "k2"},
        {"path": str(cands), "line": 1, "failure_kind": None, "admitted": True, "sample_key": "k1"},
        {"path": str(tmp_path / "missing.jsonl"), "line": 1, "failure_kind": "forced_edge_unsupported"}]))
    rows = f6.load_rows(audit)
    assert [r["id"] for r in rows] == ["k2", "k1"]
    assert f6.is_f6_reject(rows[0]) and rows[0]["code"].startswith("int g")
    assert f6.is_admit(rows[1]) and not f6.is_f6_reject(rows[1])
