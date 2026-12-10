import hashlib
import json

import pytest

import cmsamples_catalog as catalog
import coop_accept as C


def make(tmp_path, truncate=False):
    src = tmp_path / "admitted.jsonl"
    raw = json.dumps({"topic": "bits: mask", "family": "f"}).encode()
    src.write_bytes(raw + b"\n")
    cand = {"instruction": "do x", "code": "int f(void){return 1;}", "testbench": "tb", "evidence": "because"}
    inv = {"rows": [{"id": "i1", "domain": "strict_c", "candidate": cand, "oracle": {"verification_success": True},
                     "admission": {"source": "analyzer_admission_record"},
                     "origins": [{"source_file": str(src), "line": 1, "row_sha256": hashlib.sha256(raw).hexdigest()}]}]}
    (tmp_path / "inv.json").write_text(json.dumps(inv))
    j = dict(cand, id="r0000", orig="i1")
    if truncate:
        j["code"] = j["code"][:5]
    (tmp_path / "rows.jsonl").write_text(json.dumps(j) + "\n")
    return tmp_path / "rows.jsonl", tmp_path / "inv.json"


def result(verdict="accept", flag="canned_prose", disagree=0.0):
    return {"verdicts": [{"id": "r0000", "verdict": verdict, "flag": flag, "reason": "ok", "source": "audit"}],
            "spot": {"sampled": 10, "disagree_rate": disagree}}


def test_accept_row_becomes_a_catalog_record(tmp_path):
    rows, inv = make(tmp_path)
    out = tmp_path / "a.dump"
    r = C.build(result(), rows, inv, out, "run1")
    assert r["written"] == 1 and r["flagged_canned_prose"] == 1
    recs = catalog.corpus_records(out, None)
    assert len(recs) == 1 and recs[0]["training_eligible"] is False
    assert recs[0]["status"].startswith("coop-judged historical review")


def test_non_accept_truncated_and_low_agreement_are_refused(tmp_path):
    rows, inv = make(tmp_path)
    assert C.build(result("reject"), rows, inv, tmp_path / "b.dump")["written"] == 0
    rows2, inv2 = make(tmp_path / "t" if (tmp_path / "t").mkdir() is None else tmp_path, truncate=True)
    r = C.build(result(), rows2, inv2, tmp_path / "c.dump")
    assert r["written"] == 0 and "judged text differs from the filed candidate (truncated?)" in r["skipped"]
    rows, inv = make(tmp_path)
    with pytest.raises(SystemExit):
        C.build(result(disagree=0.5), rows, inv, tmp_path / "d.dump")


def test_lean2_result_is_expanded_with_the_plan(tmp_path):
    rows, inv = make(tmp_path)
    # a plan with one class and one bucket holding r0000 only (audited) plus a second invented member must not be needed
    plan = {"classes": [{"name": "canned_family_prose", "reason": "x", "buckets": [["r0000"]]}], "residual": []}
    res = {"buckets": [{"class": "canned_family_prose", "bucket": 0, "size": 1, "decision": "accept", "flag": "canned_prose",
                        "propagated": True, "audited_ids": ["r0000"],
                        "audited": [{"id": "r0000", "verdict": "accept", "flag": "canned_prose", "reason": "ok"}]}],
           "residual_verdicts": [], "spot": {"sampled": 10, "agree": 9, "disagree": 1}, "gate": {"pass": True, "reason": ""}}
    r = C.build(res, rows, inv, tmp_path / "e.dump", "run2", plan=plan)
    assert r["written"] == 1
    bad = dict(res, buckets=[dict(res["buckets"][0], size=3)])
    assert C.build(bad, rows, inv, tmp_path / "f.dump", "run2", plan=plan)["skipped"]["bucket does not match plan.json"] == 1
    with pytest.raises(SystemExit):
        C.build(dict(res, gate={"pass": False, "reason": "spot n<8"}), rows, inv, tmp_path / "g.dump", "run2", plan=plan)


def test_pooled_gate_accepts_a_batch_failing_only_the_per_batch_bound(tmp_path):
    rows, inv = make(tmp_path)
    plan = {"classes": [{"name": "canned_family_prose", "reason": "x", "buckets": [["r0000"]]}], "residual": []}
    res = {"buckets": [{"class": "canned_family_prose", "bucket": 0, "size": 1, "decision": "accept", "flag": "canned_prose",
                        "propagated": True, "audited_ids": ["r0000"],
                        "audited": [{"id": "r0000", "verdict": "accept", "flag": "canned_prose", "reason": "ok"}]}],
           "residual_verdicts": [], "spot": {"sampled": 56, "agree": 50, "disagree": 6},
           "gate": {"pass": False, "reason": "spot agreement Wilson lower bound 0.785 < 0.85"}}
    with pytest.raises(SystemExit):
        C.build(res, rows, inv, tmp_path / "p0.dump", "r", plan=plan)                      # alone it fails
    assert C.build(res, rows, inv, tmp_path / "p1.dump", "r", plan=plan, pooled=(218, 229))["written"] == 1
    with pytest.raises(SystemExit):
        C.build(res, rows, inv, tmp_path / "p2.dump", "r", plan=plan, pooled=(180, 229))   # pooled bound too low
    low = dict(res, spot={"sampled": 56, "agree": 40, "disagree": 16})
    with pytest.raises(SystemExit):
        C.build(low, rows, inv, tmp_path / "p3.dump", "r", plan=plan, pooled=(218, 229))   # own raw agreement below 0.85
