import json
import time

import pytest

import analyzer_pool as P


def rows(n, start=0):
    return [json.dumps({"k": start + i}) for i in range(n)]


def audit_file(tmp, entries):
    p = tmp / "audit.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in entries))
    return p


def entry(key, line, admitted=True, kind=None):
    return {"sample_key": key, "line": line, "admitted": admitted, "failure_kind": kind, "path": "x"}


def make_pool(tmp_path, n=10, chunk=4, decided=()):
    pool = tmp_path / "pool"
    src = tmp_path / "b.jsonl"
    src.write_text("\n".join(rows(n)) + "\n")
    keyfn = lambda raw: "key" + str(json.loads(raw)["k"])
    d = tmp_path / "d.jsonl"
    d.write_text("".join(json.dumps(entry(k, 1)) + "\n" for k in decided))
    return pool, P.init(pool, [src], [d], chunk, keyfn)


def test_init_skips_decided_rows_and_chunks_the_rest(tmp_path):
    pool, r = make_pool(tmp_path, decided=("key0", "key1"))
    assert r["already_decided"] == 2 and r["queued_rows"] == 8 and r["chunks"] == 2


def test_claim_is_exclusive_and_expired_leases_come_back(tmp_path):
    pool, _ = make_pool(tmp_path)
    a, b, c = P.claim(pool, "maple"), P.claim(pool, "onyx"), P.claim(pool, "hp")
    assert {a["id"], b["id"], c["id"]} == {1, 2, 3} and P.claim(pool, "hp") is None
    again = P.claim(pool, "hp", now=time.time() + P.LEASE_SECONDS + 5)
    assert again is not None and again["id"] in (1, 2, 3)


def test_submit_requeues_infrastructure_rows_and_merge_unions(tmp_path):
    pool, _ = make_pool(tmp_path)
    ch = P.claim(pool, "maple")
    au = audit_file(tmp_path, [entry("key0", 1), entry("key1", 2, False, "infrastructure_timeout"), entry("key2", 3, False, "forced_edge_unsupported")])
    res = P.submit(pool, "maple", ch["id"], au, None)
    assert res["decided"] == 2 and res["requeued"] == 2   # the infra row and the row the audit never reached (line 4)
    assert P.status(pool)["chunks"]["pending"] >= 3
    out = tmp_path / "m"
    rep = P.merge(pool, out)
    assert rep["decisions"] == 2 and rep["admitted"] == 1 and not rep["conflicts"]


def test_merge_refuses_a_key_decided_twice_with_different_verdicts(tmp_path):
    pool, _ = make_pool(tmp_path, n=4, chunk=4)
    ch = P.claim(pool, "maple")
    P.submit(pool, "maple", ch["id"], audit_file(tmp_path, [entry(f"key{i}", i + 1) for i in range(4)]), None)
    db = P.connect(pool)
    cid = P.write_chunk(pool, db, rows(4))
    db.execute("UPDATE chunks SET state='leased' WHERE id=?", (cid,))
    P.submit(pool, "onyx", cid, audit_file(tmp_path, [entry("key0", 1, False, "forced_edge_unsupported")] + [entry(f"key{i}", i + 1) for i in range(1, 4)]), None)
    with pytest.raises(SystemExit):
        P.merge(pool, tmp_path / "m2")


def test_submit_rejects_audits_that_do_not_fit_the_chunk(tmp_path):
    pool, _ = make_pool(tmp_path)
    ch = P.claim(pool, "maple")
    with pytest.raises(SystemExit):
        P.submit(pool, "maple", ch["id"], audit_file(tmp_path, [entry("a", 1), entry("a", 2)]), None)
    with pytest.raises(SystemExit):
        P.submit(pool, "maple", ch["id"], audit_file(tmp_path, [entry("a", 99)]), None)


def test_admission_counts_as_decided_only_when_it_reached_an_admitted_file(tmp_path):
    a = audit_file(tmp_path, [entry("k1", 1, True), entry("k2", 2, True), entry("k3", 3, False, "forced_edge_unsupported"),
                              entry("k4", 4, False, "infrastructure_timeout")])
    assert P.decided_keys([a]) == {"k1", "k2", "k3"}
    assert P.decided_keys([a], admitted_in_files={"k1"}) == {"k1", "k3"}


def test_inference_busy_probe_gates_lanes():
    assert P.inference_busy({}, []) is False
    assert P.inference_busy({"busy_probe": "echo 40", "busy_threshold": 15}, []) is True
    assert P.inference_busy({"busy_probe": "echo 3", "busy_threshold": 15}, []) is False
    assert P.inference_busy({"busy_probe": "exit 1"}, []) is False


def test_priority_chunks_are_claimed_first_and_retries_keep_priority(tmp_path):
    pool, _ = make_pool(tmp_path, n=8, chunk=4)
    extra = tmp_path / "prio.jsonl"
    extra.write_text("\n".join(rows(3, start=100)) + "\n")
    out = P.enqueue(pool, [extra], 1, keyfn=lambda raw: "key" + str(json.loads(raw)["k"]))
    assert out == {"queued_rows": 3, "chunks": 1, "priority": 1}
    assert P.enqueue(pool, [extra], 1, keyfn=lambda raw: "key" + str(json.loads(raw)["k"]))["queued_rows"] == 0   # keys already queued
    assert P.status(pool)["priority_open"] == {"chunks": 1, "rows": 3}
    first = P.claim(pool, "hp")
    assert first["rows"] == 3 and first["id"] == 3        # the priority chunk was added last, claimed first
    # a timeout in the priority chunk comes back as a priority retry chunk
    a = audit_file(tmp_path, [entry("key100", 1), entry("key101", 2, False, "timeout"), entry("key102", 3)])
    res = P.submit(pool, "hp", first["id"], a, None)
    assert res["requeued"] == 1
    assert P.claim(pool, "hp")["id"] == res["retry_chunk"]
    assert P.status(pool)["priority_open"]["chunks"] == 1
