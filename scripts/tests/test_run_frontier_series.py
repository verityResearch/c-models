import pytest
from pathlib import Path
import run_frontier_series as series

def task(i,domain='english'):
    return {'id':str(i),'domain':domain,'partition':'train','instruction':f'Derive finite conclusion number {i}.'}

def test_batches_are_domain_homogeneous_and_bounded():
    batches=series.plan_batches([task(i) for i in range(5)]+[task(6,'strict_c')],3)
    assert list(map(len,batches)) == [4,1,1]
    assert all(len({t['domain'] for t in b}) == 1 for b in batches)
    with pytest.raises(ValueError,match='no silent truncation'):
        series.plan_batches([task(i) for i in range(5)],1)

def test_duplicate_relabel_refused():
    a=task(1)
    with pytest.raises(ValueError,match='Duplicate'):
        series.plan_batches([a,{**a,'id':'other'}],1)

def test_insufficient_budget_never_creates_run(tmp_path,monkeypatch):
    monkeypatch.setattr(series,'available_calls',lambda ledger:(61,6))
    with pytest.raises(ValueError,match='Insufficient'):
        series.execute_series([task(1)],tmp_path/'out',max_batches=1,max_calls=7)
    assert not (tmp_path/'out').exists()

def test_protocol_retry_counts_in_worst_case(tmp_path,monkeypatch):
    monkeypatch.setattr(series,'available_calls',lambda ledger:(70,39))
    with pytest.raises(ValueError,match='Insufficient'):
        series.execute_series([task(1)],tmp_path/'out',max_batches=1,max_calls=7)
    assert not (tmp_path/'out').exists()

def test_failed_batch_stops_series(tmp_path,monkeypatch):
    monkeypatch.setattr(series,'available_calls',lambda ledger:(61,48))
    monkeypatch.setattr(series.bridge,'source_pins',lambda:{'fixture':'a'*64})
    calls=[]
    def fail(*args,**kwargs):
        calls.append(args)
        raise RuntimeError('fixture failure')
    monkeypatch.setattr(series.subprocess,'run',fail)
    with pytest.raises(RuntimeError,match='fixture failure'):
        series.execute_series([task(1),task(2)],tmp_path/'out',max_batches=2,max_calls=16,batch_size=1)
    assert len(calls)==1
    assert (tmp_path/'out/manifest.json').exists()
    assert not (tmp_path/'out/result.json').exists()


def test_completed_batches_remain_quarantined_and_handoff_addressable(tmp_path,monkeypatch):
    monkeypatch.setattr(series,'available_calls',lambda ledger:(61,48))
    monkeypatch.setattr(series.bridge,'source_pins',lambda:{'fixture':'a'*64})
    def finish(command,**kwargs):
        run=Path(command[-2])
        run.mkdir()
        (run/'result.json').write_text('{"verified":false}')
    monkeypatch.setattr(series.subprocess,'run',finish)
    results=series.execute_series([task(1),task(2)],tmp_path/'out',max_batches=2,max_calls=16,batch_size=1)
    assert len(results)==2
    assert all(Path(r['run']).parent == tmp_path for r in results)
    assert series.shared.read_json(tmp_path/'out/result.json')['admitted'] is False
