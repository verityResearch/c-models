import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pytest
from continue_frontier_history import (open_queue, reserve_call, reserve_calls,
                                       job_call_need, fit_job_to_budget, run,
                                       verify_remote_root, bridge_error_before_model,
                                       bridge_error_signature)

def test_ceiling_and_failed_reservations_count(tmp_path):
 db=open_queue(tmp_path/'q.sqlite3'); assert reserve_call(db,2); assert reserve_call(db,2); assert not reserve_call(db,2); assert db.execute('select reserved from call_budget').fetchone()[0]==2; db.close()
def test_restart_at_999_allows_only_one(tmp_path):
 db=open_queue(tmp_path/'q.sqlite3'); assert reserve_call(db,1000)
 db.execute('update call_budget set reserved=999'); db.commit(); assert reserve_call(db,1000); assert not reserve_call(db,1000); db.close()
def test_concurrent_reservation_race(tmp_path):
 path=tmp_path/'q.sqlite3'; db=open_queue(path); db.close()
 def one(_):
  d=open_queue(path)
  try:return reserve_call(d,10)
  finally:d.close()
 with ThreadPoolExecutor(max_workers=20) as p: vals=list(p.map(one,range(20)))
 assert sum(vals)==10

def test_job_upper_bound_is_two_per_four_rows(tmp_path):
 db=open_queue(tmp_path/'q.sqlite3')
 four={'inventory': __import__('json').dumps({'records':[{} for _ in range(4)]})}
 five={'inventory': __import__('json').dumps({'records':[{} for _ in range(5)]})}
 assert job_call_need(four)==2 and job_call_need(five)==4
 assert reserve_calls(db,6,job_call_need(four))
 assert reserve_calls(db,6,job_call_need(five))
 assert db.execute('select reserved from call_budget').fetchone()[0]==6
 db.close()

def test_repair_reservations_share_the_ceiling(tmp_path):
 # D-20261002-04: each Opus repair reserves one call against the same ceiling.
 db=open_queue(tmp_path/'q.sqlite3')
 assert reserve_calls(db,3,2)
 assert reserve_calls(db,3,1)
 assert not reserve_calls(db,3,1)
 assert db.execute('select reserved from call_budget').fetchone()[0]==3
 db.close()

def test_ceiling_can_only_increase_and_is_audited(tmp_path):
 db=open_queue(tmp_path/'q.sqlite3')
 assert reserve_calls(db, 1000, 2)
 assert reserve_calls(db, 1500, 2)
 assert tuple(db.execute('select ceiling,reserved from call_budget').fetchone())==(1500, 4)
 assert tuple(db.execute('select old_ceiling,new_ceiling from call_budget_changes').fetchone())==(1000,1500)
 assert not reserve_calls(db, 1000, 1)
 db.close()

def test_budget_fit_requeues_excess_records(tmp_path):
 db=open_queue(tmp_path/'q.sqlite3')
 with db:
  db.execute('insert into jobs(number,run,inventory) values (?,?,?)',
             (0, 'job-0', __import__('json').dumps({'records':[{'id':str(i)} for i in range(5)]})))
 assert reserve_calls(db, 4, 2)
 job=dict(db.execute('select * from jobs where number=0').fetchone())
 fit_job_to_budget(db, job, 4)
 assert len(__import__('json').loads(db.execute('select inventory from jobs where number=0').fetchone()[0])['records'])==4
 assert len(db.execute('select * from jobs where number=1').fetchone()) > 0
 db.close()

@pytest.mark.parametrize('stdout,returncode,message', [
    ('deadbeef\n', 0, 'HEAD'),
    ('0123456789abcdef0123456789abcdef01234567\nM dirty\n', 1, 'dirty'),
    ('', 1, 'missing'),
])
def test_remote_root_refuses_wrong_dirty_or_missing(monkeypatch, tmp_path, stdout, returncode, message):
 import subprocess
 monkeypatch.setattr('continue_frontier_history.subprocess.run',
                     lambda *args, **kwargs: subprocess.CompletedProcess(args[0], returncode, stdout=stdout))
 with pytest.raises(ValueError):
  verify_remote_root({'remote_root': str(tmp_path), 'remote_commit': '0123456789abcdef0123456789abcdef01234567'})

def test_identical_pre_model_bridge_error_is_breaker_eligible(tmp_path):
 error = __import__('subprocess').CalledProcessError(255, ['ssh'])
 job = {'run': 'job-1'}
 config = {'remote_root': str(tmp_path)}
 assert bridge_error_before_model(error, job, config)
 (tmp_path/'.logs/job-1').mkdir(parents=True)
 call = tmp_path/'.logs/job-1/call-000'; call.mkdir()
 (call/'result.json').write_text('{}')
 assert not bridge_error_before_model(error, job, config)

def test_bridge_signature_ignores_run_specific_paths():
 import subprocess
 error = subprocess.CalledProcessError(255, ['ssh', '/different/path'])
 assert bridge_error_signature(error, {'run': 'a', 'action': 'agent'}) == 'agent:CalledProcessError'
 assert bridge_error_signature(error, {'run': 'b', 'action': 'agent'}) == 'agent:CalledProcessError'
