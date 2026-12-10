import json
import subprocess

import pytest

import continue_frontier_history as queue
from inventory_frontier_bulk import inventory
from select_frontier_history import select


def test_recovery_holds_inference_but_resumes_signing(tmp_path):
    db = queue.open_queue(tmp_path / 'queue.sqlite3')
    for i, phase in enumerate(('queued', 'inflight', 'reviewed', 'done')):
        db.execute('INSERT INTO jobs(number,run,inventory,phase) VALUES (?,?,?,?)',
                   (i, f'fixture-{i}', '{}', phase))
    db.commit()
    queue.recover(db)
    assert [r[0] for r in db.execute('SELECT phase FROM jobs ORDER BY number')] == [
        'queued', 'held', 'reviewed', 'done']
    assert queue.capacity(db, 4) == queue.GLOBAL_SLOT_LIMIT - 1 - 4   # one held job counts against the global slots
    assert queue.capacity(db, queue.GLOBAL_SLOT_LIMIT - 1) == 0
    assert queue.capacity(db, 0, 3) == 3
    assert queue.capacity(db, 2, 3) == 1
    db.execute("UPDATE jobs SET error='CalledProcessError(1)' WHERE phase='held'")
    assert queue.capacity(db, queue.GLOBAL_SLOT_LIMIT - 1) == 1


def test_protected_hold_is_not_recovered(tmp_path):
    db = queue.open_queue(tmp_path / 'queue.sqlite3')
    db.execute("INSERT INTO jobs(number,run,inventory,phase) VALUES (2,'fixture','{}','inflight')")
    db.commit()
    queue.recover(db, {2})
    assert db.execute('SELECT phase FROM jobs WHERE number=2').fetchone()[0] == 'held'
    state = tmp_path / 'state'
    state.mkdir()
    (state / 'protected-holds.json').write_text('[2, 7, 12]')
    assert queue.protected_holds(state) == {2, 7, 12}


def test_lock_excludes_second_controller(tmp_path):
    with queue.controller_lock(tmp_path / 'lock'):
        with pytest.raises(BlockingIOError):
            with queue.controller_lock(tmp_path / 'lock'):
                pass


def test_exclusion_and_exhaustion_keep_provenance(tmp_path):
    root = tmp_path / 'data'
    root.mkdir()
    (root / 'a.jsonl').write_text(''.join(
        json.dumps({'instruction': f'Given {i}', 'response': str(i)}) + '\n' for i in range(8)))
    index = tmp_path / 'index'
    inventory([('english', root)], index)
    manifest = index / 'manifest.json'
    args = (index / 'inventory.sqlite3', manifest, queue.shared._digest(manifest))
    first = select(*args, 4, 'test')
    excluded = {r['id'] for r in first['records']}
    second = select(*args, 1000, 'test', excluded=excluded, allow_short=True)
    assert len(second['records']) == 4
    assert not excluded.intersection(r['id'] for r in second['records'])
    assert all(r['origins'][0]['raw_json'] for r in second['records'])
    excluded.update(r['id'] for r in second['records'])
    assert select(*args, 1000, 'test', excluded=excluded, allow_short=True)['records'] == []


def test_replenishment_uses_remote_claims_and_never_requeues(tmp_path, monkeypatch):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    monkeypatch.setattr(queue, 'remote_claims', lambda: ['old'])
    seen = []
    def choose(*args, **kwargs):
        seen.append(kwargs['excluded'])
        return {'records': []}
    monkeypatch.setattr(queue, 'select', choose)
    assert queue.replenish(db, dict(index='i', manifest='m', manifest_sha256='s', seed='x')) == 0
    assert seen == [{'old'}]


def test_replenishment_dedupes_normalized_english_before_queue(tmp_path, monkeypatch):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    monkeypatch.setattr(queue, 'remote_claims', lambda: [])
    records = [
        {'id': 'first', 'domain': 'english',
         'candidate': {'instruction': 'Is P true?', 'response': 'YES'},
         'origins': [{'line': 1}]},
        {'id': 'second', 'domain': 'english',
         'candidate': {'instruction': '  is p TRUE? ', 'response': 'yes'},
         'origins': [{'line': 2}]},
    ]
    monkeypatch.setattr(queue, 'select', lambda *a, **k: {'records': records, 'errors': []})
    monkeypatch.setattr(queue, 'mechanical_keys', lambda rows: {
        row['id']: queue.domain_content_key(
            {'task': {'domain': row['domain']}, 'candidate': row['candidate']}) for row in rows})
    monkeypatch.setattr(queue, 'plan', lambda inventory: [inventory['records']])
    assert queue.replenish(db, dict(index='i', manifest='m', manifest_sha256='s',
                                    seed='x', name='frontier-sonnet-test')) == 2
    job = json.loads(db.execute('SELECT inventory FROM jobs').fetchone()[0])
    assert [row['id'] for row in job['records']] == ['first']
    assert job['records'][0]['origins'] == [{'line': 1}, {'line': 2}]
    assert job['mechanical_duplicates_removed'] == 1
    assert [tuple(row) for row in db.execute(
        'SELECT id,representative_id FROM dedupe_aliases').fetchall()] == [
        ('second', 'first')]
    assert set(row[0] for row in db.execute('SELECT id FROM seen')) == {'first', 'second'}
    assert db.execute('SELECT count(*) FROM seen').fetchone()[0] == (
        sum(len(json.loads(row[0])['records']) for row in db.execute('SELECT inventory FROM jobs'))
        + db.execute('SELECT count(*) FROM dedupe_aliases').fetchone()[0])


def test_mechanical_dedup_keeps_strict_c_case_and_spacing(tmp_path, monkeypatch):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    monkeypatch.setattr(queue, 'remote_claims', lambda: [])
    records = [
        {'id': 'a', 'domain': 'strict_c', 'candidate': {'instruction': 'x',
         'code': 'char *s="a  b";', 'testbench': 'int main(void){return 0;}'},
         'origins': [{'line': 1}]},
        {'id': 'b', 'domain': 'strict_c', 'candidate': {'instruction': 'x',
         'code': 'char *s="a b";', 'testbench': 'int main(void){return 0;}'},
         'origins': [{'line': 2}]},
    ]
    monkeypatch.setattr(queue, 'select', lambda *a, **k: {'records': records, 'errors': []})
    monkeypatch.setattr(queue, 'mechanical_keys', lambda rows: {
        row['id']: queue.domain_content_key(
            {'task': {'domain': row['domain']}, 'candidate': row['candidate']}) for row in rows})
    monkeypatch.setattr(queue, 'plan', lambda inventory: [inventory['records']])
    queue.replenish(db, dict(index='i', manifest='m', manifest_sha256='s',
                             seed='x', name='frontier-sonnet-test', domain='strict_c'))
    job = json.loads(db.execute('SELECT inventory FROM jobs').fetchone()[0])
    assert [row['id'] for row in job['records']] == ['a', 'b']
    assert db.execute('SELECT count(*) FROM dedupe_aliases').fetchone()[0] == 0


def test_mechanical_dedup_uses_union_of_content_and_family_keys():
    def record(identity, instruction, mood):
        return {'id':identity,'domain':'english',
            'candidate':{'instruction':instruction,'response':'Yes','evidence':'P'},
            'origins':[{'raw_json':json.dumps({'source':'generator',
                '_check':{'kind':'syllogism','mood':mood,'figure':2,'claim':mood=='AOO'},
                'generation':{'format':'v1','skeleton_id':instruction}})}]}
    rows = [record('base','P?','AOO'), record('content','P?','AAA'),
            record('family','Q?','AOO'), record('new','R?','EAE')]
    unique, aliases = queue.dedupe_records(rows, keys=queue.mechanical_keys(rows))
    assert [row['id'] for row in unique] == ['base','new']
    assert [(row[0],row[2]) for row in aliases] == [
        ('content','base'),('family','base')]


def test_reconcile_removes_only_queued_duplicates(tmp_path, monkeypatch):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    def record(identity, instruction):
        return {'id': identity, 'domain': 'english',
                'candidate': {'instruction': instruction, 'response': 'Yes'},
                'origins': [{'id': identity}]}
    inventories = [
        {'records': [record('done', 'Is P true?')]},
        {'records': [record('queued-dupe', ' is p TRUE? '), record('queued-new', 'Is Q true?')]},
        {'records': [record('held-dupe', 'IS P TRUE?')]},
    ]
    for number, (phase, inventory) in enumerate(zip(('done', 'queued', 'held'), inventories)):
        db.execute('INSERT INTO jobs(number,run,inventory,phase) VALUES (?,?,?,?)',
                   (number, str(number), json.dumps(inventory), phase))
    db.commit()
    monkeypatch.setattr(queue, 'mechanical_keys', lambda rows: {
        row['id']: queue.domain_content_key(
            {'task': {'domain': row['domain']}, 'candidate': row['candidate']}) for row in rows})
    assert queue.reconcile_queue_dedup(db) == 2
    queued = json.loads(db.execute("SELECT inventory FROM jobs WHERE phase='queued'").fetchone()[0])
    assert [record['id'] for record in queued['records']] == ['queued-new']
    assert queued['mechanical_duplicates_removed'] == 1
    assert db.execute("SELECT count(*) FROM jobs WHERE phase='held'").fetchone()[0] == 1
    assert set(row[0] for row in db.execute('SELECT id FROM dedupe_aliases')) == {
        'queued-dupe', 'held-dupe'}


@pytest.mark.parametrize('status', ['judge_reject', 'judge_uncertain', 'oracle_fail', 'oracle_unavailable'])
def test_nonaccepts_never_sign(status, monkeypatch):
    monkeypatch.setattr(queue, 'receive_batch', lambda **kw: pytest.fail('must not sign'))
    queue.preserve({'result': json.dumps({'outcomes': [{'status': status}]})}, {})


def test_only_explicit_english_repair_is_queued_once(tmp_path):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    inventory = {'records': [{'id': 'parent', 'domain': 'english',
        'candidate': {'instruction': 'P?', 'response': 'No'}, 'origins': [{'line': 1}]}]}
    job = {'run': 'source', 'inventory': json.dumps(inventory)}
    result = {'outcomes': [{'id': 'parent', 'status': 'judge_repair'}]}
    assert queue.enqueue_repairs(db, job, result) == 1
    assert queue.enqueue_repairs(db, job, result) == 0
    row = db.execute('SELECT parent_id,source_run,phase FROM repairs').fetchone()
    assert tuple(row) == ('parent', 'source', 'queued')


def test_repair_revision_reenters_sonnet_queue_with_parent_link(tmp_path):
    db = queue.open_queue(tmp_path / 'q.sqlite3')
    db.execute("INSERT INTO repairs(parent_id,source_run,run,phase) VALUES ('p','s','r','inflight')")
    revision = {'records': [{'id': 'child', 'parent_id': 'p', 'domain': 'english',
        'candidate': {'instruction': 'P?', 'response': 'Yes'}, 'origins': [{'kind': 'model_revision'}]}],
        'errors': [], 'training_eligible': False}
    queue.enqueue_revision(db, {'parent_id': 'p', 'run': 'r'}, revision)
    job = db.execute('SELECT run,inventory,phase FROM jobs').fetchone()
    assert job['run'] == 'r-review' and job['phase'] == 'queued'
    assert json.loads(job['inventory'])['records'][0]['parent_id'] == 'p'
    assert db.execute("SELECT phase FROM repairs WHERE parent_id='p'").fetchone()[0] == 'done'


def test_existing_accepted_evidence_is_reauthenticated(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, 'ROOT', tmp_path)
    (tmp_path / '.logs' / 'fixture-batch-000').mkdir(parents=True)
    monkeypatch.setattr(queue, 'receive_batch', lambda **kw: pytest.fail('already received'))
    calls = []
    monkeypatch.setattr(queue.subprocess, 'run', lambda cmd, **kw: calls.append(cmd))
    config = {key: key for key in ('policy', 'policy_sha256', 'owner_key', 'database')}
    queue.preserve({'run': 'fixture', 'result': json.dumps({'outcomes': [{'status': 'judge_accept'}]})}, config)
    assert 'finalize_frontier_run.py' in calls[0][1]
    assert '--all-reviews' in calls[0]


def test_only_transport_failures_retry():
    assert queue.transport_error(subprocess.CalledProcessError(255, ['ssh']))
    assert queue.transport_error(subprocess.TimeoutExpired(['scp'], 30))
    assert not queue.transport_error(ValueError('bad signature'))
    assert not queue.transport_error(subprocess.CalledProcessError(1, ['signer']))


def test_atomic_state_roundtrip(tmp_path):
    path = tmp_path / 'status.json'
    queue.atomic_json(path, {'status': 'first'})
    queue.atomic_json(path, {'status': 'second'})
    assert json.loads(path.read_text()) == {'status': 'second'}
    assert len(list(tmp_path.iterdir())) == 1


def test_controller_replenishes_signs_and_drains_two_pages(tmp_path, monkeypatch):
    import threading
    import time
    monkeypatch.setattr(queue, 'ROOT', tmp_path)
    monkeypatch.setattr(queue, 'DISPATCH_SPACING', 0)
    (tmp_path / '.logs').mkdir()
    mutex = threading.Lock()
    current, peak, pages = 0, 0, 0
    reviewed, preserved = [], []
    def replenish(db, config):
        nonlocal pages
        if pages == 2:
            return 0
        with db:
            for number in range(pages * 12, (pages + 1) * 12):
                db.execute('INSERT INTO jobs(number,run,inventory) VALUES (?,?,?)',
                           (number, f'fixture-{number}', '{}'))
        pages += 1
        return 48
    def review(job, state):
        nonlocal current, peak
        with mutex:
            current += 1
            peak = max(peak, current)
        time.sleep(0.015)
        with mutex:
            current -= 1
            reviewed.append(job['number'])
        return {'outcomes': [{'status': 'judge_accept'}]}
    def preserve(job, config):
        assert job['number'] in reviewed
        preserved.append(job['number'])
    monkeypatch.setattr(queue, 'replenish', replenish)
    monkeypatch.setattr(queue, 'review', review)
    monkeypatch.setattr(queue, 'preserve', preserve)
    monkeypatch.setattr(queue, 'check_policy', lambda config: None)
    monkeypatch.setattr(queue, 'release', lambda *args: None)
    state = tmp_path / 'state'
    queue.run({}, state)
    assert sorted(reviewed) == sorted(preserved) == list(range(24))
    assert 1 < peak <= queue.MAX_WORKERS
    with queue.open_queue(state / 'queue.sqlite3') as db:
        assert dict(db.execute('SELECT phase,count(*) FROM jobs GROUP BY phase')) == {'done': 24}
    assert json.loads((state / 'status.json').read_text())['status'] == 'exhausted'


@pytest.mark.parametrize('value,missing_ok,expected', [
    (None, True, None),
    ({'outcomes': [{'id': 'x', 'status': 'judge_accept'}]}, True, 'judge_accept'),
])
def test_saved_completion_recovery_never_invokes_model(value, missing_ok, expected, monkeypatch):
    calls = []
    def remote(command, **kwargs):
        calls.append(command)
        return subprocess.CompletedProcess(command, 0, stdout=json.dumps(value))
    monkeypatch.setattr(queue.subprocess, 'run', remote)
    result = queue.completed_result({'run': 'fixture', 'inventory': json.dumps({'records': [{'id': 'x'}]})},
                                    missing_ok=missing_ok)
    assert (result['outcomes'][0]['status'] if result else None) == expected
    assert len(calls) == 1
    assert 'run_frontier_history.py' not in calls[0][-1]


def test_saved_completion_rejects_wrong_identity(monkeypatch):
    monkeypatch.setattr(queue.subprocess, 'run', lambda command, **kwargs:
        subprocess.CompletedProcess(command, 0, stdout='{"outcomes":[{"id":"wrong","status":"judge_accept"}]}'))
    with pytest.raises(ValueError, match='identities differ'):
        queue.completed_result({'run': 'fixture', 'inventory': json.dumps({'records': [{'id': 'x'}]})})


def test_launch_transport_avoids_unauthenticated_probe_bursts():
    assert 'ProxyCommand=none' in queue.SSH
    assert queue.DISPATCH_SPACING >= 1
