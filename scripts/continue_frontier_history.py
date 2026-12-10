"""Drain a pinned historical census with ten reviewers and owner-side preservation.

Run on hp. Maple executes the existing judge-only workflow; keys never move.
Interrupted inference is held, never replayed. Restart safely resumes signing.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time

from complete_frontier_batch import REMOTE_ROOT, receive_batch
from export_frontier_training import export
from frontier_acceptance import domain_content_key, domain_dedupe_keys, domain_family_key
from run_frontier_history import plan
from select_frontier_history import select
from select_tier_candidates import select_tier, select_admitted
import tier_judge_view as tier
from cmsamples_index import load_index
import teacher_judge_workflow as shared

ROOT = Path(__file__).resolve().parents[1]
SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
       '-o', 'ProxyCommand=none', '-o', 'ServerAliveInterval=30',
       '-o', 'ServerAliveCountMax=3', 'maple']
DISPATCH_SPACING = 1.0
_ACTIVE_CONFIG = {}


def atomic_json(path, value):
    fd, name = tempfile.mkstemp(prefix='.' + path.name, dir=path.parent)
    try:
        with os.fdopen(fd, 'w') as stream:
            stream.write(shared._json(value))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        directory = os.open(path.parent, os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(name):
            os.unlink(name)


@contextmanager
def controller_lock(path):
    with path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def claude_available(timeout=90):
    """One cheap call on Maple: False while Claude's usage window is exhausted or access is disabled.

    A drill switch: while the file named by CMODELS_CLAUDE_UNAVAILABLE_FILE exists, report unavailable without a call,
    so the pause and resume path can be exercised on the real run without waiting for a usage limit.
    """
    flag = os.environ.get('CMODELS_CLAUDE_UNAVAILABLE_FILE')
    if flag and Path(flag).exists():
        return False
    try:
        out = subprocess.run(SSH + ['cd /tmp && timeout 80 ~/.local/bin/claude --print --model sonnet --max-turns 1 '
                                    '"reply ok" < /dev/null 2>&1 | head -c 300'],
                             capture_output=True, text=True, timeout=timeout).stdout.lower()
    except Exception:
        return False
    return bool(out.strip()) and not any(w in out for w in ('limit', 'disabled', 'error', 'unauthorized'))


def open_queue(path):
    db = sqlite3.connect(path, timeout=30)
    db.row_factory = sqlite3.Row
    db.execute('PRAGMA synchronous=FULL')
    db.executescript("""
        CREATE TABLE IF NOT EXISTS seen (id TEXT PRIMARY KEY);
        CREATE TABLE IF NOT EXISTS call_budget (id INTEGER PRIMARY KEY CHECK (id=1), ceiling INTEGER NOT NULL, reserved INTEGER NOT NULL DEFAULT 0);
        CREATE TABLE IF NOT EXISTS call_budget_changes (
          id INTEGER PRIMARY KEY AUTOINCREMENT, old_ceiling INTEGER NOT NULL,
          new_ceiling INTEGER NOT NULL, changed_unix REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS seen_content (
          content_key TEXT PRIMARY KEY, representative_id TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS dedupe_aliases (
          id TEXT PRIMARY KEY, content_key TEXT NOT NULL,
          representative_id TEXT NOT NULL, record TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs (
          number INTEGER PRIMARY KEY, run TEXT UNIQUE NOT NULL,
          inventory TEXT NOT NULL, phase TEXT NOT NULL DEFAULT 'queued',
          result TEXT, error TEXT);
        CREATE TABLE IF NOT EXISTS repairs (
          parent_id TEXT PRIMARY KEY, source_run TEXT NOT NULL,
          run TEXT UNIQUE NOT NULL, phase TEXT NOT NULL DEFAULT 'queued',
          revision TEXT, error TEXT);
    """)
    return db


def mechanical_keys(records):
    keys = {}
    strict = []
    for record in records:
        if record['domain'] == 'english':
            keys[record['id']] = domain_dedupe_keys(record)
        elif record['domain'] in tier.TIER_DOMAINS:
            # Content only: structure families are recorded for dataset-time capping (D-20261002-14).
            keys[record['id']] = ('content:' + domain_content_key(record),)
        elif record['domain'] == 'strict_c':
            strict.append({'id': record['id'], 'candidate': record['candidate']})
        else:
            raise ValueError('Unknown historical domain')
    if strict:
        command = ['env', 'PYTHONDONTWRITEBYTECODE=1',
                   'PYTHONPATH=/home/user/c-models/strict_c_pipeline',
                   '/home/user/c-models/.ci-venv/bin/python',
                   '/home/user/c-models/scripts/strict_c_structural_keys.py']
        result = subprocess.run(SSH + [shlex.join(command)], input=shared._json(strict),
                                text=True, capture_output=True, check=True, timeout=120)
        observed = json.loads(result.stdout)
        if set(observed) != {record['id'] for record in strict}:
            raise ValueError('Strict-C analyzer dedup keys differ from requested records')
        keys.update({identity: ('structural:' + key,) for identity, key in observed.items()})
    return keys


def _keyset(value):
    return (value,) if isinstance(value, str) else tuple(value)


def dedupe_records(records, known=(), *, keys=None):
    """Collapse mechanically equivalent rows before any judge invocation."""
    representatives = dict(known)
    unique, aliases = [], []
    keys = mechanical_keys(records) if keys is None else keys
    if set(keys) != {record['id'] for record in records}:
        raise ValueError('Mechanical dedup keys do not cover exact records')
    for record in records:
        record_keys = _keyset(keys[record['id']])
        collision = next(((key, representatives[key]) for key in record_keys
                          if key in representatives), None)
        key, representative = collision if collision is not None else (record_keys[0], None)
        if representative is None:
            representatives.update((item, record['id']) for item in record_keys)
            unique.append(record)
            continue
        if representative == record['id']:
            continue
        aliases.append((record['id'], key, representative, shared._json(record)))
        local = next((item for item in unique if item['id'] == representative), None)
        if local is not None:
            for origin in record.get('origins', []):
                if origin not in local['origins']:
                    local['origins'].append(origin)
    return unique, aliases


def reconcile_queue_dedup(db):
    """Backfill content keys and remove only never-started duplicate work."""
    representatives = {}
    aliases = []
    with db:
        # Aliases for examined rows are durable evidence even when the row was
        # never placed in a job; do not rebuild the table from jobs alone.
        prior_aliases = [tuple(row) for row in db.execute(
            'SELECT id,content_key,representative_id,record FROM dedupe_aliases')]
        db.execute('DELETE FROM seen_content')
        db.execute('DELETE FROM dedupe_aliases')
        jobs = db.execute('SELECT number,inventory,phase FROM jobs ORDER BY number').fetchall()
        all_records = [record for job in jobs
                       for record in json.loads(job['inventory']).get('records', [])]
        keys = mechanical_keys(all_records) if all_records else {}
        for job in jobs:
            inventory = json.loads(job['inventory'])
            records = inventory.get('records', [])
            retained = []
            for record in records:
                record_keys = _keyset(keys[record['id']])
                collision = next(((key, representatives[key]) for key in record_keys
                                  if key in representatives), None)
                key, representative = (collision if collision is not None
                                       else (record_keys[0], record['id']))
                if representative != record['id']:
                    aliases.append((record['id'], key, representative, shared._json(record)))
                    if job['phase'] == 'queued':
                        continue
                else:
                    representatives.update((item, record['id']) for item in record_keys)
                retained.append(record)
            if job['phase'] == 'queued' and len(retained) != len(records):
                if retained:
                    inventory['records'] = retained
                    inventory['mechanical_duplicates_removed'] = (
                        inventory.get('mechanical_duplicates_removed', 0)
                        + len(records) - len(retained))
                    db.execute('UPDATE jobs SET inventory=? WHERE number=?',
                               (shared._json(inventory), job['number']))
                else:
                    db.execute('DELETE FROM jobs WHERE number=?', (job['number'],))
        db.executemany('INSERT INTO seen_content VALUES (?,?)', representatives.items())
        merged = {row[0]: row for row in prior_aliases}
        merged.update({row[0]: row for row in aliases})
        db.executemany('INSERT INTO dedupe_aliases VALUES (?,?,?,?)', merged.values())
    return len(aliases)


def recover(db, protected=()):
    # The old SSH child may still be running on Maple. Do not reuse its slot.
    with db:
        db.execute("UPDATE jobs SET phase='held', error='Controller interrupted; inspect remote before recovery' WHERE phase='inflight'")
        db.execute("UPDATE repairs SET phase='held', error='Controller interrupted; inspect remote before recovery' WHERE phase='inflight'")
        db.executemany(
            "UPDATE jobs SET phase='held', error='Protected historical hold; never replay' WHERE number=?",
            ((number,) for number in protected))


def protected_holds(state):
    path = state / 'protected-holds.json'
    if not path.exists():
        return frozenset()
    value = shared.read_json(path)
    if (not isinstance(value, list) or any(type(number) is not int or number < 0 for number in value)
            or len(value) != len(set(value))):
        raise ValueError('protected-holds.json must contain unique nonnegative job numbers')
    return frozenset(value)


def mark(db, number, phase, *, result=None, error=None):
    with db:
        db.execute('UPDATE jobs SET phase=?,result=COALESCE(?,result),error=? WHERE number=?',
                   (phase, shared._json(result) if result is not None else None, error, number))


def remote_claims():
    source = """import json,sqlite3
from pathlib import Path
p=Path('/home/user/c-models/.logs/teacher-judge-500-call-pilot.sqlite3')
with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as db:
 print(json.dumps([r[0] for r in db.execute('SELECT DISTINCT task_id FROM frontier_task_claims')]))
"""
    result = subprocess.run(SSH + [shlex.join(['python3', '-c', source])],
                            check=True, text=True, capture_output=True, timeout=45)
    values = json.loads(result.stdout)
    if not isinstance(values, list) or any(not isinstance(v, str) for v in values):
        raise ValueError('Invalid remote claims')
    return values


def reserve_calls(db, ceiling, amount):
    """Atomically reserve an entire job's judge upper bound."""
    if amount < 1:
        raise ValueError('reservation amount must be positive')
    db.execute("BEGIN IMMEDIATE")
    try:
        db.execute("INSERT OR IGNORE INTO call_budget(id,ceiling,reserved) VALUES(1,?,0)",(ceiling,))
        row=db.execute("SELECT reserved,ceiling FROM call_budget WHERE id=1").fetchone()
        reserved, stored_ceiling = row
        if ceiling < stored_ceiling or ceiling < reserved:
            db.rollback(); return False
        if ceiling > stored_ceiling:
            db.execute("UPDATE call_budget SET ceiling=? WHERE id=1", (ceiling,))
            db.execute("INSERT INTO call_budget_changes(old_ceiling,new_ceiling,changed_unix) VALUES (?,?,?)",
                       (stored_ceiling, ceiling, time.time()))
        if reserved + amount > ceiling:
            db.rollback(); return False
        db.execute("UPDATE call_budget SET reserved=reserved+? WHERE id=1",(amount,))
        db.commit(); return True
    except Exception:
        db.rollback(); raise


def reserve_call(db, ceiling):
    """Compatibility helper for callers reserving one invocation."""
    return reserve_calls(db, ceiling, 1)


def job_call_need(job):
    records = json.loads(job['inventory']).get('records', [])
    if not records:
        # Legacy fixture jobs have no inventory; retain one-call semantics for them.
        return 1
    return 2 * ((len(records) + 3) // 4)


def fit_job_to_budget(db, job, ceiling):
    """Fit a final job and preserve its excess as a new queued job."""
    row = db.execute('SELECT reserved FROM call_budget WHERE id=1').fetchone()
    remaining = ceiling - (row[0] if row else 0)
    inventory = json.loads(job['inventory'])
    records = inventory.get('records', [])
    max_records = (remaining // 2) * 4
    if records and len(records) > max_records and max_records:
        excess = records[max_records:]
        inventory['records'] = records[:max_records]
        db.execute('UPDATE jobs SET inventory=? WHERE number=?',
                   (shared._json(inventory), job['number']))
        job['inventory'] = shared._json(inventory)
        next_number = db.execute('SELECT COALESCE(MAX(number),-1)+1 FROM jobs').fetchone()[0]
        queued_inventory = {**json.loads(job['inventory']), 'records': excess}
        db.execute('INSERT INTO jobs(number,run,inventory) VALUES (?,?,?)',
                   (next_number, f"{job['run']}-remainder", shared._json(queued_inventory)))
    return job

def replenish(db, config):
    excluded = {r[0] for r in db.execute('SELECT id FROM seen')}
    excluded.update(remote_claims())
    selection = None
    if config.get('selection_ids'):
        selection = json.loads(Path(config['selection_ids']).read_text())
        if (not isinstance(selection, list)
                or any(not isinstance(x, str) for x in selection)
                or len(selection) != len(set(selection))):
            raise ValueError('selection_ids must be a unique JSON string list')
    if config.get('domain') == 'strict_admitted':
        inventory = select_admitted(config['index'], config['manifest_sha256'], 1000,
                                    excluded=excluded, selection_ids=selection)
    elif config.get('domain') == 'tier':
        inventory = select_tier(config['index'], config['manifest_sha256'], 1000,
                                excluded=excluded, selection_ids=selection)
    else:
        inventory = select(config['index'], config['manifest'], config['manifest_sha256'],
                           1000, config['seed'], excluded=excluded, allow_short=True,
                           dedupe_catalog=config.get('dedupe_catalog'),
                           domain=config.get('domain', 'english'), selection_ids=selection)
    if not inventory['records']:
        return 0
    examined = len(inventory['records'])
    known = db.execute('SELECT content_key,representative_id FROM seen_content').fetchall()
    if config.get('cmsamples'):
        cm = load_index(Path(config['cmsamples']))
        known = list(known) + [(f'content:{key}', 'cmSamples') for key in cm.content_keys]
    keys = mechanical_keys(inventory['records'])
    records, aliases = dedupe_records(inventory['records'], known, keys=keys)
    selected_ids = [record['id'] for record in inventory['records']]
    if not records:
        with db:
            db.executemany('INSERT OR IGNORE INTO seen VALUES (?)', ((i,) for i in selected_ids))
            db.executemany('INSERT OR IGNORE INTO dedupe_aliases VALUES (?,?,?,?)', aliases)
        return examined
    inventory = {**inventory, 'records': records,
                 'mechanical_duplicates_removed': len(aliases)}
    batches = plan(inventory)
    number = db.execute('SELECT COALESCE(MAX(number),-1)+1 FROM jobs').fetchone()[0]
    with db:
        db.executemany('INSERT OR IGNORE INTO seen VALUES (?)', ((i,) for i in excluded | set(selected_ids)))
        db.executemany('INSERT OR IGNORE INTO dedupe_aliases VALUES (?,?,?,?)', aliases)
        db.executemany('INSERT INTO seen_content VALUES (?,?)',
                       ((key, record['id']) for record in records
                        for key in _keyset(keys[record['id']])))
        for batch in batches:
            run = f"{config['name']}-{number:06d}"
            value = {**inventory, 'records': batch}
            db.execute('INSERT INTO jobs(number,run,inventory) VALUES (?,?,?)',
                       (number, run, shared._json(value)))
            number += 1
    return examined


def verify_remote_root(config):
    remote_root = config['remote_root']
    if not Path(remote_root).is_absolute() or Path(remote_root).is_symlink():
        raise ValueError('remote_root must be an absolute regular path')
    head_probe = ('import subprocess,sys; p=sys.argv[1]; '
                  'h=subprocess.run(["git","-C",p,"rev-parse","--verify","HEAD"],capture_output=True,text=True); '
                  's=subprocess.run(["git","-C",p,"status","--porcelain","--untracked-files=all"],capture_output=True,text=True); '
                  'print(h.stdout.strip()); raise SystemExit(0 if h.returncode==0 and s.returncode==0 and not s.stdout else 1)')
    for attempt in range(4):  # a stale SSH control socket answers 255 once; the root itself is not at fault
        try:
            result = subprocess.run(SSH + [shlex.join(['python3', '-c', head_probe, remote_root])],
                                    check=False, text=True, capture_output=True, timeout=45)
        except subprocess.TimeoutExpired:
            result = subprocess.CompletedProcess([], 255, '', '')
        if result.returncode != 255:
            break
        time.sleep(5)
    if result.returncode != 0:
        raise ValueError('Maple runtime root is missing, dirty, or not a git worktree')
    observed_head = result.stdout.splitlines()[0].strip() if result.stdout.splitlines() else ''
    if observed_head != config['remote_commit']:
        raise ValueError('Maple runtime HEAD does not match remote_commit')
    return Path(remote_root)


def check_policy(config):
    verify_remote_root(config)
    raw = Path(config['policy']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != config['policy_sha256']:
        raise ValueError('Signing policy changed')
    policy = json.loads(raw)
    names = list(policy['source_pins'])
    if any(not isinstance(name, str) or Path(name).is_absolute() or '..' in Path(name).parts
           for name in names):
        raise ValueError('Signing policy contains an unsafe source path')
    probe = '''import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[2]).resolve()
names=json.loads(sys.argv[1])
out={}
for name in names:
 p=(root/name).resolve()
 if root not in p.parents or not p.is_file() or p.is_symlink():
  raise SystemExit('unsafe or missing pinned runtime')
 out[name]=hashlib.sha256(p.read_bytes()).hexdigest()
print(json.dumps(out,sort_keys=True))
'''
    result = subprocess.run(
        SSH + [shlex.join(['python3', '-c', probe, shared._json(names), config['remote_root']])],
        check=True, text=True, capture_output=True, timeout=45)
    observed = json.loads(result.stdout)
    for name, pin in policy['source_pins'].items():
        if observed.get(name) != pin:
            raise ValueError(f'Pinned Maple runtime changed: {name}; drain then qualify a new policy')
    return policy


def completed_result(job, config=None, *, missing_ok=False):
    remote_root = Path((config or {}).get('remote_root', REMOTE_ROOT))
    directory = remote_root / '.logs' / job['run']
    source = '''import json,sys
from pathlib import Path
p=Path(sys.argv[1])
complete=p/'completed-000.json'
print(complete.read_text() if complete.is_file() and (p/'result.json').is_file() else 'null')
'''
    response = subprocess.run(SSH + [shlex.join(['python3', '-c', source, str(directory)])],
                              check=True, capture_output=True, text=True, timeout=45)
    result = json.loads(response.stdout)
    if result is None and missing_ok:
        return None
    expected = {r['id'] for r in json.loads(job['inventory'])['records']}
    outcomes = result['outcomes']
    if len(outcomes) != len(expected) or {r['id'] for r in outcomes} != expected:
        raise ValueError('Completed batch identities differ from queued inventory')
    allowed = {'oracle_fail', 'oracle_unavailable', 'judge_accept', 'judge_reject',
               'judge_uncertain', 'judge_repair'}
    if any(row['status'] not in allowed for row in outcomes):
        raise ValueError('Unknown terminal outcome')
    return result


def review(job, state, config=None):
    config = config or _ACTIVE_CONFIG
    inventory = json.loads(job['inventory'])
    local = state / (job['run'] + '.inventory.json')
    if local.exists():
        if shared.read_json(local) != inventory:
            raise ValueError('Queued inventory changed')
    else:
        shared._write(local, shared._json(inventory))
    remote_root = Path(config['remote_root'])
    remote = remote_root / '.logs' / local.name
    subprocess.run(['scp', '-q', '-o', 'BatchMode=yes', '-o', 'ProxyCommand=none',
                    '-o', 'ConnectTimeout=15', str(local), f'maple:{remote}'],
                   check=True, timeout=90)
    command = ['env', '--chdir=' + str(remote_root),
               *([f"CMODELS_SONNET_MODEL={config['sonnet_model']}"] if config.get('sonnet_model') else []),
               *(['STRICT_C_STATE_PROOF=1'] if config.get('domain') == 'strict_admitted' else []),
               str(remote_root / '.ci-venv/bin/python'), '-u',
               'scripts/run_frontier_history.py', str(remote),
               str(remote_root / '.logs' / job['run']), '--inventory-sha256',
               shared._digest(local), '--judge', 'sonnet', '--execute']
    with (state / (job['run'] + '.log')).open('ab', buffering=0) as log:
        subprocess.run(SSH + [shlex.join(command)], stdout=log, stderr=log,
                       check=True, timeout=14400)
    return completed_result(job, config)


def enqueue_repairs(db, job, result):
    """Queue each explicit English repair verdict once; rejects are not rewritten."""
    repair_outcomes = [row for row in result['outcomes'] if row['status'] == 'judge_repair']
    if not repair_outcomes:
        return 0
    records = {row['id']: row for row in json.loads(job['inventory'])['records']}
    queued = 0
    with db:
        for outcome in repair_outcomes:
            record = records[outcome['id']]
            if record['domain'] not in ('english', 'strict_c'):
                # Tier rows are authored data: a repair verdict is terminal, never rewritten.
                continue
            name = f"{job['run']}-repair-{outcome['id'][:12]}"
            before = db.total_changes
            db.execute('INSERT OR IGNORE INTO repairs(parent_id,source_run,run) VALUES (?,?,?)',
                       (outcome['id'], job['run'], name))
            queued += db.total_changes - before
    return queued


def repair(repair_job, config):
    remote_root = Path(config['remote_root'])
    source = remote_root / '.logs' / (repair_job['source_run'] + '-batch-000')
    output = remote_root / '.logs' / repair_job['run']
    command = ['env', '--chdir=' + str(remote_root),
               str(remote_root / '.ci-venv/bin/python'), '-u',
               'scripts/repair_frontier_history.py', str(source), '--id',
               repair_job['parent_id'], '--output', str(output)]
    subprocess.run(SSH + [shlex.join(command)], check=True, timeout=1800)
    probe = ['python3', '-c',
             'import pathlib,sys;print((pathlib.Path(sys.argv[1])/"revision.inventory.json").read_text())',
             str(output)]
    result = subprocess.run(SSH + [shlex.join(probe)], check=True, text=True,
                            capture_output=True, timeout=45)
    inventory = json.loads(result.stdout)
    if (inventory.get('errors') or len(inventory.get('records', [])) != 1
            or inventory['records'][0].get('parent_id') != repair_job['parent_id']
            or inventory['records'][0].get('domain') not in ('english', 'strict_c')):
        raise ValueError('Opus repair inventory is incomplete or outside English/strict-C scope')
    return inventory


def enqueue_revision(db, repair_job, inventory):
    record = inventory['records'][0]
    keys = domain_dedupe_keys(record)
    representative = None
    key = keys[0]
    for candidate_key in keys:
        representative = db.execute(
            'SELECT representative_id FROM seen_content WHERE content_key=?',
            (candidate_key,)).fetchone()
        if representative:
            key = candidate_key
            break
    with db:
        if representative:
            db.execute('INSERT OR IGNORE INTO dedupe_aliases VALUES (?,?,?,?)',
                       (record['id'], key, representative[0], shared._json(record)))
        else:
            number = db.execute('SELECT COALESCE(MAX(number),-1)+1 FROM jobs').fetchone()[0]
            db.execute('INSERT INTO jobs(number,run,inventory) VALUES (?,?,?)',
                       (number, repair_job['run'] + '-review', shared._json(inventory)))
            db.execute('INSERT OR IGNORE INTO seen VALUES (?)', (record['id'],))
            db.executemany('INSERT INTO seen_content VALUES (?,?)',
                           ((candidate_key, record['id']) for candidate_key in keys))
        db.execute("UPDATE repairs SET phase='done',revision=?,error=NULL WHERE parent_id=?",
                   (shared._json(inventory), repair_job['parent_id']))


def preserve(job, config):
    result = json.loads(job['result'])
    if not any(r['status'] == 'judge_accept' for r in result['outcomes']):
        return
    name = job['run'] + '-batch-000'
    destination = ROOT / '.logs' / name
    if not destination.exists():
        receive_batch(run_name=name, destination=destination, policy_path=Path(config['policy']),
                      policy_sha256=config['policy_sha256'], judge_key=Path(config['judge_key']),
                      remote_root=Path(config['remote_root']))
    # Existing evidence is always reauthenticated; SQLite admission is idempotent.
    subprocess.run([sys.executable, str(ROOT / 'scripts/finalize_frontier_run.py'),
                    str(destination), '--all-reviews', '--policy', config['policy'],
                    '--policy-sha256', config['policy_sha256'], '--owner-key', config['owner_key'],
                    '--database', config['database']], check=True, timeout=300)


def transport_error(error):
    return (isinstance(error, subprocess.TimeoutExpired)
            or isinstance(error, subprocess.CalledProcessError) and error.returncode == 255)


def bridge_error_before_model(error, job, config):
    """Identify a bridge failure with no completed model call to preserve."""
    if not transport_error(error):
        return False
    run_dir = Path(config.get('remote_root', REMOTE_ROOT)) / '.logs' / job['run']
    if run_dir.is_dir():
        return not any(path.is_dir() and path.name.startswith('call-')
                       and (path / 'result.json').is_file()
                       for path in run_dir.iterdir())
    # A remote root is normally not mounted on hp; a transport refusal before
    # the remote run is created is therefore the safe default classification.
    return True


def bridge_error_signature(error, job):
    """Stable breaker key independent of run paths and inventory digests."""
    action = job.get('bridge_action') or job.get('action') or 'agent'
    return f"{action}:{type(error).__name__}"


def release(config, state):
    if config['name'].startswith('frontier-sonnet-evalout-'):
        return  # Model-output evaluation records are never exported as training rows (D-20261002-18).
    with sqlite3.connect(Path(config['database']).as_uri() + '?mode=ro', uri=True) as db:
        count = db.execute('SELECT count(*) FROM accepted_samples').fetchone()[0]
    if count == 0:
        return  # A fresh run has nothing to release yet.
    latest = state / 'latest-release.json'
    if latest.exists() and shared.read_json(latest)['rows'] == count:
        return
    # Fresh path leaves a failed/partial export untouched.
    destination = state / ('release-' + str(time.time_ns()))
    receipt = export(config['database'], destination, config['owner_key'], 'D-20260918-01')
    atomic_json(latest, receipt)


MAX_WORKERS = 30
# D-20261002-97: a release is a FULL signed export of the accepted database (about 550 MB and growing), written after every
# change at most once per RELEASE_SECONDS: 300 filled hp's disk at 6 GB per hour while judging; supervisors set 3600.
RELEASE_SECONDS = int(os.environ.get('CMODELS_RELEASE_SECONDS', '300'))
GLOBAL_SLOT_LIMIT = 30


def capacity(db, running, max_workers=MAX_WORKERS):
    ambiguous = db.execute(
        "SELECT count(*) FROM jobs WHERE phase='held' "
        "AND error LIKE 'Controller interrupted;%'").fetchone()[0]
    return max(0, min(max_workers - running,
                      GLOBAL_SLOT_LIMIT - ambiguous - running))


def run(config, state, max_workers=MAX_WORKERS):
    global _ACTIVE_CONFIG
    _ACTIVE_CONFIG = config
    os.umask(0o077)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # One controller for this repository, even if a second state path is supplied.
    with controller_lock(ROOT / '.logs/frontier-sonnet-controller.lock'):
        recorded = state / 'config.json'
        if recorded.exists() and shared.read_json(recorded) != config:
            raise ValueError('Controller configuration changed')
        if not recorded.exists():
            shared._write(recorded, shared._json(config))
        db = open_queue(state / 'queue.sqlite3')
        protected = protected_holds(state)
        recover(db, protected)
        reconcile_queue_dedup(db)
        futures, repair_futures, exhausted, last_release, last_recovery = {}, {}, False, 0, 0
        bridge_streak = 0
        bridge_signature = None
        claude_blocked, next_probe = False, 0.0
        try:
            with (ThreadPoolExecutor(max_workers=max_workers) as pool,
                  ThreadPoolExecutor(max_workers=1) as repair_pool):
                while True:
                    for future in list(futures):
                        if not future.done():
                            continue
                        job = futures.pop(future)
                        try:
                            mark(db, job['number'], 'reviewed', result=future.result())
                        except Exception as error:
                            mark(db, job['number'], 'held', error=repr(error))
                            next_probe = 0.0  # a failed batch may mean the window just closed: probe before dispatching more
                            signature = bridge_error_signature(error, job)
                            if bridge_error_before_model(error, job, config) and signature == bridge_signature:
                                bridge_streak += 1
                            elif bridge_error_before_model(error, job, config):
                                bridge_signature, bridge_streak = signature, 1
                            else:
                                bridge_signature, bridge_streak = None, 0
                            if bridge_streak >= 3:
                                exhausted = True
                                atomic_json(state / 'PAUSE', {
                                    'status': 'bridge_circuit_breaker',
                                    'error': signature,
                                    'consecutive_failures': bridge_streak,
                                })
                    for future in list(repair_futures):
                        if not future.done():
                            continue
                        repair_job = repair_futures.pop(future)
                        try:
                            enqueue_revision(db, repair_job, future.result())
                        except Exception as error:
                            with db:
                                db.execute("UPDATE repairs SET phase='held',error=? WHERE parent_id=?",
                                           (repr(error), repair_job['parent_id']))
                    if time.monotonic() - last_recovery >= 300:
                        for job in db.execute("SELECT * FROM jobs WHERE phase='held'").fetchall():
                            if job['number'] in protected:
                                continue
                            try:
                                result = completed_result(job, config, missing_ok=True)
                            except Exception as error:
                                if not transport_error(error):
                                    raise
                            else:
                                if result is not None:
                                    mark(db, job['number'], 'reviewed', result=result)
                        last_recovery = time.monotonic()
                    for job in db.execute("SELECT * FROM jobs WHERE phase='reviewed' ORDER BY number").fetchall():
                        try:
                            preserve(job, config)
                        except Exception as error:
                            mark(db, job['number'], 'reviewed', error=repr(error))
                            if not transport_error(error):
                                raise
                            # No new dispatch while accepted evidence awaits transfer.
                            atomic_json(state / 'status.json', {'status': 'handoff_transport_wait',
                                        'job': job['run'], 'error': repr(error)})
                            time.sleep(300)
                            break
                        # D-20261001-07 forbids repair/revision dispatch entirely.
                        if config.get('allow_repairs', False):
                            enqueue_repairs(db, job, json.loads(job['result']))
                        mark(db, job['number'], 'done')
                    else:
                        if time.monotonic() - last_release >= RELEASE_SECONDS or not futures:
                            release(config, state)
                            last_release = time.monotonic()
                        check_policy(config)
                        slots = capacity(db, len(futures), max_workers)
                        if config.get('probe_claude') and time.monotonic() >= next_probe:
                            # A batch dispatched into an exhausted window burns its task claims without a verdict.
                            claude_blocked = not claude_available()
                            next_probe = time.monotonic() + (300 if claude_blocked else 600)
                            atomic_json(state / 'claude-probe.json', {'available': not claude_blocked, 'checked_unix': time.time()})
                        if claude_blocked:
                            slots = 0
                        if not (state / 'PAUSE').exists() and slots:
                            if not db.execute("SELECT 1 FROM jobs WHERE phase='queued' LIMIT 1").fetchone() and not exhausted:
                                exhausted = replenish(db, config) == 0
                            pending = db.execute("SELECT * FROM jobs WHERE phase='queued' ORDER BY number LIMIT ?", (slots,)).fetchall()
                            for row in pending:
                                job = dict(row)
                                job = fit_job_to_budget(db, job, config.get('call_ceiling', 10**9))
                                need = job_call_need(job)
                                if not reserve_calls(db, config.get('call_ceiling', 10**9), need):
                                    exhausted = True
                                    break
                                mark(db, job['number'], 'inflight')
                                futures[pool.submit(review, job, state)] = job
                                # Bound authentication bursts without serializing inference.
                                time.sleep(DISPATCH_SPACING)
                        if (config.get('allow_repairs', False)
                                and not (state / 'PAUSE').exists() and not repair_futures):
                            row = db.execute(
                                "SELECT * FROM repairs WHERE phase='queued' ORDER BY rowid LIMIT 1").fetchone()
                            if row and not reserve_calls(db, config.get('call_ceiling', 10**9), 1):
                                # D-20261002-04: each Opus repair costs one call against the ceiling.
                                exhausted = True
                            elif row:
                                repair_job = dict(row)
                                with db:
                                    db.execute("UPDATE repairs SET phase='inflight' WHERE parent_id=?",
                                               (repair_job['parent_id'],))
                                repair_futures[repair_pool.submit(repair, repair_job, config)] = repair_job
                        counts = dict(db.execute('SELECT phase,count(*) FROM jobs GROUP BY phase'))
                        status = ('paused' if (state / 'PAUSE').exists() else
                                  'exhausted' if exhausted and not futures else 'running')
                        repair_counts = dict(db.execute(
                            'SELECT phase,count(*) FROM repairs GROUP BY phase'))
                        revoked = db.execute('SELECT count(*) FROM dedupe_aliases').fetchone()[0]
                        release_status = {}
                        latest_release = state / 'latest-release.json'
                        if latest_release.is_file():
                            release_status = shared.read_json(latest_release)
                        atomic_json(state / 'status.json', {'status': status, 'jobs': counts,
                                    'repairs': repair_counts, 'active_workers': len(futures),
                                    'active_repair_workers': len(repair_futures), 'pid': os.getpid(),
                                    'updated_unix': time.time(), 'max_workers': max_workers,
                                    'deduplication': {
                                        'revoked_queue_aliases': revoked,
                                        'unique_training_rows': release_status.get('rows'),
                                        'unique_training_domains': release_status.get('domains', {}),
                                    }})
                        if exhausted and not futures and not repair_futures and not repair_counts.get('queued'):
                            return
                        if not futures and capacity(db, 0, max_workers) == 0:
                            raise RuntimeError('Worker capacity consumed by ambiguous held jobs; inspect before further dispatch')
                    if futures or repair_futures:
                        wait([*futures, *repair_futures], timeout=300, return_when=FIRST_COMPLETED)
                    else:
                        time.sleep(300)
        finally:
            db.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--state', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=MAX_WORKERS)
    args = parser.parse_args()
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f'--workers must be an integer from 1 through {MAX_WORKERS}')
    config = shared.read_json(args.config)
    required = {'name', 'seed', 'index', 'manifest', 'manifest_sha256', 'policy',
                'policy_sha256', 'judge_key', 'owner_key', 'database', 'dedupe_catalog', 'call_ceiling', 'selection_ids',
                'domain', 'allow_repairs', 'remote_root', 'remote_commit'}
    if set(config) - {'sonnet_model', 'probe_claude'} != required or not re.fullmatch(r'frontier-sonnet-[a-z0-9-]{1,48}', config['name']):
        parser.error('Exact controller configuration and safe unique name required')
    if type(config['call_ceiling']) is not int or config['call_ceiling'] < 1:
        parser.error('call_ceiling must be a positive integer')
    if config.get('sonnet_model') not in (None, 'claude-sonnet-5', 'claude-sonnet-5-5'):
        parser.error('sonnet_model must be claude-sonnet-5 or claude-sonnet-5-5')
    if type(config['allow_repairs']) is not bool:
        parser.error('allow_repairs must be a boolean')
    if (not isinstance(config['remote_root'], str) or not Path(config['remote_root']).is_absolute()
            or not re.fullmatch(r'[0-9a-f]{40}', config['remote_commit'])):
        parser.error('remote_root must be absolute and remote_commit must be a 40-hex SHA')
    if config['domain'] not in ('english', 'tier', 'strict_admitted'):
        parser.error('This continuation handles English, tier (teacher/judge) or admitted strict-C candidates only')
    if config['domain'] == 'tier' and config['allow_repairs']:
        parser.error('Tier candidates are authored data; allow_repairs must be false')
    for key in ('index', 'manifest', 'policy', 'owner_key', 'database', 'dedupe_catalog', 'selection_ids'):
        path = Path(config[key])
        if not path.is_absolute() or not path.is_file() or path.is_symlink():
            parser.error(f'Existing absolute regular {key} required')
    state = args.state.resolve()
    try:
        run(config, state, args.workers)
    except Exception as error:
        # A competing controller must not overwrite the actual owner's status.
        if not isinstance(error, BlockingIOError) and state.exists():
            atomic_json(state / 'failure.json', {'status': 'stopped', 'error': repr(error),
                        'pid': os.getpid(), 'updated_unix': time.time()})
        raise


if __name__ == '__main__':
    main()
