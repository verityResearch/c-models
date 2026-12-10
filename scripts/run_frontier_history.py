"""Bounded judge-only replay of unchanged, provenance-retaining historical candidates."""
import argparse
import json
from pathlib import Path
import subprocess

import fable_gpt55_transport as bridge
import teacher_judge_workflow as shared
from frontier_acceptance import domain_content_key, domain_family_key
from cli_judge_receipt import digest
from run_frontier_series import available_calls
import tier_judge_view as tier

ROOT = Path(__file__).resolve().parents[1]
# A strict-C sandbox check re-runs the pinned oracle and takes minutes per sample under load (D-20261002-27).
VERIFY_TIMEOUT = 1800


def invoke(action, output, payload):
    result = subprocess.run([str(ROOT/'.ci-venv/bin/python'),
        str(ROOT/'scripts/fable_gpt55_transport.py'), action, str(output)],
        input=shared._json(payload), text=True, capture_output=True, check=False, cwd=ROOT,
        timeout=VERIFY_TIMEOUT if action == 'verify-domain' else 330)
    if result.returncode:
        raise RuntimeError(f'Bridge {action} failed: {result.stderr[-2000:]}{result.stdout[-2000:]}')
    return json.loads(result.stdout)


def task_instruction(record):
    """Instruction text the task is claimed on; tier rows derive it from their structure."""
    if record['domain'] in tier.TIER_DOMAINS:
        return tier.instruction(record['domain'], record['candidate'])
    return record['candidate']['instruction']


BATCH_ROWS = 8  # rows per judge call pair; the task envelope and schema are paid once per batch (D-20261002-38)


def plan(inventory):
    if inventory.get('errors') or inventory.get('peer_id_content_conflicts'):
        raise ValueError('Resolve inventory errors or conflicting identities first')
    records = inventory['records']
    if not isinstance(records, list) or not 1 <= len(records) <= 1000:
        raise ValueError('Expected1..1000 explicit historical candidates')
    ids, contents, mechanical = set(), set(), set()
    for record in records:
        candidate, domain = record['candidate'], record['domain']
        bridge.validate_candidate({'domain': domain, 'instruction': task_instruction(record)}, candidate)
        identity = digest({'domain': domain, 'candidate': candidate})
        # Tier structure families are a dataset-time quota, not a duplicate (D-20261002-14).
        content_key = (domain_content_key(record) if domain in tier.TIER_DOMAINS
                       else domain_family_key(record))
        if (record['id'] in ids or identity in contents or content_key in mechanical
                or not record.get('origins')):
            raise ValueError('Duplicate candidate or missing source origins')
        ids.add(record['id'])
        contents.add(identity)
        mechanical.add(content_key)
    batches = []
    for domain in ('english', 'strict_c') + tier.TIER_DOMAINS:
        group = [row for row in records if row['domain'] == domain]
        batches.extend(group[i:i+BATCH_ROWS] for i in range(0, len(group), BATCH_ROWS))
    if sum(map(len, batches)) != len(records):
        raise ValueError('Unknown domain')
    return batches


def judge_call(run, phase, task, data, judge='gpt-5.5'):
    reserved = invoke('reserve', run, {'role': 'judge', 'phase': phase, 'task': task['id']})
    request = {'role': 'judge', 'phase': phase, 'task': task, 'data': data,
               'model': judge, 'effort': 'low', 'tools': [], 'maxTurns': 100,
               'domain_acceptance': True}
    return invoke('agent', run, {'work': reserved['work'], 'request': request})


def replay_batch(batch, run, judge='gpt-5.5'):
    raw = [{'id': r['id'], 'domain': r['domain'], 'instruction': task_instruction(r),
            'partition': 'train'} for r in batch]
    tasks = invoke('prepare', run, raw)
    for task, record in zip(tasks, batch):
        task.update(partition='review', training_eligible=False,
                    historical_candidate_sha256=digest(record['candidate']),
                    historical_origins=record['origins'], prior_exposure=record.get('prior_exposure', 'unknown'))
    invoke('preflight', run, {'judge': judge})
    shared._write(run/'tasks.json', shared._json(tasks))
    shared._write(run/'historical-inventory.json', shared._json(batch))
    invoke('claim-tasks', run, {})
    outcomes, eligible = [], []
    for task, record in zip(tasks, batch):
        report = invoke('verify-domain', run, {'task': task, 'candidate': record['candidate'],
                                               **({'admission': record['admission']} if record.get('admission') else {})})
        outcome = {'id': record['id'], 'domain': record['domain'], 'oracle': report,
                   'status': 'oracle_'+report['status'], 'admitted': False, 'training_eligible': False}
        outcomes.append(outcome)
        if report['status'] == 'pass':
            eligible.append((task, record, report, outcome))
    if eligible:
        first = eligible[0][0]
        reference = judge_call(run, 'independent-solve-batch', first, {'requests': [
            {'id': t['id'], 'instruction': (tier.solve_context(r['domain'], r['candidate'])
                                            if r['domain'] in tier.TIER_DOMAINS else t['instruction'])}
            for t, r, _, _ in eligible]}, judge)
        verdicts = judge_call(run, 'review-batch', first, {'requests': [
            {'id': t['id'], 'instruction': t['instruction'], 'candidate': r['candidate'],
             'reference': reference['cases'][t['id']], 'validation': report}
            for t, r, report, _ in eligible]}, judge)
        for task, _, _, outcome in eligible:
            verdict = verdicts['cases'][task['id']]
            outcome.update(status='judge_'+verdict['verdict'], verdict=verdict)
    result = {'outcomes': outcomes, 'admitted': False, 'training_eligible': False,
              'next_action': 'Authenticate and owner-sign accepted reviews separately; never repair originals'}
    shared._write(run/'result.json', shared._json(result))
    (run/'INCOMPLETE').unlink()
    return result


def execute(inventory, output, max_calls, judge='gpt-5.5'):
    if judge not in ('gpt-5.5', 'sonnet'):
        raise ValueError('Unknown historical judge')
    batches = plan(inventory)
    start, remaining = available_calls(shared.BUDGET_PATH) if judge == 'gpt-5.5' else (0, float('inf'))
    if judge == 'gpt-5.5' and (type(max_calls) is not int or not 1 <= max_calls <= shared.CALL_LIMIT or 2*len(batches) > min(remaining, max_calls)):
        raise ValueError('Insufficient explicit call allowance for full historical inventory')
    pins = bridge.source_pins()
    output = Path(output).absolute()
    output.mkdir(mode=0o700)
    shared._write(output/'inventory.json', shared._json(inventory))
    shared._write(output/'manifest.json', shared._json({'source_pins': pins, 'max_calls': max_calls,
        'batch_count': len(batches), 'shared_spent_at_start': start, 'judge': judge,
        'call_ceiling': None if judge == 'sonnet' else max_calls}))
    completed = []
    try:
        for i, batch in enumerate(batches):
            spent, remaining = available_calls(shared.BUDGET_PATH) if judge == 'gpt-5.5' else (0, float('inf'))
            if bridge.source_pins() != pins or (judge == 'gpt-5.5' and min(remaining, max_calls-(spent-start)) < 2):
                raise RuntimeError('Source or call allowance changed')
            run = output.with_name(f'{output.name}-batch-{i:03d}')
            result = replay_batch(batch, run, judge=judge) if judge == 'sonnet' else replay_batch(batch, run)
            completed.append({'run': str(run), **result})
            shared._write(output/f'completed-{i:03d}.json', shared._json(completed[-1]))
            print(json.dumps({'batch': i, 'outcomes': [r['status'] for r in result['outcomes']]}), flush=True)
    except Exception as error:
        shared._write(output/'failure.json', shared._json({'completed_batches': len(completed), 'error': str(error)}))
        raise
    shared._write(output/'result.json', shared._json({'batches': completed, 'admitted': False,
        'teacher_calls': 0, 'repairs': 0, 'training_eligible': False}))
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inventory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--inventory-sha256', required=True)
    parser.add_argument('--max-calls', type=int)
    parser.add_argument('--judge', choices=('gpt-5.5', 'sonnet'), default='gpt-5.5')
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    raw = args.inventory.read_bytes()
    if shared.hashlib.sha256(raw).hexdigest() != args.inventory_sha256:
        parser.error('Inventory hash mismatch')
    inventory = json.loads(raw, object_pairs_hook=shared._object, parse_constant=shared._constant)
    if args.execute:
        execute(inventory, args.output, args.max_calls, judge=args.judge)
    else:
        print(json.dumps({'batches': len(plan(inventory)), 'max_judge_calls': 2*len(plan(inventory)),
                          'teacher_calls': 0, 'calls_spent': 0}))


if __name__ == '__main__':
    main()
