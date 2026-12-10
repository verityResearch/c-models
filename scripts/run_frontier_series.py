"""Bounded sequential generation on Maple; signed admission is a separate step."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess

import fable_gpt55_transport as bridge
import teacher_judge_workflow as shared
from cli_judge_receipt import digest


def plan_batches(tasks, max_batches, batch_size=4):
    if type(max_batches) is not int or not 1 <= max_batches <= 10:
        raise ValueError('Explicit batch bound must be1..10')
    if type(batch_size) is not int or not 1 <= batch_size <= 4:
        raise ValueError('Batch size must be1..4')
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= 40:
        raise ValueError('Expected1..40 explicit tasks')
    identities, ids = set(), set()
    for task in tasks:
        shared._keys(task, {'id', 'domain', 'partition', 'instruction'})
        if task['partition'] != 'train' or task['domain'] not in ('english', 'strict_c'):
            raise ValueError('Training domains only')
        if not isinstance(task['id'], str) or not task['id']:
            raise ValueError('Task ID required')
        shared.validate_request({k:task[k] for k in ('domain', 'instruction')})
        key = digest({'domain':task['domain'], 'instruction':task['instruction'].strip()})
        if key in identities or task['id'] in ids:
            raise ValueError('Duplicate task')
        identities.add(key)
        ids.add(task['id'])
    batches = []
    for domain in ('english', 'strict_c'):
        group = [t for t in tasks if t['domain'] == domain]
        batches.extend(group[i:i+batch_size] for i in range(0,len(group),batch_size))
    if len(batches) > max_batches:
        raise ValueError('Manifest exceeds explicit batch bound; no silent truncation')
    return batches


def available_calls(ledger):
    if not ledger.is_file() or ledger.is_symlink():
        raise ValueError('Existing call ledger required')
    with closing(sqlite3.connect(f'file:{ledger.absolute()}?mode=ro',uri=True)) as db:
        db.execute('BEGIN')
        spent = db.execute('SELECT COUNT(*) FROM calls').fetchone()[0]
        ceiling = db.execute('SELECT ceiling FROM trial_limits WHERE name=?',('D-20260917-23',)).fetchone()[0]
        trial = db.execute('SELECT COUNT(*) FROM trial_calls WHERE trial=?',('D-20260917-23',)).fetchone()[0]
    return spent, min(shared.CALL_LIMIT-spent,ceiling-trial)


def execute_series(tasks, output, *, max_batches, max_calls, batch_size=4):
    batches = plan_batches(tasks,max_batches,batch_size)
    if type(max_calls) is not int or not 1 <= max_calls <= shared.CALL_LIMIT:
        raise ValueError('Explicit positive call bound required')
    # Independent solve, generation/review, two repair pairs, one protocol retry.
    costs = [5*len(batch)+3 for batch in batches]
    start, remaining = available_calls(shared.BUDGET_PATH)
    if sum(costs) > min(max_calls,remaining):
        raise ValueError('Insufficient worst-case call allowance for manifest')
    pins = bridge.source_pins()
    output = Path(output).absolute()
    output.mkdir(mode=0o700)
    shared._write(output/'manifest.json',shared._json({'tasks':tasks,'source_pins':pins,
        'max_calls':max_calls,'max_batches':max_batches,'spent_at_start':start}))
    root = Path(__file__).resolve().parents[1]
    results = []
    for i,(batch,cost) in enumerate(zip(batches,costs)):
        spent, remaining = available_calls(shared.BUDGET_PATH)
        if bridge.source_pins() != pins or cost > min(remaining,max_calls-(spent-start)):
            raise RuntimeError('Source or remaining call allowance changed; stopped')
        task_path = output/f'tasks-{i:03d}.json'
        run = output.with_name(f'{output.name}-batch-{i:03d}')
        shared._write(task_path,shared._json(batch))
        subprocess.run(['node',str(root/'scripts/run-fable-gpt55.mjs'),str(task_path),str(run),'--execute'],
                       cwd=root,check=True)
        result = shared.read_json(run/'result.json')
        if (run/'INCOMPLETE').exists() or (run/'failure.json').exists():
            raise RuntimeError('Batch incomplete; inspect retained evidence')
        results.append({'run':str(run),'result':result})
        shared._write(output/f'completed-{i:03d}.json',shared._json(results[-1]))
    shared._write(output/'result.json',shared._json({'batches':results,'admitted':False,
        'next_action':'Sign and finalize each batch; generated outputs remain quarantined'}))
    return results


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--max-batches',type=int,required=True)
    parser.add_argument('--max-calls',type=int,required=True)
    parser.add_argument('--batch-size',type=int,default=4)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    tasks=shared.read_json(args.tasks)
    if args.execute:
        execute_series(tasks,args.output,max_batches=args.max_batches,max_calls=args.max_calls,batch_size=args.batch_size)
    else:
        batches=plan_batches(tasks,args.max_batches,args.batch_size)
        print(json.dumps({'batches':len(batches),'worst_case_calls':sum(5*len(b)+3 for b in batches),'calls_spent':0}))

if __name__ == '__main__':
    main()
