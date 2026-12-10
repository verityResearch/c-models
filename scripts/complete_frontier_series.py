"""Watch a bounded historical series and use the existing authenticated handoff."""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from complete_frontier_batch import REMOTE_ROOT, receive_batch


def probe(run, batch, pid):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', run):
        raise ValueError('Invalid series name')
    if type(batch) is not int or not 0 <= batch <= 250 or type(pid) is not int or pid <= 0:
        raise ValueError('Invalid batch or PID')
    source = '''import json,sys
from pathlib import Path
run=Path(sys.argv[1]); batch=int(sys.argv[2]); pid=int(sys.argv[3])
path=run/f"completed-{batch:03d}.json"
proc=Path(f"/proc/{pid}/cmdline")
live=proc.exists() and str(run).encode() in proc.read_bytes().split(b"\\0")
print(json.dumps({"completed":json.loads(path.read_text()) if path.exists() else None,
 "live":live,"failure":(run/"failure.json").exists(),"finished":(run/"result.json").exists()}))
'''
    command = shlex.join(['python3', '-c', source, str(REMOTE_ROOT/'.logs'/run), str(batch), str(pid)])
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'maple', command],
                            text=True, capture_output=True, timeout=30, check=True)
    return json.loads(result.stdout)


def action(state):
    if state['completed'] is not None:
        return 'sign' if any(row['status'] == 'judge_accept' for row in state['completed']['outcomes']) else 'no_accepts'
    if state['failure'] or state['finished'] or not state['live']:
        raise RuntimeError('Series stopped without requested completed batch; inspect retained evidence')
    return 'wait'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--first', type=int, required=True)
    parser.add_argument('--last', type=int, required=True)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--policy-sha256', required=True)
    parser.add_argument('--judge-key', type=Path, required=True)
    parser.add_argument('--owner-key', type=Path, required=True)
    parser.add_argument('--database', type=Path, required=True)
    args = parser.parse_args()
    if not 0 <= args.first <= args.last <= 250:
        parser.error('Bounded batch range0..250 required')
    for batch in range(args.first, args.last+1):
        while True:
            state = probe(args.run, batch, args.pid)
            step = action(state)
            if step != 'wait':
                break
            time.sleep(30)
        if step == 'sign':
            name = f'{args.run}-batch-{batch:03d}'
            destination = Path('.logs')/name
            if not destination.exists():
                receive_batch(run_name=name, destination=destination, policy_path=args.policy,
                    policy_sha256=args.policy_sha256, judge_key=args.judge_key)
            # Existing bundles are reauthenticated and idempotently finalized, never blindly skipped.
            subprocess.run([sys.executable, str(Path(__file__).with_name('finalize_frontier_run.py')),
                str(destination), '--all-reviews', '--policy', str(args.policy),
                '--policy-sha256', args.policy_sha256, '--owner-key', str(args.owner_key),
                '--database', str(args.database)], check=True, timeout=300)
        print(json.dumps({'batch':batch, 'status':'authenticated_handoff_complete' if step=='sign' else step}), flush=True)
    print(json.dumps({'status':'requested_batch_range_handled', 'first':args.first, 'last':args.last}), flush=True)


if __name__ == '__main__':
    main()
