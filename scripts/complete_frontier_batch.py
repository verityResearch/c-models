"""Sign on Maple, copy evidence to hp, and invoke owner-side admission.

No generation, key transfer, service changes, or automatic retries. A failed
handoff retains its private staging directory for inspection.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

from cli_judge_receipt import read_evidence_bytes
from finalize_frontier_run import accepted_review_calls, load_evidence
from frontier_acceptance import prepare_records
import teacher_judge_workflow as shared

REMOTE_ROOT = Path('/home/user/c-models')


def receive_batch(*, run_name, destination, policy_path, policy_sha256, judge_key,
                  remote_root=REMOTE_ROOT):
    """Validate policy before any remote action; authenticate before promotion."""
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', run_name):
        raise ValueError('Run must be a simple .logs child name')
    destination = Path(destination).absolute()
    if destination.exists() or destination.is_symlink():
        raise ValueError('Fresh destination required; finalize an existing bundle directly')
    raw = read_evidence_bytes(policy_path)
    if hashlib.sha256(raw).hexdigest() != policy_sha256:
        raise ValueError('Operator policy pin mismatch')
    policy = json.loads(raw, object_pairs_hook=shared._object, parse_constant=shared._constant)
    if not policy.get('source_pins') or not policy.get('cli_sha256'):
        raise ValueError('Source and CLI policy pins required')
    payload = {'private_key_path': str(judge_key), 'key_id': policy['key_id'],
               'expected_public_key_sha256': policy['public_key_sha256']}
    remote_root = Path(remote_root)
    remote_run = remote_root / '.logs' / run_name
    command = [str(remote_root/'.ci-venv/bin/python'),
               str(remote_root/'scripts/fable_gpt55_transport.py'), 'sign-reviews', str(remote_run)]
    subprocess.run(['ssh', '-o', 'BatchMode=yes', 'maple', shlex.join(command)],
                   input=shared._json(payload), text=True, check=True, timeout=180)
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.frontier-incoming-', dir=destination.parent))
    try:
        subprocess.run(['scp', '-o', 'BatchMode=yes', '-r',
                        f'maple:{remote_run}', str(staging)], check=True, timeout=180)
        incoming = staging/run_name
        if incoming.is_symlink() or not incoming.is_dir():
            raise ValueError('Missing regular received run directory')
        for call in accepted_review_calls(incoming):
            prepare_records(**load_evidence(incoming, call, policy_path, policy_sha256))
        # Destination is operator-owned; never overwrite a previous handoff.
        if destination.exists() or destination.is_symlink():
            raise ValueError('Destination appeared during handoff')
        incoming.rename(destination)
        staging.rmdir()
    except BaseException:
        print(f'Handoff failed; retained evidence: {staging}', file=sys.stderr)
        raise
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_name')
    parser.add_argument('destination', type=Path)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--policy-sha256', required=True)
    parser.add_argument('--judge-key', type=Path, required=True, help='Private key path on Maple only')
    parser.add_argument('--owner-key', type=Path, required=True, help='Private key path on hp only')
    parser.add_argument('--database', type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    run = receive_batch(run_name=args.run_name, destination=args.destination,
        policy_path=args.policy, policy_sha256=args.policy_sha256, judge_key=args.judge_key)
    subprocess.run([sys.executable, str(Path(__file__).with_name('finalize_frontier_run.py')),
        str(run), '--all-reviews', '--policy', str(args.policy), '--policy-sha256', args.policy_sha256,
        '--owner-key', str(args.owner_key), '--database', str(args.database)], check=True, timeout=300)


if __name__ == '__main__':
    main()
