#!/usr/bin/env python3
"""Own mutation fixture timeout, descendant reaping, and labeled Docker cleanup."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parent))
from validation_supervisor import supervise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, action='store_true')
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seconds', type=int, default=900)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 900:
        parser.error('seconds must be from 1 through 900')
    args.out.mkdir(mode=0o700, exist_ok=False)
    worker = Path(__file__).resolve().with_name('validate_strict_c_mutation.py')
    label = 'com.cmodels.strict-c.owner='+uuid.uuid4().hex
    metadata = {'source_commit_claim': args.source_commit, 'owner_label': label,
                'worker_sha256': hashlib.sha256(worker.read_bytes()).hexdigest(),
                'supervisor_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'external_archive_binding_required': True}
    (args.out/'binding.json').write_text(json.dumps(metadata, indent=2)+'\n')
    report = supervise([sys.executable, '-I', '-B', str(worker), '--run',
        '--source-commit', args.source_commit, '--owner-label', label,
        '--report', str(args.out.resolve()/'worker.json')], label, args.seconds,
        args.out/'supervisor.json')
    print(json.dumps(report, sort_keys=True))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
