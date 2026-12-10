#!/usr/bin/env python3
"""Bounded mutation/admission Docker fixtures; explicit launch only, no dataset."""
import argparse
import hashlib
import json
import os
import re
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mutation_library as mutation


def verifier_preflight():
    """Inspect the pinned daemon/image; do not pull or execute candidate C."""
    verifier = mutation._mutation_verifier(mutation._activate_strict_engine())
    for argv in (["docker", "info", "--format", "{{.ServerVersion}}"],
                 ["docker", "image", "inspect", "--format", "{{.Id}}", mutation._MUTATION_IMAGE]):
        with subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True,
                              env={"PATH": "/usr/bin:/bin"}) as process:
            stdout, _, timed_out, oversized = verifier._communicate_capped(process, 15)
        if process.returncode != 0 or timed_out or oversized:
            raise RuntimeError("Pinned verifier preflight failed")
        if argv[1] == "image" and stdout.strip() != mutation._MUTATION_IMAGE:
            raise RuntimeError("Pinned verifier image mismatch")
    return {"image_id": mutation._MUTATION_IMAGE, "generated_code_executed": False}


CODE = 'int f(int x) { return x * 2; }'
OVERFLOW = 'int f(int x) { volatile int v = x; return v + 1; }'
DIAGNOSTIC = 'runtime error: signed integer overflow:'
QUAD = {
    'instruction': 'Return twice the unsigned input, modulo the unsigned integer range.',
    'code': 'unsigned int f(unsigned int x) { return x * 2u; }',
    'testbench': '#include <assert.h>\nunsigned int f(unsigned int); int main(void) { assert(f(2u)==4u); assert(f(3u)==6u); return 0; }',
    'reasoning': 'Unsigned multiplication computes twice the input modulo the unsigned range. The two assertions exercise different inputs and distinct outputs.',
}


def run_cases(mutation, engine, sandbox, record):
    def parity(code, inputs):
        return mutation._compile_and_run_many(code, inputs, 'f', gcc_bin='gcc', _sandbox=sandbox)
    record('parity', lambda: parity(CODE, (2, 3)), lambda value: value == [4, 6])
    record('compile_failure', lambda: parity('invalid C fixture', (2,)), lambda value: value == [None])
    def sanitizer(code):
        return mutation._verify_sanitizer_evidence(code, (2147483647,), 'f',
            signature='int f(int x)', diagnostic_fragments=(DIAGNOSTIC,), evidence_label='overflow', _sandbox=sandbox)
    record('signed_overflow', lambda: sanitizer(OVERFLOW),
           lambda value: value == (True, 'overflow-sanitizer-ok:witnesses=1'))
    record('missing_sanitizer', lambda: sanitizer('int f(int x) { return x; }'),
           lambda value: value[0] is False and 'diagnostic-missing:' in value[1])
    record('timeout', lambda: parity('int f(int x) { volatile int keep=1; while(keep){} return x; }', (2,)),
           lambda value: value == [None])
    record('native_admission_valid', lambda: engine.admit_c_quad(sandbox.verifier, dict(QUAD), require_citation=False),
           lambda value: value.get('admitted') is True and value['verification']['success'] is True)
    wrong = {**QUAD, 'code': 'unsigned int f(unsigned int x) { return x + 1u; }'}
    record('native_admission_wrong', lambda: engine.admit_c_quad(sandbox.verifier, wrong, require_citation=False),
           lambda value: value.get('admitted') is False
               and value['verification']['failure_kind'] == 'testbench_rejection')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', required=True)
    parser.add_argument('--source-commit', required=True)
    parser.add_argument('--owner-label', required=True)
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if re.fullmatch(r'com\.cmodels\.strict-c\.owner=[0-9a-f]{32}', args.owner_label) is None:
        parser.error('Invalid supervisor owner label')
    if any(key.startswith('STRICT_C_') for key in os.environ):
        parser.error('Use the reviewed clean environment; no inherited STRICT_C_ settings')
    report = {'source_commit_claim': args.source_commit, 'source_binding': 'external archive required',
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'owner_label': args.owner_label,
              'fixtures': [], 'passed': False, 'dataset_generation_performed': False,
              'training_eligible': False}
    # Reserve a fresh report before any Docker activity; never overwrite evidence.
    with args.report.open('x', encoding='utf-8') as output:
        def save():
            output.seek(0)
            json.dump(report, output, indent=2, allow_nan=False)
            output.write('\n')
            output.truncate()
            output.flush()
            os.fsync(output.fileno())
        save()
        try:
            report['preflight'] = verifier_preflight()
            with nullcontext(Path(__file__).resolve().parents[1]) as root:
                engine = mutation._activate_strict_engine()
                sys.path.insert(0, str(root/'scripts'))
                sandbox = mutation._MutationSandbox(mutation._mutation_verifier(engine), max_calls=32)
                sandbox.verifier._docker_owner_label = args.owner_label
                report['mutation_sha256'] = hashlib.sha256(Path(mutation.__file__).read_bytes()).hexdigest()
                def record(name, run, accepts):
                    started = time.monotonic()
                    first_call = len(sandbox.receipts)
                    row = {'name': name, 'passed': False}
                    report['fixtures'].append(row)
                    try:
                        value = run()
                        row['outcome'] = value
                        calls = sandbox.receipts[first_call:]
                        row['transport_receipts'] = calls
                        row['accepted'] = bool(accepts(value))
                        if name == 'compile_failure':
                            row['accepted'] = row['accepted'] and any(
                                call['phase'] == 'compile' and call['returncode'] == 1
                                and not call['timed_out'] and not call['oversized'] for call in calls)
                        if name == 'timeout':
                            row['accepted'] = row['accepted'] and any(
                                call['phase'] == 'execute' and call['timed_out'] for call in calls)
                    finally:
                        cleanup = subprocess.run(['docker', 'ps', '-aq', '--filter',
                            'label='+sandbox.verifier._docker_owner_label], capture_output=True,
                            text=True, timeout=15)
                        row['cleanup_verified'] = cleanup.returncode == 0 and not cleanup.stdout.strip()
                        row['seconds'] = time.monotonic()-started
                        row['transport_calls_remaining'] = sandbox.remaining
                        row['passed'] = row.get('accepted', False) and row['cleanup_verified']
                        save()
                    print(name+': '+('PASS' if row['passed'] else 'FAIL'), flush=True)
                    if not row['cleanup_verified']:
                        raise RuntimeError('Cleanup unverified; stop fixtures')
                run_cases(mutation, engine, sandbox, record)
                report['passed'] = len(report['fixtures']) == 7 and all(row['passed'] for row in report['fixtures'])
        except Exception as error:
            report['error'] = f'{type(error).__name__}: {error}'
        finally:
            save()
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
