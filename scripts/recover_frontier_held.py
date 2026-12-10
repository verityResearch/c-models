"""Offline recovery of held frontier judge call directories.

This tool never claims tasks or invokes a model.  It reconstructs only complete,
successful saved calls, validates them with the current transport, and records
the same result/observation artifacts used by the normal completion path.
"""
import argparse
from pathlib import Path
import json

import teacher_judge_workflow as shared
from cli_judge_receipt import (capture_observation, load_review_private_key,
                               review_key_fingerprint, sign_observation)
from fable_gpt55_transport import validate_output


def recover_call(work: Path, policy_path: Path):
    required = ('request.json', 'stdout.log', 'stdin.txt', 'stderr.log',
                'command.json', 'schema.json', 'last-message.json')
    if any(not (work / name).is_file() for name in required):
        raise ValueError(f'incomplete call directory: {work}')
    output = work.parent
    sources_path, cli_path = output / 'sources.json', output / 'cli.json'
    if not sources_path.is_file() or not cli_path.is_file():
        raise ValueError(f'missing run provenance: {output}')
    policy = shared.read_json(policy_path)
    recorded_pins = shared.read_json(sources_path)
    if recorded_pins != policy.get('source_pins'):
        raise ValueError('saved source pins do not match the run policy')
    envelope = shared.read_json(work / 'stdout.log')
    if (envelope.get('type') != 'result' or envelope.get('subtype') != 'success'
            or envelope.get('is_error') is not False
            or set(envelope.get('modelUsage', {})) != {'claude-sonnet-5'}):
        raise ValueError(f'incomplete or non-Sonnet judge envelope: {work}')
    if envelope.get('structured_output') is None:
        raise ValueError(f'missing successful structured output: {work}')
    request = shared.read_json(work / 'request.json')
    result = envelope['structured_output']
    validate_output(request, result)
    cli = shared.read_json(output / 'cli.json')['judge']
    pins = recorded_pins
    observation = capture_observation(
        request=request, result=result, cli_sha256=cli['sha256'], source_pins=pins,
        nonce=shared.read_json(work / 'host-observation.review.json')['nonce']
        if (work / 'host-observation.review.json').is_file() else 'offline-recovery',
        transcripts={name: (work / filename).read_bytes() for name, filename in {
            'stdin': 'stdin.txt', 'stdout': 'stdout.log', 'stderr': 'stderr.log',
            'command': 'command.json', 'schema': 'schema.json',
            'final_message': 'last-message.json'}.items()})
    shared._write(work / 'result.json', shared._json(result))
    shared._write(work / 'host-observation.review.json', shared._json(observation))
    return result


def recover_batch(run: Path, policy_path: Path, owner_key: Path, database: Path):
    """Recover calls, sign them, and run the idempotent owner admission path."""
    policy = shared.read_json(policy_path)
    key = load_review_private_key(owner_key)
    if review_key_fingerprint(key) != policy['public_key_sha256']:
        raise ValueError('Recovery signer does not match run policy')
    for work in sorted(run.glob('call-*')):
        recover_call(work, policy_path)
        observation = shared.read_json(work / 'host-observation.review.json')
        envelope = sign_observation(observation, private_key=key, key_id=policy['key_id'])
        shared._write(work / 'host-receipt.review.json', shared._json(envelope))
    import subprocess
    subprocess.run(['python3', str(Path(__file__).with_name('finalize_frontier_run.py')),
                    str(run), '--all-reviews', '--policy', str(policy_path),
                    '--policy-sha256', shared._digest(policy_path), '--owner-key', str(owner_key),
                    '--database', str(database)], check=True)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('call_dirs', nargs='+', type=Path)
    args = parser.parse_args()
    for path in args.call_dirs:
        recover_call(path.resolve(), args.policy.resolve())
    print(json.dumps({'recovered': len(args.call_dirs), 'model_calls': 0}))


if __name__ == '__main__':
    main()
