"""One explicit Opus revision of a historical nonpass; never auto-admit or retry."""
import argparse
from pathlib import Path
import re
import uuid

import fable_gpt55_transport as bridge
from cli_judge_receipt import digest
from frontier_model_budget import reserve_uncapped
from teacher_resources import stage_resources
import teacher_judge_workflow as shared


def opus_command(request, binary, work):
    if request.get('role') != 'teacher' or request.get('phase') != 'repair' or request.get('model') != 'opus':
        raise ValueError('Explicit Opus repair request required')
    # Reuse the audited teacher tool/effort restrictions, selecting the authorized repair model.
    command = bridge.command_for({**request, 'model':'sonnet'}, binary, work)
    command[command.index('--model')+1] = 'opus'
    return command


def repaired_candidate(request, envelope):
    if (not isinstance(envelope, dict) or envelope.get('type') != 'result'
            or envelope.get('subtype') != 'success' or envelope.get('is_error') is not False
            or type(envelope.get('num_turns')) is not int or not 1 <= envelope['num_turns'] <= 50):
        raise ValueError('Incomplete or unsuccessful Opus result')
    usage = envelope.get('modelUsage')
    if not isinstance(usage, dict) or len(usage) != 1 or not re.fullmatch(r'claude-opus-[0-9][a-z0-9-]*', next(iter(usage), '')):
        raise ValueError('Unexpected observed repair model')
    value = envelope.get('structured_output')
    shared._keys(value, set(bridge.CANDIDATE_FIELDS[request['task']['domain']]) - {'instruction'})
    candidate = {'instruction': request['task']['instruction'], **value}
    bridge.validate_candidate(request['task'], candidate)
    if digest(candidate) == digest(request['data']['candidate']):
        raise ValueError('Unchanged revision; do not spend another review')
    return candidate


def repair(batch, identity, output):
    batch, output = Path(batch).absolute(), Path(output).absolute()
    pins = bridge.source_pins()
    if shared.read_json(batch/'sources.json') != pins:
        raise ValueError('Original review source pins differ from current runtime')
    records = shared.read_json(batch/'historical-inventory.json')
    rows = [row for row in records if row['id'] == identity]
    outcomes = [row for row in shared.read_json(batch/'result.json')['outcomes'] if row['id'] == identity]
    if len(rows) != 1 or len(outcomes) != 1 or outcomes[0]['status'] not in ('judge_reject', 'judge_repair'):
        raise ValueError('Select one concrete judge rejection/repair; not uncertainty or unavailable')
    row, outcome = rows[0], outcomes[0]
    if not outcome.get('verdict', {}).get('reason'):
        raise ValueError('Concrete review rationale required')
    bridge.dispatch('preflight', output, {'judge':'sonnet'})
    work = output/('call-'+uuid.uuid4().hex)
    work.mkdir(mode=0o700)
    request = {'role':'teacher', 'phase':'repair', 'model':'opus', 'effort':'low',
        'tools':bridge.TEACHER_TOOLS, 'task':{'id':identity, 'domain':row['domain'],
            'instruction':row['candidate']['instruction']},
        'data':{'candidate':row['candidate'], 'review':outcome['verdict'],
            'constraint':'Preserve instruction. Fix only demonstrated defects. Never invent missing premises or verification evidence.'}}
    binary = shared.read_json(output/'cli.json')['teacher']
    command = opus_command(request, binary['path'], work)
    stage_resources(Path(__file__).resolve().parents[1], row['domain'], work/'references')
    for name, value in [('request.json', request), ('command.json', command),
                        ('schema.json', bridge.schema_for(request)), ('environment-overrides.json', bridge.FABLE_ENV)]:
        shared._write(work/name, shared._json(value))
    slot = reserve_uncapped('teacher', 'opus', work)
    shared._write(work/'reservation.json', shared._json({'slot':slot, 'model':'opus', 'parent_id':identity}))
    shared._run_cli(command, bridge.prompt_for(request), work, 300, env=bridge.call_environment('teacher'))
    if bridge.source_pins() != pins or shared._digest(Path(binary['path'])) != binary['sha256']:
        raise ValueError('Source or CLI changed during repair')
    envelope = shared.read_json(work/'stdout.log')
    candidate = repaired_candidate(request, envelope)
    shared._write(work/'candidate.json', shared._json(candidate))
    shared._write(work/'usage.json', shared._json(bridge.usage_receipt(work, 'teacher')))
    revision = {'id':digest({'domain':row['domain'], 'candidate':candidate}), 'domain':row['domain'],
        'candidate':candidate, 'parent_id':identity, 'training_eligible':False,
        'prior_exposure':'Linked historical Opus revision; not independent evaluation',
        'origins':row['origins']+[{'kind':'model_revision', 'parent_id':identity, 'host':'maple',
            'work':str(work), 'model_observed':next(iter(envelope['modelUsage'])),
            'candidate_sha256':shared._digest(work/'candidate.json'),
            'request_sha256':shared._digest(work/'request.json'),
            'stdout_sha256':shared._digest(work/'stdout.log'),
            'repair_source_sha256':shared._digest(Path(__file__))}]}
    shared._write(output/'revision.inventory.json', shared._json({'records':[revision], 'errors':[],
        'training_eligible':False, 'scope':'Unverified linked repair; full Sonnet/domain acceptance required'}))
    (output/'INCOMPLETE').unlink()
    print(shared._json({'inventory':str(output/'revision.inventory.json'),
                       'sha256':shared._digest(output/'revision.inventory.json'), 'admitted':False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--id', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    repair(args.batch, args.id, args.output)


if __name__ == '__main__':
    main()
