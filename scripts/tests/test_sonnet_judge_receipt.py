import json
import pytest
from cli_judge_receipt import capture_observation
from fable_gpt55_transport import command_for


def request():
    return {'role':'judge', 'model':'sonnet', 'effort':'low', 'tools':[],
            'phase':'independent-solve', 'task':{'domain':'english'}}


@pytest.mark.parametrize('fault', [None, 'model', 'turns', 'effort', 'result', 'stdout', 'error'])
def test_sonnet_observation_binds_actual_backend_and_final_bytes(tmp_path, fault):
    req = request()
    result = {'answer':'Yes', 'evidence':'P is given'}
    envelope = {'type':'result', 'subtype':'success', 'is_error':False, 'num_turns':2,
                'modelUsage':{'claude-sonnet-5':{}}, 'structured_output':result}
    command = command_for(req, '/fixture/claude', tmp_path)
    if fault == 'model': envelope['modelUsage'] = {'claude-opus-5':{}}
    if fault == 'turns': envelope['num_turns'] = 101
    if fault == 'error': envelope['is_error'] = True
    if fault == 'effort': command[command.index('--effort')+1] = 'high'
    raw = json.dumps(envelope).encode()
    transcripts = {'stdin':b'fixture', 'stderr':b'', 'stdout':raw, 'final_message':raw,
                   'schema':b'{}', 'command':json.dumps(command).encode()}
    if fault == 'stdout': transcripts['stdout'] = b'{}'
    if fault == 'result': result = {'answer':'No', 'evidence':'changed'}
    kwargs = dict(request=req, result=result, cli_sha256='a'*64, source_pins={'fixture':'b'*64},
                  transcripts=transcripts, nonce='c'*64)
    if fault:
        with pytest.raises(ValueError): capture_observation(**kwargs)
    else:
        observation = capture_observation(**kwargs)
        assert observation['model_observed'] == 'claude-sonnet-5'
        assert observation['training_eligible'] is False


def test_sonnet_cannot_be_captured_as_codex(tmp_path):
    req = request()
    command = command_for(req, '/fixture/claude', tmp_path)
    assert command[command.index('--max-turns')+1] == '100'
    assert command[command.index('--tools')+1] == ''
    with pytest.raises(ValueError): command_for({**req, 'model':'opus'}, '/fixture/claude', tmp_path)


@pytest.mark.parametrize('key_id,model', [
    ('judge-cli-20260917-01','claude-sonnet-5'), ('judge-sonnet-20260917-01','gpt-5.5')])
def test_crossed_certified_model_refused_before_key_loading(key_id, model):
    from frontier_acceptance import prepare_records
    with pytest.raises(ValueError, match='identity does not match'):
        prepare_records(record_path=None, signature_path=None, expected_key_id=key_id,
            expected_public_key_sha256='', expected_source_pins={}, expected_cli_sha256='',
            envelope={}, observation={'model_observed':model},
            request={'domain_acceptance':True}, result={}, cases={}, domain_reports={})
