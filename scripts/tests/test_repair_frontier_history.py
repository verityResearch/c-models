import pytest
from repair_frontier_history import opus_command, repaired_candidate
from fable_gpt55_transport import TEACHER_TOOLS


def request():
    return {'role':'teacher','phase':'repair','model':'opus','effort':'low','tools':TEACHER_TOOLS,
        'task':{'domain':'english','instruction':'Given P, is P true?'},
        'data':{'candidate':{'instruction':'Given P, is P true?','response':'No','evidence':'Wrong'}}}


def test_opus_uses_teacher_restrictions(tmp_path):
    command = opus_command(request(), '/fixture/claude', tmp_path)
    for flag, value in [('--model','opus'),('--effort','low'),('--max-turns','50')]:
        assert command[command.index(flag)+1] == value
    assert '--restricted' in command
    with pytest.raises(ValueError): opus_command({**request(),'phase':'generate'}, 'claude',tmp_path)


def test_repair_preserves_instruction_and_refuses_wrong_backend():
    envelope = {'type':'result','subtype':'success','is_error':False,'num_turns':2,
        'modelUsage':{'claude-opus-5':{}},'structured_output':{'response':'Yes','evidence':'P is given'}}
    assert repaired_candidate(request(), envelope)['instruction'] == request()['task']['instruction']
    with pytest.raises(ValueError): repaired_candidate(request(), {**envelope,'modelUsage':{'claude-sonnet-5':{}}})
    with pytest.raises(ValueError): repaired_candidate(request(), {**envelope,'num_turns':51})
    with pytest.raises(ValueError): repaired_candidate(request(), {**envelope,'structured_output':{'response':'No','evidence':'Wrong'}})
    with pytest.raises(ValueError): repaired_candidate(request(), {**envelope,'structured_output':{**envelope['structured_output'],'instruction':'changed'}})
