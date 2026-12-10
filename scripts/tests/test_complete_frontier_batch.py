import hashlib
import json
from pathlib import Path
import pytest
import complete_frontier_batch as handoff


@pytest.fixture
def params(tmp_path):
    policy = tmp_path/'policy.json'
    policy.write_text(json.dumps({'source_pins': {'test':'a'*64}, 'cli_sha256':'b'*64,
        'key_id':'fixture', 'public_key_sha256':'c'*64}))
    return dict(run_name='run-one', destination=tmp_path/'received', policy_path=policy,
        policy_sha256=hashlib.sha256(policy.read_bytes()).hexdigest(), judge_key=Path('/private/maple-key'))

@pytest.mark.parametrize('fault', ['name', 'policy', 'destination'])
def test_bad_input_never_contacts_host(params, monkeypatch, fault):
    monkeypatch.setattr(handoff.subprocess, 'run', lambda *a, **kw: pytest.fail('No remote action allowed'))
    if fault == 'name':
        params['run_name'] = '../unsafe;command'
    elif fault == 'policy':
        params['policy_sha256'] = '0'*64
    else:
        params['destination'].mkdir()
    with pytest.raises(ValueError):
        handoff.receive_batch(**params)

@pytest.mark.parametrize('valid', [True, False])
def test_authentication_precedes_promotion_and_failure_retains_evidence(params, monkeypatch, valid):
    commands = []
    def run(command, **kwargs):
        commands.append(command)
        if command[0] == 'ssh':
            assert json.loads(kwargs['input'])['private_key_path'] == '/private/maple-key'
        if command[0] == 'scp':
            (Path(command[-1])/'run-one').mkdir()
    monkeypatch.setattr(handoff.subprocess, 'run', run)
    monkeypatch.setattr(handoff, 'accepted_review_calls', lambda path: ['call-one'])
    monkeypatch.setattr(handoff, 'load_evidence', lambda *args: {})
    def authenticate(**kwargs):
        assert not params['destination'].exists()
        if not valid:
            raise ValueError('Invalid signature')
    monkeypatch.setattr(handoff, 'prepare_records', authenticate)
    if valid:
        assert handoff.receive_batch(**params) == params['destination']
        assert params['destination'].is_dir()
    else:
        with pytest.raises(ValueError, match='Invalid signature'):
            handoff.receive_batch(**params)
        assert not params['destination'].exists()
        assert list(params['destination'].parent.glob('.frontier-incoming-*'))
    assert [cmd[0] for cmd in commands] == ['ssh', 'scp']
    assert all('/private/maple-key' not in ' '.join(cmd) for cmd in commands)
