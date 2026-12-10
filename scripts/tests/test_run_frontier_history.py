import copy
import pytest
import run_frontier_history as history
from cli_judge_receipt import digest


def record(i, domain='english'):
    candidate = {'instruction':'same task', 'evidence':'given', **(
        {'response':str(i)} if domain == 'english' else {'code':str(i),'testbench':'tests'})}
    return {'id':str(i), 'domain':domain, 'candidate':candidate, 'origins':[{'source':'fixture'}]}


def test_plan_keeps_distinct_answers_to_same_instruction():
    assert len(history.plan({'records':[record(i) for i in range(history.BATCH_ROWS + 1)]})) == 2
    with pytest.raises(ValueError, match='Duplicate'):
        history.plan({'records':[record(1),record(1)]})
    with pytest.raises(ValueError, match='inventory errors'):
        history.plan({'records':[record(1)], 'errors':[{}]})


def test_plan_rejects_mechanical_english_duplicate_before_calls():
    first = record(1)
    duplicate = copy.deepcopy(first)
    duplicate['id'] = 'other'
    duplicate['candidate'].update(instruction='  SAME TASK ', response=' 1 ', evidence='GIVEN')
    with pytest.raises(ValueError, match='Duplicate'):
        history.plan({'records': [first, duplicate]})


def test_judge_only_batch_never_repairs_or_promotes_unavailable(tmp_path,monkeypatch):
    run=tmp_path/'batch'
    actions=[]
    def invoke(action, output, payload):
        actions.append((action,payload))
        if action=='prepare': return payload
        if action=='preflight':
            output.mkdir()
            (output/'INCOMPLETE').write_text('pending')
            return {}
        if action=='claim-tasks': return {}
        if action=='verify-domain':
            return {'status':'unavailable' if payload['task']['id']=='2' else 'pass'}
        if action=='reserve': return {'work':str(output/'call-fixture')}
        if action=='agent':
            request=payload['request']
            assert request['role']=='judge'
            assert request['effort']=='low'
            assert request['tools']==[]
            if request['phase']=='independent-solve-batch':
                assert all('candidate' not in row for row in request['data']['requests'])
                return {'cases':{'1':{'answer':'independent'}}}
            assert request['phase']=='review-batch'
            assert request['data']['requests'][0]['candidate']==record(1)['candidate']
            return {'cases':{'1':{'verdict':'repair','reason':'actual defect'}}}
        raise AssertionError(action)
    monkeypatch.setattr(history,'invoke',invoke)
    result=history.replay_batch([record(1),record(2)],run)
    assert [o['status'] for o in result['outcomes']]==['judge_repair','oracle_unavailable']
    assert len([a for a,p in actions if a=='agent'])==2
    assert not (run/'INCOMPLETE').exists()
    tasks=history.shared.read_json(run/'tasks.json')
    assert all(t['partition']=='review' and t['training_eligible'] is False for t in tasks)
    assert tasks[0]['historical_candidate_sha256']==digest(record(1)['candidate'])
    assert result['admitted'] is False


@pytest.mark.parametrize('status', ['fail', 'unavailable', 'error', 'unknown'])
def test_nonpassing_batch_never_reserves_or_calls_judge(tmp_path, monkeypatch, status):
    run = tmp_path / 'batch'
    actions = []

    def invoke(action, output, payload):
        actions.append(action)
        if action == 'prepare':
            return payload
        if action == 'preflight':
            output.mkdir()
            (output / 'INCOMPLETE').write_text('pending')
            return {}
        if action == 'claim-tasks':
            return {}
        if action == 'verify-domain':
            return {'status': status}
        raise AssertionError(f'Nonpassing sample attempted {action}')

    monkeypatch.setattr(history, 'invoke', invoke)
    result = history.replay_batch([record(1, 'strict_c'), record(2, 'strict_c')],
                                  run, judge='sonnet')
    assert [row['status'] for row in result['outcomes']] == ['oracle_' + status] * 2
    assert 'reserve' not in actions and 'agent' not in actions
    assert not (run / 'INCOMPLETE').exists()


def test_insufficient_budget_before_output(tmp_path,monkeypatch):
    monkeypatch.setattr(history,'available_calls',lambda ledger:(70,1))
    with pytest.raises(ValueError,match='Insufficient'):
        history.execute({'records':[record(1)]},tmp_path/'out',2)
    assert not (tmp_path/'out').exists()


def test_failure_preserves_completed_batches_and_does_not_retry(tmp_path,monkeypatch):
    monkeypatch.setattr(history,'available_calls',lambda ledger:(70,89))
    monkeypatch.setattr(history.bridge,'source_pins',lambda:{'source':'a'})
    calls=[]
    def replay(batch,run):
        calls.append(run)
        if len(calls)==2: raise RuntimeError('terminal fixture failure')
        return {'outcomes':[{'status':'judge_accept'}]}
    monkeypatch.setattr(history,'replay_batch',replay)
    with pytest.raises(RuntimeError,match='terminal fixture'):
        history.execute({'records':[record(i) for i in range(history.BATCH_ROWS + 1)]},tmp_path/'out',4)
    assert len(calls)==2
    assert (tmp_path/'out/completed-000.json').is_file()
    assert (tmp_path/'out/failure.json').is_file()
    assert not (tmp_path/'out/result.json').exists()


def test_batch_size_matches_the_bridge_limit():
    import fable_gpt55_transport as bridge
    assert history.BATCH_ROWS == bridge.MAX_BATCH_ROWS
    ids = [{'id': str(i)} for i in range(bridge.MAX_BATCH_ROWS)]
    bridge.schema_for({'phase': 'independent-solve-batch', 'data': {'requests': ids}})
    with pytest.raises(ValueError):
        bridge.schema_for({'phase': 'independent-solve-batch', 'data': {'requests': ids + [{'id': 'x'}]}})
