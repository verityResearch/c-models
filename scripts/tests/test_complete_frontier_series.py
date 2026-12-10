import pytest
from complete_frontier_series import action, probe


def test_actions_never_promote_unavailable():
    state = {'completed':None, 'live':True, 'failure':False, 'finished':False}
    assert action(state) == 'wait'
    state['completed'] = {'outcomes':[{'status':'oracle_unavailable'}]}
    assert action(state) == 'no_accepts'
    state['completed']['outcomes'].append({'status':'judge_accept'})
    assert action(state) == 'sign'


@pytest.mark.parametrize('flag', ['live', 'failure', 'finished'])
def test_terminal_missing_batch_stops(flag):
    state = {'completed':None, 'live':True, 'failure':False, 'finished':False}
    state[flag] = flag != 'live'
    with pytest.raises(RuntimeError): action(state)


def test_invalid_remote_names_refused_before_ssh():
    with pytest.raises(ValueError): probe('../escape', 0, 1)
