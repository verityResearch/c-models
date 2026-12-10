"""``STRICT_C_STATE_PROOF`` is default-off; missing pycparser fails closed when on."""
import builtins
from unittest.mock import patch

import pytest

from src.verification import forced_edge_audit as audit
from src.verification import forced_edge_state as state
from src.verification.engine import _forced_edge_overflow_check, _opt_in_enabled

CODE = 'long f(int x){return (long)x+1;}'


@pytest.mark.parametrize('value', ['', '0', 'no', 'off', 'false', 'yes please'])
def test_gate_off_never_consults_the_state_proof(monkeypatch, value):
    monkeypatch.setenv('STRICT_C_STATE_PROOF', value)
    with patch.object(state, 'prove_function_state',
                      side_effect=AssertionError('state proof consulted with the gate off')) as proof:
        with patch('subprocess.Popen', side_effect=AssertionError('native forbidden')):
            audit._local_edge_profiles(CODE, 'f', [('int', 'x')])
            result = audit._reachable_division_priorities(CODE, [('int', 'x')], 'f')
        assert getattr(result, 'state_proof', None) is None
        proof.assert_not_called()


@pytest.mark.parametrize('value', ['1', 'true', 'YES', ' on '])
def test_gate_on_consults_the_state_proof(monkeypatch, value):
    monkeypatch.setenv('STRICT_C_STATE_PROOF', value)
    result = audit._reachable_division_priorities(CODE, [('int', 'x')], 'f')
    assert result.state_proof['return_bounds'] == [-2147483647, 2147483648]


@pytest.mark.parametrize('missing', ['pycparser', 'src.verification.forced_edge_state'])
def test_missing_dependency_with_gate_on_is_infrastructure_error(monkeypatch, missing):
    """With the gate explicitly on, an absent parser or module fails closed.

    ``_prove_function_state`` answers ``None`` on ImportError, which would return
    the candidate to unqualified analysis instead of reporting the broken
    install. The eager imports in ``_state_proof_entry`` are what make the
    existing F6 infrastructure path see it.
    """
    monkeypatch.setenv('STRICT_C_STATE_PROOF', '1')
    original = builtins.__import__
    # A relative ``from .forced_edge_state import ...`` reaches ``__import__``
    # as the bare leaf with a nonzero level, so matching the dotted path alone
    # would let the real module load and prove the task.
    leaf = missing.rsplit('.', 1)[-1]

    def fail_import(name, *args, **kwargs):
        if name == missing or name.startswith(missing + '.') or name == leaf:
            raise ModuleNotFoundError('No module named ' + missing, name=missing)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, '__import__', fail_import)
    verdict, findings = _forced_edge_overflow_check(CODE, '')
    assert verdict == 'infrastructure_error'
    assert findings[0]['boundary_key'] == 'forced_edge_infrastructure_error'


@pytest.mark.parametrize('value', ['', '0', 'no', 'off', 'false', 'yes please',
                                   '1', 'true', 'YES', ' on ', 'True', 'ON', '2', 'enabled'])
def test_engine_and_audit_agree_on_the_flag(monkeypatch, value):
    """One flag, two gates: the audit shortcut and the engine consumer.

    They normalize the value in separate modules, so a change to either alone
    would silently split them - an audit that proves while the engine still
    reports the abstention, or the reverse. This pins them to one answer.
    """
    monkeypatch.setenv('STRICT_C_STATE_PROOF', value)
    assert audit._state_proof_enabled() is _opt_in_enabled('STRICT_C_STATE_PROOF')
