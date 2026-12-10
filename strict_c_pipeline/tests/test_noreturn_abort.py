"""Twins for a bare abort() statement (noreturn).

The generic statement() dispatcher had no case for a call to an unmodeled
external function used purely as a statement; abort() specifically is
standard, noreturn, and used throughout this corpus on malloc-failure
paths. A path through abort() contributes neither a continuing state nor
a return value -- the same shape Break/Continue already use to hand a
path off elsewhere, here handing it off to nothing.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    value = prove(code, name)
    return (value.low, value.high)


def test_abort_on_malloc_failure_path_proves():
    code = ('int f(int x){int *p=malloc(sizeof *p);if(p==0)abort();'
            '*p=x;int r=*p;free(p);return r;}')
    assert bounds(code) == (-2147483648, 2147483647)


def test_abort_with_arguments_still_declines():
    # Not the standard noreturn form -- a call shaped like abort(5) is
    # outside the checked subset, so this must not be silently accepted.
    code = 'int f(int x){if(x<0)abort(5);return x;}'
    with pytest.raises(state.Unsupported):
        prove(code)


def test_user_defined_abort_still_declines():
    # A user function that happens to be named abort() is not the stdlib
    # noreturn one; must not be treated as if it were.
    code = 'static void abort(int x){}\nint f(int x){if(x<0)abort();return x;}'
    with pytest.raises(state.Unsupported):
        prove(code)
