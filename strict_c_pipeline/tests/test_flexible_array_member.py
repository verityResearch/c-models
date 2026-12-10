"""Invariant twins for graph record array members and the flexible array
member (D-20260919-02, class 4).

Three mechanisms are twinned here, each stated positively where C defines the
result and as a refusal where it does not:

- indexed access to an array MEMBER of a heap record (``p->slots[i]``), which
  the base engine reaches only through a by-value record;
- a trailing flexible array member, whose extent comes from the allocation
  rather than the type (C11 6.7.2.1p18);
- the allocation form ``sizeof(T) + n * sizeof(E)`` that pays for that extent.

The extent is the load-bearing part: every index is checked against the count
the allocation actually paid for, so a flexible member is never a licence to
index past it.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")

FIXED = 'typedef struct C {struct C *next; size_t cap; long slots[3];} C;'
FLEX = 'typedef struct C {struct C *next; size_t cap; long slots[];} C;'


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    v = prove(code, name)
    return (v.low, v.high)


def declines(code, message, name='f'):
    """Refuse, and refuse for the stated reason.

    The reason is the assertion. Several of these shapes are refused by the
    base engine too, but for an unrelated earlier reason, so a bare
    "something raised" would pass whether or not the mechanism under test
    exists. Pinning the message is what makes the twin mean something.
    """
    with pytest.raises(state.Unsupported) as raised:
        prove(code, name)
    assert message in str(raised.value)


# --- array member of a heap record ------------------------------------------

def test_a_fixed_member_array_stores_and_reads_back():
    code = (FIXED + ' long f(int s) {'
            ' C *c = malloc(sizeof *c); if (c == 0) return -1;'
            ' c->next = 0; c->cap = 3;'
            ' for (size_t k = 0; k < 3; ++k) c->slots[k] = 0;'
            ' c->slots[1] = 7; long r = c->slots[1]; free(c); return r;}')
    assert bounds(code) == (-1, 7)


def test_a_member_index_past_the_extent_declines():
    code = (FIXED + ' long f(int s) {'
            ' C *c = malloc(sizeof *c); if (c == 0) return -1;'
            ' c->next = 0; c->slots[5] = 1; free(c); return 0;}')
    declines(code, 'array index not proven in bounds')


def test_reading_an_unwritten_member_cell_declines():
    code = (FIXED + ' long f(int s) {'
            ' C *c = malloc(sizeof *c); if (c == 0) return -1;'
            ' c->next = 0; long r = c->slots[0]; free(c); return r;}')
    declines(code, 'uninitialized graph member')


def test_a_store_at_an_unproven_index_keeps_the_old_values_too():
    # The index is somewhere in [0,2], so cell 0 may or may not have been
    # overwritten: reading it back gives the join, not the stored value.
    # A strong update at an unproven index would wrongly return exactly 9.
    code = (FIXED + ' long f(int s) {'
            ' C *c = malloc(sizeof *c); if (c == 0) return -1;'
            ' c->next = 0; c->slots[0] = 0; c->slots[1] = 0; c->slots[2] = 0;'
            ' long i = (long)(((s % 3) + 3) % 3); c->slots[i] = 9;'
            ' long r = c->slots[0]; free(c); return r;}')
    assert bounds(code) == (-1, 9)


# --- flexible array member --------------------------------------------------

def test_a_flexible_member_takes_the_extent_the_allocation_paid_for():
    code = (FLEX + ' long f(int s) {'
            ' C *c = malloc(sizeof(C) + 3 * sizeof(long)); if (c == 0) return -1;'
            ' c->next = 0; c->cap = 3;'
            ' for (size_t k = 0; k < 3; ++k) c->slots[k] = 0;'
            ' c->slots[2] = 5; long r = c->slots[2]; free(c); return r;}')
    assert bounds(code) == (-1, 5)


def test_indexing_past_the_paid_extent_declines():
    # Three elements were paid for, so slots[3] is outside the object even
    # though the type itself says nothing about the extent.
    code = (FLEX + ' long f(int s) {'
            ' C *c = malloc(sizeof(C) + 3 * sizeof(long)); if (c == 0) return -1;'
            ' c->next = 0; c->slots[3] = 1; free(c); return 0;}')
    declines(code, 'array index not proven in bounds')


def test_an_extent_that_is_not_one_value_declines():
    # The extent becomes the member's bound, so a range would mean indices
    # were checked against a count the allocation might not have paid for.
    code = (FLEX + ' long f(int s) {'
            ' long n = (long)(((s % 4) + 4) % 4);'
            ' C *c = malloc(sizeof(C) + n * sizeof(long)); if (c == 0) return -1;'
            ' c->next = 0; free(c); return 0;}')
    declines(code, 'flexible array extent not proven constant')


# The four twins below are boundary guards, not discriminators: the base
# engine refuses these shapes too, with the same message, because it has no
# flexible-array support at all. They do not prove the mechanism exists; they
# pin what it must keep refusing, so a later widening that starts accepting a
# wrong element size, a wrong record size, a non-trailing member or a missing
# extent fails here instead of silently admitting it.


def test_an_element_size_that_is_not_the_member_type_declines():
    # sizeof(int) does not pay for long elements; the allocation is then not
    # tied to the type being allocated.
    code = (FLEX + ' long f(int s) {'
            ' C *c = malloc(sizeof(C) + 3 * sizeof(int)); if (c == 0) return -1;'
            ' c->next = 0; free(c); return 0;}')
    declines(code, 'graph allocation size not tied to pointed type')


def test_a_record_sizeof_that_is_not_the_allocated_type_declines():
    code = (FLEX + ' typedef struct D {long other;} D;'
            ' long f(int s) {'
            ' C *c = malloc(sizeof(D) + 3 * sizeof(long)); if (c == 0) return -1;'
            ' c->next = 0; free(c); return 0;}')
    declines(code, 'graph allocation size not tied to pointed type')


def test_a_dimensionless_member_that_is_not_last_declines():
    # Only a trailing member is a flexible array member. Anywhere else the
    # record has no defined layout for this engine to model.
    code = ('typedef struct C {long slots[]; struct C *next;} C;'
            ' long f(int s) {'
            ' C *c = malloc(sizeof(C) + 3 * sizeof(long)); if (c == 0) return -1;'
            ' c->next = 0; free(c); return 0;}')
    declines(code, 'graph allocation size not tied to pointed type')


def test_a_flexible_record_without_the_extent_form_declines():
    # sizeof *c alone pays for no elements, so there is no extent to give
    # the member and the allocation is refused rather than guessed at.
    code = (FLEX + ' long f(int s) {'
            ' C *c = malloc(sizeof *c); if (c == 0) return -1;'
            ' c->next = 0; free(c); return 0;}')
    declines(code, 'unsupported graph member')
