"""Invariant twins for borrowed storage across a call boundary (Phase A).

These replace the coverage pins that asserted aliasing was unproved. Each
invariant is stated positively where C defines the result and as a refusal
where it does not, so a regression in either direction fails a test.
"""
import pytest

from src.verification import forced_edge_state as state
pytestmark = pytest.mark.usefixtures("state_proof_enabled")

INT_MIN, INT_MAX = -(1 << 31), (1 << 31) - 1


def prove(code, name='f'):
    functions = state.parsed_functions(code)
    proof = state.make_proof(functions)
    with state._RecursionLimit():
        return proof.call(name, state.full_domain_arguments(proof, name))


def bounds(code, name='f'):
    v = prove(code, name)
    return (v.low, v.high)


def declines(code, name='f'):
    with pytest.raises(state.Unsupported):
        prove(code, name)


# --- shared object identity -------------------------------------------------

def test_two_parameters_into_one_object_share_it():
    # Replaces test_duplicate_pointer_arguments_are_not_assumed_disjoint[h(a,a)]:
    # the write through q lands where p reads, so the result is 2, never 1.
    code = ('static int h(int *p,int *q) {*p=1; *q=2; return *p;}'
            ' int f(int x) {int a[1]={0}; int n=h(a,a); return n;}')
    assert bounds(code) == (2, 2)


def test_write_through_one_alias_is_read_through_the_other():
    # Replaces test_duplicate_array_aliases_remain_unsupported and the
    # graph-borrow fill(a,a) twin: identity is tracked, not assumed away.
    code = ('static int fill(int *p,int *q) {p[0]=7; return q[0];}'
            ' int f(int x) {int a[2]={0}; int n=fill(a,a); return n;}')
    assert bounds(code) == (7, 7)


def test_overlapping_offsets_share_the_cell():
    code = ('static int g(int *x,int *y) {x[1]=7; return y[0];}'
            ' int f(int s) {int a[3]; a[0]=0; a[1]=0; a[2]=0; int n=g(a,a+1); return n;}')
    assert bounds(code) == (7, 7)


def test_distinct_objects_stay_independent():
    code = ('static int g(int *x,int *y) {x[0]=1; return y[0];}'
            ' int f(int s) {int a[1]; int b[1]; a[0]=0; b[0]=5; int n=g(a,b); return n;}')
    assert bounds(code) == (5, 5)


def test_local_alias_write_is_visible_through_the_base():
    # Replaces the unsafe-intermediate pin: *p=x through an alias of a is a
    # defined store, so a[0] carries exactly x's declared domain.
    code = 'int f(int x) { int a[2]={0,0}; int *p=a; *p=x; return a[0]; }'
    assert bounds(code) == (INT_MIN, INT_MAX)


def test_helper_write_through_a_local_alias_reaches_the_caller():
    # Replaces test_bad_helper_cannot_rescue_caller[int *q=p; q[0]=7;]: the
    # alias inside the helper writes the caller's cell.
    code = ('static int fill(int *p) {int *q=p; q[0]=7; return 1;}'
            ' int f(int x) {int a[2]; int n=fill(a); return a[0];}')
    assert bounds(code) == (7, 7)


# --- base plus offset bounds -----------------------------------------------

def test_begin_end_walk_sums_exactly_the_range():
    code = ('static int sum(const int *b,const int *e){int a=0;for(const int *p=b;p!=e;++p)a=a+*p;return a;}'
            ' int f(int s){int v[3];v[0]=1;v[1]=2;v[2]=4;int r=sum(v,v+3);return r;}')
    assert bounds(code) == (7, 7)


def test_offset_borrow_reads_the_shifted_cell():
    code = ('static int rd(const int *d){return d[0];}'
            ' int f(int s){int a[2];a[0]=3;a[1]=9;int r=rd(a+1);return r;}')
    assert bounds(code) == (9, 9)


def test_index_past_the_borrowed_extent_declines():
    declines('static int rd(const int *d){return d[2];}'
             ' int f(int s){int a[2];a[0]=3;a[1]=9;int r=rd(a);return r;}')


def test_offset_past_the_base_declines():
    declines('static int rd(const int *d){return d[0];}'
             ' int f(int s){int a[2];a[0]=3;a[1]=9;int r=rd(a+3);return r;}')


def test_negative_index_through_an_alias_declines():
    declines('int f(int s){int a[2];a[0]=1;a[1]=2;const int *p=a+1;return p[-2];}')


# --- one past the end --------------------------------------------------------

def test_one_past_the_end_may_be_formed():
    assert bounds('int f(int s){int a[2];a[0]=1;a[1]=2;const int *p=a+2;return 0;}') == (0, 0)


def test_one_past_the_end_may_not_be_dereferenced():
    declines('int f(int s){int a[2];a[0]=1;a[1]=2;const int *p=a+2;return *p;}')


# --- mutability -------------------------------------------------------------

def test_const_parameter_refuses_a_write():
    declines('static int bad(const int *d){d[0]=1;return d[0];}'
             ' int f(int s){int a[2];a[0]=3;a[1]=0;int r=bad(a);return r;}')


def test_const_alias_refuses_a_write():
    declines('int f(int s){int a[2];a[0]=0;a[1]=0;const int *p=a;p[1]=5;return a[1];}')


def test_const_parameter_beside_a_writable_one_still_refuses():
    # Another parameter may write the shared buffer; the const one still may not.
    declines('static int g(int *w,const int *r){w[0]=1;r[0]=2;return 0;}'
             ' int f(int s){int a[1];a[0]=0;int n=g(a,a);return n;}')


def test_alias_may_not_change_the_element_width():
    declines('int f(int s){int a[2];a[0]=0;a[1]=0;const long *p=(const long*)a;return (int)p[0];}')


# --- lifetime -----------------------------------------------------------------

def test_use_through_an_alias_after_free_declines():
    declines('int f(int s){int *b=malloc(2*sizeof *b);if(b==0)return 0;b[0]=1;b[1]=2;'
             'int *p=b;free(b);int v=p[0];return v;}')


def test_helper_freeing_a_borrowed_pointer_declines():
    declines('static int g(int *q){free(q);return 1;}'
             ' int f(int s){int *b=malloc(2*sizeof *b);if(b==0)return 0;b[0]=1;b[1]=2;'
             'int *p=b;int n=g(b);return p[0];}')


def test_double_free_declines():
    declines('int f(int s){int *b=malloc(2*sizeof *b);if(b==0)return 0;b[0]=1;b[1]=2;'
             'free(b);free(b);return 0;}')


def test_alias_escaping_its_block_declines():
    declines('int f(int s){int a[2];a[0]=5;a[1]=6;int *p; {int *q=a;p=q;} return p[0];}')


def test_heap_returned_without_cleanup_still_declines():
    declines('int f(int s){int *b=malloc(2*sizeof *b);if(b==0)return 0;b[0]=1;b[1]=2;'
             'int *p=b;int r=p[0];return r;}')


# --- unknown-call invalidation ----------------------------------------------

def test_unknown_call_while_a_borrow_is_live_declines():
    declines('int f(int s){int a[2];a[0]=1;a[1]=2;const int *p=a;int k=unknown(a);return p[0];}')


def test_unknown_call_inside_a_helper_declines():
    declines('static int g(int *q){int k=unknown(q);return q[0];}'
             ' int f(int s){int a[2];a[0]=1;a[1]=2;int n=g(a);return n;}')


# --- transactional: no partial effect --------------------------------------

def test_helper_that_declines_midway_leaves_no_partial_write():
    # The helper stores before hitting an unsupported operation. Nothing about
    # that store may survive: the whole proof declines rather than the caller
    # observing a[0]==5 from an incomplete effect.
    declines('static int g(int *q){q[0]=5;int k=unknown(q);return 1;}'
             ' int f(int s){int a[2];a[0]=0;a[1]=0;int n=g(a);return a[0];}')


def test_declining_branch_does_not_leak_a_write_into_the_other():
    # A write on a path that later declines must not join into the surviving
    # path's storage.
    declines('static int g(int *q,int c){if(c){q[0]=5;int k=unknown(q);return 1;}return 0;}'
             ' int f(int s){int a[1];a[0]=0;int n=g(a,s&1);return a[0];}')


# --- source identity ----------------------------------------------------------

def test_adding_an_out_of_bounds_alias_still_declines():
    # Replaces the source-mutation pin that added `int *p = values;`: an added
    # alias that is itself invalid must decline, so a changed source can never
    # silently ride an earlier proof.
    declines('int f(int s){int values[10];values[0]=1;int *p=values+11;return values[0];}')
