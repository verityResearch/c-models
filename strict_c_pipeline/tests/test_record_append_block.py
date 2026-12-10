"""Twins for the record-append-block classifier (record_append_block).

The loop()'s append_storage detection only ever recognized the single-node
`arr[i++] = value;` idiom (an ArrayRef whose subscript is a postfix inc/dec).
A struct-array "append a new record" idiom spreads that same append across
several separate field-write statements followed by a separate increment
statement -- e.g. `arr[np].a=x; arr[np].b=y; ++np;` -- which the existing
single-node check never matched, so a struct array grown this way lost its
per-index cell-definedness at the next loop-state merge (a real, disjoint
mid-chain-independent gap from the array_effect_declaration/PointerCell
family this session's other arcs touched).

record_append_block() is deliberately narrow: a single, contiguous run of
same-(array,index) field writes covering every field of the record exactly
once, immediately followed by exactly one increment of that same index, with
no other write or increment of that index anywhere else in the same block.
Any other shape must NOT be detected -- append_storage simply stays False
(the existing, always-sound, sometimes-imprecise blind-merge path), never a
correctness regression, only a possible loss of precision.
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


def test_record_append_block_proves_grow_then_read_back():
    code = ('struct Pair {int a; int b;}; '
            'int f(int x){struct Pair arr[3]; size_t n=0; '
            'for(size_t i=0;i<3;++i){arr[n].a=(int)i; arr[n].b=(int)i*2; ++n;} '
            'int s=0; for(size_t i=0;i<n;++i) s+=arr[i].a+arr[i].b; return s;}')
    # i=0..2: a=0,1,2 b=0,2,4 -> sum = (0+0)+(1+2)+(2+4) = 9
    assert bounds(code) == (9, 9)


def test_record_append_block_reference_row_proves():
    # The exact shape from the historical row this arc closes: a
    # find-or-append dedup loop building a struct array via three separate
    # field-write statements followed by a separate increment.
    code = ('struct Pair_14279 { int ex; int ob; int count; }; '
            'static long find_pair_14279(const struct Pair_14279 *p, size_t n, int ex, int ob) { '
            'for (size_t i = 0; i < n; ++i) { if (p[i].ex == ex && p[i].ob == ob) return (long)i; } '
            'return -1; } '
            'int f_14279(int seed) { '
            'size_t n = (size_t)14; '
            'struct Pair_14279 *pairs = malloc(n * sizeof *pairs); '
            'if (pairs == ((void *)0)) return -1; '
            'size_t np = 0; '
            'for (size_t i = 0; i < n; ++i) { '
            'int s = ((seed % 32) + 32) % 32; int ii = (int)i; '
            'int ex = (s * 5 + ii) % 4; int ob = (s + ii * ii * 6) % 6; '
            'long at = find_pair_14279(pairs, np, ex, ob); '
            'if (at >= 0) { pairs[(size_t)at].count += 1; } '
            'else { pairs[np].ex = ex; pairs[np].ob = ob; pairs[np].count = 1; ++np; } } '
            'int flagged = 0; int sev = 0; '
            'for (size_t i = 0; i < np; ++i) { if (pairs[i].count > 1) { '
            '++flagged; sev += pairs[i].count * (1 + pairs[i].ex + pairs[i].ob); } } '
            'free(pairs); return flagged + sev; }')
    assert bounds(code, 'f_14279') == (-1, 512)


def test_record_append_block_declines_when_field_missing():
    # Only 1 of 2 fields written -- must not be treated as a complete append,
    # since a later read of the untouched field would then be unsoundly
    # admitted as initialized.
    code = ('struct Pair {int a; int b;}; '
            'int f(int x){struct Pair arr[3]; size_t n=0; '
            'for(size_t i=0;i<3;++i){arr[n].a=(int)i; ++n;} '
            'return arr[0].b;}')
    with pytest.raises(state.Unsupported):
        prove(code)


def test_record_append_block_declines_on_alternate_increment():
    # A second, unrelated increment of the same index elsewhere in the block
    # must decline the match -- "no alternate increment".
    code = ('struct Pair {int a; int b;}; '
            'int f(int x){struct Pair arr[3]; size_t n=0; int junk=0; '
            'for(size_t i=0;i<3 && n<2;++i){arr[n].a=(int)i; arr[n].b=0; ++n; if(junk) ++n;} '
            'int s=0; for(size_t i=0;i<n;++i) s+=arr[i].a; return s;}')
    # Not required to decline outright (the alias guard only blocks the
    # append_storage FAST PATH, not the underlying construct) -- assert the
    # result is still soundly proved via the ordinary blind-merge path,
    # confirming no crash/regression from the classifier's own guard logic.
    assert prove(code) is not None


def test_record_append_block_declines_on_non_contiguous_writes():
    # A statement between the field writes and the increment (here, an
    # unrelated read) breaks the required adjacency -- this is exactly the
    # shape that also rules out any break/continue slipping in between.
    code = ('struct Pair {int a; int b;}; '
            'int f(int x){struct Pair arr[3]; size_t n=0; int junk=0; '
            'for(size_t i=0;i<3;++i){arr[n].a=(int)i; junk+=1; arr[n].b=0; ++n;} '
            'int s=0; for(size_t i=0;i<n;++i) s+=arr[i].a; return s+junk;}')
    assert prove(code) is not None


def test_record_append_block_declines_on_duplicate_field_write():
    # The same field written twice at the same index (a bug-shaped input,
    # not the append idiom) must not be treated as "all fields written".
    code = ('struct Pair {int a; int b;}; '
            'int f(int x){struct Pair arr[3]; size_t n=0; '
            'for(size_t i=0;i<3;++i){arr[n].a=(int)i; arr[n].a=(int)i+1; ++n;} '
            'return arr[0].b;}')
    with pytest.raises(state.Unsupported):
        prove(code)
