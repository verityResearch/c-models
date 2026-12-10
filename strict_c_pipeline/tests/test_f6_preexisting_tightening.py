"""D-20260929-03: reject-only F6 tightening for pre-existing unsound clears.

Static-analysis only: these tests call the division-priority analysis and
never compile or execute C.  Every refused shape carries a concrete
overflowing input in its comment.
"""

from __future__ import annotations

import pytest

from src.verification import forced_edge_audit as fea


def _unresolved(code: str, fn: str = "q"):
    parsed = fea._parse_sig(code, fn)
    assert parsed is not None
    _ret, params = parsed
    return fea._division_priority_pairs(code, params, fn).unresolved


_LOOP = "int q(int x,int n){{int r=0;for(int i=0;i<4;i++){{{body}}}return r;}}"
_USE = "r+=(i+1+2)%7;"

MUST_REFUSE = [
    # Index written only after the site: refused at base, so D-20260929-03's
    # reject-only contract keeps it refused (b5c10151 had cleared it).
    _LOOP.format(body=_USE + "i+=x;"),
    # Class 1: loop index written in the body.  Any input: i=2147483646
    # and i+1+2 overflows on the first iteration.
    _LOOP.format(body="i=2147483646;" + _USE),
    _LOOP.format(body="(i)=2147483646;" + _USE),
    _LOOP.format(body="*&i=2147483646;" + _USE),
    _LOOP.format(body="int*p=&i;*p=2147483646;" + _USE),
    # x=2147483645: i=2147483645 and i+1+2 overflows.
    _LOOP.format(body="i+=x;" + _USE),
    # Class 2: parameter-bounded index.  n=INT_MAX -> i reaches INT_MAX-1
    # and i+1+2 overflows.
    "int q(int x,int n){int r=0;for(int i=0;i<n;i++){r+=(i+1+2)%7;}"
    "return r;}",
    "int q(int x,int n){int r=0;for(int i=0;i<=n;i++){r+=(i+1+2)%7;}"
    "return r;}",
    "int q(int x,int n){int r=0;for(int i=0;i!=n;i++){r+=(i+1+2)%7;}"
    "return r;}",
    # n=INT_MAX: first iteration i=INT_MAX.
    "int q(int x,int n){int r=0;for(int i=n;i>0;i--){r+=(i+1+2)%7;}"
    "return r;}",
    # x=2147483645, n=INT_MAX: second iteration i=2147483645.
    "int q(int x,int n){int r=0;for(int i=0;i<n;i+=x){r+=(i+1+2)%7;}"
    "return r;}",
    # Large literal leaf: i=3 -> 3+2147483644 = INT_MAX, +2 overflows.
    "int q(int x,int n){int r=0;for(int i=0;i<4;i++){"
    "r+=(i+2147483644+2)%7;}return r;}",
    # Class 3: char leaves.  k=3: 3+97+2147483600 > INT_MAX.
    "int q(int x){int k=x%4;return (k+'a'+2147483600)%7;}",
    # a=255: 255+2147483600 > INT_MAX.
    "int q(unsigned char a){return (a+2147483600+1)%7;}",
    # Class 4: x=INT_MAX -> j+3 overflows.
    "int q(int x){int k=x%4;int j=k;(j)=x;return (j+3)%7;}",
    "int q(int x){int k=x%4;int j,m;j=m=x;return (j+1+2)%7;}",
    # Class 5: x=LONG_MAX -> k+1L overflows.
    "long q(long x){long k=x%4;k=x;return (k+1L+2L)%7L;}",
    # Generalized spellings of the same classes.
    # Reversed bound: n=INT_MAX -> i reaches INT_MAX-1.
    "int q(int x,int n){int r=0;for(int i=0;n>i;i++){r+=(i+1+2)%7;}"
    "return r;}",
    # i=i+1 step: n=INT_MAX -> i reaches INT_MAX-1.
    "int q(int x,int n){int r=0;for(int i=0;i<n;i=i+1){r+=(i+1+2)%7;}"
    "return r;}",
    # while-loop index: n=INT_MAX -> i reaches INT_MAX-1.
    "int q(int x,int n){int r=0;int i=0;while(i<n){r+=(i+1+2)%7;i++;}"
    "return r;}",
    # Leading char literal: k=3 -> 97+3+2147483600 > INT_MAX.
    "int q(int x){int k=x%4;return ('a'+k+2147483600)%7;}",
    # Nested parentheses on the written leaf: x=INT_MAX.
    "int q(int x){int k=x%4;int j=k;((j))=x;return (j+3)%7;}",
    # Compound write of a long leaf: x=LONG_MAX-2 -> k=1+x=LONG_MAX-1 and
    # k+1L+2L overflows.
    "long q(long x){long k=x%4;k+=x;return (k+1L+2L)%7L;}",
]


@pytest.mark.parametrize("code", MUST_REFUSE)
def test_preexisting_unsound_clears_refuse(code):
    assert _unresolved(code) != ()


MUST_CLEAR = [
    (_LOOP.format(body=_USE), "q"),
    ("int q(int x){const size_t n=7;int r=0;for(size_t i=0;i<n;++i)"
     "{r+=((int)i+3)%7;}return r;}", "q"),
    ("int q(int x){const int n=7;int r=0;for(int i=0;i<n;++i)"
     "{r+=(i+1+2)%7;}return r;}", "q"),
    ("int f(int seed){int seed_mod=seed%4;if(seed_mod<0)seed_mod+=4;"
     "int acc=0;for(size_t i=0;i<4;++i){int k=(seed_mod+(int)i*2+1)%4;"
     "acc+=k;}return acc;}", "f"),
    ("int q(short a){return (a+'a'+1)%7;}", "q"),
    ("long q(long x){long k=x%4;return (k+1L+2L)%7L;}", "q"),
    ("enum{N=5};int q(int x){int r=0;for(int i=0;i<N;i++)"
     "{r+=(i+1+2)%7;}return r;}", "q"),
    ("#define N 5\nint q(int x){int r=0;for(int i=0;i<N;i++)"
     "{r+=(i+1+2)%7;}return r;}", "q"),
    ("int q(int x){int r=0;for(int i=0;4>i;i++){r+=(i+1+2)%7;}"
     "return r;}", "q"),
    ("int q(int x){int r=0;for(int i=0;i<4;i=i+1){r+=(i+1+2)%7;}"
     "return r;}", "q"),
    ("int q(int x){int r=0;int i=0;while(i<4){r+=(i+1+2)%7;i++;}"
     "return r;}", "q"),
]


@pytest.mark.parametrize(("code", "fn"), MUST_CLEAR)
def test_sound_shapes_still_clear(code, fn):
    assert _unresolved(code, fn) == ()
