"""D-20260929-02: F6 additive soundness tightening and G3 chain redo.

Static-analysis only: these tests call the division-priority analysis and
never compile or execute C.

(1) Reject-only tightening of the per-operand additive origin: static locals
    written anywhere in the function, file-scope globals, casts over
    unproven inner arithmetic and unsigned->signed casts of unbounded
    unsigned values are not exact/bounded origins.
(2) G3 redo: a 2..8 operator top-level +/- chain clears only when every leaf
    gets a sound interval from the same per-operand function as the
    two-operand path, every partial is signed int/long and every
    intermediate partial fits.  Chains with a known-unsigned leaf keep the
    pre-G3 behaviour; anything else keeps the ambiguous refusal.
"""

from __future__ import annotations

import pytest

from src.verification import forced_edge_audit as fea


AMBIGUOUS = "pre-remainder additive expression is ambiguous"


def _unresolved(code: str, fn: str = "q"):
    parsed = fea._parse_sig(code, fn)
    assert parsed is not None
    _ret, params = parsed
    return fea._division_priority_pairs(code, params, fn).unresolved


POSITIVES = [
    (
        "int f(int seed){int seed_mod=seed%4;int acc=0;"
        "for(size_t i=0;i<4;++i){int k=(seed_mod+(int)i*2+1)%4;acc+=k;}"
        "return acc;}",
        "f",
    ),
    (
        "int f(int seed){int base=seed%17;int acc=0;"
        "for(size_t i=0;i<4;++i){int k=(base+(int)i*5+3)%17;acc+=k;}"
        "return acc;}",
        "f",
    ),
    ("int q(int x){int k=x%4;return (k+1+2)%7;}", "q"),
    ("int q(short a,short b,short c){return (a+b+c)%7;}", "q"),
    ("long q(int a,int b,int c){return ((long)a+b+c)%7L;}", "q"),
    # Cast over inner arithmetic that is itself proven in range.
    ("int q(short a,int x){int k=x%4;return (a+(short)(k+1))%7;}", "q"),
]


@pytest.mark.parametrize(("code", "fn"), POSITIVES)
def test_sound_additive_chains_clear(code, fn):
    assert _unresolved(code, fn) == ()


REFUTATIONS = [
    # Shadowed leaf: the inner k is INT_MAX.
    "int q(int x){int k=x%4;{int k=2147483647;return (k+1+2)%7;}}",
    # Mutated leaf.
    "int q(int x){int k=x%4;k+=2147483647;return (k+1+2)%7;}",
    # Pointer-escaped leaf.
    "void g(int*);int q(int x){int k=x%4;g(&k);return (k+1+2)%7;}",
    # Loop-mutated leaf.
    "int q(int x,int n){int k=x%4;for(int i=0;i<n;i++){k+=1000;}"
    "return (k+1+2)%7;}",
    # Static storage written after the remainder (persists across calls).
    "int q(int x){static int k=1;int r=(k+1+2)%7;k=x;return r;}",
    "int q(int x){static int k=1;int r=(k+3)%7;k=x;return r;}",
    # Global leaves.
    "int g;int q(int x){return (g+1+2)%7;}",
    "int g;int q(int x){return (g+3)%7;}",
    # Unsigned->signed cast of an unbounded unsigned value.
    "int q(unsigned a){return ((int)a+1+2)%7;}",
    # Cast over unproven inner arithmetic (c+d may overflow first).
    "int q(int a,int c,int d){return (a+(short)(c+d))%7;}",
    # Intermediate overflow before the final subtraction.
    "int q(int x){int k=x%4;return (k+2147483647-5)%7;}",
    # Unbounded parameters.
    "int q(int a,int b,int c){return (a+b+c)%7;}",
]


@pytest.mark.parametrize("code", REFUTATIONS)
def test_unsound_additive_shapes_refuse(code):
    assert _unresolved(code), "unsound additive shape was cleared"


CHAIN_REFUTATIONS = [
    code for code in REFUTATIONS
    if code.count("+") + code.count("-") >= 2 and "(g+3)" not in code
    and "(k+3)" not in code and "(short)" not in code
    and "g(&k)" not in code
]


@pytest.mark.parametrize("code", CHAIN_REFUTATIONS)
def test_unsound_chains_keep_ambiguous_refusal(code):
    unresolved = _unresolved(code)
    assert any(AMBIGUOUS in reason for reason in unresolved), unresolved


def test_unsigned_converting_chain_keeps_legacy_refusal():
    # a+b+1U converts to unsigned int: not cleared by the signed chain path;
    # it keeps the pre-G3 legacy handling (which refuses this shape).
    unresolved = _unresolved("int q(short a,short b){return (a+b+1U)%7;}")
    assert any(AMBIGUOUS in reason for reason in unresolved), unresolved


def test_sizeof_leaf_keeps_legacy_clear():
    # k+sizeof(int)+1 converts to size_t (defined unsigned wrap), so it cannot
    # signed-overflow; the dropped sizeof-chain refusal was not an overflow
    # and 8e1b6efd cleared this shape.
    assert _unresolved(
        "int q(int x){int k=x%4;return (k+sizeof(int)+1)%7;}"
    ) == ()


def test_two_operand_bounded_shape_unchanged():
    assert _unresolved("int q(short a,short b){return (a+b)%7;}") == ()


# Monotonicity: real admitted samples that cleared at 8e1b6efd must clear.
REAL_SOURCE_20014 = r"""#include <stddef.h>

int f_20014(int seed) {
    static const int sizes_tbl[4] = {1, 2, 4, 8};
    size_t n = 7;
    int seed_mod = seed % 4;
    if (seed_mod < 0) seed_mod += 4;
    int cursor = 0;
    int total_pad = 0;
    int struct_align = 1;
    /* Single forward layout pass: align each member, accrue padding. */
    for (size_t i = 0; i < n; ++i) {
        int k = (seed_mod + (int)i * 2 + 1) % 4;
        int sz = sizes_tbl[k];
        int al = sz; /* natural alignment == size for {1,2,4,8} */
        int aligned = (cursor + (al - 1)) & ~(al - 1);
        total_pad += aligned - cursor;
        cursor = aligned + sz;
        if (al > struct_align) struct_align = al;
    }
    int total_size = (cursor + (struct_align - 1)) & ~(struct_align - 1);
    /* Fold three layout facts into a bounded fingerprint. */
    unsigned acc = 0U;
    acc = (acc + (unsigned)total_size) % 258U;
    acc = (acc + (unsigned)total_pad) % 258U;
    acc = (acc + (unsigned)n) % 258U;
    return (int)acc;
}
"""

REAL_SOURCE_20045 = r"""#include <stdlib.h>
#include <stddef.h>

struct node_20045 {
    int key;
    struct node_20045 *left;
    struct node_20045 *right;
};

static int insert_20045(struct node_20045 **link, int k) {
    if (*link == NULL) {
        struct node_20045 *t = malloc(sizeof *t);
        if (t == NULL) return 0;
        t->key = k;
        t->left = NULL;
        t->right = NULL;
        *link = t;
        return 1;
    }
    if (k < (*link)->key) {
        return insert_20045(&(*link)->left, k);
    }
    if (k > (*link)->key) {
        return insert_20045(&(*link)->right, k);
    }
    return 1;
}

static int height_20045(const struct node_20045 *r) {
    if (r == NULL) return 0;
    int lh = height_20045(r->left);
    int rh = height_20045(r->right);
    return 1 + (lh > rh ? lh : rh);
}

static void free_20045(struct node_20045 *r) {
    if (r == NULL) return;
    free_20045(r->left);
    free_20045(r->right);
    free(r);
}

int f_20045(int seed) {
    int base = seed % 17;
    if (base < 0) base += 17;
    struct node_20045 *root = NULL;
    for (size_t i = 0; i < 8; ++i) {
        int k = (base + (int)i * 5 + 3) % 17;
        if (!insert_20045(&root, k)) {
            free_20045(root);
            return -1;
        }
    }
    int h = height_20045(root);
    free_20045(root);
    return (int)((unsigned int)h * 100U + (unsigned int)base);
}
"""


@pytest.mark.parametrize(
    ("code", "fn"),
    [(REAL_SOURCE_20014, "f_20014"), (REAL_SOURCE_20045, "f_20045")],
)
def test_real_admitted_samples_stay_cleared(code, fn):
    assert _unresolved(code, fn) == ()


# New leaf rules must reject parenthesized-lvalue writes, multi-declarator
# address escapes and in-body loop-index writes.
NEW_LEAF_REFUTATIONS = [
    "int q(short x,int y){int M=y%4; (M)=y; return (x+M+1)%7;}",
    "int q(short x,int y){int M=y%4, *p=&M; *p=y; return (x+M+1)%7;}",
    "int q(short x){int acc=0;for(int i=0;i<4;i++){acc=(i+x+1)%7; i+=x;}"
    "return acc;}",
]


@pytest.mark.parametrize("code", NEW_LEAF_REFUTATIONS)
def test_new_leaf_rules_reject_hidden_writes(code):
    assert _unresolved(code), "hidden write was cleared"
