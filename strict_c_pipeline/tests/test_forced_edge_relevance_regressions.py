"""Regression matrix for forced-edge relevance and inverse witnesses.

These cases are intentionally small.  A source-analysis miss may either be
solved exactly or surfaced as an infrastructure gap, but it must never be
reported as a clean F6 result.  Safe control-flow shapes, conversely, must not
be rejected merely because they use recursion or function pointers.
"""

from __future__ import annotations

import time
from unittest import mock

import pytest

from src.verification import forced_edge_audit as fea


INFRA_KEY = "forced_edge_infrastructure_error"


def _priorities(code: str, fn: str = "q"):
    parsed = fea._parse_sig(code, fn)
    assert parsed is not None
    _ret, params = parsed
    return fea._division_priority_pairs(code, params, fn)


def _rows(code: str, fn: str = "q"):
    parsed = fea._parse_sig(code, fn)
    assert parsed is not None
    ret, params = parsed
    priorities = fea._division_priority_pairs(code, params, fn)
    return fea._gen_inputs(
        ret,
        params,
        fn,
        priorities,
        include_constant_division_fallback=fea._has_signed_division_surface(
            code, fn
        ),
        division_types=fea._resolve_division_param_types(code, params, fn),
        source_code=code,
    )


def _audit(code: str, fn: str = "q"):
    return fea.forced_edge_audit(
        code,
        signature=fn,
        active_code=code,
    )


def _assert_exact_finding(code: str, key, fn: str = "q"):
    findings = _audit(code, fn)
    assert findings, "unsafe source was reported clear"
    assert any(item.get("boundary_key") == key for item in findings), findings
    return findings


def _assert_finding_or_gap(code: str, key, fn: str = "q"):
    findings = _audit(code, fn)
    assert findings, "unresolved unsafe source was reported clear"
    assert any(
        item.get("boundary_key") in {key, INFRA_KEY}
        for item in findings
    ), findings
    return findings


@pytest.mark.parametrize(
    ("declaration", "guard"),
    [
        ("int *gate", "if (gate) return 0;"),
        ("int *gate", "if (!gate) return 0;"),
        ("void *gate", "if (gate) return 0;"),
        ("void *gate", "if (!gate) return 0;"),
        ("double gate", "if (gate != 0.0) return 0;"),
        ("double gate", "if (gate == 0.0) return 0;"),
    ],
)
def test_constant_division_profiles_both_control_polarities(
    declaration,
    guard,
):
    code = (
        f"int q({declaration}){{{guard}"
        "return (-2147483647-1)/-1;}"
    )
    _assert_exact_finding(code, ("int", "div"))


@pytest.mark.parametrize(
    ("declaration", "guard"),
    [
        ("int *gate", "if (gate) return 0;"),
        ("int *gate", "if (!gate) return 0;"),
        ("double gate", "if (gate != 0.0) return 0;"),
        ("double gate", "if (gate == 0.0) return 0;"),
    ],
)
def test_parameter_division_profiles_preserve_roles_and_vary_gate(
    declaration,
    guard,
):
    code = f"int q({declaration},int a,int b){{{guard}return a/b;}}"
    _assert_exact_finding(code, ("int", "div"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int gate,int a,int b){if(gate<=1)return 0;return a/b;}",
        "int q(int gate,int a,int b){if(gate!=1000)return 0;return a/b;}",
        "int q(int gate,int a,int b){if(!(gate&4))return 0;return a/b;}",
        "int q(int gate,int a,int b){"
        "switch(gate){case 7:return a/b;default:return 0;}}",
        "int q(int gate,int a,int b){if(gate%5!=2)return 0;return a/b;}",
        "int q(int gate,int a,int b){return (gate!=1)&&(a/b);}",
    ],
)
def test_nonrole_control_shapes_never_false_clear(code):
    _assert_finding_or_gap(code, ("int", "div"))


@pytest.mark.parametrize(
    "code",
    [
        "static int h(int gate,int a,int b){"
        "if(gate%5!=2)return 0;return a/b;}"
        "int q(int gate,int a,int b){return h(gate,a,b);}",
        "int q(int gate,int a,int b){int g=gate%5;"
        "if(g!=2)return 0;return a/b;}",
        "int gate=0;int q(void){if(gate!=2)return 0;"
        "int a=(-2147483647-1),b=-1;return a/b;}",
    ],
)
def test_unprofiled_control_dependencies_fail_closed(code):
    findings = _audit(code)
    assert findings
    assert findings[0]["boundary_key"] in {
        ("int", "div"),
        INFRA_KEY,
    }


def test_safe_nonoverflowing_division_control_remains_clear():
    code = "int q(int gate,int a){if(gate)return a/2;return 0;}"
    assert _audit(code) == []


@pytest.mark.parametrize(
    "declaration",
    [
        "int d = 4294967295U;",
        "int d = (2147483647U + 2147483648U);",
    ],
)
def test_unsigned_constant_conversion_is_not_mistaken_for_safe_denominator(
    declaration,
):
    code = f"long q(long x){{{declaration}return x/d;}}"
    _assert_exact_finding(code, ("long", "div"))


def test_small_unsigned_denominator_remains_safe():
    code = "long q(long x){unsigned int d=32U;return x/d;}"
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_nested_final_signed_cast_controls_division_type():
    code = (
        "long q(long x,int flag){double d=flag?-1.0:1.0;"
        "return x/((long)((double)d));}"
    )
    findings = _assert_exact_finding(code, ("long", "div"))
    assert any("1" in str(item.get("input")) for item in findings)


def test_nonintegral_helper_division_stays_irrelevant():
    code = (
        "static double h(double x){return x/2.0;}"
        "int q(int x){return (int)h((double)x);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "long q(long x,double d){{long d=-1;return x/d;}}",
        (
            "long q(long x,int flag){{double d=2.0;(void)d;}"
            "{long d=-1;return flag?x/d:x;}}"
        ),
    ],
)
def test_inner_integer_shadow_is_not_classified_by_outer_float_type(code):
    _assert_exact_finding(code, ("long", "div"))


def test_stable_typedef_function_pointer_reaches_dividing_helper():
    code = (
        "typedef long(*fp)(long,long);"
        "static long h(long a,long b){return a/b;}"
        "long q(long x,long y){fp p=h;return p(x,y);}"
    )
    priorities = _priorities(code)
    assert priorities.unresolved == ()
    assert (0, 1, ("long", "div")) in priorities
    _assert_exact_finding(code, ("long", "div"))


def test_composite_cast_function_pointer_never_clears_unanalysed_helper():
    code = (
        "typedef long(*fp)(long,long);"
        "static long h(long a,long b){return a/b;}"
        "long q(long x,long y){return ((fp)h)(x,y);}"
    )
    priorities = _priorities(code)
    assert priorities or priorities.unresolved
    _assert_finding_or_gap(code, ("long", "div"))


def test_conditional_function_pointer_with_unsafe_arm_is_a_gap_or_finding():
    code = (
        "typedef long(*fp)(long,long);"
        "static long h(long a,long b){return a/b;}"
        "static long k(long a,long b){return a+b;}"
        "long q(int flag,long a,long b){return (flag?h:k)(a,b);}"
    )
    priorities = _priorities(code)
    assert priorities or priorities.unresolved
    _assert_finding_or_gap(code, ("long", "div"))


@pytest.mark.parametrize(
    "code",
    [
        "static int h(int a){return a*a;}int q(double x){return h(x);}",
        (
            "static int h(double x){int y=(int)x;return y*y;}"
            "int q(double x){return h(x-1.0);}"
        ),
    ],
)
def test_noninteger_root_to_integer_helper_never_clears(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int h(unsigned x){return (int)x*(int)x;}"
            "int q(unsigned x){return h(x-1U);}"
        ),
        (
            "static int h(unsigned x){int y=(int)x;return y*y;}"
            "int q(unsigned x){return h(x-1U);}"
        ),
    ],
)
def test_signed_cast_helper_square_maps_exact_caller_input(code):
    priorities = _priorities(code)
    assert ((46342,), ("int", "mul")) in priorities.legacy_inputs
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "body",
    [
        "return (s)x*(s)x;",
        "s y=(s)x;return y*y;",
    ],
)
def test_typedef_signed_cast_helper_never_false_clears(body):
    code = (
        "typedef int s;"
        f"static int h(unsigned x){{{body}}}"
        "int q(unsigned x){return h(x-1U);}"
    )
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int h(const int*p){return (*p)*(*p);}"
            "int q(int x){int y=x-1;return h(&y);}"
        ),
        (
            "struct S{int y;};"
            "static int h(int x){struct S s={x};return s.y*s.y;}"
            "int q(int x){return h(x-1);}"
        ),
        (
            "static int h(int x){int a[1]={x};return a[0]*a[0];}"
            "int q(int x){return h(x-1);}"
        ),
    ],
)
def test_lvalue_helper_amplification_never_false_clears(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int h(int x){return -x;}"
            "int q(int x){return h(x-1);}"
        ),
        (
            "#include <stdlib.h>\n"
            "static int h(int x){return abs(x);}"
            "int q(int x){return h(x-1);}"
        ),
    ],
)
def test_transformed_helper_negation_maps_exact_caller_input(code):
    priorities = _priorities(code)
    assert ((-2147483647,), ("int", "neg")) in priorities.legacy_inputs
    _assert_exact_finding(code, ("int", "neg"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int n){if(n<=0)return 0;if(n>10)n=10;return q(n-1)+1;}",
        (
            "static int h(int x){return x+1;}"
            "static int k(int x){return x+2;}"
            "int q(int flag,int x){int(*p)(int)=flag?h:k;return p(x);}"
        ),
        "static int h(int x){return x+1;}int q(int x){return (h)(x);}",
    ],
)
def test_safe_control_flow_shapes_do_not_create_relevance_gaps(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "long q(unsigned long u,long d){return (long)u/d;}",
        "long q(unsigned long u,long d){return ((long)u)/d;}",
    ],
)
def test_signed_cast_numerator_is_not_masked_by_unsigned_parameter(code):
    _assert_exact_finding(code, ("long", "div"))


def test_exact_source_profiles_survive_generic_priority_cap():
    code = (
        "int q(int x){"
        "if(0){volatile int a=(x-1)/-1;(void)a;}"
        "if(0){volatile int b=(x-2)/-1;(void)b;}"
        "if(0){volatile int c=(x-3)/-1;(void)c;}"
        "return (x-200)/-1;}"
    )
    with mock.patch.object(fea, "_MAX_DIVISION_PRIORITY_ROWS", 2):
        rows = _rows(code)
    assert any(
        row[1] == ("int", "div") and "-2147483448" in row[0]
        for row in rows
    )


@pytest.mark.parametrize(
    ("code", "values", "key"),
    [
        ("int q(int x){return (x-1)*(x-1);}", (46342,), ("int", "mul")),
        (
            "int q(int x){int y=x-1;return y*y;}",
            (46342,),
            ("int", "mul"),
        ),
        (
            "int q(int x,int y){return (x-1)*(y-1);}",
            (46342, 46342),
            ("int", "mul"),
        ),
        (
            "int q(unsigned x){return (int)(x-1U)*(int)(x-1U);}",
            (46342,),
            ("int", "mul"),
        ),
        (
            "int q(int x){int y=x-1;return -y;}",
            (-2147483647,),
            ("int", "neg"),
        ),
        (
            "#include <stdlib.h>\nint q(int x){return abs(x-1);}",
            (-2147483647,),
            ("int", "neg"),
        ),
    ],
)
def test_root_affine_amplification_maps_exact_input(code, values, key):
    priorities = _priorities(code)
    assert (values, key) in priorities.legacy_inputs
    _assert_exact_finding(code, key)


def test_conditional_operand_solver_does_not_choose_wrong_branch_trigger():
    code = (
        "#include <limits.h>\n"
        "static int h(int a,int b){return a/b;}"
        "int q(int x,int y){"
        "return h(x==2?INT_MIN+1:INT_MIN,y==3?-1:1);}"
    )
    priorities = _priorities(code)
    wrong_profile = (0, 1, ("int", "div"), 2, 3)
    assert wrong_profile not in priorities
    if not priorities.unresolved:
        assert any(
            len(role) >= 5
            and role[:3] == (0, 1, ("int", "div"))
            and role[3] != 2
            and role[4] == 3
            for role in priorities
        )
    _assert_finding_or_gap(code, ("int", "div"))


@pytest.mark.parametrize(
    ("code", "key"),
    [
        (
            "#include <stdlib.h>\n"
            "int q(int x){return div(x-1,-1).quot;}",
            ("int", "div"),
        ),
        (
            "#include <stdlib.h>\n"
            "long q(long x){return ldiv(x-1L,-1L).quot;}",
            ("long", "div"),
        ),
    ],
)
def test_transformed_standard_quotient_helper_never_false_clears(code, key):
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    ("code", "key"),
    [
        (
            "int q(int x,int guard){return guard?-x:x;}",
            ("int", "neg"),
        ),
        (
            "long q(long x,int guard){return guard?-x:x;}",
            ("long", "neg"),
        ),
        (
            "static int h(int x,int guard){return guard?-x:x;}"
            "int q(int x,int guard){return h(x,guard);}",
            ("int", "neg"),
        ),
        (
            "static long h(long x,int guard){return guard?-x:x;}"
            "long q(long x,int guard){return h(x,guard);}",
            ("long", "neg"),
        ),
    ],
)
def test_multi_parameter_negation_never_false_clears(code, key):
    _assert_finding_or_gap(code, key)


def test_optimized_affine_negation_diagnostic_keeps_negation_key():
    code = "int q(int x){return -(x-1);}"
    priorities = _priorities(code)
    assert ((-2147483647,), ("int", "neg")) in priorities.legacy_inputs
    findings = _assert_exact_finding(code, ("int", "neg"))
    assert any(
        "1 - -2147483647" in str(item.get("ub_kind"))
        for item in findings
    )


@pytest.mark.parametrize(
    "code",
    [
        "int q(int a,int b){return sizeof(a/(b==2?1:1));}",
        "int q(int x){return sizeof(x*x);}",
        "int q(int x){return (int)_Alignof(int[(x*x)?1:1]);}",
        "int q(int x){return _Generic((x),int:1,default:x*x);}",
    ],
)
def test_unevaluated_arithmetic_surfaces_remain_safe(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_guarded_direct_helper_multiplication_remains_clear():
    code = (
        "static int h(int a,int b){"
        "if(a>46340||a<-46340||b>46340||b<-46340)return 0;"
        "return a*b;}"
        "int q(int a,int b){return h(a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_unguarded_direct_helper_multiplication_fires_at_runtime():
    code = (
        "static int h(int a,int b){return a*b;}"
        "int q(int a,int b){return h(a,b);}"
    )
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp const p=h;return p(a,b);}",
            id="const-alias",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp volatile p=h;return p(a,b);}",
            id="volatile-alias",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp p;p=h;return p(a,b);}",
            id="split-assignment",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp p=0;p=&h;return p(a,b);}",
            id="split-address-assignment",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static fp p=h;long q(long a,long b){return p(a,b);}",
            id="global-initializer",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static fp p;long q(long a,long b){p=h;return p(a,b);}",
            id="global-assignment",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp p[1]={h};return p[0](a,b);}",
            id="array-initializer",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){fp p[1];p[0]=h;return p[0](a,b);}",
            id="array-assignment",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);struct S{fp p;};"
            "static long h(long a,long b){return a/b;}"
            "long q(long a,long b){struct S s={h};return s.p(a,b);}",
            id="struct-member",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static fp choose(void){return h;}"
            "long q(long a,long b){return choose()(a,b);}",
            id="returned-pointer",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static long apply(fp p,long a,long b){return p(a,b);}"
            "long q(long a,long b){return apply(h,a,b);}",
            id="higher-order-argument",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static long k(long a,long b){return a+b;}"
            "static long apply(fp p,long a,long b){return p(a,b);}"
            "long q(int f,long a,long b){return apply(f?h:k,a,b);}",
            id="higher-order-conditional",
        ),
        pytest.param(
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a/b;}"
            "static long k(long a,long b){return a+b;}"
            "static fp choose(int f){return f?h:k;}"
            "long q(int f,long a,long b){return choose(f)(a,b);}",
            id="returned-pointer-conditional",
        ),
        pytest.param(
            "static int bad(int x){return (x-1)*(x-1);}"
            "static int dispatch(int(*p)(int),int x){return p(x);}"
            "int q(int x){return dispatch(bad,x);}",
            id="higher-order-square",
        ),
        pytest.param(
            "static int safe(int x){return x;}"
            "static int bad(int x){return (x-1)*(x-1);}"
            "static int(*tab[2])(int)={safe,bad};"
            "int q(int f,int x){return tab[f&1](x);}",
            id="global-function-table",
        ),
        pytest.param(
            "static int bad(int x){return (x-1)*(x-1);}"
            "struct V{int(*fn)(int);};static struct V v={bad};"
            "int q(int x){return v.fn(x);}",
            id="global-function-member",
        ),
    ],
)
def test_indirect_unsafe_call_shapes_never_false_clear(code):
    key = ("long", "div") if "long q" in code else ("int", "mul")
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int safe(int x){return x;}"
            "static int(*tab[1])(int)={safe};"
            "int q(int x){return tab[0](x);}"
        ),
        (
            "static int safe(int x){return x;}"
            "struct V{int(*fn)(int);};static struct V v={safe};"
            "int q(int x){return v.fn(x);}"
        ),
        (
            "typedef int(*fp)(int);static int safe(int x){return x;}"
            "static fp choose(void){return safe;}"
            "int q(int x){return choose()(x);}"
        ),
        (
            "typedef int(*fp)(int);static int safe(int x){return x;}"
            "static int apply(fp p,int x){return p(x);}"
            "int q(int x){return apply(safe,x);}"
        ),
        (
            "typedef int(*fp)(int,int);"
            "static int bad(int a,int b){return a/b;}"
            "static int safe(int a,int b){return a+b;}"
            "static int unrelated(int a,int b){fp p=bad;return p(a,b);}"
            "int q(int a,int b){fp p=safe;return p(a,b);}"
        ),
    ],
)
def test_finite_safe_indirect_dispatch_remains_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "typedef int(*fp)(int,int);"
            "static int safe(int a,int b){return a+b;}"
            "static int bad(int a,int b){return a/b;}"
            "fp target=safe;"
            "int q(int a,int b){return target(a,b);}"
        ),
        (
            "typedef int(*fp)(int,int);"
            "static int safe(int a,int b){return a+b;}"
            "static int bad(int a,int b){return a/b;}"
            "fp table[1]={safe};"
            "int q(int a,int b){return table[0](a,b);}"
        ),
        (
            "typedef int(*fp)(int,int);struct V{fp call;};"
            "static int safe(int a,int b){return a+b;}"
            "static int bad(int a,int b){return a/b;}"
            "struct V vector={safe};"
            "int q(int a,int b){return vector.call(a,b);}"
        ),
    ],
)
def test_external_mutable_file_scope_dispatch_never_clears(code):
    priorities = _priorities(code)
    assert any(
        "external mutable function-pointer binding" in gap
        for gap in priorities.unresolved
    ), priorities.unresolved
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "objects,body",
    [
        ("fp target=safe;", "return (*target)(a,b);"),
        ("fp target=safe;", "fp local=target;return local(a,b);"),
        (
            "static fp base=safe;fp target=base;",
            "return target(a,b);",
        ),
        (
            "struct V vector={safe};",
            "fp local=vector.call;return local(a,b);",
        ),
        (
            "static const struct V stable={safe};"
            "const struct V *vector=&stable;",
            "return vector->call(a,b);",
        ),
    ],
)
def test_external_mutable_binding_dependencies_never_clear(objects, body):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        f"{objects}int q(int a,int b){{{body}}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_helper_returned_external_mutable_binding_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;static fp choose(void){return target;}"
        "int q(int a,int b){return choose()(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_external_mutable_multi_declarator_dispatch_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp first=safe,target=safe;"
        "int q(int a,int b){return target(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "declaration",
    [
        "fp * const first=&(fp){safe}, *target=&(fp){safe};",
        "fp * const first=&(fp){safe}, * const target=&(fp){safe};",
    ],
)
def test_multi_declarator_callback_pointer_semantics_never_clear_mutable_storage(
        declaration):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        + declaration
        + "int q(int a,int b){return (*target)(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_multi_declarator_const_callback_storage_remains_clear():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp const *first=&(fp const){safe},"
        "* const target=&(fp const){safe};"
        "int q(int a,int b){return (*target)(a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "helpers",
    [
        "static int apply(fp f,int a,int b){return f(a,b);}",
        (
            "static int apply(fp f,int a,int b){"
            "fp local=f;return local(a,b);}"
        ),
        (
            "static int inner(fp f,int a,int b){return f(a,b);}"
            "static int apply(fp f,int a,int b){return inner(f,a,b);}"
        ),
    ],
)
def test_external_mutable_callback_argument_never_clears(helpers):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        f"{helpers}int q(int a,int b){{return apply(target,a,b);}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "providers",
    [
        "static fp choose(fp value){return value;}",
        "static fp choose(fp value){fp local=value;return local;}",
        (
            "static fp inner(fp value){return value;}"
            "static fp choose(fp value){return inner(value);}"
        ),
    ],
)
def test_external_mutable_returned_callback_argument_never_clears(providers):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        f"{providers}int q(int a,int b){{return choose(target)(a,b);}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_external_mutable_callback_passed_to_library_never_clears():
    code = (
        "#include <stdlib.h>\n"
        "typedef int(*cmp_fp)(const void*,const void*);"
        "static int safe(const void*a,const void*b){(void)a;(void)b;return 0;}"
        "static int bad(const void*a,const void*b){"
        "return *(const int*)a/ *(const int*)b;}"
        "cmp_fp compare=safe;"
        "int q(int x){int values[2]={x,0};"
        "qsort(values,2,sizeof values[0],compare);return values[0];}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_external_mutable_callback_forwarded_to_library_never_clears():
    code = (
        "#include <stdlib.h>\n"
        "typedef int(*cmp_fp)(const void*,const void*);"
        "static int safe(const void*a,const void*b){(void)a;(void)b;return 0;}"
        "static int bad(const void*a,const void*b){"
        "return *(const int*)a/ *(const int*)b;}"
        "cmp_fp compare=safe;"
        "static int first(cmp_fp callback,int x){int values[2]={x,0};"
        "qsort(values,2,sizeof values[0],callback);return values[0];}"
        "int q(int x){return first(compare,x);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "installers",
    [
        "static void install(fp value){slot=value;}",
        (
            "static void store(fp value){slot=value;}"
            "static void install(fp value){store(value);}"
        ),
    ],
)
def test_external_mutable_callback_stored_by_helper_never_clears(installers):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;static fp slot;"
        f"{installers}int q(int a,int b){{"
        "install(target);return slot(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_external_mutable_callback_stored_through_output_param_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        "static void install(fp *out,fp value){*out=value;}"
        "int q(int a,int b){fp slot;install(&slot,target);"
        "return slot(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_external_mutable_callback_in_returned_aggregate_never_clears():
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        "static struct V choose(fp value){return (struct V){value};}"
        "int q(int a,int b){return choose(target).call(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "dispatch",
    [
        "((struct V){target}).call(a,b)",
        "((fp[]){target})[0](a,b)",
    ],
)
def test_external_mutable_callback_in_compound_literal_never_clears(dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "dispatch",
    [
        "((fp)target)(a,b)",
        "(*(&target))(a,b)",
        "((vector).call)(a,b)",
        "((pointer->call))(a,b)",
    ],
)
def test_external_mutable_callback_in_balanced_designator_never_clears(
        dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;struct V vector={safe};struct V *pointer=&vector;"
        f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "helper,dispatch",
    [
        (
            "static int apply(fp value,int a,int b){"
            "return ((fp)value)(a,b);}",
            "apply(target,a,b)",
        ),
        (
            "static fp choose(fp value){return value;}",
            "(*choose(target))(a,b)",
        ),
        (
            "static fp choose(fp value){return value;}",
            "(choose(target))(a,b)",
        ),
        (
            "static fp choose(fp value){return value;}",
            "(a ? choose(target) : safe)(a,b)",
        ),
    ],
)
def test_external_mutable_callback_through_balanced_provider_never_clears(
        helper, dispatch):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;" + helper
        + f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "forwarder,call",
    [
        ("", "apply(a,b,target)"),
        (
            "static int forward(fp value,int a,int b){"
            "return apply(a,b,value);}",
            "forward(target,a,b)",
        ),
    ],
)
def test_external_mutable_callback_through_variadic_tail_never_clears(
        forwarder, call):
    code = (
        "#include <stdarg.h>\n"
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;"
        "static int apply(int a,int b,...){va_list ap;va_start(ap,b);"
        "fp value=va_arg(ap,fp);va_end(ap);return value(a,b);}"
        + forwarder
        + f"int q(int a,int b){{return {call};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_variadic_scalar_comparison_does_not_create_callback_dependency():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp target=safe;static int sink(int n,...){return n;}"
        "int q(int x){return sink(x,target==safe);}"
    )
    assert _priorities(code).unresolved == ()


@pytest.mark.parametrize(
    "declaration,guard,dispatch",
    [
        ("fp target=0;", "target", "target(a,b)"),
        ("fp target;", "target", "target(a,b)"),
        (
            "int (*target)(int,int)=0;",
            "target",
            "target(a,b)",
        ),
        (
            "int (*target)(int,int);",
            "target",
            "target(a,b)",
        ),
        ("fp target[1]={0};", "target[0]", "target[0](a,b)"),
        ("fp target[1];", "target[0]", "target[0](a,b)"),
        (
            "struct V target={0};",
            "target.call",
            "target.call(a,b)",
        ),
        (
            "struct V target;",
            "target.call",
            "target.call(a,b)",
        ),
        (
            "struct V *target=0;",
            "target && target->call",
            "target->call(a,b)",
        ),
        (
            "struct V *target;",
            "target && target->call",
            "target->call(a,b)",
        ),
    ],
)
def test_null_or_tentative_external_dispatch_binding_never_clears(
        declaration, guard, dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int bad(int a,int b){return a/b;}"
        f"{declaration}int q(int a,int b){{"
        f"if({guard})return {dispatch};return 0;}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "declaration,guard,dispatch",
    [
        ("static fp target=0;", "target", "target(a,b)"),
        ("fp const target=0;", "target", "target(a,b)"),
        (
            "static struct V target={0};",
            "target.call",
            "target.call(a,b)",
        ),
        (
            "struct V * const target=0;",
            "target && target->call",
            "target->call(a,b)",
        ),
    ],
)
def test_stable_null_dispatch_binding_remains_clear(
        declaration, guard, dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        f"{declaration}int q(int a,int b){{"
        f"if({guard})return {dispatch};return a+b;}}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_tentative_internal_binding_mutated_to_unsafe_target_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int bad(int a,int b){return a/b;}"
        "static fp target;static void install(fp value){target=value;}"
        "int q(int a,int b){install(bad);return target(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_unused_explicit_function_pointer_declaration_remains_clear():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp target=safe;int q(int a,int b){"
        "int (*local)(int,int)=target;(void)local;return a+b;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "declaration,dispatch",
    [
        (
            "fp * const target=&(fp){safe};",
            "(*target)(a,b)",
        ),
        (
            "struct V * const target=&(struct V){safe};",
            "target->call(a,b)",
        ),
    ],
)
def test_const_pointer_to_mutable_callback_storage_never_clears(
        declaration, dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        f"{declaration}int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_const_pointer_to_const_callback_storage_remains_clear():
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        "const struct V * const target=&(const struct V){safe};"
        "int q(int a,int b){return target->call(a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "types,declaration,dispatch",
    [
        (
            "",
            "fp const * const target=&(fp){safe};",
            "(*target)(a,b)",
        ),
        (
            "struct V{fp call;};",
            "const struct V * const target=&(struct V){safe};",
            "target->call(a,b)",
        ),
        (
            "struct V{fp call;};struct H{const struct V *p;};",
            "const struct H target={&(struct V){safe}};",
            "target.p->call(a,b)",
        ),
    ],
)
def test_const_view_of_mutable_callback_storage_never_clears(
        types, declaration, dispatch):
    code = (
        "typedef int(*fp)(int,int);" + types
        + "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        + declaration + f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "types,declaration,dispatch",
    [
        (
            "",
            "fp const * const target=&(fp const){safe};",
            "(*target)(a,b)",
        ),
        (
            "struct V{fp call;};",
            "const struct V * const target=&(const struct V){safe};",
            "target->call(a,b)",
        ),
        (
            "struct V{fp call;};struct H{const struct V *p;};",
            "const struct H target={&(const struct V){safe}};",
            "target.p->call(a,b)",
        ),
    ],
)
def test_const_view_of_const_callback_storage_remains_clear(
        types, declaration, dispatch):
    code = (
        "typedef int(*fp)(int,int);" + types
        + "static int safe(int a,int b){return a+b;}"
        + declaration + f"int q(int a,int b){{return {dispatch};}}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "types,aliases,declaration,dispatch",
    [
        (
            "",
            "typedef fp *pfp;",
            "pfp const target=&(fp){safe};",
            "(*target)(a,b)",
        ),
        (
            "struct V{fp call;};",
            "typedef struct V *vp;",
            "vp const target=&(struct V){safe};",
            "target->call(a,b)",
        ),
    ],
)
def test_pointer_typedef_to_mutable_callback_storage_never_clears(
        types, aliases, declaration, dispatch):
    code = (
        "typedef int(*fp)(int,int);" + types + aliases
        + "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        + declaration + f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_qualified_const_function_pointer_typedef_remains_clear():
    code = (
        "typedef int(*fp)(int,int);typedef fp const cfp;"
        "static int safe(int a,int b){return a+b;}"
        "cfp target=safe;int q(int a,int b){return target(a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "types,declaration,dispatch",
    [
        (
            "struct H{struct{fp *slot;}inner;};",
            "const struct H target={{&(fp){safe}}};",
            "(*target.inner.slot)(a,b)",
        ),
        (
            "typedef struct{fp *slot;}H;",
            "const H target={&(fp){safe}};",
            "(*target.slot)(a,b)",
        ),
    ],
)
def test_nested_mutable_callback_storage_never_clears(
        types, declaration, dispatch):
    code = (
        "typedef int(*fp)(int,int);" + types
        + "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        + declaration + f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "mutation",
    [
        "((target))=bad;",
        "_Generic((int*)0,int*:target)=bad;",
    ],
)
def test_parenthesized_internal_binding_mutation_never_clears(mutation):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "static fp target=safe;"
        f"static void change(void){{{mutation}}}"
        "int q(int a,int b){change();return target(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_parenthesized_internal_aggregate_mutation_never_clears():
    code = (
        "typedef int(*fp)(int,int);struct I{fp call;};"
        "struct O{struct I inner;};"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "static struct O target={{safe}};"
        "static void change(void){((target).inner).call=bad;}"
        "int q(int a,int b){change();return target.inner.call(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_parenthesized_internal_binding_address_escape_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "static fp target=safe;static void change(fp *out){*out=bad;}"
        "int q(int a,int b){change(&((target)));return target(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_generic_internal_binding_address_escape_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "static fp target=safe;static void change(fp *out){*out=bad;}"
        "int q(int a,int b){"
        "change(&_Generic((int*)0,int*:target));return target(a,b);}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_generic_callback_value_passed_externally_never_clears():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "fp target=safe;extern void consume(fp);"
        "int q(int x){consume(_Generic((int*)0,int*:target,default:safe));"
        "return x;}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_scalar_aggregate_member_passed_externally_is_not_a_callback():
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;int n;};"
        "static int safe(int a,int b){return a+b;}"
        "struct V vector={safe,1};extern void log_i(int);"
        "int q(int x){log_i(vector.n);return x;}"
    )
    assert _priorities(code).unresolved == ()


def test_anonymous_aggregate_callback_passed_externally_never_clears():
    code = (
        "typedef int(*fp)(int,int);typedef struct{fp call;}H;"
        "static int safe(int a,int b){return a+b;}"
        "H holder={safe};extern void consume(fp);"
        "int q(int x){consume(holder.call);return x;}"
    )
    priorities = _priorities(code)
    assert any(
        "external mutable function-pointer binding holder" in gap
        for gap in priorities.unresolved
    ), priorities.unresolved


def test_anonymous_aggregate_scalar_member_is_not_a_callback():
    code = (
        "typedef int(*fp)(int,int);typedef struct{fp call;int n;}H;"
        "static int safe(int a,int b){return a+b;}"
        "H holder={safe,1};extern void log_i(int);"
        "int q(int x){log_i(holder.n);return x;}"
    )
    assert _priorities(code).unresolved == ()


@pytest.mark.parametrize(
    "types",
    [
        "struct I{fp call;int n;};struct H{struct I inner;};",
        "struct H{struct{fp call;int n;}inner;};",
    ],
)
def test_nested_aggregate_callback_passed_externally_never_clears(types):
    code = (
        "typedef int(*fp)(int,int);" + types
        + "static int safe(int a,int b){return a+b;}"
        "struct H holder={{safe,1}};extern void consume(fp);"
        "int q(int x){consume(holder.inner.call);return x;}"
    )
    priorities = _priorities(code)
    assert any(
        "external mutable function-pointer binding holder" in gap
        for gap in priorities.unresolved
    ), priorities.unresolved


@pytest.mark.parametrize(
    "types",
    [
        "struct I{fp call;int n;};struct H{struct I inner;};",
        "struct H{struct{fp call;int n;}inner;};",
    ],
)
def test_nested_aggregate_scalar_member_is_not_a_callback(types):
    code = (
        "typedef int(*fp)(int,int);" + types
        + "static int safe(int a,int b){return a+b;}"
        "struct H holder={{safe,1}};extern void log_i(int);"
        "int q(int x){log_i(holder.inner.n);return x;}"
    )
    assert _priorities(code).unresolved == ()


@pytest.mark.parametrize(
    "field_type,initializer,dispatch",
    [
        ("fp *p;", "&(fp){safe}", "holder.p[0](a,b)"),
        (
            "struct V *p;",
            "&(struct V){safe}",
            "holder.p[0].call(a,b)",
        ),
    ],
)
def test_indexed_pointer_member_callback_storage_never_clears(
        field_type, initializer, dispatch):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        f"typedef struct{{{field_type}}}H;"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        f"const H holder={{{initializer}}};"
        f"int q(int a,int b){{return {dispatch};}}"
    )
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


def test_indexed_const_pointer_member_to_const_storage_remains_clear():
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "typedef struct{const struct V *p;}H;"
        "static int safe(int a,int b){return a+b;}"
        "const H holder={&(const struct V){safe}};"
        "int q(int a,int b){return holder.p[0].call(a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_external_mutable_binding_comparison_without_dispatch_remains_clear():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp target=safe;"
        "unsigned q(unsigned a,unsigned b){return target==safe?a:b;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_callback_argument_used_only_for_comparison_remains_clear():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp target=safe;"
        "static unsigned inspect(fp f,unsigned a,unsigned b){"
        "return f==safe?a:b;}"
        "unsigned q(unsigned a,unsigned b){return inspect(target,a,b);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_external_call_receiving_only_callback_comparison_remains_clear():
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "fp target=safe;extern void log_i(int);"
        "int q(int x){log_i(target==safe);return x;}"
    )
    assert _priorities(code).unresolved == ()


@pytest.mark.parametrize(
    "declaration,call",
    [
        ("fp const target=safe;", "target(a,b)"),
        ("fp const table[1]={safe};", "table[0](a,b)"),
        ("const struct V vector={safe};", "vector.call(a,b)"),
        (
            "static const struct V stable={safe};"
            "const struct V * const vector=&stable;",
            "vector->call(a,b)",
        ),
    ],
)
def test_const_file_scope_dispatch_binding_remains_clear(declaration, call):
    code = (
        "typedef int(*fp)(int,int);struct V{fp call;};"
        "static int safe(int a,int b){return a+b;}"
        f"{declaration}int q(int a,int b){{return {call};}}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "suffix",
    [
        "void change(void){target=bad;}",
        "extern void change(fp*);void expose(void){change(&target);}",
    ],
)
def test_static_mutable_file_scope_dispatch_must_not_change_or_escape(suffix):
    code = (
        "typedef int(*fp)(int,int);"
        "static int safe(int a,int b){return a+b;}"
        "static int bad(int a,int b){return a/b;}"
        "static fp target=safe;"
        f"{suffix}int q(int a,int b){{return target(a,b);}}"
    )
    priorities = _priorities(code)
    assert any(
        "may change or escape" in gap for gap in priorities.unresolved
    ), priorities.unresolved
    findings = _audit(code)
    assert any(
        finding.get("boundary_key") == INFRA_KEY for finding in findings
    ), findings


@pytest.mark.parametrize(
    "code",
    [
        (
            "typedef int(*fp)(int);static int bad(int x){return (x-1)*(x-1);}"
            "int q(int x){fp a=bad;fp p=a;return p(x);}"
        ),
        (
            "typedef long(*fp)(long,long);"
            "static long bad(long a,long b){return a/b;}"
            "long q(long a,long b){fp p=bad;fp *pp=&p;return (*pp)(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a+b;}"
            "static long bad(long a,long b){return a/b;}"
            "long q(long a,long b){fp h=bad;return h(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);"
            "static long h(long a,long b){return a+b;}"
            "static long bad(long a,long b){return a/b;}"
            "long q(long a,long b){fp h=bad;return (h)(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);struct V{fp fn;};"
            "static long bad(long a,long b){return a/b;}"
            "long q(long a,long b){struct V x={bad};struct V y=x;"
            "return y.fn(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);"
            "static long safe(long a,long b){return a+b;}"
            "static long bad(long a,long b){return a/b;}"
            "static fp tab[2]={safe,bad};"
            "long q(int f,long a,long b){fp p=tab[f&1];return p(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);"
            "static long bad(long a,long b){return a/b;}"
            "static fp choose(void){fp p=bad;return p;}"
            "long q(long a,long b){return choose()(a,b);}"
        ),
        (
            "typedef long(*fp)(long,long);struct I{fp fn;};struct O{struct I i;};"
            "static long bad(long a,long b){return a/b;}"
            "static struct O o={{{bad}}};"
            "long q(long a,long b){return o.i.fn(a,b);}"
        ),
        (
            "typedef int(*fp)(int);static int safe(int x){return x;}"
            "static int bad(int x){return (x-1)*(x-1);}"
            "static fp tab[1][2]={{safe,bad}};"
            "int q(int f,int x){return tab[0][f&1](x);}"
        ),
        (
            "typedef long(*fp)(long,long);struct V{fp fn;};"
            "static long bad(long a,long b){return a/b;}"
            "static struct V v={bad};"
            "long q(long a,long b){return (v.fn)(a,b);}"
        ),
        (
            "#define APPLY(f,x) f(x)\n"
            "static int bad(int x){return (x-1)*(x-1);}"
            "int q(int x){return APPLY(bad,x);}"
        ),
        (
            "#define TARGET bad\n"
            "typedef int(*fp)(int);static int bad(int x){return (x-1)*(x-1);}"
            "int q(int x){fp p=TARGET;return p(x);}"
        ),
        (
            "typedef int(*fp)(int);static int safe(int x){return x;}"
            "static int bad(int x){return (x-1)*(x-1);}"
            "int q(int f,int x){fp p=f==2?bad:safe;return p(x);}"
        ),
        (
            "typedef int(*fp)(int);static int safe(int x){return x;}"
            "static int bad(int x){return (x-1)*(x-1);}"
            "static fp tab[3]={safe,safe,bad};"
            "int q(int f,int x){return tab[f%3](x);}"
        ),
    ],
)
def test_transitive_and_path_sensitive_indirect_dispatch_never_clears(code):
    key = ("long", "div") if "long q" in code else ("int", "mul")
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    "code",
    [
        (
            "typedef int(*fp)(int,int);"
            "static int h(int a,int b){return b==0?0:a/b;}"
            "int q(int x){fp p=(h);return p(x,2);}"
        ),
        (
            "static int h(int a,int b){return b==0?0:a/b;}"
            "static int k(int a,int b){return a+b;}"
            "int q(int f,int x){return (f?h:k)(x,2);}"
        ),
        (
            "static int h(int a,int b){return b==0?0:a/b;}"
            "int q(int x){return ((*&h))(x,2);}"
        ),
        (
            "typedef int(*fp)(int,int);"
            "static int bad(int a,int b){return a/b;}"
            "static int safe(int a,int b){return a+b;}"
            "struct X{fp p;};static struct X x={.p=bad};"
            "int q(int a,int b){fp p=safe;return p(a,b);}"
        ),
    ],
)
def test_safe_indirect_wrappers_and_shadowed_designators_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_recursive_argument_preimage_never_false_clears():
    code = (
        "static int h(int x){return (x-1)*(x-1);}"
        "int q(int n,int x){if(n<=0)return h(x);return q(n-1,x-1);}"
    )
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize("callee", ["(h)", "(*h)", "(&h)"])
def test_safe_singleton_composite_calls_remain_clear(callee):
    code = (
        "#include <limits.h>\n"
        "static int h(int a,int b){if(b==0)return 0;"
        "if(a==INT_MIN&&b==-1)return INT_MAX;return a/b;}"
        f"int q(int a,int b){{return {callee}(a,b);}}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize("callee", ["(h)", "(*h)", "(&h)"])
def test_unsafe_singleton_composite_calls_never_clear(callee):
    code = (
        "static int h(int a,int b){return a/b;}"
        f"int q(int a,int b){{return {callee}(a,b);}}"
    )
    _assert_finding_or_gap(code, ("int", "div"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){x-=1;x*=x;return x;}",
        "int q(int x){int y=x-1;y*=y;return y;}",
        "int q(int x,int y){x-=1;y-=1;x*=y;return x;}",
    ],
)
def test_compound_assignment_amplification_never_false_clears(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){--x;return x*x;}",
        "int q(int x){x--;return x*x;}",
        "int q(int x){x-=1;return x*x;}",
        "int q(int x){x=x-1;return x*x;}",
        "int q(int x,int flag){if(flag)x-=1;return x*x;}",
    ],
)
def test_prior_parameter_mutations_never_false_clear(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    ("code", "key"),
    [
        ("int q(int x,int g){return g==2?-x:x;}", ("int", "neg")),
        ("long q(long x,int g){return g==2?-x:x;}", ("long", "neg")),
        ("int q(int x,int g){return g==2?x*x:x;}", ("int", "mul")),
        (
            "int q(int x,int g){if(g==2)return x*x;return x;}",
            ("int", "mul"),
        ),
    ],
)
def test_control_predicate_witnesses_never_false_clear(code, key):
    _assert_finding_or_gap(code, key)


def test_unselected_generic_association_is_not_relevant():
    code = "int q(int a,int b){return _Generic((double)a,int:a/b,default:7);}"
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int a,int b){return _Generic(1,int:a/b,default:7);}",
        "int q(int a,int b){return _Generic(1.0,double:a/b,default:7);}",
        (
            "struct S{int x;};int q(int a,int b){struct S s={0};"
            "return _Generic(s,struct S:a/b,default:7);}"
        ),
        (
            "int q(int a,int b,int x){return "
            "_Generic(x+0U,int:7,unsigned int:a/b);}"
        ),
        (
            "int q(int a,int b,long x){return "
            "_Generic(x<1,int:a/b,long:7);}"
        ),
        (
            "int q(int a,int b,unsigned x){return "
            "_Generic(!x,int:a/b,unsigned int:7);}"
        ),
        (
            "int q(int a,int b,int x){return "
            "_Generic((int)x+0U,int:7,unsigned int:a/b);}"
        ),
        "int q(int a,int b){return _Generic(0xFFFFFFFF,unsigned int:a/b,default:7);}",
        "int q(int a,int b){return _Generic(2147483648,long:a/b,default:7);}",
        (
            "int q(int a,int b,signed char x){return "
            "_Generic(x,signed char:a/b,char:7,default:7);}"
        ),
        (
            "int q(int a,int b,long long x){return "
            "_Generic(x,long long:a/b,long:7,default:7);}"
        ),
        (
            "int q(int a,int b,_Bool x){return "
            "_Generic(x,_Bool:a/b,int:7,default:7);}"
        ),
    ],
)
def test_selected_or_unresolved_generic_association_never_false_clears(code):
    _assert_finding_or_gap(code, ("int", "div"))


def test_outer_sizeof_dominates_selected_generic_expression():
    code = (
        "int q(int a,int b){return "
        "sizeof(_Generic((a),int:a/b,default:7))>0;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){return sizeof(int[(x-1)*(x-1)])>0;}",
        "typedef int I;int q(int x){return sizeof(I[(x-1)*(x-1)])>0;}",
        "int q(int x){return sizeof(_Atomic(int)[(x-1)*(x-1)])>0;}",
        (
            "struct S{int z;};"
            "int q(int x){return sizeof(struct S[(x-1)*(x-1)])>0;}"
        ),
        (
            "struct S{int z;};typedef struct S T;"
            "int q(int x){return sizeof(T[(x-1)*(x-1)])>0;}"
        ),
        "int q(int x){return sizeof(*(int (*)[(x-1)*(x-1)])0)>0;}",
    ],
)
def test_evaluated_vla_bounds_get_exact_affine_witnesses(code):
    priorities = _priorities(code)
    assert ((46342,), ("int", "mul")) in priorities.legacy_inputs
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x,int a[(x-1)*(x-1)]){return a!=0;}",
        "int q(int x,int(*a)[(x-1)*(x-1)]){return a!=0;}",
    ],
)
def test_evaluated_parameter_vla_bounds_never_false_clear(code):
    _assert_finding_or_gap(code, ("int", "mul"))


def test_signed_scalar_typedef_gets_exact_affine_witness():
    code = "typedef int I;int q(I x){return (x-1)*(x-1);}"
    priorities = _priorities(code)
    assert ((46342,), ("int", "mul")) in priorities.legacy_inputs
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        "typedef unsigned I;unsigned q(I x){return (x-1)*(x-1);}",
        "typedef double F;double q(F x){return (x-1)*(x-1);}",
    ],
)
def test_unsigned_and_float_scalar_typedef_twins_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_fixed_width_signed_affine_square_never_false_clears():
    code = "#include <stdint.h>\nint q(int32_t x){return (x-1)*(x-1);}"
    _assert_finding_or_gap(code, ("int", "mul"))


def test_fixed_width_unsigned_affine_square_remains_clear():
    code = "#include <stdint.h>\nuint32_t q(uint32_t x){return (x-1)*(x-1);}"
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_mixed_signed_unsigned_multiplication_never_false_clears():
    code = "long q(long x,unsigned y){return x*y;}"
    _assert_finding_or_gap(code, ("long", "mul"))


def test_mixed_long_unsigned_long_multiplication_is_unsigned_and_safe():
    code = "unsigned long q(long x,unsigned long y){return x*y;}"
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x,double f){return (f?x:x)*(f?x:x);}",
        "int q(int x,double f){return ((void)f,x)*((void)f,x);}",
        (
            "static int id(double f,int x){(void)f;return x;}"
            "int q(int x,double f){return id(f,x)*id(f,x);}"
        ),
    ],
)
def test_operator_result_types_do_not_hide_signed_products(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(const unsigned*p){return (int)((*p)*(*p));}",
        "int q(const unsigned a[1]){return (int)(a[0]*a[0]);}",
        (
            "struct S{unsigned x;};"
            "int q(const struct S*p){return (int)(p->x*p->x);}"
        ),
        "double q(const double*p){return (*p)*(*p);}",
        "double q(const double a[1]){return a[0]*a[0];}",
        (
            "struct S{double x;};"
            "double q(const struct S*p){return p->x*p->x;}"
        ),
        "int q(const short*p){return (*p)*(*p);}",
        "int q(const signed char*p){return (*p)*(*p);}",
        "unsigned q(unsigned x){unsigned a[1]={x};return a[0]*a[0];}",
        "double q(double x){double a[1]={x};return a[0]*a[0];}",
        "unsigned q(const unsigned **p){return (**p)*(**p);}",
    ],
)
def test_unsigned_and_float_lvalue_products_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    ("code", "key"),
    [
        ("int q(const int*p){return (*p)*(*p);}", ("int", "mul")),
        ("long q(const long*p){return (*p)*(*p);}", ("long", "mul")),
        (
            "int q(int x){int y=x-1,*p=&y;return (*p)*(*p);}",
            ("int", "mul"),
        ),
        ("int q(int(*p)[1]){return (*p)[0]*(*p)[0];}", ("int", "mul")),
        (
            "struct S{int x;};int q(const struct S*p){return (*p).x*(*p).x;}",
            ("int", "mul"),
        ),
        (
            "struct I{int x;};struct O{struct I i;};"
            "int q(const struct O*p){return p->i.x*p->i.x;}",
            ("int", "mul"),
        ),
        ("int q(const int a[1][1]){return a[0][0]*a[0][0];}", ("int", "mul")),
    ],
)
def test_signed_lvalue_products_remain_a_finding_or_gap(code, key):
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    "code",
    [
        "int q(short x){return (x-1)*(x-1);}",
        "long q(int x){return -(long)x;}",
        "long q(int x){return (long)x*(long)x;}",
        "long q(long x){return (x<0)*(x<0);}",
        "int q(int x){return (!x)*(!x);}",
        "double q(int x){return (x+1.0)*(x+1.0);}",
    ],
)
def test_promotion_and_range_proven_safe_arithmetic_remains_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    ("code", "key"),
    [
        (
            "long q(unsigned long x){return -(long)x;}",
            ("long", "neg"),
        ),
        (
            "long q(unsigned x){long y=(long)x;return y*y;}",
            ("long", "mul"),
        ),
    ],
)
def test_range_unsafe_unsigned_cast_controls_never_clear(code, key):
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int h(int a,int b){return a/b;}"
            "static int k(int a,int b){return a+b;}"
            "int q(int f,int x){int(*p)(int,int)=f?h:k;return p(x,2);}"
        ),
        (
            "static int h(int a,int b){return a/b;}"
            "int q(int x){if(x<=0)return 0;return h(x,2)+q(x-1);}"
        ),
    ],
)
def test_context_safe_calls_do_not_create_relevance_gaps(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_guarded_recursive_product_remains_clear():
    code = (
        "int q(int n,int x){"
        "if(n!=1)return 0;"
        "if(x>46340||x<-46340)return q(0,0);"
        "int y=x*x;(void)q(0,0);return y;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return q(0,0);struct S s={x};"
            "int y=s.v*s.v;(void)q(0,0);return y;}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return q(0,0);int a[1]={x};"
            "int y=a[0]*a[0];(void)q(0,0);return y;}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return q(0,0);"
            "int y=(n?x:x)*(n?x:x);(void)q(0,0);return y;}"
        ),
        "unsigned q(unsigned x){(void)x;{unsigned x=2;return x*x;}}",
    ],
)
def test_proven_safe_projection_identity_and_shadow_products_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int x){struct S s={x};x=0;"
            "if(x>46340||x<-46340)return 0;return s.v*s.v;}"
        ),
        (
            "int q(int x){int a[1]={x};int*p=&x;*p=0;"
            "if(x>46340||x<-46340)return 0;return a[0]*a[0];}"
        ),
    ],
)
def test_projection_guard_does_not_follow_reassigned_or_escaped_input(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "struct S s={x},*p=&s;p->v=46341;return s.v*s.v;}"
        ),
        (
            "struct S{int v;};static void set(struct S*p){p->v=46341;}"
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "struct S s={x},*p=&s;set(p);return s.v*s.v;}"
        ),
        (
            "struct S{int v;};static struct S*gp;"
            "static void set(void){gp->v=46341;}"
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "struct S s={x},*p=(gp=&s);(void)p;set();return s.v*s.v;}"
        ),
        (
            "struct S{int v;};int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "struct S s={x},*p=&s,**pp=&p;"
            "(*pp)->v=46341;return s.v*s.v;}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "int a[1]={x},*p=a;*p=46341;return a[0]*a[0];}"
        ),
        (
            "static void set(int*p){*p=46341;}"
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "int a[1]={x},*p=a;set(p);return a[0]*a[0];}"
        ),
        (
            "static int*gp;static void set(void){*gp=46341;}"
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "int a[1]={x},*p=(gp=a);(void)p;set();return a[0]*a[0];}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340)return 0;"
            "int a[1]={x},*p=a,**pp=&p;"
            "**pp=46341;return a[0]*a[0];}"
        ),
    ],
)
def test_projection_proof_rejects_same_declaration_aliases(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int x){"
            "if(x>46340||x<-46340)return 0;struct S s={x};"
            "return (s.v=46341,s.v*s.v);}"
        ),
        (
            "struct S{int v;};int q(int x){"
            "if(x>46340||x<-46340)return 0;struct S s={x};"
            "return (*(&s.v)=46341,s.v*s.v);}"
        ),
        (
            "static void set(int*p){*p=46341;}struct S{int v;};"
            "int q(int x){if(x>46340||x<-46340)return 0;"
            "struct S s={x};return (set(&s.v),s.v*s.v);}"
        ),
        (
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "return (a[0]=46341,a[0]*a[0]);}"
        ),
        (
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "return (*a=46341,a[0]*a[0]);}"
        ),
        (
            "static void set(int*p){*p=46341;}"
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "return (set(a),a[0]*a[0]);}"
        ),
        (
            "struct S{int v;};int q(int x){"
            "if(x>46340||x<-46340)return 0;struct S s={x};"
            "return (s.v=46341)?s.v*s.v:0;}"
        ),
        (
            "struct S{int v;};int q(int x){"
            "if(x>46340||x<-46340)return 0;struct S s={x};"
            "return ((s.v=46341),1)&&s.v*s.v;}"
        ),
        (
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "if((a[0]=46341))return a[0]*a[0];return 0;}"
        ),
        (
            "static int set(int*p){*p=46341;return 1;}"
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "if(set(a))return a[0]*a[0];return 0;}"
        ),
    ],
)
def test_projection_proof_rejects_same_statement_mutation_or_escape(code):
    assert _audit(code), "mutated projection was reported clear"


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int x){"
            "if(x>46340||x<-46340)return 0;struct S s={x};"
            "return (0,s.v*s.v);}"
        ),
        (
            "int q(int x){if(x>46340||x<-46340)return 0;int a[1]={x};"
            "return ((void)x,a[0]*a[0]);}"
        ),
    ],
)
def test_projection_proof_allows_benign_same_statement_prefix(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int flag,int x){if(flag){"
            "if(x>46340||x<-46340)return 0;}return x*x;}"
        ),
        (
            "int q(int flag,unsigned x){if(flag)return 0;"
            "typedef int I;return (I)x*(I)x;}"
        ),
        (
            "int q(int flag,unsigned x){if(flag)return 0;"
            "return (int)(unsigned)x*(int)(unsigned)x;}"
        ),
        "int q(int x,int g){g++;return g==2?(x-1)*(x-1):0;}",
        (
            "int q(int x,int g){if(g==0)return 0;if(g==1)return 0;"
            "return (x-1)*(x-1);}"
        ),
        (
            "int q(int x,int g){return (g==0||g==1)?0:"
            "(x-1)*(x-1);}"
        ),
        (
            "int q(int x,int g){switch(g){case 2:return (x-1)*(x-1);"
            "default:return 0;}}"
        ),
        (
            "int q(int flag,unsigned x){(void)x;if(flag)return 0;"
            "for(int x=46341;x;x=0)return x*x;return 0;}"
        ),
    ],
)
def test_adversarial_control_and_scope_products_never_clear(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};int q(int flag,int x){if(flag)return 0;"
            "return (struct S){x}.v*(struct S){x}.v;}"
        ),
        (
            "int q(int flag,unsigned x){if(flag)return 0;"
            "return (unsigned short){x}*(unsigned short){x};}"
        ),
        (
            "int q(int flag,int x){if(flag)return 0;"
            "return (int[1][1][1]){{{x}}}[0][0][0]*"
            "(int[1][1][1]){{{x}}}[0][0][0];}"
        ),
        (
            "static int f(unsigned x){return (int)x;}"
            "int q(int flag,unsigned x){if(flag)return 0;"
            "return (f)(x)*(f)(x);}"
        ),
        (
            "typedef int(*F)(unsigned);static int f(unsigned x){return (int)x;}"
            "int q(int flag,unsigned x){if(flag)return 0;"
            "F p=f;return p(x)*p(x);}"
        ),
        (
            "static int g;static void set(int x){g=x;}"
            "int q(int flag,int x){if(flag)return 0;set(x);return g*g;}"
        ),
        (
            "static int g;int q(int flag,int x){if(flag)return 0;"
            "int y=x;g=y;return g*g;}"
        ),
        (
            "static int g=46341;int q(int flag,int x){(void)x;"
            "if(flag)return 0;{unsigned g=0;(void)g;}return (g+0)*(g+0);}"
        ),
    ],
)
def test_compound_call_and_global_products_never_clear(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340||x<-46340){return q(0,0);}"
            "int y=x*x;(void)q(0,0);return y;}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(x>46340)return q(0,0);if(x<-46340)return q(0,0);"
            "int y=x*x;(void)q(0,0);return y;}"
        ),
        (
            "int q(int n,int x){if(n!=1)return 0;"
            "if(!(x<=46340&&x>=-46340))return q(0,0);"
            "int y=(int)x*(int)x;(void)q(0,0);return y;}"
        ),
        "unsigned q(unsigned n){for(unsigned x=n;x;x=0)return x*x;return 0;}",
        (
            "static unsigned g;unsigned q(int flag,unsigned x){"
            "if(flag)return 0;g=x;return g*g;}"
        ),
        (
            "int q(int flag,unsigned x){if(flag)return 0;"
            "return (unsigned char){x}*(unsigned char){x};}"
        ),
    ],
)
def test_bounded_control_and_unsigned_products_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_unevaluated_projection_capacity_fails_fast_and_visible():
    body = "".join(
        f"(void)sizeof((x-{index})*(x-{index}));" for index in range(257)
    )
    code = f"int q(int x){{{body}return x;}}"
    findings = _audit(code)
    assert findings
    assert findings[0]["boundary_key"] == INFRA_KEY
    assert "projection capacity" in findings[0]["ub_kind"]


@pytest.mark.parametrize(
    "code",
    [
        (
            "static int bad(int x){return (x-1)*(x-1);}"
            "int q(int x){if(x<=0)return 0;"
            "(void)sizeof(bad(x));return q(x-1);}"
        ),
        (
            "int q(int x){if(x<=0)return 0;"
            "(void)_Generic((x*x),int:0);return q(x-1);}"
        ),
        (
            "int q(int integer){if(integer<=0)return 0;"
            "(void)sizeof(integer*integer);return q(integer-1);}"
        ),
    ],
)
def test_unevaluated_recursive_surfaces_do_not_create_gaps(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){return x*(x-x);}",
        "int q(int x){return (x-x)*(x-x);}",
    ],
)
def test_algebraically_zero_products_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int x){int acc=x;int j=0;while(j<2){"
            "acc+=j*2;++j;}return acc;}"
        ),
        "int q(int x){int *p=&x;return *p;}",
        "int q(int x){int *p=&x;return x+(int)sizeof *p;}",
        "int q(int x){int *p=(int *)&x;return *p;}",
    ],
)
def test_adjacent_declarations_and_pointer_syntax_are_not_products(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){int *p=&x;return (*p)*(*p);}",
        "int q(int x){int *p=&x;int y=x*x;return y+*p;}",
        "int q(int x){int *p=&x;return x*x+(int)sizeof *p;}",
        "int q(int x){int *p=(int *)&x;return (*p)*(*p);}",
    ],
)
def test_pointer_syntax_filter_preserves_real_products(code):
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){return x*0;}",
        "int q(int x){return 0*x;}",
        "int q(int x){return x*1;}",
        "int q(int x){return 1*x;}",
        (
            "int q(int x){enum { K=5 };"
            "if(x>10||x<-10)return 0;return x*K;}"
        ),
        "unsigned q(unsigned x){enum { K=5 };return x*K;}",
    ],
)
def test_neutral_factors_and_literal_block_enums_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){volatile int y=x*x;return y*0;}",
        "int q(int x){enum { K=5 };return x*K;}",
        "int q(int x){enum { K=46341 };return x*K;}",
        (
            "int q(int x){enum { K=5 };{enum { K=1 };(void)K;}"
            "return x*K;}"
        ),
        "int q(int x){enum { K=2147483648L };return x*K;}",
    ],
)
def test_neutral_and_enum_proofs_keep_unsafe_neighbors_visible(code):
    _assert_finding_or_gap(code, ("int", "mul"))


def test_neutral_factor_proof_retains_minus_one_boundary():
    _assert_exact_finding("int q(int x){return x*-1;}", ("int", "neg"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){return x*5;}",
        "int q(int x){return x*(-5);}",
        "#include <limits.h>\nint q(int x){return x*INT_MIN;}",
        "int q(int x){enum { K=5 };return x*K;}",
    ],
)
def test_exact_signed_constant_factors_fire(code):
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int x){(void)x;int j=0;while(j<2){"
            "j=1073741824;return j*2;}return 0;}"
        ),
        (
            "int q(int x){(void)x;int j=0;while(j<2){"
            "int *p=&j;*p=1073741824;return j*2;}return 0;}"
        ),
        (
            "int q(int x){(void)x;for(int j=0;j<2;++j){"
            "j=1073741824;return j*2;}return 0;}"
        ),
    ],
)
def test_canonical_loop_interval_rejects_mutation_or_escape(code):
    findings = _audit(code)
    assert findings, "unsafe loop-local product was reported clear"
    assert any(
        "signed integer overflow" in item.get("ub_kind", "")
        or item.get("boundary_key") == INFRA_KEY
        for item in findings
    ), findings


def test_representable_casted_loop_index_remains_clear():
    code = (
        "#include <stddef.h>\nint q(int x){int acc=x;"
        "for(size_t i=0;i<8;++i){acc+=(int)i*6;}return acc;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_unrepresentable_casted_loop_bounds_remain_visible():
    code = (
        "#include <stddef.h>\nint q(int x){(void)x;"
        "for(size_t i=0;i<2147483649L;++i){return (int)i*46341;}"
        "return 0;}"
    )
    assert _priorities(code).unresolved


def test_fixed_index_assignments_map_to_guarded_helper_input():
    code = (
        "static int h(int aux){int window[4];window[0]=1;window[1]=2;"
        "window[2]=aux;window[3]=4;return 2*window[2];}"
        "int q(int x){if(x>10||x<-10)return 0;return h(x);}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_fixed_index_assignment_preserves_exact_unsafe_witness():
    code = (
        "int q(int x){int window[4];window[0]=1;window[1]=2;"
        "window[2]=x;window[3]=4;return 2*window[2];}"
    )
    _assert_exact_finding(code, ("int", "mul"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int x){if(x>10||x<-10)return 0;"
            "int window[1];window[0]=x;return (window[0]+1)%4;}"
        ),
        (
            "struct S{int value;};"
            "int q(int x){if(x>10||x<-10)return 0;"
            "struct S s;s.value=x;return (s.value+1)%4;}"
        ),
    ],
    ids=["fixed-index", "fixed-member"],
)
def test_safe_fixed_projection_assignments_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){int a[1];if(x)a[0]=1;return (a[0]+1)%4;}",
        (
            "struct S{int value;};int q(int x){struct S s;"
            "if(x)s.value=1;return (s.value+1)%4;}"
        ),
    ],
    ids=["conditional-index", "conditional-member"],
)
def test_path_dependent_fixed_projection_assignments_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "body",
    [
        "window[x&3]=0;window[2]=x;",
        "window[2]=x;window[2]=1;",
        "window[2]=x;int *p=window;(void)p;",
    ],
)
def test_fixed_index_projection_rejects_ambiguous_writes_and_escape(body):
    code = f"int q(int x){{int window[4];{body}return 2*window[2];}}"
    _assert_finding_or_gap(code, ("int", "mul"))


@pytest.mark.parametrize(
    "body",
    [
        "s.value=x;s.value=x+1;",
        "s.value=x;int *p=&s.value;(void)p;",
    ],
)
def test_fixed_member_projection_rejects_mutation_and_escape(body):
    code = (
        "struct S{int value;};"
        f"int q(int x){{struct S s;{body}return (s.value+1)%4;}}"
    )
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    ("code", "key"),
    [
        ("int q(int x){return (x+1)%7;}", ("int", "add")),
        ("int q(int x){return (x-1)%7;}", ("int", "add")),
        ("int q(int a,int b){return (a+b)%7;}", ("int", "add")),
        ("int q(int a,int b){return (a-b)%7;}", ("int", "add")),
        ("long q(long x){return (x+1L)%7L;}", ("long", "add")),
        ("int q(int x){return (x+x)%7;}", ("int", "add")),
    ],
)
def test_pre_remainder_signed_additive_edges_have_exact_witnesses(code, key):
    _assert_exact_finding(code, key)


@pytest.mark.parametrize(
    "code",
    [
        (
            "long q(long x){"
            "if(x < -9223372036854775807L)return 0;"
            "return (x + -1U)%7L;}"
        ),
        (
            "long q(long x,unsigned u){"
            "if(x < -9223372032559808512L)return 0;"
            "return (x + ~u)%7L;}"
        ),
    ],
    ids=["unsigned-unary-minus", "unsigned-bitwise-not"],
)
def test_unsigned_unary_operands_have_runtime_additive_witnesses(code):
    findings = _assert_exact_finding(code, ("long", "add"))
    assert any(
        "signed integer overflow" in item.get("ub_kind", "")
        and "4294967295" in item.get("ub_kind", "")
        for item in findings
    ), findings


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){int y=x;return (y+1)%7;}",
        "int q(int x){int y=x+1;return y%7;}",
        (
            "static int h(int y){return (y+1)%7;}"
            "int q(int x){return h(x);}"
        ),
    ],
)
def test_pre_remainder_alias_and_helper_origins_preserve_exact_witness(code):
    _assert_exact_finding(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){return x+1;}",
        "int q(int a,int b){return a-b;}",
        "unsigned q(unsigned x){return (x+1U)%4U;}",
        "int q(int x){return ((unsigned)x+1U)%4U;}",
        "long q(int x){return ((long)x+1L)%4L;}",
        "int q(int x){return ((short)x+1)%4;}",
        "int q(int x){return (x-x)%4;}",
        "int q(int x){return ((x%4)+4)%4;}",
        (
            "int q(int x){if(x==2147483647)return 0;"
            "return (x+1)%4;}"
        ),
    ],
)
def test_safe_additive_controls_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "parameter_type",
    ["short", "unsigned short", "signed char", "unsigned char", "_Bool"],
)
def test_promoted_narrow_additive_inputs_are_interval_safe(parameter_type):
    code = f"int q({parameter_type} x){{return (x+1)%4;}}"
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_normalized_seed_loop_addition_remains_clear():
    code = (
        "int q(int seed){int seed_mod=seed%4;"
        "if(seed_mod<0)seed_mod+=4;int acc=0;"
        "for(int i=0;i<8;++i){"
        "int k=(seed_mod+i*5+6)%4;acc=(acc+k)%261;}"
        "return acc;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_bounded_multi_declarator_scalar_addition_remains_clear():
    code = (
        "int q(int x){int k=x%4,acc=0;"
        "acc=(acc+k)%261;return acc;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_projection_indexes_do_not_become_aggregate_taint_roots():
    code = (
        "unsigned q(unsigned x){unsigned a[2];unsigned i=0U;"
        "a[i]=x;a[1]=1U;return (a[0]+a[1])%91U;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_multi_declarator_unbounded_addition_never_clears():
    code = "int q(int x){int k=x+1,acc=0;return (acc+k)%261;}"
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){x+=1;return x%4;}",
        "int q(int x){return (++x)%4;}",
        "int q(int x){return (x++)%4;}",
        "int q(int x){x+=1;x%=4;return x;}",
        (
            "static int h(int y){return y%4;}"
            "int q(int x){return h(x+1);}"
        ),
        (
            "static int h(int y){return y+1;}"
            "int q(int x){return h(x)%4;}"
        ),
        "unsigned q(int x){return (unsigned)(x+1)%4U;}",
        "long q(int x){return (long)(x+1)%4L;}",
    ],
)
def test_unmapped_pre_remainder_additive_flows_fail_closed(code):
    findings = _audit(code)
    assert findings
    assert any(item.get("boundary_key") == INFRA_KEY for item in findings)


def test_additive_diagnostic_classifier_rejects_unrelated_ubsan_classes():
    assert fea._signed_additive_overflow_key("division by zero") is None
    assert fea._signed_additive_overflow_key(
        "signed integer overflow: 46341 * 46341 cannot be represented "
        "in type 'int'"
    ) is None
    assert fea._signed_additive_overflow_key(
        "negation of -2147483648 cannot be represented in type 'int'"
    ) is None


def test_additive_initializer_before_remainder_assignment_fires():
    _assert_exact_finding(
        "int q(int x){int y=x+1;y%=4;return y;}",
        ("int", "add"),
    )


@pytest.mark.parametrize(
    "code",
    [
        "int g;int q(int x){g=x;return (g+1)%4;}",
        "int q(int x){int *p=&x;return (*p+1)%4;}",
        "int q(int x){int a[1]={x};return (a[0]+1)%4;}",
        "int q(int x){x=x+1;return x%4;}",
        "int q(int x){int y;y=x+1;return y%4;}",
        (
            "#include <limits.h>\n"
            "int q(int x,int skip){if(skip)goto L;"
            "if(x==INT_MAX)return 0;L:return (x+1)%4;}"
        ),
    ],
)
def test_unresolved_additive_storage_and_goto_flows_never_clear(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(unsigned short x){return (x+2147483640)%4;}",
        "int q(short x){short y=x;return (y+2147450881)%4;}",
        (
            "int q(unsigned char x){unsigned char y=x;"
            "return (y+2147483393)%4;}"
        ),
    ],
)
def test_signed_uac_and_narrow_alias_overflow_never_clears(code):
    _assert_finding_or_gap(code, ("int", "add"))


def test_wide_signed_uac_overflow_has_authenticated_long_diagnostic():
    code = "long q(unsigned x){return (x+9223372032559808513L)%4L;}"
    _assert_exact_finding(code, ("long", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "long q(unsigned x){return (x+9223372032559808512L)%4L;}",
        "int q(unsigned short x){return (x+2147418112)%4;}",
        "int q(short x){short y=x;return (y+2147450880)%4;}",
        (
            "int q(unsigned char x){unsigned char y=x;"
            "return (y+2147483392)%4;}"
        ),
        (
            "long q(unsigned x){return "
            "((long)x+9223372032559808512L)%4L;}"
        ),
    ],
)
def test_signed_uac_and_narrow_alias_safe_boundaries_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    ("code", "unsafe"),
    [
        (
            "#include <limits.h>\n"
            "int q(int x){return x<INT_MAX&&(x+1)%4;}",
            False,
        ),
        (
            "#include <limits.h>\n"
            "int q(int x){return x==INT_MAX&&(x+1)%4;}",
            True,
        ),
        (
            "#include <limits.h>\n"
            "int q(int x){return x>=INT_MAX||(x+1)%4;}",
            False,
        ),
        (
            "#include <limits.h>\n"
            "int q(int x){return x<INT_MAX||(x+1)%4;}",
            True,
        ),
        (
            "#include <limits.h>\n"
            "int q(int x){return x==INT_MAX?0:(x+1)%4;}",
            False,
        ),
        (
            "#include <limits.h>\n"
            "int q(int x){return x==INT_MAX?(x+1)%4:0;}",
            True,
        ),
    ],
)
def test_simple_lazy_comparison_constraints_select_exact_branch(code, unsafe):
    if unsafe:
        _assert_exact_finding(code, ("int", "add"))
    else:
        assert _priorities(code).unresolved == ()
        assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "int q(int x){if(x!=4294967295U)return 0;"
            "return (x+(-2147483647-1))%4;}"
        ),
        "int q(int x){return x<4294967295U&&(x+1)%4;}",
    ],
)
def test_guard_usual_conversion_mismatch_fails_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "int g(int z){return z%4;}int h(int y){return g(y);}"
            "int q(int x){return h(x+1);}"
        ),
        "int h(int y){y%=4;return y;}int q(int x){return h(x+1);}",
        (
            "int g(int z){return z+1;}int h(int y){return g(y);}"
            "int q(int x){return h(x)%4;}"
        ),
        (
            "int sink(int v){return v%4;}"
            "int left(int v){return sink(v);}"
            "int right(int v){return sink(v);}"
            "int join(int v,int flag){return flag?left(v):right(v);}"
            "int q(int x){return join(x+1,0);}"
        ),
        (
            "int b(int v,int n);"
            "int a(int v,int n){if(n)return b(v,n-1);return v%4;}"
            "int b(int v,int n){return a(v,n);}"
            "int q(int x){return a(x+1,0);}"
        ),
        (
            "int g(int y){return y;}"
            "int f(int x){return g(x+1);}"
            "int q(int x){return f(x)%4;}"
        ),
        (
            "int g(int y){return y;}"
            "int f(int x){int y=x+1;return g(y);}"
            "int q(int x){return f(x)%4;}"
        ),
    ],
)
def test_transitive_helper_additive_flows_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int a[1];s(&a[0],x+1);return a[0]%4;}"
        ),
        (
            "int z;void s(int v){z=v;}"
            "int q(int x){s(x+1);return z%4;}"
        ),
        (
            "int z;void s(int v){if(1)z=v;}"
            "int q(int x){s(x+1);return z%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,+(x+1));return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,(x+1)*0);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,++x);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,x++);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v;}"
            "int q(int x){int y;s(&y,(x+=1));return y%4;}"
        ),
        (
            "struct S{int v;};struct S g;void s(int v){g.v=v;}"
            "int q(int x){s(x+1);return g.v%4;}"
        ),
        (
            "void s(int p[1][1],int v){p[0][0]=v;}"
            "int q(int x){int a[1][1];s(a,x+1);return a[0][0]%4;}"
        ),
        (
            "struct I{int v;};struct S{struct I i;};"
            "void s(struct S*p,int v){p->i.v=v;}"
            "int q(int x){struct S a;s(&a,x+1);return a.i.v%4;}"
        ),
        (
            "struct S{int v;};void s(struct S*p,int v){(*p).v=v;}"
            "int q(int x){struct S a;s(&a,x+1);return a.v%4;}"
        ),
        (
            "void s(int*p,int v){*(p+0)=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "void s(int*p,int v){if(1)p[0]=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "void s(int*p,int v){(p[0])=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "void s(int*p,int v){0[p]=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "int z;void s(int v){(z)=v;}"
            "int q(int x){s(x+1);return z%4;}"
        ),
        (
            "int z;void s(int v){*(&z)=v;}"
            "int q(int x){s(x+1);return z%4;}"
        ),
        (
            "void*memcpy(void*,const void*,unsigned long);"
            "void s(int*p,int v){memcpy(p,&v,sizeof v);}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "typedef int*P;void s(int*p,int v){P a=p;a[0]=v;}"
            "int q(int x){int y;s(&y,x+1);return y%4;}"
        ),
        (
            "typedef int*P;int z;void s(int v){P p=&z;p[0]=v;}"
            "int q(int x){s(x+1);return z%4;}"
        ),
        (
            "void s(int*p,int v){*p=v+1;}"
            "int q(unsigned x){int y;s(&y,x);return y%4;}"
        ),
        (
            "#include <limits.h>\n"
            "void s(unsigned*p,unsigned v){*p=v;}"
            "unsigned q(unsigned x){unsigned y;"
            "s(&y,(x+=LONG_MAX));return y%4U;}"
        ),
        (
            "#include <limits.h>\n"
            "void s(unsigned*p,unsigned v){*p=v;}"
            "unsigned q(unsigned x){unsigned y;"
            "s(&y,(x-=LONG_MIN));return y%4U;}"
        ),
    ],
)
def test_additive_helper_write_transport_fails_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


def test_long_additive_helper_write_parameter_conversion_fails_closed():
    code = (
        "void s(long*p,long v){*p=v+1L;}"
        "long q(unsigned long x){long y;s(&y,x);return y%4L;}"
    )
    _assert_finding_or_gap(code, ("long", "add"))


def test_additive_helper_write_unsigned_parameter_conversion_stays_clear():
    code = (
        "void s(unsigned*p,unsigned v){*p=v+1U;}"
        "unsigned q(int x){unsigned y;s(&y,x);return y%4U;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_additive_helper_write_unsigned_compound_uac_stays_clear():
    code = (
        "void s(unsigned*p,unsigned v){*p=v;}"
        "unsigned q(int x){unsigned y;s(&y,(x+=1U));return y%4U;}"
    )
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        (
            "void s(int*p,short v){*p=v+1;}"
            "int q(short x){int y;s(&y,x);return y%4;}"
        ),
        (
            "int z;void s(short v){z=v+1;}"
            "int q(short x){s(x);return z%4;}"
        ),
        (
            "void s(int*p,int v){*p=v+0;}"
            "int q(int x){int y;s(&y,x);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=v-v;}"
            "int q(int x){int y;s(&y,x);return y%4;}"
        ),
        (
            "void s(int*p,int v){*p=(!v)+1;}"
            "int q(int x){int y;s(&y,x);return y%4;}"
        ),
    ],
)
def test_bounded_signed_helper_write_controls_stay_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "int h(int y){return y%4;}int q(int x){return h(x+'a');}",
        "int h(int y){return y%4;}int q(int x){return h('a'+x);}",
        "int h(int y){return y%4;}int q(int x){return h(x-'-');}",
        "int h(int y){return y%4;}int q(int x){return h(x-~x);}",
        (
            "int h(int y){return y%4;}"
            "int q(int x,int*p){return h(x+*p);}"
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a[1]={x};"
            "return h(a[0]++);}"
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a[1]={x};"
            "return h(a[0]+=1);}"
        ),
    ],
)
def test_helper_argument_additive_token_shapes_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "struct S{int v;};struct S f(int x){"
            "return (struct S){x+1};}"
            "int q(int x){return f(x).v%4;}"
        ),
        (
            "int z;int*f(int x){z=x+1;return &z;}"
            "int q(int x){return *f(x)%4;}"
        ),
        (
            "int z[1];int*f(int x){z[0]=x+1;return z;}"
            "int q(int x){return f(x)[0]%4;}"
        ),
        (
            "double g(double y){return y;}"
            "double f(int x){return g(x+1);}"
            "int q(int x){return (int)f(x)%4;}"
        ),
        (
            "int f(int x){return x+1;}"
            "int q(int x){return (f(x)&3)%4;}"
        ),
        (
            "int f(int x){return x+1;}"
            "int q(int x){return (f(x)?1:0)%4;}"
        ),
    ],
)
def test_projected_or_wrapped_helper_returns_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){int a[1]={x+1};return a[0]%4;}",
        (
            "struct S{int v;};int q(int x){struct S s={x+1};"
            "return s.v%4;}"
        ),
        (
            "struct S{int v;};int q(int x){struct S s;"
            "s=(struct S){x+1};return s.v%4;}"
        ),
        (
            "struct S{int v;};int q(int x){struct S s={0};"
            "s.v=(int){x+1};return s.v%4;}"
        ),
        (
            "int f(int x){int a[1]={x+1};return a[0];}"
            "int q(int x){return f(x)%4;}"
        ),
        (
            "union U{int a;int b;};int q(int x){union U u;"
            "u.a=x+1;return u.b%4;}"
        ),
        "int q(int x){int a[2];a[1]=x+1;return a[01]%4;}",
        (
            "struct S{int v;};int q(int x){struct S s;"
            "s.v=x+1;return (&s)->v%4;}"
        ),
        (
            "void*memcpy(void*,const void*,unsigned long);"
            "int q(int x){int v=x+1,y;memcpy(&y,&v,sizeof y);"
            "return y%4;}"
        ),
        (
            "int f(int x){return x+1;}int q(int x){int a[1]={f(x)};"
            "return a[0]%4;}"
        ),
        "int g;int q(int x){(&g)[0]=x+1;return g%4;}",
        "int g;int q(int x){*(&g)=x+1;return g%4;}",
        "int q(int x){int y;(&y)[0]=x+1;return y%4;}",
        "int q(int x){int a[1];(a)[0]=x+1;return a[0]%4;}",
        (
            "struct S{int v;};int q(int x){struct S s;"
            "(s).v=x+1;return s.v%4;}"
        ),
        (
            "struct S{int v;};int q(int x){struct S a,b;"
            "a.v=x+1;b=a;return b.v%4;}"
        ),
        (
            "union U{int a;int b;};int q(int x){union U a,b;"
            "a.a=x+1;b=a;return b.b%4;}"
        ),
        (
            "struct S{int v;};void cp(struct S*d,struct S*s){*d=*s;}"
            "int q(int x){struct S a,b;a.v=x+1;cp(&b,&a);"
            "return b.v%4;}"
        ),
    ],
)
def test_aggregate_additive_sources_before_remainder_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        "int q(int x){int a[1]={x};return (a[0]++)%4;}",
        "int q(int x){int a[1]={x};return (a[0]+=1)%4;}",
        (
            "struct S{int v;};int q(int x){struct S s={x};"
            "return (++s.v)%4;}"
        ),
    ],
)
def test_projected_updates_before_remainder_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


@pytest.mark.parametrize(
    "code",
    [
        (
            "unsigned h(unsigned y){return y%4U;}"
            "unsigned q(unsigned x){return h(x+1U);}"
        ),
        (
            "unsigned h(unsigned y){return y%4U;}"
            "unsigned q(int x){return h((unsigned)x+1U);}"
        ),
        (
            "long h(long y){return y%4L;}"
            "long q(int x){return h((long)x+1L);}"
        ),
        (
            "unsigned h(unsigned y){return y+1U;}"
            "unsigned q(unsigned x){return h(x)%4U;}"
        ),
        (
            "long h(int y){return (long)y+1L;}"
            "long q(int x){return h(x)%4L;}"
        ),
        (
            "int h(short y){return y+1;}"
            "int q(short x){return h(x)%4;}"
        ),
        (
            "unsigned h(unsigned y){return y%4U;}"
            "unsigned q(unsigned x){static unsigned a=1U;return h(a+x);}"
        ),
    ],
)
def test_defined_helper_unsigned_narrow_and_widen_controls_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


def test_correlated_addition_underflow_has_exact_witness():
    code = "int q(int x){if(x>=0)return 0;return (x+x)%4;}"
    _assert_exact_finding(code, ("int", "add"))


def test_additive_profile_generation_is_bounded_and_fail_visible():
    count = 16
    params = ",".join(f"int x{index}" for index in range(count))
    expression = "+".join(
        f"((x{index}+1)%7)" for index in range(count)
    )
    code = f"int q({params}){{return {expression};}}"
    priorities = _priorities(code)
    assert len(priorities.legacy_inputs) <= fea._MAX_ADDITIVE_LEGACY_INPUTS
    assert any(
        "pre-remainder additive profile capacity exceeded" in gap
        for gap in priorities.unresolved
    )


def test_forced_edge_audit_reuses_reachable_priorities_for_division_surface():
    code = "int q(int x,int y){return x/y;}"

    def clear_probe(_code, call_blocks, *, telemetry=None, **_kwargs):
        count = len(call_blocks)
        telemetry["requested"] = telemetry.get("requested", 0) + count
        telemetry["clear"] = telemetry.get("clear", 0) + count
        return [None] * count

    with (
        mock.patch.object(
            fea,
            "_division_priority_pairs",
            wraps=fea._division_priority_pairs,
        ) as priority_scan,
        mock.patch.object(fea, "_probe_many", side_effect=clear_probe),
    ):
        assert fea.forced_edge_audit(
            code,
            signature="q",
            active_code=code,
        ) == []

    assert priority_scan.call_count == 1


@pytest.mark.parametrize(
    "local_context",
    [
        "typedef int I;",
        "struct S{int value;};",
        "_Atomic int a=0;",
    ],
)
def test_pre_remainder_additive_exotic_local_contexts_fail_closed(
    local_context,
):
    code = (
        "int h(int y){return y%4;}"
        f"int q(int x){{{local_context}return h(x+0);}}"
    )
    _assert_finding_or_gap(code, ("int", "add"))


def test_long_additive_diagnostic_tail_is_retained_and_profile_tag_is_private():
    stderr = (
        "probe.c:1:1: runtime error: signed integer overflow: "
        "4294967295 + 9223372032559808513 cannot be represented "
        "in type 'long int'\n"
    )
    errors = fea._ubsan_runtime_errors(stderr)
    assert errors
    assert "type 'long int'" in errors[0]
    assert fea._signed_additive_overflow_key(errors[0]) == ("long", "add")
    assert not fea._is_additive_profile_key(("int", "add"))
    assert fea._is_additive_profile_key(("int", "pre_rem_add"))
    assert fea._additive_profile_overflow_key(
        "division by zero", ("int", "pre_rem_add")
    ) is None


@pytest.mark.parametrize(
    ("code", "key"),
    [
        (
            "int q(int x){volatile int y=x;return (y+1)%4;}",
            ("int", "add"),
        ),
        (
            "int q(int x){int y=x;int*p=&y;(void)p;return(y+1)%4;}",
            ("int", "add"),
        ),
        (
            "int q(int x,int f){int y;switch(f){case 1:y=x+1;break;"
            "default:y=0;}return y%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){int z=y;return z%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return ((int)y)%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return (y+0)%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "long h(int y){return ((long)y)%4L;}"
            "int q(int x){return (int)h(x+1);}",
            ("int", "add"),
        ),
        (
            "int h(int y,int c){return (c?y:0)%4;}"
            "int q(int x){return h(x+1,1);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return (0,y)%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "int g(int z){return z+1;}int h(int y){return (int)g(y);}"
            "int q(int x){return h(x)%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){int z=y+1;return z;}"
            "int q(int x){return h(x)%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){int z;z=y+1;return z;}"
            "int q(int x){return h(x)%4;}",
            ("int", "add"),
        ),
        (
            "int g;int h(int y){g=y+1;return g;}"
            "int q(int x){return h(x)%4;}",
            ("int", "add"),
        ),
        (
            "void h(int*p){*p+=1;}int q(int x){h(&x);return x%4;}",
            ("int", "add"),
        ),
        (
            "int g;void h(int x){g=x+1;}"
            "int q(int x){h(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "int g;void s(int*p,int x){*p=x+1;}"
            "void h(int x){s(&g,x);}"
            "int q(int x){h(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "void h(int*a,int x){a[0]=x+1;}"
            "int q(int x){int a[1];h(a,x);return a[0]%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}"
            "int q(int x){int z=x+1;return h(z);}",
            ("int", "add"),
        ),
        (
            "int h(int y){int a,b;a=y;b=a;return b%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a,b;"
            "a=x+1;b=a;return h(b);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x,int c){int a=x+1;"
            "if(c)a=0;return h(a);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){int z=0;"
            "{int z=x+1;return h(z);}}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a[1];"
            "a[0]=x+1;return h(a[0]);}",
            ("int", "add"),
        ),
        (
            "struct S{int v;};int h(int y){return y%4;}"
            "int q(int x){struct S s;s.v=x+1;return h(s.v);}",
            ("int", "add"),
        ),
        (
            "typedef void(*fp)(int);int g;void h(int x){g=x+1;}"
            "int q(int x){fp p=h;p(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "typedef void(*fp)(int*,int);void h(int*a,int x){a[0]=x+1;}"
            "int q(int x){int a[1];fp p=h;p(a,x);return a[0]%4;}",
            ("int", "add"),
        ),
        (
            "void g(int*a,int x){a[0]=x+1;}"
            "void h(int*a,int x){g(a,x);}"
            "int q(int x){int a[1];h(a,x);return a[0]%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){int a[1]={y};return a[0]%4;}"
            "int q(int x){return h(x+1);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a0,a1,a2,a3,a4;"
            "int a5,a6,a7,a8;a0=x+1;a1=a0;a2=a1;a3=a2;a4=a3;"
            "a5=a4;a6=a5;a7=a6;a8=a7;return h(a8);}",
            ("int", "add"),
        ),
        (
            "int g;int a(int x){return x+1;}void h(int x){g=a(x);}"
            "int q(int x){h(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "int g;void h(int x){g=++x;}"
            "int q(int x){h(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "int g;void h(int x){g=(x+=1);}"
            "int q(int x){h(x);return g%4;}",
            ("int", "add"),
        ),
        (
            "void h(int*a,int x){a[0]=x++;}"
            "int q(int x){int a[1];h(a,x);return a[0]%4;}",
            ("int", "add"),
        ),
        (
            "void h(int*a,int x){a[0]=(x+=1);}"
            "int q(int x){int a[1];h(a,x);return a[0]%4;}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){return h(++x);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){return h(x++);}",
            ("int", "add"),
        ),
        (
            "int h(int y){return y%4;}int q(int x){return h(x+=1);}",
            ("int", "add"),
        ),
        (
            "#include <string.h>\nint q(int x){int y;"
            "memcpy(&y,&x,sizeof y);return (y+1)%4;}",
            ("int", "add"),
        ),
        (
            "int q(int x){int y;int*p=&y;*p=x;return (y+1)%4;}",
            ("int", "add"),
        ),
        (
            "long q(unsigned x){volatile unsigned y=x;"
            "return (y+9223372032559808513L)%4L;}",
            ("long", "add"),
        ),
        (
            "#include <limits.h>\nint h(int y){return y%4;}"
            "int q(int x){if(x!=INT_MAX)return 0;return h(x+1);}",
            ("int", "add"),
        ),
        (
            "#include <limits.h>\nint h(int y){return y%4;}"
            "int q(int x,int c){if(c)if(x==INT_MAX)return 0;"
            "return h(x+1);}",
            ("int", "add"),
        ),
        ("int q(int x){return (x-~x)%4;}", ("int", "add")),
        ("int q(int x){return (~x-x)%4;}", ("int", "add")),
        ("int q(int x){x++;return (x-x)%4;}", ("int", "add")),
        (
            "int q(int x){int y=x;x++;int z=x;return (y-z)%4;}",
            ("int", "add"),
        ),
        (
            "#include <limits.h>\nint q(int x){int y=x;x=INT_MAX;"
            "int z=x;return (y-z)%4;}",
            ("int", "add"),
        ),
        ("int q(int x){x=x+1;return (x-x)%4;}", ("int", "add")),
        ("int q(int x){int y=x+1;return (y-y)%4;}", ("int", "add")),
        (
            "unsigned q(unsigned x){x+=9223372036854775807L;"
            "x%=4U;return x;}",
            ("long", "add"),
        ),
        (
            "#include <limits.h>\nint q(int x){if(x!=INT_MAX)return 0;"
            "x++;x%=4;return x;}",
            ("int", "add"),
        ),
    ],
)
def test_second_wave_pre_remainder_dependencies_never_clear(code, key):
    _assert_finding_or_gap(code, key)


@pytest.mark.parametrize(
    ("code", "key"),
    [
        ("int q(int x){return (1-x)%4;}", ("int", "add")),
        ("long q(long x){return (1L-x)%4L;}", ("long", "add")),
        ("long q(long x){return (x+1U)%4L;}", ("long", "add")),
        (
            "typedef long L;long q(unsigned x){return "
            "((L)x+9223372032559808513L)%4L;}",
            ("long", "add"),
        ),
    ],
)
def test_second_wave_additive_edges_have_exact_diagnostics(code, key):
    _assert_exact_finding(code, key)


@pytest.mark.parametrize(
    "code",
    [
        "unsigned q(unsigned x){x+=1U;x%=4U;return x;}",
        "int q(int x){x+=0;x%=4;return x;}",
        "int q(int x){x+=0U;x%=4;return x;}",
        "int q(int x){x+=1U;x%=4;return x;}",
        "int q(short x){x+=1;x%=4;return x;}",
        "int q(short x){x++;x%=4;return x;}",
        "int q(int x){return (!x+1)%4;}",
        (
            "int h(int y){int z=y;return z%4;}"
            "int q(short x){return h(x+1);}"
        ),
        (
            "#include <limits.h>\nint h(int y){return y%4;}"
            "int q(int x){if(x==INT_MAX)return 0;return h(x+1);}"
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a,b;"
            "a=x;b=a;return h(b);}"
        ),
        (
            "int h(int y){return y%4;}int q(int x){int a[1];"
            "a[0]=x%4;return h(a[0]);}"
        ),
        (
            "#include <limits.h>\nint q(int x){if(x==INT_MAX)return 0;"
            "x++;x%=4;return x;}"
        ),
        (
            "int g;void s(int*p,int x){*p=x;}"
            "void h(int x){s(&g,x);}"
            "int q(int x){h(x);return g%4;}"
        ),
    ],
)
def test_second_wave_defined_additive_controls_remain_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


@pytest.mark.parametrize(
    "code",
    [
        "#define Y (x+1)\nint q(int x){return Y%4;}",
        (
            "#define INC(v) ((v)+1)\nint h(int y){return y%4;}"
            "int q(int x){return h(INC(x));}"
        ),
    ],
)
def test_raw_macro_additive_remainder_flows_fail_closed(code):
    _assert_finding_or_gap(code, ("int", "add"))


def test_additive_remainder_static_scan_is_bounded_and_visible():
    count = fea._MAX_ADDITIVE_REMAINDER_EXPRESSIONS + 8
    params = ",".join(f"int x{i}" for i in range(count))
    statements = "".join(
        f"int y{i}=(x{i}+1)%7;" for i in range(count)
    )
    code = f"int q({params}){{{statements}return y0;}}"
    priorities = _priorities(code)
    assert any(
        "pre-remainder additive expression scan capacity exceeded" in gap
        for gap in priorities.unresolved
    )


def test_additive_helper_sink_edge_scan_is_bounded_and_visible():
    count = fea._MAX_ADDITIVE_HELPER_EDGES + 2
    helpers = "int sink(int y){return y%4;}" + "".join(
        f"int w{i}(int y){{return sink(y);}}" for i in range(count)
    )
    code = helpers + "int q(int x){return w0(x+1);}"
    priorities = _priorities(code)
    assert any(
        "remainder-sink helper edge capacity exceeded" in gap
        for gap in priorities.unresolved
    )


def test_recursive_helper_additive_probe_is_bounded_and_visible():
    code = (
        "int h(int x){if(x<=0)return x;return h(x-1);}"
        "int q(int x){return h(x)%4;}"
    )
    started = time.monotonic()
    priorities = _priorities(code)
    elapsed = time.monotonic() - started
    assert elapsed < 5.0
    assert any(
        "additive synthetic probe recursion capacity exceeded" in gap
        for gap in priorities.unresolved
    )


def test_additive_profile_diagnostic_width_is_bound_per_message():
    int_add = (
        "signed integer overflow: 2147483647 + 1 cannot be represented "
        "in type 'int'"
    )
    long_add = (
        "signed integer overflow: 9223372036854775807 + 1 cannot be "
        "represented in type 'long int'"
    )
    int_mul = (
        "signed integer overflow: 46341 * 46341 cannot be represented "
        "in type 'int'"
    )
    long_mul = (
        "signed integer overflow: 3037000500 * 3037000500 cannot be "
        "represented in type 'long int'"
    )
    assert fea._additive_profile_overflow_key(
        int_add + " | " + long_mul, ("int", "pre_rem_add")
    ) == ("int", "add")
    assert fea._additive_profile_overflow_key(
        int_add + " | " + long_mul, ("long", "pre_rem_add")
    ) is None
    assert fea._additive_profile_overflow_key(
        long_add + " | " + int_mul, ("long", "pre_rem_add")
    ) == ("long", "add")
    assert fea._additive_profile_overflow_key(
        long_add + " | " + int_mul, ("int", "pre_rem_add")
    ) is None
    int_fold = (
        "signed integer overflow: 1073741824 * 2 cannot be represented "
        "in type 'int'"
    )
    long_fold = (
        "signed integer overflow: 4611686018427387904 * 2 cannot be "
        "represented in type 'long int'"
    )
    assert fea._additive_profile_overflow_key(
        int_fold + " | " + long_mul,
        ("int", "pre_rem_add", "double", 1073741824),
    ) == ("int", "add")
    assert fea._additive_profile_overflow_key(
        int_fold + " | " + long_mul,
        ("long", "pre_rem_add", "double", 1073741824),
    ) is None
    assert fea._additive_profile_overflow_key(
        long_fold + " | " + int_mul,
        ("long", "pre_rem_add", "double", 4611686018427387904),
    ) == ("long", "add")
