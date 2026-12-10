"""D-20260929-01 G2: canonical loop intervals for brace-less bodies and
const-local limits.

Static audit API only; no generated C is compiled or executed here.
"""

from __future__ import annotations

import pytest

from src.verification import forced_edge_audit as fea


INFRA_KEY = "forced_edge_infrastructure_error"


def _priorities(code: str, fn: str = "q"):
    parsed = fea._parse_sig(code, fn)
    assert parsed is not None
    _ret, params = parsed
    return fea._division_priority_pairs(code, params, fn)


def _audit(code: str, fn: str = "q"):
    return fea.forced_edge_audit(code, signature=fn, active_code=code)


def _assert_not_clear(code: str):
    findings = _audit(code)
    unresolved = _priorities(code).unresolved
    assert findings or unresolved, "refutation twin was reported clear"
    if findings:
        assert any(
            "signed integer overflow" in item.get("ub_kind", "")
            or item.get("boundary_key") == INFRA_KEY
            or item.get("boundary_key") == ("int", "mul")
            for item in findings
        ), findings


POSITIVE = [
    # brace-less single-statement body
    "int q(int x){int acc=x;for(int i=0;i<8;++i)acc+=i*6;return acc;}",
    # brace-less nested for
    (
        "int q(int x){int acc=x;for(int i=0;i<8;++i)"
        "for(int j=0;j<4;j++)acc+=i*6;return acc;}"
    ),
    # const local limit
    (
        "int q(int x){const int n=8;int acc=x;"
        "for(int i=0;i<n;++i){acc+=i*6;}return acc;}"
    ),
    # const local limit with brace-less body
    (
        "int q(int x){const int n=8;int acc=x;"
        "for(int i=0;i<n;++i)acc+=i*6;return acc;}"
    ),
]


@pytest.mark.parametrize("code", POSITIVE)
def test_g2_positive_twins_clear(code):
    assert _priorities(code).unresolved == ()
    assert _audit(code) == []


REFUTATIONS = [
    # brace-less body followed by a statement mutating an (outer) index
    (
        "int q(int x){int acc=0;int i=0;for(int i=0;i<2;++i)acc+=1;"
        "i=x;return acc+i*46341;}"
    ),
    # product after the brace-less body is out of the loop scope
    (
        "int q(int x){int acc=0;for(int i=0;i<2;++i)acc+=1;"
        "{int i=x;acc+=i*46341;}return acc;}"
    ),
    # comma-expression body mutating the index before the product
    (
        "int q(int x){int acc=x;for(int i=0;i<2;++i)"
        "i=1073741824,acc=i*2;return acc;}"
    ),
    # assignment inside the product expression
    (
        "int q(int x){int acc=x;for(int i=0;i<2;++i)"
        "acc=(i=1073741824)*2;return acc;}"
    ),
    # if inside brace-less body
    "int q(int x){int acc=x;for(int i=0;i<8;++i)if(x)acc+=i*6;return acc;}",
    # while inside brace-less body
    (
        "int q(int x){int acc=x;for(int i=0;i<8;++i)"
        "while(acc<0)acc+=i*6;return acc;}"
    ),
    # const limit whose address is taken
    (
        "int q(int x){const int n=8;const int *p=&n;int acc=x+*p;"
        "for(int i=0;i<n;++i){acc+=i*6;}return acc;}"
    ),
    # multi-declarator const limit
    (
        "int q(int x){const int n=8,m=9;int acc=x+m;"
        "for(int i=0;i<n;++i){acc+=i*6;}return acc;}"
    ),
    # non-constant const initializer
    (
        "int q(int x){const int n=x;int acc=0;"
        "for(int i=0;i<n;++i){acc+=i*6;}return acc;}"
    ),
    # genuine overflow with a const limit
    (
        "int q(int x){const int n=100000;int acc=x;"
        "for(int i=0;i<n;++i){acc=i*46341;}return acc;}"
    ),
    # genuine overflow with a brace-less body
    (
        "int q(int x){int acc=x;for(int i=0;i<100000;++i)acc=i*46341;"
        "return acc;}"
    ),
]


@pytest.mark.parametrize("code", REFUTATIONS)
def test_g2_refutation_twins_keep_refusing(code):
    _assert_not_clear(code)


# Braced loops whose limit is a never-written local initialised to a
# literal were already cleared by the pre-G2 path (its initializer
# expansion).  G2 is a monotone coverage extension and must not add a
# refusal to them; any tightening of that pre-existing behaviour needs its
# own decision.  Pinned so the verdict change is visible, not silent.
PRE_G2_CLEARED = [
    "int q(int x){int n=8;int acc=x;"
    "for(int i=0;i<n;++i){acc+=i*6;}return acc;}",
    "int q(int x){const volatile int n=8;int acc=x;"
    "for(int i=0;i<n;++i){acc+=i*6;}return acc;}",
]


@pytest.mark.parametrize("code", PRE_G2_CLEARED)
def test_pre_g2_cleared_shapes_stay_cleared(code):
    assert _audit(code) == []
    assert not _priorities(code).unresolved


# --- Monotonicity (G2 may only clear, never newly refuse) -----------------

import ast  # noqa: E402
import importlib  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

_TESTS = Path(__file__).resolve().parent
_REPO = _TESTS.parent.parent
_C_KEYWORDS = {"if", "for", "while", "switch", "return", "sizeof", "do"}


def _fired(code, signature):
    findings = fea.forced_edge_audit(
        code, signature=signature, active_code=code
    ) or []
    return [item for item in findings if item.get("fired")]


def _legacy_and_extended(monkeypatch, code, signature):
    monkeypatch.setattr(fea, "_G2_EXTENDED_LOOP_INTERVALS", False)
    legacy = _fired(code, signature)
    monkeypatch.setattr(fea, "_G2_EXTENDED_LOOP_INTERVALS", True)
    return legacy, _fired(code, signature)


def _pthread_candidate():
    if str(_REPO) not in sys.path:
        sys.path.insert(0, str(_REPO))
    module = importlib.import_module(
        "scripts.topic_families.family_topic_56"
    )
    return module.family_topic_56(70_000_104_196)["code"]


def test_pthread_candidate_enum_limit_loop_stays_clear(monkeypatch):
    """Regression: ``t * ITEMS`` under ``for (t < NT)`` with enum ``NT``.

    The G2 const-local limit path treated the enum constant as a
    non-const local and discarded the pre-G2 interval (0, 2), refusing a
    previously admitted candidate.
    """
    code = _pthread_candidate()
    legacy, extended = _legacy_and_extended(
        monkeypatch, code, ["f_70000104196"]
    )
    assert legacy == []
    assert extended == []


def _test_sources():
    paths = sorted(_TESTS.glob("test_f6_*.py")) + [
        _TESTS / "test_candidate_families.py"
    ]
    for path in paths:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                    and "{" in node.value and "(" in node.value):
                for match in re.finditer(
                        r"\b(?:int|long|unsigned|short|char|void|size_t)"
                        r"[\w\s\*]*?\b([A-Za-z_]\w*)\s*\([^;{})]*\)\s*\{",
                        node.value):
                    if match.group(1) not in _C_KEYWORDS:
                        yield path.name, node.value, match.group(1)


def test_g2_is_monotone_over_test_sources(monkeypatch):
    regressions = []
    seen = set()
    for origin, code, fn in _test_sources():
        if (code, fn) in seen:
            continue
        seen.add((code, fn))
        try:
            legacy, extended = _legacy_and_extended(monkeypatch, code, fn)
        except Exception:  # unparsable harvested fragment
            continue
        if not legacy and extended:
            regressions.append((origin, fn, code[:120]))
    code = _pthread_candidate()
    legacy, extended = _legacy_and_extended(
        monkeypatch, code, ["f_70000104196"]
    )
    if not legacy and extended:
        regressions.append(("family_topic_56", "f_70000104196", ""))
    assert len(seen) > 10
    assert regressions == []
