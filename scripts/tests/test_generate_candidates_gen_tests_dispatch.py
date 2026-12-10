"""Tests for the axis-A gen_tests dispatcher in generate_candidates.build_candidate.

Pins the backward-compat contract (families without gen_tests behave unchanged)
and the opt-in contract (families with gen_tests produce a populated `tests`
field of serialized TestEntry dicts in the output quad). No real-family
dependency — uses synthetic family callables to keep tests fast + isolated.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import deque

import pytest
from unittest.mock import patch

from sample_test_entry import TestEntry
import generate_candidates as gc


def _synthetic_family_no_gen_tests(idx):
    """Vanilla family — same return shape as existing topic_families/*.py."""
    return {
        "instruction": "ignored",
        "reasoning": "ignored",
        "code": f"int f_{idx}(int s) {{ return s; }}",
        "testbench": f"assert(f_{idx}(0)==0);",
        "topic": "synthetic",
    }


def _synthetic_family_with_gen_tests(idx):
    """Family with gen_tests attached — the axis-A adoption shape."""
    return {
        "instruction": "ignored",
        "reasoning": "ignored",
        "code": f"int f_{idx}(int s) {{ return s*s; }}",
        "testbench": f"assert(f_{idx}(3)==9);",
        "topic": "synthetic",
    }


def _gen_tests_for_synthetic(idx):
    return [
        TestEntry(input=2, expected=4, discriminates_because="interior:n=2"),
        TestEntry(input=3, expected=9, discriminates_because="boundary:n=3"),
    ]


_synthetic_family_with_gen_tests.gen_tests = _gen_tests_for_synthetic


@pytest.fixture
def patched_families(monkeypatch):
    """Inject two synthetic families into the FAMILIES registry so build_candidate
    routes through them. Clears the dispatcher's family-id caches so test isolation
    is preserved across runs."""
    fams = [_synthetic_family_no_gen_tests, _synthetic_family_with_gen_tests]
    monkeypatch.setattr(gc, "FAMILIES", fams)
    monkeypatch.setattr(gc, "_ACCEPTS_CX", {})
    monkeypatch.setattr(gc, "_HAS_GEN_TESTS", {})
    monkeypatch.setattr(gc, "_GEN_TESTS_ACCEPTS_CX", {})
    return fams


# ---- Backward-compat contract: family without gen_tests → no ``tests`` field ----


def test_backward_compat_no_tests_field_for_unupgraded_family(patched_families):
    # family_index=0 routes to _synthetic_family_no_gen_tests (no gen_tests attr)
    candidate = gc.build_candidate(index=0, family_index=0, complexity=0)
    assert "tests" not in candidate, (
        "unupgraded family produced a tests field — backward compat broken; "
        "admit path would unexpectedly route through multi-test logic"
    )
    # Other invariants preserved:
    assert candidate["candidate"] is True
    assert candidate["verified"] is False
    assert "code" in candidate and "testbench" in candidate


# ---- Opt-in contract: family with gen_tests → ``tests`` is a list of dicts ----


def test_upgraded_family_attaches_tests_field(patched_families):
    candidate = gc.build_candidate(index=1, family_index=1, complexity=0)
    assert "tests" in candidate, (
        "upgraded family (gen_tests present) did NOT attach tests field; "
        "dispatcher integration broken"
    )
    assert isinstance(candidate["tests"], list)
    assert len(candidate["tests"]) == 2


def test_upgraded_family_tests_serialized_as_dicts(patched_families):
    """TestEntry instances must serialize to plain dicts in the candidate output;
    downstream (admit / converter / JSONL) should not need to import the dataclass
    class to consume the field. Per spec.md §1: 'JSONL-serializable form'."""
    candidate = gc.build_candidate(index=1, family_index=1, complexity=0)
    for tp in candidate["tests"]:
        assert isinstance(tp, dict), f"test entry not a dict: {type(tp).__name__}"
        # Round-trip preserves the schema fields exactly:
        assert "input" in tp
        assert "expected" in tp
        assert "discriminates_because" in tp
        assert "polarity" in tp
        # Default polarity for axis-A samples is 'positive':
        assert tp["polarity"] == "positive"


def test_upgraded_family_first_test_content(patched_families):
    """Sanity: the first test entry preserves its (input, expected) end-to-end."""
    candidate = gc.build_candidate(index=1, family_index=1, complexity=0)
    first = candidate["tests"][0]
    assert first["input"] == 2
    assert first["expected"] == 4
    assert first["discriminates_because"] == "interior:n=2"


def test_upgraded_family_cannot_be_downgraded(patched_families):
    assert "tests" in gc.build_candidate(index=1, family_index=1, complexity=0)
    with pytest.raises(ValueError, match="fallback routing has been removed"):
        gc.build_candidate(index=1, family_index=1, complexity=0,
                           fallback_policy=("synthetic_family",))


def test_empty_legacy_binding_keeps_testpoints(patched_families):
    candidate = gc.build_candidate(index=1, family_index=1, complexity=0,
        family_registry=tuple(patched_families), fallback_policy=())
    assert "tests" in candidate
    assert gc.capture_testpoint_fallback_policy() == ()


def test_nonempty_binding_cannot_create_source_identity(patched_families):
    with pytest.raises(ValueError, match="fallback routing has been removed"):
        gc.generation_source_sha256(1, family_registry=tuple(patched_families),
                                    fallback_policy=("retired_family",))


# ---- Failure-surface contract: gen_tests crash surfaces clearly ----


def test_gen_tests_exception_surfaces_with_family_name(patched_families):
    """A crashing gen_tests is a producer-side bug the family-author must see —
    NOT silently fall back to single-test. The error message names the family
    and the underlying exception type so the location of the bug is unambiguous."""
    def bad_gen_tests(idx):
        raise ValueError("intentional gen_tests crash")
    bad_family = lambda idx: dict(
        instruction="i", reasoning="r", code="c", testbench="t", topic="syn")
    bad_family.gen_tests = bad_gen_tests
    bad_family.__name__ = "synthetic_crashing"

    with patch.object(gc, "FAMILIES", [bad_family]):
        gc._HAS_GEN_TESTS.clear()
        with pytest.raises(RuntimeError, match="synthetic_crashing.gen_tests") as excinfo:
            gc.build_candidate(index=0, family_index=0, complexity=0)
        assert "ValueError" in str(excinfo.value)
        assert "Producer-side bug" in str(excinfo.value)


# ---- Inspector contract ----


def test_has_gen_tests_inspector_caches_per_family():
    """Repeated calls reuse verdicts bound to the exact family object."""
    f_no = lambda idx: {}
    f_yes = lambda idx: {}
    f_yes.gen_tests = lambda idx: []

    gc._HAS_GEN_TESTS.clear()
    assert gc._has_gen_tests(f_no) is False
    assert gc._has_gen_tests(f_yes) is True
    # Cache populated:
    assert id(f_no) in gc._HAS_GEN_TESTS
    assert id(f_yes) in gc._HAS_GEN_TESTS


@pytest.mark.parametrize(
    ("cache_name", "inspector_name", "subject_factory"),
    [
        (
            "_ACCEPTS_CX",
            "_accepts_complexity",
            lambda: (lambda index: index),
        ),
        (
            "_HAS_GEN_TESTS",
            "_has_gen_tests",
            lambda: (lambda index: {}),
        ),
        (
            "_GEN_TESTS_ACCEPTS_CX",
            "_gen_tests_accepts_complexity",
            lambda: (lambda index: []),
        ),
    ],
)
def test_callable_capability_caches_reinspect_reused_id_entries(
        cache_name, inspector_name, subject_factory):
    """A dead callable's reused ID cannot authenticate its replacement."""
    cache = getattr(gc, cache_name)
    inspector = getattr(gc, inspector_name)
    subject = subject_factory()
    unrelated = lambda index, complexity=0: complexity
    cache.clear()
    cache[id(subject)] = (unrelated, True)

    assert inspector(subject) is False
    cached_subject, cached_verdict = cache[id(subject)]
    assert cached_subject is subject
    assert cached_verdict is False


def test_build_dispatch_cache_reinspects_reused_id_entry(monkeypatch):
    """Stale keyword support cannot make a legacy builder receive new kwargs."""
    calls = []

    def legacy_builder(index, family_index=None, complexity=0):
        calls.append((index, family_index, complexity))
        return {"legacy": True}

    unrelated = lambda *args, **kwargs: None
    monkeypatch.setattr(gc, "build_candidate", legacy_builder)
    gc._BUILD_CANDIDATE_ACCEPTS_DISPATCH.clear()
    gc._BUILD_CANDIDATE_ACCEPTS_DISPATCH[id(legacy_builder)] = (
        unrelated,
        True,
    )

    candidate = gc._build_candidate_with_dispatch(
        7,
        family_index=2,
        complexity=3,
        family_registry=(),
        fallback_policy=(),
    )

    assert candidate == {"legacy": True}
    assert calls == [(7, 2, 3)]
    cached_builder, cached_verdict = (
        gc._BUILD_CANDIDATE_ACCEPTS_DISPATCH[id(legacy_builder)]
    )
    assert cached_builder is legacy_builder
    assert cached_verdict is False


def test_callable_capability_cache_is_bounded(monkeypatch):
    monkeypatch.setattr(gc, "_CALLABLE_CAPABILITY_CACHE_LIMIT", 2)
    gc._HAS_GEN_TESTS.clear()
    families = [lambda index, marker=marker: marker for marker in range(3)]

    for family in families:
        assert gc._has_gen_tests(family) is False

    assert len(gc._HAS_GEN_TESTS) <= 2


# ---- Complexity-threading contract: gen_tests gets complexity when it accepts ----


def test_gen_tests_called_with_complexity_when_accepted(patched_families):
    """When gen_tests has a `complexity` parameter, the dispatcher must thread
    the build's complexity through — otherwise testpoint expected values would
    drift from the family's tier-specific oracle (tier 0 vs tier 3 typically
    produce different oracles for the same idx)."""
    captured = {}
    def gen_with_cx(idx, complexity=0):
        captured["idx"] = idx
        captured["complexity"] = complexity
        return [TestEntry(input=0, expected=complexity, discriminates_because=f"t={complexity}")]

    fam = lambda idx, complexity=0: dict(
        instruction="i", reasoning="r", code="c", testbench="t", topic="syn")
    fam.gen_tests = gen_with_cx

    with patch.object(gc, "FAMILIES", [fam]):
        gc._HAS_GEN_TESTS.clear()
        gc._GEN_TESTS_ACCEPTS_CX.clear()
        gc._ACCEPTS_CX.clear()
        candidate = gc.build_candidate(index=0, family_index=0, complexity=2)
    assert captured["complexity"] == 2
    assert candidate["tests"][0]["expected"] == 2


def test_gen_tests_called_without_complexity_when_not_accepted(patched_families):
    """A gen_tests that does NOT accept complexity must still work — dispatcher
    falls back to calling it with idx only."""
    captured = {}
    def gen_no_cx(idx):
        captured["idx"] = idx
        return [TestEntry(input=0, expected=0, discriminates_because="n=0")]

    fam = lambda idx, complexity=0: dict(
        instruction="i", reasoning="r", code="c", testbench="t", topic="syn")
    fam.gen_tests = gen_no_cx

    with patch.object(gc, "FAMILIES", [fam]):
        gc._HAS_GEN_TESTS.clear()
        gc._GEN_TESTS_ACCEPTS_CX.clear()
        gc._ACCEPTS_CX.clear()
        candidate = gc.build_candidate(index=42, family_index=0, complexity=3)
    assert captured["idx"] == 42  # idx forwarded
    assert "complexity" not in captured  # gen had no kwarg; dispatcher didn't pass it


def test_auto_complexity_uses_recent_window_not_cumulative_history():
    """A duplicate streak after a productive phase must still bump complexity."""
    auto = {
        "complexity": 0,
        "max_complexity": 1,
        "window": deque(),
        "window_size": 4,
        "threshold": 0.25,
        "seen": set(),
    }

    for i in range(100):
        gc._auto_record_skeleton(auto, f"new-{i}", True)
    for i in range(4):
        gc._auto_record_skeleton(auto, f"duplicate-{i}", False)

    assert auto["complexity"] == 1
