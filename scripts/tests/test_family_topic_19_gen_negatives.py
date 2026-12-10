"""Verified mutation fan-out for variadic-stringification topic 19."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_19_attaches_test_and_negative_generators():
    import family_topic_19 as family

    assert callable(getattr(family.family_topic_19, "gen_tests", None))
    assert callable(getattr(family.family_topic_19, "gen_negatives", None))


def test_topic_19_filter_blend_and_threshold_have_witnesses():
    import family_topic_19 as family

    assert family._topic_19_filter(3, 0) == (1,)
    assert family._topic_19_filter(8, 0) == (0,)
    assert family._topic_19_records(0) == ((1, 2), (2, 2))
    assert family._topic_19_tier2_quantities(3, 0) == (11, 2)
    assert family._topic_19_threshold_digits(0) == (0, (0,))


@pytest.mark.parametrize("complexity", range(4))
def test_topic_19_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_19 as family

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    tests = family.family_topic_19.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_19.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 5
    assert len(entries) == 5
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_19_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_19 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_19.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 5, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_19_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_19", "family_topic_19")

    assert [result["row_count"] for result in results] == [5] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
