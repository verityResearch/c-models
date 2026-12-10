"""Verified mutation fan-out for refactor-parity topic 16."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_16_attaches_test_and_negative_generators():
    import family_topic_16 as family

    assert callable(getattr(family.family_topic_16, "gen_tests", None))
    assert callable(getattr(family.family_topic_16, "gen_negatives", None))


def test_topic_16_oracle_witnesses_boundaries_channels_and_reversal():
    import family_topic_16 as family

    assert family._topic_16_values(-2147483648, 0) == (32, 33, 34, 35, 36)
    assert family._topic_16_values(2147483647, 0) == (7, 8, 9, 10, 11)
    assert family._topic_16_channels(3, 0) == (39, 5)
    assert [family._oracle_topic_16(3, 0, tier) for tier in range(4)] == [
        39, 30, 4, 31,
    ]
    assert family._oracle_topic_16(3, 0, 0) != family._oracle_topic_16(3, 0, 3)


@pytest.mark.parametrize("complexity", range(4))
def test_topic_16_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_16 as family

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
    tests = family.family_topic_16.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_16.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 8
    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_16_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_16 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_16.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_16_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_16", "family_topic_16")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
