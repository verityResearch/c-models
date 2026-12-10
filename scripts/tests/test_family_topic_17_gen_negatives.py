"""Verified mutation fan-out for X-Macro topic 17."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_17_attaches_test_and_negative_generators():
    import family_topic_17 as family

    assert callable(getattr(family.family_topic_17, "gen_tests", None))
    assert callable(getattr(family.family_topic_17, "gen_negatives", None))


def test_topic_17_oracle_witnesses_aggregates_and_missing_sentinels():
    import family_topic_17 as family

    assert [family._oracle_topic_17(0, 0, tier) for tier in range(4)] == [
        4, 52, 176, 118,
    ]
    assert [family._oracle_topic_17(-1, 0, tier) for tier in range(4)] == [
        -1, -1, -1, -1,
    ]
    assert [family._oracle_topic_17(0, 3, tier) for tier in range(4)] == [
        1, 55, 245, 121,
    ]
    assert [family._oracle_topic_17(-1, 3, tier) for tier in range(4)] == [
        0, 0, 0, 0,
    ]


@pytest.mark.parametrize("complexity", range(4))
def test_topic_17_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_17 as family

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
    tests = family.family_topic_17.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_17.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 6
    assert len(entries) == 6
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("idx", [0, 3])
@pytest.mark.parametrize("complexity", range(4))
def test_topic_17_real_gcc_parity_emits(monkeypatch, idx, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_17 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_17.gen_negatives(
        idx=idx, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 6, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_17_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_17", "family_topic_17")

    assert [result["row_count"] for result in results] == [6] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
