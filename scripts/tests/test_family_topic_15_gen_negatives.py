"""Verified mutation fan-out for logical-rot topic 15."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_15_attaches_test_and_negative_generators():
    import family_topic_15 as family

    assert callable(getattr(family.family_topic_15, "gen_tests", None))
    assert callable(getattr(family.family_topic_15, "gen_negatives", None))


def test_topic_15_oracle_witnesses_kinds_boundaries_and_severity():
    import family_topic_15 as family

    assert set(family._topic_15_kinds(0)) == {0, 1, 2}
    cutoffs = family._ledger(0)[-1]
    assert cutoffs == (-2147483648, 2001, 2147483647)
    assert [family._oracle_topic_15(cutoff, 0, 0) for cutoff in cutoffs] == [
        3, 2, 0,
    ]
    assert [family._oracle_topic_15(cutoff, 0, 2) for cutoff in cutoffs] == [
        66, 43, 0,
    ]
    assert "list_max_version_" not in family.family_topic_15(0, 3)["code"]


@pytest.mark.parametrize("complexity", range(4))
def test_topic_15_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_15 as family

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
    tests = family.family_topic_15.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_15.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 3
    assert len(entries) == 3
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_15_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_15 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_15.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 3, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_15_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_15", "family_topic_15")

    assert [result["row_count"] for result in results] == [3] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
