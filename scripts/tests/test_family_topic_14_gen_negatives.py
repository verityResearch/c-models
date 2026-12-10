"""Verified mutation fan-out for interpreter topic 14."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_14_attaches_test_and_negative_generators():
    import family_topic_14 as family

    assert callable(getattr(family.family_topic_14, "gen_tests", None))
    assert callable(getattr(family.family_topic_14, "gen_negatives", None))


def test_topic_14_oracle_witnesses_boundaries_normalize_and_active_r2():
    import family_topic_14 as family

    assert family._STEP_INPUTS[0] == -2147483648
    assert family._STEP_INPUTS[-1] == 2147483647
    assert [family._oracle_topic_14(steps, 0, 1) for steps in (0, 1, 5)] == [
        0, 2, 3,
    ]
    assert family._tier2_program(0, *family._params(0))[-1] == (1, 2, 1)
    assert family._oracle_topic_14(5, 0, 2) == 3
    assert family._oracle_topic_14(6, 0, 2) == 4
    assert "R[0] + R[2] + peak" in family.family_topic_14(0, 2)["code"]


@pytest.mark.parametrize("complexity", range(4))
def test_topic_14_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_14 as family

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
    tests = family.family_topic_14.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_14.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 9
    assert len(entries) == 9
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_14_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_14 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_14.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_14_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_14", "family_topic_14")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
