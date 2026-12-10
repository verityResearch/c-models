"""Verified mutation fan-out for matrix-pointer topic 11."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_11_attaches_test_and_negative_generators():
    import family_topic_11 as family

    assert callable(getattr(family.family_topic_11, "gen_tests", None))
    assert callable(getattr(family.family_topic_11, "gen_negatives", None))


def test_topic_11_oracle_witnesses_signed_bounds_and_distinct_tiers():
    import family_topic_11 as family

    assert family._SEEDS[0] == -2147483648
    assert family._SEEDS[-1] == 2147483647
    assert [family._oracle_topic_11(3, 0, tier) for tier in range(4)] == [
        23, 36, 31, 25,
    ]
    assert [
        family._oracle_topic_11(-2147483648, 0, tier)
        for tier in range(4)
    ] == [4, 0, 38, 0]


def test_topic_11_transpose_is_load_bearing_and_seed_base_is_hoisted():
    import family_topic_11 as family

    rows, cols, _mul, _add, mod = family._params(0)
    matrix = [
        [family._elem_topic_11(3, i, j, 0) for j in range(cols)]
        for i in range(rows)
    ]
    weighted_rows = sum(
        (i + 1) * (sum(row) % mod) for i, row in enumerate(matrix)
    ) % mod
    weighted_cols = sum(
        (j + 1) * (sum(matrix[i][j] for i in range(rows)) % mod)
        for j in range(cols)
    ) % mod
    assert weighted_rows != weighted_cols
    assert family._oracle_topic_11(3, 0, 1) == (
        weighted_rows + weighted_cols
    ) % mod
    for complexity in range(4):
        code = family.family_topic_11(0, complexity)["code"]
        assert code.count("int base = ((seed %") == 1


@pytest.mark.parametrize("complexity", range(4))
def test_topic_11_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_11 as family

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
    tests = family.family_topic_11.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_11.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 8
    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_11_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_11 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_11.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_11_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_11", "family_topic_11")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
