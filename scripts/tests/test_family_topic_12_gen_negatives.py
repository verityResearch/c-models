"""Verified mutation fan-out for double-pointer topic 12."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_12_attaches_test_and_negative_generators():
    import family_topic_12 as family

    assert callable(getattr(family.family_topic_12, "gen_tests", None))
    assert callable(getattr(family.family_topic_12, "gen_negatives", None))


def test_topic_12_oracle_witnesses_signed_boundaries_and_tier_shapes():
    import family_topic_12 as family

    assert family._INPUTS[-4:] == (
        (-2147483648, 2147483647),
        (2147483647, -2147483648),
        (-2147483648, -2147483648),
        (2147483647, 2147483647),
    )
    assert [family._oracle_topic_12(3, 5, 0, tier) for tier in range(4)] == [
        13, 14, 8, 17,
    ]
    assert [
        family._oracle_topic_12(-2147483648, 2147483647, 0, tier)
        for tier in range(4)
    ] == [0, 0, 12, 6]


def test_topic_12_tier2_uses_one_cell_slab_behind_row_table():
    import family_topic_12 as family

    code = family.family_topic_12(0, 2)["code"]
    assert code.count("malloc(") == 2
    assert "table[r] = cells + r * rowlen;" in code
    assert "free(cells);" in code
    assert "free(table[r])" not in code


@pytest.mark.parametrize("complexity", range(4))
def test_topic_12_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_12 as family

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
    tests = family.family_topic_12.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_12.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 8
    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_12_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_12 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_12.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_12_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_12", "family_topic_12")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
