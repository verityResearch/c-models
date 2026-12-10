"""Verified mutation fan-out for K&R-modernization topic 13."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_13_attaches_test_and_negative_generators():
    import family_topic_13 as family

    assert callable(getattr(family.family_topic_13, "gen_tests", None))
    assert callable(getattr(family.family_topic_13, "gen_negatives", None))


def test_topic_13_oracle_witnesses_unsigned_bounds_and_sparse_fast_path():
    import family_topic_13 as family

    assert family._SEEDS[0] == 0
    assert family._SEEDS[-1] == 4294967295
    assert family._kr_bitcount(0) == 0
    assert family._kr_bitcount(family._WORD_MASK) == family._WORD_BITS
    sparse = 1 << (family._WORD_BITS - 1)
    assert family._kr_bitcount(sparse) == 1
    assert sparse.bit_length() == family._WORD_BITS
    for complexity in range(4):
        assert isinstance(family._oracle_topic_13(4294967295, 0, complexity), int)
    code = family.family_topic_13(0, 0)["code"]
    assert "x &= x - 1u;" in code
    assert "x >>= 1" not in code


@pytest.mark.parametrize("complexity", range(4))
def test_topic_13_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_13 as family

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
    tests = family.family_topic_13.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_13.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 7
    assert len(entries) == 7
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_13_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_13 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_13.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 7, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_13_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_13", "family_topic_13")

    assert [result["row_count"] for result in results] == [7] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
