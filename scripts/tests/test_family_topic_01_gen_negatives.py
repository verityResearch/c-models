"""Verified mutation fan-out for dynamic-allocation topic 01."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_01_attaches_test_and_negative_generators():
    import family_topic_01 as family

    assert callable(getattr(family.family_topic_01, "gen_tests", None))
    assert callable(getattr(family.family_topic_01, "gen_negatives", None))


def test_topic_01_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_01 as family

    assert family.SEEDS[0] == -2147483648
    assert family.SEEDS[-1] == 2147483647
    assert [family._oracle_topic_01(0, 0, tier) for tier in range(4)] == [0, 24, 11, 3]
    assert [family._oracle_topic_01(-2147483648, 0, tier) for tier in range(4)] == [6, 88, 16, 54]
    for idx in (0, 31, 255, 1023, 4999):
        for tier in range(4):
            assert len({family._oracle_topic_01(seed, idx, tier) for seed in family._seeds_for_idx(idx)}) >= 2


def test_topic_01_reduces_allocator_calls_and_keeps_contract_truthful():
    import family_topic_01 as family

    tier1 = family.family_topic_01(0, 1)
    assert tier1["code"].count("malloc(") == 2
    assert "struct Kept_0" in tier1["code"]
    assert "int *kv" not in tier1["code"]
    assert "int *ki" not in tier1["code"]
    tier2 = family.family_topic_01(0, 2)
    assert "original index of the largest value" in tier2["instruction"]
    tier3 = family.family_topic_01(0, 3)
    assert tier3["code"].count("malloc(") == 1
    assert tier3["code"].count("free(") == 1
    assert "&nodes[i]" in tier3["code"]


@pytest.mark.parametrize("complexity", range(4))
def test_topic_01_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_01 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_01.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_01.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_01_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_01 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_01.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_01_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_01", "family_topic_01")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
