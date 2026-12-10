"""Verified mutation fan-out for hash-table topic 05."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_05_attaches_test_and_negative_generators():
    import family_topic_05 as family

    assert callable(getattr(family.family_topic_05, "gen_tests", None))
    assert callable(getattr(family.family_topic_05, "gen_negatives", None))


def test_topic_05_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_05 as family

    assert family.SEEDS[0] == -2147483648
    assert family.SEEDS[-1] == 2147483647
    assert [family._oracle_topic_05(0, 0, tier) for tier in range(4)] == [8, 20, 8, 1015]
    assert [family._oracle_topic_05(-2147483648, 0, tier) for tier in range(4)] == [11, 29, 11, 1027]
    for idx in (0, 15, 127, 1023, 4095, 4999):
        for tier in range(4):
            assert len({family._oracle_topic_05(seed, idx, tier) for seed in family.SEEDS}) >= 2


def test_topic_05_capacity_lookup_and_chaining_costs_are_bounded():
    import family_topic_05 as family

    params = family._params(15)
    assert params["N"] == 9
    assert params["CAP"] == 11
    assert params["CAP"] >= params["N"] + 2
    for tier in range(3):
        code = family.family_topic_05(15, tier)["code"]
        assert "long lookups[" not in code
        assert "i < 9u ? keys[i]" in code
    code = family.family_topic_05(0, 3)["code"]
    assert code.count("malloc(") == 1
    assert "struct HNode_0 *node = &nodes[node_count++];" in code
    assert "One bucket pass" in code
    assert "free_chain_0" not in code


@pytest.mark.parametrize("complexity", range(4))
def test_topic_05_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_05 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_05.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_05.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_05_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_05 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_05.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_05_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_05", "family_topic_05")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
