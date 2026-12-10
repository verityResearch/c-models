"""Verified mutation fan-out for graph topic 07."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_07_attaches_test_and_negative_generators():
    import family_topic_07 as family

    assert callable(getattr(family.family_topic_07, "gen_tests", None))
    assert callable(getattr(family.family_topic_07, "gen_negatives", None))


def test_topic_07_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_07 as family

    assert family.SEEDS[0] == -2147483648
    assert family.SEEDS[-1] == 2147483647
    assert [family._oracle_topic_07(0, 0, tier) for tier in range(4)] == [4, 12, 6, 3]
    assert [family._oracle_topic_07(-2147483648, 0, tier) for tier in range(4)] == [6, 6, 14, 8]
    for idx in (8, 15, 20, 66, 90, 160):
        for tier in range(4):
            assert len({family._oracle_topic_07(seed, idx, tier) for seed in family.SEEDS}) >= 2


def test_topic_07_contiguous_graph_storage_and_single_build_pass():
    import family_topic_07 as family

    tier1 = family.family_topic_07(0, 1)["code"]
    assert tier1.count("calloc(") == 1
    assert "int *deg = storage + V * V;" in tier1
    for tier in (2, 3):
        code = family.family_topic_07(0, tier)["code"]
        assert code.count("edge_0(seed, u, w)") == 1
        assert "lists[u].to = edges + u * V;" in code
        assert "free_adj_0(lists, edges);" in code


@pytest.mark.parametrize("complexity", range(4))
def test_topic_07_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_07 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_07.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_07.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_07_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_07 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_07.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_07_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_07", "family_topic_07")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
