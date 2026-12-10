"""Verified mutation fan-out for pointer-arithmetic topic 08."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_08_attaches_test_and_negative_generators():
    import family_topic_08 as family

    assert callable(getattr(family.family_topic_08, "gen_tests", None))
    assert callable(getattr(family.family_topic_08, "gen_negatives", None))


def test_topic_08_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_08 as family

    assert family._topic_08_inputs(0)[0] == -2147483648
    assert family._topic_08_inputs(0)[-1] == 2147483647
    assert [family._oracle_topic_08(0, 0, tier) for tier in range(4)] == [14, 14, 17, 28]
    assert [family._oracle_topic_08(-2147483648, 0, tier) for tier in range(4)] == [14, 23, 13, 14]


def test_topic_08_no_fabricated_assert_and_one_list_allocation():
    import family_topic_08 as family

    for tier in range(4):
        quad = family.family_topic_08(0, tier)
        tests = family.family_topic_08.gen_tests(0, tier)
        assert quad["testbench"].count("    assert(") == len(tests) == 8
        assert len({test.expected for test in tests}) >= 2
    code = family.family_topic_08(0, 3)["code"]
    assert code.count("malloc(") == 1
    assert "struct Node_0 *node = &nodes[k];" in code
    assert "free_list_0" not in code


@pytest.mark.parametrize("complexity", range(4))
def test_topic_08_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_08 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_08.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_08.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_08_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_08 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_08.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_08_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_08", "family_topic_08")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
