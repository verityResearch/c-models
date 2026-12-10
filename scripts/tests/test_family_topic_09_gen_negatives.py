"""Verified mutation fan-out for callback topic 09."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_09_attaches_test_and_negative_generators():
    import family_topic_09 as family

    assert callable(getattr(family.family_topic_09, "gen_tests", None))
    assert callable(getattr(family.family_topic_09, "gen_negatives", None))


def test_topic_09_oracle_witnesses_unsigned_bounds_and_distinct_tiers():
    import family_topic_09 as family

    assert family._SELECTORS[-1] == 4294967295
    assert family._PAIR_SELECTORS[-1] == (4294967295, 4294967295)
    assert [family._oracle_topic_09(3, 0, tier, 0) for tier in (0, 1, 3)] == [
        11, 3, 28,
    ]
    assert family._oracle_topic_09(0, 0, 2, 0) == 22
    assert family._oracle_topic_09(4294967295, 0, 2, 4294967295) == 10


def test_topic_09_tag_weights_fused_pass_and_contiguous_pipeline():
    import family_topic_09 as family

    tier2 = family.family_topic_09(0, 2)["code"]
    assert "int a = tsum * chosen.tag;" in tier2
    assert "int a = tsum + chosen.tag;" not in tier2
    assert tier2.count("for (size_t i = 0;") == 1
    tier3 = family.family_topic_09(0, 3)["code"]
    assert tier3.count("malloc(") == 2
    assert "pipe[0].next = &pipe[1];" in tier3
    assert "pipe[2].next = NULL;" in tier3
    assert "push_stage_0" not in tier3


@pytest.mark.parametrize("complexity", range(4))
def test_topic_09_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_09 as family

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
    tests = family.family_topic_09.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_09.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 8
    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_09_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_09 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_09.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_09_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_09", "family_topic_09")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
