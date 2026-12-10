"""Verified mutation fan-out for definedness-classifier topic 41."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_41_attaches_test_and_negative_generators():
    import family_topic_41 as family

    assert callable(getattr(family.family_topic_41, "gen_tests", None))
    assert callable(getattr(family.family_topic_41, "gen_negatives", None))


def test_topic_41_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_41 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[0] == -2147483648
    assert seeds[1] == 2147483647
    assert len(seeds) == 8
    assert [family._oracle_topic_41(0, 0, tier) for tier in range(4)] == [2, 102, 110, 2007]
    assert [family._oracle_topic_41(-2147483648, 0, tier) for tier in range(4)] == [16, 112, 230, 2021]
    for idx in (0, 31, 255, 1023, 4999):
        for tier in range(4):
            assert len({family._oracle_topic_41(seed, idx, tier) for seed in family._seeds_for_idx(idx)}) >= 2


def test_topic_41_binds_classifier_domain_and_real_prepass():
    import family_topic_41 as family

    assert "preconditions nonnegative shift operands" in family.__doc__
    tier1 = family.family_topic_41(0, 1)["code"]
    assert tier1.count("for (size_t i = 0; i < n; ++i)") == 2
    assert "struct Descriptor_0 descriptors[5]" in tier1
    assert "True pre-pass" in tier1
    tier3 = family.family_topic_41(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert tier3.count("free(") == 1
    assert "&nodes[i]" in tier3
    assert "free_list_" not in tier3


@pytest.mark.parametrize("complexity", range(4))
def test_topic_41_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_41 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_41.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_41.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_41_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_41 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_41.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_41_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_41", "family_topic_41")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
