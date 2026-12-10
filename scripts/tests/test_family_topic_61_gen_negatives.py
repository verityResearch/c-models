"""Verified mutation fan-out for masking-and-flags topic 61."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_61_attaches_test_and_negative_generators():
    import family_topic_61 as family

    assert callable(getattr(family.family_topic_61, "gen_tests", None))
    assert callable(getattr(family.family_topic_61, "gen_negatives", None))


def test_topic_61_oracle_witnesses_unsigned_bounds_filters_and_tiers():
    import family_topic_61 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (0, 4294967295)
    assert len(seeds) == 8
    assert [family._oracle_topic_61(seeds[0], 0, tier) for tier in range(4)] == [10, 4, 12, 10]
    assert [family._oracle_topic_61(seeds[1], 0, tier) for tier in range(4)] == [38, 4, 100, 94]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        parity_outcomes = {
            family._popcount(word & 0xF) % 2 == 1
            for seed in current
            for word in family._topic_61_words(seed, idx)
        }
        assert parity_outcomes == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_61(seed, idx, tier) for seed in current}) >= 2


def test_topic_61_seed_bit_and_arena_contracts_are_bound():
    import family_topic_61 as family

    for idx in (0, 31, 255, 1023, 4999):
        _, set_mask, clear_mask, *_ = family._topic_61_params(idx)
        assert set_mask & 0x8 == 0
        assert clear_mask & 0x8 == 0
        assert set_mask & 0x100
        assert clear_mask & 0x200
    tier3 = family.family_topic_61(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[4]))" in tier3
    assert "head = &nodes[i];" in tier3
    assert "free(nodes);" in tier3
    assert "push_0" not in tier3


def test_topic_61_uses_non_remainder_parity_and_unsigned_scale():
    import family_topic_61 as family

    tier1 = family.family_topic_61(0, 1)["code"]
    assert "(popcount_0(w & 0xFu) & 1) != 0" in tier1
    assert "popcount_0(w & 0xFu) % 2" not in tier1
    tier2 = family.family_topic_61(0, 2)["code"]
    assert "(unsigned int)max_run * 3u" in tier2


def test_topic_61_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_61 as family

    for complexity in range(4):
        quad = family.family_topic_61(0, complexity)
        source = tmp_path / f"topic61_{complexity}.c"
        binary = tmp_path / f"topic61_{complexity}"
        source.write_text(quad["code"] + "\n" + quad["testbench"], encoding="utf-8")
        compiled = subprocess.run(
            [
                "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-fanalyzer", "-O1", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", str(source), "-o", str(binary),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        executed = subprocess.run(
            [str(binary)], capture_output=True, text=True, timeout=15,
            check=False, env=env,
        )
        assert executed.returncode == 0, executed.stdout + executed.stderr


@pytest.mark.parametrize("complexity", range(4))
def test_topic_61_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_61 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_61.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_61.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests] + doubled
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one", "wrong_arithmetic_op"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_61_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_61 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_61.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_61.gen_tests(idx=0, complexity=complexity)
    assert len(entries) == 8 + sum(test.expected != 0 for test in tests), telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1, "wrong_arithmetic_op": 1}


def test_topic_61_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_61", "family_topic_61")

    assert [result["row_count"] for result in results] == [16, 15, 16, 16]
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1, "wrong_arithmetic_op": 1}] * 4
