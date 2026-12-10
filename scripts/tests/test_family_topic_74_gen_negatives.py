"""Verified mutation fan-out for conditional-portability topic 74."""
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


def test_topic_74_attaches_test_and_negative_generators():
    import family_topic_74 as family

    assert callable(getattr(family.family_topic_74, "gen_tests", None))
    assert callable(getattr(family.family_topic_74, "gen_negatives", None))


def test_topic_74_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_74 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_74(seeds[0], 0, tier) for tier in range(4)] == [7, 0, 29, 19]
    assert [family._oracle_topic_74(seeds[1], 0, tier) for tier in range(4)] == [37, 36, 24, 24]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_74_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_74(seed, idx, tier) for seed in current}) >= 2


def test_topic_74_seed_binding_portability_and_arena_contracts_are_bound():
    import family_topic_74 as family

    tier0 = family.family_topic_74(31, 0)["code"]
    assert "#ifdef __BYTE_ORDER__" in tier0
    assert "acc = cap_reduce_31(acc + seed_mod);" in tier0
    assert "unsigned word_cursor = seed_mod + 9u;" in tier0
    assert "(int)i *" not in tier0
    tier1 = family.family_topic_74(0, 1)["code"]
    assert "while (word >= 3u) word -= 3u;" in tier1
    assert "return word != 0u;" in tier1
    tier2 = family.family_topic_74(0, 2)["code"]
    assert "if (recs[i].raw > 20) { ++over; }" in tier2
    tier3 = family.family_topic_74(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct Node_0[5]))" in tier3
    assert "struct Node_0 *node = &arena[i];" in tier3
    assert "push_0" not in tier3
    assert "free(arena);" in tier3


def test_topic_74_missing_input_validation_is_defined_and_discriminating():
    import family_topic_74 as family

    expected_differences = (1, 1, 1, 1)
    seeds = family._seeds_for_idx(0)
    assert seeds[0] == -2147483648
    for tier, expected in enumerate(expected_differences):
        assert sum(
            family._oracle_topic_74_unvalidated(seed, 0, tier)
            != family._oracle_topic_74(seed, 0, tier)
            for seed in seeds
        ) == expected
        source = family.family_topic_74(0, tier)["code"]
        mutated = family._remove_topic_74_input_normalization(source, 0)
        assert "if (value < 0 && rem != 0u)" in source
        assert "if (value < 0 && rem != 0u)" not in mutated
        assert "if (value < 0) return 0u;" in mutated
        assert "return cap_reduce_full_0((unsigned)value);" in mutated
        assert source.count("static unsigned cap_norm_0(int value)") == 1
        assert mutated.count("static unsigned cap_norm_0(int value)") == 1


def test_topic_74_witness_selector_exposes_validation_across_all_indices():
    import family_topic_74 as family

    for idx in range(5000):
        seeds = family._seeds_for_idx(idx)
        assert len(seeds) == 8
        for tier in range(4):
            assert any(
                family._oracle_topic_74_unvalidated(seed, idx, tier)
                != family._oracle_topic_74(seed, idx, tier)
                for seed in seeds
            )


def test_topic_74_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_74 as family

    for complexity in range(4):
        quad = family.family_topic_74(0, complexity)
        source = tmp_path / f"topic74_{complexity}.c"
        binary = tmp_path / f"topic74_{complexity}"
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
def test_topic_74_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_74 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_74.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_74.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    unvalidated = [
        family._oracle_topic_74_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_74_unvalidated(
            test.input, 0, complexity) != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_74_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_74 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_74.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_74.gen_tests(idx=0, complexity=complexity)
    assert len(entries) == (17, 16, 17, 16)[complexity], telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_input_validation": 1}


def test_topic_74_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_74", "family_topic_74")

    assert [result["row_count"] for result in results] == [17, 16, 17, 16]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_input_validation": 1}] * 4
