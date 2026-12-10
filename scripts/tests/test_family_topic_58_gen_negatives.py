"""Verified mutation fan-out for endianness-conversion topic 58."""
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


def test_topic_58_attaches_test_and_negative_generators():
    import family_topic_58 as family

    assert callable(getattr(family.family_topic_58, "gen_tests", None))
    assert callable(getattr(family.family_topic_58, "gen_negatives", None))


def test_topic_58_oracle_witnesses_signed_bounds_palindromes_and_filter():
    import family_topic_58 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_58(seeds[0], 0, tier) for tier in range(4)] == [2823, 4623, 2829, 256]
    assert [family._oracle_topic_58(seeds[1], 0, tier) for tier in range(4)] == [1022, 3081, 1280, 3337]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        palindrome_outcomes = []
        threshold_outcomes = []
        for seed in current:
            words = family._topic_58_words(seed, idx)
            palindrome_outcomes.extend(word == family._topic_58_bswap(word) for word in words)
            swapped = [family._topic_58_bswap(word) for word in words]
            threshold = sum(value & 0xFF for value in swapped) // len(swapped)
            threshold_outcomes.extend((value & 0xFF) <= threshold for value in swapped)
        assert set(palindrome_outcomes) == {False, True}
        assert set(threshold_outcomes) == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_58(seed, idx, tier) for seed in current}) >= 2


def test_topic_58_palindrome_stack_and_arena_contracts_are_bound():
    import family_topic_58 as family

    tier1 = family.family_topic_58(0, 1)["code"]
    assert "while (phase17 >= 17u) phase17 -= 17u;" in tier1
    assert "if (phase17 == 0u) { b2 = b1; b3 = b0; }" in tier1
    assert "uint32_t words[4];" in tier1
    assert "int palin[4];" in tier1
    assert "malloc(" not in tier1
    tier3 = family.family_topic_58(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[4]))" in tier3
    assert "head = &nodes[i];" in tier3
    assert "free(nodes);" in tier3
    assert "push_0" not in tier3


def test_topic_58_uses_unsigned_power_of_two_reduction_surfaces():
    import family_topic_58 as family

    for tier in range(4):
        source = family.family_topic_58(0, tier)["code"]
        assert "(unsigned int)seed" in source
        assert "& 0xFFu" in source
        assert "% 9973u" not in source
        assert "& 8191u" in source


def test_topic_58_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_58 as family

    for complexity in range(4):
        quad = family.family_topic_58(0, complexity)
        source = tmp_path / f"topic58_{complexity}.c"
        binary = tmp_path / f"topic58_{complexity}"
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
def test_topic_58_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_58 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_58.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_58.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    narrowed = [test.expected & 0xFF for test in tests
                if (test.expected & 0xFF) != test.expected]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + narrowed)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_58_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_58 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_58.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_rows = [19, 24, 24, 24][complexity]
    assert len(entries) == expected_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1, "type_unsafe_cast": 1}


def test_topic_58_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_58", "family_topic_58")

    assert [result["row_count"] for result in results] == [19, 24, 24, 24]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "type_unsafe_cast": 1}] * 4
