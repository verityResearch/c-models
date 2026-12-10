"""Verified mutation fan-out for CAS-mutex topic 63."""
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


def test_topic_63_attaches_test_and_negative_generators():
    import family_topic_63 as family

    assert callable(getattr(family.family_topic_63, "gen_tests", None))
    assert callable(getattr(family.family_topic_63, "gen_negatives", None))


def test_topic_63_oracle_witnesses_signed_bounds_classifier_and_tiers():
    import family_topic_63 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_63(seeds[0], 0, tier) for tier in range(4)] == [12, 1, 8, 1]
    assert [family._oracle_topic_63(seeds[1], 0, tier) for tier in range(4)] == [12, 1, 8, 1]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        active = {
            value % 3 != 0
            for seed in current
            for value in family._topic_63_values(seed, idx)
        }
        assert active == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_63(seed, idx, tier) for seed in current}) >= 2


def test_topic_63_explicit_order_contention_and_heap_contracts_are_bound():
    import family_topic_63 as family

    for tier in range(4):
        code = family.family_topic_63(0, tier)["code"]
        assert "atomic_compare_exchange_strong_explicit(" in code
        assert "memory_order_acquire, memory_order_relaxed" in code
        assert "atomic_store_explicit(lock, 0, memory_order_release)" in code
    tier3 = family.family_topic_63(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "int *events = malloc(sizeof(int[6]));" in tier3
    assert "if (!try_lock_0(&lock))" in tier3
    assert "++contended;" in tier3
    assert "free(events);" in tier3


def test_topic_63_missing_input_hook_removes_only_floor_mod_normalization():
    import family_topic_63 as family

    code = family.family_topic_63(0, 0)["code"]
    safe = family._c_seed_init(17)
    unsafe = family._c_seed_init(17, normalized=False)
    mutated = family._remove_topic_63_input_normalization(code, 17)
    assert code.count(safe) == 1
    assert safe not in mutated
    assert mutated.count(unsafe) == 1
    assert family._oracle_topic_63_unvalidated(-64, 0, 0) != family._oracle_topic_63(-64, 0, 0)
    assert family._oracle_topic_63_unvalidated(64, 0, 0) == family._oracle_topic_63(64, 0, 0)


def test_topic_63_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_63 as family

    for complexity in range(4):
        quad = family.family_topic_63(0, complexity)
        source = tmp_path / f"topic63_{complexity}.c"
        binary = tmp_path / f"topic63_{complexity}"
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
def test_topic_63_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_63 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_63.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_63.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    unvalidated = [
        family._oracle_topic_63_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_63_unvalidated(test.input, 0, complexity)
        != test.expected]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_63_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_63 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_63.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_63.gen_tests(idx=0, complexity=complexity)
    expected_rows = (
        8 + sum(test.expected != 0 for test in tests)
        + sum(family._oracle_topic_63_unvalidated(test.input, 0, complexity)
              != test.expected for test in tests))
    assert len(entries) == expected_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_input_validation": 1}


def test_topic_63_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_63", "family_topic_63")

    assert [result["row_count"] for result in results] == [21, 23, 23, 18]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_input_validation": 1}] * 4
