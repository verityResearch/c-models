"""Verified mutation fan-out for atomic-ordering topic 62."""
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


def test_topic_62_attaches_test_and_negative_generators():
    import family_topic_62 as family

    assert callable(getattr(family.family_topic_62, "gen_tests", None))
    assert callable(getattr(family.family_topic_62, "gen_negatives", None))


def test_topic_62_oracle_witnesses_signed_bounds_lanes_and_tiers():
    import family_topic_62 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_62(seeds[0], 0, tier) for tier in range(4)] == [41, 9, 51, 2]
    assert [family._oracle_topic_62(seeds[1], 0, tier) for tier in range(4)] == [85, 49, 75, 34]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        tags = {
            value % 2
            for seed in current
            for value in family._topic_62_values(seed, idx, 2)
        }
        comparisons = set()
        for seed in current:
            values = family._topic_62_values(seed, idx, 3)
            threshold = sum(values) // len(values)
            comparisons.update(value <= threshold for value in values)
        assert tags == {0, 1}
        assert comparisons == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_62(seed, idx, tier) for seed in current}) >= 2


def test_topic_62_memory_orders_true_total_and_arena_contracts_are_bound():
    import family_topic_62 as family

    for tier in range(4):
        code = family.family_topic_62(0, tier)["code"]
        assert "memory_order_seq_cst" in code
        assert "memory_order_relaxed" in code
    tier3 = family.family_topic_62(0, 3)
    assert tier3["code"].count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[7]))" in tier3["code"]
    assert "head = &nodes[i];" in tier3["code"]
    assert "free(nodes);" in tier3["code"]
    assert "push_0" not in tier3["code"]
    assert "true bounded total" in tier3["instruction"]


def test_topic_62_missing_input_validation_is_defined_and_discriminating():
    import family_topic_62 as family

    for tier in range(4):
        seeds = family._seeds_for_idx(0)
        assert sum(
            family._oracle_topic_62_unvalidated(seed, 0, tier)
            != family._oracle_topic_62(seed, 0, tier)
            for seed in seeds
        ) == 7
        source = family.family_topic_62(0, tier)["code"]
        modulus = (97, 89, 83, 71)[tier]
        safe = family._c_floor_mod(0, modulus)
        unsafe = family._c_floor_mod(0, modulus, normalized=False)
        mutated = family._remove_topic_62_input_normalization(
            source, 0, modulus)
        assert source.count(safe) == 1
        assert safe not in mutated
        assert mutated.count(unsafe) == 1


def test_topic_62_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_62 as family

    for complexity in range(4):
        quad = family.family_topic_62(0, complexity)
        source = tmp_path / f"topic62_{complexity}.c"
        binary = tmp_path / f"topic62_{complexity}"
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
def test_topic_62_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_62 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_62.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_62.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    unvalidated = [
        family._oracle_topic_62_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_62_unvalidated(test.input, 0, complexity)
        != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "missing_input_validation",
    }


@pytest.mark.parametrize("complexity", range(4))
def test_topic_62_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_62 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_62.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 23, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "missing_input_validation": 1,
    }


def test_topic_62_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_62", "family_topic_62")

    assert [result["row_count"] for result in results] == [23] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "missing_input_validation": 1,
    }] * 4
