"""Verified mutation fan-out for fast-bitshift topic 60."""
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


def test_topic_60_attaches_test_and_negative_generators():
    import family_topic_60 as family

    assert callable(getattr(family.family_topic_60, "gen_tests", None))
    assert callable(getattr(family.family_topic_60, "gen_negatives", None))


def test_topic_60_oracle_witnesses_signed_bounds_filters_and_tiers():
    import family_topic_60 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_60(seeds[0], 0, tier) for tier in range(4)] == [10, 5, 411, 7]
    assert [family._oracle_topic_60(seeds[1], 0, tier) for tier in range(4)] == [14, 5, 41, 4]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        popcount_outcomes = []
        selector_outcomes = []
        for seed in current:
            values = family._topic_60_values(seed, idx)
            popcount_outcomes.extend((family._popcount(value) & 1) == 0 for value in values)
            scaled = [((value << 2) + value) & 0xFF for value in values]
            seen = 0
            for value in scaled:
                seen |= value
            selector = seen & family._topic_60_selector_mask()
            selector_outcomes.extend(bool(value & selector) for value in scaled)
        assert set(popcount_outcomes) == {False, True}
        assert set(selector_outcomes) == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_60(seed, idx, tier) for seed in current}) >= 2
        assert any(
            family._oracle_topic_60(seed, idx, 0)
            != family._oracle_topic_60_unvalidated(seed, idx, 0)
            for seed in current
        )


def test_topic_60_selector_and_arena_contracts_are_bound():
    import family_topic_60 as family

    tier3 = family.family_topic_60(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[5]))" in tier3
    assert "head = &nodes[i];" in tier3
    assert "seen &= 0x55u" in tier3
    assert "free(nodes);" in tier3
    assert "push_0" not in tier3


def test_topic_60_binds_unsigned_floor_mod_and_value_reduction():
    import family_topic_60 as family

    safe = family._c_floor_mod(0, 65)
    unsafe = family._c_floor_mod(0, 65, normalized=False)
    for tier in range(4):
        source = family.family_topic_60(0, tier)["code"]
        assert source.count(safe) == 1
        assert "unsigned int m = floor_mod_0(seed);" in source
        assert "while (v >= 65u) v -= 65u;" in source
        mutated = family._remove_floor_mod_normalization(source, 0, 65)
        assert safe not in mutated
        assert mutated.count(unsafe) == 1


def test_topic_60_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_60 as family

    for complexity in range(4):
        quad = family.family_topic_60(0, complexity)
        source = tmp_path / f"topic60_{complexity}.c"
        binary = tmp_path / f"topic60_{complexity}"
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
def test_topic_60_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_60 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_60.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_60.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    unvalidated = [
        family._oracle_topic_60_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_60_unvalidated(test.input, 0, complexity)
        != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + unvalidated)
    expected_modes = {"off_by_one", "wrong_arithmetic_op"}
    if unvalidated:
        expected_modes.add("missing_input_validation")
    assert {entry["spec_failure_mode"] for entry in entries} == expected_modes


@pytest.mark.parametrize("complexity", range(4))
def test_topic_60_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_60 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_60.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_rows = [17, 20, 23, 18][complexity]
    expected_modes = {
        "missing_input_validation": 1,
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
    }
    assert len(entries) == expected_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == expected_modes


def test_topic_60_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_60", "family_topic_60")

    assert [result["row_count"] for result in results] == [17, 20, 23, 18]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "missing_input_validation": 1},
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "missing_input_validation": 1},
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "missing_input_validation": 1},
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "missing_input_validation": 1},
    ]
