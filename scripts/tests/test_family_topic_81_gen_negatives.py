"""Verified mutation fan-out for format-string-safety topic 81."""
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


def test_topic_81_attaches_test_and_negative_generators():
    import family_topic_81 as family

    assert callable(getattr(family.family_topic_81, "gen_tests", None))
    assert callable(getattr(family.family_topic_81, "gen_negatives", None))


def test_topic_81_oracle_witnesses_all_scanner_and_risk_states():
    import family_topic_81 as family

    assert len(family._INPUTS) == 8
    assert [family._oracle_topic_81(value, 0, 0) for value in family._INPUTS] == [0, 0, 2, 1, 2, 1, 1, 4]
    assert [family._oracle_topic_81(value, 0, 3) for value in family._INPUTS] == [0, 0, 2, 5, 3, 7, 5, 4]
    covered = {
        state
        for value in family._INPUTS
        for state, reached in family._topic_81_branch_states(value).items()
        if reached
    }
    assert covered == {"plain", "escaped", "dangling", "ordinary", "n", "s", "x", "empty"}
    for idx in range(5000):
        for complexity in range(4):
            assert len({family._oracle_topic_81(value, idx, complexity) for value in family._INPUTS}) >= 2


def test_topic_81_dangling_percent_is_unsafe_and_prefix_is_bounded():
    import family_topic_81 as family

    assert family._scan_specs("trailing %") == [None]
    assert family._scan_specs("%%") == []
    assert family._scan_specs("a" * 254 + "%x") == [None]
    for complexity in range(4):
        code = family.family_topic_81(0, complexity)["code"]
        assert "255u" in code
    assert "including a malformed dangling '%'" in family.family_topic_81(0, 0)["instruction"]


def test_topic_81_input_validation_hook_ignores_only_dangling_percent():
    import family_topic_81 as family

    for complexity in range(4):
        code = family.family_topic_81(0, complexity)["code"]
        mutated = family._remove_topic_81_dangling_validation(
            code, 0, complexity)
        assert mutated != code
        for value in family._INPUTS:
            expected = family._oracle_topic_81(value, 0, complexity)
            buggy = family._oracle_topic_81_without_dangling_validation(
                value, 0, complexity)
            assert (buggy != expected) == (value == "trailing percent %")


def test_topic_81_sanitizer_and_arena_contracts_are_bound():
    import family_topic_81 as family

    level0 = family.family_topic_81(0, 0)["code"]
    assert "return count %" not in level0
    assert "while (count >= 97) count -= 97;" in level0
    level1 = family.family_topic_81(0, 1)["code"]
    assert "char buf[512];" in level1
    assert "out[w++] = '%';" in level1
    assert "static size_t scan_specs_0" in level1
    assert "original * 2" not in level1
    assert "size_t result = original + original + residual;" in level1
    level2 = family.family_topic_81(0, 2)["code"]
    assert "if (c == '\\0') return 7u;" in level2
    assert "unsigned score = 0u;" in level2
    assert "score = (score +" not in level2
    level3 = family.family_topic_81(0, 3)["code"]
    assert level3.count("malloc(") == 1
    assert "nodes[used].next = head;" in level3
    assert "head = &nodes[used++];" in level3
    assert "size_t sum = 0;" in level3
    assert "size_t count = 0;" in level3
    assert "sum += (size_t)cur->weight;" in level3
    assert "return (int)(sum / count);" in level3
    assert "(head->weight + rest) % m" not in level3
    assert "unsigned result = (unsigned)head->weight + rest;" in level3
    assert level3.count("free(nodes);") == 1
    assert "push_0" not in level3


def test_topic_81_all_levels_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_81 as family

    for complexity in range(4):
        quad = family.family_topic_81(0, complexity)
        source = tmp_path / f"topic81_{complexity}.c"
        binary = tmp_path / f"topic81_{complexity}"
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
def test_topic_81_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_81 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_81.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_81.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 9
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + [0])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_81_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_81 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_81.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_input_validation": 1}


def test_topic_81_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_81", "family_topic_81")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_input_validation": 1}] * 4
