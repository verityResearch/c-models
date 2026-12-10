"""Verified mutation fan-out for horizontal-reduction topic 78."""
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


def test_topic_78_attaches_test_and_negative_generators():
    import family_topic_78 as family

    assert callable(getattr(family.family_topic_78, "gen_tests", None))
    assert callable(getattr(family.family_topic_78, "gen_negatives", None))


def test_topic_78_oracle_witnesses_int_bounds_branches_and_levels():
    import family_topic_78 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_78(seeds[0], 0, level) for level in range(4)] == [1835015, 1441796, 101253256, 1114891]
    assert [family._oracle_topic_78(seeds[1], 0, level) for level in range(4)] == [2359311, 1441796, 92979343, 524803]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for level, states in enumerate(family._topic_78_branch_states(seed, idx)):
                combined[level].update(states)
        assert combined == [{False, True}] * 4
        for level in range(4):
            assert len({family._oracle_topic_78(seed, idx, level) for seed in current}) >= 2


def test_topic_78_reduction_and_packing_contracts_are_bound():
    import family_topic_78 as family

    level0 = family.family_topic_78(0, 0)["code"]
    assert "unsigned hsum = hreduce_0(reg, 8U, &hmin, &hmax)" in level0
    level1 = family.family_topic_78(0, 1)["code"]
    assert "saturate_0(reg, 8U, 4)" in level1
    level2 = family.family_topic_78(0, 2)["code"]
    assert "seed + 1" not in level2
    assert "hred_reduce_0(base_b + 1U + 0U)" in level2
    assert "((hmin & 0x7FU) << 7U)" in level2
    assert "((hsum & 0x1FFU) << 14U)" in level2
    assert "((weighted & 0x7FU) << 23U)" in level2
    level3 = family.family_topic_78(0, 3)["code"]
    assert level3.count("malloc(") == 2
    assert "return hred_reduce_0(s + mx);" in level3
    assert level3.count("free(tile);") == 2
    assert level3.count("free(partials);") == 1


def test_topic_78_emits_min_safe_unsigned_reduction_arithmetic():
    import family_topic_78 as family

    for complexity in range(4):
        code = family.family_topic_78(0, complexity)["code"]
        assert "seed %" not in code
        assert "hred_norm_0(seed)" in code
        assert "unsigned packed" in code
        assert code.count("return (int)packed;") == 1


def test_topic_78_type_cast_hook_narrows_only_the_packed_result():
    import family_topic_78 as family

    for complexity in range(4):
        code = family.family_topic_78(0, complexity)["code"]
        mutated = family._narrow_topic_78_packed_result(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count("(int)(unsigned short)packed") == 1
        for seed in family._seeds_for_idx(0):
            expected = family._oracle_topic_78(seed, 0, complexity)
            narrowed = family._oracle_topic_78_narrow_packed_result(
                seed, 0, complexity)
            assert narrowed == (expected & 0xFFFF)
            assert narrowed != expected
    with pytest.raises(ValueError, match="exactly one packed return"):
        family._narrow_topic_78_packed_result(
            "int f_0(int seed) { return seed; }\n", 0, 0)


def test_topic_78_all_levels_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_78 as family

    for complexity in range(4):
        quad = family.family_topic_78(0, complexity)
        source = tmp_path / f"topic78_{complexity}.c"
        binary = tmp_path / f"topic78_{complexity}"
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
def test_topic_78_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_78 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_78.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_78.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 16
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert [entry["expected"] for entry in entries[8:]] == [
        family._oracle_topic_78_narrow_packed_result(
            test.input, 0, complexity) for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_78_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_78 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_78.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "type_unsafe_cast": 1}


def test_topic_78_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_78", "family_topic_78")

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "type_unsafe_cast": 1}] * 4
