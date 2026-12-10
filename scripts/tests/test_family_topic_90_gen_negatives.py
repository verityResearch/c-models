"""Verified mutation fan-out for signed-overflow cartography topic 90."""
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


def test_topic_90_attaches_test_and_negative_generators():
    import family_topic_90 as family

    assert callable(getattr(family.family_topic_90, "gen_tests", None))
    assert callable(getattr(family.family_topic_90, "gen_negatives", None))


def test_topic_90_witnesses_cover_exact_residues_states_and_all_tiers():
    import family_topic_90 as family

    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 2, 0, 1, 3, 4, 5)
    assert [
        [family._oracle_topic_90(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[15, 11, 15, 5], [15, 11, 15, 5]]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod = family._level_params(idx)[1]
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_90_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_90_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_90(seed, idx, level) for seed in current}) >= 2


def test_topic_90_exact_width_contract_and_single_node_arena():
    import family_topic_90 as family

    for complexity in range(4):
        code = family.family_topic_90(0, complexity)["code"]
        assert "_Static_assert(INT_MAX == 2147483647" in code
        assert "_Static_assert(UINT_MAX == UINT32_MAX" in code
        assert "uint32_t wrap" in code
        assert "return increment > distance;" in code
    level2 = family.family_topic_90(0, 2)["code"]
    assert "unsigned b_magnitude;" in level2
    assert "unsigned b_nonnegative;" in level2
    level3 = family.family_topic_90(0, 3)["code"]
    assert level3.count("malloc(") == 1
    assert "struct Node_0 *nodes = malloc(sizeof(struct Node_0[5]));" in level3
    assert "head = &nodes[i];" in level3
    assert "over_total_0(head->next)" in level3
    assert level3.count("free(nodes);") == 1


def test_topic_90_signed_overflow_hook_replaces_only_the_classifier():
    import family_topic_90 as family

    code = family.family_topic_90(0, 1)["code"]
    mutated = family._perform_topic_90_unsafe_signed_add(code)
    assert code.count("return increment > distance;") == 1
    assert "return increment > distance;" not in mutated
    assert mutated.count("volatile int a = INT_MAX - (int)distance;") == 1
    assert mutated.count("volatile int b = (int)increment;") == 1
    assert mutated.count("volatile int sum = a + b;") == 1
    assert family._signed_overflow_witness_oracle(-2147483648, 0, 1) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(4, 0, 1) == (
        family._oracle_topic_90(4, 0, 1))


def test_topic_90_input_hook_removes_only_negative_remainder_correction():
    import family_topic_90 as family

    code = family.family_topic_90(0, 0)["code"]
    mutated = family._remove_topic_90_negative_seed_correction(code, 0)
    assert code.count("if (value < 0 && rem != 0U)") == 1
    assert "if (value < 0 && rem != 0U)" not in mutated
    assert "unsigned magnitude = (unsigned)value;" in mutated
    assert family._oracle_topic_90_unvalidated(-2147483648, 0, 0) != (
        family._oracle_topic_90(-2147483648, 0, 0))
    assert family._oracle_topic_90_unvalidated(4, 0, 0) == (
        family._oracle_topic_90(4, 0, 0))


def test_topic_90_positive_c_uses_bounded_unsigned_cartography():
    import family_topic_90 as family

    for complexity in range(4):
        code = family.family_topic_90(0, complexity)["code"]
        assert "cart_norm_0(seed)" in code
        assert "cart_add_0" in code
        assert "cart_reduce_full_0" in code
        assert "%" not in code
        assert " * " not in code
        assert " / " not in code
        assert "volatile int sum" not in code


def test_topic_90_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_90 as family

    for complexity in range(4):
        quad = family.family_topic_90(0, complexity)
        source = tmp_path / f"topic90_{complexity}.c"
        binary = tmp_path / f"topic90_{complexity}"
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
def test_topic_90_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_90 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_90.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_90.gen_negatives(idx=0, complexity=complexity)

    overflow = [
        family._signed_overflow_witness_oracle(test.input, 0, complexity)
        for test in tests
        if family._signed_overflow_witness_oracle(test.input, 0, complexity)
        != test.expected]
    unvalidated = [
        family._oracle_topic_90_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_90_unvalidated(test.input, 0, complexity)
        != test.expected]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + overflow + unvalidated)
    expected_modes = {"off_by_one"}
    if overflow:
        expected_modes.add("signed_overflow")
    if unvalidated:
        expected_modes.add("missing_input_validation")
    assert {entry["spec_failure_mode"] for entry in entries} == expected_modes


@pytest.mark.parametrize("complexity", range(4))
def test_topic_90_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_90 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_90.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == (15 if complexity in (1, 3) else 9), telemetry.summary()
    expected_modes = {"off_by_one": 1, "missing_input_validation": 1}
    if complexity in (1, 3):
        expected_modes["signed_overflow"] = 1
    assert telemetry.emitted_by_mode == expected_modes


def test_topic_90_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_90", "family_topic_90")

    assert [result["row_count"] for result in results] == [9, 15, 9, 15]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "missing_input_validation": 1},
        {"off_by_one": 1, "missing_input_validation": 1, "signed_overflow": 1},
        {"off_by_one": 1, "missing_input_validation": 1},
        {"off_by_one": 1, "missing_input_validation": 1, "signed_overflow": 1},
    ]
