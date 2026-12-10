"""Verified mutation fan-out for bounded precedence-stack parsers."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from mutation_library import GenTelemetry, gcc_available
from scripts.tests.family_admission_parallel import run_full_admission_tiers
from scripts.topic_families import family_topic_102 as family


def test_topic_102_attaches_test_and_negative_generators():
    assert callable(family.family_topic_102.gen_tests)
    assert callable(family.family_topic_102.gen_negatives)


def test_topic_102_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 1, 2, 0, 9, 3, 4)
    assert [[family._oracle_topic_102(seed, 0, level) for level in range(4)]
            for seed in seeds[:2]] == [[69, 96, 74, 94], [51, 83, 95, 60]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _count = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_102_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_102_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_102(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"incoming_high", "incoming_low", "precedence_reduce", "precedence_defer"} <= observed_states
    assert {"operator_add", "operator_sub", "operator_mul"} <= observed_states
    assert {"operator_depth_one", "operator_depth_multi", "final_reduce"} <= observed_states
    assert {"operand_wrap", "operand_direct", "operator_changed"} <= observed_states
    assert {"state_drop", "state_nondrop", "clip_high", "clip_low"} <= observed_states


def test_topic_102_tiers_use_real_bounded_precedence_stacks():
    quads = [family.family_topic_102(0, level) for level in range(4)]
    assert [quad["code"].count("ps_eval_0(operands, operators)")
            for quad in quads] == [2, 2, 2, 2]
    assert [f"#define PS_STEPS_0 {level + 4}U" in quad["code"]
            for level, quad in enumerate(quads)] == [True] * 4
    for quad in quads:
        assert "unsigned values[PS_COUNT_0]" in quad["code"]
        assert "ops[PS_COUNT_0 - 1U]" in quad["code"]
        assert "ps_precedence_0(ops[op_count - 1U]) >= ps_precedence_0(incoming)" in quad["code"]
        assert "values[value_count++] = ps_reduce_value_0(left, right, op)" in quad["code"]
        assert "while (op_count > 0U)" in quad["code"]
        assert "static unsigned ps_multiply_0" in quad["code"]
        assert "while (right > 0U)" in quad["code"]
        assert "static unsigned ps_apply_0" in quad["code"]
        assert "const unsigned operations[PS_STEPS_0]" in quad["code"]
        assert "unsigned operand_slot_0 = state + value;" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert " % " not in quad["code"]
        assert " / " not in quad["code"]
        assert " * " not in quad["code"]
        assert "malloc(" not in quad["code"]
        assert "ISO C11 6.5.2.1" in quad["reasoning"]
        assert "ARR30-C" in quad["reasoning"]


def test_topic_102_registry_coordinate_keeps_public_identity_and_compact_names():
    for idx in (28_000_000_000, 28_000_000_007):
        private_idx = idx % 1_000_000_000
        quad = family.family_topic_102(idx, 0)
        assert f"int f_{idx}(int seed)" in quad["code"]
        assert f"#define PS_MOD_{private_idx} " in quad["code"]
        assert f"PS_MOD_{idx}" not in quad["code"]
        _mod, count = family._level_params(idx)
        assert any(
            family._first_raw_operand_slot(seed, idx) >= count
            for seed in family._seeds_for_idx(idx)
        )
        mutated = family._remove_topic_102_first_operand_bound(
            quad["code"], idx
        )
        assert mutated != quad["code"]
        assert "unsigned operand_slot_0 = state + value;" in mutated
        assert (
            f"while (operand_slot_0 >= PS_COUNT_{private_idx})"
            not in mutated
        )


def test_topic_102_missing_bounds_hook_removes_only_first_operand_bound():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_operand_slot(seed, 0) for seed in seeds] == [
        73, 43, 102, 173, 92, 122, 82, 90]
    for complexity in range(4):
        code = family.family_topic_102(0, complexity)["code"]
        mutated = family._remove_topic_102_first_operand_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.startswith("#include <stdlib.h>")
        assert mutated.count("malloc(") == 1
        assert "unsigned *operands = malloc(sizeof(unsigned[6]));" in mutated
        assert "unsigned operand_slot_0 = state + value;" in mutated
        assert "while (operand_slot_0 >= PS_COUNT_0)" not in mutated
        assert "free(operands);" in mutated
        assert [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ] == [{"failure_kind": "missing_bounds_check"}] * 8


def test_topic_102_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_102(0, level)
        source = tmp_path / f"topic102_{level}.c"
        binary = tmp_path / f"topic102_{level}"
        source.write_text(quad["code"] + "\n" + quad["testbench"], encoding="utf-8")
        compiled = subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
             "-fanalyzer", "-O1", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", str(source), "-o", str(binary)],
            capture_output=True, text=True, timeout=30, check=False)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        run = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=15, check=False, env=env)
        assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("complexity", range(4))
def test_topic_102_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    tests = family.family_topic_102.gen_tests(0, complexity)
    rows = family.family_topic_102.gen_negatives(0, complexity)
    assert len(rows) == 16
    assert [row["expected"] for row in rows[:8]] == [
        test.expected + 1 for test in tests]
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_102_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_102.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_102_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_102", "family_topic_102")
    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
