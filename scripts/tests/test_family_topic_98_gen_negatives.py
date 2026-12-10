"""Verified mutation fan-out for bounded 3x3 matrix stencils."""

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
from scripts.topic_families import family_topic_98 as family


def test_topic_98_attaches_test_and_negative_generators():
    assert callable(family.family_topic_98.gen_tests)
    assert callable(family.family_topic_98.gen_negatives)


def test_topic_98_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 27, 1, 12, 0, 2, 3)
    assert [[family._oracle_topic_98(seed, 0, level) for level in range(4)]
            for seed in seeds[:2]] == [[42, 1, 44, 67], [42, 54, 35, 49]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod = family._level_mod(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_98_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_98_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_98(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"neighbors_2", "neighbors_3", "neighbors_4"} <= observed_states
    assert {"cell_add", "cell_sub", "cell_mix"} <= observed_states
    assert {"center_even", "center_odd", "corners_ge_edges", "corners_lt_edges"} <= observed_states
    assert {"clip_high", "clip_low", "cell_changed", "cell_stable"} <= observed_states


def test_topic_98_tiers_use_real_bounded_matrix_stencils():
    import mutation_library as mlib

    engine = mlib._activate_strict_engine()
    quads = [family.family_topic_98(0, level) for level in range(4)]
    assert [quad["code"].count("ms_step_0(")
            for quad in quads] == [5, 6, 7, 8]
    for quad in quads:
        assert "unsigned grid[MS_CELLS_0], next[MS_CELLS_0]" in quad["code"]
        assert "unsigned total_0 = in[0] + in[0] + in[1] + in[3]" in quad["code"]
        assert "unsigned total_4 = in[4] + in[4] + in[1] + in[3]" in quad["code"]
        assert "out[8] = ms_reduce_0(total_8)" in quad["code"]
        assert "unsigned state[1]" in quad["code"]
        assert "unsigned checksum[1]" in quad["code"]
        assert "switch (op)" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert "seed %" not in quad["code"]
        assert "%" not in quad["code"]
        assert " * " not in quad["code"]
        assert "ISO C11" in quad["reasoning"]
        assert "SEI CERT ARR30-C" in quad["reasoning"]
        reasoning = engine.verify_reasoning(
            quad["reasoning"], require_citation=True)
        assert reasoning["passed"], reasoning
        assert "malloc(" not in quad["code"]
    clip_code = family.family_topic_98(4, 0)["code"]
    assert "unsigned threshold = 5U + lane;" in clip_code


def test_topic_98_registry_coordinate_keeps_public_identity_only():
    registry_idx = 127_000_000_000
    code = family.family_topic_98(registry_idx, 3)["code"]
    assert "int f_127000000000(int seed)" in code
    assert "ms_step_0(" in code
    assert "MS_MOD_0" in code
    assert "ms_step_127000000000(" not in code
    assert "MS_MOD_127000000000" not in code
    mutated = family._remove_topic_98_first_probe_bound(
        code, registry_idx, 3)
    first_op = family._op_sequence(registry_idx, family._OPS, 7)[0]
    first_op_id = family._OPS.index(first_op) + 1
    assert "volatile unsigned unsafe_probe_0 = grid[state[0]];" in mutated
    assert (
        f"ms_step_0(grid, next, state, checksum, 0U, {first_op_id}U);"
        in mutated
    )


def test_topic_98_missing_bounds_hook_removes_only_first_probe_bound():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_probe(seed, 0) for seed in seeds] == [
        46, 66, 29, 24, 57, 21, 27, 30]
    for complexity in range(4):
        code = family.family_topic_98(0, complexity)["code"]
        mutated = family._remove_topic_98_first_probe_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.startswith("#include <stdlib.h>")
        assert mutated.count("malloc(") == 1
        assert "unsigned *grid = malloc(sizeof(unsigned[9]));" in mutated
        assert "volatile unsigned unsafe_probe_0 = grid[state[0]];" in mutated
        assert mutated.count("ms_step_0(grid, next, state, checksum, 0U") == 1
        assert "volatile unsigned unsafe_probe_0" not in code
        assert "free(grid);" in mutated
        assert [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ].count({"failure_kind": "missing_bounds_check"}) == 8


def test_topic_98_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_98(0, level)
        source = tmp_path / f"topic98_{level}.c"
        binary = tmp_path / f"topic98_{level}"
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
def test_topic_98_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    tests = family.family_topic_98.gen_tests(0, complexity)
    rows = family.family_topic_98.gen_negatives(0, complexity)
    assert len(rows) == 16
    assert [row["expected"] for row in rows[:8]] == [
        test.expected + 1 for test in tests]
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_98_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_98.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_98_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_98", "family_topic_98")
    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
