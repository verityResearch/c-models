"""Verified mutation fan-out for bounded circular-deque rotations."""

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
from scripts.topic_families import family_topic_99 as family


def test_topic_99_attaches_test_and_negative_generators():
    assert callable(family.family_topic_99.gen_tests)
    assert callable(family.family_topic_99.gen_negatives)


def test_topic_99_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 27, 12, 11, 43, 0, 1)
    assert [[family._oracle_topic_99(seed, 0, level) for level in range(4)]
            for seed in seeds[:2]] == [[36, 63, 44, 59], [74, 72, 37, 73]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _capacity = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_99_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_99_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_99(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"rotate_left", "rotate_right", "rotate_single", "rotate_multi"} <= observed_states
    assert {"head_left_wrap", "head_left_direct", "head_right_wrap", "head_right_direct"} <= observed_states
    assert {"logical_front", "logical_back", "logical_inner"} <= observed_states
    assert {"physical_wrap", "physical_direct"} <= observed_states
    assert {"slot_add", "slot_sub", "slot_mix", "slot_changed", "slot_stable"} <= observed_states
    assert {"clip_high", "clip_low"} <= observed_states


def test_topic_99_tiers_use_real_bounded_circular_deques():
    quads = [family.family_topic_99(0, level) for level in range(4)]
    assert [quad["code"].count("dq_step_0(")
            for quad in quads] == [4, 5, 6, 7]
    for quad in quads:
        assert "unsigned slots[DQ_CAP_0]" in quad["code"]
        assert "static unsigned dq_left_0" in quad["code"]
        assert "static unsigned dq_right_0" in quad["code"]
        assert "static unsigned dq_wrap_0" in quad["code"]
        assert "static void dq_apply_0" in quad["code"]
        assert "unsigned physical_0 = head[0] + logical_0;" in quad["code"]
        assert "while (physical_0 >= DQ_CAP_0)" in quad["code"]
        assert "unsigned physical = dq_wrap_0(head[0] + logical);" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert " % " not in quad["code"]
        assert " / " not in quad["code"]
        assert " * " not in quad["code"]
        assert "malloc(" not in quad["code"]
        assert "ISO C11 6.5.2.1" in quad["reasoning"]
        assert "ARR30-C" in quad["reasoning"]
    assert "unsigned threshold = 6U + lane;" in quads[0]["code"]


def test_topic_99_registry_coordinate_keeps_public_identity_and_compact_names():
    idx = 128_000_000_007
    quad = family.family_topic_99(idx, 0)
    assert f"int f_{idx}(int seed)" in quad["code"]
    assert "#define DQ_MOD_7 " in quad["code"]
    assert "DQ_MOD_128000000007" not in quad["code"]
    mutated = family._remove_topic_99_first_physical_bound(quad["code"], idx)
    assert "unsigned physical_0 = head[0] + logical_0;" in mutated
    assert "while (physical_0 >= DQ_CAP_7)" not in mutated


def test_topic_99_missing_bounds_hook_removes_only_first_physical_bound():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_physical_slot(seed, 0) for seed in seeds] == [
        6, 4, 9, 6, 6, 8, 2, 3]
    for complexity in range(4):
        code = family.family_topic_99(0, complexity)["code"]
        mutated = family._remove_topic_99_first_physical_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.startswith("#include <stdlib.h>")
        assert mutated.count("malloc(") == 1
        assert "unsigned *slots = malloc(sizeof(unsigned[7]));" in mutated
        assert "unsigned physical_0 = head[0] + logical_0;" in mutated
        assert "while (physical_0 >= DQ_CAP_0)" not in mutated
        assert "free(slots);" in mutated
        assert [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ].count({"failure_kind": "missing_bounds_check"}) == 2


def test_topic_99_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_99(0, level)
        source = tmp_path / f"topic99_{level}.c"
        binary = tmp_path / f"topic99_{level}"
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
def test_topic_99_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    tests = family.family_topic_99.gen_tests(0, complexity)
    rows = family.family_topic_99.gen_negatives(0, complexity)
    assert len(rows) == 10
    assert [row["expected"] for row in rows[:8]] == [
        test.expected + 1 for test in tests]
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_99_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_99.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 10, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_99_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_99", "family_topic_99")
    assert [result["row_count"] for result in results] == [10] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
