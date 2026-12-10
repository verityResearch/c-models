"""Verified mutation fan-out for the bounded max-heap topic 95."""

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
from scripts.topic_families import family_topic_95 as family


def test_topic_95_attaches_test_and_negative_generators():
    assert callable(getattr(family.family_topic_95, "gen_tests", None))
    assert callable(getattr(family.family_topic_95, "gen_negatives", None))


def test_topic_95_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 9, 5, 0, 1, 2, 3)
    assert [
        [family._oracle_topic_95(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[52, 30, 22, 49], [21, 43, 47, 23]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _item_count = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_95_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_95_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_95(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"repair_moved", "repair_stable", "root_changed", "root_stable"} <= observed_states
    assert {"priority_up", "priority_down", "priority_same"} <= observed_states
    assert "heap_valid" in observed_states
    assert "heap_invalid" not in observed_states


def test_topic_95_tiers_use_real_heap_construction_repair_and_validation():
    quads = [family.family_topic_95(0, complexity) for complexity in range(4)]
    assert len({quad["code"] for quad in quads}) == 4
    assert [quad["code"].count("pq_step_0(") for quad in quads] == [5, 6, 7, 8]
    for quad in quads:
        assert "pq_sift_down_0" in quad["code"]
        assert "pq_heapify_0" in quad["code"]
        assert "pq_is_heap_0" in quad["code"]
        assert "heap[(child - 1U) / 2U] < heap[child]" in quad["code"]
        assert "root + root + 1U" in quad["code"]
        assert "root * 2U" not in quad["code"]
        assert "unsigned state[1]" in quad["code"]
        assert "unsigned checksum[1]" in quad["code"]
        assert "switch (op)" in quad["code"]
        assert quad["code"].count("unsigned valid =") == 1
        assert "malloc(" not in quad["code"]


def test_topic_95_missing_bounds_hook_removes_only_final_slot_normalization():
    for complexity in range(4):
        code = family.family_topic_95(0, complexity)["code"]
        mutated = family._remove_topic_95_final_slot_bound(
            code, 0, complexity)
        pos = 3 + complexity
        assert f"unsigned slot_{pos} = state[0];" in mutated
        assert (
            f"while (slot_{pos} >= PQ_COUNT_0) slot_{pos} -= PQ_COUNT_0;"
            not in mutated
        )
        assert "unsigned *heap = malloc(PQ_COUNT_0 * sizeof *heap);" in mutated
        assert mutated.count("free(heap);") == 1
    assert family._missing_bounds_witness_oracle(0, 0, 0) == {
        "failure_kind": "missing_bounds_check"}


def test_topic_95_registry_coordinate_keeps_public_identity_only():
    code = family.family_topic_95(124_000_000_000, 3)["code"]
    assert "int f_124000000000(int seed)" in code
    assert "pq_step_0(" in code
    assert "PQ_UMOD_0" in code
    assert "pq_step_124000000000(" not in code
    assert "PQ_UMOD_124000000000" not in code


def test_topic_95_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for complexity in range(4):
        quad = family.family_topic_95(0, complexity)
        source = tmp_path / f"topic95_{complexity}.c"
        binary = tmp_path / f"topic95_{complexity}"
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
def test_topic_95_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_missing_bounds_evidence", lambda *args, **kwargs: (True, "mocked-asan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_95.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_95.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 16
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "missing_bounds_check"}] * 8)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_95_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_95.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_95_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_95", "family_topic_95",
    )

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
