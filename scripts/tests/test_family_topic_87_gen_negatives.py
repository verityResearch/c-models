"""Verified mutation fan-out for UBSan signed-overflow topic 87."""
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


def test_topic_87_attaches_test_and_negative_generators():
    import family_topic_87 as family

    assert callable(getattr(family.family_topic_87, "gen_tests", None))
    assert callable(getattr(family.family_topic_87, "gen_negatives", None))


def test_topic_87_oracle_witnesses_int_bounds_exact_residue_states_and_tiers():
    import family_topic_87 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    expected = [
        [family._oracle_topic_87(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ]
    assert expected == [[10, 24, 0, 19], [5, 0, 25, 24]]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        mod = family._level_params(idx)[3]
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_87_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_87_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_87(seed, idx, level) for seed in current}) >= 2


def test_topic_87_storage_shapes_are_exact_and_bounded():
    import family_topic_87 as family

    for complexity in range(4):
        code = family.family_topic_87(0, complexity)["code"]
        assert "unsigned value_cursor" in code
        assert "value_cursor += 1U;" in code
        assert "while (value_cursor >= 40U) value_cursor -= 40U;" in code
        assert "(int)i *" not in code
        assert "gen_val_" not in code
    level0 = family.family_topic_87(0, 0)
    assert "int buf[5];" in level0["code"]
    assert "malloc(" not in level0["code"]
    level1 = family.family_topic_87(0, 1)
    assert level1["code"].count("malloc(") == 1
    assert "struct Arena_0 *arena = malloc(sizeof *arena);" in level1["code"]
    assert "int *buf = arena->buf;" in level1["code"]
    assert "int *keep = arena->keep;" in level1["code"]
    assert "while (v >= 3U) v -= 3U;" in level1["code"]
    assert level1["code"].count("free(arena);") == 1
    level2 = family.family_topic_87(0, 2)
    assert "struct CellArena_0 *arena = malloc(sizeof *arena);" in level2["code"]
    assert "for (int rank = 0; rank < cells[i].rank; ++rank)" in level2["code"]
    assert "cells[i].val *" not in level2["code"]
    level3 = family.family_topic_87(0, 3)
    assert level3["code"].count("malloc(") == 1
    assert "struct NodeArena_0 *arena = malloc(sizeof *arena);" in level3["code"]
    assert "struct Node_0 *nodes = arena->nodes;" in level3["code"]
    assert "head = &nodes[i];" in level3["code"]
    assert "while (sum >= count) { sum -= count; ++mean; }" in level3["code"]
    assert "sum / count" not in level3["code"]
    assert level3["code"].count("free(arena);") == 1


def test_topic_87_signed_overflow_hook_is_exact_and_witness_bound():
    import family_topic_87 as family

    source = family.family_topic_87(0, 0)["code"]
    mutated = family._inject_signed_overflow_probe(source, 0)
    assert "volatile int overflow_probe = seed + 1;" not in source
    assert mutated.count("volatile int overflow_probe = seed + 1;") == 1
    assert family._signed_overflow_witness_oracle(2147483647, 0, 0) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(0, 0, 0) == (
        family._oracle_topic_87(0, 0, 0))


def test_topic_87_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_87 as family

    for complexity in range(4):
        quad = family.family_topic_87(0, complexity)
        source = tmp_path / f"topic87_{complexity}.c"
        binary = tmp_path / f"topic87_{complexity}"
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
def test_topic_87_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_87 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_87.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_87.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 9
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_87_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_87 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_87.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "signed_overflow": 1}


def test_topic_87_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_87", "family_topic_87")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "signed_overflow": 1}] * 4
