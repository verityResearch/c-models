"""Verified mutation fan-out for bounded table-decoder topic 92."""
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


def test_topic_92_attaches_test_and_negative_generators():
    import family_topic_92 as family

    assert callable(getattr(family.family_topic_92, "gen_tests", None))
    assert callable(getattr(family.family_topic_92, "gen_negatives", None))


def test_topic_92_witnesses_cover_exact_residue_states_and_all_tiers():
    import family_topic_92 as family

    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 1, 3, 7, 15, 0, 2)
    assert [
        [family._oracle_topic_92(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[29, 13, 11, 43], [1, 13, 31, 26]]
    observed_ops = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _stream_len, _table_len = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_92_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                covered[level].update(family._topic_92_branch_states(seed, idx, level))
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_92(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)


def test_topic_92_tiers_preserve_distinct_decoder_sequences():
    import family_topic_92 as family

    quads = [family.family_topic_92(0, complexity) for complexity in range(4)]
    assert len({quad["code"] for quad in quads}) == 4
    assert [quad["code"].count("td_step_0(") for quad in quads] == [4, 5, 6, 7]
    assert all(quad["code"].count("    state = (unsigned)td_") == 1
               for quad in quads)
    assert all(quad["code"].count("malloc(") == 0 for quad in quads)
    assert all("pos * 2U" not in quad["code"] for quad in quads)
    assert all("pos + pos + state[0]" in quad["code"] for quad in quads)
    assert all("unsigned *state" not in quad["code"] for quad in quads)
    assert all("*checksum" not in quad["code"] for quad in quads)


def test_topic_92_missing_bounds_hook_removes_only_first_stream_bound():
    import family_topic_92 as family

    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_selection(seed, 0) for seed in seeds] == [
        7, 30, 20, 40, 44, 5, 10, 30]
    for complexity in range(4):
        code = family.family_topic_92(0, complexity)["code"]
        mutated = family._remove_topic_92_first_selection_bound(
            code, 0, complexity)
        assert mutated != code
        assert "#include <stdlib.h>" in mutated
        assert mutated.count("malloc(") == 1
        assert "int *stream = malloc(sizeof(int[6]));" in mutated
        assert "while (selection_index >= 6U)" not in mutated
        assert "while (selection >= TD_STREAM_0)" in mutated
        assert "free(stream);" in mutated
        marked = [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ]
        assert marked[:5] == [{"failure_kind": "missing_bounds_check"}] * 5
        assert marked[5] == family._oracle_topic_92(seeds[5], 0, complexity)
        assert marked[6:] == [{"failure_kind": "missing_bounds_check"}] * 2


def test_topic_92_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_92 as family

    for complexity in range(4):
        quad = family.family_topic_92(0, complexity)
        source = tmp_path / f"topic92_{complexity}.c"
        binary = tmp_path / f"topic92_{complexity}"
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
def test_topic_92_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_92 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_92.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_92.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 15
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_92_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_92 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_92.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 15, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_92_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_92", "family_topic_92")

    assert [result["row_count"] for result in results] == [15] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
