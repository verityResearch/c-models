"""Verified mutation fan-out for bounded trie-prefix parsers."""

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
from scripts.topic_families import family_topic_103 as family


def test_topic_103_attaches_test_and_negative_generators():
    assert callable(family.family_topic_103.gen_tests)
    assert callable(family.family_topic_103.gen_negatives)


def test_topic_103_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 4, 3, 0, 1, 2, 5)
    assert [[family._oracle_topic_103(seed, 0, level) for level in range(4)]
            for seed in seeds[:2]] == [[4, 6, 13, 74], [94, 6, 100, 3]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _word_count = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_103_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_103_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_103(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"query_full", "query_missing", "query_perturbed", "query_source_prefix"} <= observed_states
    assert {"terminal_present", "terminal_absent"} <= observed_states
    assert {"prefix_multiple", "prefix_single_or_zero"} <= observed_states
    assert {"insert_duplicate", "insert_new_path"} <= observed_states
    assert {"state_drop", "state_nondrop", "clip_high", "clip_low"} <= observed_states


def test_topic_103_tiers_use_real_bounded_prefix_tries():
    quads = [family.family_topic_103(0, level) for level in range(4)]
    assert [quad["code"].count("tri_query_0(&trie, query")
            for quad in quads] == [2, 2, 2, 2]
    assert [f"#define TRI_STEPS_0 {level + 4}U" in quad["code"]
            for level, quad in enumerate(quads)] == [True] * 4
    for quad in quads:
        assert "unsigned child[TRI_CAP_0][4]" in quad["code"]
        assert "unsigned prefix[TRI_CAP_0]" in quad["code"]
        assert "unsigned terminal[TRI_CAP_0]" in quad["code"]
        assert "trie->child[node][symbol] = next" in quad["code"]
        assert "++trie->prefix[node]" in quad["code"]
        assert "++trie->terminal[node]" in quad["code"]
        assert "if (next == 0U) break" in quad["code"]
        assert "if (trie->nodes >= TRI_CAP_0) return TRI_CAP_0 + 1U" in quad["code"]
        assert "static unsigned tri_apply_0" in quad["code"]
        assert "const unsigned operations[TRI_STEPS_0]" in quad["code"]
        assert "if (pos == 0U)" in quad["code"]
        assert "unsigned query_length_0 = 1U + tri_wrap_length_0" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert " % " not in quad["code"]
        assert " / " not in quad["code"]
        assert " * " not in quad["code"]
        assert "malloc(" not in quad["code"]
        assert "ISO C11 6.5.2.1" in quad["reasoning"]
        assert "ARR30-C" in quad["reasoning"]


def test_topic_103_registry_coordinate_keeps_public_identity_and_compact_names():
    for idx in (29_000_000_000, 29_000_000_007):
        private_idx = idx % 1_000_000_000
        quad = family.family_topic_103(idx, 0)
        assert f"int f_{idx}(int seed)" in quad["code"]
        assert f"#define TRI_MOD_{private_idx} " in quad["code"]
        assert f"TRI_MOD_{idx}" not in quad["code"]
        assert any(
            family._first_raw_query_length(seed, idx) > 4
            for seed in family._seeds_for_idx(idx)
        )
        mutated = family._remove_topic_103_first_query_length_bound(
            quad["code"], idx
        )
        assert mutated != quad["code"]
        assert "query_length_0 = 1U + state;" in mutated
        assert (
            f"tri_wrap_length_{private_idx}(state, source_length)"
            not in mutated
        )


def test_topic_103_missing_bounds_hook_removes_only_first_query_length_bound():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_query_length(seed, 0) for seed in seeds] == [
        88, 54, 25, 24, 21, 22, 24, 27]
    for complexity in range(4):
        code = family.family_topic_103(0, complexity)["code"]
        mutated = family._remove_topic_103_first_query_length_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.startswith("#include <stdlib.h>")
        assert mutated.count("malloc(") == 1
        assert "unsigned *query = malloc(sizeof(unsigned[4]));" in mutated
        assert "query_length_0 = 1U + state;" in mutated
        assert "tri_wrap_length_0(state, source_length)" not in mutated
        assert "free(query);" in mutated
        assert [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ] == [{"failure_kind": "missing_bounds_check"}] * 8


def test_topic_103_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_103(0, level)
        source = tmp_path / f"topic103_{level}.c"
        binary = tmp_path / f"topic103_{level}"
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
def test_topic_103_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    tests = family.family_topic_103.gen_tests(0, complexity)
    rows = family.family_topic_103.gen_negatives(0, complexity)
    assert len(rows) == 16
    assert [row["expected"] for row in rows[:8]] == [
        test.expected + 1 for test in tests]
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_103_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_103.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_103_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_103", "family_topic_103")
    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
