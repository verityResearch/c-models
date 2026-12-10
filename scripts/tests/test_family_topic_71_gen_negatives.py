"""Verified mutation fan-out for device-driver FSM topic 71."""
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


def test_topic_71_attaches_test_and_negative_generators():
    import family_topic_71 as family

    assert callable(getattr(family.family_topic_71, "gen_tests", None))
    assert callable(getattr(family.family_topic_71, "gen_negatives", None))


def test_topic_71_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_71 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_71(seeds[0], 0, tier) for tier in range(4)] == [3, 2, 32, 301]
    assert [family._oracle_topic_71(seeds[1], 0, tier) for tier in range(4)] == [2, 3, 1, 0]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_71_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_71(seed, idx, tier) for seed in current}) >= 2


def test_topic_71_debounce_histogram_and_arena_contracts_are_bound():
    import family_topic_71 as family

    tier0 = family.family_topic_71(0, 0)["code"]
    assert "state = step_state_0(state, ev);" in tier0
    assert "0u - (unsigned int)seed" in tier0
    assert "event += 1;" in tier0
    tier1 = family.family_topic_71(0, 1)["code"]
    assert "if (repeat)" in tier1
    assert "repeat = !repeat;" in tier1
    assert "if (w == 0 || out[w - 1] != raw[i])" in tier1
    tier2 = family.family_topic_71(0, 2)["code"]
    assert "if (st.visits[k] > 0) ++distinct;" in tier2
    assert "for (int k = 0; k < 10; ++k) result += st.final_state;" in tier2
    assert "run_fsm_0" not in tier2
    tier3 = family.family_topic_71(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct edge_0[9]))" in tier3
    assert "struct edge_0 *node = &arena[i];" in tier3
    assert "push_edge_0" not in tier3
    assert "for (int k = 0; k < 100; ++k) result += state;" in tier3
    assert "free(arena);" in tier3


def test_topic_71_type_cast_hook_narrows_only_public_result():
    import family_topic_71 as family

    expected_cast_rows = [5, 5, 4, 4]
    for complexity in range(4):
        code = family.family_topic_71(0, complexity)["code"]
        mutated = family._narrow_topic_71_result_to_bool(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count("(_Bool)") == 1
        changed = 0
        for seed in family._seeds_for_idx(0):
            expected = family._oracle_topic_71(seed, 0, complexity)
            narrowed = family._oracle_topic_71_boolean_result(
                seed, 0, complexity)
            assert narrowed == int(expected != 0)
            changed += narrowed != expected
        assert changed == expected_cast_rows[complexity]


def test_topic_71_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_71 as family

    for complexity in range(4):
        quad = family.family_topic_71(0, complexity)
        source = tmp_path / f"topic71_{complexity}.c"
        binary = tmp_path / f"topic71_{complexity}"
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
def test_topic_71_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_71 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_71.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_71.gen_negatives(idx=0, complexity=complexity)

    expected_cast_rows = [5, 5, 4, 4][complexity]
    assert len(entries) == 8 + expected_cast_rows
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert [entry["expected"] for entry in entries[8:]] == [
        family._oracle_topic_71_boolean_result(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_71_boolean_result(
            test.input, 0, complexity) != test.expected
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_71_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_71 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_71.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8 + [5, 5, 4, 4][complexity], telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "type_unsafe_cast": 1}


def test_topic_71_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_71", "family_topic_71")

    assert [result["row_count"] for result in results] == [13, 13, 12, 12]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "type_unsafe_cast": 1}] * 4
