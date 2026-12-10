"""Verified mutation fan-out for operand-packing topic 70."""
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


def test_topic_70_attaches_test_and_negative_generators():
    import family_topic_70 as family

    assert callable(getattr(family.family_topic_70, "gen_tests", None))
    assert callable(getattr(family.family_topic_70, "gen_negatives", None))


def test_topic_70_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_70 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_70(seeds[0], 0, tier) for tier in range(4)] == [120, 120, 138, 60]
    assert [family._oracle_topic_70(seeds[1], 0, tier) for tier in range(4)] == [58, 244, 95, 124]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_70_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_70(seed, idx, tier) for seed in current}) >= 2


def test_topic_70_saturation_density_and_arena_contracts_are_bound():
    import family_topic_70 as family

    tier0 = family.family_topic_70(0, 0)["code"]
    assert "if (enable)" in tier0
    assert "unsigned s = (unsigned)seed & 0xFFu;" in tier0
    assert "opcode_cursor += 1u;" in tier0
    assert "reduce_word_0(word)" in tier0
    assert "%" not in tier0
    tier1 = family.family_topic_70(0, 1)["code"]
    assert "if (opcode > 0x0Fu) opcode = 0x0Fu;" in tier1
    assert "unsigned opcode = opcode_cursor;" in tier1
    assert "unsigned opcode = opcode_cursor &" not in tier1
    tier2 = family.family_topic_70(0, 2)["code"]
    assert "if (regs[i].popcount >= 12) ++dense_count;" in tier2
    assert "dense_count * 3u" in tier2
    tier3 = family.family_topic_70(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct Node_0[4]))" in tier3
    assert "struct Node_0 *node = &arena[i];" in tier3
    assert "push_0" not in tier3
    assert "sum / count" not in tier3
    assert "while (sum >= count)" in tier3
    assert "free(arena);" in tier3


def test_topic_70_missing_bounds_hook_removes_exact_clamp_and_matches_oracle():
    import family_topic_70 as family

    source = family.family_topic_70(0, 1)["code"]
    mutated = family._remove_topic_70_bounds_check(source, 0)
    assert family._emit_clamp_fields() in source
    assert family._emit_clamp_fields() not in mutated
    seeds = family._seeds_for_idx(0)
    assert any(
        family._oracle_topic_70_missing_bounds_check(seed, 0)
        != family._oracle_topic_70(seed, 0, 1)
        for seed in seeds)


def test_topic_70_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_70 as family

    for complexity in range(4):
        quad = family.family_topic_70(0, complexity)
        source = tmp_path / f"topic70_{complexity}.c"
        binary = tmp_path / f"topic70_{complexity}"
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
def test_topic_70_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_70 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_70.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_70.gen_negatives(idx=0, complexity=complexity)

    bounds = [family._oracle_topic_70_missing_bounds_check(test.input, 0)
              for test in tests if complexity == 1
              if family._oracle_topic_70_missing_bounds_check(test.input, 0)
              != test.expected]
    assert len(entries) == 8 + len(bounds)
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + bounds)
    expected_modes = {"off_by_one"}
    if complexity == 1:
        expected_modes.add("missing_bounds_check")
    assert {entry["spec_failure_mode"] for entry in entries} == expected_modes


@pytest.mark.parametrize("complexity", range(4))
def test_topic_70_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_70 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_70.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_rows = 8
    expected_modes = {"off_by_one": 1}
    if complexity == 1:
        tests = family.family_topic_70.gen_tests(0, 1)
        expected_rows += sum(
            family._oracle_topic_70_missing_bounds_check(test.input, 0)
            != test.expected for test in tests)
        expected_modes["missing_bounds_check"] = 1
    assert len(entries) == expected_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == expected_modes


def test_topic_70_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_70", "family_topic_70")

    assert [result["row_count"] for result in results] == [8, 9, 8, 8]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1},
        {"off_by_one": 1, "missing_bounds_check": 1},
        {"off_by_one": 1},
        {"off_by_one": 1},
    ]
