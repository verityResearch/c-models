"""Verified mutation fan-out for MMU page-table topic 68."""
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


def test_topic_68_attaches_test_and_negative_generators():
    import family_topic_68 as family

    assert callable(getattr(family.family_topic_68, "gen_tests", None))
    assert callable(getattr(family.family_topic_68, "gen_negatives", None))


def test_topic_68_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_68 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_68(seeds[0], 0, tier) for tier in range(4)] == [6, 0, 16, 0]
    assert [family._oracle_topic_68(seeds[1], 0, tier) for tier in range(4)] == [6, 0, 20, 6]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_68_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_68(seed, idx, tier) for seed in current}) >= 2


def test_topic_68_access_filter_sparse_lookup_and_arena_contracts_are_bound():
    import family_topic_68 as family

    for tier in range(4):
        code = family.family_topic_68(0, tier)["code"]
        assert code.count(family._c_seed_init(32)) == 1
        assert "vpn += j;" in code
        assert "int s = ((seed %" not in code
    tier1 = family.family_topic_68(0, 1)["code"]
    assert "if (table[vpn].present)" in tier1
    tier2 = family.family_topic_68(0, 2)["code"]
    assert "if (d < 1)" in tier2
    assert "int l = vpn;" in tier2
    assert "vpn /" not in tier2
    tier3 = family.family_topic_68(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct PteNode_0[6]))" in tier3
    assert "while (selector >= 3) selector -= 3;" in tier3
    assert "struct PteNode_0 *node = &arena[used++];" in tier3
    assert "lookup_0" not in tier3
    assert "struct PteNode_0 *cur = buckets[bucket];" in tier3
    assert "free(arena);" in tier3


def test_topic_68_bounds_hook_tracks_each_representation():
    import family_topic_68 as family

    for complexity in range(4):
        code = family.family_topic_68(0, complexity)["code"]
        mutated = family._remove_topic_68_vpn_bound(code, 0, complexity)
        assert mutated != code
        if complexity < 3:
            assert "int vpn = s + j * 3;" in mutated
        else:
            assert "buckets[vpn]" in mutated
        marked = []
        for seed in family._seeds_for_idx(0):
            result = family._missing_bounds_witness_oracle(
                seed, 0, complexity)
            if result == {"failure_kind": "missing_bounds_check"}:
                marked.append(seed)
            else:
                assert result == family._oracle_topic_68(
                    seed, 0, complexity)
        assert marked == (
            list(family._seeds_for_idx(0)) if complexity < 3
            else [2147483647, 1, 2, 4, 5])


def test_topic_68_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_68 as family

    for complexity in range(4):
        quad = family.family_topic_68(0, complexity)
        source = tmp_path / f"topic68_{complexity}.c"
        binary = tmp_path / f"topic68_{complexity}"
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
def test_topic_68_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_68 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_68.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_68.gen_negatives(idx=0, complexity=complexity)

    expected_bounds = 8 if complexity < 3 else 5
    assert len(entries) == 8 + expected_bounds
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_68_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_68 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_68.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_bounds = 8 if complexity < 3 else 5
    assert len(entries) == 8 + expected_bounds, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_68_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_68", "family_topic_68")

    assert [result["row_count"] for result in results] == [16, 16, 16, 13]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
