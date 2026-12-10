"""Verified mutation fan-out for ABI-layout topic 73."""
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


def test_topic_73_attaches_test_and_negative_generators():
    import family_topic_73 as family

    assert callable(getattr(family.family_topic_73, "gen_tests", None))
    assert callable(getattr(family.family_topic_73, "gen_negatives", None))


def test_topic_73_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_73 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert seeds[2:5] == (-3, -2, -1)
    assert len(seeds) == 8
    assert [family._oracle_topic_73(seeds[0], 0, tier) for tier in range(4)] == [30, 58, 196, 36]
    assert [family._oracle_topic_73(seeds[1], 0, tier) for tier in range(4)] == [30, 65, 196, 40]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_73_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_73(seed, idx, tier) for seed in current}) >= 2


def test_topic_73_stride_stability_and_arena_contracts_are_bound():
    import family_topic_73 as family

    tier0 = family.family_topic_73(0, 0)["code"]
    assert "if (al > struct_align) struct_align = al;" in tier0
    tier1 = family.family_topic_73(0, 1)["code"]
    assert "return (offset & 7) == 0;" in tier1
    tier2 = family.family_topic_73(0, 2)["code"]
    assert "members[i].pad = aligned - cursor;" in tier2
    assert "int log2_align = align_log2_0(struct_align);" in tier2
    tier3 = family.family_topic_73(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct LField_0[5]))" in tier3
    assert "struct LField_0 *node = &arena[i];" in tier3
    assert "make_field_0" not in tier3
    assert "free_fields_0" not in tier3
    assert "free(arena);" in tier3
    assert "if (combined >= 251U) combined -= 251U;" in tier3
    assert "if (acc >= 251U) acc -= 251U;" in tier3
    assert "(rest + (unsigned)head->offset) % 251U" not in tier3


def test_topic_73_missing_bounds_check_marks_only_negative_indices():
    import family_topic_73 as family

    seeds = family._seeds_for_idx(0)
    for tier in range(4):
        marked = [
            family._missing_bounds_witness_oracle(seed, 0, tier)
            for seed in seeds
        ]
        assert marked[2:5] == [
            {"failure_kind": "missing_bounds_check"}] * 3
        assert marked[:2] + marked[5:] == [
            family._oracle_topic_73(seed, 0, tier)
            for seed in seeds[:2] + seeds[5:]
        ]
        source = family.family_topic_73(0, tier)["code"]
        mutated = family._remove_topic_73_seed_bound(source)
        assert "if (seed_mod < 0) seed_mod += 4;" in source
        assert "if (seed_mod < 0) seed_mod += 4;" not in mutated
        assert "int seed_mod = seed % 4;" in mutated
        assert "int sz = sizes_tbl[k];" in mutated


def test_topic_73_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_73 as family

    for complexity in range(4):
        quad = family.family_topic_73(0, complexity)
        source = tmp_path / f"topic73_{complexity}.c"
        binary = tmp_path / f"topic73_{complexity}"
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
def test_topic_73_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_73 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_73.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_73.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    bounds = [
        family._missing_bounds_witness_oracle(
            test.input, 0, complexity)
        for test in tests
        if family._missing_bounds_witness_oracle(
            test.input, 0, complexity) != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + bounds)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_73_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_73 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_73.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 19, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_bounds_check": 1}


def test_topic_73_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_73", "family_topic_73")

    assert [result["row_count"] for result in results] == [19] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "missing_bounds_check": 1}] * 4
