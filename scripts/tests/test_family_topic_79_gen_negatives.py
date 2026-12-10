"""Verified mutation fan-out for portable-vector topic 79."""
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


def test_topic_79_attaches_test_and_negative_generators():
    import family_topic_79 as family

    assert callable(getattr(family.family_topic_79, "gen_tests", None))
    assert callable(getattr(family.family_topic_79, "gen_negatives", None))


def test_topic_79_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_79 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_79(seeds[0], 0, tier) for tier in range(4)] == [65, 42, 57, 139]
    assert [family._oracle_topic_79(seeds[1], 0, tier) for tier in range(4)] == [65, 42, 57, 139]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_79_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_79(seed, idx, tier) for seed in current}) >= 2


def test_topic_79_vector_and_indexed_mask_contracts_are_bound():
    import family_topic_79 as family

    tier0 = family.family_topic_79(0, 0)["code"]
    assert "__attribute__((vector_size(16)))" in tier0
    assert "scaled_offsets += offsets;" in tier0
    assert "scaled_offsets + vbase + vb" in tier0
    tier1 = family.family_topic_79(0, 1)["code"]
    assert "mask_lane_0(lin[i], i, keep_mod)" in tier1
    tier2 = family.family_topic_79(0, 2)["code"]
    assert "unsigned int products __attribute__((vector_size(16)))" in tier2
    assert "simd_scale_0(offset_value, weights[i])" in tier2
    assert "unsigned hmax" in tier2
    tier3 = family.family_topic_79(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "unsigned (*grid)[4]" in tier3
    assert "scaled_offsets += offsets;" in tier3
    assert "row_start = simd_reduce_0(row_start + 5U);" in tier3
    assert "unsigned colsum[4]" in tier3
    assert "unsigned colmax[4]" in tier3
    assert tier3.count("free(grid);") == 1


def test_topic_79_positive_paths_use_unsigned_min_safe_arithmetic():
    import family_topic_79 as family

    for complexity in range(4):
        code = family.family_topic_79(0, complexity)["code"]
        assert "unsigned base = simd_norm_0(seed);" in code
        assert "__attribute__((vector_size(16)))" in code
        assert "int32_t s" not in code
        assert " % " not in code


def test_topic_79_signed_overflow_hook_is_guarded_and_isolated():
    import family_topic_79 as family

    for complexity in range(4):
        code = family.family_topic_79(0, complexity)["code"]
        mutated = family._inject_topic_79_signed_overflow(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count("int32_t unsafe_seed = (int32_t)seed;") == 1
        assert mutated.count(
            "if (unsafe_seed == INT32_MAX) unsafe_seed += 1;") == 1
        assert "unsigned base = simd_norm_0(seed);" not in mutated
        assert "unsigned base = simd_norm_0(unsafe_seed);" in mutated
        for seed in family._seeds_for_idx(0):
            expected = family._signed_overflow_witness_oracle(
                seed, 0, complexity)
            if seed == 2147483647:
                assert expected == {"failure_kind": "signed_overflow"}
            else:
                assert expected == family._oracle_topic_79(
                    seed, 0, complexity)


def test_topic_79_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_79 as family

    for complexity in range(4):
        quad = family.family_topic_79(0, complexity)
        source = tmp_path / f"topic79_{complexity}.c"
        binary = tmp_path / f"topic79_{complexity}"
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
def test_topic_79_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_79 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_79.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_79.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 9
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert entries[8]["expected"] == {"failure_kind": "signed_overflow"}
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_79_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_79 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_79.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "signed_overflow": 1}


def test_topic_79_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_79", "family_topic_79")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "signed_overflow": 1}] * 4
