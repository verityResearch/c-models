"""Verified mutation fan-out for restrict-vectorization topic 77."""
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


def test_topic_77_attaches_test_and_negative_generators():
    import family_topic_77 as family

    assert callable(getattr(family.family_topic_77, "gen_tests", None))
    assert callable(getattr(family.family_topic_77, "gen_negatives", None))


def test_topic_77_oracle_witnesses_int_bounds_branches_and_levels():
    import family_topic_77 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_77(seeds[0], 0, level) for level in range(4)] == [30, 12, 6, 27]
    assert [family._oracle_topic_77(seeds[1], 0, level) for level in range(4)] == [24, 14, 16, 18]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for level, states in enumerate(family._topic_77_branch_states(seed, idx)):
                combined[level].update(states)
        assert combined == [{False, True}] * 4
        for level in range(4):
            assert len({family._oracle_topic_77(seed, idx, level) for seed in current}) >= 2


def test_topic_77_restrict_pipeline_contracts_are_bound():
    import family_topic_77 as family

    level0 = family.family_topic_77(0, 0)["code"]
    assert "const int *restrict src, int *restrict dst" in level0
    assert "dst[i] = (int)term;" in level0
    assert "term = restrict_reduce_0(term);" in level0
    assert "int lane_buf = s_buf + 1 + 0;" in level0
    assert "fused_sum_0(buf, mapped, 6)" in level0
    level1 = family.family_topic_77(0, 1)["code"]
    assert "compact_0(buf, 7, kept)" in level1
    assert "if (src[i] % 2 != 0)" in level1
    level2 = family.family_topic_77(0, 2)["code"]
    assert "const int *restrict a, const int *restrict b" in level2
    assert "unsigned fused = (unsigned)a[i] * 1U + (unsigned)b[i];" in level2
    assert "stride_max_0(c, 6)" in level2
    level3 = family.family_topic_77(0, 3)["code"]
    assert level3.count("malloc(") == 2
    assert "stencil_0(src, dst, n)" in level3
    assert "unsigned total = lo + (unsigned)src[i] + hi;" in level3
    assert level3.count("free(src);") == 2
    assert level3.count("free(dst);") == 1


def test_topic_77_signed_overflow_hook_removes_only_seed_normalization():
    import family_topic_77 as family

    for complexity in range(4):
        code = family.family_topic_77(0, complexity)["code"]
        expected_count = 2 if complexity == 2 else 1
        assert code.count("restrict_norm_0(seed)") == expected_count
        mutated = family._remove_topic_77_seed_normalization(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count("restrict_norm_0(seed)") == 0
        assert mutated.count(" = seed;") == expected_count
        assert mutated.count("restrict_norm_0(current_") == expected_count
        for seed in family._seeds_for_idx(0):
            expected = family._signed_overflow_witness_oracle(
                seed, 0, complexity)
            if seed == 2147483647:
                assert expected == {"failure_kind": "signed_overflow"}
            else:
                assert expected == family._oracle_topic_77(
                    seed, 0, complexity)
    with pytest.raises(ValueError, match="exactly 1 seed normalization"):
        family._remove_topic_77_seed_normalization(
            "int f_0(int seed) { return seed; }", 0, 0)


@pytest.mark.parametrize("idx", (0, 1))
@pytest.mark.parametrize("complexity", range(4))
def test_topic_77_signed_mutation_retains_other_witnesses(
    tmp_path: Path, idx, complexity,
):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_77 as family

    quad = family.family_topic_77(idx, complexity)
    mutated = family._remove_topic_77_seed_normalization(
        quad["code"], idx, complexity)
    safe_seeds = [
        seed for seed in family._seeds_for_idx(idx)
        if seed != 2147483647
    ]
    assertions = "\n".join(
        "    assert(f_%d(%d) == %d);" % (
            idx, seed, family._oracle_topic_77(seed, idx, complexity))
        for seed in safe_seeds
    )
    source = tmp_path / f"topic77_mutated_safe_{idx}_{complexity}.c"
    binary = tmp_path / f"topic77_mutated_safe_{idx}_{complexity}"
    source.write_text(
        mutated + "\n#include <assert.h>\nint main(void) {\n" +
        assertions + "\n    return 0;\n}\n",
        encoding="utf-8",
    )
    compiled = subprocess.run(
        [
            "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
            "-O1", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
            str(source), "-o", str(binary),
        ],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert compiled.returncode == 0, compiled.stdout + compiled.stderr
    executed = subprocess.run(
        [str(binary)], capture_output=True, text=True, timeout=15,
        check=False,
    )
    assert executed.returncode == 0, executed.stdout + executed.stderr


def test_topic_77_all_levels_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_77 as family

    for complexity in range(4):
        quad = family.family_topic_77(0, complexity)
        source = tmp_path / f"topic77_{complexity}.c"
        binary = tmp_path / f"topic77_{complexity}"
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
def test_topic_77_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_77 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_77.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_77.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 9
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert entries[8]["expected"] == {"failure_kind": "signed_overflow"}
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_77_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_77 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_77.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "signed_overflow": 1}


def test_topic_77_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_77", "family_topic_77")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "signed_overflow": 1}] * 4
