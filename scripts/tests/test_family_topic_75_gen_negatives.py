"""Verified mutation fan-out for manual-vectorization topic 75."""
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


def test_topic_75_attaches_test_and_negative_generators():
    import family_topic_75 as family

    assert callable(getattr(family.family_topic_75, "gen_tests", None))
    assert callable(getattr(family.family_topic_75, "gen_negatives", None))


def test_topic_75_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_75 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_75(seeds[0], 0, tier) for tier in range(4)] == [2354, 2299, 2332, 803]
    assert [family._oracle_topic_75(seeds[1], 0, tier) for tier in range(4)] == [1466, 1111, 1450, 607]
    assert [
        sum(
            family._oracle_topic_75(seed, 0, tier)
            != (family._oracle_topic_75(seed, 0, tier) & 0xFF)
            for seed in seeds
        )
        for tier in range(4)
    ] == [8, 7, 8, 6]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_75_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_75(seed, idx, tier) for seed in current}) >= 2
        assert any(
            family._oracle_topic_75(seed, idx, 0)
            != family._oracle_topic_75(seed, idx, 3)
            for seed in current
        )


def test_topic_75_cast_hook_narrows_only_successful_public_result():
    import family_topic_75 as family

    needles = (
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(sum_sq - hmax);\n",
        "    return (int)result;\n",
    )
    replacements = (
        "    return (int)(unsigned char)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(unsigned char)(acc0 + acc1 + acc2 + acc3);\n",
        "    return (int)(unsigned char)(sum_sq - hmax);\n",
        "    return (int)(unsigned char)result;\n",
    )
    for tier, (needle, replacement) in enumerate(zip(needles, replacements)):
        source = family.family_topic_75(0, tier)["code"]
        assert source.count(needle) == 1

        mutated = family._narrow_topic_75_public_result(source, tier)

        assert mutated.count(replacement) == 1
        assert needle not in mutated
        if tier == 3:
            assert "if (lanes == NULL) return -1;" in mutated
            assert "free(lanes);" in mutated

        with pytest.raises(ValueError, match="successful return"):
            family._narrow_topic_75_public_result(
                source.replace(needle, "    return 0;\n", 1), tier)


def test_topic_75_blend_max_and_filtered_tree_contracts_are_bound():
    import family_topic_75 as family

    tier0 = family.family_topic_75(0, 0)["code"]
    assert "for (; i + 3 < 12; i += 4)" in tier0
    assert "unsigned buf[12];" in tier0
    assert "unsigned cursor = vec_norm_0(seed);" in tier0
    assert "((seed % 23) + 23) % 23" not in tier0
    tier1 = family.family_topic_75(0, 1)["code"]
    assert "dst[i] = (src[i] >= thr) ? src[i] : 0;" in tier1
    tier2 = family.family_topic_75(0, 2)["code"]
    assert "if (v[lane] > L->mx[lane])" in tier2
    tier3 = family.family_topic_75(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "unsigned lane_mean = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) >> 2u;" in tier3
    assert "a[0] <= threshold ? a[0] : 0" in tier3
    assert "tree_sum_0(lanes, 4u, lane_mean)" in tier3
    assert "free(lanes);" in tier3


def test_topic_75_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_75 as family

    for complexity in range(4):
        quad = family.family_topic_75(0, complexity)
        source = tmp_path / f"topic75_{complexity}.c"
        binary = tmp_path / f"topic75_{complexity}"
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
def test_topic_75_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_75 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_75.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_75.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    narrowed = [
        test.expected & 0xFF for test in tests
        if test.expected != (test.expected & 0xFF)
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + narrowed)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_75_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_75 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_75.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == (24, 23, 24, 22)[complexity], telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "type_unsafe_cast": 1,
    }


def test_topic_75_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_75", "family_topic_75")

    assert [result["row_count"] for result in results] == [24, 23, 24, 22]
    assert [result["emitted_by_mode"] for result in results] == [
        {
            "off_by_one": 1,
            "wrong_arithmetic_op": 1,
            "type_unsafe_cast": 1,
        }
    ] * 4
