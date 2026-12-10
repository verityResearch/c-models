"""Verified mutation fan-out for DMA-descriptor topic 69."""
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


def test_topic_69_attaches_test_and_negative_generators():
    import family_topic_69 as family

    assert callable(getattr(family.family_topic_69, "gen_tests", None))
    assert callable(getattr(family.family_topic_69, "gen_negatives", None))


def test_topic_69_oracle_witnesses_int_bounds_branches_and_tiers():
    import family_topic_69 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_69(seeds[0], 0, tier) for tier in range(4)] == [650, 131, 295, 387]
    assert [family._oracle_topic_69(seeds[1], 0, tier) for tier in range(4)] == [1870, 375, 783, 1119]
    assert [
        sum(
            family._oracle_topic_69(seed, 0, tier)
            != (family._oracle_topic_69(seed, 0, tier) & 0xFF)
            for seed in seeds
        )
        for tier in range(4)
    ] == [3, 2, 3, 3]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        combined = [set() for _ in range(4)]
        for seed in current:
            for tier, states in enumerate(family._topic_69_branch_states(seed, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_69(seed, idx, tier) for seed in current}) >= 2
            assert any(
                family._oracle_topic_69(seed, idx, tier)
                != family._oracle_topic_69_without_window_validation(seed, idx, tier)
                for seed in current
            )


def test_topic_69_missing_validation_hook_removes_only_window_gate():
    import family_topic_69 as family

    for tier in range(4):
        source = family.family_topic_69(0, tier)["code"]
        mutated = family._remove_topic_69_window_validation(source)
        assert mutated != source
        assert "length != 0u" in mutated or "length == 0u" in mutated
        assert "offset + length" not in mutated


def test_topic_69_cast_hook_narrows_only_successful_public_result():
    import family_topic_69 as family

    result_names = ("total", "total", "result", "acc")
    for tier, result_name in enumerate(result_names):
        source = family.family_topic_69(0, tier)["code"]
        needle = f"    return {result_name};\n"
        replacement = (
            f"    return (int)(unsigned char){result_name};\n")
        assert source.count(needle) == 1

        mutated = family._narrow_topic_69_public_result(source, tier)

        assert mutated.count(replacement) == 1
        assert needle not in mutated
        if tier == 3:
            assert "if (arena == NULL) return -1;" in mutated
            assert "if (head == NULL) { free(arena); return 0; }" in mutated

        with pytest.raises(ValueError, match="successful return"):
            family._narrow_topic_69_public_result(
                source.replace(needle, "    return 0;\n", 1), tier)


def test_topic_69_window_chain_accounting_and_arena_contracts_are_bound():
    import family_topic_69 as family

    tier0 = family.family_topic_69(0, 0)["code"]
    assert tier0.count(family._c_seed_init()) == 1
    assert "uint32_t next_length = s + s;" in tier0
    assert "while (next_length >= 512u)" in tier0
    tier1 = family.family_topic_69(0, 1)["code"]
    assert "i >> 1" in tier1
    assert "recs[i + 1u].chain == 0" in tier1
    tier2 = family.family_topic_69(0, 2)["code"]
    assert "acct[c].bytes > acct[busiest].bytes" in tier2
    assert "valid_count * 7" not in tier2
    assert "for (int k = 0; k < 7; ++k) result += valid_count;" in tier2
    tier3 = family.family_topic_69(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct Desc_0[5]))" in tier3
    assert "struct Desc_0 *node = &arena[used++];" in tier3
    assert "_push_0" not in tier3
    assert "_free_list_0" not in tier3
    assert "sum / count" not in tier3
    assert "while (sum >= count)" in tier3
    assert "free(arena);" in tier3


def test_topic_69_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_69 as family

    for complexity in range(4):
        quad = family.family_topic_69(0, complexity)
        source = tmp_path / f"topic69_{complexity}.c"
        binary = tmp_path / f"topic69_{complexity}"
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
def test_topic_69_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_69 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_69.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_69.gen_negatives(idx=0, complexity=complexity)

    cast_expected = [
        test.expected & 0xFF
        for test in tests
        if test.expected != (test.expected & 0xFF)
    ]
    assert len(entries) == 9 + len(cast_expected)
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert [
        entry["expected"] for entry in entries
        if entry["spec_failure_mode"] == "type_unsafe_cast"
    ] == cast_expected
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_input_validation", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_69_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_69 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_69.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == (12, 11, 12, 12)[complexity], telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "missing_input_validation": 1,
        "type_unsafe_cast": 1,
    }


def test_topic_69_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_69", "family_topic_69")

    assert [result["row_count"] for result in results] == [12, 11, 12, 12]
    assert [result["emitted_by_mode"] for result in results] == [
        {
            "off_by_one": 1,
            "missing_input_validation": 1,
            "type_unsafe_cast": 1,
        }
    ] * 4
