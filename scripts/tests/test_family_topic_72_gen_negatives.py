"""Verified mutation fan-out for parity-hack archaeology topic 72."""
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


def test_topic_72_attaches_test_and_negative_generators():
    import family_topic_72 as family

    assert callable(getattr(family.family_topic_72, "gen_tests", None))
    assert callable(getattr(family.family_topic_72, "gen_negatives", None))


def test_topic_72_oracle_witnesses_uint32_bounds_branches_and_tiers():
    import family_topic_72 as family

    values = family._inputs_for_idx(0)
    assert values[:3] == (0, 0xFFFFFFFF, 0x80000000)
    assert len(values) == 8
    assert [family._oracle_topic_72(values[0], 0, tier) for tier in range(4)] == [3, 1, 15, 1]
    assert [family._oracle_topic_72(values[1], 0, tier) for tier in range(4)] == [7, 0, 0, 1]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._inputs_for_idx(idx)
        combined = [set() for _ in range(4)]
        for value in current:
            for tier, states in enumerate(family._topic_72_branch_states(value, idx)):
                combined[tier].update(states)
        assert combined == [{False, True}] * 4
        for tier in range(4):
            assert len({family._oracle_topic_72(value, idx, tier) for value in current}) >= 2


def test_topic_72_dense_filter_records_and_arena_contracts_are_bound():
    import family_topic_72 as family

    tier0 = family.family_topic_72(0, 0)["code"]
    assert "int p = parity_0(w);" in tier0
    tier1 = family.family_topic_72(0, 1)["code"]
    assert "return w & 0xFFFFu;" in tier1
    assert "if (popcount_0(w) >= 8)" in tier1
    assert "popcount_0(w) % 2 == 1" not in tier1
    tier2 = family.family_topic_72(0, 2)["code"]
    assert "recs[i].parity = parity_0(w);" in tier2
    assert "recs[i].weight = popcount_0(w);" in tier2
    tier3 = family.family_topic_72(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct WNode_0[4]))" in tier3
    assert "struct WNode_0 *node = &arena[i];" in tier3
    assert "push_0" not in tier3
    assert "free(arena);" in tier3


def test_topic_72_uses_bounded_non_product_reductions():
    import family_topic_72 as family

    for tier in (0, 1):
        source = family.family_topic_72(0, tier)["code"]
        assert "if (p != 0)" in source
        assert "(uint32_t)p * (i + 1u)" not in source
        assert "if (acc >= 17u) acc -= 17u;" in source
    tier3 = family.family_topic_72(0, 3)["code"]
    assert "while (total >= count) { total -= count; ++mean; }" in tier3
    assert "return total / count;" not in tier3
    assert "return acc % 17;" not in tier3


def test_topic_72_type_cast_narrows_only_the_public_input():
    import family_topic_72 as family

    expected_differences = (4, 3, 1, 1)
    values = family._inputs_for_idx(0)
    for tier, expected in enumerate(expected_differences):
        assert sum(
            family._oracle_topic_72_narrow_input(value, 0, tier)
            != family._oracle_topic_72(value, 0, tier)
            for value in values
        ) == expected
        source = family.family_topic_72(0, tier)["code"]
        mutated = family._narrow_topic_72_input_to_byte(source, 0)
        assert "derive_0(x, i)" in source
        assert "derive_0(x, i)" not in mutated
        assert "derive_0((uint8_t)x, i)" in mutated


def test_topic_72_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_72 as family

    for complexity in range(4):
        quad = family.family_topic_72(0, complexity)
        source = tmp_path / f"topic72_{complexity}.c"
        binary = tmp_path / f"topic72_{complexity}"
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
def test_topic_72_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_72 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_72.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_72.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    narrowed = [
        family._oracle_topic_72_narrow_input(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_72_narrow_input(test.input, 0, complexity)
        != test.expected
    ]
    assert len(entries) == 8 + len(doubled) + len(narrowed)
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + doubled + narrowed)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_72_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_72 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_72.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_72.gen_tests(idx=0, complexity=complexity)
    assert len(entries) == (20, 16, 15, 13)[complexity], telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "type_unsafe_cast": 1}


def test_topic_72_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_72", "family_topic_72")

    assert [result["row_count"] for result in results] == [20, 16, 15, 13]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "type_unsafe_cast": 1}] * 4
