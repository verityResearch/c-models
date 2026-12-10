"""Verified mutation fan-out for fences/RMW topic 65."""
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


def test_topic_65_attaches_test_and_negative_generators():
    import family_topic_65 as family

    assert callable(getattr(family.family_topic_65, "gen_tests", None))
    assert callable(getattr(family.family_topic_65, "gen_negatives", None))


def test_topic_65_oracle_witnesses_signed_bounds_branches_and_tiers():
    import family_topic_65 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_65(seeds[0], 0, tier) for tier in range(4)] == [3, 4, 16, 30]
    assert [family._oracle_topic_65(seeds[1], 0, tier) for tier in range(4)] == [9, 26, 28, 42]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        assert {family._topic_65_branch_states(seed, idx)[0] for seed in current} == {False, True}
        assert {family._topic_65_branch_states(seed, idx)[1] for seed in current} == {False, True}
        assert set().union(*(family._topic_65_branch_states(seed, idx)[2] for seed in current)) == {False, True}
        assert set().union(*(family._topic_65_branch_states(seed, idx)[3] for seed in current)) == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_65(seed, idx, tier) for seed in current}) >= 2


def test_topic_65_fence_threshold_cas_and_arena_contracts_are_bound():
    import family_topic_65 as family

    for tier in range(4):
        quad = family.family_topic_65(0, tier)
        assert "memory_order_release" in quad["code"]
        assert "memory_order_acquire" in quad["code"]
    tier2 = family.family_topic_65(0, 2)
    assert "do not create a cross-thread synchronizes-with edge" in tier2["code"]
    assert "if (v > 7)" in tier2["code"]
    tier3 = family.family_topic_65(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "arena = malloc(sizeof(struct AtomicNode_0[4]))" in tier3
    assert "struct AtomicNode_0 *node = &arena[i];" in tier3
    assert "(i == 0) ? 3" in tier3
    assert "while (reduced >= 28) reduced -= 28;" in tier3
    assert "% (31 - 3)" not in tier3
    assert tier3.index("atomic_store_explicit(&node->value") < tier3.index("atomic_thread_fence(memory_order_release)")
    assert "free(arena);" in tier3
    assert "push_0" not in tier3


def test_topic_65_input_mask_uses_tier_specific_failure_semantics():
    import family_topic_65 as family

    source = family.family_topic_65(0, 0)["code"]
    mutated = family._remove_topic_65_input_mask(source)
    assert "int xv = x & 0x07;" in source
    assert "int xv = x & 0x07;" not in mutated
    assert "int xv = x;" in mutated
    seeds = family._seeds_for_idx(0)
    assert [
        family._oracle_topic_65_unvalidated_tier0(seed, 0)
        for seed in seeds[:2]
    ] == [2, 1]
    for tier in (1, 2, 3):
        assert family._signed_overflow_witness_oracle(
            2147483647, 0, tier) == {"failure_kind": "signed_overflow"}


def test_topic_65_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_65 as family

    for complexity in range(4):
        quad = family.family_topic_65(0, complexity)
        source = tmp_path / f"topic65_{complexity}.c"
        binary = tmp_path / f"topic65_{complexity}"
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
def test_topic_65_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_65 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_65.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_65.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    if complexity == 0:
        guarded = [
            family._oracle_topic_65_unvalidated_tier0(test.input, 0)
            for test in tests
            if family._oracle_topic_65_unvalidated_tier0(test.input, 0)
            != test.expected
        ]
        guarded_mode = "missing_input_validation"
    else:
        guarded = [{"failure_kind": "signed_overflow"}]
        guarded_mode = "signed_overflow"
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + guarded)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", guarded_mode,
    }


@pytest.mark.parametrize("complexity", range(4))
def test_topic_65_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_65 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_65.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == (18 if complexity == 0 else 17), telemetry.summary()
    guarded_mode = (
        "missing_input_validation" if complexity == 0 else "signed_overflow")
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        guarded_mode: 1,
    }


def test_topic_65_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_65", "family_topic_65")

    assert [result["row_count"] for result in results] == [18, 17, 17, 17]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "wrong_arithmetic_op": 1,
         "missing_input_validation": 1},
        *[{"off_by_one": 1, "wrong_arithmetic_op": 1,
           "signed_overflow": 1}] * 3,
    ]
