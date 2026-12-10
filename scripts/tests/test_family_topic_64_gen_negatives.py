"""Verified mutation fan-out for happens-before topic 64."""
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


def test_topic_64_attaches_test_and_negative_generators():
    import family_topic_64 as family

    assert callable(getattr(family.family_topic_64, "gen_tests", None))
    assert callable(getattr(family.family_topic_64, "gen_negatives", None))


def test_topic_64_oracle_witnesses_signed_bounds_tokens_chains_and_tiers():
    import family_topic_64 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_64(seeds[0], 0, tier) for tier in range(4)] == [10, 20, 25, 10]
    assert [family._oracle_topic_64(seeds[1], 0, tier) for tier in range(4)] == [5, 15, 20, 5]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        token_states = set()
        chain_states = set()
        for seed in current:
            _, flags = family._topic_64_payloads_flags(seed, idx)
            intact = True
            for flag in flags:
                token_states.add(flag != 0)
                chain_states.add(intact and flag != 0)
                if flag == 0:
                    intact = False
        assert token_states == {False, True}
        assert chain_states == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_64(seed, idx, tier) for seed in current}) >= 2


def test_topic_64_happens_before_clock_and_arena_contracts_are_bound():
    import family_topic_64 as family

    for tier in range(4):
        code = family.family_topic_64(0, tier)["code"]
        assert "memory_order_release" in code
        assert "memory_order_acquire" in code
    tier2 = family.family_topic_64(0, 2)
    assert "formal C11 release sequence" in tier2["reasoning"]
    tier3 = family.family_topic_64(0, 3)
    assert "including for a zero token" in tier3["reasoning"]
    assert tier3["code"].count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct msg_0[5]))" in tier3["code"]
    assert "struct msg_0 *node = &nodes[i];" in tier3["code"]
    assert "seen != 0 && clock == i" in tier3["code"]
    assert "published" not in tier3["code"]
    assert "free(nodes);" in tier3["code"]


def test_topic_64_missing_input_validation_is_defined_and_discriminating():
    import family_topic_64 as family

    expected_differences = (7, 6, 4, 7)
    for tier, expected in enumerate(expected_differences):
        seeds = family._seeds_for_idx(0)
        assert sum(
            family._oracle_topic_64_unvalidated(seed, 0, tier)
            != family._oracle_topic_64(seed, 0, tier)
            for seed in seeds
        ) == expected
        source = family.family_topic_64(0, tier)["code"]
        safe = family._c_seed_init(40)
        unsafe = family._c_seed_init(40, normalized=False)
        mutated = family._remove_topic_64_input_normalization(source, 40)
        assert source.count(safe) == 1
        assert safe not in mutated
        assert mutated.count(unsafe) == 1


def test_topic_64_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_64 as family

    for complexity in range(4):
        quad = family.family_topic_64(0, complexity)
        source = tmp_path / f"topic64_{complexity}.c"
        binary = tmp_path / f"topic64_{complexity}"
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
def test_topic_64_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_64 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_64.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_64.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    unvalidated = [
        family._oracle_topic_64_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_64_unvalidated(test.input, 0, complexity)
        != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "missing_input_validation",
    }


@pytest.mark.parametrize("complexity", range(4))
def test_topic_64_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_64 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_64.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_64.gen_tests(idx=0, complexity=complexity)
    expected_rows = (23, 22, 19, 23)[complexity]
    assert len(entries) == expected_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "missing_input_validation": 1,
    }


def test_topic_64_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_64", "family_topic_64")

    assert [result["row_count"] for result in results] == [23, 22, 19, 23]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "missing_input_validation": 1,
    }] * 4
