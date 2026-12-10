"""Verified mutation fan-out for locale-independent parsing topic 84."""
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


def test_topic_84_attaches_test_and_negative_generators():
    import family_topic_84 as family

    assert callable(getattr(family.family_topic_84, "gen_tests", None))
    assert callable(getattr(family.family_topic_84, "gen_negatives", None))


def test_topic_84_oracle_witnesses_int_bounds_reachable_states_and_tiers():
    import family_topic_84 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_84(seeds[0], 0, level) for level in range(4)] == [10, 2908, 1070, 2059]
    assert [family._oracle_topic_84(seeds[1], 0, level) for level in range(4)] == [5, 2847, 545, 2544]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        candidates = (-2147483648, 2147483647, *range(200))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_84_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_84_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_84(seed, idx, level) for seed in current}) >= 2


def test_topic_84_parser_contract_and_fixed_storage_are_truthful():
    import family_topic_84 as family

    level0 = family.family_topic_84(0, 0)["code"]
    assert "char buf[21];" in level0
    assert "malloc(" not in level0
    level1 = family.family_topic_84(0, 1)["code"]
    assert "up to two fractional" in level1
    assert "generated input always supplies exactly two" in level1
    assert "unsigned scaled[5];" in level1
    assert "malloc(" not in level1
    level2 = family.family_topic_84(0, 2)["code"]
    assert "struct Money_0 recs[5];" in level2
    assert "malloc(" not in level2


def test_topic_84_tier3_uses_one_exact_node_arena():
    import family_topic_84 as family

    code = family.family_topic_84(0, 3)["code"]
    assert code.count("malloc(") == 1
    assert "malloc(sizeof(struct Node_0[5]))" in code
    assert "n * sizeof *nodes" not in code
    assert "nodes[i].next = head;" in code
    assert "head = &nodes[i];" in code
    assert code.count("free(nodes);") == 1
    assert "push_0" not in code


def test_topic_84_positive_sources_use_bounded_decimal_arithmetic():
    import family_topic_84 as family

    for complexity in range(4):
        code = family.family_topic_84(0, complexity)["code"]
        assert "decimal_tens_0[10]" in code
        assert "whole_cursor" in code
        assert "(int)i *" not in code
        assert " / 10" not in code
        assert "whole % 10" not in code
        assert "cents % 10" not in code
        assert " * 100 +" not in code
    level1 = family.family_topic_84(0, 1)["code"]
    assert "decimal_hundreds_0[40]" in level1
    assert "return (scaled & 1U) != 0U;" in level1
    level2 = family.family_topic_84(0, 2)["code"]
    assert "whole_sum * 100" not in level2
    assert "decimal_hundreds_0[whole_sum] + cents_sum" in level2


def test_topic_84_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_84 as family

    for complexity in range(4):
        quad = family.family_topic_84(0, complexity)
        source = tmp_path / f"topic84_{complexity}.c"
        binary = tmp_path / f"topic84_{complexity}"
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
def test_topic_84_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_84 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_84.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_84.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    narrowed = [int(test.expected != 0) for test in tests]
    assert len(entries) == 8 + len(doubled) + len(narrowed)
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + doubled
        + narrowed)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast", "wrong_arithmetic_op"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_84_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_84 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_84.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_84.gen_tests(idx=0, complexity=complexity)
    assert len(entries) == (
        16 + sum(test.expected != 0 for test in tests)
    ), telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "type_unsafe_cast": 1,
        "wrong_arithmetic_op": 1,
    }


def test_topic_84_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_84", "family_topic_84")

    assert [result["row_count"] for result in results] == [24] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {
            "off_by_one": 1,
            "type_unsafe_cast": 1,
            "wrong_arithmetic_op": 1,
        }
    ] * 4
