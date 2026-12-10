"""Verified mutation fan-out for exact bitwise-tracing topic 89."""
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


def test_topic_89_attaches_test_and_negative_generators():
    import family_topic_89 as family

    assert callable(getattr(family.family_topic_89, "gen_tests", None))
    assert callable(getattr(family.family_topic_89, "gen_negatives", None))


def test_topic_89_witnesses_cover_declared_search_states_and_all_tiers():
    import family_topic_89 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    expected = [
        [family._oracle_topic_89(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ]
    assert expected == [
        [628901813, 1181875647, 1060456929, 566317284],
        [2136954985, 619943215, 1463775841, 795460897],
    ]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        covered = [set() for _ in range(4)]
        for seed in current:
            for level, states in enumerate(family._topic_89_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == [set(states) for states in family._reachable_states_for_idx(idx)]
        for level in range(4):
            assert len({family._oracle_topic_89(seed, idx, level) for seed in current}) >= 2


def test_topic_89_single_node_arena_preserves_recursive_shape():
    import family_topic_89 as family

    level3 = family.family_topic_89(0, 3)
    assert level3["code"].count("malloc(") == 1
    assert "struct BitNode_0 *nodes = malloc(sizeof(struct BitNode_0[5]));" in level3["code"]
    assert "head = &nodes[i];" in level3["code"]
    assert "or_masked_0(head->next, h)" in level3["code"]
    assert level3["code"].count("free(nodes);") == 1


def test_topic_89_repaired_tiers_use_bounded_rotation_and_salt_cursors():
    import family_topic_89 as family

    level1 = family.family_topic_89(0, 1)["code"]
    level2 = family.family_topic_89(0, 2)["code"]
    level3 = family.family_topic_89(0, 3)["code"]
    assert "unsigned rotation = 1U;" in level1
    assert "i % 7" not in level1
    assert "popcount_0(words[i]) % 2" not in level1
    assert "uint32_t salt = 0U;" in level2
    assert "(uint32_t)i * 2654435761U" not in level2
    assert "i % 2" not in level2
    assert "unsigned rotation = 1U;" in level3
    assert "i % 5" not in level3


def test_topic_89_type_cast_mutation_narrows_only_entry_returns():
    import family_topic_89 as family
    from mutation_library import narrow_entry_return_expressions

    for complexity in range(4):
        code = family.family_topic_89(0, complexity)["code"]
        mutated = narrow_entry_return_expressions(code, "f_0")
        assert mutated != code
        assert "return (int)(unsigned char)(" in mutated
        assert all(
            (family._oracle_topic_89(seed, 0, complexity) & 0xFF)
            != family._oracle_topic_89(seed, 0, complexity)
            for seed in family._seeds_for_idx(0)
        )


def test_topic_89_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_89 as family

    for complexity in range(4):
        quad = family.family_topic_89(0, complexity)
        source = tmp_path / f"topic89_{complexity}.c"
        binary = tmp_path / f"topic89_{complexity}"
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
def test_topic_89_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_89 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_89.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_89.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 16
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [test.expected & 0xFF for test in tests])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_89_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_89 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_89.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "type_unsafe_cast": 1}


def test_topic_89_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_89", "family_topic_89")

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "type_unsafe_cast": 1}] * 4
