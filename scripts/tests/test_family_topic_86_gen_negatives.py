"""Verified mutation fan-out for ASan heap-buffer-overflow topic 86."""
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


def test_topic_86_attaches_test_and_negative_generators():
    import family_topic_86 as family

    assert callable(getattr(family.family_topic_86, "gen_tests", None))
    assert callable(getattr(family.family_topic_86, "gen_negatives", None))


def test_topic_86_oracle_witnesses_int_bounds_exact_residue_states_and_tiers():
    import family_topic_86 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_86(seeds[0], 0, level) for level in range(4)] == [170, 101, 171, 99]
    assert [family._oracle_topic_86(seeds[1], 0, level) for level in range(4)] == [45, 36, 46, 24]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        mod = family._level_params(idx)[3]
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_86_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_86_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_86(seed, idx, level) for seed in current}) >= 2


def test_topic_86_repair_claim_and_single_node_arena_are_truthful():
    import family_topic_86 as family

    for complexity in range(4):
        code = family.family_topic_86(0, complexity)["code"]
        assert "unsigned byte_cursor" in code
        assert "byte_cursor += 1U;" in code
        assert "while (byte_cursor >= 40U) byte_cursor -= 40U;" in code
        assert "(int)i *" not in code
    level3 = family.family_topic_86(0, 3)
    level2 = family.family_topic_86(0, 2)
    assert "unsigned char *buf = calloc(n, sizeof *buf);" in level2["code"]
    assert "implements the repair" in level3["reasoning"]
    assert level3["code"].count("malloc(") == 1
    assert "struct Node_0 *nodes = malloc(n * sizeof *nodes);" in level3["code"]
    assert "head = &nodes[i];" in level3["code"]
    assert "while (sum >= count)" in level3["code"]
    assert "sum / count" not in level3["code"]
    assert level3["code"].count("free(nodes);") == 1


def test_topic_86_missing_bounds_hooks_undersize_only_the_destination():
    import family_topic_86 as family

    expected = (
        "unsigned char *buf = malloc(n - 1u);",
        "unsigned char *kept = malloc(keep - 1u);",
        "struct Cell_0 *cells = malloc((n - 1u) * sizeof *cells);",
        "struct Node_0 *nodes = malloc((n - 1u) * sizeof *nodes);",
    )
    for complexity, needle in enumerate(expected):
        code = family.family_topic_86(0, complexity)["code"]
        mutated = family._undersize_topic_86_allocation(code, 0, complexity)
        assert needle not in code
        assert mutated.count(needle) == 1
    assert family._missing_bounds_witness_oracle(0, 0, 0) == {
        "failure_kind": "missing_bounds_check"}


def test_topic_86_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_86 as family

    for complexity in range(4):
        quad = family.family_topic_86(0, complexity)
        source = tmp_path / f"topic86_{complexity}.c"
        binary = tmp_path / f"topic86_{complexity}"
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
def test_topic_86_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_86 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_missing_bounds_evidence", lambda *args, **kwargs: (True, "mocked-asan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_86.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_86.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 16
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "missing_bounds_check"}] * 8)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_bounds_check"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_86_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_86 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_86.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1}


def test_topic_86_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_86", "family_topic_86")

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1}] * 4
