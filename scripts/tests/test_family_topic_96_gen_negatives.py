"""Verified mutation fan-out for the bounded delimiter parser topic 96."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from mutation_library import GenTelemetry, gcc_available
from scripts.tests.family_admission_parallel import run_full_admission_tiers
from scripts.topic_families import family_topic_96 as family


def test_topic_96_attaches_test_and_negative_generators():
    assert callable(getattr(family.family_topic_96, "gen_tests", None))
    assert callable(getattr(family.family_topic_96, "gen_negatives", None))


def test_topic_96_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 12, 59, 53, 1, 0, 2)
    assert [
        [family._oracle_topic_96(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[19, 34, 47, 3], [64, 28, 16, 49]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _token_count = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_96_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_96_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_96(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"before_balanced", "before_unbalanced", "after_balanced", "after_unbalanced"} <= observed_states
    assert {"before_matched", "before_errors", "before_nested", "before_span"} <= observed_states
    assert {"selected_delimiter", "selected_text", "token_changed", "token_same"} <= observed_states
    assert {"clip_high", "clip_low"} <= observed_states


def test_topic_96_tiers_use_real_stack_parser_and_live_clip_threshold():
    import mutation_library as mlib

    engine = mlib._activate_strict_engine()
    quads = [family.family_topic_96(0, complexity) for complexity in range(4)]
    assert len({quad["code"] for quad in quads}) == 4
    assert [quad["code"].count("ds_step_0(")
            for quad in quads] == [5, 6, 7, 8]
    for quad in quads:
        assert "char stack[DS_COUNT_0]" in quad["code"]
        assert "stack[depth - 1U] == expected" in quad["code"]
        assert "out.errors += (unsigned)depth" in quad["code"]
        assert "out.span_sum += (unsigned)(pos - starts[depth])" in quad["code"]
        assert "unsigned state[1]" in quad["code"]
        assert "unsigned checksum[1]" in quad["code"]
        assert "switch (op)" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert "seed %" not in quad["code"]
        assert "%" not in quad["code"]
        assert " * " not in quad["code"]
        assert "ISO C11" in quad["reasoning"]
        assert "SEI CERT ARR30-C" in quad["reasoning"]
        reasoning = engine.verify_reasoning(
            quad["reasoning"], require_citation=True)
        assert reasoning["passed"], reasoning
        assert "malloc(" not in quad["code"]
    clip_code = family.family_topic_96(10, 0)["code"]
    assert "unsigned threshold = 3U + lane;" in clip_code
    assert "%" not in clip_code
    assert "DS_UMOD_10 / 2U" not in clip_code


def test_topic_96_registry_coordinate_keeps_public_identity_only():
    code = family.family_topic_96(125_000_000_000, 3)["code"]
    assert "int f_125000000000(int seed)" in code
    assert "ds_step_0(" in code
    assert "DS_UMOD_0" in code
    assert "ds_step_125000000000(" not in code
    assert "DS_UMOD_125000000000" not in code


def test_topic_96_input_validation_hook_ignores_only_invalid_closers():
    for complexity in range(4):
        code = family.family_topic_96(0, complexity)["code"]
        mutated = family._remove_topic_96_closer_validation(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count("++out.errors") == code.count("++out.errors") - 1
        for seed in family._seeds_for_idx(0):
            assert family._oracle_topic_96_without_closer_validation(
                seed, 0, complexity
            ) != family._oracle_topic_96(seed, 0, complexity)


def test_topic_96_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for complexity in range(4):
        quad = family.family_topic_96(0, complexity)
        source = tmp_path / f"topic96_{complexity}.c"
        binary = tmp_path / f"topic96_{complexity}"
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
def test_topic_96_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_96.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_96.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 16
    assert [entry["expected"] for entry in entries[:8]] == [
        test.expected + 1 for test in tests]
    assert [entry["expected"] for entry in entries[8:]] == [
        family._oracle_topic_96_without_closer_validation(
            test.input, 0, complexity) for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_96_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_96.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_input_validation": 1}


def test_topic_96_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_96", "family_topic_96",
    )

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_input_validation": 1}] * 4
