"""Verified mutation fan-out for printf-pointer topic 50."""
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


def test_topic_50_attaches_test_and_negative_generators():
    import family_topic_50 as family

    assert callable(getattr(family.family_topic_50, "gen_tests", None))
    assert callable(getattr(family.family_topic_50, "gen_negatives", None))


def test_topic_50_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_50 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_50(seeds[0], 0, tier) for tier in range(4)] == [11, 5, 112, 162]
    assert [family._oracle_topic_50(seeds[1], 0, tier) for tier in range(4)] == [8, 3, 82, 132]
    for idx in (0, 31, 255, 1023, 4999):
        for tier in range(4):
            assert len({
                family._oracle_topic_50(seed, idx, tier)
                for seed in family._seeds_for_idx(idx)
            }) >= 2


def test_topic_50_width_reuse_arena_and_normalization_are_bound():
    import family_topic_50 as family

    for complexity in range(4):
        code = family.family_topic_50(0, complexity)["code"]
        assert code.count("seed %") == 1
    tier2 = family.family_topic_50(0, 2)["code"]
    assert tier2.count("snprintf(") == 1
    assert "int separator_width;" in tier2
    assert "trace += (long)c->width + (long)c->separator_width;" in tier2
    tier3 = family.family_topic_50(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "head = &nodes[i];" in tier3
    assert "free(nodes);" in tier3


def test_topic_50_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_50 as family

    for complexity in range(4):
        quad = family.family_topic_50(0, complexity)
        source = tmp_path / f"topic50_{complexity}.c"
        binary = tmp_path / f"topic50_{complexity}"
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
def test_topic_50_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_50 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_50.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_50.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_50_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_50 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_50.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_50_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_50", "family_topic_50")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
