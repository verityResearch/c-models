"""Verified mutation fan-out for signal-handling topic 54."""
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


def test_topic_54_attaches_test_and_negative_generators():
    import family_topic_54 as family

    assert callable(getattr(family.family_topic_54, "gen_tests", None))
    assert callable(getattr(family.family_topic_54, "gen_negatives", None))


def test_topic_54_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_54 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_54(seeds[0], 0, tier) for tier in range(4)] == [1, 5, 12, 1]
    assert [family._oracle_topic_54(seeds[1], 0, tier) for tier in range(4)] == [4, 8, 27, 15]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        for tier in range(4):
            assert len({family._oracle_topic_54(seed, idx, tier) for seed in current}) >= 2


def test_topic_54_sigaction_contract_and_arena_are_bound():
    import family_topic_54 as family

    for complexity in range(4):
        code = family.family_topic_54(0, complexity)["code"]
        assert "signal(SIGTERM" not in code
        assert "sigaction(SIGTERM, &action, &previous)" in code
        assert "sigaction(SIGTERM, &previous, NULL)" in code
        handler = code.split("static void handler_0", 1)[1].split("}\n", 1)[0]
        assert "g_count_0 =" in handler
        assert "sigaction(" not in handler
        assert "signal(" not in handler
    tier3 = family.family_topic_54(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "if (count <= 0) return 0;" in tier3
    assert "struct Node_0 *nodes = malloc" in tier3
    assert "if (nodes == NULL) return -1;" in tier3
    assert "head = &nodes[t - 1];" in tier3
    assert "free(nodes);" in tier3


def test_topic_54_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_54 as family

    for complexity in range(4):
        quad = family.family_topic_54(0, complexity)
        source = tmp_path / f"topic54_{complexity}.c"
        binary = tmp_path / f"topic54_{complexity}"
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
def test_topic_54_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_54 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_54.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_54.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_54_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_54 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_54.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_54_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_54", "family_topic_54")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
