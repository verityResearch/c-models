"""Verified mutation fan-out for process-creation topic 53."""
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


def test_topic_53_attaches_test_and_negative_generators():
    import family_topic_53 as family

    assert callable(getattr(family.family_topic_53, "gen_tests", None))
    assert callable(getattr(family.family_topic_53, "gen_negatives", None))


def test_topic_53_oracle_witnesses_signed_bounds_and_tiers():
    import family_topic_53 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_53(seeds[0], 0, tier) for tier in range(4)] == [68, 22, 906, 137]
    assert [family._oracle_topic_53(seeds[1], 0, tier) for tier in range(4)] == [34, 137, 464, 69]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        for tier in range(4):
            assert len({family._oracle_topic_53(seed, idx, tier) for seed in current}) >= 2


def test_topic_53_process_contract_arena_and_normalization_are_bound():
    import family_topic_53 as family

    for complexity in range(4):
        code = family.family_topic_53(0, complexity)["code"]
        assert code.count("seed %") == 1
        assert "pid_t child = fork();" in code
        assert "execl(\"/bin/sh\"" in code
        assert "waitpid(child, &status, 0)" in code
        assert "errno == EINTR" in code
        assert "waited != child || !WIFEXITED(status)" in code
        assert "result == 127 ? -1 : result" in code
    tier3 = family.family_topic_53(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "head = &nodes[i];" in tier3
    assert "free(nodes);" in tier3


def test_topic_53_appends_without_shifting_existing_registry():
    from candidate_families import FAMILIES

    names = [family.__name__ for family in FAMILIES]
    assert len(names) == 130
    assert names[-2] == "family_topic_99"
    assert names[-1] == "family_topic_53"
    assert names[:-1] == sorted(names[:-1])


def test_topic_53_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_53 as family

    for complexity in range(4):
        quad = family.family_topic_53(0, complexity)
        source = tmp_path / f"topic53_{complexity}.c"
        binary = tmp_path / f"topic53_{complexity}"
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
            [str(binary)], capture_output=True, text=True, timeout=30,
            check=False, env=env,
        )
        assert executed.returncode == 0, executed.stdout + executed.stderr


@pytest.mark.parametrize("complexity", range(4))
def test_topic_53_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_53 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_53.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_53.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 8
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_53_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_53 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_53.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 8, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_53_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_53", "family_topic_53")

    assert [result["row_count"] for result in results] == [8] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1}] * 4
