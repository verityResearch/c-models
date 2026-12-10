"""Verified mutation fan-out for pthread-reduction topic 56."""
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


def test_topic_56_attaches_test_and_negative_generators():
    import family_topic_56 as family

    assert callable(getattr(family.family_topic_56, "gen_tests", None))
    assert callable(getattr(family.family_topic_56, "gen_negatives", None))


def test_topic_56_oracle_witnesses_signed_bounds_filter_and_tiers():
    import family_topic_56 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_56(seeds[0], 0, tier) for tier in range(4)] == [8, 0, 21, 9]
    assert [family._oracle_topic_56(seeds[1], 0, tier) for tier in range(4)] == [30, 35, 29, 32]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        items, mod, _, _ = family._topic_56_partials(0, idx)
        threshold = items * (mod // 2)
        partial_rows = [family._topic_56_partials(seed, idx)[2] for seed in current]
        assert any(any(partial < threshold for partial in row) for row in partial_rows)
        assert any(any(partial >= threshold for partial in row) for row in partial_rows)
        for tier in range(4):
            assert len({family._oracle_topic_56(seed, idx, tier) for seed in current}) >= 2


def test_topic_56_lifecycle_barrier_and_arena_contracts_are_bound():
    import family_topic_56 as family

    for complexity in range(4):
        code = family.family_topic_56(0, complexity)["code"]
        assert "create_failed = 1" in code
        assert "pthread_join(tids[t], NULL) != 0" in code
        assert "create_failed ||" in code
    tier1 = family.family_topic_56(0, 1)["code"]
    assert "if (works[t].partial >= 80)" in tier1
    tier3 = family.family_topic_56(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[3]))" in tier3
    assert "while (!wait_failed && q.finished < started)" in tier3
    assert "pthread_cond_wait(&q.cv, &q.lock)" in tier3
    assert "sum_total / cnt" not in tier3
    assert "while (cnt > 0 && mean_remainder >= (long)cnt)" in tier3
    assert "free(nodes);" in tier3


def test_topic_56_create_failure_returns_error_for_every_tier(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_56 as family

    harness = r'''
#include <assert.h>
#include <errno.h>
#include <pthread.h>
int f_0(int seed);
int __wrap_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
                          void *(*start_routine)(void *), void *arg) {
    (void)thread;
    (void)attr;
    (void)start_routine;
    (void)arg;
    return EAGAIN;
}
int main(void) { assert(f_0(0) == -1); return 0; }
'''
    for complexity in range(4):
        source = tmp_path / f"topic56_fail_{complexity}.c"
        binary = tmp_path / f"topic56_fail_{complexity}"
        source.write_text(family.family_topic_56(0, complexity)["code"] + harness, encoding="utf-8")
        compiled = subprocess.run(
            [
                "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-pthread", str(source), "-Wl,--wrap=pthread_create", "-o", str(binary),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        executed = subprocess.run([str(binary)], capture_output=True, text=True, timeout=15, check=False)
        assert executed.returncode == 0, executed.stdout + executed.stderr


def test_topic_56_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_56 as family

    for complexity in range(4):
        quad = family.family_topic_56(0, complexity)
        source = tmp_path / f"topic56_{complexity}.c"
        binary = tmp_path / f"topic56_{complexity}"
        source.write_text(quad["code"] + "\n" + quad["testbench"], encoding="utf-8")
        compiled = subprocess.run(
            [
                "gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
                "-fanalyzer", "-O1", "-fsanitize=address,undefined",
                "-fno-sanitize-recover=all", "-pthread", str(source), "-o", str(binary),
            ],
            capture_output=True, text=True, timeout=30, check=False,
        )
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        executed = subprocess.run(
            [str(binary)], capture_output=True, text=True, timeout=20,
            check=False, env=env,
        )
        assert executed.returncode == 0, executed.stdout + executed.stderr


@pytest.mark.parametrize("complexity", range(4))
def test_topic_56_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_56 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_56.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_56.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    assert len(entries) == 8 + len(doubled)
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + doubled)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_56_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_56 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_56.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    tests = family.family_topic_56.gen_tests(idx=0, complexity=complexity)
    assert len(entries) == 8 + sum(test.expected != 0 for test in tests), telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1}


def test_topic_56_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_56", "family_topic_56")

    assert [result["row_count"] for result in results] == [16, 13, 16, 16]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "wrong_arithmetic_op": 1}] * 4
