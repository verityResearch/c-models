"""Verified mutation fan-out for persistent-TLS topic 66."""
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


def test_topic_66_attaches_test_and_negative_generators():
    import family_topic_66 as family

    assert callable(getattr(family.family_topic_66, "gen_tests", None))
    assert callable(getattr(family.family_topic_66, "gen_negatives", None))


def test_topic_66_sequence_oracle_long_bounds_branches_and_tiers():
    import family_topic_66 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-9223372036854775808, 9223372036854775807)
    assert len(seeds) == 8
    assert [family._oracle_topic_66(seeds[0], 0, tier) for tier in range(4)] == [26, 86, 26, 18]
    assert [family._oracle_topic_66(seeds[1], 0, tier) for tier in range(4)] == [24, 24, 30, 27]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        for tier in range(4):
            outputs, branches = family._simulate_topic_66(current, idx, tier)
            assert branches == {False, True}
            assert len(set(outputs)) >= 2
            assert [family._oracle_topic_66(seed, idx, tier) for seed in current] == list(outputs)


def test_topic_66_prefix_renderer_and_wrapping_ring_contracts_are_bound():
    import family_topic_66 as family

    seeds = family._seeds_for_idx(0)
    renderer = family._topic_66_case_renderer(0)
    setup, call = renderer(seeds[1], "f_0")
    assert "(void)f_0((-9223372036854775807L - 1L));" in setup
    assert call == "f_0(9223372036854775807L)"
    tier3 = family.family_topic_66(0, 3)["code"]
    assert "enum { CAP = 5 };" in tier3
    assert "for (long i = 0; i < 6; ++i)" in tier3
    assert tier3.count("malloc(") == 1
    assert "free(ring);" in tier3
    assert "ring = NULL;" in tier3


def test_topic_66_missing_input_validation_replays_the_tls_prefix():
    import family_topic_66 as family

    seeds = family._seeds_for_idx(0)
    expected_first = (0, -13, -71, -79)
    for tier, first in enumerate(expected_first):
        assert family._oracle_topic_66_unvalidated(seeds[0], 0, tier) == first
        assert sum(
            family._oracle_topic_66_unvalidated(seed, 0, tier)
            != family._oracle_topic_66(seed, 0, tier)
            for seed in seeds
        ) == 7
        source = family.family_topic_66(0, tier)["code"]
        safe = family._c_base_init(97)
        unsafe = family._c_base_init(97, normalized=False)
        mutated = family._remove_topic_66_input_normalization(source, 97)
        assert source.count(safe) == 1
        assert safe not in mutated
        assert mutated.count(unsafe) == 1


def test_topic_66_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_66 as family

    for complexity in range(4):
        quad = family.family_topic_66(0, complexity)
        source = tmp_path / f"topic66_{complexity}.c"
        binary = tmp_path / f"topic66_{complexity}"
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
def test_topic_66_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_66 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_66.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_66.gen_negatives(idx=0, complexity=complexity)

    unvalidated = [
        family._oracle_topic_66_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_66_unvalidated(test.input, 0, complexity)
        != test.expected
    ]
    assert len(entries) == 15
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_66_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_66 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_66.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 15, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_input_validation": 1}


def test_topic_66_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_66", "family_topic_66")

    assert [result["row_count"] for result in results] == [15] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_input_validation": 1}] * 4
