"""Verified mutation fan-out for bit-manipulation topic 57."""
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


def test_topic_57_attaches_test_and_negative_generators():
    import family_topic_57 as family

    assert callable(getattr(family.family_topic_57, "gen_tests", None))
    assert callable(getattr(family.family_topic_57, "gen_negatives", None))


def test_topic_57_oracle_witnesses_signed_bounds_selector_and_tiers():
    import family_topic_57 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_57(seeds[0], 0, tier) for tier in range(4)] == [166, 166, 161, 2]
    assert [family._oracle_topic_57(seeds[1], 0, tier) for tier in range(4)] == [165, 150, 82, 253]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        partitions = []
        for seed in current:
            values = family._topic_57_values(seed, idx)
            or_mask = 0
            for value in values:
                or_mask |= value
            selector = family._merge_topic_57(or_mask, family._topic_57_mask(idx))
            partitions.extend(bool(value & selector) for value in values)
        assert True in partitions
        assert False in partitions
        for tier in range(4):
            assert len({family._oracle_topic_57(seed, idx, tier) for seed in current}) >= 2


def test_topic_57_mask_and_arena_contracts_are_bound():
    import family_topic_57 as family

    for idx in (0, 1, 31, 255, 4999):
        mask = family._topic_57_mask(idx)
        assert mask & 0x11 == 0x11
        assert mask & 0x22 == 0
    tier3 = family.family_topic_57(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(struct Node_0[5]))" in tier3
    assert "head = &nodes[i];" in tier3
    assert "free(nodes);" in tier3
    assert "push_0" not in tier3


def test_topic_57_uses_unsigned_modulo_and_phase_surfaces():
    import family_topic_57 as family

    for tier in range(4):
        source = family.family_topic_57(0, tier)["code"]
        assert "((unsigned)seed + (unsigned)i * 1u + 0u) & 0xFFu" in source
        assert "((seed % 256) + 256) % 256" not in source
    for tier in (0, 1):
        source = family.family_topic_57(0, tier)["code"]
        assert "unsigned phase = 0u;" in source
        assert "switch (phase)" in source
        assert "switch (i % 3)" not in source
        assert "if (phase == 3u) phase = 0u;" in source


def test_topic_57_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_57 as family

    for complexity in range(4):
        quad = family.family_topic_57(0, complexity)
        source = tmp_path / f"topic57_{complexity}.c"
        binary = tmp_path / f"topic57_{complexity}"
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
def test_topic_57_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_57 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_57.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_57.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    assert [entry["expected"] for entry in entries] == [test.expected + 1 for test in tests] + doubled
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one", "wrong_arithmetic_op"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_57_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_57 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_57.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 16, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1, "wrong_arithmetic_op": 1}


def test_topic_57_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_57", "family_topic_57")

    assert [result["row_count"] for result in results] == [16] * 4
    assert [result["emitted_by_mode"] for result in results] == [{"off_by_one": 1, "wrong_arithmetic_op": 1}] * 4
