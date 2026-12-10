"""Verified mutation fan-out for bounded interval-scheduler topic 94."""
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


def test_topic_94_attaches_test_and_negative_generators():
    import family_topic_94 as family

    assert callable(getattr(family.family_topic_94, "gen_tests", None))
    assert callable(getattr(family.family_topic_94, "gen_negatives", None))


def test_topic_94_witnesses_cover_exact_residue_states_and_all_tiers():
    import family_topic_94 as family

    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 50, 17, 0, 1, 2, 3)
    assert [
        [family._oracle_topic_94(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[22, 21, 35, 54], [20, 25, 7, 11]]
    observed_ops = set()
    observed_fold_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _slot_count = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, 4 + level))
        for seed in candidates:
            for level in range(4):
                states = family._topic_94_branch_states(seed, idx, level)
                reachable[level].update(states)
                observed_fold_states.update(states & {"fold_high", "fold_low"})
        for seed in current:
            for level in range(4):
                covered[level].update(family._topic_94_branch_states(seed, idx, level))
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_94(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert observed_fold_states == {"fold_high", "fold_low"}


def test_topic_94_tiers_preserve_distinct_scheduler_sequences_and_live_fold():
    import family_topic_94 as family

    quads = [family.family_topic_94(0, complexity) for complexity in range(4)]
    assert len({quad["code"] for quad in quads}) == 4
    assert [quad["code"].count("is_step_0(")
            for quad in quads] == [5, 6, 7, 8]
    fold_code = family._h_fold(0)
    assert "unsigned threshold = 3U + lane;" in fold_code
    assert "IS_UMOD_0 / 2U" not in fold_code
    assert all(quad["code"].count("malloc(") == 0 for quad in quads)
    assert all("pos * 2U" not in quad["code"] for quad in quads)
    assert all("state[0] + pos + pos" in quad["code"] for quad in quads)
    assert all("unsigned *state" not in quad["code"] for quad in quads)
    assert all("*checksum" not in quad["code"] for quad in quads)
    assert all("int (*operation)" not in quad["code"] for quad in quads)
    assert all("operation((int)" not in quad["code"] for quad in quads)
    assert all("switch (op)" in quad["code"] for quad in quads)


def test_topic_94_registry_coordinate_keeps_public_identity_only():
    import family_topic_94 as family

    code = family.family_topic_94(123_000_000_000, 3)["code"]
    assert "int f_123000000000(int seed)" in code
    assert "is_step_0(" in code
    assert "IS_MOD_0" in code
    assert "is_step_123000000000(" not in code
    assert "IS_MOD_123000000000" not in code


def test_topic_94_signed_overflow_hook_delays_start_normalization():
    import family_topic_94 as family

    code = family.family_topic_94(0, 0)["code"]
    mutated = family._delay_topic_94_interval_start_normalization(code, 0)

    assert code.count("unsigned start_raw = base;") == 1
    assert "unsigned start_raw = base;" not in mutated
    assert mutated.count("int start_raw = seed;") == 1
    assert mutated.count("start_raw += (int)i * 4;") == 1
    assert mutated.count("start_raw += (int)((i % 3U) * 6U);") == 1
    assert mutated.count(
        "starts[i] = (unsigned)is_norm_0(start_raw);") == 1
    assert mutated.count("unsigned duration_raw = base;") == 1
    assert family._signed_overflow_witness_oracle(2147483647, 0, 0) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(-2147483648, 0, 0) == (
        family._oracle_topic_94(-2147483648, 0, 0))
    assert family._signed_overflow_witness_oracle(0, 0, 0) == (
        family._oracle_topic_94(0, 0, 0))


@pytest.mark.parametrize("complexity", range(4))
def test_topic_94_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_94 as family

    quad = family.family_topic_94(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._delay_topic_94_interval_start_normalization(
            quad["code"], 0,
        ),
    }
    engine_module = mlib._activate_strict_engine()
    verifier = engine_module.VerificationEngine(
        container_mode=True,
        container_image=image,
    )
    result = engine_module.admit_c_quad(verifier, rejected_quad)

    assert result["admitted"] is False
    verification = result["verification"]
    assert verification["success"] is False
    assert verification["failure_kind"] == "testbench_rejection"
    assert verification["execution_attempted"] is True
    assert verification["layers"]["static_analysis"] is True
    assert verification["layers"]["compilation"] is True
    assert verification["layers"]["execution"] is False
    assert verification["errors"]


def test_topic_94_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_94 as family

    for complexity in range(4):
        quad = family.family_topic_94(0, complexity)
        source = tmp_path / f"topic94_{complexity}.c"
        binary = tmp_path / f"topic94_{complexity}"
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
def test_topic_94_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_94 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_94.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_94.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 9
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_94_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_94 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_94.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 9, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "signed_overflow": 1}


def test_topic_94_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_94", "family_topic_94")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "signed_overflow": 1}] * 4
