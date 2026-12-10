"""Verified mutation fan-out for bounded state-machine topic 91."""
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


def test_topic_91_attaches_test_and_negative_generators():
    import family_topic_91 as family

    assert callable(getattr(family.family_topic_91, "gen_tests", None))
    assert callable(getattr(family.family_topic_91, "gen_negatives", None))


def test_topic_91_witnesses_cover_exact_residue_states_and_all_tiers():
    import family_topic_91 as family

    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 3, 0, 1, 2, 4, 5)
    assert [
        [family._oracle_topic_91(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[11, 9, 4, 20], [39, 22, 10, 21]]
    observed_ops = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _tape_len = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_91_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                covered[level].update(family._topic_91_branch_states(seed, idx, level))
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_91(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)


def test_topic_91_tiers_preserve_distinct_transition_sequences():
    import family_topic_91 as family

    quads = [family.family_topic_91(0, complexity) for complexity in range(4)]
    assert len({quad["code"] for quad in quads}) == 4
    assert [quad["code"].count("    state = sm_") for quad in quads] == [4, 5, 6, 7]
    assert all(quad["code"].count("malloc(") == 0 for quad in quads)


def test_topic_91_signed_overflow_hook_delays_tape_normalization():
    import family_topic_91 as family

    code = family.family_topic_91(0, 0)["code"]
    mutated = family._delay_topic_91_tape_normalization(code, 0)

    assert code.count("tape[i] = norm_0(base + offset);") == 1
    assert "tape[i] = norm_0(base + offset);" not in mutated
    assert mutated.count("int tape_raw = seed;") == 1
    assert mutated.count("tape_raw += (int)offset;") == 1
    assert mutated.count("tape[i] = norm_seed_0(tape_raw);") == 1
    assert mutated.count("unsigned state = norm_0(base + 5U);") == 1
    assert family._signed_overflow_witness_oracle(2147483647, 0, 0) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(-2147483648, 0, 0) == (
        family._oracle_topic_91(-2147483648, 0, 0))
    assert family._signed_overflow_witness_oracle(0, 0, 0) == (
        family._oracle_topic_91(0, 0, 0))


@pytest.mark.parametrize("complexity", range(4))
def test_topic_91_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_91 as family

    quad = family.family_topic_91(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._delay_topic_91_tape_normalization(quad["code"], 0),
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


def test_topic_91_missing_bounds_hook_heap_backs_tape_and_removes_final_guard():
    import family_topic_91 as family

    for complexity in range(4):
        code = family.family_topic_91(0, complexity)["code"]
        pos = 3 + complexity
        _mod, tape_len = family._level_params(0)
        guard = (
            "    while (tape_index_%d >= %dU) tape_index_%d -= %dU;\n"
            % (pos, tape_len, pos, tape_len)
        )
        mutated = family._remove_topic_91_final_tape_bound(
            code, 0, complexity)
        assert code.count(guard) == 1
        assert guard not in mutated
        assert "unsigned *tape = malloc(5U * sizeof *tape);" in mutated
        assert mutated.count("free(tape);") == 1
    assert family._missing_bounds_witness_oracle(0, 0, 0) == {
        "failure_kind": "missing_bounds_check"}


def test_topic_91_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_91 as family

    for complexity in range(4):
        quad = family.family_topic_91(0, complexity)
        source = tmp_path / f"topic91_{complexity}.c"
        binary = tmp_path / f"topic91_{complexity}"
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
def test_topic_91_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_91 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_missing_bounds_evidence", lambda *args, **kwargs: (True, "mocked-asan-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_91.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_91.gen_negatives(idx=0, complexity=complexity)

    assert len(entries) == 17
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "missing_bounds_check"}] * 8
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_bounds_check", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_91_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_91 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_91.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 17, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1, "signed_overflow": 1}


def test_topic_91_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_91", "family_topic_91")

    assert [result["row_count"] for result in results] == [17] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1,
        "signed_overflow": 1}] * 4
