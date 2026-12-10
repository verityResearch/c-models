"""Verified mutation fan-out for bounded rolling-hash streams."""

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
from scripts.topic_families import family_topic_100 as family


def test_topic_100_attaches_test_and_negative_generators():
    assert callable(family.family_topic_100.gen_tests)
    assert callable(family.family_topic_100.gen_negatives)


def test_topic_100_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 19, 40, 0, 10, 1, 2)
    assert [[family._oracle_topic_100(seed, 0, level) for level in range(4)]
            for seed in seeds[:2]] == [[11, 28, 49, 30], [47, 0, 49, 61]]
    observed_ops = set()
    observed_states = set()
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _length, _width = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        selected_first_wrap = any(
            family._first_raw_physical_slot(seed, idx) >= _length
            for seed in current
        )
        reachable_first_wrap = any(
            family._first_raw_physical_slot(seed, idx) >= _length
            for seed in candidates
        )
        assert selected_first_wrap == reachable_first_wrap
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_100_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_100_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_100(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"incoming_wrap", "incoming_direct", "start_wrap", "start_direct"} <= observed_states
    assert {"hash_even", "hash_odd", "hash_match"} <= observed_states
    assert "hash_mismatch" not in observed_states
    assert {"logical_first", "logical_last", "logical_inner"} <= observed_states
    assert {"first_physical_wrap", "first_physical_direct"} <= observed_states
    assert {"physical_wrap", "physical_direct"} <= observed_states
    assert {"slot_add", "slot_sub", "slot_mix", "slot_changed", "slot_stable"} <= observed_states
    assert {"clip_high", "clip_low"} <= observed_states


def test_topic_100_tiers_use_real_bounded_rolling_hashes():
    quads = [family.family_topic_100(0, level) for level in range(4)]
    assert [quad["code"].count("rh_roll_0(rolling")
            for quad in quads] == [1, 1, 1, 1]
    assert [f"#define RH_STEPS_0 {level + 4}U" in quad["code"]
            for level, quad in enumerate(quads)] == [True] * 4
    for quad in quads:
        assert "unsigned stream[RH_LEN_0]" in quad["code"]
        assert "static unsigned rh_hash_0" in quad["code"]
        assert "static unsigned rh_roll_0" in quad["code"]
        assert "static unsigned rh_product_0" in quad["code"]
        assert "static unsigned rh_scale_0" in quad["code"]
        assert "static void rh_apply_0" in quad["code"]
        assert "rh_product_0(outgoing, power)" in quad["code"]
        assert "if (rolling != rh_hash_0(stream, start))" in quad["code"]
        assert "unsigned physical_0 = start + logical;" in quad["code"]
        assert "while (physical_0 >= RH_LEN_0)" in quad["code"]
        assert "else physical = rh_wrap_0(start + logical);" in quad["code"]
        assert "(*operation)" not in quad["code"]
        assert " % " not in quad["code"]
        assert " / " not in quad["code"]
        assert " * " not in quad["code"]
        assert "malloc(" not in quad["code"]
        assert "ISO C11 6.5.2.1" in quad["reasoning"]
        assert "ARR30-C" in quad["reasoning"]
    clip_code = family._emit_code(0, "f_0", 83, 8, 3, ("clip",))
    assert "unsigned threshold = 7U + lane;" in clip_code


def test_topic_100_registry_coordinate_keeps_public_identity_and_compact_names():
    for idx in (26_000_000_000, 26_000_000_007):
        private_idx = idx % 1_000_000_000
        quad = family.family_topic_100(idx, 0)
        assert f"int f_{idx}(int seed)" in quad["code"]
        assert f"#define RH_MOD_{private_idx} " in quad["code"]
        assert f"RH_MOD_{idx}" not in quad["code"]
        _mod, length, _width = family._level_params(idx)
        assert any(
            family._first_raw_physical_slot(seed, idx) >= length
            for seed in family._seeds_for_idx(idx)
        )
        mutated = family._remove_topic_100_first_physical_bound(
            quad["code"], idx
        )
        assert mutated != quad["code"]
        assert "unsigned physical_0 = start + logical;" in mutated
        assert f"while (physical_0 >= RH_LEN_{private_idx})" not in mutated
        overflow_mutated = family._delay_topic_100_stream_normalization(
            quad["code"], idx
        )
        assert overflow_mutated != quad["code"]
        assert f"stream[lane] = rh_norm_{private_idx}(raw);" in overflow_mutated


def test_topic_100_signed_overflow_hook_delays_stream_normalization():
    code = family.family_topic_100(0, 0)["code"]
    mutated = family._delay_topic_100_stream_normalization(code, 0)

    assert code.count("unsigned raw = base + lane_thirteen;") == 1
    assert "unsigned raw = base + lane_thirteen;" not in mutated
    assert mutated.count("int raw = seed;") == 1
    assert mutated.count("raw += (int)lane_thirteen;") == 1
    assert mutated.count("raw += (int)(lane_four + lane_four + lane_four + lane_four);") == 1
    assert mutated.count("raw += (int)(lane_four + lane_four + lane_four);") == 1
    assert mutated.count("stream[lane] = rh_norm_0(raw);") == 1
    assert mutated.count("unsigned base = rh_norm_0(seed);") == 1
    assert family._signed_overflow_witness_oracle(2147483647, 0, 0) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(-2147483648, 0, 0) == (
        family._oracle_topic_100(-2147483648, 0, 0))
    assert family._signed_overflow_witness_oracle(0, 0, 0) == (
        family._oracle_topic_100(0, 0, 0))


@pytest.mark.parametrize("complexity", range(4))
def test_topic_100_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib

    quad = family.family_topic_100(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._delay_topic_100_stream_normalization(
            quad["code"], 0, complexity),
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


def test_topic_100_missing_bounds_hook_removes_only_first_physical_bound():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_physical_slot(seed, 0) for seed in seeds] == [
        7, 3, 9, 6, 6, 6, 5, 7]
    for complexity in range(4):
        code = family.family_topic_100(0, complexity)["code"]
        mutated = family._remove_topic_100_first_physical_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.startswith("#include <stdlib.h>")
        assert mutated.count("malloc(") == 1
        assert "unsigned *stream = malloc(sizeof(unsigned[8]));" in mutated
        assert "unsigned physical_0 = start + logical;" in mutated
        assert "while (physical_0 >= RH_LEN_0)" not in mutated
        assert "free(stream);" in mutated
        assert [
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            for seed in seeds
        ].count({"failure_kind": "missing_bounds_check"}) == 1


def test_topic_100_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_100(0, level)
        source = tmp_path / f"topic100_{level}.c"
        binary = tmp_path / f"topic100_{level}"
        source.write_text(quad["code"] + "\n" + quad["testbench"], encoding="utf-8")
        compiled = subprocess.run(
            ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic",
             "-fanalyzer", "-O1", "-fsanitize=address,undefined",
             "-fno-sanitize-recover=all", str(source), "-o", str(binary)],
            capture_output=True, text=True, timeout=30, check=False)
        assert compiled.returncode == 0, compiled.stdout + compiled.stderr
        env = os.environ.copy()
        env["ASAN_OPTIONS"] = "detect_leaks=1:halt_on_error=1"
        env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
        run = subprocess.run([str(binary)], capture_output=True, text=True,
                             timeout=15, check=False, env=env)
        assert run.returncode == 0, run.stdout + run.stderr


@pytest.mark.parametrize("complexity", range(4))
def test_topic_100_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "ubsan"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    tests = family.family_topic_100.gen_tests(0, complexity)
    rows = family.family_topic_100.gen_negatives(0, complexity)
    assert len(rows) == 10
    assert [row["expected"] for row in rows] == (
        [test.expected + 1 for test in tests]
        + [{"failure_kind": "missing_bounds_check"}]
        + [{"failure_kind": "signed_overflow"}])
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_100_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_100.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 10, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_bounds_check": 1, "signed_overflow": 1}


def test_topic_100_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_100", "family_topic_100")
    assert [result["row_count"] for result in results] == [10] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "missing_bounds_check": 1,
        "signed_overflow": 1}] * 4
