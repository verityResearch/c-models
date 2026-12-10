"""Verified mutation fan-out for aligned-vector bookkeeping topic 76."""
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
from tests.family_container_controls import (
    assert_single_int_controls_in_sandbox,
)
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_76_attaches_test_and_negative_generators():
    import family_topic_76 as family

    assert callable(getattr(family.family_topic_76, "gen_tests", None))
    assert callable(getattr(family.family_topic_76, "gen_negatives", None))


def test_topic_76_oracle_witnesses_bounds_reachable_branches_and_tiers():
    import family_topic_76 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_76(seeds[0], 0, tier) for tier in range(4)] == [10, 10, 38, 3]
    assert [family._oracle_topic_76(seeds[1], 0, tier) for tier in range(4)] == [30, 30, 33, 5]
    candidates = (-2147483648, 2147483647, *range(100))
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for tier, states in enumerate(family._topic_76_branch_states(seed, idx)):
                reachable[tier].update(states)
        for seed in current:
            for tier, states in enumerate(family._topic_76_branch_states(seed, idx)):
                covered[tier].update(states)
        assert covered == reachable
        for tier in range(4):
            assert len({family._oracle_topic_76(seed, idx, tier) for seed in current}) >= 2


def test_topic_76_alignment_stage_and_anchor_contracts_are_bound():
    import family_topic_76 as family

    tier0 = family.family_topic_76(0, 0)["code"]
    assert "peel_count_0(8, 0, 4)" in tier0
    assert "for (int i = peel; i < 12; ++i)" in tier0
    tier1 = family.family_topic_76(0, 1)["code"]
    assert "peel_head_0(buf, peel, 12)" in tier1
    assert "body >= bounded_head" in tier1
    tier2 = family.family_topic_76(0, 2)["code"]
    assert "struct Accum_0" in tier2
    assert "anchor * anchor" in tier2
    tier3 = family.family_topic_76(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "groups[g].lane_sum > best_sum" in tier3
    assert tier3.count("free(groups);") == 2


def test_topic_76_missing_input_validation_is_defined_and_discriminating():
    import family_topic_76 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert [
        sum(
            family._oracle_topic_76_unvalidated(seed, 0, tier)
            != family._oracle_topic_76(seed, 0, tier)
            for seed in seeds
        )
        for tier in range(4)
    ] == [1, 1, 1, 1]
    for tier in range(4):
        assert any(
            family._oracle_topic_76_unvalidated(seed, 0, tier)
            != family._oracle_topic_76(seed, 0, tier)
            for seed in seeds
        )

        source = family.family_topic_76(0, tier)["code"]
        safe = family._emit_seed_normalizer(0)
        unsafe = family._emit_seed_normalizer(0, normalized=False)
        mutated = family._remove_topic_76_input_normalization(source, 0)
        assert source.count(safe) == 1
        assert safe not in mutated
        assert mutated.count(unsafe) == 1
        assert "return 0;" in unsafe
        assert "simd_reduce_full_0((unsigned)value)" in unsafe


def test_topic_76_public_surfaces_bind_signed_residue_semantics():
    import family_topic_76 as family

    for complexity in range(4):
        quad = family.family_topic_76(0, complexity)
        mod = family._topic_76_params(0)[-1]
        contract = (
            f"unique residue r in [0, {mod}) congruent to the signed seed "
            f"modulo {mod}"
        )
        assert contract in quad["instruction"]
        assert contract in quad["reasoning"]
        assert f"seed%{mod}" not in quad["instruction"]


def test_topic_76_witness_selector_exposes_validation_across_all_indices():
    import family_topic_76 as family

    for idx in range(5000):
        seeds = family._seeds_for_idx(idx)
        assert len(seeds) == len(set(seeds)) == 8
        for tier in range(4):
            assert any(
                family._oracle_topic_76_unvalidated(seed, idx, tier)
                != family._oracle_topic_76(seed, idx, tier)
                for seed in seeds
            )


@pytest.mark.parametrize("complexity", range(4))
def test_topic_76_input_validation_is_behavioral_in_sandbox(complexity):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_76 as family

    quad = family.family_topic_76(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._remove_topic_76_input_normalization(
            quad["code"], 0),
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


@pytest.mark.parametrize("complexity", range(4))
def test_topic_76_input_validation_nonnegative_controls_pass_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_76 as family

    mod = family._topic_76_params(0)[-1]
    controls = tuple(dict.fromkeys(
        (0, 1, mod - 1, mod, mod + 1, 251, 2147483647)
    ))
    quad = family.family_topic_76(0, complexity)
    mutated = family._remove_topic_76_input_normalization(quad["code"], 0)
    cases = tuple(
        (seed, family._oracle_topic_76(seed, 0, complexity))
        for seed in controls
    )
    assert all(
        family._oracle_topic_76_unvalidated(seed, 0, complexity) == expected
        for seed, expected in cases
    )
    assert_single_int_controls_in_sandbox(
        engine_module=mlib._activate_strict_engine(),
        image=image,
        code=mutated,
        entry_fn="f_0",
        cases=cases,
    )


def test_topic_76_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_76 as family

    for complexity in range(4):
        quad = family.family_topic_76(0, complexity)
        source = tmp_path / f"topic76_{complexity}.c"
        binary = tmp_path / f"topic76_{complexity}"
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
def test_topic_76_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_76 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_76.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_76.gen_negatives(idx=0, complexity=complexity)

    unvalidated = [
        family._oracle_topic_76_unvalidated(test.input, 0, complexity)
        for test in tests
        if family._oracle_topic_76_unvalidated(
            test.input, 0, complexity) != test.expected
    ]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + unvalidated)
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_76_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_76 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_76.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_validation_rows = sum(
        family._oracle_topic_76_unvalidated(seed, 0, complexity)
        != family._oracle_topic_76(seed, 0, complexity)
        for seed in family._seeds_for_idx(0)
    )
    assert len(entries) == 8 + expected_validation_rows, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "missing_input_validation": 1}


def test_topic_76_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_76", "family_topic_76")

    assert [result["row_count"] for result in results] == [9] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "missing_input_validation": 1,
    }] * 4
