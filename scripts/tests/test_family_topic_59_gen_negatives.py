"""Verified mutation fan-out for compact-bitfield topic 59."""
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


def test_topic_59_attaches_test_and_negative_generators():
    import family_topic_59 as family

    assert callable(getattr(family.family_topic_59, "gen_tests", None))
    assert callable(getattr(family.family_topic_59, "gen_negatives", None))


def test_topic_59_oracle_witnesses_signed_bounds_selector_and_tiers():
    import family_topic_59 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_59(seeds[0], 0, tier) for tier in range(4)] == [4611, 9894, 18626, 33624]
    assert [family._oracle_topic_59(seeds[1], 0, tier) for tier in range(4)] == [6127, 18561, 18786, 34291]
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        outcomes = []
        for seed in current:
            words = [family._packed(*family._fields(seed, k)) for k in range(3 + idx % 4)]
            or_mask = 0
            for word in words:
                or_mask |= word
            selector = or_mask & family._topic_59_selector_mask()
            outcomes.extend(family._popcount(word & selector) >= 1 for word in words)
        assert set(outcomes) == {False, True}
        for tier in range(4):
            assert len({family._oracle_topic_59(seed, idx, tier) for seed in current}) >= 2


def test_topic_59_reversal_selector_and_arena_contracts_are_bound():
    import family_topic_59 as family

    tier1 = family.family_topic_59(0, 1)["code"]
    assert "reverse_fold = (unsigned int)((rev ^ (rev >> 8)) & 0xFFu)" in tier1
    assert "+ reverse_fold * 43u" in tier1
    tier3 = family.family_topic_59(0, 3)["code"]
    assert tier3.count("malloc(") == 1
    assert "nodes = malloc(sizeof(Node_0[3]))" in tier3
    assert "head = &nodes[k];" in tier3
    assert "mask = (uint16_t)(mask & 0x5555u);" in tier3
    assert "free(nodes);" in tier3


def test_topic_59_uses_unsigned_bounded_arithmetic_surfaces():
    import family_topic_59 as family

    for tier in range(4):
        source = family.family_topic_59(0, tier)["code"]
        assert source.count(family._c_floor_mod(0)) == 1
        assert "unsigned int s = floor_mod_0(seed);" in source
        assert "((seed % 251) + 251) % 251" not in source
    tier0 = family.family_topic_59(0, 0)["code"]
    assert "unsigned int weighted =" in tier0
    assert "(unsigned int)pc * 131u" in tier0
    tier1 = family.family_topic_59(0, 1)["code"]
    assert "(popcount16_0(n4) & 1) != 0" in tier1
    assert "nib * 4u" in tier1


def test_topic_59_signed_overflow_hook_replaces_only_unsigned_magnitude():
    import family_topic_59 as family

    source = family.family_topic_59(0, 0)["code"]
    safe = "    unsigned int magnitude = 0u - (unsigned int)value;\n"
    unsafe = (
        "    unsigned int magnitude = (unsigned int)"
        "(value * (value < 0 ? -1 : 1));\n"
    )
    assert source.count(safe) == 1

    mutated = family._replace_topic_59_unsigned_magnitude_with_signed_scale(
        source)

    assert safe not in mutated
    assert mutated.count(unsafe) == 1
    assert "unsigned int rem = magnitude % 251u;" in mutated
    with pytest.raises(ValueError, match="unsigned magnitude"):
        family._replace_topic_59_unsigned_magnitude_with_signed_scale(
            source.replace(safe, "    unsigned int magnitude = 0u;\n", 1))

    assert family._signed_overflow_witness_oracle(
        -2147483648, 0, 0) == {"failure_kind": "signed_overflow"}
    for seed in family._seeds_for_idx(0)[1:]:
        for complexity in range(4):
            assert family._signed_overflow_witness_oracle(
                seed, 0, complexity) == family._oracle_topic_59(
                    seed, 0, complexity)


def test_topic_59_signed_overflow_hook_covers_all_indices_and_tiers():
    import family_topic_59 as family

    safe = "    unsigned int magnitude = 0u - (unsigned int)value;\n"
    for idx in range(5000):
        seeds = family._seeds_for_idx(idx)
        assert seeds[:2] == (-2147483648, 2147483647)
        assert len(seeds) == len(set(seeds)) == 8
        for tier in range(4):
            source = family.family_topic_59(idx, tier)["code"]
            assert source.count(safe) == 1
            assert source.count(f"floor_mod_{idx}(seed)") >= 1


@pytest.mark.parametrize("complexity", range(4))
def test_topic_59_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_59 as family

    quad = family.family_topic_59(0, complexity)
    rejected_quad = {
        **quad,
        "code": (
            family._replace_topic_59_unsigned_magnitude_with_signed_scale(
                quad["code"])),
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
    assert any(
        "runtime error: signed integer overflow:" in error
        for error in verification["errors"]
    )


@pytest.mark.parametrize("complexity", range(4))
def test_topic_59_signed_overflow_defined_controls_pass_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_59 as family

    controls = (
        -2147483647, -251, -24, -1, 0, 1, 251, 2147483647,
    )
    quad = family.family_topic_59(0, complexity)
    mutated = family._replace_topic_59_unsigned_magnitude_with_signed_scale(
        quad["code"])
    cases = tuple(
        (seed, family._oracle_topic_59(seed, 0, complexity))
        for seed in controls
    )
    assert all(
        family._signed_overflow_witness_oracle(seed, 0, complexity)
        == expected
        for seed, expected in cases
    )
    assert_single_int_controls_in_sandbox(
        engine_module=mlib._activate_strict_engine(),
        image=image,
        code=mutated,
        entry_fn="f_0",
        cases=cases,
    )


def test_topic_59_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_59 as family

    for complexity in range(4):
        quad = family.family_topic_59(0, complexity)
        source = tmp_path / f"topic59_{complexity}.c"
        binary = tmp_path / f"topic59_{complexity}"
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
def test_topic_59_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_59 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_59.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_59.gen_negatives(idx=0, complexity=complexity)

    doubled = [test.expected * 2 for test in tests if test.expected != 0]
    narrowed = [test.expected & 0xFF for test in tests]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + doubled + narrowed
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "wrong_arithmetic_op", "type_unsafe_cast",
        "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_59_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_59 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_59.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 25, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "wrong_arithmetic_op": 1, "type_unsafe_cast": 1,
        "signed_overflow": 1}


def test_topic_59_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_59", "family_topic_59")

    assert [result["row_count"] for result in results] == [25] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1, "wrong_arithmetic_op": 1,
        "type_unsafe_cast": 1, "signed_overflow": 1}] * 4
