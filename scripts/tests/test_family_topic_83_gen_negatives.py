"""Verified mutation fan-out for monotonic-interval topic 83."""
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


def test_topic_83_attaches_test_and_negative_generators():
    import family_topic_83 as family

    assert callable(getattr(family.family_topic_83, "gen_tests", None))
    assert callable(getattr(family.family_topic_83, "gen_negatives", None))


def test_topic_83_oracle_witnesses_int_bounds_reachable_states_and_tiers():
    import family_topic_83 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_83(seeds[0], 0, level) for level in range(4)] == [3, 3, 3004, 3]
    assert [family._oracle_topic_83(seeds[1], 0, level) for level in range(4)] == [10, 10, 10001, 10]
    assert [
        [family._oracle_topic_83_narrow_step_to_uint16(seed, 0, level)
         for seed in seeds]
        for level in range(4)
    ] == [
        [0] * 8,
        [0] * 8,
        [4, 1, 4, 3, 4, 3, 4, 3],
        [0] * 8,
    ]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        candidates = (-2147483648, 2147483647, *range(family._params(idx)[1]))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_83_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_83_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_83(seed, idx, level) for seed in current}) >= 2
            assert any(
                family._oracle_topic_83_narrow_step_to_uint16(
                    seed, idx, level,
                ) != family._oracle_topic_83(seed, idx, level)
                for seed in current
            )


def test_topic_83_claims_model_clocks_and_treat_stationary_as_valid():
    import family_topic_83 as family

    level0 = family.family_topic_83(0, 0)
    assert "does not call a clock" in level0["reasoning"]
    assert "ISO C11 7.27" not in level0["reasoning"]
    level1 = family.family_topic_83(0, 1)
    assert "equal monotonic readings are valid" in level1["reasoning"]
    assert "wall-clock step would inject" not in level1["reasoning"]
    assert "return delta > 0U;" in level1["code"]


def test_topic_83_tier3_uses_one_exact_node_arena():
    import family_topic_83 as family

    code = family.family_topic_83(0, 3)["code"]
    assert code.count("malloc(") == 1
    assert "sizeof(struct Reading_0[5])" in code
    assert "count * sizeof *nodes" not in code
    assert "nodes[i - 1u].next = head;" in code
    assert "head = &nodes[i - 1u];" in code
    assert code.count("free(nodes);") == 1
    assert "push_0" not in code


def test_topic_83_signed_overflow_hook_moves_seed_reduction_after_offset():
    import family_topic_83 as family

    code = family.family_topic_83(0, 0)["code"]
    mutated = family._move_topic_83_seed_reduction_after_offset(
        code, 50, 1, 0,
    )
    assert code.count("int s = ((seed % 50) + 50) % 50;") == 1
    assert "int s = ((seed % 50) + 50) % 50;" not in mutated
    raw_addition = "int raw_step_units = seed + 1 + 0;"
    post_add_reduction = (
        "int s = ((raw_step_units % 50) + 50) % 50;"
    )
    assert mutated.count(raw_addition) == 1
    assert mutated.count(post_add_reduction) == 1
    assert mutated.index(raw_addition) < mutated.index(post_add_reduction)
    assert mutated.count("unsigned step_units = (unsigned)s;") == 1
    assert "int step_units =" not in mutated
    assert family._signed_overflow_witness_oracle(2147483647, 0, 0) == {
        "failure_kind": "signed_overflow"}
    assert family._signed_overflow_witness_oracle(-2147483648, 0, 0) == (
        family._oracle_topic_83(-2147483648, 0, 0))
    assert family._signed_overflow_witness_oracle(0, 0, 0) == (
        family._oracle_topic_83(0, 0, 0))


def test_topic_83_type_width_hook_changes_only_the_reading_boundary():
    import family_topic_83 as family

    code = family.family_topic_83(0, 0)["code"]
    needle = "        read[i] = read[i - 1] + step_ns;\n"
    replacement = (
        "        read[i] = read[i - 1] + (uint16_t)step_ns;\n"
    )
    mutated = family._narrow_topic_83_step_to_uint16(code)

    assert code.count(needle) == 1
    assert "#include <stdint.h>\n" not in code
    assert mutated == (
        "#include <stdint.h>\n" + code.replace(needle, replacement, 1)
    )
    assert mutated.count(replacement) == 1
    assert needle not in mutated
    with pytest.raises(ValueError, match="one reading update"):
        family._narrow_topic_83_step_to_uint16(code.replace(needle, "", 1))
    with pytest.raises(ValueError, match="one reading update"):
        family._narrow_topic_83_step_to_uint16(code + needle)
    with pytest.raises(ValueError, match="no existing stdint include"):
        family._narrow_topic_83_step_to_uint16(
            "#include <stdint.h>\n" + code)


@pytest.mark.parametrize("complexity", range(4))
def test_topic_83_type_width_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_83 as family

    quad = family.family_topic_83(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._narrow_topic_83_step_to_uint16(quad["code"]),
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
def test_topic_83_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_83 as family

    quad = family.family_topic_83(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._move_topic_83_seed_reduction_after_offset(
            quad["code"], 50, 1, 0,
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


def test_topic_83_positive_sources_use_bounded_unsigned_arithmetic():
    import family_topic_83 as family

    for complexity in range(4):
        code = family.family_topic_83(0, complexity)["code"]
        assert "(int)i *" not in code
        assert ") * 100000" not in code
        assert "unsigned step_units = (unsigned)s;" in code
        assert "step_ns += 100000U;" in code
        assert "static unsigned ns_to_ms_0(unsigned ns)" in code
        assert " / 1000000" not in code
    level2 = family.family_topic_83(0, 2)["code"]
    assert "total_ms * 1000" not in level2
    assert "packed += 1000U;" in level2


def test_topic_83_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_83 as family

    for complexity in range(4):
        quad = family.family_topic_83(0, complexity)
        source = tmp_path / f"topic83_{complexity}.c"
        binary = tmp_path / f"topic83_{complexity}"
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
def test_topic_83_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_83 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_83.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_83.gen_negatives(idx=0, complexity=complexity)

    narrowed = [
        family._oracle_topic_83_narrow_step_to_uint16(
            test.input, 0, complexity,
        )
        for test in tests
    ]
    assert len(entries) == 17
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests]
        + narrowed
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_83_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_83 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_83.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == 17, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "type_unsafe_cast": 1,
        "signed_overflow": 1,
    }


def test_topic_83_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_83", "family_topic_83")

    assert [result["row_count"] for result in results] == [17] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "type_unsafe_cast": 1,
        "signed_overflow": 1,
    }] * 4
