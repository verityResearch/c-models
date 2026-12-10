"""Verified mutation fan-out for unsigned-wraparound topic 80."""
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


def test_topic_80_attaches_test_and_negative_generators():
    import family_topic_80 as family

    assert callable(getattr(family.family_topic_80, "gen_tests", None))
    assert callable(getattr(family.family_topic_80, "gen_negatives", None))


def test_topic_80_oracle_witnesses_bounds_reachable_states_and_levels():
    import family_topic_80 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_80(seeds[0], 0, level) for level in range(4)] == [49655670, 103404, 49655770, 53409494]
    assert [family._oracle_topic_80(seeds[1], 0, level) for level in range(4)] == [44884145, 3076, 44884080, 48637412]
    candidates = (-2147483648, 2147483647, *range(100))
    for idx in (0, 31, 255, 1023, 4999):
        current = family._seeds_for_idx(idx)
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_80_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_80_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_80(seed, idx, level) for seed in current}) >= 2


def test_topic_80_unsigned_and_arena_contracts_are_bound():
    import family_topic_80 as family

    level0 = family.family_topic_80(0, 0)["code"]
    assert "static uint32_t reduce_seed_0(uint32_t value)" in level0
    assert "uint32_t elem_cursor = norm_seed_0(seed);" in level0
    assert "uint32_t e = elem_cursor;" in level0
    assert "(int)i *" not in level0
    assert "acc = acc * 31u + e;" in level0
    assert "h & 0x7FFFFFFFu" in level0
    level1 = family.family_topic_80(0, 1)["code"]
    assert "if ((e & 1u) == 0u)" in level1
    assert "out[w++] = e << 1u;" in level1
    level2 = family.family_topic_80(0, 2)["code"]
    assert "uint32_t combined = hacc ^ sacc;" in level2
    level3 = family.family_topic_80(0, 3)["code"]
    assert level3.count("malloc(") == 1
    assert "nodes[i].next = head;" in level3
    assert "head = &nodes[i];" in level3
    assert level3.count("free(nodes);") == 1
    assert "push_0" not in level3


def test_topic_80_type_cast_mutation_narrows_the_entry_result_only():
    import family_topic_80 as family
    from mutation_library import narrow_entry_return_expressions

    code = family.family_topic_80(0, 0)["code"]
    mutated = narrow_entry_return_expressions(code, "f_0")
    assert "return (long)(h & 0x7FFFFFFFu);" in code
    assert "return (int)(unsigned char)((long)(h & 0x7FFFFFFFu));" in mutated
    assert (family._oracle_topic_80(-2147483648, 0, 0) & 0xFF) != (
        family._oracle_topic_80(-2147483648, 0, 0))


def test_topic_80_signed_overflow_hook_replaces_only_unsigned_magnitude():
    import family_topic_80 as family

    source = family.family_topic_80(0, 0)["code"]
    safe = "        magnitude = 0u - magnitude;\n"
    unsafe = (
        "        magnitude = (uint32_t)"
        "(value * (value < 0 ? -1 : 1));\n"
    )
    assert source.count(safe) == 1

    mutated = family._replace_topic_80_unsigned_magnitude_with_signed_scale(
        source)

    assert safe not in mutated
    assert mutated.count(unsafe) == 1
    assert "uint32_t magnitude = (uint32_t)value;" in mutated
    assert "uint32_t rem = reduce_seed_0(magnitude);" in mutated
    with pytest.raises(ValueError, match="unsigned magnitude"):
        family._replace_topic_80_unsigned_magnitude_with_signed_scale(
            source.replace(safe, "        magnitude = 0u;\n", 1))

    assert family._signed_overflow_witness_oracle(
        -2147483648, 0, 0) == {"failure_kind": "signed_overflow"}
    for seed in family._seeds_for_idx(0)[1:]:
        for complexity in range(4):
            assert family._signed_overflow_witness_oracle(
                seed, 0, complexity) == family._oracle_topic_80(
                    seed, 0, complexity)


@pytest.mark.parametrize("complexity", range(4))
def test_topic_80_signed_overflow_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_80 as family

    quad = family.family_topic_80(0, complexity)
    rejected_quad = {
        **quad,
        "code": (
            family._replace_topic_80_unsigned_magnitude_with_signed_scale(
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


def test_topic_80_all_levels_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_80 as family

    for complexity in range(4):
        quad = family.family_topic_80(0, complexity)
        source = tmp_path / f"topic80_{complexity}.c"
        binary = tmp_path / f"topic80_{complexity}"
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
def test_topic_80_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_80 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_signed_overflow_evidence", lambda *args, **kwargs: (True, "mocked-ubsan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_80.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_80.gen_negatives(idx=0, complexity=complexity)

    narrowed = [
        test.expected & 0xFF for test in tests
        if (test.expected & 0xFF) != test.expected]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + narrowed
        + [{"failure_kind": "signed_overflow"}])
    assert {entry["spec_failure_mode"] for entry in entries} == {
        "off_by_one", "type_unsafe_cast", "signed_overflow"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_80_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_80 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_80.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    assert len(entries) == (15 if complexity == 1 else 17), telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1, "type_unsafe_cast": 1, "signed_overflow": 1}


def test_topic_80_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_80", "family_topic_80")

    assert [result["row_count"] for result in results] == [17, 15, 17, 17]
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "type_unsafe_cast": 1,
        "signed_overflow": 1,
    }] * 4
