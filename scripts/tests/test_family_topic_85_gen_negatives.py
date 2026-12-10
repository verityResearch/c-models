"""Verified mutation fan-out for stringop-overflow-repair topic 85."""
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


def test_topic_85_attaches_test_and_negative_generators():
    import family_topic_85 as family

    assert callable(getattr(family.family_topic_85, "gen_tests", None))
    assert callable(getattr(family.family_topic_85, "gen_negatives", None))


def test_topic_85_oracle_witnesses_int_bounds_exact_residue_states_and_tiers():
    import family_topic_85 as family

    seeds = family._seeds_for_idx(0)
    assert seeds[:2] == (-2147483648, 2147483647)
    assert len(seeds) == 8
    assert [family._oracle_topic_85(seeds[0], 0, level) for level in range(4)] == [6, 20, 31, 30]
    assert [family._oracle_topic_85(seeds[1], 0, level) for level in range(4)] == [8, 17, 33, 26]
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        candidates = (-2147483648, 2147483647, *range(256))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for seed in candidates:
            for level, states in enumerate(family._topic_85_branch_states(seed, idx)):
                reachable[level].update(states)
        for seed in current:
            for level, states in enumerate(family._topic_85_branch_states(seed, idx)):
                covered[level].update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_85(seed, idx, level) for seed in current}) >= 2


def test_topic_85_repair_claim_and_single_arena_are_truthful():
    import family_topic_85 as family

    level0 = family.family_topic_85(0, 0)
    assert "implements the repair" in level0["reasoning"]
    assert "reproduces and repairs" not in level0["reasoning"]
    level3 = family.family_topic_85(0, 3)
    assert "idx-derived" in level3["reasoning"]
    assert level3["code"].count("malloc(") == 1
    assert "unsigned char *src = arena;" in level3["code"]
    assert "unsigned char *dst = arena + n;" in level3["code"]
    assert level3["code"].count("free(arena);") == 1


def test_topic_85_clamp_and_filter_contracts_are_bound():
    import family_topic_85 as family

    for complexity in range(4):
        code = family.family_topic_85(0, complexity)["code"]
        assert "size_t budget = cap - 1u;" in code
        assert "size_t written = (n < budget) ? n : budget;" in code
        assert "dst[written] = (unsigned char)0;" in code
        assert "unsigned source_cursor" in code
        assert "source_cursor += 1U;" in code
        assert "while (source_cursor >= 256U) source_cursor -= 256U;" in code
        assert "(unsigned)i *" not in code
    level1 = family.family_topic_85(0, 1)["code"]
    assert "filter_keep_0" in level1
    assert "src[i] % keep_mod != 0" in level1
    level3 = family.family_topic_85(0, 3)["code"]
    assert "copy < weight" in level3
    assert "(int)(i + 1u) *" not in level3


def test_topic_85_missing_bounds_hook_removes_only_the_copy_clamp():
    import family_topic_85 as family

    code = family.family_topic_85(0, 0)["code"]
    mutated = family._remove_topic_85_copy_bound(code)
    assert code.count("size_t written = (n < budget) ? n : budget;") == 1
    assert "size_t budget = cap - 1u;" not in mutated
    assert mutated.count(
        "static size_t topic_85_unbounded_count(size_t n) { return n; }") == 1
    assert mutated.count(
        "static size_t (*volatile topic_85_select_count)(size_t) =") == 1
    assert mutated.count(
        "size_t written = topic_85_select_count(n);") == 1
    assert "size_t written = n;" not in mutated
    assert family._missing_bounds_witness_oracle(-2147483648, 0, 0) == {
        "failure_kind": "missing_bounds_check"}
    assert family._missing_bounds_witness_oracle(-2147483648, 0, 1) == (
        family._oracle_topic_85(-2147483648, 0, 1))


@pytest.mark.parametrize("complexity", [0, 2, 3])
def test_topic_85_missing_bounds_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib
    import family_topic_85 as family

    quad = family.family_topic_85(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._remove_topic_85_copy_bound(quad["code"]),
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


def test_topic_85_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_85 as family

    for complexity in range(4):
        quad = family.family_topic_85(0, complexity)
        source = tmp_path / f"topic85_{complexity}.c"
        binary = tmp_path / f"topic85_{complexity}"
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
def test_topic_85_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_85 as family

    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *args, **kwargs: (True, "mocked-parity-ok"))
    monkeypatch.setattr(mlib, "_verify_missing_bounds_evidence", lambda *args, **kwargs: (True, "mocked-asan-ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    tests = family.family_topic_85.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_85.gen_negatives(idx=0, complexity=complexity)

    bounds = [
        family._missing_bounds_witness_oracle(test.input, 0, complexity)
        for test in tests
        if family._missing_bounds_witness_oracle(test.input, 0, complexity)
        != test.expected]
    assert [entry["expected"] for entry in entries] == (
        [test.expected + 1 for test in tests] + bounds)
    expected_modes = {"off_by_one"}
    if bounds:
        expected_modes.add("missing_bounds_check")
    assert {entry["spec_failure_mode"] for entry in entries} == expected_modes


@pytest.mark.parametrize("complexity", range(4))
def test_topic_85_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_85 as family

    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *args, **kwargs: (True, "mocked-rejected"))
    telemetry = GenTelemetry()
    entries = family.family_topic_85.gen_negatives(idx=0, complexity=complexity, telemetry=telemetry)

    expected_rows = 8 + (0 if complexity == 1 else 8)
    assert len(entries) == expected_rows, telemetry.summary()
    expected_modes = {"off_by_one": 1}
    if complexity != 1:
        expected_modes["missing_bounds_check"] = 1
    assert telemetry.emitted_by_mode == expected_modes


def test_topic_85_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_85", "family_topic_85")

    assert [result["row_count"] for result in results] == [16, 8, 16, 16]
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1, "missing_bounds_check": 1},
        {"off_by_one": 1},
        {"off_by_one": 1, "missing_bounds_check": 1},
        {"off_by_one": 1, "missing_bounds_check": 1},
    ]
