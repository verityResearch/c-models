"""Verified mutation fan-out for bounded uint32 bitset packets."""

import os
from pathlib import Path
import subprocess
import sys

import pytest

_SCRIPTS = str(Path(__file__).resolve().parents[1])
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from mutation_library import GenTelemetry, _compile_and_run_many, gcc_available
from scripts.tests.family_admission_parallel import run_full_admission_tiers
from scripts.topic_families import family_topic_97 as family


def _assert_negative_residue_witness_binding(idx):
    baseline = family._coverage_seeds_for_idx(idx)
    selected = family._seeds_for_idx(idx)
    assert len(selected) == 8 and len(set(selected)) == 8
    assert selected[:2] == (-2147483648, 2147483647)

    changes = [
        pos for pos, (before, after) in enumerate(zip(baseline, selected))
        if before != after
    ]
    if not changes:
        assert family._negative_residue_discriminates_all_tiers(
            selected[0], idx)
        return None

    assert len(changes) == 1
    pos = changes[0]
    assert pos >= 2
    mod, _width = family._level_params(idx)
    residue = baseline[pos]
    candidate = residue - mod if residue != 0 else -mod
    assert selected[pos] == candidate
    assert candidate % mod == residue
    assert family._negative_residue_discriminates_all_tiers(candidate, idx)

    first_eligible = None
    for candidate_pos, candidate_residue in enumerate(baseline[2:], start=2):
        negative = (
            candidate_residue - mod if candidate_residue != 0 else -mod
        )
        if family._negative_residue_discriminates_all_tiers(negative, idx):
            first_eligible = (candidate_pos, negative)
            break
    assert first_eligible == (pos, candidate)

    for level in range(4):
        assert family._topic_97_branch_states(candidate, idx, level) == (
            family._topic_97_branch_states(residue, idx, level))
        assert family._oracle_topic_97(candidate, idx, level) == (
            family._oracle_topic_97(residue, idx, level))
    assert family._first_raw_bit_index(candidate, idx) == (
        family._first_raw_bit_index(residue, idx))
    assert all(
        family._first_raw_bit_index(seed, idx) >= 32 for seed in baseline
    ) == all(
        family._first_raw_bit_index(seed, idx) >= 32 for seed in selected
    )
    return pos


def test_topic_97_attaches_test_and_negative_generators():
    assert callable(family.family_topic_97.gen_tests)
    assert callable(family.family_topic_97.gen_negatives)


def test_topic_97_witnesses_cover_exact_residue_states_and_all_tiers():
    seeds = family._seeds_for_idx(0)
    assert seeds == (-2147483648, 2147483647, 22, 1, 6, 0, 2, 3)
    assert [
        [family._oracle_topic_97(seed, 0, level) for level in range(4)]
        for seed in seeds[:2]
    ] == [[5, 58, 69, 45], [25, 42, 51, 38]]
    observed_ops = set()
    observed_states = set()
    int_min_witnesses = 0
    replacement_positions = {}
    for idx in range(5000):
        current = family._seeds_for_idx(idx)
        replacement_pos = _assert_negative_residue_witness_binding(idx)
        if replacement_pos is None:
            int_min_witnesses += 1
        else:
            replacement_positions[replacement_pos] = (
                replacement_positions.get(replacement_pos, 0) + 1)
        assert current[:2] == (-2147483648, 2147483647)
        assert len(current) == 8
        mod, _width = family._level_params(idx)
        candidates = (-2147483648, 2147483647, *range(mod))
        reachable = [set() for _ in range(4)]
        covered = [set() for _ in range(4)]
        for level in range(4):
            observed_ops.update(family._op_sequence(idx, family._OPS, 4 + level))
        for seed in candidates:
            for level in range(4):
                reachable[level].update(family._topic_97_branch_states(seed, idx, level))
        for seed in current:
            for level in range(4):
                states = family._topic_97_branch_states(seed, idx, level)
                covered[level].update(states)
                observed_states.update(states)
        assert covered == reachable
        for level in range(4):
            assert len({family._oracle_topic_97(seed, idx, level) for seed in current}) >= 2
    assert observed_ops == set(family._OPS)
    assert {"selected_one", "selected_zero", "set", "clear", "toggle"} <= observed_states
    assert {"dense", "sparse"} <= observed_states
    assert {"clip_high", "clip_low", "word_changed", "word_stable"} <= observed_states
    assert "mask_valid" in observed_states and "mask_invalid" not in observed_states
    assert int_min_witnesses == 4783
    assert replacement_positions == {2: 187, 3: 29, 5: 1}


def test_topic_97_registry_encoded_negative_residue_witness_census():
    int_min_witnesses = 0
    replacement_positions = {}
    for offset in range(5000):
        idx = 126_000_000_000 + offset
        replacement_pos = _assert_negative_residue_witness_binding(idx)
        if replacement_pos is None:
            int_min_witnesses += 1
        else:
            replacement_positions[replacement_pos] = (
                replacement_positions.get(replacement_pos, 0) + 1)
    assert int_min_witnesses == 4750
    assert replacement_positions == {2: 204, 3: 41, 4: 4, 5: 1}


def test_topic_97_tiers_use_real_bounded_uint32_bitsets():
    import mutation_library as mlib

    engine = mlib._activate_strict_engine()
    quads = [family.family_topic_97(0, level) for level in range(4)]
    assert [quad["code"].count("unsigned count_0") for quad in quads] == [1] * 4
    assert [quad["code"].count("bp_step_0(word") for quad in quads] == [3, 4, 5, 6]
    for level, quad in enumerate(quads):
        assert "uint32_t word[1]" in quad["code"]
        assert "bp_popcount_0" in quad["code"]
        assert "bp_longest_0" in quad["code"]
        assert "word[0] &= BP_MASK_0" in quad["code"]
        assert quad["code"].count("bp_step_0(") == 4 + level
        assert "unsigned state[1]" in quad["code"]
        assert "unsigned checksum[1]" in quad["code"]
        assert "switch (op)" in quad["code"]
        assert "(*op)" not in quad["code"]
        assert "seed %" not in quad["code"]
        assert "%" not in quad["code"]
        assert " * " not in quad["code"]
        assert "unique residue r in [0, 71)" in quad["instruction"]
        assert "congruent to seed modulo 71" in quad["instruction"]
        assert "unique residue in [0, 71)" in quad["reasoning"]
        assert "congruent to the signed seed modulo 71" in quad["reasoning"]
        assert "ISO C11" in quad["reasoning"]
        assert "SEI CERT INT34-C" in quad["reasoning"]
        reasoning = engine.verify_reasoning(
            quad["reasoning"], require_citation=True)
        assert reasoning["passed"], reasoning
        assert "malloc(" not in quad["code"]
    assert "unsigned threshold = 4U + lane;" in quads[0]["code"]


def test_topic_97_registry_coordinate_keeps_public_identity_only():
    idx = 126_000_000_000
    code = family.family_topic_97(idx, 3)["code"]
    assert "int f_126000000000(int seed)" in code
    assert "bp_step_0(" in code
    assert "BP_MOD_0" in code
    assert "bp_step_126000000000(" not in code
    assert "BP_MOD_126000000000" not in code
    mutated = family._remove_topic_97_negative_residue_correction(
        code, idx, 3)
    assert "if (value < 0 && rem != 0U)" not in mutated
    assert "BP_MOD_126000000000" not in mutated


def test_topic_97_input_validation_hook_removes_only_negative_correction():
    needle = "    if (value < 0 && rem != 0U) rem = BP_MOD_0 - rem;\n"
    for complexity in range(4):
        code = family.family_topic_97(0, complexity)["code"]
        assert code.count(needle) == 1
        mutated = family._remove_topic_97_negative_residue_correction(
            code, 0, complexity)
        assert mutated != code
        assert needle not in mutated
        assert "unsigned magnitude = (unsigned)value;" in mutated
        assert "if (value < 0) magnitude = 0U - magnitude;" in mutated
        assert "unsigned rem = bp_reduce_full_0(magnitude);" in mutated
        assert mutated.count("return rem;") == code.count("return rem;")

        for seed in family._seeds_for_idx(0):
            expected = (
                family._oracle_topic_97_without_negative_residue_correction(
                    seed, 0, complexity))
            if seed < 0:
                assert expected != family._oracle_topic_97(
                    seed, 0, complexity)
            else:
                assert expected == family._oracle_topic_97(
                    seed, 0, complexity)

    code = family.family_topic_97(0, 0)["code"]
    with pytest.raises(ValueError, match="one negative residue correction"):
        family._remove_topic_97_negative_residue_correction(
            code.replace(needle, "", 1), 0, 0)
    with pytest.raises(ValueError, match="one negative residue correction"):
        family._remove_topic_97_negative_residue_correction(
            code.replace(needle, needle + needle, 1), 0, 0)


def test_topic_97_missing_bounds_hook_removes_only_first_bit_reduction():
    seeds = family._seeds_for_idx(0)
    assert [family._first_raw_bit_index(seed, 0) for seed in seeds] == [
        63, 71, 54, 33, 38, 32, 34, 35]
    for complexity in range(4):
        code = family.family_topic_97(0, complexity)["code"]
        mutated = family._remove_topic_97_first_bit_bound(
            code, 0, complexity)
        assert mutated != code
        assert mutated.count(
            "unsigned bit_0 = state[0] + count_0;") == 1
        assert "while (bit_0 >= BP_WIDTH_0)" not in mutated
        assert code.count("while (bit_0 >= BP_WIDTH_0)") == 1
        assert all(
            family._missing_bounds_witness_oracle(seed, 0, complexity)
            == {"failure_kind": "missing_bounds_check"}
            for seed in seeds)


def test_topic_97_bounds_mode_only_enables_for_all_ubsan_witnesses():
    for idx in range(5000):
        seeds = family._seeds_for_idx(idx)
        enabled = all(
            family._first_raw_bit_index(seed, idx) >= 32 for seed in seeds)
        if enabled:
            assert all(
                family._missing_bounds_witness_oracle(seed, idx, 0)
                == {"failure_kind": "missing_bounds_check"}
                for seed in seeds)


@pytest.mark.parametrize("idx", [0, 1023])
@pytest.mark.parametrize("complexity", range(4))
def test_topic_97_input_validation_compiled_parity_covers_all_witnesses(
    idx, complexity,
):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib

    seeds = family._seeds_for_idx(idx)
    code = family.family_topic_97(idx, complexity)["code"]
    mutated = family._remove_topic_97_negative_residue_correction(
        code, idx, complexity)
    actual = _compile_and_run_many(
        mutated,
        seeds,
        f"f_{idx}",
        gcc_bin=mlib._resolved_gcc(),
        expected_arity=1,
    )
    expected = [
        family._oracle_topic_97_without_negative_residue_correction(
            seed, idx, complexity)
        for seed in seeds
    ]
    canonical = [
        family._oracle_topic_97(seed, idx, complexity) for seed in seeds
    ]
    assert actual == expected
    assert any(after != before for before, after in zip(canonical, expected))
    assert any(after == before for before, after in zip(canonical, expected))
    assert all(
        after == before
        for seed, before, after in zip(seeds, canonical, expected)
        if seed >= 0
    )


@pytest.mark.parametrize("complexity", range(4))
def test_topic_97_input_validation_admission_is_behavioral_in_sandbox(
    complexity,
):
    image = os.environ.get("STRICT_C_SANDBOX_IMAGE")
    if not image:
        pytest.skip("requires an explicitly pinned strict-C sandbox image")
    import mutation_library as mlib

    quad = family.family_topic_97(0, complexity)
    rejected_quad = {
        **quad,
        "code": family._remove_topic_97_negative_residue_correction(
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


def test_topic_97_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    for level in range(4):
        quad = family.family_topic_97(0, level)
        source = tmp_path / f"topic97_{level}.c"
        binary = tmp_path / f"topic97_{level}"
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
def test_topic_97_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_oracle_code_parity", lambda *a, **k: (True, "ok"))
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *a, **k: (True, "rejected"))
    tests = family.family_topic_97.gen_tests(0, complexity)
    rows = family.family_topic_97.gen_negatives(0, complexity)
    assert len(rows) == 17
    assert [row["expected"] for row in rows[:8]] == [
        test.expected + 1 for test in tests]
    assert [row["expected"] for row in rows[8:16]] == [
        {"failure_kind": "missing_bounds_check"}] * 8
    assert rows[16]["expected"] == (
        family._oracle_topic_97_without_negative_residue_correction(
            tests[0].input, 0, complexity))
    assert {row["spec_failure_mode"] for row in rows} == {
        "off_by_one", "missing_bounds_check", "missing_input_validation"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_97_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    monkeypatch.setattr(mlib, "_verify_admit_c_quad_rejects", lambda *a, **k: (True, "rejected"))
    telemetry = GenTelemetry()
    rows = family.family_topic_97.gen_negatives(0, complexity, telemetry=telemetry)
    assert len(rows) == 17, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "missing_bounds_check": 1,
        "missing_input_validation": 1,
    }


def test_topic_97_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers(
        "scripts.topic_families.family_topic_97", "family_topic_97")
    assert [result["row_count"] for result in results] == [17] * 4
    assert [result["emitted_by_mode"] for result in results] == [{
        "off_by_one": 1,
        "missing_bounds_check": 1,
        "missing_input_validation": 1,
    }] * 4
