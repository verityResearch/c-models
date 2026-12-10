"""Long-return mutation fan-out for buffered-I/O topic 82."""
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


def test_topic_82_attaches_test_and_negative_generators():
    import family_topic_82 as family

    assert callable(getattr(family.family_topic_82, "gen_tests", None))
    assert callable(getattr(family.family_topic_82, "gen_negatives", None))


def test_topic_82_repaired_tiers_use_bounded_arithmetic_shapes():
    import family_topic_82 as family

    level0 = family.family_topic_82(0, 0)["code"]
    level2 = family.family_topic_82(0, 2)["code"]
    level3 = family.family_topic_82(0, 3)["code"]
    for code in (level0, level2):
        assert "unsigned int byte_cursor = seed & 0xFFu;" in code
        assert "byte_cursor +=" in code
        assert " * i" not in code
    assert "unsigned int value_cursor = (seed & 0xFFu)" in level3
    assert "static const unsigned decimal_tens[10]" in level3
    assert " * i" not in level3
    assert "v * 10" not in level3
    assert "v % 2" not in level3


def test_topic_82_all_tiers_pass_strict_gcc_and_sanitizers(tmp_path: Path):
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_82 as family

    for complexity in range(4):
        quad = family.family_topic_82(0, complexity)
        source = tmp_path / f"topic82_{complexity}.c"
        binary = tmp_path / f"topic82_{complexity}"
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
def test_topic_82_mocked_gates_emit_long_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_82 as family

    monkeypatch.setattr(
        mlib,
        "_verify_oracle_code_parity",
        lambda *args, **kwargs: (True, "mocked-parity-ok"),
    )
    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    tests = family.family_topic_82.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_82.gen_negatives(
        idx=0, complexity=complexity,
    )

    assert len(tests) == 5
    assert len(entries) == 15
    expected_by_mode = {
        "off_by_one": [test.expected + 1 for test in tests],
        "wrong_arithmetic_op": [test.expected * 2 for test in tests],
        "type_unsafe_cast": [int(test.expected != 0) for test in tests],
    }
    for mode, expected in expected_by_mode.items():
        assert [
            entry["expected"]
            for entry in entries
            if entry["spec_failure_mode"] == mode
        ] == expected


@pytest.mark.parametrize("complexity", range(4))
def test_topic_82_real_gcc_parity_emits(monkeypatch, complexity):
    """Every real long-return skeleton must pass check-(2) parity."""
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_82 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_82.gen_negatives(
        idx=0,
        complexity=complexity,
        telemetry=telemetry,
    )

    assert len(entries) == 15, telemetry.summary()
    assert telemetry.emitted_by_mode == {
        "off_by_one": 1,
        "wrong_arithmetic_op": 1,
        "type_unsafe_cast": 1,
    }


def test_topic_82_full_admission_round_trip_emits():
    """Real check-(2) and check-(3) must authorize every long-return tier."""
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_82", "family_topic_82")

    assert [result["row_count"] for result in results] == [15] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {
            "off_by_one": 1,
            "type_unsafe_cast": 1,
            "wrong_arithmetic_op": 1,
        }
    ] * 4
