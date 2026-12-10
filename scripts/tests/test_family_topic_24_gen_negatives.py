"""Verified mutation fan-out and overflow recovery for parser topic 24."""
import os
import sys

import pytest

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)
sys.path.insert(0, os.path.join(_SCRIPTS, "topic_families"))

from mutation_library import GenTelemetry, _compile_and_run_many, gcc_available
from tests.family_admission_parallel import run_full_admission_tiers


def test_topic_24_attaches_test_and_negative_generators():
    import family_topic_24 as family

    assert callable(getattr(family.family_topic_24, "gen_tests", None))
    assert callable(getattr(family.family_topic_24, "gen_negatives", None))


def test_topic_24_python_parser_advances_past_invalid_tokens():
    import family_topic_24 as family

    value, remaining = family._safe_parse_advance("9223372036854775808 junk 7")
    assert value == family._PARSE_RANGE
    value, remaining = family._safe_parse_advance(remaining)
    assert value == family._PARSE_JUNK
    assert remaining == "7"


def test_topic_24_c_parser_advances_past_invalid_tokens():
    if not gcc_available():
        pytest.skip("gcc not available")
    import family_topic_24 as family
    import mutation_library as mlib

    source = (
        "#include <limits.h>\n"
        + family._emit_safe_parse(0)
        + "int f_0(int ignored) {\n"
        "    (void)ignored;\n"
        '    const char *cur = "9223372036854775808 junk 7";\n'
        "    long first = safe_parse_0(&cur);\n"
        "    long second = safe_parse_0(&cur);\n"
        "    long third = safe_parse_0(&cur);\n"
        "    return (first == -3 && second == -2 && third == 7\n"
        "            && *cur == '\\0') ? 1 : 0;\n"
        "}\n"
    )
    assert _compile_and_run_many(
        source, (0,), "f_0", gcc_bin=mlib._resolved_gcc(),
    ) == [1]


@pytest.mark.parametrize("complexity", range(4))
def test_topic_24_mocked_gates_emit_negatives(monkeypatch, complexity):
    import mutation_library as mlib
    import family_topic_24 as family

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
    tests = family.family_topic_24.gen_tests(idx=0, complexity=complexity)
    entries = family.family_topic_24.gen_negatives(idx=0, complexity=complexity)

    assert len(tests) == 4
    assert len(entries) == 4
    assert [entry["expected"] for entry in entries] == [
        test.expected + 1 for test in tests
    ]
    assert {entry["spec_failure_mode"] for entry in entries} == {"off_by_one"}


@pytest.mark.parametrize("complexity", range(4))
def test_topic_24_real_gcc_parity_emits(monkeypatch, complexity):
    if not gcc_available():
        pytest.skip("gcc not available")
    import mutation_library as mlib
    import family_topic_24 as family

    monkeypatch.setattr(
        mlib,
        "_verify_admit_c_quad_rejects",
        lambda *args, **kwargs: (True, "mocked-rejected"),
    )
    telemetry = GenTelemetry()
    entries = family.family_topic_24.gen_negatives(
        idx=0, complexity=complexity, telemetry=telemetry,
    )

    assert len(entries) == 4, telemetry.summary()
    assert telemetry.emitted_by_mode == {"off_by_one": 1}


def test_topic_24_full_admission_round_trip_emits():
    if not gcc_available():
        pytest.skip("gcc not available")
    results = run_full_admission_tiers("family_topic_24", "family_topic_24")

    assert [result["row_count"] for result in results] == [4] * 4
    assert [result["emitted_by_mode"] for result in results] == [
        {"off_by_one": 1}
    ] * 4
