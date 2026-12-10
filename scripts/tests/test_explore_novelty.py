import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
sys.path.insert(0, _SCRIPTS)

from explore.novelty import (
    NoveltyTracker,
    expected_values,
    inspect_quad,
    normalize_code_skeleton,
    normalize_instruction_template,
    reasoning_claims_supported,
)


def test_normalizers_replace_function_names_and_numbers():
    code = "int f_123(int seed){ int x = seed + 42; return f_9(x) + 7; }"
    instr = "Implement int f_123 and return 42 after 7 bounded stages."

    assert normalize_code_skeleton(code) == (
        "int f_N(int seed){ int x = seed + N; return f_N(x) + N; }"
    )
    assert normalize_instruction_template(instr) == (
        "Implement int f_N and return N after N bounded stages."
    )


def test_expected_values_parse_c_literal_suffixes_bases_and_casts():
    testbench = (
        "int main(void){ "
        "assert(f_1(1) == 3L); "
        "assert(f_1(2) == 4u); "
        "assert(f_1(3) == 0x10); "
        "assert(f_1(4) == (size_t)5); "
        "return 0; }"
    )

    assert expected_values(testbench) == [3, 4, 16, 5]


def test_normalizers_replace_c_literal_suffixes_and_bases():
    code_a = "int f_1(int seed){ return seed + 10L + 0x10 + 3u; }"
    code_b = "int f_2(int seed){ return seed + 10 + 16 + 3; }"
    instr = "Implement int f_3 and return 7U after seeing 0x10 cases."

    assert normalize_code_skeleton(code_a) == normalize_code_skeleton(code_b)
    assert normalize_instruction_template(instr) == (
        "Implement int f_N and return N after seeing N cases."
    )


def test_inspect_quad_counts_asserts_and_distinct_expected_values():
    quad = {
        "instruction": "Implement int f_1(int seed).",
        "reasoning": "The bounded testbench has varied outputs.",
        "code": "int f_1(int seed){ return seed % 3; }",
        "testbench": (
            "#include <assert.h>\n"
            "int f_1(int seed);\n"
            "int main(void){ assert(f_1(1) == 1); assert(f_1(2) == 2); "
            "assert(f_1(4) == 1); return 0; }\n"
        ),
        "topic": "unit",
    }

    metrics = inspect_quad(quad)

    assert metrics.assert_count == 3
    assert metrics.distinct_expected_count == 2
    assert metrics.valid_shape is True
    assert metrics.reject_reason is None


def test_reasoning_claims_require_distinct_expected_values():
    reasoning = "Distinct seeds yield distinct final results, so the testbench discriminates."

    assert reasoning_claims_supported(reasoning, distinct_expected_count=2) is True
    assert reasoning_claims_supported(reasoning, distinct_expected_count=1) is False


def test_tracker_rejects_repeated_skeleton_after_cap():
    tracker = NoveltyTracker(max_code_skeleton=1, max_instruction_template=2)
    quad = {
        "instruction": "Implement int f_1(int seed).",
        "reasoning": "Bounded arithmetic.",
        "code": "int f_1(int seed){ return seed % 3; }",
        "testbench": (
            "#include <assert.h>\nint f_1(int seed);\n"
            "int main(void){ assert(f_1(1) == 1); assert(f_1(2) == 2); "
            "assert(f_1(3) == 0); return 0; }\n"
        ),
        "topic": "unit",
    }

    first = tracker.evaluate(quad, source="composition", source_meta={"depth": 2})
    tracker.accept(first)
    second = tracker.evaluate(quad, source="composition", source_meta={"depth": 2})

    assert first.accepted is True
    assert second.accepted is False
    assert second.reject_reason == "low_novelty"


def test_tracker_treats_string_sequence_as_single_element_and_bad_depth_as_default():
    tracker = NoveltyTracker()
    quad = {
        "instruction": "Implement int f_1(int seed).",
        "reasoning": "Bounded arithmetic.",
        "code": "int f_1(int seed){ return seed % 3; }",
        "testbench": (
            "#include <assert.h>\nint f_1(int seed);\n"
            "int main(void){ assert(f_1(1) == 1); assert(f_1(2) == 2); "
            "assert(f_1(3) == 0); return 0; }\n"
        ),
        "topic": "unit",
    }

    decision = tracker.evaluate(
        quad,
        source="composition",
        source_meta={"depth": "not-an-int", "primitive_sequence": "rotl"},
    )
    tracker.accept(decision)

    assert decision.accepted is True
    assert decision.novelty["depth"] == 1
    assert decision.novelty["primitive_sequence"] == ["rotl"]
    assert tracker.sequence_counts["rotl"] == 1
    assert tracker.sequence_counts[""] == 0
