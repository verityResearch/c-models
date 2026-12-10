"""Deterministic fresh semantic source for the exit/interface experiment.

The source is mechanically authored in-repository and never consumes model
output or either external evaluation packet.  Each abstract classification
task has a canonical scalar rendering and one strict-C prototype-diverse
rendering, joined by four explicit semantic vectors.
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

try:
    from . import reasoning_exit_interface_data as paired
except ImportError:  # pragma: no cover - direct module import in repository tests
    import reasoning_exit_interface_data as paired


SOURCE_ID = "reasoning-exit-interface-treatment-v1"
VARIANTS_PER_PROFILE = 4
ROW_COUNT = len(paired.PROTOTYPE_PROFILES) * VARIANTS_PER_PROFILE
_BALANCE_SEARCH_LIMIT = 256
_BALANCE_CLAUSE = (
    " The classifier uses comparisons only, keeps every result bounded, and "
    "preserves the supplied semantic feature."
)


def _predicate(variant: int, profile_index: int) -> dict[str, Any]:
    if variant == 0:
        threshold = 2 + profile_index
        return {
            "name": "below_threshold",
            "parameters": {"threshold": threshold, "low": 11, "high": 23},
            "expression": f"feature < {threshold} ? 11 : 23",
            "inputs": [0, threshold - 1, threshold, threshold + 2],
            "evaluate": lambda value: 11 if value < threshold else 23,
        }
    if variant == 1:
        sentinel = 3 + profile_index
        return {
            "name": "equals_sentinel",
            "parameters": {"sentinel": sentinel, "equal": 31, "other": 17},
            "expression": f"feature == {sentinel} ? 31 : 17",
            "inputs": [0, sentinel - 1, sentinel, sentinel + 1],
            "evaluate": lambda value: 31 if value == sentinel else 17,
        }
    if variant == 2:
        pivot = 2 + profile_index
        return {
            "name": "three_way_order",
            "parameters": {"pivot": pivot, "below": 29, "equal": 37, "above": 41},
            "expression": (
                f"feature > {pivot} ? 41 : (feature == {pivot} ? 37 : 29)"
            ),
            "inputs": [0, pivot - 1, pivot, pivot + 2],
            "evaluate": lambda value: 41 if value > pivot else (37 if value == pivot else 29),
        }
    divisor = 3 + (profile_index % 2)
    return {
        "name": "modular_class",
        "parameters": {"divisor": divisor, "remainder": 1, "match": 47, "other": 43},
        "expression": f"feature % {divisor} == 1 ? 47 : 43",
        "inputs": [0, 1, divisor + 1, divisor + 2],
        "evaluate": lambda value: 47 if value % divisor == 1 else 43,
    }


def _boolean_predicate(variant: int) -> dict[str, Any]:
    rows = (
        ("flag_select_a", "feature != 0 ? 13 : 7", lambda value: 13 if value else 7),
        ("flag_select_b", "feature == 0 ? 19 : 11", lambda value: 19 if not value else 11),
        ("flag_select_c", "feature != 0 ? 29 : 5", lambda value: 29 if value else 5),
        ("flag_select_d", "feature == 0 ? 3 : 31", lambda value: 3 if not value else 31),
    )
    name, expression, evaluate = rows[variant]
    return {
        "name": name,
        "parameters": {"false_input": 0, "true_input": 1},
        "expression": expression,
        "inputs": [0, 1, 0, 1],
        "evaluate": evaluate,
    }


def _c_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def _generic_cases(predicate: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [
        {"feature": value, "semantic_input": {"feature": value}}
        for value in predicate["inputs"]
    ]


def _profile_cases(
    profile: str,
    variant: int,
    predicate: Mapping[str, Any],
) -> list[dict[str, Any]]:
    if profile == "boolean":
        literal_forms = (
            ("0", "false"),
            ("1", "true"),
            ("(1 - 1)", "(bool)(2 == 3)"),
            ("(2 - 1)", "(bool)(3 > 2)"),
        )
        return [
            {
                "feature": feature,
                "semantic_input": {"flag": bool(feature), "form": index},
                "canonical_argument": literal_forms[index][0],
                "diverse_argument": literal_forms[index][1],
            }
            for index, feature in enumerate(predicate["inputs"])
        ]
    if profile == "nul_string":
        if variant == 0:
            raw = ["x" * int(value) for value in predicate["inputs"]]
        elif variant == 1:
            raw = ["", "a", "b", "d"]
        elif variant == 2:
            raw = ["b" + ("a" * int(value)) for value in predicate["inputs"]]
        else:
            raw = ["", "al", "am", "az"]
        features = (
            [len(value) for value in raw]
            if variant == 0
            else [
                (0 if not value else ord(value[0]))
                if variant == 1
                else value.count("a")
                if variant == 2
                else (0 if not value else ord(value[-1]))
                for value in raw
            ]
        )
        return [
            {
                "feature": feature,
                "semantic_input": {"text": value},
                "diverse_argument": _c_string(value),
            }
            for feature, value in zip(features, raw)
        ]
    if profile == "pointer_plus_count":
        result = []
        for index, requested in enumerate(predicate["inputs"]):
            feature = int(requested)
            if variant == 0:
                values = [index + 1] * feature
            elif variant == 1:
                values = [] if index == 0 else [feature, 91]
                if index == 0:
                    feature = 0
            elif variant == 2:
                values = [] if index == 0 else [91, feature]
                if index == 0:
                    feature = 0
            else:
                values = [index + 7] * feature
            result.append({
                "feature": feature,
                "semantic_input": {"values": values, "count": len(values)},
                "values": values,
            })
        return result
    return _generic_cases(predicate)


def _nul_predicate(variant: int) -> dict[str, Any]:
    if variant == 1:
        return {
            "name": "first_byte_order",
            "parameters": {"pivot": 98, "below": 29, "equal": 37, "above": 41},
            "expression": "feature > 98 ? 41 : (feature == 98 ? 37 : 29)",
            "inputs": [0, 97, 98, 100],
            "evaluate": lambda value: 41 if value > 98 else (37 if value == 98 else 29),
        }
    if variant == 3:
        return {
            "name": "last_byte_order",
            "parameters": {"pivot": 109, "below": 11, "equal": 37, "above": 23},
            "expression": "feature > 109 ? 23 : (feature == 109 ? 37 : 11)",
            "inputs": [0, 108, 109, 122],
            "evaluate": lambda value: 23 if value > 109 else (37 if value == 109 else 11),
        }
    return _predicate(variant, 4)


def _diverse_contract(
    profile: str,
    variant: int,
    symbol: str,
    predicate: Mapping[str, Any],
) -> tuple[str, str, str, str, str]:
    expression = str(predicate["expression"])
    if profile == "scalar":
        prototype = f"int {symbol}(long scalar_value)"
        feature_code = "long feature = scalar_value;"
        detail = "classify the supplied long scalar"
        headers = ""
    elif profile == "boolean":
        prototype = f"int {symbol}(bool flag)"
        feature_code = "int feature = flag ? 1 : 0;"
        detail = "map the Boolean flag through the declared two-case classifier"
        headers = "#include <stdbool.h>\n"
    elif profile == "size":
        prototype = f"int {symbol}(size_t extent)"
        feature_code = "size_t feature = extent;"
        detail = "classify the supplied size without narrowing it"
        headers = "#include <stddef.h>\n"
    elif profile == "pointer_plus_count":
        prototype = f"int {symbol}(const int *values, size_t count)"
        if variant == 0:
            feature_code = "(void)values; size_t feature = count;"
            detail = "classify the number of readable elements"
        elif variant == 1:
            feature_code = (
                "int feature = 0; if (values != NULL && count > 0U) "
                "{ feature = values[0]; }"
            )
            detail = "classify the first element, using zero for an empty input"
        elif variant == 2:
            feature_code = (
                "int feature = 0; if (values != NULL && count > 0U) "
                "{ feature = values[count - 1U]; }"
            )
            detail = "classify the last element, using zero for an empty input"
        else:
            feature_code = "(void)values; size_t feature = count;"
            detail = (
                "classify the number of readable elements under the modular "
                "rule"
            )
        headers = "#include <stddef.h>\n"
    elif profile == "nul_string":
        prototype = f"int {symbol}(const char *text)"
        if variant == 0:
            feature_code = (
                "size_t feature = 0U; while (text[feature] != '\\0') "
                "{ ++feature; }"
            )
            detail = "classify the NUL-terminated string length"
        elif variant == 1:
            feature_code = (
                "unsigned int feature = text[0] == '\\0' ? 0U : "
                "(unsigned int)(unsigned char)text[0];"
            )
            detail = "classify the first byte, using zero for an empty string"
        elif variant == 2:
            feature_code = (
                "size_t feature = 0U; for (size_t i = 0U; text[i] != '\\0'; ++i) "
                "{ if (text[i] == 'a') { ++feature; } }"
            )
            detail = "classify the number of lowercase a bytes"
        else:
            feature_code = (
                "unsigned int feature = 0U; for (size_t i = 0U; "
                "text[i] != '\\0'; ++i) { feature = "
                "(unsigned int)(unsigned char)text[i]; }"
            )
            detail = "classify the final byte, using zero for an empty string"
        headers = "#include <stddef.h>\n"
    else:
        prototype = f"bool {symbol}(int value, int *out_result)"
        result_expression = expression
        code = (
            "#include <stdbool.h>\n#include <stddef.h>\n"
            f"{prototype} {{ if (out_result == NULL) {{ return false; }} "
            f"int feature = value; int result = {result_expression}; "
            "out_result[0] = result; return true; }"
        )
        instruction = (
            f"Implement {prototype}: return false when out_result is null; "
            "otherwise classify value, store the result, and return true."
        )
        reasoning = (
            "Validate the output destination before computing the bounded "
            "classification, then store exactly one result and report success."
        )
        return prototype, instruction, reasoning, code, "#include <stdbool.h>\n#include <stddef.h>\n"

    code = f"{headers}{prototype} {{ {feature_code} return {expression}; }}"
    instruction = f"Implement {prototype}: {detail}."
    reasoning = (
        "Derive only the declared semantic feature from the interface, then "
        "apply the bounded classifier without changing the input contract."
    )
    return prototype, instruction, reasoning, code, headers


def _vector_assertions(
    *,
    profile: str,
    variant: int,
    index: int,
    case: Mapping[str, Any],
    expected: int,
    canonical_symbol: str,
    diverse_symbol: str,
) -> tuple[str, str]:
    feature = int(case["feature"])
    canonical_argument = str(case.get("canonical_argument", feature))
    canonical = (
        f"    assert({canonical_symbol}({canonical_argument}) == {expected});"
    )
    if profile == "scalar":
        diverse = f"    assert({diverse_symbol}({feature}L) == {expected});"
    elif profile == "boolean":
        diverse = (
            f"    assert({diverse_symbol}({case['diverse_argument']}) == {expected});"
        )
    elif profile == "size":
        diverse = (
            f"    assert({diverse_symbol}((size_t){feature}) == {expected});"
        )
    elif profile == "pointer_plus_count":
        values = list(case["values"])
        if not values:
            diverse = f"    assert({diverse_symbol}(NULL, 0U) == {expected});"
        else:
            contents = ", ".join(str(value) for value in values)
            diverse = (
                f"    const int values_{index}[] = {{{contents}}};\n"
                f"    assert({diverse_symbol}(values_{index}, "
                f"sizeof(values_{index}) / sizeof(values_{index}[0])) == {expected});"
            )
    elif profile == "nul_string":
        diverse = (
            f"    assert({diverse_symbol}({case['diverse_argument']}) == {expected});"
        )
    else:
        diverse = (
            f"    int observed_{index} = -1;\n"
            f"    assert({diverse_symbol}({feature}, &observed_{index}) == true);\n"
            f"    assert(observed_{index} == {expected});"
        )
        if index == 0:
            diverse += (
                f"\n    assert({diverse_symbol}({feature}, NULL) == false);"
            )
    return canonical, diverse


def _row(profile: str, profile_index: int, variant: int) -> dict[str, Any]:
    predicate = (
        _boolean_predicate(variant)
        if profile == "boolean"
        else _nul_predicate(variant)
        if profile == "nul_string"
        else _predicate(variant, profile_index)
    )
    cases = _profile_cases(profile, variant, predicate)
    canonical_symbol = f"rei_c_{profile}_{variant}"
    diverse_symbol = f"rei_d_{profile}_{variant}"
    canonical_prototype = f"int {canonical_symbol}(int value)"
    canonical_instruction = (
        f"Implement {canonical_prototype}: classify the supplied abstract "
        f"feature using the {predicate['name']} rule."
    )
    canonical_reasoning = (
        "The scalar is the already-derived semantic feature, so apply the "
        "bounded classification rule directly and return its small result."
    )
    canonical_code = (
        f"{canonical_prototype} {{ int feature = value; "
        f"return {predicate['expression']}; }}"
    )
    (
        diverse_prototype,
        diverse_instruction,
        diverse_reasoning,
        diverse_code,
        diverse_headers,
    ) = _diverse_contract(profile, variant, diverse_symbol, predicate)

    vectors = []
    canonical_fragments = []
    diverse_fragments = []
    for vector_index, case in enumerate(cases):
        expected = int(predicate["evaluate"](int(case["feature"])))
        canonical_assertion, diverse_assertion = _vector_assertions(
            profile=profile,
            variant=variant,
            index=vector_index,
            case=case,
            expected=expected,
            canonical_symbol=canonical_symbol,
            diverse_symbol=diverse_symbol,
        )
        semantic_output: Any = (
            {"success": True, "value": expected}
            if profile == "output_pointer"
            else expected
        )
        vector = {
            "vector_id": f"rei-vector-{profile}-{variant}-{vector_index}",
            "semantic_input": dict(case["semantic_input"]),
            "semantic_output": semantic_output,
            "expected_c_literal": str(expected),
            "canonical_assertion": canonical_assertion,
            "diverse_interface_assertion": diverse_assertion,
        }
        marker = (
            f"    /* semantic-vector {vector_index:03d} "
            f"{paired.canonical_sha256(vector)} */\n"
        )
        vectors.append(vector)
        canonical_fragments.append(marker + canonical_assertion + "\n")
        diverse_fragments.append(marker + diverse_assertion + "\n")

    canonical = {
        "function_symbol": canonical_symbol,
        "prototype": canonical_prototype,
        "instruction": canonical_instruction,
        "reasoning": canonical_reasoning,
        "code": canonical_code,
        "testbench": (
            "#include <assert.h>\n"
            f"{canonical_prototype};\nint main(void) {{\n"
            + "".join(canonical_fragments)
            + "    return 0;\n}\n"
        ),
    }
    diverse = {
        "function_symbol": diverse_symbol,
        "prototype": diverse_prototype,
        "instruction": diverse_instruction,
        "reasoning": diverse_reasoning,
        "code": diverse_code,
        "testbench": (
            "#include <assert.h>\n"
            f"{diverse_headers}{diverse_prototype};\nint main(void) {{\n"
            + "".join(diverse_fragments)
            + "    return 0;\n}\n"
        ),
    }
    semantic_ir = {
        "task_id": f"rei-task-{profile}-{variant}",
        "operation": str(predicate["name"]),
        "operation_parameters": dict(predicate["parameters"]),
        "prototype_profile": profile,
        "feature_contract": (
            "abstract scalar"
            if profile == "scalar"
            else profile.replace("_", "-")
        ),
    }
    return {
        "pair_id": f"rei-pair-{profile}-{variant}",
        "prototype_profile": profile,
        "semantic_ir": semantic_ir,
        "semantic_ir_sha256": paired.canonical_sha256(semantic_ir),
        "hidden_vectors": vectors,
        "hidden_vectors_sha256": paired.canonical_sha256(vectors),
        "canonical": canonical,
        "diverse_interface": diverse,
    }


def _unbalanced_source() -> dict[str, Any]:
    rows = [
        _row(profile, profile_index, variant)
        for profile_index, profile in enumerate(paired.PROTOTYPE_PROFILES)
        for variant in range(VARIANTS_PER_PROFILE)
    ]
    return paired.validate_semantic_source_document({
        "schema_version": 1,
        "kind": paired.SEMANTIC_SOURCE_KIND,
        "source_id": SOURCE_ID,
        "generator_profile": paired.SEMANTIC_SOURCE_PROFILE,
        "row_count": len(rows),
        "rows": rows,
    })


def _row_token_count(row: Mapping[str, Any], tokenizer: Any, seq_len: int) -> int:
    return paired.experiment.shifted_supervised_token_count(
        [dict(row)],
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="treatment balance row",
    )


def _rendering_token_count(
    source: Mapping[str, Any],
    row_index: int,
    rendering: str,
    tokenizer: Any,
    seq_len: int,
) -> int:
    rendered = source["rows"][row_index][rendering]
    semantic_row = source["rows"][row_index]
    return _row_token_count(
        {
            "instruction": rendered["instruction"],
            "response": (
                f"<think>{rendered['reasoning']}</think>{rendered['code']}"
            ),
            "pair_id": semantic_row["pair_id"],
            "semantic_ir_sha256": semantic_row["semantic_ir_sha256"],
        },
        tokenizer,
        seq_len,
    )


def _balance(source: dict[str, Any], tokenizer: Any, seq_len: int) -> dict[str, Any]:
    canonical_rows, diverse_rows = paired.materialized_rows(source)
    canonical_total = paired.experiment.shifted_supervised_token_count(
        canonical_rows, tokenizer=tokenizer, seq_len=seq_len, label="canonical treatment"
    )
    diverse_total = paired.experiment.shifted_supervised_token_count(
        diverse_rows, tokenizer=tokenizer, seq_len=seq_len, label="diverse treatment"
    )
    if canonical_total == diverse_total:
        return source

    balanced = copy.deepcopy(source)
    rendering = (
        "canonical" if canonical_total < diverse_total else "diverse_interface"
    )
    remaining = abs(canonical_total - diverse_total)

    # Spread meaningful neutral clauses round-robin instead of concentrating a
    # large token-matching artifact in one example.  Stop before overshooting;
    # the short exact residual is handled below under the held tokenizer.
    while remaining:
        progressed = False
        for row_index in range(len(balanced["rows"])):
            before = _rendering_token_count(
                balanced, row_index, rendering, tokenizer, seq_len
            )
            original = balanced["rows"][row_index][rendering]["reasoning"]
            balanced["rows"][row_index][rendering]["reasoning"] = (
                original + _BALANCE_CLAUSE
            )
            try:
                after = _rendering_token_count(
                    balanced, row_index, rendering, tokenizer, seq_len
                )
            except ValueError:
                balanced["rows"][row_index][rendering]["reasoning"] = original
                continue
            delta = after - before
            if delta < 1 or delta > remaining:
                balanced["rows"][row_index][rendering]["reasoning"] = original
                continue
            remaining -= delta
            progressed = True
            if not remaining:
                break
        if not progressed:
            break

    # A byte-level BPE can merge at the append boundary, so measure every
    # candidate rather than assuming one word equals one token.
    if remaining:
        residual_filled = False
        for row_index in range(len(balanced["rows"])):
            before = _rendering_token_count(
                balanced, row_index, rendering, tokenizer, seq_len
            )
            original = balanced["rows"][row_index][rendering]["reasoning"]
            for repeats in range(1, _BALANCE_SEARCH_LIMIT + 1):
                balanced["rows"][row_index][rendering]["reasoning"] = (
                    original + (" exact" * repeats)
                )
                try:
                    after = _rendering_token_count(
                        balanced, row_index, rendering, tokenizer, seq_len
                    )
                except ValueError:
                    break
                if after - before == remaining:
                    remaining = 0
                    residual_filled = True
                    break
                if after - before > remaining:
                    break
            if residual_filled:
                break
            balanced["rows"][row_index][rendering]["reasoning"] = original
    if remaining:
        raise ValueError(
            "could not balance treatment source within seq_len and search bound"
        )
    balanced = paired.validate_semantic_source_document(balanced)
    canonical_rows, diverse_rows = paired.materialized_rows(balanced)
    final_canonical = paired.experiment.shifted_supervised_token_count(
        canonical_rows, tokenizer=tokenizer, seq_len=seq_len, label="balanced canonical"
    )
    final_diverse = paired.experiment.shifted_supervised_token_count(
        diverse_rows, tokenizer=tokenizer, seq_len=seq_len, label="balanced diverse"
    )
    if final_canonical != final_diverse:
        raise ValueError("treatment token balancing did not reach exact parity")
    return balanced


def build_treatment_semantic_source(
    *, tokenizer: Any, seq_len: int
) -> dict[str, Any]:
    """Build exactly 24 fresh pairs and balance held response-token totals."""
    if isinstance(seq_len, bool) or not isinstance(seq_len, int):
        raise TypeError("seq_len must be an integer")
    if seq_len < 128:
        raise ValueError("seq_len must be at least 128")
    if tokenizer is None or not callable(getattr(tokenizer, "encode", None)):
        raise TypeError("tokenizer must provide the held encode contract")
    return _balance(_unbalanced_source(), tokenizer, seq_len)
