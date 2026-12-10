"""Strict-C translation and disjointness contract for the sealed outcome packet."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any
import unicodedata

from external_strict_c_benchmark import (
    canonical_json_bytes,
    canonical_sha256,
    extract_upstream_vectors,
    read_json_file,
    snapshot_repo_file,
)
from external_strict_c_outcome import (
    EXPECTED_SELECTED_TASK_IDS,
    EXPECTED_UPSTREAM,
    PACKET_ID,
    SEALED_SELECTION_ARTIFACT_REVISION,
    SEALED_SELECTION_RELATIVE_PATH,
    SEALED_SELECTION_SHA256,
    SEALED_SOURCE_RELATIVE_PATH,
    SEALED_SOURCE_SHA256,
    STRATA,
    TREATMENT_ARTIFACT_PREFIXES,
    load_sealed_selection_artifacts,
    validate_source_projection,
)
from external_strict_c_outcome_translations import TRANSLATION_CASES


SCHEMA_VERSION = 1
TRANSLATIONS_KIND = "humaneval_strict_c_outcome_translations"
TRANSLATION_POLICY = "human-eval-outcome-python-assert-to-strict-c-v3"
REFERENCE_REASONING = (
    "The C11 implementation follows the declared interface and source semantics "
    "directly. It validates pointer and capacity preconditions, uses bounded "
    "iteration, and keeps arithmetic inside the ranges stated by the instruction."
)
ADAPTERS = frozenset({
    "scalar_i64",
    "scalar_int",
    "scalar_bool",
    "string_bool",
    "string_int",
    "int_list_i64",
    "int_list_bool",
    "string_output",
})
STRATUM_ADAPTER = {
    "one_int_to_int": "scalar_i64",
    "multi_int_to_int": "scalar_int",
    "one_int_to_bool": "scalar_bool",
    "one_str_to_bool": "string_bool",
    "one_str_to_int": "string_int",
    "one_int_list_to_int": "int_list_i64",
    "one_int_list_to_bool": "int_list_bool",
    "one_str_to_str": "string_output",
}
EXPECTED_FAMILIES = {
    "recurrence_count": 2,
    "numeric_selection": 2,
    "number_property": 2,
    "string_validation": 2,
    "text_count": 2,
    "list_numeric": 2,
    "list_ordering": 2,
    "string_transform": 2,
}
SEALED_TRANSLATIONS_RELATIVE_PATH = (
    "docs/reports/external_strict_c_outcome_20260818/strict-c-translations-v3.json"
)
SEALED_TRANSLATIONS_SHA256 = (
    "8ab202b8544016e5f9bd7101eebc35e6cab5da70ed5120b69257c1ca52109d0a"
)
SEALED_TRANSLATIONS_PARENT_REVISION = (
    "8a655dfa900293a3b4ef0df1e4152d47e70812df"
)
SEALED_TRANSLATIONS_ARTIFACT_REVISION = (
    "d0fd92a6fe78ee433e903a77be4c70ef5d0bcdf0"
)

_CASE_KEYS = {
    "case_id",
    "upstream_task_id",
    "family",
    "stratum",
    "adapter",
    "function",
    "prototype",
    "instruction",
    "reference_code",
    "known_bad_code",
}
_TRANSLATION_KEYS = {
    "schema_version",
    "kind",
    "packet_id",
    "translation_policy",
    "upstream",
    "source",
    "selection_seal",
    "cases",
}
_CASE_ID_RE = re.compile(r"outcome-humaneval-\d{3}-[a-z0-9-]+\Z")
_C_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_VECTOR_MARKER_RE = re.compile(r"upstream-vector\s+\d{3}\s+([0-9a-f]{64})")
_SHA256_TOKEN_RE = re.compile(r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])")
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?![A-Za-z_])")
_FAMILY_SYMBOL_RE = re.compile(r"\bf_\d+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_FUNCTION_DEFINITION_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
)


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be nonempty text")
    return value


def _canonical_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def _target_symbol(code: str) -> str | None:
    for match in _FUNCTION_DEFINITION_RE.finditer(code):
        symbol = match.group(1)
        if symbol != "main":
            return symbol
    return None


def normalized_code_skeleton(
    code: str,
    *,
    function_symbol: str | None = None,
) -> str:
    """Normalize target symbols, numeric literals, and whitespace for overlap."""
    value = code
    symbol = function_symbol or _target_symbol(code)
    if symbol is not None and _C_IDENTIFIER_RE.fullmatch(symbol) is not None:
        value = re.sub(
            rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])",
            "f",
            value,
        )
    value = _FAMILY_SYMBOL_RE.sub("f", value)
    value = _NUMBER_RE.sub("N", value)
    return _WHITESPACE_RE.sub(" ", value).strip()


def _c_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _bool(value: Any, label: str) -> str:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a Boolean")
    return "true" if value else "false"


def _source_snapshot() -> dict[str, Any]:
    return {
        "path": SEALED_SOURCE_RELATIVE_PATH,
        "byte_length": 24618,
        "sha256": SEALED_SOURCE_SHA256,
    }


def _selection_snapshot() -> dict[str, Any]:
    return {
        "path": SEALED_SELECTION_RELATIVE_PATH,
        "byte_length": 4948,
        "sha256": SEALED_SELECTION_SHA256,
    }


def _validate_static_cases(cases: Any) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or len(cases) != len(EXPECTED_SELECTED_TASK_IDS):
        raise ValueError("outcome translations require exactly 16 cases")
    task_ids: list[str] = []
    case_ids: set[str] = set()
    functions: set[str] = set()
    families: Counter[str] = Counter()
    expected_strata = [name for name in STRATA for _ in range(2)]
    for index, (case, expected_task, expected_stratum) in enumerate(zip(
        cases, EXPECTED_SELECTED_TASK_IDS, expected_strata
    )):
        if not isinstance(case, dict) or set(case) != _CASE_KEYS:
            raise ValueError(f"outcome translation {index} schema is invalid")
        for field in _CASE_KEYS:
            _text(case[field], f"outcome translation {index}.{field}")
        task_id = case["upstream_task_id"]
        if task_id != expected_task:
            raise ValueError("outcome translation task order differs from selection")
        task_ids.append(task_id)
        if case["stratum"] != expected_stratum:
            raise ValueError(f"outcome translation {task_id} stratum is invalid")
        if case["adapter"] != STRATUM_ADAPTER[expected_stratum]:
            raise ValueError(f"outcome translation {task_id} adapter is invalid")
        case_id = case["case_id"]
        if _CASE_ID_RE.fullmatch(case_id) is None or case_id in case_ids:
            raise ValueError(f"outcome translation {task_id} case ID is invalid")
        case_ids.add(case_id)
        function = case["function"]
        if _C_IDENTIFIER_RE.fullmatch(function) is None or function in functions:
            raise ValueError(f"outcome translation {task_id} function is invalid")
        functions.add(function)
        if not function.startswith("rx2_he"):
            raise ValueError(f"outcome translation {task_id} function prefix is invalid")
        word = rf"(?<![A-Za-z0-9_]){re.escape(function)}(?![A-Za-z0-9_])"
        if len(re.findall(word, case["prototype"])) != 1:
            raise ValueError(f"outcome translation {task_id} prototype is unbound")
        if len(re.findall(word, case["instruction"])) != 1:
            raise ValueError(f"outcome translation {task_id} instruction is unbound")
        for code_field in ("reference_code", "known_bad_code"):
            if len(re.findall(word, case[code_field])) != 1:
                raise ValueError(
                    f"outcome translation {task_id} {code_field} is unbound"
                )
        families[case["family"]] += 1
    if task_ids != list(EXPECTED_SELECTED_TASK_IDS):
        raise ValueError("outcome translations do not close the source task join")
    if dict(families) != EXPECTED_FAMILIES:
        raise ValueError("outcome translations are not family-balanced")
    return cases


def build_translation_document(
    source_document: Any,
    selection_seal: Any,
) -> dict[str, Any]:
    """Bind the explicit translations to the exact pre-treatment selection."""
    source = validate_source_projection(source_document)
    if hashlib.sha256(canonical_json_bytes(source)).hexdigest() != SEALED_SOURCE_SHA256:
        raise ValueError("outcome translation source differs from the sealed bytes")
    if not isinstance(selection_seal, dict):
        raise ValueError("outcome selection seal must be an object")
    if (
        hashlib.sha256(canonical_json_bytes(selection_seal)).hexdigest()
        != SEALED_SELECTION_SHA256
    ):
        raise ValueError("outcome selection seal differs from the sealed bytes")
    if (
        selection_seal.get("source") != _source_snapshot()
        or selection_seal.get("selection_parent_revision")
        != "30431727f922a5598e423cad7c44964fc49dc6f5"
        or selection_seal.get("selected_task_ids")
        != list(EXPECTED_SELECTED_TASK_IDS)
        or selection_seal.get("selected_before_treatment") is not True
        or selection_seal.get("model_outputs_used") is not False
        or selection_seal.get("treatment_artifacts_used") is not False
    ):
        raise ValueError("outcome selection seal does not authorize translation")
    cases = _validate_static_cases([dict(case) for case in TRANSLATION_CASES])
    document = {
        "schema_version": SCHEMA_VERSION,
        "kind": TRANSLATIONS_KIND,
        "packet_id": PACKET_ID,
        "translation_policy": TRANSLATION_POLICY,
        "upstream": dict(EXPECTED_UPSTREAM),
        "source": _source_snapshot(),
        "selection_seal": _selection_snapshot(),
        "cases": cases,
    }
    canonical_json_bytes(document)
    return document


def validate_translation_document(
    document: Any,
    source_document: Any,
    selection_seal: Any,
) -> dict[str, Any]:
    """Replay the exact human-authored translation document."""
    if not isinstance(document, dict) or set(document) != _TRANSLATION_KEYS:
        raise ValueError("outcome translations schema is invalid")
    expected = build_translation_document(source_document, selection_seal)
    if document != expected:
        raise ValueError("outcome translations differ from the explicit source")
    return document


def _validate_translation_git_lineage(repo_root: Path) -> dict[str, Any]:
    try:
        parent = subprocess.check_output(
            ["git", "rev-parse", f"{SEALED_TRANSLATIONS_ARTIFACT_REVISION}^"],
            cwd=repo_root,
            text=True,
        ).strip()
        descendant = subprocess.run(
            [
                "git",
                "merge-base",
                "--is-ancestor",
                SEALED_TRANSLATIONS_ARTIFACT_REVISION,
                "HEAD",
            ],
            cwd=repo_root,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        changed = subprocess.check_output(
            [
                "git",
                "diff-tree",
                "--no-commit-id",
                "--name-status",
                "-r",
                SEALED_TRANSLATIONS_ARTIFACT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
        parent_paths = subprocess.check_output(
            [
                "git",
                "ls-tree",
                "-r",
                "--name-only",
                SEALED_TRANSLATIONS_PARENT_REVISION,
            ],
            cwd=repo_root,
            text=True,
        ).splitlines()
        payload = subprocess.check_output(
            [
                "git",
                "show",
                (
                    f"{SEALED_TRANSLATIONS_ARTIFACT_REVISION}:"
                    f"{SEALED_TRANSLATIONS_RELATIVE_PATH}"
                ),
            ],
            cwd=repo_root,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("outcome translation Git lineage is unavailable") from exc
    if parent != SEALED_TRANSLATIONS_PARENT_REVISION:
        raise ValueError("outcome translation artifact parent differs from the pin")
    if descendant.returncode != 0:
        raise ValueError("outcome translation artifact revision is not in HEAD")
    if changed != [f"A\t{SEALED_TRANSLATIONS_RELATIVE_PATH}"]:
        raise ValueError("outcome translation artifact commit is not isolated")
    if SEALED_TRANSLATIONS_RELATIVE_PATH in parent_paths or any(
        path.startswith(prefix)
        for path in parent_paths
        for prefix in TREATMENT_ARTIFACT_PREFIXES
    ):
        raise ValueError("outcome translation parent contains forbidden artifacts")
    if hashlib.sha256(payload).hexdigest() != SEALED_TRANSLATIONS_SHA256:
        raise ValueError("outcome translation artifact bytes differ from the pin")
    return {
        "artifact_revision": SEALED_TRANSLATIONS_ARTIFACT_REVISION,
        "parent_revision": SEALED_TRANSLATIONS_PARENT_REVISION,
        "isolated_addition": SEALED_TRANSLATIONS_RELATIVE_PATH,
        "treatment_artifacts_at_parent": 0,
    }


def load_sealed_translation_artifacts(
    repo_root: str | os.PathLike[str],
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    """Load and authenticate the tracked source, seal, and translations."""
    root = Path(repo_root).resolve(strict=True)
    source, selection_seal, selection_evidence = load_sealed_selection_artifacts(
        root
    )
    translation_path = root / SEALED_TRANSLATIONS_RELATIVE_PATH
    snapshot = snapshot_repo_file(translation_path, root)
    expected_snapshot = {
        "path": SEALED_TRANSLATIONS_RELATIVE_PATH,
        "byte_length": 24793,
        "sha256": SEALED_TRANSLATIONS_SHA256,
    }
    if snapshot != expected_snapshot:
        raise ValueError("tracked outcome translations differ from the byte pin")
    document = read_json_file(translation_path)
    translations = validate_translation_document(
        document, source, selection_seal
    )
    lineage = _validate_translation_git_lineage(root)
    return source, selection_seal, translations, {
        "selection": selection_evidence,
        "translations": snapshot,
        "translation_git_lineage": lineage,
    }


def _render_assertion(
    case: Mapping[str, Any],
    vector: Mapping[str, Any],
    index: int,
) -> list[str]:
    adapter = str(case["adapter"])
    function = str(case["function"])
    args = vector.get("args")
    expected = vector.get("expected")
    if not isinstance(args, list):
        raise ValueError("outcome vector args must be a list")
    if adapter in {"scalar_i64", "scalar_int", "scalar_bool"}:
        rendered_args = ", ".join(
            str(_integer(value, "scalar argument")) for value in args
        )
        if adapter == "scalar_bool":
            rendered_expected = _bool(expected, "scalar expected")
        else:
            rendered_expected = str(_integer(expected, "scalar expected"))
            if adapter == "scalar_i64":
                rendered_expected += "LL"
        return [f"    assert({function}({rendered_args}) == {rendered_expected});"]
    if adapter in {"string_bool", "string_int"}:
        if len(args) != 1 or not isinstance(args[0], str):
            raise ValueError(f"{adapter} requires one string argument")
        rendered_expected = (
            _bool(expected, "string expected")
            if adapter == "string_bool"
            else str(_integer(expected, "string expected"))
        )
        return [
            f"    assert({function}({_c_string(args[0])}) == {rendered_expected});"
        ]
    if adapter in {"int_list_i64", "int_list_bool"}:
        if len(args) != 1 or not isinstance(args[0], list):
            raise ValueError(f"{adapter} requires one integer-list argument")
        values = [_integer(value, "list element") for value in args[0]]
        name = f"values_{index}"
        body = []
        if values:
            body.append(
                f"const int {name}[] = {{{', '.join(str(value) for value in values)}}};"
            )
            pointer = name
            count = f"sizeof({name}) / sizeof({name}[0])"
        else:
            pointer = "NULL"
            count = "0U"
        rendered_expected = (
            _bool(expected, "list expected")
            if adapter == "int_list_bool"
            else f"{_integer(expected, 'list expected')}LL"
        )
        body.append(
            f"assert({function}({pointer}, {count}) == {rendered_expected});"
        )
        return ["    {"] + [f"        {line}" for line in body] + ["    }"]
    if adapter == "string_output":
        if (
            len(args) != 1
            or not isinstance(args[0], str)
            or not isinstance(expected, str)
        ):
            raise ValueError("string_output requires one string and one string result")
        return [
            "    {",
            f"        char output_{index}[512] = {{0}};",
            (
                f"        assert({function}({_c_string(args[0])}, output_{index}, "
                f"sizeof(output_{index})));"
            ),
            (
                f"        assert(strcmp(output_{index}, {_c_string(expected)}) == 0);"
            ),
            "    }",
        ]
    raise ValueError(f"unsupported outcome adapter: {adapter}")


def render_testbench(
    case: Mapping[str, Any],
    vectors: Sequence[Mapping[str, Any]],
) -> str:
    """Render every upstream vector into a deterministic strict-C testbench."""
    if case.get("adapter") not in ADAPTERS:
        raise ValueError("outcome case adapter is unsupported")
    lines = [
        "#include <assert.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        "#include <string.h>",
        str(case["prototype"]),
        "int main(void) {",
    ]
    for index, vector in enumerate(vectors):
        lines.append(
            f"    /* upstream-vector {index:03d} {canonical_sha256(vector)} */"
        )
        lines.extend(_render_assertion(case, vector, index))
    lines.extend(["    return 0;", "}", ""])
    return "\n".join(lines)


def materialize_cases(
    source_document: Any,
    selection_seal: Any,
    translations_document: Any,
) -> list[dict[str, Any]]:
    """Join all selected source rows to their exact C translations."""
    source = validate_source_projection(source_document)
    translations = validate_translation_document(
        translations_document, source, selection_seal
    )
    source_by_id = {row["task_id"]: row for row in source["rows"]}
    cases = []
    for translation in translations["cases"]:
        task_id = translation["upstream_task_id"]
        source_row = source_by_id[task_id]
        vectors = extract_upstream_vectors(source_row["test"])
        cases.append({
            **translation,
            "source_row": dict(source_row),
            "source_vectors": vectors,
            "quadruplet": {
                "instruction": translation["instruction"],
                "reasoning": REFERENCE_REASONING,
                "code": translation["reference_code"],
                "testbench": render_testbench(translation, vectors),
            },
        })
    return cases


def _nested_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        result: list[str] = []
        for key, item in value.items():
            result.extend(_nested_strings(key))
            result.extend(_nested_strings(item))
        return result
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result = []
        for item in value:
            result.extend(_nested_strings(item))
        return result
    return []


def _response_code(value: str) -> str | None:
    for closing in ("</think>", "</thought>"):
        if closing in value:
            answer = value.split(closing, 1)[1].strip()
            return answer or None
    if "#include" in value or ("{" in value and "(" in value):
        return value.strip()
    return None


def _case_inventory(cases: Sequence[Mapping[str, Any]]) -> dict[str, set[str]]:
    return {
        "source_rows": {
            canonical_sha256(case["source_row"]) for case in cases
        },
        "task_ids": {str(case["upstream_task_id"]) for case in cases},
        "case_ids": {str(case["case_id"]) for case in cases},
        "symbols": {str(case["function"]) for case in cases},
        "instructions": {
            _canonical_text(str(case["quadruplet"]["instruction"]))
            for case in cases
        },
        "codes": {
            str(case["quadruplet"]["code"]).strip() for case in cases
        },
        "skeletons": {
            normalized_code_skeleton(
                str(case["quadruplet"]["code"]),
                function_symbol=str(case["function"]),
            )
            for case in cases
        },
        "vector_sets": {
            canonical_sha256(case["source_vectors"]) for case in cases
        },
        "vectors": {
            canonical_sha256(vector)
            for case in cases
            for vector in case["source_vectors"]
        },
    }


def _certificate_inventory(certificate: Any, *, label: str) -> dict[str, set[str]]:
    if not isinstance(certificate, dict):
        raise ValueError(f"{label} certificate must be an object")
    entries = certificate.get("entries")
    if (
        not isinstance(entries, list)
        or not entries
        or certificate.get("case_count") != len(entries)
    ):
        raise ValueError(f"{label} certificate is incomplete")
    inventory = {
        "source_rows": set(),
        "task_ids": set(),
        "case_ids": set(),
        "symbols": set(),
        "instructions": set(),
        "codes": set(),
        "skeletons": set(),
        "vector_sets": set(),
        "vectors": set(),
    }
    for index, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{label} entry {index} is invalid")
        quad = entry.get("quadruplet")
        if not isinstance(quad, Mapping):
            raise ValueError(f"{label} entry {index} lacks a quadruplet")
        symbol = _text(entry.get("function"), f"{label} entry {index}.function")
        inventory["source_rows"].add(
            _text(entry.get("source_row_sha256"), f"{label} entry {index}.row")
        )
        inventory["task_ids"].add(
            _text(entry.get("upstream_task_id"), f"{label} entry {index}.task")
        )
        inventory["case_ids"].add(
            _text(entry.get("case_id"), f"{label} entry {index}.case")
        )
        inventory["symbols"].add(symbol)
        instruction = _text(
            quad.get("instruction"), f"{label} entry {index}.instruction"
        )
        code = _text(quad.get("code"), f"{label} entry {index}.code")
        testbench = _text(
            quad.get("testbench"), f"{label} entry {index}.testbench"
        )
        inventory["instructions"].add(_canonical_text(instruction))
        inventory["codes"].add(code.strip())
        inventory["skeletons"].add(
            normalized_code_skeleton(code, function_symbol=symbol)
        )
        inventory["vector_sets"].add(
            _text(
                entry.get("source_vectors_sha256"),
                f"{label} entry {index}.vectors",
            )
        )
        inventory["vectors"].update(_VECTOR_MARKER_RE.findall(testbench))
    return inventory


def scan_external_v1_disjointness(
    cases: Sequence[Mapping[str, Any]],
    external_v1_certificate: Any,
) -> dict[str, int]:
    """Prove that translated v2 identities and content do not reuse v1."""
    outcome = _case_inventory(cases)
    v1 = _certificate_inventory(external_v1_certificate, label="external-v1")
    scan = {
        f"{field}_hits": len(outcome[field] & v1[field])
        for field in outcome
    }
    if any(scan.values()):
        raise ValueError(f"outcome packet overlaps external-v1: {scan}")
    return scan


def scan_training_disjointness(
    cases: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Replay all required exact and normalized training exclusion surfaces."""
    outcome = _case_inventory(cases)
    strings: list[str] = []
    instructions: set[str] = set()
    codes: set[str] = set()
    skeletons: set[str] = set()
    row_hashes: set[str] = set()
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"training record {index} must be an object")
        row_hashes.add(canonical_sha256(record))
        strings.extend(_nested_strings(record))
        instruction = record.get("instruction")
        if isinstance(instruction, str) and instruction.strip():
            instructions.add(_canonical_text(instruction))
        for value in _nested_strings(record):
            code = _response_code(value)
            if code is not None:
                codes.add(code.strip())
                skeletons.add(normalized_code_skeleton(code))
    raw = "\n".join(strings)
    folded = raw.casefold()
    sha_tokens = set(_SHA256_TOKEN_RE.findall(raw))
    scan = {
        "row_count": len(records),
        "scanned_string_count": len(strings),
        "source_rows_hits": len(outcome["source_rows"] & (row_hashes | sha_tokens)),
        "task_ids_hits": sum(task.casefold() in folded for task in outcome["task_ids"]),
        "case_ids_hits": sum(case.casefold() in folded for case in outcome["case_ids"]),
        "symbols_hits": sum(symbol.casefold() in folded for symbol in outcome["symbols"]),
        "instructions_hits": len(outcome["instructions"] & instructions),
        "codes_hits": len(outcome["codes"] & codes),
        "skeletons_hits": len(outcome["skeletons"] & skeletons),
        "vector_sets_hits": len(outcome["vector_sets"] & sha_tokens),
        "vectors_hits": len(outcome["vectors"] & sha_tokens),
    }
    if any(value for key, value in scan.items() if key.endswith("_hits")):
        raise ValueError(f"outcome packet overlaps training: {scan}")
    return scan


def translation_summary(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return a compact deterministic summary for materializer logging."""
    cases = document["cases"]
    return {
        "case_count": len(cases),
        "family_counts": dict(sorted(Counter(case["family"] for case in cases).items())),
        "packet_id": PACKET_ID,
        "selection_revision": SEALED_SELECTION_ARTIFACT_REVISION,
        "translation_sha256": hashlib.sha256(
            canonical_json_bytes(document)
        ).hexdigest(),
    }
