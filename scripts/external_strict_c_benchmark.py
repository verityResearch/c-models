"""Source-bound HumanEval-to-Strict-C diagnostic packet contracts."""

from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
from typing import Any, Callable, Mapping, Sequence
import unicodedata


SCHEMA_VERSION = 1
BENCHMARK_ID = "humaneval-strict-c-v1"
SOURCE_KIND = "humaneval_source_projection"
TRANSLATIONS_KIND = "humaneval_strict_c_translations"
CERTIFICATE_KIND = "external_strict_c_benchmark_certificate"
CANONICAL_CERTIFICATE_RELATIVE_PATH = (
    "docs/reports/external_strict_c_benchmark_20260818/certificate.json"
)
CANONICAL_CERTIFICATE_SHA256 = (
    "4967461e5312f003ff9a30b6f42dd3050fc2b1f2064eb152569e9fbb02f0a34b"
)
CANONICAL_CERTIFICATE_BYTE_LENGTH = 76482
TRANSLATION_POLICY = "human-eval-python-assert-to-strict-c-v1"
REFERENCE_REASONING = (
    "The strict-C reference implements the stated public interface directly. "
    "It uses bounded iteration and widened intermediates where needed, handles "
    "the declared empty or boundary cases, and computes the exact result checked "
    "by every mechanically translated upstream assertion."
)
EXPECTED_TASK_IDS = (
    "HumanEval/3",
    "HumanEval/8",
    "HumanEval/13",
    "HumanEval/18",
    "HumanEval/24",
    "HumanEval/31",
    "HumanEval/40",
    "HumanEval/43",
    "HumanEval/49",
    "HumanEval/56",
    "HumanEval/57",
    "HumanEval/59",
    "HumanEval/66",
    "HumanEval/76",
    "HumanEval/97",
    "HumanEval/127",
)
EXPECTED_UPSTREAM = {
    "repository": "https://github.com/openai/human-eval",
    "revision": "6d43fb980f9fee3c892a914eda09951f772ad10d",
    "archive_path": "data/HumanEval.jsonl.gz",
    "archive_sha256": (
        "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
    ),
    "license_spdx": "MIT",
    "license_sha256": (
        "bcba3de214851cce46ed5af42d6698044616eeace887c3231bc7a20474ab639e"
    ),
}
_ADAPTERS = {
    "scalar_bool",
    "scalar_int",
    "int_list_bool",
    "int_list_pair_i64",
    "two_strings_size",
    "string_bool",
    "string_int",
    "interval_yes_no_bool",
}
_SOURCE_KEYS = {
    "task_id", "prompt", "entry_point", "canonical_solution", "test",
}
_TRANSLATION_KEYS = {
    "case_id",
    "upstream_task_id",
    "family",
    "adapter",
    "function",
    "prototype",
    "instruction",
    "reference_code",
    "known_bad_code",
}
_SNAPSHOT_KEYS = {"path", "byte_length", "sha256"}
_TRAINING_KEYS = {"sha256", "byte_length", "row_count"}
_CASE_ID_RE = re.compile(r"external-humaneval-\d{3}-[a-z0-9-]+\Z")
_FUNCTION_RE = re.compile(r"he_[a-z0-9_]+\Z")


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_nonfinite(value: str) -> Any:
    raise ValueError(f"non-finite JSON number: {value}")


def canonical_json_bytes(value: Any) -> bytes:
    """Return the packet's canonical UTF-8 JSON representation."""
    return (json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n").encode("utf-8")


def canonical_sha256(value: Any) -> str:
    """Hash canonical JSON without trusting caller-supplied digests."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def _file_identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _read_regular_file(path: Path) -> bytes:
    before = os.lstat(path)
    if not stat.S_ISREG(before.st_mode):
        raise ValueError(f"benchmark input must be a regular file: {path}")
    if before.st_nlink != 1:
        raise ValueError(f"benchmark input must be singly linked: {path}")
    identity = _file_identity(before)
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        opened = os.fstat(descriptor)
        if _file_identity(opened) != identity:
            raise ValueError(f"benchmark input changed before read: {path}")
        chunks = []
        while True:
            chunk = os.read(descriptor, 1024 * 1024)
            if not chunk:
                break
            chunks.append(chunk)
        if (_file_identity(os.fstat(descriptor)) != identity
                or _file_identity(os.lstat(path)) != identity):
            raise ValueError(f"benchmark input changed during read: {path}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _decode_json(payload: bytes, label: str) -> Any:
    try:
        return json.loads(
            payload.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_nonfinite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{label} is not valid UTF-8 JSON: {exc}") from exc


def read_json_file(path: str | os.PathLike[str]) -> Any:
    """Read one immutable, duplicate-key-safe JSON file."""
    source = Path(path)
    return _decode_json(_read_regular_file(source), str(source))


def snapshot_repo_file(
    path: str | os.PathLike[str],
    repo_root: str | os.PathLike[str],
) -> dict[str, Any]:
    """Bind one direct repository-relative file by bytes and SHA-256."""
    source = Path(path)
    root = Path(repo_root).resolve(strict=True)
    resolved = source.resolve(strict=True)
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"benchmark input is outside the repository: {source}") from exc
    if source.is_symlink() or resolved != source.absolute():
        raise ValueError(f"benchmark input must not traverse a symlink: {source}")
    payload = _read_regular_file(source)
    return {
        "path": relative.as_posix(),
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _snapshot_external_file(path: Path) -> tuple[bytes, dict[str, Any]]:
    payload = _read_regular_file(path)
    return payload, {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_length": len(payload),
    }


def _records_from_bytes(payload: bytes, label: str) -> list[Mapping[str, Any]]:
    stripped = payload.lstrip()
    if not stripped:
        raise ValueError(f"{label} is empty")
    records: Any
    if stripped.startswith(b"["):
        records = _decode_json(payload, label)
    else:
        records = []
        for line_number, raw in enumerate(payload.splitlines(), start=1):
            if not raw.strip():
                continue
            value = _decode_json(raw, f"{label}:{line_number}")
            records.append(value)
    if not isinstance(records, list) or not records:
        raise ValueError(f"{label} must contain at least one record")
    validated = []
    for index, value in enumerate(records):
        if not isinstance(value, dict):
            raise ValueError(f"{label} record {index} must be an object")
        validated.append(value)
    return validated


def read_training_corpus(
    path: str | os.PathLike[str],
) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    """Read and byte-bind one JSON or JSONL training corpus."""
    source = Path(path)
    payload, descriptor = _snapshot_external_file(source)
    records = _records_from_bytes(payload, str(source))
    descriptor["row_count"] = len(records)
    return records, descriptor


def _safe_value(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("unsupported non-finite literal in upstream test")
        if value is None or isinstance(value, (bool, int, float, str)):
            return value
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_safe_value(item) for item in node.elts]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = _safe_value(node.operand)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("unsupported unary value in upstream test")
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult)
    ):
        left = _safe_value(node.left)
        right = _safe_value(node.right)
        if (isinstance(left, bool) or isinstance(right, bool)
                or not isinstance(left, (int, float))
                or not isinstance(right, (int, float))):
            raise ValueError("unsupported arithmetic value in upstream test")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        return left * right
    raise ValueError(
        "unsupported upstream test value: " + ast.dump(node, include_attributes=False))


def _candidate_call(node: ast.AST) -> ast.Call | None:
    if (isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "candidate"):
        if node.keywords:
            raise ValueError("unsupported candidate keyword argument")
        return node
    return None


def _contains_candidate(node: ast.AST) -> bool:
    return any(_candidate_call(child) is not None for child in ast.walk(node))


def extract_upstream_vectors(test_source: str) -> list[dict[str, Any]]:
    """Extract literal `check(candidate)` vectors through a closed AST grammar."""
    if not isinstance(test_source, str) or not test_source.strip():
        raise ValueError("upstream test source must be a nonempty string")
    try:
        tree = ast.parse(test_source)
    except SyntaxError as exc:
        raise ValueError(f"upstream test source is invalid Python: {exc}") from exc
    checks = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "check"
    ]
    if len(checks) != 1 or not isinstance(checks[0], ast.FunctionDef):
        raise ValueError("upstream source must define exactly one check function")
    check = checks[0]
    vectors = []
    for statement in check.body:
        if not isinstance(statement, ast.Assert):
            if _contains_candidate(statement):
                raise ValueError("unsupported candidate call outside an assertion")
            continue
        test = statement.test
        call = _candidate_call(test)
        expected: Any = True
        if call is None and isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            call = _candidate_call(test.operand)
            expected = False
        if call is None and isinstance(test, ast.Compare):
            if (len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                    and len(test.comparators) == 1):
                call = _candidate_call(test.left)
                if call is not None:
                    expected = _safe_value(test.comparators[0])
        if call is None:
            if _contains_candidate(test):
                raise ValueError("unsupported candidate assertion shape")
            continue
        if sum(1 for node in ast.walk(test) if _candidate_call(node) is not None) != 1:
            raise ValueError("unsupported or duplicate candidate call in assertion")
        vectors.append({
            "args": [_safe_value(argument) for argument in call.args],
            "expected": expected,
        })
    if not vectors:
        raise ValueError("upstream check contains no supported candidate assertions")
    return vectors


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value


def _int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def _c_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=True)


def _c_bool(value: bool) -> str:
    if not isinstance(value, bool):
        raise ValueError("translated Boolean result must be a Boolean")
    return "true" if value else "false"


def _c_scalar_args(values: Any) -> str:
    if not isinstance(values, list) or not values:
        raise ValueError("scalar adapter requires one or more arguments")
    return ", ".join(str(_int(value, "scalar argument")) for value in values)


def _render_assertion(
    adapter: str,
    function: str,
    vector: Mapping[str, Any],
    index: int,
) -> list[str]:
    args = vector.get("args")
    expected = vector.get("expected")
    if not isinstance(args, list):
        raise ValueError("upstream vector args must be a list")
    if adapter in {"scalar_bool", "scalar_int"}:
        rendered_args = _c_scalar_args(args)
        if adapter == "scalar_bool":
            rendered_expected = _c_bool(expected)
        else:
            rendered_expected = str(_int(expected, "scalar expected value"))
        return [f"    assert({function}({rendered_args}) == {rendered_expected});"]
    if adapter in {"int_list_bool", "int_list_pair_i64"}:
        if len(args) != 1 or not isinstance(args[0], list):
            raise ValueError(f"{adapter} requires one integer-list argument")
        values = [_int(value, "list element") for value in args[0]]
        name = f"values_{index}"
        declaration = (
            f"const int {name}[] = {{{', '.join(str(value) for value in values)}}};"
            if values else ""
        )
        pointer = name if values else "NULL"
        count = f"sizeof({name}) / sizeof({name}[0])" if values else "0U"
        if adapter == "int_list_bool":
            assertion = f"assert({function}({pointer}, {count}) == {_c_bool(expected)});"
            body = [declaration, assertion] if declaration else [assertion]
        else:
            if (not isinstance(expected, list) or len(expected) != 2):
                raise ValueError("pair adapter requires a two-integer expected result")
            first = _int(expected[0], "pair sum")
            second = _int(expected[1], "pair product")
            body = []
            if declaration:
                body.append(declaration)
            body.extend([
                "long long sum_value = 0;",
                "long long product_value = 0;",
                f"{function}({pointer}, {count}, &sum_value, &product_value);",
                f"assert(sum_value == {first}LL);",
                f"assert(product_value == {second}LL);",
            ])
        return ["    {"] + [f"        {line}" for line in body] + ["    }"]
    if adapter == "two_strings_size":
        if len(args) != 2 or not all(isinstance(value, str) for value in args):
            raise ValueError("two_strings_size requires two string arguments")
        result = _int(expected, "string count")
        return [
            f"    assert({function}({_c_string(args[0])}, {_c_string(args[1])}) "
            f"== {result}U);"
        ]
    if adapter in {"string_bool", "string_int"}:
        if len(args) != 1 or not isinstance(args[0], str):
            raise ValueError(f"{adapter} requires one string argument")
        rendered = (
            _c_bool(expected)
            if adapter == "string_bool"
            else str(_int(expected, "string expected value"))
        )
        return [f"    assert({function}({_c_string(args[0])}) == {rendered});"]
    if adapter == "interval_yes_no_bool":
        if (len(args) != 2 or not all(isinstance(value, list) for value in args)
                or not all(len(value) == 2 for value in args)):
            raise ValueError("interval adapter requires two endpoint pairs")
        endpoints = [
            _int(endpoint, "interval endpoint")
            for interval in args for endpoint in interval
        ]
        if expected not in {"YES", "NO"}:
            raise ValueError("interval result must be YES or NO")
        rendered = "true" if expected == "YES" else "false"
        return [
            f"    assert({function}({', '.join(str(value) for value in endpoints)}) "
            f"== {rendered});"
        ]
    raise ValueError(f"unsupported adapter: {adapter}")


def render_testbench(
    translation: Mapping[str, Any],
    vectors: Sequence[Mapping[str, Any]],
) -> str:
    """Render one deterministic C11 testbench from exact upstream vectors."""
    adapter = _text(translation.get("adapter"), "translation.adapter")
    if adapter not in _ADAPTERS:
        raise ValueError(f"unsupported adapter: {adapter}")
    function = _text(translation.get("function"), "translation.function")
    prototype = _text(translation.get("prototype"), "translation.prototype")
    lines = [
        "#include <assert.h>",
        "#include <stdbool.h>",
        "#include <stddef.h>",
        prototype,
        "int main(void) {",
    ]
    for index, vector in enumerate(vectors):
        digest = canonical_sha256(vector)
        lines.append(f"    /* upstream-vector {index:03d} {digest} */")
        lines.extend(_render_assertion(adapter, function, vector, index))
    lines.extend(["    return 0;", "}", ""])
    return "\n".join(lines)


def _validate_upstream(value: Any, label: str) -> None:
    if value != EXPECTED_UPSTREAM:
        raise ValueError(f"{label} does not match the pinned HumanEval upstream")


def materialize_cases(
    source_payload: Any,
    translations_payload: Any,
) -> list[dict[str, Any]]:
    """Join and replay all pinned source rows and strict-C translations."""
    if not isinstance(source_payload, dict):
        raise ValueError("source projection must be an object")
    if set(source_payload) != {"schema_version", "kind", "upstream", "rows"}:
        raise ValueError("source projection schema is malformed")
    if source_payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("source projection schema version is unsupported")
    if source_payload.get("kind") != SOURCE_KIND:
        raise ValueError("source projection kind is invalid")
    _validate_upstream(source_payload.get("upstream"), "source projection")
    rows = source_payload.get("rows")
    if not isinstance(rows, list):
        raise ValueError("source projection rows must be a list")

    if not isinstance(translations_payload, dict):
        raise ValueError("translations must be an object")
    expected_translation_keys = {
        "schema_version", "kind", "benchmark_id", "translation_policy",
        "upstream", "cases",
    }
    if set(translations_payload) != expected_translation_keys:
        raise ValueError("translations schema is malformed")
    if translations_payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("translations schema version is unsupported")
    if translations_payload.get("kind") != TRANSLATIONS_KIND:
        raise ValueError("translations kind is invalid")
    if translations_payload.get("benchmark_id") != BENCHMARK_ID:
        raise ValueError("translations benchmark identity is invalid")
    if translations_payload.get("translation_policy") != TRANSLATION_POLICY:
        raise ValueError("translations policy is invalid")
    _validate_upstream(translations_payload.get("upstream"), "translations")
    translations = translations_payload.get("cases")
    if not isinstance(translations, list) or len(translations) != 16:
        raise ValueError("external benchmark requires exactly 16 translations")
    if len(rows) != 16:
        raise ValueError("external source task join requires exactly 16 rows")

    source_by_id: dict[str, Mapping[str, Any]] = {}
    source_order = []
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or set(row) != _SOURCE_KEYS:
            raise ValueError(f"source row {index} schema is malformed")
        task_id = _text(row.get("task_id"), f"source row {index}.task_id")
        if task_id in source_by_id:
            raise ValueError(f"duplicate source task: {task_id}")
        for field in _SOURCE_KEYS - {"task_id"}:
            _text(row.get(field), f"source row {task_id}.{field}")
        source_by_id[task_id] = row
        source_order.append(task_id)
    if tuple(source_order) != EXPECTED_TASK_IDS:
        raise ValueError("source task join does not match the pinned task order")

    cases = []
    case_ids: set[str] = set()
    functions: set[str] = set()
    families: Counter[str] = Counter()
    translation_order = []
    for index, translation in enumerate(translations):
        if not isinstance(translation, dict) or set(translation) != _TRANSLATION_KEYS:
            raise ValueError(f"translation {index} schema is malformed")
        case_id = _text(translation.get("case_id"), f"translation {index}.case_id")
        if _CASE_ID_RE.fullmatch(case_id) is None:
            raise ValueError(f"translation {index} case identity is malformed")
        if case_id in case_ids:
            raise ValueError(f"duplicate case identity: {case_id}")
        case_ids.add(case_id)
        task_id = _text(
            translation.get("upstream_task_id"),
            f"translation {case_id}.upstream_task_id",
        )
        translation_order.append(task_id)
        source = source_by_id.get(task_id)
        if source is None:
            raise ValueError(f"translation task join is missing source {task_id}")
        family = _text(translation.get("family"), f"translation {case_id}.family")
        families[family] += 1
        adapter = _text(translation.get("adapter"), f"translation {case_id}.adapter")
        if adapter not in _ADAPTERS:
            raise ValueError(f"unsupported adapter: {adapter}")
        function = _text(
            translation.get("function"), f"translation {case_id}.function")
        if _FUNCTION_RE.fullmatch(function) is None:
            raise ValueError(f"translation {case_id} function is malformed")
        if function in functions:
            raise ValueError(f"duplicate translated function: {function}")
        functions.add(function)
        prototype = _text(
            translation.get("prototype"), f"translation {case_id}.prototype")
        if len(re.findall(rf"\b{re.escape(function)}\s*\(", prototype)) != 1:
            raise ValueError(f"translation {case_id} prototype/function mismatch")
        instruction = _text(
            translation.get("instruction"), f"translation {case_id}.instruction")
        reference = _text(
            translation.get("reference_code"),
            f"translation {case_id}.reference_code",
        )
        known_bad = _text(
            translation.get("known_bad_code"),
            f"translation {case_id}.known_bad_code",
        )
        vectors = extract_upstream_vectors(str(source["test"]))
        testbench = render_testbench(translation, vectors)
        cases.append({
            "case_id": case_id,
            "upstream_task_id": task_id,
            "family": family,
            "adapter": adapter,
            "function": function,
            "source_row": dict(source),
            "source_vectors": vectors,
            "known_bad_code": known_bad,
            "quadruplet": {
                "instruction": instruction,
                "reasoning": REFERENCE_REASONING,
                "code": reference,
                "testbench": testbench,
            },
        })
    if tuple(translation_order) != EXPECTED_TASK_IDS:
        raise ValueError("translation task join does not match the pinned task order")
    if len(families) != 8 or set(families.values()) != {2}:
        raise ValueError("external benchmark requires eight balanced families")
    return cases


def _nested_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        result = []
        for key, item in value.items():
            result.extend(_nested_strings(key))
            result.extend(_nested_strings(item))
        return result
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(_nested_strings(item))
        return result
    return []


def _normalize_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def scan_training_records(
    cases: Sequence[Mapping[str, Any]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Reject exact translated/source markers in one bound training corpus."""
    strings = []
    for index, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"training record {index} must be an object")
        strings.extend(_nested_strings(record))
    normalized = [_normalize_text(value) for value in strings]
    raw_joined = "\n".join(strings)
    normalized_joined = "\n".join(normalized)
    for case in cases:
        case_id = str(case["case_id"])
        quad = case.get("quadruplet")
        if not isinstance(quad, Mapping):
            raise ValueError(f"external case {case_id} lacks a quadruplet")
        probes = (
            ("instruction", _normalize_text(str(quad["instruction"])), normalized_joined),
            ("upstream task id", str(case["upstream_task_id"]).casefold(), normalized_joined),
            ("translated function symbol", str(case["function"]).casefold(), normalized_joined),
            ("reference code", str(quad["code"]).strip(), raw_joined),
        )
        for kind, needle, haystack in probes:
            if needle and needle in haystack:
                raise ValueError(
                    f"training contamination: {case_id} {kind} appears in bound corpus")
    return {
        "row_count": len(records),
        "scanned_string_count": len(strings),
        "instruction_hits": 0,
        "upstream_task_id_hits": 0,
        "translated_function_hits": 0,
        "reference_code_hits": 0,
    }


def _validate_snapshot(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _SNAPSHOT_KEYS:
        raise ValueError(f"{label} snapshot is malformed")
    path = _text(value.get("path"), f"{label}.path")
    if Path(path).is_absolute() or ".." in Path(path).parts:
        raise ValueError(f"{label} snapshot path must be repository-relative")
    byte_length = _int(value.get("byte_length"), f"{label}.byte_length")
    digest = _text(value.get("sha256"), f"{label}.sha256")
    if byte_length <= 0 or re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError(f"{label} snapshot is malformed")
    return dict(value)


def _validate_training_descriptor(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != _TRAINING_KEYS:
        raise ValueError(f"{label} descriptor is malformed")
    digest = _text(value.get("sha256"), f"{label}.sha256")
    byte_length = _int(value.get("byte_length"), f"{label}.byte_length")
    row_count = _int(value.get("row_count"), f"{label}.row_count")
    if (re.fullmatch(r"[0-9a-f]{64}", digest) is None
            or byte_length <= 0 or row_count <= 0):
        raise ValueError(f"{label} descriptor is malformed")
    return dict(value)


def build_certificate(
    source_payload: Any,
    translations_payload: Any,
    *,
    verifier: Any,
    training_corpora: Sequence[tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]],
    source_snapshot: Mapping[str, Any],
    translations_snapshot: Mapping[str, Any],
    license_snapshot: Mapping[str, Any],
    admission_fn: Callable[..., Mapping[str, Any]],
    verification_fn: Callable[..., Mapping[str, Any]],
    progress_fn: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Build complete reference and known-bad evidence; uncertainty aborts."""
    cases = materialize_cases(source_payload, translations_payload)
    source_descriptor = _validate_snapshot(source_snapshot, "source")
    translations_descriptor = _validate_snapshot(
        translations_snapshot, "translations")
    license_descriptor = _validate_snapshot(license_snapshot, "license")
    if license_descriptor["sha256"] != EXPECTED_UPSTREAM["license_sha256"]:
        raise ValueError("license snapshot digest does not match pinned HumanEval MIT license")
    if not training_corpora:
        raise ValueError("external benchmark requires at least one training corpus")
    training_descriptors = []
    contamination = []
    seen_training: set[str] = set()
    for index, (records, descriptor) in enumerate(training_corpora):
        validated = _validate_training_descriptor(
            descriptor, f"training corpus {index}")
        if validated["row_count"] != len(records):
            raise ValueError(f"training corpus {index} row count mismatch")
        if validated["sha256"] in seen_training:
            raise ValueError("training corpus digests must be unique")
        seen_training.add(validated["sha256"])
        training_descriptors.append(validated)
        contamination.append(scan_training_records(cases, records))

    entries = []
    for index, case in enumerate(cases):
        quad = case["quadruplet"]
        admission = dict(admission_fn(
            verifier, quad, require_citation=False))
        verification = admission.get("verification")
        if (admission.get("admitted") is not True
                or not isinstance(verification, Mapping)
                or verification.get("success") is not True):
            raise ValueError(
                f"external case {case['case_id']} failed reference admission")
        negative = dict(verification_fn(
            verifier, case["known_bad_code"], quad["testbench"]))
        if negative.get("success") is True:
            raise ValueError(
                f"external case {case['case_id']} known-bad control survived")
        if negative.get("failure_kind") != "testbench_rejection":
            raise ValueError(
                f"external case {case['case_id']} known-bad control lacks a "
                "semantic testbench rejection")
        source_vectors = case["source_vectors"]
        source_row = case["source_row"]
        entries.append({
            "case_id": case["case_id"],
            "upstream_task_id": case["upstream_task_id"],
            "family": case["family"],
            "function": case["function"],
            "source_row_sha256": canonical_sha256(source_row),
            "source_test_sha256": hashlib.sha256(
                str(source_row["test"]).encode("utf-8")).hexdigest(),
            "source_vectors_sha256": canonical_sha256(source_vectors),
            "source_vector_count": len(source_vectors),
            "quadruplet": dict(quad),
            "quadruplet_sha256": canonical_sha256(quad),
            "testbench_sha256": hashlib.sha256(
                str(quad["testbench"]).encode("utf-8")).hexdigest(),
            "known_bad_code_sha256": hashlib.sha256(
                str(case["known_bad_code"]).encode("utf-8")).hexdigest(),
            "reference_admission": {
                "admitted": True,
                "contract": "admit_c_quad_current",
                "evidence": admission,
                "evidence_sha256": canonical_sha256(admission),
            },
            "negative_control": {
                "success": False,
                "failure_kind": "testbench_rejection",
                "contract": "compiling_known_bad_semantic_rejection",
                "evidence": negative,
                "evidence_sha256": canonical_sha256(negative),
            },
        })
        if progress_fn is not None:
            progress_fn(index + 1, len(cases))
    family_counts = Counter(str(case["family"]) for case in cases)
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": CERTIFICATE_KIND,
        "benchmark_id": BENCHMARK_ID,
        "translation_policy": TRANSLATION_POLICY,
        "diagnostic_only": True,
        "promotion_authority": False,
        "model_visible_fields": ["instruction"],
        "upstream": dict(EXPECTED_UPSTREAM),
        "source": source_descriptor,
        "translations": translations_descriptor,
        "license": license_descriptor,
        "case_count": len(cases),
        "family_counts": dict(sorted(family_counts.items())),
        "training_corpora": training_descriptors,
        "training_contamination_scans": contamination,
        "verifier": {
            "container_mode": True,
            "admission_contract": "admit_c_quad_current",
            "negative_control_contract": "compiling_semantic_rejection",
        },
        "entries": entries,
    }


def _validate_certificate(
    certificate: Any,
    source_payload: Any,
    translations_payload: Any,
    training_corpora: Sequence[tuple[Sequence[Mapping[str, Any]], Mapping[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not isinstance(certificate, dict):
        raise ValueError("external certificate must be an object")
    expected_keys = {
        "schema_version", "kind", "benchmark_id", "translation_policy",
        "diagnostic_only", "promotion_authority", "model_visible_fields",
        "upstream", "source", "translations", "license", "case_count",
        "family_counts", "training_corpora", "training_contamination_scans",
        "verifier", "entries",
    }
    if set(certificate) != expected_keys:
        raise ValueError("external certificate schema is malformed")
    if certificate.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("external certificate schema version is unsupported")
    if certificate.get("kind") != CERTIFICATE_KIND:
        raise ValueError("external certificate kind is invalid")
    if certificate.get("benchmark_id") != BENCHMARK_ID:
        raise ValueError("external certificate benchmark identity is invalid")
    if certificate.get("translation_policy") != TRANSLATION_POLICY:
        raise ValueError("external certificate translation policy is invalid")
    if (certificate.get("diagnostic_only") is not True
            or certificate.get("promotion_authority") is not False):
        raise ValueError("external certificate cannot grant benchmark authority")
    if certificate.get("model_visible_fields") != ["instruction"]:
        raise ValueError("external certificate exposes hidden evaluator fields")
    _validate_upstream(certificate.get("upstream"), "external certificate")
    if certificate.get("verifier") != {
        "container_mode": True,
        "admission_contract": "admit_c_quad_current",
        "negative_control_contract": "compiling_semantic_rejection",
    }:
        raise ValueError("external certificate verifier contract is invalid")

    cases = materialize_cases(source_payload, translations_payload)
    if certificate.get("case_count") != len(cases):
        raise ValueError("external certificate case count mismatch")
    expected_families = dict(sorted(Counter(
        str(case["family"]) for case in cases).items()))
    if certificate.get("family_counts") != expected_families:
        raise ValueError("external certificate family counts mismatch")
    bound_training = certificate.get("training_corpora")
    if not isinstance(bound_training, list) or len(bound_training) != len(training_corpora):
        raise ValueError("external certificate training corpus count mismatch")
    replay_scans = []
    for index, ((records, descriptor), bound) in enumerate(zip(
        training_corpora, bound_training
    )):
        actual = _validate_training_descriptor(
            descriptor, f"supplied training corpus {index}")
        expected = _validate_training_descriptor(
            bound, f"bound training corpus {index}")
        if actual != expected:
            raise ValueError(f"supplied training corpus {index} binding mismatch")
        replay_scans.append(scan_training_records(cases, records))
    if certificate.get("training_contamination_scans") != replay_scans:
        raise ValueError("external certificate contamination scan mismatch")

    entries = certificate.get("entries")
    if not isinstance(entries, list) or len(entries) != len(cases):
        raise ValueError("external certificate entry join is incomplete")
    rows = []
    for index, (case, entry) in enumerate(zip(cases, entries)):
        if not isinstance(entry, dict):
            raise ValueError(f"external certificate entry {index} is malformed")
        quad = case["quadruplet"]
        source_row = case["source_row"]
        vectors = case["source_vectors"]
        exact = {
            "case_id": case["case_id"],
            "upstream_task_id": case["upstream_task_id"],
            "family": case["family"],
            "function": case["function"],
            "source_row_sha256": canonical_sha256(source_row),
            "source_test_sha256": hashlib.sha256(
                str(source_row["test"]).encode("utf-8")).hexdigest(),
            "source_vectors_sha256": canonical_sha256(vectors),
            "source_vector_count": len(vectors),
            "quadruplet": quad,
            "quadruplet_sha256": canonical_sha256(quad),
            "testbench_sha256": hashlib.sha256(
                str(quad["testbench"]).encode("utf-8")).hexdigest(),
            "known_bad_code_sha256": hashlib.sha256(
                str(case["known_bad_code"]).encode("utf-8")).hexdigest(),
        }
        for key, value in exact.items():
            if entry.get(key) != value:
                raise ValueError(
                    f"external certificate entry {index} {key} mismatch")
        reference = entry.get("reference_admission")
        if (not isinstance(reference, dict)
                or reference.get("admitted") is not True
                or reference.get("contract") != "admit_c_quad_current"):
            raise ValueError(f"external certificate entry {index} lacks reference admission")
        reference_evidence = reference.get("evidence")
        if (not isinstance(reference_evidence, dict)
                or reference_evidence.get("admitted") is not True
                or not isinstance(reference_evidence.get("verification"), dict)
                or reference_evidence["verification"].get("success") is not True
                or reference.get("evidence_sha256") != canonical_sha256(
                    reference_evidence)):
            raise ValueError(f"external certificate entry {index} reference evidence is invalid")
        negative = entry.get("negative_control")
        if (not isinstance(negative, dict)
                or negative.get("success") is not False
                or negative.get("failure_kind") != "testbench_rejection"
                or negative.get("contract")
                != "compiling_known_bad_semantic_rejection"):
            raise ValueError(f"external certificate entry {index} lacks negative evidence")
        negative_evidence = negative.get("evidence")
        if (not isinstance(negative_evidence, dict)
                or negative_evidence.get("success") is not False
                or negative_evidence.get("failure_kind") != "testbench_rejection"
                or negative.get("evidence_sha256") != canonical_sha256(
                    negative_evidence)):
            raise ValueError(f"external certificate entry {index} negative evidence is invalid")
        rows.append({
            "case_id": case["case_id"],
            "family": case["family"],
            "upstream_task_id": case["upstream_task_id"],
            "quadruplet": dict(quad),
        })
    return rows, {
        "schema_version": SCHEMA_VERSION,
        "kind": CERTIFICATE_KIND,
        "benchmark_id": BENCHMARK_ID,
        "diagnostic_only": True,
        "promotion_authority": False,
        "complete_packet": True,
        "case_count": len(rows),
        "family_counts": expected_families,
        "upstream": dict(EXPECTED_UPSTREAM),
        "training_corpora": [dict(value) for value in bound_training],
        "sandbox_required": True,
        "model_visible_fields": ["instruction"],
    }


def _assert_snapshot_matches(
    bound: Any,
    actual: Mapping[str, Any],
    label: str,
) -> None:
    expected = _validate_snapshot(bound, label)
    if expected != actual:
        raise ValueError(f"{label} snapshot digest or byte length mismatch")


def load_external_strict_c_benchmark(
    certificate_path: str | os.PathLike[str],
    training_corpus_paths: Sequence[str | os.PathLike[str]],
    *,
    repo_root: str | os.PathLike[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load and independently replay one complete external packet."""
    root = (
        Path(repo_root).resolve(strict=True)
        if repo_root is not None
        else Path(__file__).resolve().parent.parent
    )
    certificate_file = Path(certificate_path)
    certificate_snapshot = snapshot_repo_file(certificate_file, root)
    certificate = read_json_file(certificate_file)
    if not isinstance(certificate, dict):
        raise ValueError("external certificate must be an object")
    source_bound = _validate_snapshot(certificate.get("source"), "source")
    translations_bound = _validate_snapshot(
        certificate.get("translations"), "translations")
    license_bound = _validate_snapshot(certificate.get("license"), "license")
    source_path = root / source_bound["path"]
    translations_path = root / translations_bound["path"]
    license_path = root / license_bound["path"]
    source_actual = snapshot_repo_file(source_path, root)
    translations_actual = snapshot_repo_file(translations_path, root)
    license_actual = snapshot_repo_file(license_path, root)
    _assert_snapshot_matches(source_bound, source_actual, "source")
    _assert_snapshot_matches(
        translations_bound, translations_actual, "translations")
    _assert_snapshot_matches(license_bound, license_actual, "license")
    if license_actual["sha256"] != EXPECTED_UPSTREAM["license_sha256"]:
        raise ValueError("license snapshot digest does not match pinned HumanEval MIT license")
    source_payload = read_json_file(source_path)
    translations_payload = read_json_file(translations_path)
    training = [read_training_corpus(path) for path in training_corpus_paths]
    rows, evidence = _validate_certificate(
        certificate, source_payload, translations_payload, training)
    evidence.update({
        "certificate_path": certificate_snapshot["path"],
        "certificate_sha256": certificate_snapshot["sha256"],
        "source": source_actual,
        "translations": translations_actual,
        "license": license_actual,
    })
    return rows, evidence


def publish_json_exclusive(
    output_path: str | os.PathLike[str],
    payload: Mapping[str, Any],
) -> Path:
    """Durably publish canonical JSON without replacing any path."""
    output = Path(output_path).absolute()
    output.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(output):
        raise FileExistsError(f"refusing to overwrite external certificate: {output}")
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".external-strict-c-", suffix=".tmp", dir=output.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(canonical_json_bytes(payload))
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.link(temporary, output)
        except FileExistsError as exc:
            raise FileExistsError(
                f"refusing to overwrite external certificate: {output}") from exc
        directory_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)
    return output
