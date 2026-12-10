"""Certificate-bound paired data for the reasoning-exit/interface experiment.

This module does not select experiment outcomes or grant model authority.  It
turns one strict semantic-source document into canonical and diverse-interface
training rows only after both renderings pass the current Strict-C admission
gate, the protected holdout guard, exact token accounting, and replayable
legacy/external exclusion checks.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import copy
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import tempfile
from typing import Any
import unicodedata

try:
    from . import reasoning_exit_interface_ab as experiment
except ImportError:  # pragma: no cover - direct script import
    import reasoning_exit_interface_ab as experiment


SEMANTIC_SOURCE_KIND = "reasoning_exit_interface_semantic_source"
SEMANTIC_SOURCE_PROFILE = "strict-c-semantic-pairs-v1"
PAIR_CERTIFICATE_KIND = "reasoning_exit_interface_paired_data_certificate"
SOURCE_CLOSURE_PROFILE = "python-import-closure-v1"
PROTOTYPE_PROFILES = (
    "scalar",
    "boolean",
    "size",
    "pointer_plus_count",
    "nul_string",
    "output_pointer",
)
SOURCE_ENTRY_PATHS = (
    "gem_pipeline/reasoning_exit_interface_data.py",
    "gem_pipeline/reasoning_exit_interface_source.py",
    "gem_pipeline/reasoning_exit_interface_ab.py",
    "gem_pipeline/reasoning_envelope.py",
    "gem_pipeline/tokenizer.py",
    "scripts/audits/pilot_reasoning_exit_interface_data.py",
    "scripts/materialize_reasoning_exit_interface_treatment.py",
    "scripts/python_source_closure.py",
    "scripts/strict_c_holdout_guard.py",
    "scripts/external_strict_c_benchmark.py",
    "strict_c_pipeline/src/verification/engine.py",
)

_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_REVISION_RE = re.compile(r"[0-9a-f]{40}\Z")
_C_IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_VECTOR_MARKER_RE = re.compile(
    r"semantic-vector\s+(\d{3})\s+([0-9a-f]{64})"
)
_ANY_VECTOR_MARKER_RE = re.compile(
    r"(?:semantic|upstream)-vector\s+\d{3}\s+([0-9a-f]{64})"
)
_ASSERT_RE = re.compile(r"\bassert\s*\(")
_NUMBER_RE = re.compile(r"(?<![A-Za-z_])-?\d+(?![A-Za-z_])")
_FAMILY_SYMBOL_RE = re.compile(r"\bf_\d+\b")
_WHITESPACE_RE = re.compile(r"\s+")
_FUNCTION_DEFINITION_RE = re.compile(
    r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;{}]*\)\s*\{"
)
_MAX_SOURCE_ROWS = 100_000
_MAX_TEXT_BYTES = 16 * 1024 * 1024


def canonical_sha256(value: Any) -> str:
    """Hash one finite JSON value under the repository canonical encoding."""
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError("value is not finite canonical JSON") from exc
    return hashlib.sha256(payload).hexdigest()


def canonical_document_bytes(value: Any) -> bytes:
    """Return the exclusive-publisher byte form for one JSON document."""
    try:
        return (
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
            + "\n"
        ).encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise ValueError("document is not finite canonical JSON") from exc


def canonical_jsonl_bytes(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """Serialize rows deterministically without accepting empty corpora."""
    if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)) or not rows:
        raise ValueError("paired JSONL requires at least one row")
    return b"".join(canonical_document_bytes(dict(row)) for row in rows)


def _mapping(value: Any, *, label: str, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    if set(value) != keys:
        raise ValueError(
            f"{label} keys must be exactly {sorted(keys)}; got {sorted(value)}"
        )
    return value


def _text(value: Any, *, label: str, maximum: int = _MAX_TEXT_BYTES) -> str:
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ValueError(f"{label} must be nonempty text")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise ValueError(f"{label} must be valid UTF-8") from exc
    if size > maximum:
        raise ValueError(f"{label} exceeds {maximum} UTF-8 bytes")
    return value


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return value


def _sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or _SHA256_RE.fullmatch(value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256")
    return value


def _canonical_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def _word_present(symbol: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])", text) is not None


def _target_symbol(code: str) -> str | None:
    for match in _FUNCTION_DEFINITION_RE.finditer(code):
        symbol = match.group(1)
        if symbol != "main":
            return symbol
    return None


def normalized_code_skeleton(code: str, *, function_symbol: str | None = None) -> str:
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


def _load_repo_module(path: Path, name: str) -> Any:
    existing = sys.modules.get(name)
    if existing is not None:
        return existing
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load repository module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def paired_source_closure(repo_root: str | os.PathLike[str]) -> dict[str, Any]:
    """Recompute the exact local-Python closure used by this materializer."""
    root = Path(repo_root).resolve()
    closure_module = _load_repo_module(
        root / "scripts/python_source_closure.py",
        "_cmodels_reasoning_exit_python_source_closure",
    )
    paths = closure_module.resolve_python_source_closure(root, SOURCE_ENTRY_PATHS)
    files = {
        str(Path(path).relative_to(root)): hashlib.sha256(Path(path).read_bytes()).hexdigest()
        for path in paths
    }
    if not files:
        raise ValueError("paired-data source closure is empty")
    return {
        "profile": SOURCE_CLOSURE_PROFILE,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
    }


def _validate_rendering(
    value: Any,
    *,
    label: str,
    hidden_vectors: list[dict[str, Any]],
    rendering_name: str,
) -> dict[str, Any]:
    rendering = _mapping(
        value,
        label=label,
        keys={
            "function_symbol",
            "prototype",
            "instruction",
            "reasoning",
            "code",
            "testbench",
        },
    )
    symbol = _text(rendering["function_symbol"], label=f"{label}.function_symbol", maximum=256)
    if _C_IDENTIFIER_RE.fullmatch(symbol) is None:
        raise ValueError(f"{label}.function_symbol must be a C identifier")
    prototype = _text(rendering["prototype"], label=f"{label}.prototype", maximum=4096)
    instruction = _text(rendering["instruction"], label=f"{label}.instruction")
    reasoning = _text(rendering["reasoning"], label=f"{label}.reasoning")
    code = _text(rendering["code"], label=f"{label}.code")
    testbench = _text(rendering["testbench"], label=f"{label}.testbench")
    if "<think>" in reasoning or "</think>" in reasoning:
        raise ValueError(f"{label}.reasoning must be a body without envelope tags")
    for field_name, text in (
        ("prototype", prototype),
        ("instruction", instruction),
        ("code", code),
        ("testbench", testbench),
    ):
        if not _word_present(symbol, text):
            raise ValueError(f"{label}.{field_name} does not bind function_symbol")
    if _canonical_text(prototype.rstrip(";")) not in _canonical_text(instruction):
        raise ValueError(f"{label}.instruction does not contain the declared prototype")
    normalized_prototype = _canonical_text(prototype.rstrip(";"))
    if normalized_prototype not in _canonical_text(code):
        raise ValueError(f"{label}.code does not implement the declared prototype")
    if normalized_prototype not in _canonical_text(testbench):
        raise ValueError(f"{label}.testbench does not declare the bound prototype")
    expected_markers = [
        (index, canonical_sha256(vector))
        for index, vector in enumerate(hidden_vectors)
    ]
    marker_matches = list(_VECTOR_MARKER_RE.finditer(testbench))
    observed_markers = [
        (int(match.group(1)), match.group(2)) for match in marker_matches
    ]
    if observed_markers != expected_markers:
        raise ValueError(
            f"{label}.testbench semantic-vector markers are incomplete or reordered"
        )
    if len(_ANY_VECTOR_MARKER_RE.findall(testbench)) != len(expected_markers):
        raise ValueError(f"{label}.testbench contains unbound vector markers")
    assertion_field = (
        "canonical_assertion"
        if rendering_name == "canonical"
        else "diverse_interface_assertion"
    )
    expected_assertions = 0
    for index, (vector, marker) in enumerate(zip(hidden_vectors, marker_matches)):
        assertion = str(vector[assertion_field])
        if testbench.count(assertion) != 1:
            raise ValueError(
                f"{label}.testbench does not bind vector {index} assertion exactly once"
            )
        assertion_offset = testbench.find(assertion)
        next_marker_offset = (
            marker_matches[index + 1].start()
            if index + 1 < len(marker_matches)
            else len(testbench)
        )
        if not marker.end() <= assertion_offset < next_marker_offset:
            raise ValueError(
                f"{label}.testbench vector {index} assertion is not paired with its marker"
            )
        if (
            _ASSERT_RE.search(assertion) is None
            or not _word_present(symbol, assertion)
            or str(vector["expected_c_literal"]) not in assertion
        ):
            raise ValueError(
                f"{label}.testbench vector {index} assertion is not load-bearing"
            )
        expected_assertions += len(_ASSERT_RE.findall(assertion))
    if len(_ASSERT_RE.findall(testbench)) != expected_assertions:
        raise ValueError(f"{label}.testbench contains unbound assertions")
    return rendering


def _prototype_parameters(prototype: str, *, label: str) -> list[str]:
    open_paren = prototype.find("(")
    close_paren = prototype.rfind(")")
    if open_paren < 1 or close_paren <= open_paren:
        raise ValueError(f"{label} is not a simple C prototype")
    raw = prototype[open_paren + 1:close_paren].strip()
    if not raw or raw == "void":
        return []
    parameters = [parameter.strip() for parameter in raw.split(",")]
    if any(not parameter for parameter in parameters):
        raise ValueError(f"{label} has malformed parameters")
    return parameters


def _validate_prototype_profile(
    profile: str,
    *,
    canonical: Mapping[str, Any],
    diverse: Mapping[str, Any],
    label: str,
) -> None:
    canonical_prototype = str(canonical["prototype"])
    canonical_parameters = _prototype_parameters(
        canonical_prototype, label=f"{label}.canonical.prototype"
    )
    if (
        len(canonical_parameters) != 1
        or "*" in canonical_prototype
        or re.search(r"\b(?:bool|size_t|void)\b", canonical_prototype)
    ):
        raise ValueError(
            f"{label}.canonical prototype must be one ordinary scalar input"
        )

    prototype = str(diverse["prototype"])
    parameters = _prototype_parameters(
        prototype, label=f"{label}.diverse_interface.prototype"
    )
    if profile == "scalar":
        valid = (
            len(parameters) == 1
            and "*" not in prototype
            and re.search(r"\b(?:bool|size_t|void)\b", prototype) is None
        )
    elif profile == "boolean":
        valid = (
            len(parameters) == 1
            and "*" not in prototype
            and re.search(r"\bbool\b", prototype) is not None
        )
    elif profile == "size":
        valid = (
            len(parameters) == 1
            and "*" not in prototype
            and re.search(r"\bsize_t\b", prototype) is not None
        )
    elif profile == "pointer_plus_count":
        valid = (
            len(parameters) >= 2
            and "*" in parameters[0]
            and any(re.search(r"\bsize_t\b", value) for value in parameters[1:])
        )
    elif profile == "nul_string":
        valid = (
            len(parameters) == 1
            and re.search(r"\b(?:const\s+)?char\s*\*", parameters[0]) is not None
        )
    else:
        valid = (
            len(parameters) >= 2
            and any(
                "*" in parameter
                and re.search(r"\b(?:out|output|result)[A-Za-z0-9_]*\b", parameter)
                for parameter in parameters[1:]
            )
        )
    if not valid:
        raise ValueError(
            f"{label}.diverse_interface prototype does not implement {profile}"
        )


def validate_semantic_source_document(document: Any) -> dict[str, Any]:
    """Validate and detach one paired semantic-source document."""
    source = copy.deepcopy(
        _mapping(
            document,
            label="semantic source",
            keys={
                "schema_version",
                "kind",
                "source_id",
                "generator_profile",
                "row_count",
                "rows",
            },
        )
    )
    if source["schema_version"] != 1:
        raise ValueError("semantic source schema_version must be exactly 1")
    if source["kind"] != SEMANTIC_SOURCE_KIND:
        raise ValueError("semantic source kind is invalid")
    source_id = _text(source["source_id"], label="semantic source source_id", maximum=256)
    if not re.fullmatch(r"[a-z0-9][a-z0-9._-]{2,255}", source_id):
        raise ValueError("semantic source source_id is not canonical")
    if source["generator_profile"] != SEMANTIC_SOURCE_PROFILE:
        raise ValueError("semantic source generator_profile is invalid")
    row_count = _positive_int(source["row_count"], label="semantic source row_count")
    if row_count > _MAX_SOURCE_ROWS:
        raise ValueError("semantic source row_count exceeds the safety bound")
    rows = source["rows"]
    if not isinstance(rows, list) or len(rows) != row_count:
        raise ValueError("semantic source rows do not match row_count")

    seen_pairs: set[str] = set()
    seen_semantics: set[str] = set()
    seen_hidden: set[str] = set()
    profile_counts: Counter[str] = Counter()
    for index, raw_row in enumerate(rows):
        label = f"semantic source rows[{index}]"
        row = _mapping(
            raw_row,
            label=label,
            keys={
                "pair_id",
                "prototype_profile",
                "semantic_ir",
                "semantic_ir_sha256",
                "hidden_vectors",
                "hidden_vectors_sha256",
                "canonical",
                "diverse_interface",
            },
        )
        pair_id = _text(row["pair_id"], label=f"{label}.pair_id", maximum=256)
        if pair_id in seen_pairs:
            raise ValueError(f"duplicate pair_id {pair_id!r}")
        seen_pairs.add(pair_id)
        profile = row["prototype_profile"]
        if profile not in PROTOTYPE_PROFILES:
            raise ValueError(f"{label}.prototype_profile is unsupported")
        profile_counts[profile] += 1
        semantic_ir = row["semantic_ir"]
        if not isinstance(semantic_ir, dict) or not semantic_ir:
            raise ValueError(f"{label}.semantic_ir must be a nonempty object")
        task_id = semantic_ir.get("task_id")
        _text(task_id, label=f"{label}.semantic_ir.task_id", maximum=256)
        if semantic_ir.get("prototype_profile") != profile:
            raise ValueError(
                f"{label}.semantic_ir.prototype_profile differs from row profile"
            )
        semantic_sha = _sha256(
            row["semantic_ir_sha256"], label=f"{label}.semantic_ir_sha256"
        )
        if semantic_sha != canonical_sha256(semantic_ir):
            raise ValueError(f"{label}.semantic_ir_sha256 is stale")
        if semantic_sha in seen_semantics:
            raise ValueError(f"{label}.semantic_ir is duplicated")
        seen_semantics.add(semantic_sha)
        raw_vectors = row["hidden_vectors"]
        if not isinstance(raw_vectors, list) or len(raw_vectors) < 2:
            raise ValueError(
                f"{label}.hidden_vectors must contain at least two objects"
            )
        vectors: list[dict[str, Any]] = []
        vector_ids: set[str] = set()
        for vector_index, raw_vector in enumerate(raw_vectors):
            vector_label = f"{label}.hidden_vectors[{vector_index}]"
            vector = _mapping(
                raw_vector,
                label=vector_label,
                keys={
                    "vector_id",
                    "semantic_input",
                    "semantic_output",
                    "expected_c_literal",
                    "canonical_assertion",
                    "diverse_interface_assertion",
                },
            )
            vector_id = _text(
                vector["vector_id"], label=f"{vector_label}.vector_id", maximum=256
            )
            if vector_id in vector_ids:
                raise ValueError(f"{label}.hidden_vectors repeat vector_id")
            vector_ids.add(vector_id)
            canonical_sha256(vector["semantic_input"])
            canonical_sha256(vector["semantic_output"])
            expected_literal = _text(
                vector["expected_c_literal"],
                label=f"{vector_label}.expected_c_literal",
                maximum=1024,
            )
            canonical_assertion = _text(
                vector["canonical_assertion"],
                label=f"{vector_label}.canonical_assertion",
                maximum=16 * 1024,
            )
            diverse_assertion = _text(
                vector["diverse_interface_assertion"],
                label=f"{vector_label}.diverse_interface_assertion",
                maximum=16 * 1024,
            )
            if canonical_assertion == diverse_assertion:
                raise ValueError(f"{vector_label} assertions must bind both renderings")
            if (
                expected_literal not in canonical_assertion
                or expected_literal not in diverse_assertion
            ):
                raise ValueError(
                    f"{vector_label} expected_c_literal is absent from an assertion"
                )
            vectors.append(vector)
        if len({
            canonical_sha256(vector["semantic_output"]) for vector in vectors
        }) < 2:
            raise ValueError(
                f"{label}.hidden_vectors must witness distinct semantic outputs"
            )
        vector_digests = [canonical_sha256(vector) for vector in vectors]
        if len(set(vector_digests)) != len(vector_digests):
            raise ValueError(f"{label}.hidden_vectors contain duplicate vectors")
        hidden_sha = _sha256(
            row["hidden_vectors_sha256"],
            label=f"{label}.hidden_vectors_sha256",
        )
        if hidden_sha != canonical_sha256(vectors):
            raise ValueError(f"{label}.hidden_vectors_sha256 is stale")
        if hidden_sha in seen_hidden:
            raise ValueError(f"{label}.hidden_vectors are duplicated")
        seen_hidden.add(hidden_sha)
        canonical = _validate_rendering(
            row["canonical"],
            label=f"{label}.canonical",
            hidden_vectors=vectors,
            rendering_name="canonical",
        )
        diverse = _validate_rendering(
            row["diverse_interface"],
            label=f"{label}.diverse_interface",
            hidden_vectors=vectors,
            rendering_name="diverse_interface",
        )
        _validate_prototype_profile(
            str(profile),
            canonical=canonical,
            diverse=diverse,
            label=label,
        )
        for field in ("function_symbol", "prototype", "instruction", "code"):
            if canonical[field] == diverse[field]:
                raise ValueError(f"{label} renderings share {field}")
    missing = sorted(set(PROTOTYPE_PROFILES) - set(profile_counts))
    if missing:
        raise ValueError(f"semantic source lacks prototype profiles: {missing}")
    canonical_sha256(source)
    return source


def _quad(row: Mapping[str, Any], rendering: str) -> dict[str, str]:
    value = row[rendering]
    return {
        "instruction": str(value["instruction"]),
        "reasoning": str(value["reasoning"]),
        "code": str(value["code"]),
        "testbench": str(value["testbench"]),
    }


def _training_row(
    source_id: str,
    semantic_row: Mapping[str, Any],
    rendering: str,
) -> dict[str, Any]:
    rendered = semantic_row[rendering]
    quad = _quad(semantic_row, rendering)
    return {
        "instruction": quad["instruction"],
        "response": f"<think>{quad['reasoning']}</think>{quad['code']}",
        "pair_id": semantic_row["pair_id"],
        "semantic_ir_sha256": semantic_row["semantic_ir_sha256"],
        "semantic_source_id": source_id,
        "prototype_profile": semantic_row["prototype_profile"],
        "hidden_vectors_sha256": semantic_row["hidden_vectors_sha256"],
        "rendering": (
            "canonical" if rendering == "canonical" else "diverse-interface"
        ),
        "function_symbol": rendered["function_symbol"],
        "prototype": rendered["prototype"],
        "quadruplet_sha256": canonical_sha256(quad),
    }


def materialized_rows(
    semantic_source: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Render the exact two corpora without running any authority gate."""
    source = validate_semantic_source_document(dict(semantic_source))
    canonical = [
        _training_row(source["source_id"], row, "canonical")
        for row in source["rows"]
    ]
    diverse = [
        _training_row(source["source_id"], row, "diverse_interface")
        for row in source["rows"]
    ]
    return canonical, diverse


def synthetic_pilot_semantic_source(
    *, source_id: str = "reasoning-exit-interface-synthetic-pilot-v1"
) -> dict[str, Any]:
    """Build six tiny diagnostic pairs that exercise every prototype grammar.

    These rows are fixtures for Docker/materializer preflights, not project
    treatment data.  Real treatment still requires a separately sealed source.
    """
    rows: list[dict[str, Any]] = []
    for index, profile in enumerate(PROTOTYPE_PROFILES):
        canonical_symbol = f"pilot_canonical_{profile}_{index}"
        diverse_symbol = f"pilot_diverse_{profile}_{index}"
        canonical_prototype = f"int {canonical_symbol}(int value)"
        if profile == "scalar":
            cases = [
                (2, 2, "2", "2", f"    assert({diverse_symbol}(2L) == 2L);"),
                (-3, -3, "-3", "-3", f"    assert({diverse_symbol}(-3L) == -3L);"),
            ]
            diverse_prototype = f"long {diverse_symbol}(long value)"
            diverse_instruction = (
                f"Implement {diverse_prototype}: return the supplied long scalar "
                "unchanged."
            )
            diverse_reasoning = "The long scalar is already the requested result."
            diverse_code = f"long {diverse_symbol}(long value) {{ return value; }}"
            diverse_headers = ""
        elif profile == "boolean":
            cases = [
                (False, False, "0", "0", f"    assert({diverse_symbol}((bool)0) == (bool)0);"),
                (True, True, "1", "1", f"    assert({diverse_symbol}((bool)1) == (bool)1);"),
            ]
            diverse_prototype = f"bool {diverse_symbol}(bool value)"
            diverse_instruction = (
                f"Implement {diverse_prototype}: return the Boolean input unchanged."
            )
            diverse_reasoning = "The Boolean identity preserves true and false."
            diverse_code = (
                "#include <stdbool.h>\n"
                f"bool {diverse_symbol}(bool value) {{ return value; }}"
            )
            diverse_headers = "#include <stdbool.h>\n"
        elif profile == "size":
            cases = [
                (4, 4, "4", "4", f"    assert({diverse_symbol}((size_t)4) == (size_t)4);"),
                (9, 9, "9", "9", f"    assert({diverse_symbol}((size_t)9) == (size_t)9);"),
            ]
            diverse_prototype = f"size_t {diverse_symbol}(size_t value)"
            diverse_instruction = (
                f"Implement {diverse_prototype}: return the supplied size unchanged."
            )
            diverse_reasoning = "The size value is already the requested result."
            diverse_code = (
                "#include <stddef.h>\n"
                f"size_t {diverse_symbol}(size_t value) {{ return value; }}"
            )
            diverse_headers = "#include <stddef.h>\n"
        elif profile == "pointer_plus_count":
            cases = [
                ([], 0, "0", "0", f"    assert({diverse_symbol}(NULL, 0U) == (size_t)0);"),
                (
                    [1, 2, 3],
                    3,
                    "3",
                    "3",
                    "    const int values_1[] = {1, 2, 3};\n"
                    f"    assert({diverse_symbol}(values_1, 3U) == (size_t)3);",
                ),
            ]
            diverse_prototype = (
                f"size_t {diverse_symbol}(const int *values, size_t count)"
            )
            diverse_instruction = (
                f"Implement {diverse_prototype}: values addresses count readable "
                "integers when count is nonzero; return count."
            )
            diverse_reasoning = (
                "The pointer establishes the interface while the requested result "
                "is exactly the supplied count."
            )
            diverse_code = (
                "#include <stddef.h>\n"
                f"size_t {diverse_symbol}(const int *values, size_t count) {{ "
                "(void)values; return count; }"
            )
            diverse_headers = "#include <stddef.h>\n"
        elif profile == "nul_string":
            cases = [
                ("", 0, "0", "0", f"    assert({diverse_symbol}(\"\") == (size_t)0);"),
                ("abcdef", 6, "6", "6", f"    assert({diverse_symbol}(\"abcdef\") == (size_t)6);"),
            ]
            diverse_prototype = f"size_t {diverse_symbol}(const char *text)"
            diverse_instruction = (
                f"Implement {diverse_prototype}: text points to a NUL-terminated "
                "string; return its length."
            )
            diverse_reasoning = (
                "Advance until the NUL terminator and count the preceding bytes."
            )
            diverse_code = (
                "#include <stddef.h>\n"
                f"size_t {diverse_symbol}(const char *text) {{ "
                "size_t length = 0U; while (text[length] != '\\0') { ++length; } "
                "return length; }"
            )
            diverse_headers = "#include <stddef.h>\n"
        else:
            cases = [
                (
                    2,
                    2,
                    "2",
                    "2",
                    "    int output_0 = 0;\n"
                    f"    assert({diverse_symbol}(2, &output_0) == true);\n"
                    "    assert(output_0 == 2);",
                ),
                (
                    -7,
                    -7,
                    "-7",
                    "-7",
                    "    int output_1 = 0;\n"
                    f"    assert({diverse_symbol}(-7, &output_1) == true);\n"
                    "    assert(output_1 == -7);",
                ),
            ]
            diverse_prototype = f"bool {diverse_symbol}(int value, int *out_value)"
            diverse_instruction = (
                f"Implement {diverse_prototype}: return false for a null output; "
                "otherwise store value and return true."
            )
            diverse_reasoning = (
                "Reject a null destination; otherwise write the input exactly once "
                "and report success."
            )
            diverse_code = (
                "#include <stdbool.h>\n"
                f"bool {diverse_symbol}(int value, int *out_value) {{ "
                "if (out_value == 0) { return false; } out_value[0] = value; "
                "return true; }"
            )
            diverse_headers = "#include <stdbool.h>\n"

        vectors = []
        canonical_fragments = []
        diverse_fragments = []
        for vector_index, (
            semantic_input,
            semantic_output,
            canonical_literal,
            expected_literal,
            diverse_assertion,
        ) in enumerate(cases):
            canonical_assertion = (
                f"    assert({canonical_symbol}({canonical_literal}) "
                f"== {canonical_literal});"
            )
            vector = {
                "vector_id": f"pilot-vector-{profile}-{index}-{vector_index}",
                "semantic_input": semantic_input,
                "semantic_output": semantic_output,
                "expected_c_literal": expected_literal,
                "canonical_assertion": canonical_assertion,
                "diverse_interface_assertion": diverse_assertion,
            }
            vector_sha = canonical_sha256(vector)
            marker = f"    /* semantic-vector {vector_index:03d} {vector_sha} */\n"
            vectors.append(vector)
            canonical_fragments.append(marker + canonical_assertion + "\n")
            diverse_fragments.append(marker + diverse_assertion + "\n")

        canonical_rendering = {
            "function_symbol": canonical_symbol,
            "prototype": canonical_prototype,
            "instruction": (
                f"Implement {canonical_prototype}: return the supplied abstract "
                "result unchanged."
            ),
            "reasoning": (
                "The canonical scalar already carries the abstract result, so "
                "return it unchanged."
            ),
            "code": f"int {canonical_symbol}(int value) {{ return value; }}",
            "testbench": (
                "#include <assert.h>\n"
                f"{canonical_prototype};\n"
                "int main(void) {\n"
                + "".join(canonical_fragments)
                + "    return 0;\n}\n"
            ),
        }
        diverse_rendering = {
            "function_symbol": diverse_symbol,
            "prototype": diverse_prototype,
            "instruction": diverse_instruction,
            "reasoning": diverse_reasoning,
            "code": diverse_code,
            "testbench": (
                "#include <assert.h>\n"
                f"{diverse_headers}"
                f"{diverse_prototype};\n"
                "int main(void) {\n"
                + "".join(diverse_fragments)
                + "    return 0;\n}\n"
            ),
        }
        semantic_ir = {
            "task_id": f"pilot-task-{profile}-{index}",
            "operation": f"synthetic_{profile}_identity",
            "prototype_profile": profile,
        }
        rows.append({
            "pair_id": f"pilot-pair-{profile}-{index}",
            "prototype_profile": profile,
            "semantic_ir": semantic_ir,
            "semantic_ir_sha256": canonical_sha256(semantic_ir),
            "hidden_vectors": vectors,
            "hidden_vectors_sha256": canonical_sha256(vectors),
            "canonical": canonical_rendering,
            "diverse_interface": diverse_rendering,
        })
    source = {
        "schema_version": 1,
        "kind": SEMANTIC_SOURCE_KIND,
        "source_id": source_id,
        "generator_profile": SEMANTIC_SOURCE_PROFILE,
        "row_count": len(rows),
        "rows": rows,
    }
    return validate_semantic_source_document(source)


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
    for close in ("</think>", "</thought>"):
        if close in value:
            answer = value.split(close, 1)[1].strip()
            return answer or None
    if "#include" in value or ("{" in value and "(" in value):
        return value.strip()
    return None


def _training_core_sha256(row: Mapping[str, Any]) -> str | None:
    instruction = row.get("instruction")
    response = row.get("response")
    if not isinstance(instruction, str) or not isinstance(response, str):
        return None
    return canonical_sha256({"instruction": instruction, "response": response})


def _packet_inventory(
    certificate: Any,
    *,
    label: str,
    require_sealed: bool = False,
) -> dict[str, Any]:
    if not isinstance(certificate, dict):
        raise ValueError(f"{label} certificate must be an object")
    entries = certificate.get("entries")
    case_count = certificate.get("case_count")
    if (
        not isinstance(entries, list)
        or not entries
        or isinstance(case_count, bool)
        or not isinstance(case_count, int)
        or case_count != len(entries)
    ):
        raise ValueError(f"{label} certificate lacks a complete nonempty packet")
    selection_revision: str | None = None
    if require_sealed:
        for field in (
            "sealed_before_treatment",
            "disjoint_from_external_v1",
            "disjoint_from_training",
        ):
            if certificate.get(field) is not True:
                raise ValueError(f"{label} certificate does not prove {field}")
        candidate_revision = certificate.get("selection_revision")
        if (
            not isinstance(candidate_revision, str)
            or _REVISION_RE.fullmatch(candidate_revision) is None
        ):
            raise ValueError(f"{label} certificate selection_revision is invalid")
        selection_revision = candidate_revision
    task_ids: set[str] = set()
    case_ids: set[str] = set()
    symbols: set[str] = set()
    instructions: set[str] = set()
    codes: set[str] = set()
    skeletons: set[str] = set()
    hidden_digests: set[str] = set()
    vector_digests: set[str] = set()
    string_count = 0
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise ValueError(f"{label} entry {index} must be an object")
        case_id = _text(entry.get("case_id"), label=f"{label} entry {index}.case_id", maximum=256)
        if case_id in case_ids:
            raise ValueError(f"{label} repeats case_id {case_id!r}")
        case_ids.add(case_id)
        upstream = entry.get("upstream_task_id", entry.get("source_task_id", entry.get("task_id")))
        task_ids.add(_text(upstream, label=f"{label} entry {index}.task_id", maximum=256))
        symbol = entry.get("function", entry.get("function_symbol"))
        symbol = _text(symbol, label=f"{label} entry {index}.function", maximum=256)
        if _C_IDENTIFIER_RE.fullmatch(symbol) is None:
            raise ValueError(f"{label} entry {index}.function is not a C identifier")
        symbols.add(symbol)
        quad = entry.get("quadruplet")
        if not isinstance(quad, Mapping):
            raise ValueError(f"{label} entry {index} lacks a quadruplet")
        instruction = _text(quad.get("instruction"), label=f"{label} entry {index}.instruction")
        code = _text(quad.get("code"), label=f"{label} entry {index}.code")
        testbench = _text(quad.get("testbench"), label=f"{label} entry {index}.testbench")
        instructions.add(_canonical_text(instruction))
        codes.add(code.strip())
        skeletons.add(normalized_code_skeleton(code, function_symbol=symbol))
        hidden = entry.get("source_vectors_sha256", entry.get("hidden_vectors_sha256"))
        hidden_digests.add(_sha256(hidden, label=f"{label} entry {index}.vectors"))
        vector_digests.update(_ANY_VECTOR_MARKER_RE.findall(testbench))
        string_count += len(_nested_strings(entry))
    return {
        "case_count": len(entries),
        "scanned_string_count": string_count,
        "task_ids": task_ids,
        "case_ids": case_ids,
        "symbols": symbols,
        "instructions": instructions,
        "codes": codes,
        "skeletons": skeletons,
        "hidden_digests": hidden_digests,
        "vector_digests": vector_digests,
        "selection_revision": selection_revision,
    }


def _paired_inventory(
    source: Mapping[str, Any],
    canonical_rows: Sequence[Mapping[str, Any]],
    diverse_rows: Sequence[Mapping[str, Any]],
) -> dict[str, set[str]]:
    rows = [*canonical_rows, *diverse_rows]
    return {
        "row_hashes": {
            digest
            for row in rows
            if (digest := _training_core_sha256(row)) is not None
        },
        "task_ids": {
            str(row["semantic_ir"]["task_id"]) for row in source["rows"]
        }
        | {str(row["pair_id"]) for row in source["rows"]},
        "symbols": {
            str(row[rendering]["function_symbol"])
            for row in source["rows"]
            for rendering in ("canonical", "diverse_interface")
        },
        "instructions": {
            _canonical_text(str(row[rendering]["instruction"]))
            for row in source["rows"]
            for rendering in ("canonical", "diverse_interface")
        },
        "codes": {
            str(row[rendering]["code"]).strip()
            for row in source["rows"]
            for rendering in ("canonical", "diverse_interface")
        },
        "skeletons": {
            normalized_code_skeleton(
                str(row[rendering]["code"]),
                function_symbol=str(row[rendering]["function_symbol"]),
            )
            for row in source["rows"]
            for rendering in ("canonical", "diverse_interface")
        },
        "hidden_digests": {
            str(row["hidden_vectors_sha256"]) for row in source["rows"]
        },
        "vector_digests": {
            canonical_sha256(vector)
            for row in source["rows"]
            for vector in row["hidden_vectors"]
        },
    }


_ZERO_SCAN_KEYS = (
    "exact_row_hits",
    "normalized_code_skeleton_hits",
    "task_id_hits",
    "instruction_hits",
    "function_symbol_hits",
    "reference_code_hits",
    "hidden_vector_hits",
)


def _raise_on_hits(label: str, scan: Mapping[str, int]) -> None:
    hits = [key for key in _ZERO_SCAN_KEYS if scan[key]]
    if hits:
        raise ValueError(f"{label} overlap detected: {', '.join(hits)}")


def _scan_training_rows(
    paired: Mapping[str, set[str]],
    rows: Sequence[Mapping[str, Any]],
    *,
    label: str,
) -> dict[str, int]:
    row_hashes: set[str] = set()
    task_ids: set[str] = set()
    instructions: set[str] = set()
    codes: set[str] = set()
    skeletons: set[str] = set()
    words: set[str] = set()
    vector_digests: set[str] = set()
    string_count = 0
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"{label} row {index} must be an object")
        core_sha = _training_core_sha256(row)
        if core_sha is not None:
            row_hashes.add(core_sha)
        instruction = row.get("instruction")
        if isinstance(instruction, str) and instruction.strip():
            instructions.add(_canonical_text(instruction))
        for key in ("task_id", "case_id", "pair_id", "source_task_id"):
            value = row.get(key)
            if isinstance(value, str) and value:
                task_ids.add(value)
        strings = _nested_strings(row)
        string_count += len(strings)
        for text in strings:
            words.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))
            vector_digests.update(_ANY_VECTOR_MARKER_RE.findall(text))
            code = _response_code(text)
            if code is not None:
                codes.add(code.strip())
                skeletons.add(normalized_code_skeleton(code))
    scan = {
        "row_count": len(rows),
        "scanned_string_count": string_count,
        "exact_row_hits": len(paired["row_hashes"] & row_hashes),
        "normalized_code_skeleton_hits": len(paired["skeletons"] & skeletons),
        "task_id_hits": len(paired["task_ids"] & task_ids),
        "instruction_hits": len(paired["instructions"] & instructions),
        "function_symbol_hits": len(paired["symbols"] & words),
        "reference_code_hits": len(paired["codes"] & codes),
        "hidden_vector_hits": len(paired["vector_digests"] & vector_digests),
    }
    _raise_on_hits(label, scan)
    return scan


def _scan_legacy(
    paired: Mapping[str, set[str]],
    legacy_rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    return _scan_training_rows(
        paired, legacy_rows, label="legacy exclusion"
    )


def _scan_packet(
    paired: Mapping[str, set[str]],
    packet: Mapping[str, Any],
    *,
    label: str,
) -> dict[str, int]:
    scan = {
        "case_count": int(packet["case_count"]),
        "scanned_string_count": int(packet["scanned_string_count"]),
        "exact_row_hits": 0,
        "normalized_code_skeleton_hits": len(
            paired["skeletons"] & packet["skeletons"]
        ),
        "task_id_hits": len(
            paired["task_ids"] & (packet["task_ids"] | packet["case_ids"])
        ),
        "instruction_hits": len(paired["instructions"] & packet["instructions"]),
        "function_symbol_hits": len(paired["symbols"] & packet["symbols"]),
        "reference_code_hits": len(paired["codes"] & packet["codes"]),
        "hidden_vector_hits": len(
            (paired["hidden_digests"] & packet["hidden_digests"])
            | (paired["vector_digests"] & packet["vector_digests"])
        ),
    }
    _raise_on_hits(label, scan)
    return scan


def _assert_packets_disjoint(
    first: Mapping[str, Any], second: Mapping[str, Any]
) -> None:
    for field in (
        "task_ids",
        "case_ids",
        "symbols",
        "instructions",
        "codes",
        "skeletons",
        "hidden_digests",
        "vector_digests",
    ):
        if first[field] & second[field]:
            raise ValueError(f"external packets overlap in {field}")


def _holdout_contract(
    source: Mapping[str, Any], *, repo_root: Path
) -> dict[str, Any]:
    module = _load_repo_module(
        repo_root / "scripts/strict_c_holdout_guard.py",
        "_cmodels_reasoning_exit_holdout_guard",
    )
    quads = [
        _quad(row, rendering)
        for row in source["rows"]
        for rendering in ("canonical", "diverse_interface")
    ]
    scan = module.assert_strict_c_holdout_disjoint(
        quads, source="reasoning_exit_interface_data"
    )
    return {
        "dataset_sha256": module.PINNED_HOLDOUT_DATASET_SHA256,
        "certificate_sha256": module.PINNED_HOLDOUT_CERTIFICATE_SHA256,
        "row_count": module.PINNED_HOLDOUT_ROWS,
        "scan": {
            "scanned_rows": int(scan.scanned_rows),
            "scanned_code_fields": int(scan.scanned_code_fields),
            "catalog_rows": int(scan.catalog_rows),
            "overlap_hits": 0,
        },
    }


def _validate_admission(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an admission object")
    verification = value.get("verification")
    adequacy = value.get("adequacy")
    discrimination = value.get("discrimination")
    reasoning = value.get("reasoning")
    if value.get("admitted") is not True:
        raise ValueError(f"{label} was not admitted")
    if not isinstance(verification, Mapping) or verification.get("success") is not True:
        raise ValueError(f"{label} lacks successful compiler-oracle evidence")
    if not isinstance(adequacy, Mapping) or adequacy.get("passed") is not True:
        raise ValueError(f"{label} lacks testbench adequacy evidence")
    if (
        not isinstance(discrimination, Mapping)
        or discrimination.get("conclusive") is not True
        or discrimination.get("discriminates") is not True
    ):
        raise ValueError(f"{label} lacks conclusive discrimination evidence")
    if not isinstance(reasoning, Mapping) or reasoning.get("passed") is not True:
        raise ValueError(f"{label} lacks reasoning-gate evidence")
    canonical_sha256(value)
    return value


def _validate_verifier_descriptor(value: Any) -> dict[str, Any]:
    descriptor = _mapping(
        value,
        label="verifier descriptor",
        keys={
            "container_mode",
            "unsafe_host_verifier",
            "admission_contract",
            "image_id",
            "gcc_version",
        },
    )
    if descriptor["container_mode"] is not True:
        raise ValueError("verifier descriptor must require container_mode")
    if descriptor["unsafe_host_verifier"] is not False:
        raise ValueError("verifier descriptor cannot permit unsafe host verification")
    if descriptor["admission_contract"] != "admit_c_quad_current":
        raise ValueError("verifier descriptor admission contract is stale")
    image = _text(descriptor["image_id"], label="verifier descriptor image_id", maximum=256)
    if not image.startswith("sha256:") or _SHA256_RE.fullmatch(image[7:]) is None:
        raise ValueError("verifier descriptor image_id must be an immutable image digest")
    _text(descriptor["gcc_version"], label="verifier descriptor gcc_version", maximum=256)
    return descriptor


def _validate_source_closure(value: Any) -> dict[str, Any]:
    closure = _mapping(
        value,
        label="paired-data source closure",
        keys={"profile", "files", "aggregate_sha256"},
    )
    if closure["profile"] != SOURCE_CLOSURE_PROFILE:
        raise ValueError("paired-data source closure profile is stale")
    files = closure["files"]
    if not isinstance(files, dict) or not files:
        raise ValueError("paired-data source closure files are empty")
    for relative, digest in files.items():
        if (
            not isinstance(relative, str)
            or not relative
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError("paired-data source closure path is invalid")
        _sha256(digest, label=f"paired-data source closure {relative}")
    aggregate = _sha256(
        closure["aggregate_sha256"],
        label="paired-data source closure aggregate_sha256",
    )
    if aggregate != canonical_sha256(files):
        raise ValueError("paired-data source closure aggregate is stale")
    return closure


def _pair_manifest(
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
    *,
    canonical_jsonl_sha256: str,
    diverse_jsonl_sha256: str,
    shifted_supervised_tokens: int,
) -> dict[str, Any]:
    manifest = {
        "schema_version": 1,
        "kind": "reasoning_exit_interface_pair_manifest",
        "canonical_jsonl_sha256": canonical_jsonl_sha256,
        "diverse_interface_jsonl_sha256": diverse_jsonl_sha256,
        "row_count": len(canonical_rows),
        "shifted_supervised_tokens": shifted_supervised_tokens,
        "pairs": [
            {
                "pair_id": canonical["pair_id"],
                "semantic_ir_sha256": canonical["semantic_ir_sha256"],
                "canonical_row_sha256": canonical_sha256(canonical),
                "diverse_interface_row_sha256": canonical_sha256(diverse),
            }
            for canonical, diverse in zip(canonical_rows, diverse_rows)
        ],
    }
    return experiment.validate_pair_manifest_document(
        manifest,
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=canonical_jsonl_sha256,
        diverse_jsonl_sha256=diverse_jsonl_sha256,
        shifted_supervised_tokens=shifted_supervised_tokens,
    )


def _certificate_pairs(
    source: Mapping[str, Any],
    canonical_rows: Sequence[Mapping[str, Any]],
    diverse_rows: Sequence[Mapping[str, Any]],
    admissions: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    if len(admissions) != 2 * len(source["rows"]):
        raise ValueError("paired admission evidence is incomplete")
    result = []
    for index, semantic_row in enumerate(source["rows"]):
        canonical_evidence = _validate_admission(
            admissions[2 * index], label=f"pair {index} canonical admission"
        )
        diverse_evidence = _validate_admission(
            admissions[2 * index + 1],
            label=f"pair {index} diverse-interface admission",
        )
        rendered: dict[str, Any] = {}
        for name, training_row, evidence in (
            ("canonical", canonical_rows[index], canonical_evidence),
            ("diverse_interface", diverse_rows[index], diverse_evidence),
        ):
            rendering = semantic_row[name]
            rendered[name] = {
                "function_symbol": rendering["function_symbol"],
                "prototype": rendering["prototype"],
                "row_sha256": canonical_sha256(dict(training_row)),
                "quadruplet_sha256": training_row["quadruplet_sha256"],
                "admission": {
                    "contract": "admit_c_quad_current",
                    "evidence": dict(evidence),
                    "evidence_sha256": canonical_sha256(evidence),
                },
            }
        result.append({
            "pair_id": semantic_row["pair_id"],
            "prototype_profile": semantic_row["prototype_profile"],
            "semantic_ir_sha256": semantic_row["semantic_ir_sha256"],
            "hidden_vectors_sha256": semantic_row["hidden_vectors_sha256"],
            **rendered,
        })
    return result


def _certificate_document(
    *,
    source: Mapping[str, Any],
    semantic_source_sha256: str,
    source_revision: str,
    source_closure: Mapping[str, Any],
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
    canonical_jsonl_sha256: str,
    diverse_jsonl_sha256: str,
    pair_manifest_sha256: str,
    shifted_supervised_tokens: int,
    tokenizer_sha256: str,
    seq_len: int,
    legacy_sha256: str,
    legacy_scan: Mapping[str, Any],
    base_training_sha256: str,
    base_training_scan: Mapping[str, Any],
    external_v1_sha256: str,
    external_v1_scan: Mapping[str, Any],
    fresh_external_sha256: str,
    fresh_external_scan: Mapping[str, Any],
    holdout: Mapping[str, Any],
    verifier_descriptor: Mapping[str, Any],
    pairs: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "kind": PAIR_CERTIFICATE_KIND,
        "authority": {
            "diagnostic_only": True,
            "causal_process_credit": False,
            "promotion_authority": False,
        },
        "source": {
            "source_id": source["source_id"],
            "semantic_source_sha256": semantic_source_sha256,
            "source_revision": source_revision,
            "generator_closure": dict(source_closure),
        },
        "verifier": dict(verifier_descriptor),
        "tokenizer": {"sha256": tokenizer_sha256, "seq_len": seq_len},
        "outputs": {
            "canonical_jsonl_sha256": canonical_jsonl_sha256,
            "diverse_interface_jsonl_sha256": diverse_jsonl_sha256,
            "pair_manifest_sha256": pair_manifest_sha256,
            "row_count": len(canonical_rows),
            "shifted_supervised_tokens": shifted_supervised_tokens,
        },
        "prototype_profile_counts": dict(sorted(Counter(
            str(row["prototype_profile"]) for row in source["rows"]
        ).items())),
        "exclusions": {
            "legacy": {
                "corpus_sha256": legacy_sha256,
                "row_count": int(legacy_scan["row_count"]),
                "scan": dict(legacy_scan),
            },
            "base_training": {
                "corpus_sha256": base_training_sha256,
                "row_count": int(base_training_scan["row_count"]),
                "scan": dict(base_training_scan),
            },
            "protected_holdout": dict(holdout),
            "external_v1": {
                "certificate_sha256": external_v1_sha256,
                "case_count": int(external_v1_scan["case_count"]),
                "scan": dict(external_v1_scan),
            },
            "fresh_external": {
                "certificate_sha256": fresh_external_sha256,
                "case_count": int(fresh_external_scan["case_count"]),
                "scan": dict(fresh_external_scan),
            },
            "external_packets_disjoint": True,
        },
        "pairs": pairs,
    }


def build_paired_data_artifacts(
    semantic_source: Mapping[str, Any],
    *,
    semantic_source_sha256: str,
    source_revision: str,
    source_closure: Mapping[str, Any],
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    verifier: Any,
    verifier_descriptor: Mapping[str, Any],
    legacy_rows: Sequence[Mapping[str, Any]],
    legacy_sha256: str,
    base_training_rows: Sequence[Mapping[str, Any]],
    base_training_sha256: str,
    external_v1_certificate: Mapping[str, Any],
    external_v1_sha256: str,
    fresh_external_certificate: Mapping[str, Any],
    fresh_external_sha256: str,
    admission_fn: Callable[..., Mapping[str, Any]],
    repo_root: str | os.PathLike[str],
) -> dict[str, Any]:
    """Materialize all four artifacts in memory or refuse without publication."""
    source = validate_semantic_source_document(dict(semantic_source))
    _sha256(semantic_source_sha256, label="semantic_source_sha256")
    _sha256(tokenizer_sha256, label="tokenizer_sha256")
    _sha256(legacy_sha256, label="legacy_sha256")
    _sha256(base_training_sha256, label="base_training_sha256")
    _sha256(external_v1_sha256, label="external_v1_sha256")
    _sha256(fresh_external_sha256, label="fresh_external_sha256")
    if not isinstance(source_revision, str) or _REVISION_RE.fullmatch(source_revision) is None:
        raise ValueError("source_revision must be a lowercase Git revision")
    expected_closure = paired_source_closure(repo_root)
    declared_closure = _validate_source_closure(dict(source_closure))
    if declared_closure != expected_closure:
        raise ValueError("paired-data source closure is stale")
    descriptor = _validate_verifier_descriptor(dict(verifier_descriptor))
    if getattr(verifier, "container_mode", None) is not True:
        raise ValueError("paired data requires a container-mode verifier")
    canonical_rows, diverse_rows = materialized_rows(source)
    holdout = _holdout_contract(source, repo_root=Path(repo_root).resolve())
    paired = _paired_inventory(source, canonical_rows, diverse_rows)
    legacy_scan = _scan_legacy(paired, legacy_rows)
    base_training_scan = _scan_training_rows(
        paired, base_training_rows, label="base training exclusion"
    )
    external_v1 = _packet_inventory(external_v1_certificate, label="external_v1")
    fresh_external = _packet_inventory(
        fresh_external_certificate,
        label="fresh_external",
        require_sealed=True,
    )
    if fresh_external["selection_revision"] == source_revision:
        raise ValueError(
            "fresh_external selection_revision must predate treatment source"
        )
    _assert_packets_disjoint(external_v1, fresh_external)
    external_v1_scan = _scan_packet(paired, external_v1, label="external_v1")
    fresh_external_scan = _scan_packet(paired, fresh_external, label="fresh_external")

    admissions: list[dict[str, Any]] = []
    for index, row in enumerate(source["rows"]):
        for rendering in ("canonical", "diverse_interface"):
            evidence = dict(admission_fn(
                verifier, _quad(row, rendering), require_citation=False
            ))
            admissions.append(_validate_admission(
                evidence, label=f"semantic source rows[{index}].{rendering}"
            ))

    canonical_tokens = experiment.shifted_supervised_token_count(
        canonical_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="paired canonical corpus",
    )
    diverse_tokens = experiment.shifted_supervised_token_count(
        diverse_rows,
        tokenizer=tokenizer,
        seq_len=seq_len,
        label="paired diverse-interface corpus",
    )
    if canonical_tokens != diverse_tokens:
        raise ValueError(
            "paired corpora have unequal shifted supervised-token totals; "
            "refusing to pad or filter materialized rows"
        )
    canonical_bytes = canonical_jsonl_bytes(canonical_rows)
    diverse_bytes = canonical_jsonl_bytes(diverse_rows)
    canonical_sha = hashlib.sha256(canonical_bytes).hexdigest()
    diverse_sha = hashlib.sha256(diverse_bytes).hexdigest()
    if canonical_sha == diverse_sha:
        raise ValueError("paired corpus bytes must be distinct")
    pair_manifest = _pair_manifest(
        canonical_rows,
        diverse_rows,
        canonical_jsonl_sha256=canonical_sha,
        diverse_jsonl_sha256=diverse_sha,
        shifted_supervised_tokens=canonical_tokens,
    )
    pair_manifest_bytes = canonical_document_bytes(pair_manifest)
    pair_manifest_sha = hashlib.sha256(pair_manifest_bytes).hexdigest()
    pairs = _certificate_pairs(
        source, canonical_rows, diverse_rows, admissions
    )
    certificate = _certificate_document(
        source=source,
        semantic_source_sha256=semantic_source_sha256,
        source_revision=source_revision,
        source_closure=expected_closure,
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=canonical_sha,
        diverse_jsonl_sha256=diverse_sha,
        pair_manifest_sha256=pair_manifest_sha,
        shifted_supervised_tokens=canonical_tokens,
        tokenizer_sha256=tokenizer_sha256,
        seq_len=seq_len,
        legacy_sha256=legacy_sha256,
        legacy_scan=legacy_scan,
        base_training_sha256=base_training_sha256,
        base_training_scan=base_training_scan,
        external_v1_sha256=external_v1_sha256,
        external_v1_scan=external_v1_scan,
        fresh_external_sha256=fresh_external_sha256,
        fresh_external_scan=fresh_external_scan,
        holdout=holdout,
        verifier_descriptor=descriptor,
        pairs=pairs,
    )
    return {
        "canonical_rows": canonical_rows,
        "diverse_interface_rows": diverse_rows,
        "pair_manifest": pair_manifest,
        "certificate": certificate,
        "bytes": {
            "canonical_jsonl": canonical_bytes,
            "diverse_interface_jsonl": diverse_bytes,
            "pair_manifest": pair_manifest_bytes,
            "certificate": canonical_document_bytes(certificate),
        },
    }


def validate_paired_data_certificate_document(
    document: Any,
    *,
    semantic_source: Mapping[str, Any],
    semantic_source_sha256: str,
    source_revision: str,
    source_closure: Mapping[str, Any],
    canonical_rows: list[dict[str, Any]],
    diverse_rows: list[dict[str, Any]],
    canonical_jsonl_sha256: str,
    diverse_jsonl_sha256: str,
    pair_manifest: Mapping[str, Any],
    pair_manifest_sha256: str,
    shifted_supervised_tokens: int,
    tokenizer: Any,
    tokenizer_sha256: str,
    seq_len: int,
    legacy_rows: Sequence[Mapping[str, Any]],
    legacy_sha256: str,
    base_training_rows: Sequence[Mapping[str, Any]],
    base_training_sha256: str,
    external_v1_certificate: Mapping[str, Any],
    external_v1_sha256: str,
    fresh_external_certificate: Mapping[str, Any],
    fresh_external_sha256: str,
) -> dict[str, Any]:
    """Replay a bound paired-data certificate against all held inputs."""
    certificate = copy.deepcopy(_mapping(
        document,
        label="paired-data certificate",
        keys={
            "schema_version",
            "kind",
            "authority",
            "source",
            "verifier",
            "tokenizer",
            "outputs",
            "prototype_profile_counts",
            "exclusions",
            "pairs",
        },
    ))
    if certificate["schema_version"] != 1 or certificate["kind"] != PAIR_CERTIFICATE_KIND:
        raise ValueError("paired-data certificate schema or kind is invalid")
    authority = _mapping(
        certificate["authority"],
        label="paired-data certificate authority",
        keys={"diagnostic_only", "causal_process_credit", "promotion_authority"},
    )
    if authority != {
        "diagnostic_only": True,
        "causal_process_credit": False,
        "promotion_authority": False,
    }:
        raise ValueError("paired-data certificate cannot grant authority")
    source = validate_semantic_source_document(dict(semantic_source))
    expected_canonical, expected_diverse = materialized_rows(source)
    if canonical_rows != expected_canonical or diverse_rows != expected_diverse:
        raise ValueError("paired held rows do not equal the semantic source renderings")
    canonical_bytes = canonical_jsonl_bytes(canonical_rows)
    diverse_bytes = canonical_jsonl_bytes(diverse_rows)
    if hashlib.sha256(canonical_bytes).hexdigest() != canonical_jsonl_sha256:
        raise ValueError("canonical JSONL binding differs from canonical held rows")
    if hashlib.sha256(diverse_bytes).hexdigest() != diverse_jsonl_sha256:
        raise ValueError("diverse-interface JSONL binding differs from held rows")
    canonical_tokens = experiment.shifted_supervised_token_count(
        canonical_rows, tokenizer=tokenizer, seq_len=seq_len, label="canonical"
    )
    diverse_tokens = experiment.shifted_supervised_token_count(
        diverse_rows, tokenizer=tokenizer, seq_len=seq_len, label="diverse_interface"
    )
    if canonical_tokens != diverse_tokens or canonical_tokens != shifted_supervised_tokens:
        raise ValueError("paired-data certificate token totals are stale or unequal")
    experiment.validate_pair_manifest_document(
        dict(pair_manifest),
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=canonical_jsonl_sha256,
        diverse_jsonl_sha256=diverse_jsonl_sha256,
        shifted_supervised_tokens=shifted_supervised_tokens,
    )
    if hashlib.sha256(canonical_document_bytes(pair_manifest)).hexdigest() != pair_manifest_sha256:
        raise ValueError("pair manifest binding differs from held canonical bytes")
    descriptor = _validate_verifier_descriptor(certificate["verifier"])
    pairs = certificate["pairs"]
    if not isinstance(pairs, list) or len(pairs) != len(source["rows"]):
        raise ValueError("paired-data certificate admission join is incomplete")
    admissions: list[Mapping[str, Any]] = []
    for index, pair in enumerate(pairs):
        pair_record = _mapping(
            pair,
            label=f"paired-data certificate pairs[{index}]",
            keys={
                "pair_id",
                "prototype_profile",
                "semantic_ir_sha256",
                "hidden_vectors_sha256",
                "canonical",
                "diverse_interface",
            },
        )
        for rendering in ("canonical", "diverse_interface"):
            record = _mapping(
                pair_record[rendering],
                label=f"paired-data certificate pairs[{index}].{rendering}",
                keys={
                    "function_symbol",
                    "prototype",
                    "row_sha256",
                    "quadruplet_sha256",
                    "admission",
                },
            )
            admission = _mapping(
                record["admission"],
                label=f"paired-data certificate pairs[{index}].{rendering}.admission",
                keys={"contract", "evidence", "evidence_sha256"},
            )
            if admission["contract"] != "admit_c_quad_current":
                raise ValueError("paired-data certificate admission contract is stale")
            evidence = _validate_admission(
                admission["evidence"],
                label=f"paired-data certificate pairs[{index}].{rendering}",
            )
            if admission["evidence_sha256"] != canonical_sha256(evidence):
                raise ValueError("paired-data certificate admission digest is stale")
            admissions.append(evidence)
    expected_pairs = _certificate_pairs(
        source, canonical_rows, diverse_rows, admissions
    )
    if pairs != expected_pairs:
        raise ValueError("paired-data certificate pair join is stale")
    paired = _paired_inventory(source, canonical_rows, diverse_rows)
    legacy_scan = _scan_legacy(paired, legacy_rows)
    base_training_scan = _scan_training_rows(
        paired, base_training_rows, label="base training exclusion"
    )
    external_v1 = _packet_inventory(external_v1_certificate, label="external_v1")
    fresh_external = _packet_inventory(
        fresh_external_certificate,
        label="fresh_external",
        require_sealed=True,
    )
    if (
        not isinstance(source_revision, str)
        or _REVISION_RE.fullmatch(source_revision) is None
        or fresh_external["selection_revision"] == source_revision
    ):
        raise ValueError(
            "fresh_external selection_revision must predate treatment source"
        )
    _assert_packets_disjoint(external_v1, fresh_external)
    external_v1_scan = _scan_packet(paired, external_v1, label="external_v1")
    fresh_external_scan = _scan_packet(paired, fresh_external, label="fresh_external")
    repo_root = Path(__file__).resolve().parent.parent
    holdout = _holdout_contract(source, repo_root=repo_root)
    expected = _certificate_document(
        source=source,
        semantic_source_sha256=_sha256(semantic_source_sha256, label="semantic_source_sha256"),
        source_revision=source_revision,
        source_closure=_validate_source_closure(dict(source_closure)),
        canonical_rows=canonical_rows,
        diverse_rows=diverse_rows,
        canonical_jsonl_sha256=canonical_jsonl_sha256,
        diverse_jsonl_sha256=diverse_jsonl_sha256,
        pair_manifest_sha256=pair_manifest_sha256,
        shifted_supervised_tokens=shifted_supervised_tokens,
        tokenizer_sha256=_sha256(tokenizer_sha256, label="tokenizer_sha256"),
        seq_len=seq_len,
        legacy_sha256=_sha256(legacy_sha256, label="legacy_sha256"),
        legacy_scan=legacy_scan,
        base_training_sha256=_sha256(
            base_training_sha256, label="base_training_sha256"
        ),
        base_training_scan=base_training_scan,
        external_v1_sha256=_sha256(external_v1_sha256, label="external_v1_sha256"),
        external_v1_scan=external_v1_scan,
        fresh_external_sha256=_sha256(fresh_external_sha256, label="fresh_external_sha256"),
        fresh_external_scan=fresh_external_scan,
        holdout=holdout,
        verifier_descriptor=descriptor,
        pairs=expected_pairs,
    )
    if certificate != expected:
        raise ValueError("paired-data certificate does not replay from held inputs")
    return certificate


def _publication_payloads(artifacts: Any) -> dict[str, bytes]:
    artifact = _mapping(
        artifacts,
        label="paired-data artifacts",
        keys={
            "canonical_rows",
            "diverse_interface_rows",
            "pair_manifest",
            "certificate",
            "bytes",
        },
    )
    payloads = _mapping(
        artifact["bytes"],
        label="paired-data artifact bytes",
        keys={
            "canonical_jsonl",
            "diverse_interface_jsonl",
            "pair_manifest",
            "certificate",
        },
    )
    for label, payload in payloads.items():
        if not isinstance(payload, bytes) or not payload:
            raise ValueError(f"paired-data artifact bytes {label} must be nonempty")
    certificate = artifact["certificate"]
    pair_manifest = artifact["pair_manifest"]
    if not isinstance(certificate, dict) or not isinstance(pair_manifest, dict):
        raise ValueError("paired-data document artifacts must be objects")
    if payloads["certificate"] != canonical_document_bytes(certificate):
        raise ValueError("paired-data certificate bytes are stale")
    if payloads["pair_manifest"] != canonical_document_bytes(pair_manifest):
        raise ValueError("paired-data pair-manifest bytes are stale")
    outputs = certificate.get("outputs")
    if not isinstance(outputs, Mapping):
        raise ValueError("paired-data certificate outputs are missing")
    expected_hashes = {
        "canonical_jsonl": outputs.get("canonical_jsonl_sha256"),
        "diverse_interface_jsonl": outputs.get(
            "diverse_interface_jsonl_sha256"
        ),
        "pair_manifest": outputs.get("pair_manifest_sha256"),
    }
    for label, expected in expected_hashes.items():
        if (
            _sha256(expected, label=f"paired-data outputs {label}")
            != hashlib.sha256(payloads[label]).hexdigest()
        ):
            raise ValueError(f"paired-data artifact bytes {label} differ from certificate")
    return payloads


def _direct_parent(path: Path) -> None:
    try:
        metadata = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"paired-data output parent cannot be inspected: {path}") from exc
    if not stat.S_ISDIR(metadata.st_mode) or path.resolve(strict=False) != path:
        raise ValueError(f"paired-data output parent must be a direct directory: {path}")


def publish_paired_data_artifacts(
    artifacts: Mapping[str, Any],
    *,
    canonical_jsonl: str | os.PathLike[str],
    diverse_interface_jsonl: str | os.PathLike[str],
    pair_manifest: str | os.PathLike[str],
    certificate: str | os.PathLike[str],
) -> dict[str, str]:
    """Publish one complete artifact set without replacing any existing path.

    The certificate is linked last.  If publication fails, rollback removes
    only a destination that still names the inode created by this call.
    """
    payloads = _publication_payloads(dict(artifacts))
    requested = {
        "canonical_jsonl": Path(os.path.abspath(os.fspath(canonical_jsonl))),
        "diverse_interface_jsonl": Path(
            os.path.abspath(os.fspath(diverse_interface_jsonl))
        ),
        "pair_manifest": Path(os.path.abspath(os.fspath(pair_manifest))),
        "certificate": Path(os.path.abspath(os.fspath(certificate))),
    }
    normalized = [os.path.normcase(os.path.normpath(path)) for path in requested.values()]
    if len(set(normalized)) != len(normalized):
        raise ValueError("paired-data output paths contain an alias")
    for path in requested.values():
        _direct_parent(path.parent)
        if os.path.lexists(path):
            raise FileExistsError(f"refusing to overwrite paired-data artifact: {path}")

    temporary_paths: list[Path] = []
    created: list[tuple[Path, tuple[int, int]]] = []
    try:
        for label in (
            "canonical_jsonl",
            "diverse_interface_jsonl",
            "pair_manifest",
            "certificate",
        ):
            destination = requested[label]
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".paired-{label}-",
                suffix=".tmp",
                dir=destination.parent,
            )
            temporary = Path(temporary_name)
            temporary_paths.append(temporary)
            try:
                with os.fdopen(descriptor, "wb") as handle:
                    handle.write(payloads[label])
                    handle.flush()
                    os.fsync(handle.fileno())
                os.chmod(temporary, 0o400)
                held = os.lstat(temporary)
                if not stat.S_ISREG(held.st_mode) or held.st_nlink != 1:
                    raise ValueError("paired-data temporary artifact is not canonical")
                try:
                    os.link(temporary, destination, follow_symlinks=False)
                except FileExistsError as exc:
                    raise FileExistsError(
                        f"refusing to overwrite paired-data artifact: {destination}"
                    ) from exc
                published = os.lstat(destination)
                identity = (int(held.st_dev), int(held.st_ino))
                if (int(published.st_dev), int(published.st_ino)) != identity:
                    raise ValueError("paired-data publication inode identity changed")
                created.append((destination, identity))
            finally:
                temporary.unlink(missing_ok=True)
        for parent in {path.parent for path in requested.values()}:
            directory_fd = os.open(
                parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            )
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        for path, identity in reversed(created):
            try:
                metadata = os.lstat(path)
            except OSError:
                continue
            if (int(metadata.st_dev), int(metadata.st_ino)) == identity:
                path.unlink()
        raise
    finally:
        for temporary in temporary_paths:
            temporary.unlink(missing_ok=True)
    return {label: os.fspath(path) for label, path in requested.items()}
