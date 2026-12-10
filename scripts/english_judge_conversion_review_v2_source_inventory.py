"""Static synthetic source observations, never runtime-closure authority."""

from __future__ import annotations

import ast
import hashlib
from typing import Any

from english_judge_conversion_review_v2_source_bytes import bind_source_bytes as bind_source_bytes
from validate_english_judge_conversion_review import ConversionReviewValidationError

MAX_SOURCE_BYTES = 1024 * 1024
MAX_SOURCE_GRAPH_BYTES = 32 * 1024 * 1024




def inspect_loader_syntax(source: bytes) -> dict[str, Any]:
    """Apply retained generic syntax guards, without historical AST attestation.

    This is a diagnostic subset of source review, not a complete Python
    sandbox or a proof that dynamic loading is impossible.
    """
    from build_english_judge_conversion_review_source_closure import (
        SourceClosureError, analyze_source_safety,
    )

    observation = inspect_source_imports(source)
    try:
        analyze_source_safety("synthetic_v2_diagnostic.py", source)
    except SourceClosureError as exc:
        raise ConversionReviewValidationError("source loader syntax rejected: " + str(exc)) from exc
    return {**observation, "kind": "synthetic_loader_syntax_observation_v2",
            "retained_generic_syntax_guards_passed": True,
            "historical_ast_pin_checked": False,
            "dynamic_loading_impossibility_proved": False}


def inspect_flat_source_graph(
    *, sources: dict[str, bytes], entrypoint: str,
) -> dict[str, Any]:
    """Traverse supplied flat modules; report unresolved imports, not closure.

    Caller-supplied module names are not authenticated import resolution.
    Packages and relative imports require a later package-aware implementation.
    """
    if type(sources) is not dict or not 1 <= len(sources) <= 128:
        raise ConversionReviewValidationError("bounded source map required")
    if type(entrypoint) is not str or entrypoint not in sources:
        raise ConversionReviewValidationError("entrypoint absent from source map")
    observations = {}
    total_bytes = 0
    for name, source in sources.items():
        if type(name) is not str or not name.isascii() or not name.isidentifier():
            raise ConversionReviewValidationError("flat module identifier required")
        if type(source) is not bytes or not 0 < len(source) <= MAX_SOURCE_BYTES:
            raise ConversionReviewValidationError("source must be bounded exact bytes")
        total_bytes += len(source)
        if total_bytes > MAX_SOURCE_GRAPH_BYTES:
            raise ConversionReviewValidationError("aggregate source byte budget exceeded")
    # Finish all input bounds checks before allocating any syntax trees.
    for name, source in sources.items():
        observations[name] = inspect_loader_syntax(source)
    pending = [entrypoint]
    reached: set[str] = set()
    edges: set[tuple[str, str]] = set()
    unresolved: set[tuple[str, str]] = set()
    while pending:
        name = pending.pop()
        if name in reached:
            continue
        reached.add(name)
        for item in observations[name]["imports"]:
            if item["level"]:
                raise ConversionReviewValidationError("relative imports require package-aware resolution")
            imported = item["module"]
            root = imported.split(".", 1)[0]
            if root in sources:
                if imported != root:
                    raise ConversionReviewValidationError("dotted local import requires package-aware resolution")
                edges.add((name, root))
                pending.append(root)
            else:
                unresolved.add((name, imported))
    return {
        "kind": "synthetic_flat_source_graph_v2",
        "entrypoint": entrypoint,
        "modules": {name: observations[name] for name in sorted(reached)},
        "edges": [list(edge) for edge in sorted(edges)],
        "unresolved_imports": [list(edge) for edge in sorted(unresolved)],
        "source_executed": False, "complete_import_closure_proved": False,
        "runtime_closure_validated": False, "conversion_review_authority": False,
    }


def inspect_source_imports(source: bytes) -> dict[str, Any]:
    """Observe all syntactic imports without executing supplied source.

    Relative imports are retained with their level for later resolution.
    Absence of import syntax does not prove absence of dynamic code loading.
    """
    if type(source) is not bytes or not 0 < len(source) <= MAX_SOURCE_BYTES:
        raise ConversionReviewValidationError("source must be bounded exact bytes")
    try:
        tree = ast.parse(source, filename="<synthetic-source>")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        raise ConversionReviewValidationError("source cannot be parsed") from exc
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.extend({"module": alias.name, "level": 0, "member": None,
                            "line": node.lineno} for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.extend({"module": node.module or "", "level": node.level,
                            "member": alias.name, "line": node.lineno} for alias in node.names)
    imports.sort(key=lambda item: (item["line"], item["module"], item["level"], item["member"] or ""))
    return {
        "kind": "synthetic_static_import_observation_v2",
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "source_byte_length": len(source), "imports": imports,
        "source_executed": False, "complete_import_closure_proved": False,
        "runtime_closure_validated": False, "conversion_review_authority": False,
    }
