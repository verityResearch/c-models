"""Replay-bound generator-family authority for supplemental Strict-C cases."""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence
import unicodedata
import textwrap

from all_families import (
    ALL_FAMILIES,
    PHASE1_COUNT,
    PHASE2_COUNT,
)
from supplemental_families import SUPPLEMENTAL_FAMILIES
from python_source_closure import resolve_python_source_closure


FAMILY_PROVENANCE_SCHEMA = "strict-c-generator-family-replay-v2"
FAMILY_SOURCE_BINDING_PROFILE = "strict-c-generator-family-closure-v1"
FAMILY_REPLAY_BATCH_SCHEMA = "strict-c-generator-family-replay-batch-v1"
FAMILY_GROUP_SCHEMA = "strict-c-generator-family-group-v1"
FAMILY_TOPICS_ATTRIBUTE = "strict_c_family_topics"
TRAINING_REGISTRY_NAMESPACE = "training"
SUPPLEMENTAL_REGISTRY_NAMESPACE = "supplemental"
_QUAD_FIELDS = ("instruction", "reasoning", "code", "testbench")
_PROVENANCE_KEYS = {
    "schema",
    "registry_namespace",
    "registry_index",
    "sample_index",
    "complexity",
    "callable_module",
    "callable_name",
    "family",
    "quadruplet_sha256",
}


def canonical_sha256(value: Any) -> str:
    """Hash one JSON value under the repository's canonical encoding."""
    return hashlib.sha256(json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")).hexdigest()


def _repository_root() -> Path:
    return Path(__file__).resolve().parents[1]


def family_source_entry_paths(
    repo_root: str | Path | None = None,
) -> tuple[Path, ...]:
    """Return every static and dynamic root that determines registry replay."""
    root = Path(repo_root).resolve() if repo_root is not None else _repository_root()
    phase1 = tuple(sorted(
        (root / "scripts/topic_families").glob("family_*.py"),
        key=lambda path: (path.name == "family_topic_53.py", path.name),
    ))
    phase2 = tuple(sorted(
        (root / "scripts/phase2_families_pkg").glob("phase2_*.py")))
    supplemental = tuple(sorted(
        (root / "scripts/supplemental_families_pkg").glob("held_*.py")))
    composition_pool = tuple(sorted(
        (root / "scripts/composition/pool").glob("*.py")))
    if len(phase1) != PHASE1_COUNT or len(phase2) != PHASE2_COUNT \
            or len(supplemental) != len(SUPPLEMENTAL_FAMILIES) \
            or not composition_pool:
        raise ValueError(
            "family source inventory does not match the loaded registry")
    fixed = (
        root / "scripts/strict_c_family_authority.py",
        root / "scripts/all_families.py",
        root / "scripts/candidate_families.py",
        root / "scripts/phase2_families.py",
        root / "scripts/supplemental_families.py",
        root / "scripts/composition/family.py",
    )
    return tuple((*fixed, *phase1, *phase2, *supplemental, *composition_pool))


def family_source_paths(
    repo_root: str | Path | None = None,
) -> tuple[Path, ...]:
    """Resolve the exact local-Python closure behind every registry index."""
    root = Path(repo_root).resolve() if repo_root is not None else _repository_root()
    return resolve_python_source_closure(
        root, family_source_entry_paths(root))


def family_source_binding_from_digests(
    digests: Mapping[str | Path, str],
    *,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build the canonical closure binding from already-held file digests."""
    root = Path(repo_root).resolve() if repo_root is not None else _repository_root()
    expected_paths = family_source_paths(root)
    normalized = {Path(path).absolute(): digest for path, digest in digests.items()}
    if set(normalized) != set(expected_paths):
        raise ValueError("family source digest set is not the exact replay closure")
    files: dict[str, str] = {}
    for path in expected_paths:
        digest = normalized[path]
        if not isinstance(digest, str) or len(digest) != 64 \
                or any(char not in "0123456789abcdef" for char in digest):
            raise ValueError(f"family source digest is malformed: {path}")
        files[str(path.relative_to(root))] = digest
    return {
        "profile": FAMILY_SOURCE_BINDING_PROFILE,
        "files": files,
        "aggregate_sha256": canonical_sha256(files),
    }


def family_source_bindings(
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Hash the current exact registry/import closure."""
    root = Path(repo_root).resolve() if repo_root is not None else _repository_root()
    paths = family_source_paths(root)
    return family_source_binding_from_digests(
        {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in paths},
        repo_root=root,
    )


def stage_family_source_snapshots(
    snapshots: Sequence[Any],
    destination: str | Path,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Copy exact held source bytes into a private replay-only tree."""
    root = Path(repo_root).resolve() if repo_root is not None else _repository_root()
    target_root = Path(destination).resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    expected_paths = family_source_paths(root)
    indexed = {
        Path(snapshot.source_path).absolute(): snapshot
        for snapshot in snapshots
    }
    if set(indexed) != set(expected_paths):
        raise ValueError("held family sources are not the exact replay closure")
    for source_path in expected_paths:
        snapshot = indexed[source_path]
        target = target_root / source_path.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        with snapshot.open_binary() as source, target.open("xb") as output:
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
                output.write(chunk)
        if digest.hexdigest() != snapshot.sha256:
            raise ValueError(f"staged family source digest changed: {source_path}")
        target.chmod(0o400)
    staged = public_family_source_binding(family_source_bindings(target_root))
    held = public_family_source_binding(family_source_binding_from_digests(
        {Path(snapshot.source_path).absolute(): snapshot.sha256
         for snapshot in snapshots},
        repo_root=root,
    ))
    if staged != held:
        raise ValueError("staged family source closure does not match held inputs")
    return target_root


def public_family_source_binding(value: Mapping[str, Any]) -> dict[str, str]:
    """Return the compact row-visible identity of one exact source closure."""
    if set(value) != {"profile", "files", "aggregate_sha256"} \
            or value.get("profile") != FAMILY_SOURCE_BINDING_PROFILE \
            or not isinstance(value.get("files"), Mapping) \
            or not value.get("files"):
        raise ValueError("family source binding is malformed")
    aggregate = value.get("aggregate_sha256")
    if not isinstance(aggregate, str) or len(aggregate) != 64 \
            or any(char not in "0123456789abcdef" for char in aggregate):
        raise ValueError("family source aggregate is malformed")
    if canonical_sha256(dict(value["files"])) != aggregate:
        raise ValueError("family source aggregate is stale")
    return {
        "profile": FAMILY_SOURCE_BINDING_PROFILE,
        "aggregate_sha256": aggregate,
    }


def validate_public_family_source_binding(
    value: Any,
    *,
    expected: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Validate a compact row-visible source binding, optionally by equality."""
    if not isinstance(value, Mapping) \
            or set(value) != {"profile", "aggregate_sha256"} \
            or value.get("profile") != FAMILY_SOURCE_BINDING_PROFILE:
        raise ValueError("compact family source binding is malformed")
    aggregate = value.get("aggregate_sha256")
    if not isinstance(aggregate, str) or len(aggregate) != 64 \
            or any(char not in "0123456789abcdef" for char in aggregate):
        raise ValueError("compact family source aggregate is malformed")
    result = {"profile": FAMILY_SOURCE_BINDING_PROFILE,
              "aggregate_sha256": aggregate}
    if expected is not None and result != dict(expected):
        raise ValueError("compact family source binding is stale")
    return result


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def canonical_family_label(value: Any, label: str = "family label") -> str:
    """Return the same cosmetic-normalization key used by transfer authority."""
    text = _text(value, label)
    normalized = " ".join(unicodedata.normalize("NFKC", text).split()).casefold()
    if not normalized:
        raise ValueError(f"{label} normalizes to empty text")
    return normalized


def family_group_descriptor(registry_index: int) -> dict[str, Any]:
    """Describe one complexity-independent, source-bound generator group."""
    registry_index = _nonnegative_int(registry_index, "registry_index")
    if registry_index >= len(SUPPLEMENTAL_FAMILIES):
        raise ValueError("generator-family group registry index is out of range")
    family_callable = SUPPLEMENTAL_FAMILIES[registry_index]
    declared = getattr(family_callable, FAMILY_TOPICS_ATTRIBUTE, None)
    if not isinstance(declared, tuple) or not declared:
        raise ValueError("generator-family callable lacks a complete topic catalog")
    canonical_families = sorted({
        canonical_family_label(topic, "generator-family topic catalog entry")
        for topic in declared
    })
    if len(canonical_families) != len(declared):
        raise ValueError("generator-family topic catalog contains aliases")
    if len(canonical_families) != 1:
        raise ValueError(
            "generator-family authority requires one mechanically stable topic")
    try:
        source = textwrap.dedent(inspect.getsource(family_callable))
        module = ast.parse(source)
    except (OSError, TypeError, IndentationError, SyntaxError) as exc:
        raise ValueError(
            "generator-family topic catalog cannot be proven from source") from exc
    functions = [
        node for node in module.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if len(functions) != 1:
        raise ValueError("generator-family topic source shape is ambiguous")
    function_node = functions[0]

    class _OuterReturnVisitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self.returns: list[ast.Return] = []

        def visit_Return(self, node: ast.Return) -> None:  # noqa: N802
            self.returns.append(node)

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
            return

        def visit_AsyncFunctionDef(  # noqa: N802
            self, node: ast.AsyncFunctionDef,
        ) -> None:
            return

        def visit_Lambda(self, node: ast.Lambda) -> None:  # noqa: N802
            return

    visitor = _OuterReturnVisitor()
    for statement in function_node.body:
        visitor.visit(statement)
    if len(visitor.returns) != 1 \
            or function_node.body[-1] is not visitor.returns[0]:
        raise ValueError(
            "generator-family topic catalog is not a single stable return")
    returned = visitor.returns[0].value
    if not isinstance(returned, ast.Dict):
        raise ValueError("generator-family stable return is not a literal mapping")
    literal_keys = []
    for key in returned.keys:
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            raise ValueError(
                "generator-family stable return requires literal mapping keys")
        literal_keys.append(key.value)
    if len(literal_keys) != len(set(literal_keys)):
        raise ValueError(
            "generator-family stable return repeats a literal mapping key")
    topic_nodes = [
        value for key, value in zip(returned.keys, returned.values)
        if isinstance(key, ast.Constant) and key.value == "topic"
    ]
    if len(topic_nodes) != 1:
        raise ValueError("generator-family stable return lacks one topic field")
    topic_node = topic_nodes[0]
    if not isinstance(topic_node, ast.Constant) \
            or not isinstance(topic_node.value, str):
        raise ValueError(
            "generator-family stable return must contain a literal topic")
    returned_topic = topic_node.value
    if canonical_family_label(
            returned_topic, "generator-family returned topic") != \
            canonical_families[0]:
        raise ValueError("generator-family topic catalog omits its returned topic")
    identity = {
        "registry_namespace": SUPPLEMENTAL_REGISTRY_NAMESPACE,
        "registry_index": registry_index,
        "callable_module": str(family_callable.__module__),
        "callable_name": str(family_callable.__name__),
    }
    return {
        "schema": FAMILY_GROUP_SCHEMA,
        "group_id": canonical_sha256(identity),
        **identity,
        "canonical_families": canonical_families,
    }


def validate_training_absent_family_group(
    provenance: Any,
    training_family_occurrences: Mapping[str, int],
    *,
    label: str,
) -> dict[str, Any]:
    """Require a replayed group whose complete topic catalog is training-absent."""
    if not isinstance(provenance, Mapping):
        raise ValueError(f"{label} provenance is malformed")
    registry_index = _nonnegative_int(
        provenance.get("registry_index"), f"{label}.registry_index")
    if provenance.get("registry_namespace") != SUPPLEMENTAL_REGISTRY_NAMESPACE:
        raise ValueError(f"{label} is not in the supplemental registry namespace")
    descriptor = family_group_descriptor(registry_index)
    for field in ("callable_module", "callable_name"):
        if provenance.get(field) != descriptor[field]:
            raise ValueError(f"{label} callable identity does not match registry")
    family = canonical_family_label(provenance.get("family"), f"{label}.family")
    if family not in descriptor["canonical_families"]:
        raise ValueError(f"{label} family is outside the callable topic catalog")
    normalized_occurrences: dict[str, int] = {}
    for raw_family, count in training_family_occurrences.items():
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("training family occurrence count is malformed")
        key = canonical_family_label(raw_family, "training family occurrence key")
        normalized_occurrences[key] = normalized_occurrences.get(key, 0) + count
    seen = [
        family_key for family_key in descriptor["canonical_families"]
        if normalized_occurrences.get(family_key, 0) > 0
    ]
    if seen:
        raise ValueError(
            f"{label} generator-family topic catalog is present in bound training")
    return descriptor


def _generated_family(
    registry_namespace: str,
    registry_index: int,
    sample_index: int,
    complexity: int,
) -> tuple[Mapping[str, Any], Any]:
    registries = {
        TRAINING_REGISTRY_NAMESPACE: ALL_FAMILIES,
        SUPPLEMENTAL_REGISTRY_NAMESPACE: SUPPLEMENTAL_FAMILIES,
    }
    registry = registries.get(registry_namespace)
    if registry is None:
        raise ValueError("family provenance registry namespace is invalid")
    if registry_index >= len(registry):
        raise ValueError("family provenance registry index is out of range")
    family = registry[registry_index]
    parameters = inspect.signature(family).parameters
    accepts_complexity = "complexity" in parameters
    if not accepts_complexity and complexity != 0:
        raise ValueError("phase-1 family provenance requires complexity zero")
    try:
        generated = (
            family(sample_index, complexity)
            if accepts_complexity else family(sample_index)
        )
    except Exception as exc:  # noqa: BLE001 - generator failures are authority failures
        raise ValueError("family provenance replay failed") from exc
    if not isinstance(generated, Mapping):
        raise ValueError("family provenance replay returned a malformed sample")
    return generated, family


def family_case(
    registry_index: int,
    sample_index: int,
    complexity: int = 0,
    *,
    registry_namespace: str = TRAINING_REGISTRY_NAMESPACE,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return one exact generated row and its replay authority descriptor."""
    registry_index = _nonnegative_int(registry_index, "registry_index")
    sample_index = _nonnegative_int(sample_index, "sample_index")
    complexity = _nonnegative_int(complexity, "complexity")
    if complexity > 3:
        raise ValueError("family provenance complexity must be in 0..3")
    generated, family_callable = _generated_family(
        registry_namespace, registry_index, sample_index, complexity)
    topic = _text(generated.get("topic"), "generated family topic")
    quadruplet = {
        field: _text(generated.get(field), f"generated family {field}")
        for field in _QUAD_FIELDS
    }
    provenance = {
        "schema": FAMILY_PROVENANCE_SCHEMA,
        "registry_namespace": registry_namespace,
        "registry_index": registry_index,
        "sample_index": sample_index,
        "complexity": complexity,
        "callable_module": str(family_callable.__module__),
        "callable_name": str(family_callable.__name__),
        "family": topic,
        "quadruplet_sha256": canonical_sha256(quadruplet),
    }
    fingerprint = canonical_sha256({
        field: quadruplet[field]
        for field in ("instruction", "code", "testbench")
    })
    row = {
        "case_id": "c-" + hashlib.sha256(
            fingerprint.encode("ascii")).hexdigest()[:24],
        "family": topic,
        "quadruplet": quadruplet,
        "family_provenance": provenance,
    }
    return row, provenance


def validate_family_provenance(
    row_value: Any,
    entry_value: Any,
    *,
    label: str,
) -> Mapping[str, Any]:
    """Reconstruct an exact family row and validate its certificate binding."""
    if not isinstance(row_value, Mapping) or not isinstance(entry_value, Mapping):
        raise ValueError(f"{label} family provenance inputs are malformed")
    provenance = row_value.get("family_provenance")
    if not isinstance(provenance, Mapping) or set(provenance) != _PROVENANCE_KEYS:
        raise ValueError(f"{label} lacks exact generator-family provenance")
    if provenance.get("schema") != FAMILY_PROVENANCE_SCHEMA:
        raise ValueError(f"{label} generator-family provenance schema is invalid")
    expected_row, _expected_provenance = validate_family_projection(
        case_id=row_value.get("case_id"),
        family=row_value.get("family"),
        instruction=(row_value.get("quadruplet") or {}).get("instruction")
        if isinstance(row_value.get("quadruplet"), Mapping) else None,
        code=(row_value.get("quadruplet") or {}).get("code")
        if isinstance(row_value.get("quadruplet"), Mapping) else None,
        testbench=(row_value.get("quadruplet") or {}).get("testbench")
        if isinstance(row_value.get("quadruplet"), Mapping) else None,
        provenance=provenance,
        label=label,
    )
    if entry_value.get("case_id") != expected_row["case_id"]:
        raise ValueError(f"{label} certificate case identity is not canonical")
    quadruplet = row_value.get("quadruplet")
    if not isinstance(quadruplet, Mapping) \
            or set(quadruplet) != set(_QUAD_FIELDS) \
            or dict(quadruplet) != expected_row["quadruplet"]:
        raise ValueError(f"{label} quadruplet does not match generator replay")
    if entry_value.get("family_provenance_sha256") != canonical_sha256(provenance):
        raise ValueError(f"{label} certificate family provenance binding is stale")
    return provenance


def validate_family_projection(
    *,
    case_id: Any,
    family: Any,
    instruction: Any,
    code: Any,
    testbench: Any,
    provenance: Any,
    label: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay and validate the matrix-visible projection of one family row."""
    if not isinstance(provenance, Mapping) or set(provenance) != _PROVENANCE_KEYS:
        raise ValueError(f"{label} lacks exact generator-family provenance")
    if provenance.get("schema") != FAMILY_PROVENANCE_SCHEMA:
        raise ValueError(f"{label} generator-family provenance schema is invalid")
    registry_index = _nonnegative_int(
        provenance.get("registry_index"), f"{label}.registry_index")
    sample_index = _nonnegative_int(
        provenance.get("sample_index"), f"{label}.sample_index")
    complexity = _nonnegative_int(
        provenance.get("complexity"), f"{label}.complexity")
    expected_row, expected_provenance = family_case(
        registry_index,
        sample_index,
        complexity,
        registry_namespace=_text(
            provenance.get("registry_namespace"),
            f"{label}.registry_namespace"),
    )
    if dict(provenance) != expected_provenance:
        raise ValueError(f"{label} generator-family provenance is stale")
    if case_id != expected_row["case_id"]:
        raise ValueError(f"{label} case identity is not canonical")
    if family != expected_row["family"]:
        raise ValueError(f"{label} family does not match generator replay")
    expected_quad = expected_row["quadruplet"]
    if (instruction, code, testbench) != (
            expected_quad["instruction"], expected_quad["code"],
            expected_quad["testbench"]):
        raise ValueError(f"{label} visible quadruplet does not match generator replay")
    return expected_row, expected_provenance


def _validate_batch(value: Any) -> dict[str, Any]:
    """Validate replay requests for a fresh-process caller."""
    if not isinstance(value, Mapping) or set(value) != {"schema", "mode", "items"}:
        raise ValueError("family replay batch request is malformed")
    if value.get("schema") != FAMILY_REPLAY_BATCH_SCHEMA:
        raise ValueError("family replay batch schema is invalid")
    mode = value.get("mode")
    items = value.get("items")
    if mode not in {"full", "projection"} or not isinstance(items, list):
        raise ValueError("family replay batch mode or items are invalid")
    validated = []
    seen: set[str] = set()
    for index, item in enumerate(items):
        label = f"family replay batch[{index}]"
        if not isinstance(item, Mapping):
            raise ValueError(f"{label} is malformed")
        if mode == "full":
            if set(item) != {"row", "entry"}:
                raise ValueError(f"{label} keys are malformed")
            row = item.get("row")
            entry = item.get("entry")
            provenance = validate_family_provenance(row, entry, label=label)
            case_id = row.get("case_id") if isinstance(row, Mapping) else None
        else:
            expected = {
                "case_id", "family", "instruction", "code", "testbench",
                "provenance",
            }
            if set(item) != expected:
                raise ValueError(f"{label} keys are malformed")
            _row, provenance = validate_family_projection(
                case_id=item.get("case_id"),
                family=item.get("family"),
                instruction=item.get("instruction"),
                code=item.get("code"),
                testbench=item.get("testbench"),
                provenance=item.get("provenance"),
                label=label,
            )
            case_id = item.get("case_id")
        case_id = _text(case_id, f"{label}.case_id")
        if case_id in seen:
            raise ValueError("family replay batch contains duplicate case identities")
        seen.add(case_id)
        validated.append({"case_id": case_id, "provenance": dict(provenance)})
    binding = public_family_source_binding(family_source_bindings())
    return {
        "schema": FAMILY_REPLAY_BATCH_SCHEMA,
        "mode": mode,
        "source_binding": binding,
        "validated": validated,
    }


def phase_of_registry_index(
    registry_index: int,
    *,
    registry_namespace: str = TRAINING_REGISTRY_NAMESPACE,
) -> str:
    """Return a compact phase label for diagnostics and selectors."""
    registry_index = _nonnegative_int(registry_index, "registry_index")
    if registry_namespace == SUPPLEMENTAL_REGISTRY_NAMESPACE:
        if registry_index >= len(SUPPLEMENTAL_FAMILIES):
            raise ValueError("family registry index is out of range")
        return "supplemental"
    if registry_namespace != TRAINING_REGISTRY_NAMESPACE:
        raise ValueError("family registry namespace is invalid")
    if registry_index >= len(ALL_FAMILIES):
        raise ValueError("family registry index is out of range")
    if registry_index < PHASE1_COUNT:
        return "phase1"
    if registry_index == len(ALL_FAMILIES) - 1:
        return "composition"
    return "phase2"


def supplemental_family_case(
    registry_index: int,
    sample_index: int,
    complexity: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Replay one case from the held, training-ineligible registry."""
    return family_case(
        registry_index,
        sample_index,
        complexity,
        registry_namespace=SUPPLEMENTAL_REGISTRY_NAMESPACE,
    )


def _main() -> int:
    if sys.argv[1:] != ["--validate-batch"]:
        raise SystemExit("usage: strict_c_family_authority.py --validate-batch")
    request = json.load(sys.stdin)
    print(json.dumps(_validate_batch(request), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
