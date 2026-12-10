"""Deterministic local-Python import closure for source-bound artifacts."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import stat
from typing import Any, Iterable, Mapping


SOURCE_BINDING_PROFILE = "python-import-closure-v1"
AXIS_B_STATIC_ENTRY_PATHS = (
    "scripts/materialize_axis_b_corpus.py",
    "scripts/mutation_library.py",
    "scripts/sample_test_entry.py",
    "gem_pipeline/train_evolved_weights.py",
    "gem_pipeline/tokenizer.py",
    "gem_pipeline/reasoning_envelope.py",
    "strict_c_pipeline/src/generation/converter.py",
    "strict_c_pipeline/src/verification/engine.py",
)


def canonical_axis_b_tasks(
    tasks: Iterable[Iterable[int]],
) -> tuple[tuple[int, int, int], ...]:
    """Validate and deterministically order requested Axis-B task identities."""
    parsed: list[tuple[int, int, int]] = []
    for index, raw_task in enumerate(tasks):
        if isinstance(raw_task, (str, bytes)):
            raise ValueError(f"Axis-B task {index} must be a three-integer sequence")
        values = tuple(raw_task)
        if len(values) != 3 or any(
                isinstance(value, bool) or not isinstance(value, int) or value < 0
                for value in values):
            raise ValueError(f"Axis-B task {index} must be a three-integer sequence")
        topic, sample_index, tier = values
        if tier > 3:
            raise ValueError(f"Axis-B task {index} tier must be in 0..3")
        parsed.append((topic, sample_index, tier))
    if not parsed:
        raise ValueError("Axis-B task scope must not be empty")
    if len(set(parsed)) != len(parsed):
        raise ValueError("Axis-B task scope contains duplicate tasks")
    return tuple(sorted(parsed))


def axis_b_scope_tasks(scope: Mapping[str, Any]) -> tuple[tuple[int, int, int], ...]:
    """Parse the exact canonical Axis-B requested-task scope."""
    if set(scope) != {"tasks", "task_count"}:
        raise ValueError("Axis-B task scope has noncanonical keys")
    raw_tasks = scope.get("tasks")
    if not isinstance(raw_tasks, list) or any(
            not isinstance(task, list) for task in raw_tasks):
        raise ValueError("Axis-B task scope tasks must be a JSON array of arrays")
    task_count = scope.get("task_count")
    if isinstance(task_count, bool) or not isinstance(task_count, int) \
            or task_count != len(raw_tasks):
        raise ValueError("Axis-B task scope count is stale or noncanonical")
    tasks = canonical_axis_b_tasks(raw_tasks)
    if [list(task) for task in tasks] != raw_tasks:
        raise ValueError("Axis-B task scope is not canonically ordered")
    return tasks


@dataclass(frozen=True)
class _ModuleSource:
    path: Path
    module: str
    root_name: str
    root: Path
    is_package: bool


def _module_sources(repo_root: Path) -> tuple[
    dict[Path, _ModuleSource], dict[str, tuple[_ModuleSource, ...]],
]:
    roots = (
        ("scripts", repo_root / "scripts"),
        ("strict_c", repo_root / "strict_c_pipeline"),
        ("gem", repo_root / "gem_pipeline"),
    )
    by_path: dict[Path, _ModuleSource] = {}
    by_module_lists: dict[str, list[_ModuleSource]] = {}
    for root_name, root in roots:
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*.py")):
            if "__pycache__" in path.parts:
                continue
            lexical = path.absolute()
            relative = lexical.relative_to(root)
            parts = list(relative.with_suffix("").parts)
            is_package = parts[-1] == "__init__"
            if is_package:
                parts.pop()
            if not parts:
                continue
            module = ".".join(parts)
            source = _ModuleSource(
                path=lexical,
                module=module,
                root_name=root_name,
                root=root,
                is_package=is_package,
            )
            by_path[lexical] = source
            by_module_lists.setdefault(module, []).append(source)
    by_module = {
        module: tuple(sources)
        for module, sources in by_module_lists.items()
    }
    return by_path, by_module


def _require_canonical_source_file(repo_root: Path, path: Path) -> None:
    root = repo_root.resolve()
    lexical = path.absolute()
    try:
        lexical.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"bound Python source escapes repository: {path}") from exc
    try:
        metadata = os.lstat(lexical)
    except OSError as exc:
        raise ValueError(f"cannot inspect bound Python source: {path}") from exc
    if not stat.S_ISREG(metadata.st_mode) or lexical.resolve(strict=False) != lexical:
        raise ValueError(
            f"bound Python source must be a regular non-symlink file: {path}")
    if metadata.st_nlink != 1:
        raise ValueError(f"bound Python source must be singly linked: {path}")


def _resolve_module(
    module: str,
    root_name: str,
    by_module: dict[str, tuple[_ModuleSource, ...]],
) -> _ModuleSource | None:
    candidates = by_module.get(module, ())
    for candidate in candidates:
        if candidate.root_name == root_name:
            return candidate
    return candidates[0] if candidates else None


def _relative_base(source: _ModuleSource, node: ast.ImportFrom) -> str:
    package = source.module if source.is_package else source.module.rpartition(".")[0]
    parts = package.split(".") if package else []
    if node.level > 1:
        remove = node.level - 1
        if remove > len(parts):
            return ""
        parts = parts[:-remove]
    if node.module:
        parts.extend(node.module.split("."))
    return ".".join(parts)


def _import_targets(source: _ModuleSource) -> tuple[str, ...]:
    try:
        tree = ast.parse(source.path.read_text(encoding="utf-8"),
                         filename=str(source.path))
    except (OSError, UnicodeError, SyntaxError) as exc:
        raise ValueError(f"cannot parse bound Python source: {source.path}") from exc
    targets: set[str] = set()
    pending: list[ast.AST] = [tree]
    while pending:
        node = pending.pop()
        # Static imports are statements, never expression descendants. Keep
        # all other nodes (including handlers and match cases) in the walk.
        pending.extend(child for child in ast.iter_child_nodes(node)
                       if not isinstance(child, ast.expr))
        if isinstance(node, ast.Import):
            targets.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = _relative_base(source, node) if node.level else (node.module or "")
            if base:
                targets.add(base)
            for alias in node.names:
                if alias.name != "*":
                    targets.add(".".join(part for part in (base, alias.name) if part))
    return tuple(sorted(targets))


def _package_initializers(source: _ModuleSource) -> Iterable[Path]:
    parent = source.path.parent
    while parent != source.root.parent and parent != source.root:
        initializer = parent / "__init__.py"
        if initializer.is_file():
            yield initializer.absolute()
        parent = parent.parent
    root_initializer = source.root / "__init__.py"
    if root_initializer.is_file():
        yield root_initializer.absolute()


def resolve_python_source_closure(
    repo_root: str | Path,
    entry_paths: Iterable[str | Path],
) -> tuple[Path, ...]:
    """Return local Python files reachable through static imports.

    Dynamic imports remain explicit entry points at the call site. Resolution
    prefers the importing component when top-level module names collide, then
    falls back across the repository's scripts, strict-C, and GEM roots.
    Package initializers are load-bearing and join the closure automatically.
    """
    root = Path(repo_root).resolve()
    by_path, by_module = _module_sources(root)
    pending: list[_ModuleSource] = []
    for raw_path in entry_paths:
        path = (root / raw_path).absolute() if not Path(raw_path).is_absolute() \
            else Path(raw_path).absolute()
        source = by_path.get(path)
        if source is None:
            raise ValueError(f"Python source entry is outside local roots: {path}")
        pending.append(source)
    if not pending:
        raise ValueError("Python source closure requires at least one entry")

    selected: dict[Path, _ModuleSource] = {}
    while pending:
        source = pending.pop()
        if source.path in selected:
            continue
        _require_canonical_source_file(root, source.path)
        selected[source.path] = source
        for initializer in _package_initializers(source):
            package_source = by_path.get(initializer)
            if package_source is not None and package_source.path not in selected:
                pending.append(package_source)
        for target in _import_targets(source):
            dependency = _resolve_module(target, source.root_name, by_module)
            if dependency is not None and dependency.path not in selected:
                pending.append(dependency)
    return tuple(sorted(selected))


def axis_b_source_paths(
    repo_root: str | Path,
    topics: Iterable[int],
) -> tuple[Path, ...]:
    """Return the exact validated source paths in the Axis-B closure."""
    root = Path(repo_root).resolve()
    return resolve_python_source_closure(
        root, axis_b_source_entry_paths(topics))


def axis_b_source_entry_paths(topics: Iterable[int]) -> tuple[Path, ...]:
    """Return the canonical static and dynamic Axis-B closure roots."""
    canonical_topics: set[int] = set()
    for topic in topics:
        if isinstance(topic, bool) or not isinstance(topic, int) or topic < 0:
            raise ValueError("Axis-B source closure topics must be nonnegative integers")
        canonical_topics.add(topic)
    if not canonical_topics:
        raise ValueError("Axis-B source closure requires at least one topic")
    return tuple(Path(value) for value in (
        *AXIS_B_STATIC_ENTRY_PATHS,
        *(f"scripts/topic_families/family_topic_{topic}.py"
          for topic in sorted(canonical_topics)),
    ))


def axis_b_source_bindings(
    repo_root: str | Path,
    topics: Iterable[int],
) -> dict[str, Any]:
    """Recompute the exact deterministic Axis-B source binding object."""
    root = Path(repo_root).resolve()
    paths = axis_b_source_paths(root, topics)
    files = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in paths
    }
    canonical = json.dumps(
        files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "profile": SOURCE_BINDING_PROFILE,
        "files": files,
        "aggregate_sha256": hashlib.sha256(canonical).hexdigest(),
    }


def validate_axis_b_source_bindings(
    repo_root: str | Path,
    topics: Iterable[int],
    bindings: Mapping[str, Any],
) -> dict[str, Any]:
    """Require a declared binding to equal the current canonical closure."""
    if bindings.get("profile") != SOURCE_BINDING_PROFILE:
        raise ValueError("Axis-B source-binding profile is stale")
    if set(bindings) != {"profile", "files", "aggregate_sha256"}:
        raise ValueError("Axis-B source bindings have noncanonical keys")
    declared_files = bindings.get("files")
    if not isinstance(declared_files, Mapping) or not declared_files:
        raise ValueError("Axis-B source bindings are empty or malformed")
    expected = axis_b_source_bindings(repo_root, topics)
    expected_files = expected["files"]
    if set(declared_files) != set(expected_files):
        raise ValueError(
            "Axis-B source file set is not the exact deterministic closure")
    for relative, actual_sha256 in expected_files.items():
        declared_sha256 = declared_files.get(relative)
        if not isinstance(declared_sha256, str) \
                or declared_sha256 != actual_sha256:
            raise ValueError(f"Axis-B source digest is stale: {relative}")
    if bindings.get("aggregate_sha256") != expected["aggregate_sha256"]:
        raise ValueError("Axis-B source aggregate is stale")
    return expected
