#!/usr/bin/env python3
"""Reject staged Python importers that depend on unstaged repo modules.

The check reads importer source from Git's index, not from the worktree.  This
closes the ``git commit -am`` failure mode where a modified tracked entry point
is committed while a newly-created module that it imports remains untracked.
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path, PurePosixPath


def _git(root: Path, *args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        capture_output=True,
    )
    if check and result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout


def staged_python_paths(root: Path) -> list[str]:
    output = _git(
        root,
        "diff",
        "--cached",
        "--name-only",
        "--diff-filter=ACMR",
        "--",
        "*.py",
    )
    return [line for line in output.splitlines() if line]


def untracked_python_paths(root: Path) -> list[str]:
    output = _git(
        root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        "*.py",
    )
    return [line for line in output.splitlines() if line]


def staged_source(root: Path, path: str) -> str:
    return _git(root, "show", f":{path}")


def _literal_module_references(tree: ast.AST) -> set[str]:
    """Collect static and literal dynamic module references from one AST."""
    references: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            references.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                references.add(node.module)
                references.update(
                    f"{node.module}.{alias.name}" for alias in node.names
                    if alias.name != "*"
                )
            else:
                references.update(alias.name for alias in node.names)
        elif isinstance(node, ast.Call) and node.args:
            function = node.func
            dynamic_import = (
                isinstance(function, ast.Attribute)
                and function.attr in {"import_module", "spec_from_file_location"}
            ) or (
                isinstance(function, ast.Name)
                and function.id in {"__import__", "import_module"}
            )
            if dynamic_import:
                for argument in node.args[:2]:
                    if isinstance(argument, ast.Constant) and isinstance(
                        argument.value, str
                    ):
                        references.add(argument.value)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Canonical-path loaders often spell dependencies as "module.py"
            # inside os.path.join calls instead of importing them directly.
            value = node.value.replace("\\", "/")
            if value.endswith(".py") and "/" not in value:
                references.add(value[:-3])
    return references


def module_aliases(path: str) -> set[str]:
    pure = PurePosixPath(path)
    without_suffix = pure.with_suffix("")
    parts = without_suffix.parts
    aliases = {without_suffix.name, ".".join(parts)}
    if pure.name == "__init__.py" and parts[:-1]:
        aliases.add(".".join(parts[:-1]))
    # A script may add any enclosing component to sys.path.  Register each
    # suffix so ``from checkpoint_metadata`` and ``from src.foo`` both bind.
    for index in range(len(parts)):
        suffix = parts[index:]
        if suffix and suffix[-1] != "__init__":
            aliases.add(".".join(suffix))
    return aliases


def dependency_matches(reference: str, dependency_path: str) -> bool:
    normalized = reference.strip(".")
    if normalized.endswith(".py"):
        normalized = normalized[:-3]
    for alias in module_aliases(dependency_path):
        if normalized == alias or normalized.startswith(f"{alias}."):
            return True
        if alias.startswith(f"{normalized}."):
            return True
    return False


def find_unstaged_dependencies(
    importer_source: str,
    untracked_paths: list[str],
) -> list[str]:
    tree = ast.parse(importer_source)
    references = _literal_module_references(tree)
    return sorted({
        path
        for path in untracked_paths
        if any(dependency_matches(reference, path) for reference in references)
    })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    try:
        importers = staged_python_paths(root)
        untracked = untracked_python_paths(root)
        violations: list[tuple[str, list[str]]] = []
        for importer in importers:
            try:
                source = staged_source(root, importer)
                dependencies = find_unstaged_dependencies(source, untracked)
            except (RuntimeError, SyntaxError) as exc:
                print(f"ERROR could not audit staged importer {importer}: {exc}")
                return 1
            if dependencies:
                violations.append((importer, dependencies))
    except RuntimeError as exc:
        print(f"ERROR staged-import guard failed closed: {exc}")
        return 1

    if violations:
        print("ERROR staged Python files import untracked repo modules:")
        for importer, dependencies in violations:
            print(f"  {importer}")
            for dependency in dependencies:
                print(f"    -> {dependency} (untracked and not staged)")
        print("Stage the dependencies with the importers; do not use commit -am.")
        return 1
    print(f"staged-import guard ok ({len(importers)} staged Python files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
