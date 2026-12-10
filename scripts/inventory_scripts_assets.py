#!/usr/bin/env python3
"""Inventory every filesystem asset below the repository scripts directory."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Iterable

SCHEMA_VERSION = 1
CHUNK = 1024 * 1024
CATEGORY_ORDER = (
    "core", "generation", "dedupe/catalog", "validation/admission",
    "audit", "packaging/reporting", "operations", "crypto", "support", "tests",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_status(root: Path, relative: str) -> str:
    try:
        result = subprocess.run(
            ["git", "status", "--short", "--untracked-files=all", "--", relative],
            cwd=root, text=True, capture_output=True, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    line = result.stdout.strip().splitlines()
    if not line:
        return "tracked"
    code = line[0][:2]
    if code == "??":
        return "untracked"
    return "modified"


def _kind(path: Path, mode: str) -> str:
    name = path.name.lower()
    suffix = path.suffix.lower()
    if mode == "symlink":
        return "symlink"
    if name in {"readme", "runbook.md"} or suffix in {".md", ".rst", ".txt"}:
        return "documentation"
    if name in {"__pycache__", ".pytest_cache"} or suffix in {".pyc", ".pyo"}:
        return "cache"
    if name.startswith("test_") or name.endswith("_test.py") or "/tests/" in path.as_posix():
        return "test"
    if suffix == ".py":
        return "python"
    if suffix in {".js", ".mjs", ".cjs"}:
        return "javascript"
    if suffix in {".sh", ".bash", ".zsh"}:
        return "shell"
    if suffix in {".json", ".jsonl", ".yaml", ".yml", ".toml", ".ini", ".conf"}:
        return "configuration/data"
    if suffix in {".patch", ".diff"}:
        return "patch"
    if "/vendor/" in path.as_posix() or path.parts[:1] == ("vendor",):
        return "vendored"
    if suffix in {".log", ".sqlite", ".sqlite3", ".db"}:
        return "generated/artifact"
    return "binary/other"


def _category(path: Path) -> str:
    """Return the stable workflow category used by the scripts index."""
    parts = path.parts
    name = path.name
    if parts and parts[0] in {"audits", "explore"} or name.startswith("audit"):
        return "audit"
    if parts and parts[0] in {"hooks", "systemd", "config", "swan_fleet_startup_hook"}:
        return "operations"
    if parts and parts[0] in {"vendor", "containers"}:
        return "support"
    if parts and parts[0] in {"crypto"}:
        return "crypto"
    if parts and parts[0] in {"composition", "masked_composition", "phase2_families_pkg",
                               "supplemental_families_pkg", "topic_families"}:
        return "generation"
    if any(token in name for token in ("admit", "judge", "teacher", "holdout", "check_", "validate_")):
        return "validation/admission"
    if name.startswith(("generate_", "family_", "candidate_", "all_families")):
        return "generation"
    if "dedupe" in name or "merge" in name or "catalog" in name:
        return "dedupe/catalog"
    if name.startswith(("build_", "consolidate_", "export_", "materialize_")):
        return "packaging/reporting"
    if parts and parts[0] == "tests" or name.startswith("test_"):
        return "tests"
    return "core"


def _iter_assets(root: Path) -> Iterable[Path]:
    for directory, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames.sort()
        filenames.sort()
        for name in filenames:
            yield Path(directory) / name
        for name in dirnames:
            candidate = Path(directory) / name
            if candidate.is_symlink():
                yield candidate


def build_inventory(repo: Path, scripts: Path) -> dict:
    repo = repo.resolve(strict=True)
    scripts = scripts.resolve(strict=True)
    if not scripts.is_dir() or repo not in scripts.parents:
        raise ValueError("scripts must be a directory below the repository root")
    assets = []
    errors = []
    for path in _iter_assets(scripts):
        relative = path.relative_to(repo).as_posix()
        try:
            if path.is_symlink():
                record = {"path": relative, "kind": "symlink", "category": _category(path.relative_to(scripts)),
                          "target": os.readlink(path)}
                record["git_status"] = _git_status(repo, relative)
            else:
                stat = path.stat()
                record = {
                    "path": relative,
                    "kind": _kind(path.relative_to(scripts), "file"),
                    "category": _category(path.relative_to(scripts)),
                    "bytes": stat.st_size,
                    "mode": stat.st_mode & 0o777,
                    "sha256": _sha256(path),
                    "git_status": _git_status(repo, relative),
                }
            assets.append(record)
        except (OSError, ValueError) as exc:
            errors.append({"path": relative, "error": f"{type(exc).__name__}: {exc}"})
    assets.sort(key=lambda item: item["path"])
    by_hash: dict[str, list[str]] = {}
    for item in assets:
        if "sha256" in item:
            by_hash.setdefault(item["sha256"], []).append(item["path"])
    duplicates = [sorted(paths) for paths in by_hash.values() if len(paths) > 1]
    counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    for item in assets:
        counts[item["kind"]] = counts.get(item["kind"], 0) + 1
        category_counts[item["category"]] = category_counts.get(item["category"], 0) + 1
    return {
        "schema_version": SCHEMA_VERSION,
        "repository": str(repo),
        "root": str(scripts),
        "asset_count": len(assets),
        "durable_asset_count": sum(item["kind"] not in {"cache", "generated/artifact"}
                                   for item in assets),
        "error_count": len(errors),
        "counts_by_kind": dict(sorted(counts.items())),
        "counts_by_category": dict(sorted(category_counts.items())),
        "workflow_order": list(CATEGORY_ORDER),
        "exact_duplicate_groups": duplicates,
        "errors": errors,
        "assets": assets,
    }


def render_markdown(inventory: dict) -> str:
    lines = ["# Scripts asset catalog", "", f"- Root: `{inventory['root']}`",
             f"- Assets: {inventory['asset_count']}",
             f"- Durable assets: {inventory['durable_asset_count']}",
             f"- Errors: {inventory['error_count']}", "",
             "## Counts by category", "", "| Category | Count |", "|---|---:|"]
    lines.extend(f"| `{category}` | {count} |" for category, count in inventory["counts_by_category"].items())
    lines += ["", "## Counts by kind", "", "| Kind | Count |", "|---|---:|"]
    lines.extend(f"| `{kind}` | {count} |" for kind, count in inventory["counts_by_kind"].items())
    lines += ["", "## Exact duplicate groups", ""]
    groups = inventory["exact_duplicate_groups"]
    if not groups:
        lines.append("No exact duplicate groups found.")
    else:
        for group in groups:
            lines.append("- " + ", ".join(f"`{path}`" for path in group))
    lines += ["", "## Asset index", "", "| Category | Path | Kind | Bytes | Git status |", "|---|---|---|---:|---|"]
    category_rank = {category: index for index, category in enumerate(CATEGORY_ORDER)}
    ordered = sorted(inventory["assets"],
                     key=lambda item: (category_rank.get(item["category"], len(CATEGORY_ORDER)),
                                       item["path"]))
    for item in ordered:
        lines.append(f"| `{item['category']}` | `{item['path']}` | `{item['kind']}` | {item.get('bytes', '')} | {item['git_status']} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--scripts", type=Path)
    parser.add_argument("--json", type=Path, required=True)
    parser.add_argument("--markdown", type=Path, required=True)
    parser.add_argument("--durable-only", action="store_true",
                        help="omit cache and generated artifacts from the emitted catalog")
    args = parser.parse_args()
    repo = args.repo.resolve()
    scripts = (args.scripts or repo / "scripts").resolve()
    inventory = build_inventory(repo, scripts)
    if args.durable_only:
        inventory["assets"] = [item for item in inventory["assets"]
                                if item["kind"] not in {"cache", "generated/artifact"}]
        inventory["asset_count"] = len(inventory["assets"])
        inventory["durable_asset_count"] = len(inventory["assets"])
        inventory["error_count"] = len(inventory["errors"])
        inventory["counts_by_kind"] = {kind: sum(item["kind"] == kind for item in inventory["assets"])
                                        for kind in sorted({item["kind"] for item in inventory["assets"]})}
        inventory["counts_by_category"] = {category: sum(item["category"] == category for item in inventory["assets"])
                                            for category in sorted({item["category"] for item in inventory["assets"]})}
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.markdown.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    args.markdown.write_text(render_markdown(inventory), encoding="utf-8")
    print(json.dumps({k: inventory[k] for k in ("asset_count", "error_count", "counts_by_kind")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
