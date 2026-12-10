"""Build a bounded source-only reference pack for a generation teacher.

This is inspection material, not permission to execute scripts or read corpora.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def resource_paths(root: Path, domain: str) -> list[Path]:
    """Select domain skills, generator code, schemas and validator interfaces."""
    pipelines = {"english": "english_meaning_pipeline", "strict_c": "strict_c_pipeline"}
    pipeline = pipelines[domain]
    paths = list((root / pipeline / "src").rglob("*.py"))
    paths += list((root / "docs/reference/teacher_skills").glob(
        ("english-*" if domain == "english" else "strict-c-*") + "/SKILL.md"))
    names = (["generate_english_candidates.py"] if domain == "english" else
             ["generate_candidates.py", "all_families.py", "candidate_families.py",
              "supplemental_families.py", "phase2_families.py"])
    paths += [root / "scripts" / name for name in names]
    if domain == "english":
        paths.append(root / pipeline / "scripts/english_families.py")
    paths += list((root / pipeline).glob("*schema*.json"))
    return sorted(set(paths))


def stage_resources(root: Path, domain: str, destination: Path) -> dict:
    """Copy inspected text bytes into a fresh private directory; return hashes."""
    root = root.resolve(strict=True)
    held = []
    total = 0
    for path in resource_paths(root, domain):
        relative = path.relative_to(root)
        if path.is_symlink() or path.resolve(strict=True) != path:
            raise ValueError("Reference symlinks are not supported")
        data = path.read_bytes()
        data.decode("utf-8")
        total += len(data)
        if len(data) > 2 * 1024 * 1024 or total > 16 * 1024 * 1024:
            raise ValueError("Reference pack exceeds source budget")
        held.append((relative, data))
    destination.mkdir(mode=0o700, parents=False, exist_ok=False)
    manifest = {"domain": domain, "scope": "source_reference_only", "files": {}}
    for relative, data in held:
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        target.chmod(0o400)
        manifest["files"][str(relative)] = hashlib.sha256(data).hexdigest()
    index = destination / "MANIFEST.json"
    index.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    index.chmod(0o400)
    return manifest
