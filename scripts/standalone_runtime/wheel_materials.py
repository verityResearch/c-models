#!/usr/bin/env python3
"""Inventory embedded wheel notices and SBOMs without extraction or execution.

Successful inspection is not license clearance. Review findings and retain the
original wheels; filenames and declarations cannot prove notice completeness.
"""

from __future__ import annotations

import argparse
import csv
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import stat
from typing import Any
from zipfile import ZipFile, ZipInfo

from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


MAX_MEMBER_BYTES = 4 * 1024 * 1024
MAX_MATERIAL_BYTES = 32 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 100_000
NOTICE_WORDS = ("license", "licence", "notice", "copying", "copyright", "authors")


def _check_path(path: str) -> None:
    if (not path or "\\" in path or ":" in path
            or any(ord(char) < 32 for char in path)
            or any(part in ("", ".", "..") for part in path.split("/"))):
        raise ValueError(f"unsafe path: {path!r}")


def _read_member(archive: ZipFile, info: ZipInfo) -> bytes:
    if info.file_size > MAX_MEMBER_BYTES:
        raise ValueError(f"member size limit: {info.filename}")
    with archive.open(info) as handle:
        data = handle.read(MAX_MEMBER_BYTES + 1)
    if len(data) > MAX_MEMBER_BYTES or len(data) != info.file_size:
        raise ValueError(f"member size limit or mismatch: {info.filename}")
    return data


def _inspect_wheel(path: Path, expected: dict[str, str]) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"wheel must be a regular file: {path.name}")
    expected_size = int(expected["bytes"])
    expected_hash = expected["sha256"]
    wheel_name, wheel_version, _, _ = parse_wheel_filename(path.name)
    with path.open("rb") as handle:
        if handle.seek(0, 2) != expected_size:
            raise ValueError(f"wheel size mismatch: {path.name}")
        handle.seek(0)
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"wheel hash mismatch: {path.name}")
        handle.seek(0)
        with ZipFile(handle) as archive:
            infos = archive.infolist()
            if len(infos) > MAX_ARCHIVE_MEMBERS:
                raise ValueError("archive member count limit")
            names = set()
            files = {}
            for info in infos:
                name = info.filename.removesuffix("/")
                _check_path(name)
                if info.orig_filename != info.filename or name in names:
                    raise ValueError(f"truncated or duplicate archive path: {name}")
                names.add(name)
                kind = stat.S_IFMT(info.external_attr >> 16)
                if kind not in (0, stat.S_IFREG, stat.S_IFDIR):
                    raise ValueError(f"unsupported member type: {name}")
                if info.is_dir() != (kind == stat.S_IFDIR) and kind != 0:
                    raise ValueError(f"inconsistent member type: {name}")
                if not info.is_dir():
                    files[name] = info
            metadata_names = [name for name in files if len(name.split("/")) == 2
                              and name.endswith(".dist-info/METADATA")]
            if len(metadata_names) != 1:
                raise ValueError("expected exactly one top-level METADATA")
            metadata_path = metadata_names[0]
            dist_info = metadata_path.split("/")[0]
            metadata_bytes = _read_member(archive, files[metadata_path])
            metadata = BytesParser().parsebytes(metadata_bytes)
            for key in ("Metadata-Version", "Name", "Version"):
                if len(metadata.get_all(key, [])) != 1:
                    raise ValueError(f"missing or duplicate metadata field: {key}")
            metadata_version = str(metadata["Metadata-Version"])
            if metadata_version not in ("1.0", "1.1", "1.2", "2.1", "2.2", "2.3", "2.4", "2.5", "2.6"):
                raise ValueError(f"unsupported metadata version: {metadata_version}")
            name = str(metadata["Name"])
            version = str(metadata["Version"])
            if canonicalize_name(name) != wheel_name or Version(version) != wheel_version:
                raise ValueError("metadata name/version differs from wheel filename")
            declared = [str(value) for value in metadata.get_all("License-File", [])]
            selected = {metadata_path: {"metadata"}}
            findings = []
            # Modern declarations have an exact licenses/ root. Older wheels
            # used both layouts; matching those is diagnostic compatibility only.
            for declaration in declared:
                _check_path(declaration)
                candidates = [f"{dist_info}/licenses/{declaration}"]
                if Version(metadata_version) < Version("2.4"):
                    candidates.append(f"{dist_info}/{declaration}")
                matches = [candidate for candidate in candidates if candidate in files]
                if not matches:
                    findings.append(f"missing_declared_license_file: {declaration}")
                for match in matches:
                    selected.setdefault(match, set()).add("declared_license")
            for member in files:
                basename = member.rsplit("/", 1)[-1].lower()
                if any(word in basename for word in NOTICE_WORDS) or member.startswith(f"{dist_info}/licenses/"):
                    selected.setdefault(member, set()).add("notice_candidate")
                if member.startswith(f"{dist_info}/sboms/"):
                    selected.setdefault(member, set()).add("embedded_sbom")
            if not any(reasons & {"declared_license", "notice_candidate"} for reasons in selected.values()):
                findings.append("no_license_materials_found")
            if sum(files[member].file_size for member in selected) > MAX_MATERIAL_BYTES:
                raise ValueError("aggregate material size limit")
            materials = []
            for member, reasons in sorted(selected.items()):
                data = metadata_bytes if member == metadata_path else _read_member(archive, files[member])
                materials.append({"path": member, "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest(), "reasons": sorted(reasons)})
        handle.seek(0)
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_hash:
            raise ValueError(f"wheel changed during inspection: {path.name}")
    return {"filename": path.name, "bytes": expected_size, "sha256": expected_hash,
            "name": name, "version": version, "metadata_version": metadata_version,
            "license_expression": str(metadata["License-Expression"]) if metadata["License-Expression"] else None,
            "legacy_license_field_present": metadata["License"] is not None,
            "license_classifiers": [str(value) for value in metadata.get_all("Classifier", [])
                                    if str(value).startswith("License ::")],
            "declared_license_files": declared, "materials": materials,
            "review_findings": sorted(findings)}


def inspect_wheelhouse(inventory: Path, wheelhouse: Path) -> dict[str, Any]:
    """Bind discovered materials to an exact TSV and unchanged wheel bytes.

    Does not extract, install, import, modify or approve the input artifacts.
    Missing notices are findings in the report, not inspection errors.
    """
    raw = inventory.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8")), delimiter="\t")
    if reader.fieldnames != ["filename", "bytes", "sha256"]:
        raise ValueError("invalid inventory columns")
    rows = list(reader)
    filenames = set()
    for row in rows:
        filename = row["filename"]
        if not isinstance(filename, str):
            raise ValueError("missing inventory filename")
        _check_path(filename)
        if ("/" in filename or not filename.endswith(".whl") or filename in filenames
                or None in row or not re.fullmatch(r"[1-9][0-9]*", row["bytes"] or "")
                or not re.fullmatch(r"[0-9a-f]{64}", row["sha256"] or "")):
            raise ValueError("invalid or duplicate inventory row")
        filenames.add(filename)
    if (not rows or wheelhouse.is_symlink() or not wheelhouse.is_dir()
            or {path.name for path in wheelhouse.iterdir()} != filenames):
        raise ValueError("wheelhouse differs from inventory")
    return {"schema_version": 1, "license_clearance": False, "manual_review_required": True,
            "inventory_sha256": hashlib.sha256(raw).hexdigest(),
            "wheels": [_inspect_wheel(wheelhouse / row["filename"], row)
                       for row in sorted(rows, key=lambda row: row["filename"])]}


def main() -> None:
    """Print a deterministic inventory; leave inputs and delivery state untouched."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--wheelhouse", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(inspect_wheelhouse(args.inventory, args.wheelhouse), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
