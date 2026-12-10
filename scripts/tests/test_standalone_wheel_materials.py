"""Wheel inspection is read-only evidence, never licensing approval."""

import csv
import hashlib
import json
import stat
from zipfile import ZipFile, ZipInfo

import pytest

from standalone_runtime import wheel_materials as subject


WHEEL = "example-1.0-py3-none-any.whl"
DIST = "example-1.0.dist-info"


def fixture_payload(tmp_path, *, metadata=None, members=()):
    wheelhouse = tmp_path / "wheels"
    wheelhouse.mkdir()
    wheel = wheelhouse / WHEEL
    if metadata is None:
        metadata = "Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(f"{DIST}/METADATA", metadata)
        for name, data in members:
            archive.writestr(name, data)
    inventory = tmp_path / "inventory.tsv"
    with inventory.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(["filename", "bytes", "sha256"])
        writer.writerow([WHEEL, wheel.stat().st_size, hashlib.sha256(wheel.read_bytes()).hexdigest()])
    return inventory, wheelhouse


def test_declared_vendored_and_sbom_materials_are_bound_without_extraction(tmp_path):
    metadata = ("Metadata-Version: 2.4\nName: example\nVersion: 1.0\n"
                "License-Expression: MIT\nLicense-File: AUTHORS\n")
    members = [(f"{DIST}/licenses/AUTHORS", b"contributors"),
               ("example/_vendor/part/LICENCE.txt", b"vendor notice"),
               (f"{DIST}/sboms/component.json", b'{"components": []}'),
               ("example/_vendor/nested-2.dist-info/METADATA", b"nested metadata"),
               ("example/__init__.py", b"raise AssertionError('must never import')")]
    inventory, wheelhouse = fixture_payload(tmp_path, metadata=metadata, members=members)
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    result = subject.inspect_wheelhouse(inventory, wheelhouse)
    assert result == subject.inspect_wheelhouse(inventory, wheelhouse)
    assert json.loads(json.dumps(result)) == result
    assert result["license_clearance"] is False
    assert result["inventory_sha256"] == hashlib.sha256(inventory.read_bytes()).hexdigest()
    row = result["wheels"][0]
    assert row["name"] == "example" and row["version"] == "1.0"
    assert row["license_expression"] == "MIT"
    assert row["declared_license_files"] == ["AUTHORS"]
    assert row["review_findings"] == []
    selected = {entry["path"]: entry for entry in row["materials"]}
    expected = members[:3] + [(f"{DIST}/METADATA", metadata.encode())]
    assert set(selected) == {name for name, _ in expected}
    for name, data in expected:
        assert selected[name]["sha256"] == hashlib.sha256(data).hexdigest()
        assert selected[name]["bytes"] == len(data)
    assert sorted(str(p) for p in tmp_path.rglob("*")) == before


@pytest.mark.parametrize("version,prefix", [("2.1", ""), ("2.3", "licenses/"), ("2.4", "licenses/")])
def test_legacy_and_current_declared_paths(tmp_path, version, prefix):
    metadata = (f"Metadata-Version: {version}\nName: example\nVersion: 1.0\n"
                "License-File: COPYING\n")
    args = fixture_payload(tmp_path, metadata=metadata, members=[(f"{DIST}/{prefix}COPYING", b"notice")])
    assert subject.inspect_wheelhouse(*args)["wheels"][0]["review_findings"] == []

def test_missing_notice_and_unresolved_declaration_remain_visible(tmp_path):
    args = fixture_payload(tmp_path, metadata="Metadata-Version: 2.4\nName: example\nVersion: 1.0\nLicense-File: missing\n")
    findings = subject.inspect_wheelhouse(*args)["wheels"][0]["review_findings"]
    assert "no_license_materials_found" in findings
    assert "missing_declared_license_file: missing" in findings

def test_modern_metadata_does_not_inherit_legacy_path_fallback(tmp_path):
    args = fixture_payload(tmp_path, metadata="Metadata-Version: 2.4\nName: example\nVersion: 1.0\nLicense-File: LICENSE\n",
                           members=[(f"{DIST}/LICENSE", b"legacy location")])
    findings = subject.inspect_wheelhouse(*args)["wheels"][0]["review_findings"]
    assert findings == ["missing_declared_license_file: LICENSE"]

@pytest.mark.parametrize("change", ["hash", "size", "missing", "symlink", "extra", "duplicate_row", "unsafe_row"])
def test_inventory_or_payload_mismatch_rejects(tmp_path, change):
    inventory, wheelhouse = fixture_payload(tmp_path)
    wheel = wheelhouse / WHEEL
    if change == "hash":
        wheel.write_bytes(wheel.read_bytes().replace(b"example", b"changed"))
    elif change == "size":
        wheel.write_bytes(wheel.read_bytes() + b"x")
    elif change == "missing":
        wheel.unlink()
    elif change == "symlink":
        target = tmp_path / "saved.whl"
        wheel.rename(target)
        wheel.symlink_to(target)
    elif change == "extra":
        (wheelhouse / "unlisted.whl").write_bytes(b"extra")
    elif change == "duplicate_row":
        inventory.write_text(inventory.read_text() + inventory.read_text().splitlines(True)[1])
    else:
        inventory.write_text(inventory.read_text().replace(WHEEL, "../" + WHEEL))
    with pytest.raises(ValueError):
        subject.inspect_wheelhouse(inventory, wheelhouse)

@pytest.mark.parametrize("path", ["../LICENSE", "/LICENSE", "a/../LICENSE", "a//LICENSE", "a/./LICENSE", "a\\LICENSE", "C:/LICENSE"])
def test_unsafe_archive_paths_reject(tmp_path, path):
    with pytest.raises(ValueError, match="path"):
        subject.inspect_wheelhouse(*fixture_payload(tmp_path, members=[(path, b"notice")]))

def test_duplicate_zip_member_rejects(tmp_path):
    with pytest.warns(UserWarning, match="Duplicate name"):
        args = fixture_payload(tmp_path, members=[(f"{DIST}/LICENSE", b"one"), (f"{DIST}/LICENSE", b"two")])
    with pytest.raises(ValueError, match="duplicate"):
        subject.inspect_wheelhouse(*args)

def test_symlink_member_rejects(tmp_path):
    info = ZipInfo(f"{DIST}/LICENSE")
    info.create_system = 3
    info.external_attr = (stat.S_IFLNK | 0o777) << 16
    with pytest.raises(ValueError, match="member type"):
        subject.inspect_wheelhouse(*fixture_payload(tmp_path, members=[(info, b"../../secret")]))

@pytest.mark.parametrize("metadata", ["Name: example\nVersion: 1.0\n", "Metadata-Version: 3.0\nName: example\nVersion: 1.0\n",
    "Metadata-Version: 2.4\nName: wrong\nVersion: 1.0\n", "Metadata-Version: 2.4\nName: example\nVersion: 2.0\n",
    "Metadata-Version: 2.4\nName: example\nName: example\nVersion: 1.0\n",
    "Metadata-Version: 2.4\nName: example\nVersion: 1.0\nLicense-File: ../secret\n"])
def test_invalid_metadata_rejects(tmp_path, metadata):
    with pytest.raises(ValueError):
        subject.inspect_wheelhouse(*fixture_payload(tmp_path, metadata=metadata))

def test_second_top_level_metadata_rejects(tmp_path):
    args = fixture_payload(tmp_path, members=[("other-1.dist-info/METADATA", b"other")])
    with pytest.raises(ValueError, match="top-level METADATA"):
        subject.inspect_wheelhouse(*args)

def test_material_read_is_bounded(tmp_path, monkeypatch):
    args = fixture_payload(tmp_path, members=[(f"{DIST}/LICENSE", b"x" * 256)])
    monkeypatch.setattr(subject, "MAX_MEMBER_BYTES", 128)
    with pytest.raises(ValueError, match="size limit"):
        subject.inspect_wheelhouse(*args)
