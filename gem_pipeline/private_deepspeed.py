"""Build the pinned private CPUAdam repair offline in an unused scratch directory.

This prepares a source-bearing wheel, not a native acceptance or training receipt.
Use exclusively owned inputs/output and an already provisioned build interpreter.
"""
from __future__ import annotations

import argparse
from email.parser import BytesParser
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from typing import Any
import zipfile

from private_5b_profile import DEEPSPEED_VERSION

LOCK = Path(__file__).parent / "backend_patches/deepspeed-native-state.json"


def _sha256(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"regular non-symlink file required: {path}")
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _load_lock() -> dict[str, Any]:
    lock = json.loads(LOCK.read_text())
    if (lock["schema_version"] != 1 or lock["package"] != "deepspeed"
            or lock["native_state_abi"] != 1 or lock["patched_version"] != DEEPSPEED_VERSION):
        raise ValueError("unqualified private DeepSpeed source lock")
    return lock


def _check_sources(source: Path, lock: dict[str, Any], key: str) -> None:
    for item in lock["files"]:
        if _sha256(source / item["path"]) != item[key]:
            raise ValueError(f"source {key} mismatch: {item['path']}")


def prepare_source(archive: Path, output: Path) -> Path:
    """Verify the committed lock, extract regular files, and apply exact postimages."""
    lock = _load_lock()
    patch = LOCK.parent / lock["patch"]["filename"]
    if _sha256(archive) != lock["upstream_archive"]["sha256"]:
        raise ValueError("upstream archive hash mismatch")
    if _sha256(patch) != lock["patch"]["sha256"]:
        raise ValueError("private patch hash mismatch")
    output.mkdir(parents=True, exist_ok=False)
    root = lock["upstream_archive"]["root"]
    with tarfile.open(archive, "r:gz") as handle:
        members = handle.getmembers()
        for member in members:
            path = PurePosixPath(member.name)
            if (not path.parts or path.parts[0] != root or ".." in path.parts
                    or not (member.isfile() or member.isdir())):
                raise ValueError(f"unsupported archive member: {member.name}")
        handle.extractall(output, members=members, filter="data")
    source = output / root
    _check_sources(source, lock, "before_sha256")
    with (output / "patch.log").open("x") as log:
        subprocess.run(["patch", "--batch", "--forward", "--fuzz=0", "-p1", "--input", str(patch.resolve())],
                       cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)
    _check_sources(source, lock, "after_sha256")
    return source


def verify_wheel(wheel: Path, lock: dict[str, Any], license_sha256: str) -> str:
    """Check distribution identity and embedded JIT source, without importing it."""
    from packaging.tags import Tag
    from packaging.utils import parse_wheel_filename
    from packaging.version import Version

    name, version, _, tags = parse_wheel_filename(wheel.name)
    if (name != "deepspeed" or version != Version(lock["patched_version"])
            or tags != {Tag("py3", "none", "any")}):
        raise ValueError("unexpected private DeepSpeed wheel identity")
    with zipfile.ZipFile(wheel) as handle:
        names = handle.namelist()
        if len(names) != len(set(names)):
            raise ValueError("duplicate wheel members")
        dist = f"deepspeed-{lock['patched_version']}.dist-info"
        metadata = BytesParser().parsebytes(handle.read(dist + "/METADATA"))
        if (metadata.get_all("Name") != ["deepspeed"]
                or metadata.get_all("Version") != [lock["patched_version"]]):
            raise ValueError("wheel metadata identity mismatch")
        for item in lock["files"]:
            # The sdist has two physical C++ copies; JIT builds the packaged one.
            if item["path"].startswith("deepspeed/"):
                if hashlib.sha256(handle.read(item["path"])).hexdigest() != item["after_sha256"]:
                    raise ValueError(f"wheel payload mismatch: {item['path']}")
        if hashlib.sha256(handle.read(dist + "/licenses/LICENSE")).hexdigest() != license_sha256:
            raise ValueError("wheel upstream license mismatch")
    return _sha256(wheel)


def build_wheel(archive: Path, output: Path) -> dict[str, Any]:
    """Build without downloading/installing dependencies; retain logs on failure."""
    source = prepare_source(archive, output)
    lock = _load_lock()
    wheels = (output / "wheels").resolve()
    wheels.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("DS_BUILD_")}
    env.update(DS_BUILD_OPS="0", DS_BUILD_STRING=lock["build_string"], DS_ACCELERATOR="cpu",
               CUDA_VISIBLE_DEVICES="", SOURCE_DATE_EPOCH="315532800", PYTHONHASHSEED="0")
    with (output / "wheel-build.log").open("x") as log:
        subprocess.run([sys.executable, "-m", "pip", "--disable-pip-version-check", "wheel",
                        "--no-index", "--no-deps", "--no-build-isolation", "--wheel-dir", str(wheels),
                        str(source.resolve())], env=env, stdout=log, stderr=subprocess.STDOUT,
                       check=True, timeout=300)
    candidates = list(wheels.glob("*.whl"))
    if len(candidates) != 1:
        raise ValueError("build must produce exactly one wheel")
    _check_sources(source, lock, "after_sha256")
    license_sha256 = _sha256(source / "LICENSE")
    wheel_sha256 = verify_wheel(candidates[0], lock, license_sha256)
    build_tools = {}
    for package in ("pip", "setuptools", "wheel", "torch", "packaging"):
        try:
            build_tools[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            build_tools[package] = None
    receipt = {"schema_version": 1, "package": "deepspeed", "version": lock["patched_version"],
        "source_lock_sha256": _sha256(LOCK), "archive_sha256": _sha256(archive),
        "patch_sha256": lock["patch"]["sha256"], "wheel": str(candidates[0]),
        "wheel_sha256": wheel_sha256, "license_sha256": license_sha256,
        "interpreter": sys.executable, "python": sys.version, "build_tools": build_tools,
        "source_date_epoch": env["SOURCE_DATE_EPOCH"], "python_hash_seed": env["PYTHONHASHSEED"],
        "native_state_abi": 1,
        "native_accepted": False, "training_authorized": False}
    with (output / "build-receipt.json").open("x") as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_wheel(args.archive, args.output), indent=2))


if __name__ == "__main__":
    main()
