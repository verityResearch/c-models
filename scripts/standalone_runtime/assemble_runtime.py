"""Assemble a private offline runtime candidate from reviewed, pinned inputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import posixpath
import re
import stat
import subprocess
import sys
import tarfile
from typing import Any


ASSETS = Path("scripts/standalone_runtime")
MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_PYTHON_BYTES = 512 * 1024 * 1024

INSTALL_SCRIPT = r"""
import runpy, socket, sys
from pathlib import Path
root = Path(sys.argv[1])
assert Path(sys.prefix) == root / "python"
assert sys.prefix == sys.base_prefix
denied, commands, binds = [], [], []
def boundary(event, args):
    if event in {"socket.connect", "socket.bind", "socket.getaddrinfo", "subprocess.Popen"}:
        denied.append(event)
        if event == "socket.bind":
            binds.append(tuple(args[1]))
        if event == "subprocess.Popen":
            commands.append(tuple(args[1]) if isinstance(args[1], (list, tuple)) else (args[1],))
        raise PermissionError("offline install denied " + event)
sys.addaudithook(boundary)
try:
    socket.getaddrinfo("example.invalid", 443)
except PermissionError:
    pass
else:
    raise AssertionError("network control did not reject")
assert denied == ["socket.getaddrinfo"]
denied.clear()
sys.argv = [
    "pip", "--isolated", "--disable-pip-version-check", "install", "--no-index",
    "--no-cache-dir", "--no-compile", "--only-binary=:all:", "--require-hashes",
    "--force-reinstall", "--find-links", str(root / "payload/wheels"),
    "-r", str(root / "app/scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock"),
]
try:
    runpy.run_module("pip", run_name="__main__")
finally:
    assert set(denied) <= {"socket.bind", "subprocess.Popen"}, denied
    assert set(binds) <= {("::1", 0)}, binds
    assert set(commands) <= {("lsb_release", "-a"), ("uname", "-rs")}, commands
    print("Denied optional probes:", commands, binds, flush=True)
"""

CHECK_SCRIPT = r"""
import importlib.metadata, json, shlex, sys
from pathlib import Path
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
root = Path(sys.argv[1])
assert Path(sys.prefix) == root / "python" and sys.prefix == sys.base_prefix
expected = {}
for line in (root / "app/scripts/standalone_runtime/requirements-linux-x86_64-cpu.lock").read_text().splitlines():
    if not line.strip() or line.startswith("#"):
        continue
    requirement = Requirement(shlex.split(line)[0])
    expected[canonicalize_name(requirement.name)] = str(next(iter(requirement.specifier)).version)
actual = {canonicalize_name(d.metadata["Name"]): d.version for d in importlib.metadata.distributions()}
assert actual == expected, (actual, expected)
print(json.dumps({"installed_versions": actual}, sort_keys=True))
"""


def _path(name: str) -> None:
    if (not isinstance(name, str) or not name or "\\" in name
            or any(ord(c) < 32 for c in name)
            or any(p in ("", ".", "..") for p in name.split("/"))):
        raise ValueError(f"unsafe payload path: {name!r}")


def _hash(value: str) -> None:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a lowercase SHA-256")


def _copy_checked(source: Path, target: Path, size: int, digest: str) -> None:
    _hash(digest)
    if type(size) is not int or not 0 <= size <= 2 * 1024 ** 3:
        raise ValueError("invalid expected payload size")
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as incoming:
        info = os.fstat(incoming.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"payload type/size mismatch: {source}")
        target.parent.mkdir(parents=True, exist_ok=True)
        hasher, count = hashlib.sha256(), 0
        with target.open("xb") as outgoing:
            while chunk := incoming.read(1024 * 1024):
                count += len(chunk)
                if count > size:
                    raise ValueError(f"payload grew: {source}")
                hasher.update(chunk)
                outgoing.write(chunk)
        if count != size or hasher.hexdigest() != digest:
            raise ValueError(f"payload SHA-256 mismatch: {source}")


def _source_files(path: Path) -> tuple[dict[str, bytes], dict[str, Any]]:
    files: dict[str, bytes] = {}
    total = 0
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        if len(members) > 257:
            raise ValueError("source member count limit")
        for member in members:
            _path(member.name)
            total += member.size
            if (not member.isfile() or member.name in files
                    or member.size > 8 * 1024 * 1024 or total > MAX_SOURCE_BYTES):
                raise ValueError("invalid source member")
            handle = archive.extractfile(member)
            if handle is None:
                raise ValueError("missing source member data")
            with handle:
                files[member.name] = handle.read()
    manifest = json.loads(files["SOURCE_MANIFEST.json"])
    if (manifest.get("schema_version") != 1 or manifest.get("release_model") is not None
            or manifest.get("release_ready") is not False):
        raise ValueError("expected a source candidate without a release model")
    records = manifest["files"]
    if len({r["path"] for r in records}) != len(records):
        raise ValueError("duplicate source manifest paths")
    if {r["path"] for r in records} | {"SOURCE_MANIFEST.json"} != set(files):
        raise ValueError("source manifest member mismatch")
    for record in records:
        raw = files[record["path"]]
        if record["mode"] not in {"100644", "100755"}:
            raise ValueError("source manifest file mode is invalid")
        if len(raw) != record["bytes"] or hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError("source manifest content mismatch")
    return files, manifest


def _extract_python(path: Path, root: Path) -> None:
    with tarfile.open(path) as archive:
        members = archive.getmembers()
        if len(members) > 20000 or sum(m.size for m in members) > MAX_PYTHON_BYTES:
            raise ValueError("Python archive size/count limit")
        names = set()
        for member in members:
            name = member.name.removesuffix("/") if member.isdir() else member.name
            _path(name)
            if name in names or not (name == "python" or name.startswith("python/")):
                raise ValueError("Python archive path mismatch")
            names.add(name)
            if not (member.isfile() or member.isdir() or member.issym()):
                raise ValueError("unsupported Python archive member")
            if member.issym():
                if member.linkname.startswith("/") or "\\" in member.linkname:
                    raise ValueError("absolute Python symlink")
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), member.linkname))
                if not target.startswith("python/"):
                    raise ValueError("Python symlink escapes prefix")
        archive.extractall(root, filter="data")
    for path in (root / "python").rglob("*"):
        if path.is_symlink() and not path.resolve().is_relative_to(root / "python"):
            raise ValueError("Python symlink escapes prefix")


def _copy_inventory(raw: bytes, source: Path, target: Path, key: str) -> int:
    rows = list(csv.DictReader(io.StringIO(raw.decode()), delimiter="\t"))
    if not rows or len(rows) > 10000:
        raise ValueError("empty or oversized payload inventory")
    names = set()
    for row in rows:
        if not {key, "bytes", "sha256"} <= set(row):
            raise ValueError("payload inventory fields missing")
        name = row[key]
        _path(name)
        if name in names:
            raise ValueError("duplicate payload inventory path")
        names.add(name)
        if not (source / name).resolve().is_relative_to(source.resolve()):
            raise ValueError("input path escapes material root")
        _copy_checked(source / name, target / name, int(row["bytes"]), row["sha256"])
    return len(rows)


def _install(root: Path) -> None:
    interpreter = root / "python/bin/python3.12"
    (root / "var/home").mkdir(parents=True)
    environment = {
        "PATH": "/usr/bin:/bin", "HOME": str(root / "var/home"), "LC_ALL": "C.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1", "C_MODELS_DEVICE": "cpu",
        "CUDA_VISIBLE_DEVICES": "", "TOKENIZERS_PARALLELISM": "false",
    }
    commands = [
        [str(interpreter), "-I", "-B", "-c", INSTALL_SCRIPT, str(root)],
        [str(interpreter), "-I", "-B", "-m", "pip", "--isolated", "check"],
        [str(interpreter), "-I", "-B", "-c", CHECK_SCRIPT, str(root)],
    ]
    with (root / "var/install.log").open("x") as log:
        for command in commands:
            subprocess.run(command, cwd=root, env=environment, stdout=log,
                           stderr=subprocess.STDOUT, check=True, timeout=600)


def _inventory_tree(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if name in {"INCOMPLETE", "RUNTIME_MANIFEST.json"}:
            continue
        if path.is_symlink():
            if not path.resolve().is_relative_to(root):
                raise ValueError("assembled link escapes root")
            records.append({"path": name, "symlink": os.readlink(path)})
        elif path.is_dir():
            continue
        elif path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            records.append({"path": name, "bytes": path.stat().st_size, "sha256": digest,
                            "mode": stat.S_IMODE(path.stat().st_mode)})
        else:
            raise ValueError("assembled tree contains a special file")
    return records


def assemble_runtime(*, source: Path, source_sha256: str, python_archive: Path,
                     wheelhouse: Path, python_notices: Path, tokenizer_notices: Path,
                     output: Path, verifier_archive: Path | None = None) -> dict[str, Any]:
    """Assemble only checked inputs; failed destinations remain marked incomplete."""
    if sys.platform != "linux":
        raise ValueError("the initial runtime candidate is Linux-only")
    output = output.absolute()
    output.mkdir(mode=0o700)
    (output / "INCOMPLETE").write_text("Assembly has not completed. Do not use or resume in place.\n")
    payload = output / "payload"
    payload.mkdir()
    _copy_checked(source, payload / "source.tar", source.stat().st_size, source_sha256)
    files, source_manifest = _source_files(payload / "source.tar")
    modes = {record["path"]: int(record["mode"], 8) & 0o777
             for record in source_manifest["files"]}
    for name, raw in files.items():
        target = output / "app" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(raw)
        target.chmod(modes.get(name, 0o644))
    assets = output / "app" / ASSETS
    pin = json.loads((assets / "python-linux-x86_64.json").read_text())
    if pin["interpreter"] != "python/bin/python3.12":
        raise ValueError("unsupported embedded interpreter path")
    lock = assets / "requirements-linux-x86_64-cpu.lock"
    if hashlib.sha256(lock.read_bytes()).hexdigest() != pin["dependency_lock"]["sha256"]:
        raise ValueError("dependency lock differs from Python pin")
    _copy_checked(python_archive, payload / "python.tar.gz",
                  pin["runtime_archive"]["bytes"], pin["runtime_archive"]["sha256"])
    wheel_count = _copy_inventory((assets / "wheelhouse-inventory.tsv").read_bytes(),
                                 wheelhouse, payload / "wheels", "filename")
    python_count = _copy_inventory((assets / "python-notice-files.tsv").read_bytes(),
                                  python_notices, output / "notices/python", "path")
    tokenizer_count = _copy_inventory((assets / "tokenizers-notice-files.tsv").read_bytes(),
                                     tokenizer_notices, output / "notices/tokenizers", "path")
    verifier_pin = None
    if verifier_archive is not None:
        verifier_pin = json.loads((assets / "verifier-linux-amd64.json").read_text())
        _copy_checked(verifier_archive, payload / "verifier-image.tar.zst",
                      verifier_pin["archive"]["bytes"], verifier_pin["archive"]["sha256"])
    _extract_python(payload / "python.tar.gz", output)
    _install(output)
    manifest = {
        "schema_version": 1, "kind": "private-runtime-candidate",
        "source_commit": source_manifest["source_commit"], "source_archive_sha256": source_sha256,
        "python_archive_sha256": pin["runtime_archive"]["sha256"],
        "wheel_count": wheel_count, "python_materials": python_count,
        "tokenizer_materials": tokenizer_count, "release_model": None,
        "verifier_image": verifier_pin,
        "release_ready": False, "license_clearance": False, "native_acceptance": False,
        "files": _inventory_tree(output),
    }
    (output / "RUNTIME_MANIFEST.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    (output / "INCOMPLETE").unlink()
    return manifest


def main() -> int:
    """Build a candidate from local payload paths; never download or publish."""
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("source", "python-archive", "wheelhouse", "python-notices",
                 "tokenizer-notices", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--source-sha256", required=True)
    parser.add_argument("--verifier-archive", type=Path,
                        help="Retain the source-pinned image archive without loading Docker.")
    args = parser.parse_args()
    try:
        manifest = assemble_runtime(**vars(args))
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError,
            tarfile.TarError) as exc:
        parser.exit(1, f"runtime assembly refused: {exc}\n")
    print(json.dumps({key: value for key, value in manifest.items() if key != "files"},
                     sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
