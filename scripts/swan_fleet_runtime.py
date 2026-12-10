"""Read-only candidate runtime-layout inspection, never runner admission.

The strict offline policy is unchanged. This separate schema permits only fixed
mutable metadata surfaces; it neither reads credential/log contents nor proves
configuration semantics, storage limits, sanitized launch or runtime provenance.
No executor, installer, CLI or default-success Readiness callback exists here.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
from typing import Iterator

import swan_fleet_policy as policy
from swan_fleet_gate import FleetUnavailable
import swan_runner_archive as archive


SCHEMA = "c-models.swan-fleet-runtime-layout.v1"
MUTABLE_FILES = frozenset({".runner", ".runner_migrated", ".credentials",
                           ".credentials_migrated", ".credentials_rsaparams"})
REQUIRED_MUTABLE = frozenset({".runner", ".credentials"})
MAX_MUTABLE_BYTES = 65536
_IMMUTABLE_EXTRAS = frozenset({".env", ".path", ".service", "runsvc.sh", "svc.sh"})
_EXECUTABLES = policy.REQUIRED_EXECUTABLES | {"runsvc.sh", "externals/node24/bin/node"}


@dataclass(frozen=True)
class RuntimeRoleObservation:
    name: str
    install_root: str
    immutable_members: int
    immutable_bytes: int
    mutable_files: tuple[str, ...]


@dataclass(frozen=True)
class RuntimeLayoutObservation:
    policy_sha256: str
    archive_version: str
    archive_sha256: str
    roles: tuple[RuntimeRoleObservation, ...]
    authority: str = field(default="runtime_layout_observation_not_readiness", init=False)


@dataclass(frozen=True)
class _RuntimeRole:
    immutable: policy._Role
    uid: int
    gid: int


def _parse(raw: bytes, path: str) -> tuple[_RuntimeRole, ...]:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=policy._object,
                       parse_float=policy._reject_number, parse_constant=policy._reject_number)
    policy._keys(value, {"schema", "roles"})
    if value["schema"] != SCHEMA:
        raise policy.PolicyUnavailable("unsupported runtime-layout schema")
    # Reuse the unchanged role/path/entry grammar, not its offline tree verdict.
    # The caller's original bytes, not this internal projection, carry the pin.
    roles = policy._parse(json.dumps({**value, "schema": policy.SCHEMA},
                                    separators=(",", ":")).encode(), path)
    result = []
    for immutable, declared in zip(roles, value["roles"], strict=True):
        names = {entry.path for entry in immutable.entries}
        if names & (MUTABLE_FILES | {"_diag"}) or "runsvc.sh" not in names:
            raise policy.PolicyUnavailable("mutable inventory or missing protected service script")
        result.append(_RuntimeRole(immutable, declared["uid"], declared["gid"]))
    return tuple(result)


def _directory_binding(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)


def _special_metadata(fd: int, *, uid: int, gid: int, mode: int,
                      directory: bool, logs: bool = False) -> os.stat_result:
    if logs and (not directory or uid != 0 or mode != 0o770):
        raise policy.PolicyUnavailable("invalid private diagnostic metadata rule")
    info = policy._stat_fd(fd)
    predicate = stat.S_ISDIR if directory else stat.S_ISREG
    if (not predicate(info.st_mode) or info.st_uid != uid or info.st_gid != gid
            or stat.S_IMODE(info.st_mode) != mode
            or (not directory and (info.st_nlink != 1 or not 0 <= info.st_size <= MAX_MUTABLE_BYTES))):
        raise policy.PolicyUnavailable("unsafe runtime ownership, mode, type, alias or size")
    for key in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            policy._getxattr(fd, key)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise policy.PolicyUnavailable("runtime ACL inspection unavailable") from exc
        raise policy.PolicyUnavailable("runtime access/default ACL is not permitted")
    stamp = _directory_binding if logs else policy._stamp
    if stamp(policy._stat_fd(fd)) != stamp(info):
        raise policy.PolicyUnavailable("runtime metadata changed during ACL inspection")
    return info


def _role_access(info: os.stat_result, role: _RuntimeRole, required: int) -> None:
    # Immutable objects are already required to be root-owned; the non-root
    # role cannot use their owner permission bits. Do not assume extra groups.
    available = (info.st_mode >> (3 if info.st_gid == role.gid else 0)) & 7
    if available & required != required:
        raise policy.PolicyUnavailable("immutable member lacks required role access")


@contextmanager
def _root(role: _RuntimeRole) -> Iterator[int]:
    path = PurePosixPath(role.immutable.install_root)
    with policy._anchored(str(path.parent), "directory") as parent:
        fd = policy._open(path.name, "directory", parent)
        try:
            before = policy._stamp(_special_metadata(fd, uid=0, gid=role.gid,
                                                       mode=0o1770, directory=True))
            yield fd
            if policy._stamp(_special_metadata(fd, uid=0, gid=role.gid,
                                                mode=0o1770, directory=True)) != before:
                raise policy.PolicyUnavailable("runtime root changed during inspection")
            named = policy._open(path.name, "directory", parent)
            try:
                if policy._stamp(_special_metadata(named, uid=0, gid=role.gid,
                                                    mode=0o1770, directory=True)) != before:
                    raise policy.PolicyUnavailable("runtime root pathname changed")
            finally:
                os.close(named)
        finally:
            os.close(fd)


def _root_names(fd: int, immutable: set[str]) -> set[str]:
    permitted = immutable | MUTABLE_FILES | {"_diag"}
    names: set[str] = set()
    with os.scandir(fd) as scan:
        for member in scan:
            if member.name not in permitted or member.name in names or len(names) >= policy.MAX_ENTRIES:
                raise policy.PolicyUnavailable("unexpected or over-bound runtime root member")
            names.add(member.name)
    if not immutable | REQUIRED_MUTABLE | {"_diag"} <= names:
        raise policy.PolicyUnavailable("missing required runtime root member")
    return names


def _mutable(root: int, names: set[str], role: _RuntimeRole) -> dict[str, tuple[int, ...]]:
    observed = {}
    for name in sorted((names & MUTABLE_FILES) | {"_diag"}):
        directory = name == "_diag"
        fd = policy._open(name, "directory" if directory else "file", root)
        try:
            info = _special_metadata(fd, uid=0 if directory else role.uid, gid=role.gid,
                                     mode=0o770 if directory else 0o600, directory=directory, logs=directory)
            # Logs are opaque and may grow; retain the protected directory's
            # identity and authority, not timestamps/counts changed by logging.
            current = _directory_binding(info) if directory else policy._stamp(info)
            named = policy._open(name, "directory" if directory else "file", root)
            try:
                again = _special_metadata(named, uid=0 if directory else role.uid, gid=role.gid,
                                          mode=0o770 if directory else 0o600, directory=directory, logs=directory)
                other = _directory_binding(again) if directory else policy._stamp(again)
                if current != other:
                    raise policy.PolicyUnavailable("mutable runtime pathname changed")
            finally:
                os.close(named)
            observed[name] = current
        finally:
            os.close(fd)
    return observed


def _observe(role: _RuntimeRole, aliases: set[tuple[int, int]],
             paths: dict[str, tuple[int, ...]]) -> RuntimeRoleObservation:
    entries = {item.path: item for item in role.immutable.entries}
    children: dict[str, set[str]] = {"": set()}
    for item in entries.values():
        parent = str(PurePosixPath(item.path).parent)
        children.setdefault("" if parent == "." else parent, set()).add(PurePosixPath(item.path).name)
        if item.kind == "directory":
            children.setdefault(item.path, set())
    observed: dict[str, tuple[int, ...]] = {}

    def record(name: str, stamp: tuple[int, ...], final: bool) -> None:
        if final:
            if observed.get(name) != stamp:
                raise policy.PolicyUnavailable("immutable runtime identity changed")
        else:
            if stamp[:2] in aliases:
                raise policy.PolicyUnavailable("aliased runtime member")
            aliases.add((stamp[0], stamp[1]))
            observed[name] = stamp

    def walk(fd: int, prefix: str, root_names: set[str], *, final: bool) -> None:
        policy._names(fd, children[prefix] if prefix else root_names)
        for name in sorted(children[prefix]):
            relative = f"{prefix}/{name}" if prefix else name
            item = entries[relative]
            if item.kind == "symlink":
                record(relative, policy._link_stamp(fd, name, item), final)
                continue
            child = policy._open(name, item.kind, fd)
            try:
                info = policy._metadata(child, item.kind, item.mode)
                _role_access(info, role, 5 if item.kind == "directory" or relative in _EXECUTABLES else 4)
                current = policy._stamp(info)
                record(relative, current, final)
                if item.kind == "directory":
                    walk(child, relative, root_names, final=final)
                elif not final:
                    policy._hash_file(child, item, paths)
                if policy._stamp(policy._metadata(child, item.kind, item.mode)) != current:
                    raise policy.PolicyUnavailable("held runtime member changed")
                named = policy._open(name, item.kind, fd)
                try:
                    if policy._stamp(policy._metadata(named, item.kind, item.mode)) != current:
                        raise policy.PolicyUnavailable("immutable runtime pathname changed")
                finally:
                    os.close(named)
            finally:
                os.close(child)
        policy._names(fd, children[prefix] if prefix else root_names)

    with _root(role) as root:
        root_info = policy._stat_fd(root)
        record("", policy._stamp(root_info), False)
        names = _root_names(root, children[""])
        mutable = _mutable(root, names, role)
        for stamp in mutable.values():
            if stamp[:2] in aliases:
                raise policy.PolicyUnavailable("aliased mutable runtime member")
            aliases.add((stamp[0], stamp[1]))
        walk(root, "", names, final=False)
        walk(root, "", names, final=True)
        if _mutable(root, names, role) != mutable or _root_names(root, children[""]) != names:
            raise policy.PolicyUnavailable("mutable runtime metadata changed during inspection")
    return RuntimeRoleObservation(role.immutable.name, role.immutable.install_root,
        len(entries), sum(item.size for item in entries.values()), tuple(sorted(names & MUTABLE_FILES)))


def inspect_runtime_layout(policy_path: Path, *, expected_sha256: str,
                           archive_path: Path) -> RuntimeLayoutObservation:
    """Inspect the candidate layout without opening mutable file contents.

    This is a bounded structural observation, not an atomic filesystem snapshot
    or protection from changes after return. It is never an admission callback.
    """
    try:
        if sys.platform != "linux" or not policy._sha(expected_sha256):
            raise policy.PolicyUnavailable("Linux and an external runtime policy pin are required")
        path = policy._canonical(str(policy_path), absolute=True)
        with policy._anchored(path, "file") as fd:
            info = policy._metadata(fd, "file")
            if info.st_size > policy.MAX_POLICY_BYTES:
                raise policy.PolicyUnavailable("runtime policy byte bound exceeded")
            raw = policy._read_bytes(fd, policy.MAX_POLICY_BYTES)
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise policy.PolicyUnavailable("external runtime policy pin mismatch")
            roles = _parse(raw, path)
            approved = archive.read_approved_archive(archive_path)
            for role in roles:
                generated, _derived = policy._bind_role(role.immutable, approved)
                if set(generated) - _IMMUTABLE_EXTRAS:
                    raise policy.PolicyUnavailable("unapproved runtime generated configuration")
            aliases = {(info.st_dev, info.st_ino)}
            paths: dict[str, tuple[int, ...]] = {}
            observations = tuple(_observe(role, aliases, paths) for role in roles)
            for directory in sorted(paths):
                if directory != "/":
                    with policy._anchored(directory, "directory", observed=paths):
                        pass
        return RuntimeLayoutObservation(expected_sha256, approved.version, approved.sha256, observations)
    except policy.PolicyUnavailable:
        raise
    except (FleetUnavailable, OSError, ValueError, TypeError, RecursionError) as exc:
        raise policy.PolicyUnavailable("candidate runtime layout inspection unavailable") from exc
