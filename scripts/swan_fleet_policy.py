#!/usr/bin/env python3
"""Source-only sealed offline inventory diagnostic, never broker readiness.

The trusted operator supplies BOTH a protected external policy and its raw SHA256
pin. diagnose_policy is unbound; diagnose_bound_policy additionally requires the
fixed approved archive. Neither establishes publisher authentication, sanitized
launch, configuration-refresh compatibility, or live installation readiness.
There are no mutable exclusions, installs, or admission callbacks.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import sys
from typing import TYPE_CHECKING, Any, Iterator

from swan_fleet_gate import FleetUnavailable

if TYPE_CHECKING:
    from swan_runner_archive import ApprovedArchiveInventory


SCHEMA = "c-models.swan-fleet-policy.v1"
MAX_POLICY_BYTES = 32 * 1024 * 1024
MAX_ROLES = 8
MAX_ENTRIES = 16384
MAX_DEPTH = 32
MAX_FILE_BYTES = 512 * 1024 * 1024
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
MAX_ENV_BYTES = 65536
DIRECTORY_MODES = {"0755", "0750", "0700"}
FILE_MODES = DIRECTORY_MODES | {"0744", "0644", "0640", "0600"}
SHIPPED_LINKS = {
    f"externals/{version}/bin/{name}": target
    for version in ("node20", "node24")
    for name, target in (
        ("corepack", "../lib/node_modules/corepack/dist/corepack.js"),
        ("npm", "../lib/node_modules/npm/bin/npm-cli.js"),
        ("npx", "../lib/node_modules/npm/bin/npx-cli.js"),
    )
}
REQUIRED_EXECUTABLES = frozenset({"bin/runsvc.sh", "bin/Runner.Listener", "bin/Runner.Worker",
                                  "externals/node20/bin/node"})
REQUIRED_FILES = REQUIRED_EXECUTABLES | {
    ".env", ".path", "bin/RunnerService.js", "bin/Runner.Worker.dll",
    "bin/Runner.Worker.deps.json", "bin/Runner.Worker.runtimeconfig.json",
    "bin/Runner.Listener.dll", "bin/Runner.Listener.deps.json",
    "bin/Runner.Listener.runtimeconfig.json", "bin/libhostfxr.so",
    "bin/libhostpolicy.so", "bin/libcoreclr.so", "bin/System.Private.CoreLib.dll",
}


class PolicyUnavailable(FleetUnavailable):
    """The diagnostic rejects or cannot inspect the policy/payload safely."""


@dataclass(frozen=True)
class RoleObservation:
    name: str
    install_root: str
    members: int
    bytes_hashed: int


@dataclass(frozen=True)
class PolicyObservation:
    policy_sha256: str
    roles: tuple[RoleObservation, ...]
    authority: str = field(default="observations_not_readiness", init=False)


@dataclass(frozen=True)
class BoundRoleObservation(RoleObservation):
    archive_members: int
    generated_configuration: tuple[str, ...]
    derived_scripts: tuple[str, ...]


@dataclass(frozen=True)
class BoundPolicyObservation:
    policy_sha256: str
    archive_version: str
    archive_sha256: str
    roles: tuple[BoundRoleObservation, ...]
    authority: str = field(default="observations_not_readiness", init=False)


@dataclass(frozen=True)
class _Entry:
    path: str
    kind: str
    mode: str
    size: int = 0
    sha256: str = ""
    target: str = ""


@dataclass(frozen=True)
class _Role:
    name: str
    install_root: str
    entries: tuple[_Entry, ...]
    unit: str


def _stat_fd(fd: int) -> os.stat_result:
    """Small OS boundary for metadata-injected unprivileged tests."""
    return os.fstat(fd)


def _getxattr(fd: int, name: str) -> bytes:
    return os.getxattr(fd, name)


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
            info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata(fd: int, kind: str, mode: str | None = None) -> os.stat_result:
    info = _stat_fd(fd)
    actual_mode = stat.S_IMODE(info.st_mode)
    allowed = DIRECTORY_MODES if kind == "directory" else FILE_MODES
    predicate = stat.S_ISDIR if kind == "directory" else stat.S_ISREG
    if (not predicate(info.st_mode) or info.st_uid != 0
            or f"{actual_mode:04o}" not in allowed
            or (mode is not None and actual_mode != int(mode, 8))
            or (kind == "file" and info.st_nlink != 1)):
        raise PolicyUnavailable("unsafe ownership, mode, type or hardlink")
    for attribute in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            _getxattr(fd, attribute)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise PolicyUnavailable("ACL visibility unavailable") from exc
        raise PolicyUnavailable("access or default ACL is not permitted")
    if _stamp(_stat_fd(fd)) != _stamp(info):
        raise PolicyUnavailable("metadata changed during ACL inspection")
    return info


def _open(name: str, kind: str, parent: int | None = None) -> int:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    if kind == "directory":
        flags |= os.O_DIRECTORY
    return os.open(name, flags, dir_fd=parent)


def _canonical(value: Any, *, absolute: bool) -> str:
    if (not isinstance(value, str) or not value or "\\" in value
            or any(ord(char) < 32 or ord(char) == 127 for char in value)):
        raise PolicyUnavailable("invalid path grammar")
    path = PurePosixPath(value)
    if (path.is_absolute() != absolute or str(path) != value or value in {".", "/"}
            or ".." in path.parts or value.startswith("//")
            or len(path.parts) > MAX_DEPTH or len(value.encode()) > 4096):
        raise PolicyUnavailable("noncanonical or over-depth path")
    return value


@contextmanager
def _anchored(path: str, kind: str, *,
              observed: dict[str, tuple[int, ...]] | None = None) -> Iterator[int]:
    """Hold and finally rebind every ancestor, without resolving symlinks."""
    _canonical(path, absolute=True)
    with ExitStack() as stack:
        fd = _open("/", "directory")
        stack.callback(os.close, fd)
        bindings: list[tuple[int | None, str, int, str, tuple[int, ...]]] = [
            (None, "/", fd, "directory", _stamp(_metadata(fd, "directory")))]
        parts = PurePosixPath(path).parts[1:]
        for index, name in enumerate(parts):
            child_kind = kind if index == len(parts) - 1 else "directory"
            child = _open(name, child_kind, fd)
            stack.callback(os.close, child)
            bindings.append((fd, name, child, child_kind, _stamp(_metadata(child, child_kind))))
            fd = child
        if observed is not None:
            for index, binding in enumerate(bindings):
                name = "/" if index == 0 else "/" + "/".join(parts[:index])
                current = binding[4]
                if name in observed and observed[name] != current:
                    raise PolicyUnavailable("initial path environment identity changed")
                observed[name] = current
        yield fd
        for parent, name, held, node_kind, original in bindings:
            if _stamp(_metadata(held, node_kind)) != original:
                raise PolicyUnavailable("protected path changed during inspection")
            named = _open(name, node_kind, parent)
            try:
                if _stamp(_metadata(named, node_kind)) != original:
                    raise PolicyUnavailable("protected pathname binding changed")
            finally:
                os.close(named)


def _read_bytes(fd: int, limit: int) -> bytes:
    result = bytearray()
    while len(result) <= limit:
        chunk = os.read(fd, min(65536, limit + 1 - len(result)))
        if not chunk:
            return bytes(result)
        result.extend(chunk)
    raise PolicyUnavailable("input byte bound exceeded")


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for key, item in pairs:
        if key in value:
            raise PolicyUnavailable("duplicate JSON key")
        value[key] = item
    return value


def _reject_number(_value: str) -> None:
    raise PolicyUnavailable("non-integer JSON number")


def _keys(value: Any, keys: set[str]) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != keys:
        raise PolicyUnavailable("unknown, missing or malformed policy keys")
    return value


def _integer(value: Any, minimum: int, maximum: int) -> bool:
    return type(value) is int and minimum <= value <= maximum


def _sha(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _entries(raw: Any) -> tuple[_Entry, ...]:
    if not isinstance(raw, list) or not 1 <= len(raw) <= MAX_ENTRIES:
        raise PolicyUnavailable("invalid payload entry count")
    result = {}
    total = 0
    for value in raw:
        if not isinstance(value, dict) or value.get("kind") not in {"file", "directory", "symlink"}:
            raise PolicyUnavailable("invalid payload member kind")
        kind = value["kind"]
        _keys(value, {"path", "kind", "mode"} | (
            {"size", "sha256"} if kind == "file" else {"target"} if kind == "symlink" else set()))
        path = _canonical(value["path"], absolute=False)
        if path in result:
            raise PolicyUnavailable("duplicate payload member")
        mode = value["mode"]
        allowed_modes = FILE_MODES if kind == "file" else {"0777"} if kind == "symlink" else DIRECTORY_MODES
        if not isinstance(mode, str) or mode not in allowed_modes:
            raise PolicyUnavailable("unsafe declared member mode")
        if kind == "file":
            if not _integer(value["size"], 0, MAX_FILE_BYTES) or not _sha(value["sha256"]):
                raise PolicyUnavailable("invalid member byte bound or digest")
            total += value["size"]
            if total > MAX_TOTAL_BYTES:
                raise PolicyUnavailable("total payload byte bound exceeded")
        if kind == "symlink" and (path not in SHIPPED_LINKS or value["target"] != SHIPPED_LINKS[path]):
            raise PolicyUnavailable("symlink is not an approved literal leaf mapping")
        result[path] = _Entry(path, kind, mode, value.get("size", 0), value.get("sha256", ""),
                              value.get("target", ""))
    for name in REQUIRED_FILES:
        if name not in result or result[name].kind != "file":
            raise PolicyUnavailable("missing required payload member")
        if name in REQUIRED_EXECUTABLES and not int(result[name].mode, 8) & 0o100:
            raise PolicyUnavailable("required executable has no execute permission")
    for item in result.values():
        if item.kind == "symlink":
            target = posixpath.normpath(str(PurePosixPath(item.path).parent / item.target))
            if target not in result or result[target].kind != "file":
                raise PolicyUnavailable("symlink target lacks a separately inventoried regular file")
        # Every canonical entry checks its immediate edge, including directories.
        # Thus the complete finite inventory proves all ancestors without
        # walking the same directory chain again for every sibling leaf.
        parent_name = item.path.rpartition("/")[0]
        if parent_name:
            parent = result.get(parent_name)
            if parent is None or parent.kind != "directory":
                raise PolicyUnavailable("missing explicit intermediate directory")
    return tuple(result[path] for path in sorted(result))


def _parse(raw: bytes, policy_path: str) -> tuple[_Role, ...]:
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=_object,
                       parse_float=_reject_number, parse_constant=_reject_number)
    _keys(value, {"schema", "roles"})
    if value["schema"] != SCHEMA or not isinstance(value["roles"], list) or not 1 <= len(value["roles"]) <= MAX_ROLES:
        raise PolicyUnavailable("unsupported policy schema or role count")
    unique = {key: set() for key in ("name", "uid", "gid", "unit", "cgroup")}
    roots = []
    result = []
    for role in value["roles"]:
        _keys(role, {"name", "uid", "gid", "unit", "cgroup", "install_root", "entries"})
        if (not isinstance(role["name"], str) or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", role["name"])
                or not _integer(role["uid"], 1, 2**32 - 2)
                or not _integer(role["gid"], 1, 2**32 - 2)
                or not isinstance(role["unit"], str)
                or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@:-]*\.service", role["unit"])):
            raise PolicyUnavailable("invalid role binding")
        _canonical(role["cgroup"], absolute=True)
        for key, seen in unique.items():
            if role[key] in seen:
                raise PolicyUnavailable("role bindings must be unique")
            seen.add(role[key])
        root = PurePosixPath(_canonical(role["install_root"], absolute=True))
        if any(root == old or root in old.parents or old in root.parents for old in roots):
            raise PolicyUnavailable("installation roots overlap")
        if root == PurePosixPath(policy_path) or root in PurePosixPath(policy_path).parents:
            raise PolicyUnavailable("policy must be outside every installation root")
        roots.append(root)
        result.append(_Role(role["name"], str(root), _entries(role["entries"]), role["unit"]))
    return tuple(result)


def _environment(data: bytes) -> None:
    text = data.decode("ascii")
    seen = set()
    for line in text.splitlines():
        name, separator, value = line.partition("=")
        if (not separator or name in seen or name not in {"LANG", "LC_ALL", "TZ", "DOTNET_EnableDiagnostics"}
                or not re.fullmatch(r"[A-Za-z0-9_./@:+-]{1,128}", value)
                or (name == "DOTNET_EnableDiagnostics" and value != "0")):
            raise PolicyUnavailable("unsafe environment file grammar")
        seen.add(name)
    if any(byte < 32 and byte != 10 for byte in data) or (data and not data.endswith(b"\n")):
        raise PolicyUnavailable("unsafe environment file grammar")


def _path_environment(data: bytes, observed: dict[str, tuple[int, ...]]) -> None:
    if not data.endswith(b"\n") or data.count(b"\n") != 1:
        raise PolicyUnavailable("unsafe path environment grammar")
    paths = data[:-1].decode("ascii").split(":")
    if len(paths) > 64 or len(paths) != len(set(paths)):
        raise PolicyUnavailable("unsafe path environment count or duplicate")
    for path in paths:
        with _anchored(_canonical(path, absolute=True), "directory", observed=observed):
            pass


def _names(fd: int, expected: set[str]) -> set[str]:
    names = set()
    with os.scandir(fd) as scan:
        for member in scan:
            if member.name not in expected or member.name in names or len(names) >= MAX_ENTRIES:
                raise PolicyUnavailable("extra or over-bound payload member")
            names.add(member.name)
    if names != expected:
        raise PolicyUnavailable("missing payload member")
    return names


def _hash_file(fd: int, item: _Entry, paths: dict[str, tuple[int, ...]]) -> None:
    original = _metadata(fd, "file", item.mode)
    if original.st_size != item.size:
        raise PolicyUnavailable("payload file size mismatch")
    collected = bytearray()
    special = item.path in {".env", ".path"}
    if special and item.size > MAX_ENV_BYTES:
        raise PolicyUnavailable("environment file byte bound exceeded")
    hashed = hashlib.sha256()
    size = 0
    while size <= item.size:
        chunk = os.read(fd, min(65536, item.size + 1 - size))
        if not chunk:
            break
        size += len(chunk)
        hashed.update(chunk)
        if special:
            collected.extend(chunk)
    if size != item.size or hashed.hexdigest() != item.sha256:
        raise PolicyUnavailable("payload digest mismatch")
    if _stamp(_metadata(fd, "file", item.mode)) != _stamp(original):
        raise PolicyUnavailable("payload file changed during hash")
    if item.path == ".env":
        _environment(bytes(collected))
    elif item.path == ".path":
        _path_environment(bytes(collected), paths)


def _link_stamp(parent: int, name: str, item: _Entry) -> tuple[int, ...]:
    # O_PATH|O_NOFOLLOW pins the link itself, never its target. The regular
    # target and both paths' parent directories are inventoried separately.
    flags = os.O_PATH | os.O_NOFOLLOW | os.O_CLOEXEC
    held = os.open(name, flags, dir_fd=parent)
    try:
        info = _stat_fd(held)
        original = _stamp(info)
        if (not stat.S_ISLNK(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                or stat.S_IMODE(info.st_mode) != 0o777
                or os.readlink(name, dir_fd=parent) != item.target):
            raise PolicyUnavailable("unsafe symlink identity or changed literal target")
        named = os.open(name, flags, dir_fd=parent)
        try:
            if _stamp(_stat_fd(held)) != original or _stamp(_stat_fd(named)) != original:
                raise PolicyUnavailable("symlink pathname binding changed")
        finally:
            os.close(named)
        return original
    finally:
        os.close(held)


def _payload(role: _Role, aliases: set[tuple[int, int]],
             paths: dict[str, tuple[int, ...]]) -> RoleObservation:
    entries = {item.path: item for item in role.entries}
    children: dict[str, set[str]] = {"": set()}
    for item in role.entries:
        parent = str(PurePosixPath(item.path).parent)
        children.setdefault("" if parent == "." else parent, set()).add(PurePosixPath(item.path).name)
        if item.kind == "directory":
            children.setdefault(item.path, set())
    observed: dict[str, tuple[int, ...]] = {}

    def walk(fd: int, prefix: str, *, final: bool) -> None:
        mode = entries[prefix].mode if prefix else None
        original = _stamp(_metadata(fd, "directory", mode))
        if final and observed[prefix] != original:
            raise PolicyUnavailable("payload directory identity changed")
        if not final:
            observed[prefix] = original
        _names(fd, children[prefix])
        for name in sorted(children[prefix]):
            relative = f"{prefix}/{name}" if prefix else name
            item = entries[relative]
            if item.kind == "symlink":
                current = _link_stamp(fd, name, item)
                if final:
                    if observed[relative] != current:
                        raise PolicyUnavailable("symlink identity changed after census")
                else:
                    inode = (current[0], current[1])
                    if inode in aliases:
                        raise PolicyUnavailable("aliased payload member identity")
                    aliases.add(inode)
                    observed[relative] = current
                continue
            child = _open(name, item.kind, fd)
            try:
                current = _stamp(_metadata(child, item.kind, item.mode))
                if final:
                    if observed[relative] != current:
                        raise PolicyUnavailable("payload member identity changed")
                else:
                    inode = (current[0], current[1])
                    if inode in aliases:
                        raise PolicyUnavailable("aliased payload member identity")
                    aliases.add(inode)
                    observed[relative] = current
                if item.kind == "directory":
                    walk(child, relative, final=final)
                elif not final:
                    _hash_file(child, item, paths)
                if _stamp(_metadata(child, item.kind, item.mode)) != current:
                    raise PolicyUnavailable("held payload member changed")
                named = _open(name, item.kind, fd)
                try:
                    if _stamp(_metadata(named, item.kind, item.mode)) != current:
                        raise PolicyUnavailable("payload pathname binding changed")
                finally:
                    os.close(named)
            finally:
                os.close(child)
        _names(fd, children[prefix])
        if _stamp(_metadata(fd, "directory", mode)) != original:
            raise PolicyUnavailable("payload directory changed during census")

    with _anchored(role.install_root, "directory") as root:
        root_info = _metadata(root, "directory")
        root_inode = (root_info.st_dev, root_info.st_ino)
        if root_inode in aliases:
            raise PolicyUnavailable("aliased installation root identity")
        aliases.add(root_inode)
        walk(root, "", final=False)
        # Reopen/check every named member after all hashes, catching changes to
        # earlier siblings as well as old detached directory trees.
        walk(root, "", final=True)
    return RoleObservation(role.name, role.install_root, len(role.entries),
                           sum(item.size for item in role.entries))


@contextmanager
def _policy_roles(policy_path: Path, expected_sha256: str) -> Iterator[tuple[int, tuple[_Role, ...]]]:
    if sys.platform != "linux":
        raise PolicyUnavailable("offline policy inspection requires Linux")
    if not _sha(expected_sha256):
        raise PolicyUnavailable("invalid external policy pin")
    path = _canonical(str(policy_path), absolute=True)
    with _anchored(path, "file") as fd:
        if _stat_fd(fd).st_size > MAX_POLICY_BYTES:
            raise PolicyUnavailable("policy byte bound exceeded")
        raw = _read_bytes(fd, MAX_POLICY_BYTES)
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise PolicyUnavailable("external policy pin mismatch")
        yield fd, _parse(raw, path)


def _observe_roles(fd: int, roles: tuple[_Role, ...]) -> tuple[RoleObservation, ...]:
    paths: dict[str, tuple[int, ...]] = {}
    policy_info = _metadata(fd, "file")
    aliases = {(policy_info.st_dev, policy_info.st_ino)}
    observations = tuple(_payload(role, aliases, paths) for role in roles)
    # Preserve initially checked PATH ancestry through ALL payload reads.
    for directory in sorted(paths):
        if directory != "/":
            with _anchored(directory, "directory", observed=paths):
                pass
    return observations


def diagnose_policy(policy_path: Path, *, expected_sha256: str) -> PolicyObservation:
    """Observe one root-owned, externally pinned offline inventory; never launch.

    This is bounded in bytes/count/depth, not a hard wall-time guarantee against
    stalled storage. It is not a race-free admission lease or provenance proof.
    Errors deliberately exclude policy, credential and environment raw contents.
    """
    try:
        with _policy_roles(policy_path, expected_sha256) as (fd, roles):
            observations = _observe_roles(fd, roles)
        return PolicyObservation(expected_sha256, observations)
    except PolicyUnavailable:
        raise
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise PolicyUnavailable("offline policy inspection unavailable") from exc


_GENERATED_CONFIGURATION = frozenset({
    ".env", ".path", ".runner", ".runner_migrated", ".credentials",
    ".credentials_migrated", ".credentials_rsaparams", ".service",
})
_CREDENTIALS = frozenset({".credentials", ".credentials_migrated", ".credentials_rsaparams"})


def _service_description(unit: str) -> str:
    match = re.fullmatch(r"actions\.runner\.TonyRHouston-c-models\.([A-Za-z0-9][A-Za-z0-9_.-]*)\.service", unit)
    if match is None or len(unit) > 150:
        raise PolicyUnavailable("unsupported generated service unit recipe")
    return f"GitHub Actions Runner (TonyRHouston-c-models.{match.group(1)})"


def _content_matches(entry: _Entry, data: bytes) -> bool:
    return entry.kind == "file" and entry.size == len(data) and entry.sha256 == hashlib.sha256(data).hexdigest()


def _bind_role(role: _Role, archive: ApprovedArchiveInventory) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Compare declarations; callers must still observe the protected real tree."""
    declared = {item.path: item for item in role.entries}
    shipped = {item.path: _Entry(item.path, item.kind, item.mode, item.size, item.sha256, item.target)
               for item in archive.entries}
    for name, item in shipped.items():
        if declared.get(name) != item:
            raise PolicyUnavailable("policy member does not match approved archive")
    generated = []
    derived = []
    for name in sorted(declared.keys() - shipped.keys()):
        item = declared[name]
        if name in _GENERATED_CONFIGURATION:
            allowed = {"0600", "0640"} if name in _CREDENTIALS else {"0600", "0640", "0644"}
            if item.kind != "file" or item.mode not in allowed:
                raise PolicyUnavailable("unsafe generated configuration kind or mode")
            if name == ".service":
                _service_description(role.unit)
                if not _content_matches(item, role.unit.encode("ascii") + b"\n"):
                    raise PolicyUnavailable("generated service configuration differs from recipe")
            generated.append(name)
        elif name == "runsvc.sh":
            original = shipped.get("bin/runsvc.sh")
            if (original is None or original.kind != "file" or item.kind != "file" or item.mode != "0755"
                    or item.size != original.size or item.sha256 != original.sha256):
                raise PolicyUnavailable("generated service script differs from archive copy")
            derived.append(name)
        elif name == "svc.sh":
            template = shipped.get("bin/systemd.svc.sh.template")
            body = archive.service_template
            if (template is None or len(body) > MAX_ENV_BYTES or not _content_matches(template, body)
                    or body.count(b"{{SvcNameVar}}") != 1 or body.count(b"{{SvcDescription}}") != 1):
                raise PolicyUnavailable("service template does not match approved archive recipe")
            description = _service_description(role.unit)
            data = body.replace(b"{{SvcNameVar}}", role.unit.encode("ascii")).replace(
                b"{{SvcDescription}}", description.encode("ascii"))
            if item.mode != "0755" or not _content_matches(item, data):
                raise PolicyUnavailable("generated service script differs from archive template recipe")
            derived.append(name)
        else:
            raise PolicyUnavailable("unapproved generated member outside archive")
    return tuple(generated), tuple(derived)


def diagnose_bound_policy(policy_path: Path, *, expected_sha256: str,
                          archive_path: Path) -> BoundPolicyObservation:
    """Bind an offline inventory to the fixed archive and inspect its real tree.

    Generated configuration remains operator-pinned, not archive-authenticated.
    No deployment, account/service identity, live lease or launch is certified.
    Like diagnose_policy, storage operations have no hard wall-time guarantee.
    """
    from swan_runner_archive import read_approved_archive

    try:
        with _policy_roles(policy_path, expected_sha256) as (fd, roles):
            archive = read_approved_archive(archive_path)
            classifications = tuple(_bind_role(role, archive) for role in roles)
            observations = _observe_roles(fd, roles)
            bound = tuple(BoundRoleObservation(
                observed.name, observed.install_root, observed.members, observed.bytes_hashed,
                len(archive.entries), generated, derived)
                for observed, (generated, derived) in zip(observations, classifications, strict=True))
        return BoundPolicyObservation(expected_sha256, archive.version, archive.sha256, bound)
    except PolicyUnavailable:
        raise
    except FleetUnavailable as exc:
        raise PolicyUnavailable("approved archive inspection unavailable") from exc
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        raise PolicyUnavailable("bound offline policy inspection unavailable") from exc
