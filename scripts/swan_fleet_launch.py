#!/usr/bin/env python3
"""Protected direct Listener handoff, not fleet Readiness or an installer.

The installed CLI is deliberately unusable from a working tree. Native
service acceptance and independent lifecycle review remain deployment gates.
"""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import errno
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import socket
import stat
import struct
import subprocess
import sys
import time
from typing import Any, Callable, Iterator, NoReturn
import uuid


HELPER_ROOT = "/usr/local/libexec/c-models-fleet"
UNIT_ROOT = "/etc/systemd/system"
HELPERS = frozenset({
    "swan_fleet_launch.py", "swan_fleet_policy.py", "swan_fleet_runtime.py",
    "swan_fleet_gate.py", "swan_runner_archive.py", "swan_fleet_identity.py",
    "swan_fleet_account_census.py", "swan_fleet_cgroups.py",
})
MAX_LAUNCH_BYTES = 65536
MAX_HELPER_BYTES = 1024 * 1024
BROKER_PATH = "/run/c-models-fleet/admission.sock"
BROKER_TIMEOUT = 90.0
BROKER_ACK = b'{"ok":true,"accepted":true}\n'


def _helper_names(fd: int) -> None:
    names = set()
    with os.scandir(fd) as scan:
        for item in scan:
            if item.name not in HELPERS | {"FleetStartupHook.dll"} or item.name in names:
                raise RuntimeError("unapproved helper directory contents")
            names.add(item.name)
    if not HELPERS <= names:
        raise RuntimeError("missing helper module")


def _bootstrap_acl(fd: int) -> None:
    for key in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            os.getxattr(fd, key)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise
        raise RuntimeError("helper ACL is not allowed")


def _bootstrap() -> None:
    """Protect local import search BEFORE importing repository modules."""
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 12)
            or not sys.flags.isolated or not sys.flags.no_site
            or __file__ != f"{HELPER_ROOT}/swan_fleet_launch.py"):
        raise RuntimeError("installed isolated Python3.12 bootstrap required")
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as stack:
        fd = os.open("/", flags | os.O_DIRECTORY)
        stack.callback(os.close, fd)
        for name in ("", *PurePosixPath(HELPER_ROOT).parts[1:]):
            if name:
                fd = os.open(name, flags | os.O_DIRECTORY, dir_fd=fd)
                stack.callback(os.close, fd)
            info = os.fstat(fd)
            if info.st_uid != 0 or stat.S_IMODE(info.st_mode) not in {0o755, 0o750, 0o700}:
                raise RuntimeError("unprotected helper ancestry")
            _bootstrap_acl(fd)
        _helper_names(fd)
        for name in sorted(HELPERS):
            child = os.open(name, flags, dir_fd=fd)
            stack.callback(os.close, child)
            info = os.fstat(child)
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != 0 or info.st_nlink != 1
                    or stat.S_IMODE(info.st_mode) not in {0o644, 0o640, 0o600}
                    or not 0 < info.st_size <= MAX_HELPER_BYTES):
                raise RuntimeError("unprotected helper module")
            _bootstrap_acl(child)
    sys.dont_write_bytecode = True
    sys.path.insert(0, HELPER_ROOT)


if __name__ == "__main__":
    try:
        _bootstrap()
    except Exception:
        print("c-models: protected launch bootstrap denied", file=sys.stderr)
        raise SystemExit(78)

import swan_fleet_account_census as account
import swan_fleet_identity as identity
import swan_fleet_policy as policy
import swan_fleet_runtime as runtime


class LaunchUnavailable(policy.PolicyUnavailable):
    """The protected launch cannot be established; never infer readiness."""


@dataclass(frozen=True)
class FilePin:
    path: str
    sha256: str


@dataclass(frozen=True)
class LaunchPolicy:
    role: str
    agent_name: str
    runtime_policy: FilePin
    archive_path: str
    python: FilePin
    startup_hook: FilePin
    helpers: tuple[tuple[str, str], ...]
    settings: tuple[tuple[str, str], ...]
    home: str
    temporary_root: str
    work_root: str
    docker_socket: str
    host_boot_id: str
    host_namespaces: tuple[tuple[str, int, int], ...]


@dataclass(frozen=True)
class LaunchRole:
    name: str
    uid: int
    gid: int
    unit: str
    cgroup: str
    install_root: str


@dataclass(frozen=True)
class ListenerLaunch:
    role: LaunchRole
    argv: tuple[str, ...]
    environment: tuple[tuple[str, str], ...]
    unit_text: str
    authority: str = field(default="launch_plan_not_readiness", init=False)


def _path(value: Any) -> str:
    path = policy._canonical(value, absolute=True)
    if not re.fullmatch(r"/[A-Za-z0-9_./-]+", path):
        raise LaunchUnavailable("launch path has unsafe syntax")
    return path


def _pin(value: Any) -> FilePin:
    policy._keys(value, {"path", "sha256"})
    if not policy._sha(value["sha256"]):
        raise LaunchUnavailable("invalid external file pin")
    return FilePin(_path(value["path"]), value["sha256"])


def _disjoint(paths: list[str]) -> None:
    roots: list[PurePosixPath] = []
    for path in paths:
        root = PurePosixPath(path)
        if any(root == old or root in old.parents or old in root.parents for old in roots):
            raise LaunchUnavailable("launch storage/code paths overlap")
        roots.append(root)


def parse_launch_policy(raw: bytes) -> LaunchPolicy:
    """Parse a strict immutable description; no filesystem or launch authority."""
    try:
        if type(raw) is not bytes or not 0 < len(raw) <= MAX_LAUNCH_BYTES:
            raise LaunchUnavailable("launch policy byte bound exceeded")
        value = json.loads(raw.decode("utf-8"), object_pairs_hook=policy._object,
                           parse_float=policy._reject_number, parse_constant=policy._reject_number)
        policy._keys(value, {"schema", "role", "agent_name", "runtime_policy", "archive_path", "python",
            "startup_hook", "helpers", "settings", "home", "temporary_root", "work_root",
            "docker_socket", "host_context"})
        if (value["schema"] != "c-models.fleet-launch.v2" or not isinstance(value["role"], str)
                or not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", value["role"])):
            raise LaunchUnavailable("invalid launch schema/role")
        policy._keys(value["helpers"], set(HELPERS))
        if (type(value["agent_name"]) is not str
                or value["agent_name"] not in {"swan-" + value["role"], "maple-" + value["role"]}):
            raise LaunchUnavailable("invalid explicit registration name")
        settings = value["settings"]
        if (not isinstance(settings, dict) or ".runner" not in settings
                or set(settings) - {".runner", ".runner_migrated"}
                or any(not policy._sha(item) for item in [*settings.values(), *value["helpers"].values()])):
            raise LaunchUnavailable("invalid helper/settings pins")
        context = policy._keys(value["host_context"], {"boot_id", "namespaces"})
        boot = uuid.UUID(context["boot_id"])
        if str(boot) != context["boot_id"] or boot.int == 0:
            raise LaunchUnavailable("invalid expected host boot")
        policy._keys(context["namespaces"], {"pid", "user", "cgroup"})
        namespaces = []
        for name, pair in sorted(context["namespaces"].items()):
            if (type(pair) is not list or len(pair) != 2
                    or any(not policy._integer(number, 1, 2**64 - 1) for number in pair)):
                raise LaunchUnavailable("invalid expected host namespace")
            namespaces.append((name, pair[0], pair[1]))
        result = LaunchPolicy(
            role=value["role"], agent_name=value["agent_name"], runtime_policy=_pin(value["runtime_policy"]),
            archive_path=_path(value["archive_path"]), python=_pin(value["python"]),
            startup_hook=_pin(value["startup_hook"]), helpers=tuple(sorted(value["helpers"].items())),
            settings=tuple(sorted(settings.items())), home=_path(value["home"]),
            temporary_root=_path(value["temporary_root"]), work_root=_path(value["work_root"]),
            docker_socket=_path(value["docker_socket"]), host_boot_id=str(boot),
            host_namespaces=tuple(namespaces),
        )
        _disjoint([result.home, result.temporary_root, result.work_root])
        return result
    except LaunchUnavailable:
        raise
    except (policy.PolicyUnavailable, ValueError, TypeError, AttributeError, RecursionError) as exc:
        raise LaunchUnavailable("invalid protected launch policy") from exc


def _bound_bytes(fd: int, pin: FilePin, checks: list[Callable[[], None]], reopen: Callable[[], int], *,
                 limit: int, allow_empty: bool = False) -> bytes:
    before = policy._stamp(policy._metadata(fd, "file"))
    if not int(not allow_empty) <= before[6] <= limit:
        raise LaunchUnavailable("protected input byte bound exceeded")
    raw = policy._read_bytes(fd, limit)
    if hashlib.sha256(raw).hexdigest() != pin.sha256:
        raise LaunchUnavailable("protected input pin mismatch")

    def check() -> None:
        named = reopen()
        try:
            for current in (fd, named):
                if policy._stamp(policy._metadata(current, "file")) != before:
                    raise LaunchUnavailable("protected input or pathname changed")
        finally:
            os.close(named)

    check()
    checks.append(check)
    return raw


def _held_path(stack: ExitStack, path: str, kind: str, checks: list[Callable[[], None]]) -> int:
    """Rebind before exec too: successful exec does not unwind context managers."""
    fd = stack.enter_context(policy._anchored(path, kind))
    before = policy._stamp(policy._metadata(fd, kind))

    def check() -> None:
        with policy._anchored(path, kind) as named:
            if any(policy._stamp(policy._metadata(current, kind)) != before for current in (fd, named)):
                raise LaunchUnavailable("protected absolute path changed before exec")

    checks.append(check)
    return fd


def _file(stack: ExitStack, pin: FilePin, checks: list[Callable[[], None]], *, limit: int) -> tuple[int, bytes]:
    parent = _held_path(stack, str(PurePosixPath(pin.path).parent), "directory", checks)
    name = PurePosixPath(pin.path).name
    fd = policy._open(name, "file", parent)
    stack.callback(os.close, fd)
    return fd, _bound_bytes(fd, pin, checks, lambda: policy._open(name, "file", parent), limit=limit)


def _runtime_file(stack: ExitStack, root: int, entry: policy._Entry,
                  checks: list[Callable[[], None]]) -> tuple[int, bytes]:
    parent = root
    for name in PurePosixPath(entry.path).parts[:-1]:
        original_parent = parent
        parent = policy._open(name, "directory", parent)
        stack.callback(os.close, parent)
        stamp = policy._stamp(policy._metadata(parent, "directory"))

        def directory_check(fd=parent, name=name, parent=original_parent, stamp=stamp) -> None:
            named = policy._open(name, "directory", parent)
            try:
                if any(policy._stamp(policy._metadata(current, "directory")) != stamp for current in (fd, named)):
                    raise LaunchUnavailable("protected runtime directory changed")
            finally:
                os.close(named)

        checks.append(directory_check)
    name = PurePosixPath(entry.path).name
    fd = policy._open(name, "file", parent)
    stack.callback(os.close, fd)
    limit = 65536 if entry.path in {".env", ".path"} else 64 * 1024 * 1024
    return fd, _bound_bytes(fd, FilePin(entry.path, entry.sha256), checks,
        lambda: policy._open(name, "file", parent), limit=limit, allow_empty=entry.path == ".env")


def _settings_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value = {}
    for name, item in pairs:
        key = name.casefold()
        if key in value:
            raise LaunchUnavailable("ambiguous runner settings keys")
        value[key] = item
    return value


def _settings_names(root: int, cfg: LaunchPolicy) -> None:
    names = set()
    with os.scandir(root) as scan:
        for count, item in enumerate(scan):
            if count >= policy.MAX_ENTRIES:
                raise LaunchUnavailable("runtime root inventory exceeded bound")
            if item.name in {".runner", ".runner_migrated"}:
                names.add(item.name)
    if names != dict(cfg.settings).keys():
        raise LaunchUnavailable("runner settings inventory does not match pins")


def _settings(stack: ExitStack, root: int, cfg: LaunchPolicy, role: LaunchRole,
              checks: list[Callable[[], None]]) -> None:
    _settings_names(root, cfg)
    for name, digest in cfg.settings:
        fd = policy._open(name, "file", root)
        stack.callback(os.close, fd)
        before = policy._stamp(runtime._special_metadata(fd, uid=role.uid, gid=role.gid,
                                                         mode=0o600, directory=False))
        raw = policy._read_bytes(fd, runtime.MAX_MUTABLE_BYTES)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise LaunchUnavailable("runner settings pin mismatch")
        # Pinned ConfigurationStore writes a UTF-8 BOM. The raw pin above includes it.
        value = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_settings_object,
                           parse_float=policy._reject_number, parse_constant=policy._reject_number)
        if (not isinstance(value, dict) or value.get("disableupdate") is not True
                or value.get("agentname") != cfg.agent_name or value.get("workfolder") != cfg.work_root):
            raise LaunchUnavailable("runner auto-update/name/work-root binding rejected")

        def check(fd=fd, before=before, name=name) -> None:
            named = policy._open(name, "file", root)
            try:
                for current in (fd, named):
                    if policy._stamp(runtime._special_metadata(current, uid=role.uid, gid=role.gid,
                                                              mode=0o600, directory=False)) != before:
                        raise LaunchUnavailable("runner settings changed before exec")
            finally:
                os.close(named)

        check()
        checks.append(check)
    checks.append(lambda: _settings_names(root, cfg))


def _private_directory(stack: ExitStack, path: str, role: LaunchRole, checks: list[Callable[[], None]]) -> None:
    parent = _held_path(stack, str(PurePosixPath(path).parent), "directory", checks)
    name = PurePosixPath(path).name
    fd = policy._open(name, "directory", parent)
    stack.callback(os.close, fd)
    before = runtime._directory_binding(runtime._special_metadata(fd, uid=role.uid, gid=role.gid,
                                                                   mode=0o700, directory=True))

    def check() -> None:
        named = policy._open(name, "directory", parent)
        try:
            for current in (fd, named):
                if runtime._directory_binding(runtime._special_metadata(current, uid=role.uid, gid=role.gid,
                                                                        mode=0o700, directory=True)) != before:
                    raise LaunchUnavailable("private role directory changed")
        finally:
            os.close(named)

    checks.append(check)
    check()


def _socket(stack: ExitStack, path: str, role: LaunchRole, checks: list[Callable[[], None]]) -> None:
    parent = _held_path(stack, str(PurePosixPath(path).parent), "directory", checks)
    name = PurePosixPath(path).name
    flags = os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent)
    stack.callback(os.close, fd)
    before = policy._stat_fd(fd)
    if (not stat.S_ISSOCK(before.st_mode) or before.st_uid != 0 or before.st_gid != role.gid
            or stat.S_IMODE(before.st_mode) != 0o660 or before.st_nlink != 1):
        raise LaunchUnavailable("role Docker socket metadata rejected")

    def check() -> None:
        for key in ("system.posix_acl_access", "system.posix_acl_default"):
            try:
                os.getxattr(path, key, follow_symlinks=False)
            except OSError as exc:
                if exc.errno == errno.ENODATA:
                    continue
                raise
            raise LaunchUnavailable("socket ACL rejected")
        named = os.open(name, flags, dir_fd=parent)
        try:
            if any(policy._stamp(policy._stat_fd(current)) != policy._stamp(before) for current in (fd, named)):
                raise LaunchUnavailable("role Docker socket changed")
        finally:
            os.close(named)

    check()
    checks.append(check)


def _unit_text(path: str, digest: str, cfg: LaunchPolicy, role: LaunchRole) -> str:
    parts = PurePosixPath(role.cgroup).parts
    if len(parts) < 3 or parts[-1] != role.unit or not re.fullmatch(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*\.slice", parts[-2]):
        raise LaunchUnavailable("unsupported direct service cgroup recipe")
    slice_name = parts[-2]
    words = slice_name[:-6].split("-")
    expected = "/" + "/".join("-".join(words[:index]) + ".slice" for index in range(1, len(words) + 1))
    if role.cgroup != expected + "/" + role.unit:
        raise LaunchUnavailable("slice hierarchy does not match service cgroup")
    return f"""[Unit]
Description=c-models protected Listener ({role.name})
After=network-online.target c-models-fleet-broker.service
Wants=network-online.target
Requires=c-models-fleet-broker.service
StartLimitIntervalSec=300
StartLimitBurst=10

[Service]
Type=exec
User={role.uid}
Group={role.gid}
ExecStartPre=+{cfg.python.path} -I -B -S {HELPER_ROOT}/swan_fleet_launch.py --policy {path} --sha256 {digest} --prepare-start
ExecStart={cfg.python.path} -I -B -S {HELPER_ROOT}/swan_fleet_launch.py --policy {path} --sha256 {digest}
WorkingDirectory=/
Slice={slice_name}
NoNewPrivileges=yes
CapabilityBoundingSet=
AmbientCapabilities=
UMask=0077
ProtectSystem=strict
ProtectControlGroups=yes
RestrictSUIDSGID=yes
RestrictNamespaces=yes
PrivateUsers=no
PrivateTmp=no
ReadWritePaths={role.install_root} {cfg.home} {cfg.temporary_root} {cfg.work_root}
ReadOnlyPaths={role.install_root}/bin {role.install_root}/externals {HELPER_ROOT} {path} {cfg.runtime_policy.path} {cfg.archive_path} {cfg.startup_hook.path} {cfg.python.path}
KillMode=process
KillSignal=SIGINT
TimeoutStopSec=5min
SendSIGKILL=no
Restart=on-failure
RestartPreventExitStatus=1 5 78
RestartSec=5

[Install]
WantedBy=multi-user.target
"""


@contextmanager
def _prepared(path: Path, expected_sha256: str) -> Iterator[tuple[ListenerLaunch, LaunchPolicy, int, int, list[Callable[[], None]]]]:
    borrowed_failure = False
    try:
        if sys.platform != "linux" or not policy._sha(expected_sha256):
            raise LaunchUnavailable("Linux and external launch pin required")
        path_text = _path(str(path))
        checks: list[Callable[[], None]] = []
        with ExitStack() as stack:
            _, raw = _file(stack, FilePin(path_text, expected_sha256), checks, limit=MAX_LAUNCH_BYTES)
            cfg = parse_launch_policy(raw)
            _, runtime_raw = _file(stack, cfg.runtime_policy, checks, limit=policy.MAX_POLICY_BYTES)
            candidates = runtime._parse(runtime_raw, cfg.runtime_policy.path)
            document = json.loads(runtime_raw)
            selected = [(candidate, declared) for candidate, declared in zip(candidates, document["roles"], strict=True)
                        if candidate.immutable.name == cfg.role]
            if len(selected) != 1:
                raise LaunchUnavailable("launch role is not uniquely bound")
            candidate, declared = selected[0]
            role = LaunchRole(cfg.role, candidate.uid, candidate.gid, candidate.immutable.unit,
                              declared["cgroup"], _path(candidate.immutable.install_root))
            code = [path_text, cfg.runtime_policy.path, cfg.archive_path, cfg.python.path,
                    cfg.startup_hook.path, HELPER_ROOT, role.install_root]
            for storage in (cfg.home, cfg.temporary_root, cfg.work_root, cfg.docker_socket):
                for protected in code:
                    _disjoint([storage, protected])
            runtime.inspect_runtime_layout(Path(cfg.runtime_policy.path),
                expected_sha256=cfg.runtime_policy.sha256, archive_path=Path(cfg.archive_path))
            archive_fd = _held_path(stack, cfg.archive_path, "file", checks)
            if os.fstat(archive_fd).st_size > 256 * 1024 * 1024:
                raise LaunchUnavailable("archive exceeds approved bound")
            for name, digest in cfg.helpers:
                _file(stack, FilePin(f"{HELPER_ROOT}/{name}", digest), checks, limit=MAX_HELPER_BYTES)
            helper_fd = _held_path(stack, HELPER_ROOT, "directory", checks)
            _helper_names(helper_fd)
            checks.append(lambda: _helper_names(helper_fd))
            _file(stack, cfg.python, checks, limit=64 * 1024 * 1024)
            _file(stack, cfg.startup_hook, checks, limit=MAX_HELPER_BYTES)
            root = stack.enter_context(runtime._root(candidate))
            root_stamp = policy._stamp(runtime._special_metadata(root, uid=0, gid=role.gid, mode=0o1770, directory=True))

            def root_check() -> None:
                with runtime._root(candidate) as named:
                    if any(policy._stamp(runtime._special_metadata(fd, uid=0, gid=role.gid, mode=0o1770,
                                                                  directory=True)) != root_stamp for fd in (root, named)):
                        raise LaunchUnavailable("runtime root changed before exec")

            checks.append(root_check)
            entries = {item.path: item for item in candidate.immutable.entries}
            executable, _ = _runtime_file(stack, root, entries["bin/Runner.Listener"], checks)
            environment = {"HOME": cfg.home, "TMPDIR": cfg.temporary_root, "LANG": "C.UTF-8", "LC_ALL": "C.UTF-8",
                           "DOCKER_HOST": f"unix://{cfg.docker_socket}", "DOTNET_EnableDiagnostics": "0",
                           "DOTNET_STARTUP_HOOKS": cfg.startup_hook.path, "CORECLR_ENABLE_PROFILING": "0",
                           "COMPlus_DbgEnableMiniDump": "0", "DOTNET_DbgEnableMiniDump": "0"}
            for name in (".env", ".path"):
                _, contents = _runtime_file(stack, root, entries[name], checks)
                if name == ".env":
                    policy._environment(contents)
                    for line in contents.decode("ascii").splitlines():
                        key, value = line.split("=", 1)
                        environment[key] = value
                else:
                    policy._path_environment(contents, {})
                    environment["PATH"] = contents[:-1].decode("ascii")
            _settings(stack, root, cfg, role, checks)
            for directory in (cfg.home, cfg.temporary_root, cfg.work_root):
                _private_directory(stack, directory, role, checks)
            _socket(stack, cfg.docker_socket, role, checks)
            argv = (f"{role.install_root}/bin/Runner.Listener", "run", "--startuptype", "service")
            result = ListenerLaunch(role, argv, tuple(sorted(environment.items())), _unit_text(path_text, expected_sha256, cfg, role))
            for check in checks:
                check()
            try:
                yield result, cfg, executable, root, checks
            except BaseException:
                borrowed_failure = True
                raise
    except (LaunchUnavailable, account.FleetBusy):
        raise
    except (policy.PolicyUnavailable, OSError, ValueError, TypeError, RecursionError, RuntimeError) as exc:
        if borrowed_failure:
            raise  # Preserve the caller's reconciliation failure, not a launch error.
        raise LaunchUnavailable("protected Listener preparation unavailable") from exc


def prepare_listener(path: Path, *, expected_sha256: str) -> ListenerLaunch:
    """Observe a protected launch recipe without starting or admitting anything."""
    with _prepared(path, expected_sha256) as (result, _cfg, _executable, _root, _checks):
        return result


def _kernel_text(path: str, limit: int = 65536) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        return policy._read_bytes(fd, limit).decode("ascii")
    finally:
        os.close(fd)


def _namespace(name: str) -> tuple[int, int]:
    info = os.stat(f"/proc/thread-self/ns/{name}")
    return info.st_dev, info.st_ino


def _service_binding(role: LaunchRole, unit_text: str, process: identity.ProcessIdentity,
                     *, preparing: bool = False) -> str:
    """Bind the protected recipe to its actual systemd start phase or MainPID."""
    unit_path = f"{UNIT_ROOT}/{role.unit}"
    with policy._anchored(unit_path, "file") as fd:
        if policy._read_bytes(fd, 16384) != unit_text.encode("ascii"):
            raise LaunchUnavailable("installed service recipe differs")
    fields = {"Id", "LoadState", "ActiveState", "SubState", "MainPID", "ControlPID", "ControlGroup", "InvocationID",
              "FragmentPath", "DropInPaths", "NeedDaemonReload", "User", "Group", "NoNewPrivileges",
              "CapabilityBoundingSet", "AmbientCapabilities", "ProtectSystem", "ProtectControlGroups"}
    result = subprocess.run(["/usr/bin/systemctl", "show", role.unit, "--no-pager", "--property=" + ",".join(sorted(fields))],
        capture_output=True, text=True, timeout=5, check=False, env={"PATH": "/usr/bin", "LC_ALL": "C"})
    if result.returncode or len(result.stdout) > 65536:
        raise LaunchUnavailable("effective service inspection failed")
    properties = {}
    for line in result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in fields or key in properties:
            raise LaunchUnavailable("malformed effective service properties")
        properties[key] = value
    expected = {"Id": role.unit, "LoadState": "loaded",
                "ActiveState": "activating" if preparing else "active",
                "SubState": "start-pre" if preparing else "running",
                "MainPID": "0" if preparing else str(process.pid),
                "ControlPID": str(process.pid) if preparing else "0",
                "ControlGroup": role.cgroup, "FragmentPath": unit_path, "DropInPaths": "", "NeedDaemonReload": "no",
                "User": str(role.uid), "Group": str(role.gid), "NoNewPrivileges": "yes", "CapabilityBoundingSet": "",
                "AmbientCapabilities": "", "ProtectSystem": "strict", "ProtectControlGroups": "yes"}
    invocation = properties.get("InvocationID", "")
    if (set(properties) != fields or any(properties[key] != value for key, value in expected.items())
            or not re.fullmatch(r"[0-9a-f]{32}", invocation) or invocation == "0" * 32):
        raise LaunchUnavailable("effective service binding differs")
    return invocation


def _native_context(cfg: LaunchPolicy, role: LaunchRole, unit_text: str) -> tuple:
    """Authenticate this installed service bootstrap, never a current PID list."""
    if (sys.version_info[:2] != (3, 12) or not sys.flags.isolated or not sys.flags.no_site
            or os.getppid() != 1 or os.getresuid() != (role.uid,) * 3 or os.getresgid() != (role.gid,) * 3
            or set(os.getgroups()) - {role.gid}):
        raise LaunchUnavailable("isolated service role context required")
    status = _kernel_text("/proc/thread-self/status")
    values = {}
    for line in status.splitlines():
        key, separator, value = line.partition(":")
        if not separator or key in values:
            raise LaunchUnavailable("malformed kernel launch status")
        values[key] = value.strip()
    if (identity._status_ids(status) != ((role.uid,) * 4, (role.gid,) * 4)
            or any(values.get(key) != "0" * 16 for key in ("CapInh", "CapPrm", "CapEff", "CapBnd", "CapAmb"))
            or values.get("NoNewPrivs") != "1" or values.get("TracerPid") != "0" or values.get("Seccomp") != "2"
            or values.get("Threads") != "1" or _kernel_text("/proc/thread-self/children").strip()):
        raise LaunchUnavailable("capability/tracer/thread/child launch state rejected")
    # Modes 2/3 also prohibit the unprivileged parent-child tracing required by
    # pipeline capability tests. Stricter attachment is not equivalent coverage.
    if _kernel_text("/proc/sys/kernel/yama/ptrace_scope").strip() != "1":
        raise LaunchUnavailable("Yama mode 1 is required for protected launch and unprivileged tracing")
    if _kernel_text("/proc/sys/kernel/random/boot_id").strip() != cfg.host_boot_id:
        raise LaunchUnavailable("expected host boot changed")
    if any(_namespace(name) != (dev, ino) for name, dev, ino in cfg.host_namespaces):
        raise LaunchUnavailable("expected host namespace changed")
    probe = identity.LinuxIdentityProbe()
    process = probe.process(os.getpid())
    if process.ppid != 1 or process.cgroup != role.cgroup or process.executable.path != cfg.python.path:
        raise LaunchUnavailable("service bootstrap process binding changed")
    if probe.worker_digest(process.pid, process.executable) != cfg.python.sha256:
        raise LaunchUnavailable("running bootstrap interpreter pin mismatch")
    invocation = _service_binding(role, unit_text, process)
    context = (cfg.host_boot_id, _namespace("mnt"), _namespace("pid"))
    account.require_account_baseline(role.uid, [process], expected_context=context, probe=probe)
    if probe.process(process.pid) != process or _kernel_text("/proc/thread-self/children").strip():
        raise LaunchUnavailable("service bootstrap lifetime changed")
    return process, invocation, context


def _broker_handshake(action: str, role: str | None = None) -> None:
    """Fixed root-peer protocol; a live kernel peer and exact ACK plus EOF are mandatory."""
    if action not in {"listener-prepare", "listener-launch"} or ((role is not None) != (action == "listener-prepare")):
        raise LaunchUnavailable("unsupported launch handshake")
    request = {"action": action}
    if role is not None:
        if not re.fullmatch(r"[a-z][a-z0-9-]{0,63}", role):
            raise LaunchUnavailable("invalid preparation role")
        request["role"] = role
    deadline = time.monotonic() + BROKER_TIMEOUT
    held = None
    probe = identity.LinuxIdentityProbe()
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            def remaining() -> None:
                budget = deadline - time.monotonic()
                if budget <= 0:
                    raise LaunchUnavailable("launch handshake deadline expired")
                connection.settimeout(budget)
            remaining()
            connection.connect(BROKER_PATH)
            held = connection.getsockopt(socket.SOL_SOCKET, 77)  # SO_PEERPIDFD; no PID fallback.
            os.set_inheritable(held, False)
            pid, uid, gid = struct.unpack("iII", connection.getsockopt(
                socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("iII")))
            descriptor = probe.pidfd_identity(held)
            def check() -> None:
                if (pid <= 0 or uid != 0 or gid != 0 or probe.pidfd_identity(held) != descriptor
                        or probe.pidfd_pid(held) != pid or probe.pidfd_alive(held) is not True):
                    raise LaunchUnavailable("launch broker is not the held live root peer")
            check()
            remaining()
            connection.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode("ascii"))
            data = bytearray()
            while len(data) <= len(BROKER_ACK):
                remaining()
                block = connection.recv(len(BROKER_ACK) + 1 - len(data))
                if not block:
                    break
                data.extend(block)
            if bytes(data) != BROKER_ACK:
                raise LaunchUnavailable("launch broker acknowledgement rejected")
            remaining()
            check()
    except (OSError, ValueError, identity.IdentityUnavailable) as exc:
        raise LaunchUnavailable("launch broker handshake unavailable") from exc
    finally:
        if held is not None:
            os.close(held)


def prepare_service_start(path: Path, *, expected_sha256: str) -> None:
    """Root ExecStartPre only; the broker independently validates this exact service phase."""
    if os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0):
        raise LaunchUnavailable("root service preparation required")
    with _prepared(path, expected_sha256) as (result, _cfg, _executable, _root, checks):
        _broker_handshake("listener-prepare", result.role.name)
        for check in checks:
            check()


def launch_listener(path: Path, *, expected_sha256: str) -> NoReturn:
    """Revalidate then replace this dedicated service process; no alternate argv."""
    with _prepared(path, expected_sha256) as (result, cfg, executable, root, checks):
        before = _native_context(cfg, result.role, result.unit_text)
        for check in checks:
            check()
        _broker_handshake("listener-launch")
        if _native_context(cfg, result.role, result.unit_text) != before:
            raise LaunchUnavailable("launch context changed before exec")
        for check in checks:
            check()
        for name in os.listdir("/proc/thread-self/fd"):
            if name.isdecimal() and int(name) >= 3:
                try:
                    if os.get_inheritable(int(name)):
                        raise LaunchUnavailable("unexpected inherited descriptor")
                except OSError as exc:
                    if exc.errno != errno.EBADF:
                        raise
        for fd in (0, 1, 2):
            os.fstat(fd)
        previous_cwd = os.open(".", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        previous_umask = os.umask(0o077)
        try:
            os.fchdir(root)
            os.execve(executable, list(result.argv), dict(result.environment))
            raise LaunchUnavailable("exec unexpectedly returned")
        finally:
            os.fchdir(previous_cwd)
            os.umask(previous_umask)
            os.close(previous_cwd)
    raise LaunchUnavailable("protected Listener handoff did not execute")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, type=Path)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--prepare-start", action="store_true")
    args = parser.parse_args()
    try:
        if args.prepare_start:
            prepare_service_start(args.policy, expected_sha256=args.sha256)
            return 0
        launch_listener(args.policy, expected_sha256=args.sha256)
    except Exception:
        print("c-models: protected Listener launch denied", file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
