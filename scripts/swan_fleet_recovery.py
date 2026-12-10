"""Cold protected commissioning recovery entry; never activate runners.

This deliberately does not repurpose the installed broker Bundle: its paths are
the objects commissioning exchanges. Bootstrap code, root administration,
interpreter/stdlib and independently supplied scope pins remain trust inputs.
Publication provenance and complete commissioning-scope validation belong to
the reviewed delivery and composition steps, not this byte-custody layer.
"""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import errno
import hashlib
import importlib.abc
import importlib.machinery
import importlib.util
import json
import math
import os
from pathlib import PurePosixPath
import re
import stat
import sys
import threading
import time
from types import MappingProxyType, ModuleType
from typing import Any, Iterator

RECOVERY_ROOT = "/opt/c-models-fleet-recovery"
SOURCE_ROOT = RECOVERY_ROOT + "/source"
SCOPE_PATH = RECOVERY_ROOT + "/scope.json"
INPUT_ROOT = RECOVERY_ROOT + "/inputs"
PYTHON_PREFIX = "/opt/cmodels-python-3.12"
BROKER_MODULES = frozenset({
    "swan_fleet_account_census", "swan_fleet_activated_docker", "swan_fleet_assembly",
    "swan_fleet_cgroups", "swan_fleet_config", "swan_fleet_container_placement",
    "swan_fleet_coordinator", "swan_fleet_daemon_census", "swan_fleet_default_daemon",
    "swan_fleet_docker", "swan_fleet_gate", "swan_fleet_host_activity",
    "swan_fleet_identity", "swan_fleet_label_api", "swan_fleet_labels",
    "swan_fleet_launch", "swan_fleet_operator", "swan_fleet_policy",
    "swan_fleet_private_daemon", "swan_fleet_resources", "swan_fleet_runtime",
    "swan_fleet_server", "swan_fleet_service", "swan_fleet_subtree",
    "swan_fleet_work", "swan_runner_archive", "swan_fleet_work_selection",
    "build_english_judge_conversion_review_source_closure",
})
BROKER_FILES = frozenset({"swan_fleet_broker.py", *(name + ".py" for name in BROKER_MODULES)})
MODULES = BROKER_MODULES | {"swan_fleet_install", "swan_fleet_commissioning"}
FILES = BROKER_FILES | {"swan_fleet_install.py", "swan_fleet_commissioning.py", "swan_fleet_recovery.py"}
MAX_FILE_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_SCOPE_BYTES = 64 * 1024
MAX_PYTHON_BYTES = 128 * 1024 * 1024
AUTH_SECONDS = 10.0
_stat = os.fstat


class RecoveryUnavailable(ValueError):
    """No execution claim; retain all commissioning artifacts on denial."""


def _sha(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _arguments(args: list[str]) -> tuple[str, str, int]:
    if (type(args) is not list or len(args) != 3
            or any(type(arg) is not str for arg in args)
            or args[0] not in {"apply", "recover", "prepare-launch", "recover-launch"} or not _sha(args[1])
            or re.fullmatch(r"[1-9][0-9]{0,9}", args[2]) is None):
        raise RecoveryUnavailable("explicit mode, scope digest and expiry required")
    return args[0], args[1], int(args[2])


def _python_layout(profile: str) -> tuple[str, str, tuple[str, ...]]:
    if type(profile) is not str or profile != "cmodels-opt-3.12":
        raise RecoveryUnavailable("reviewed Maple interpreter profile required")
    return (PYTHON_PREFIX + "/bin/python3.12", PYTHON_PREFIX,
        (PYTHON_PREFIX + "/lib/python312.zip", PYTHON_PREFIX + "/lib/python3.12",
         PYTHON_PREFIX + "/lib/python3.12/lib-dynload"))


def _runtime(profile: str = "cmodels-opt-3.12") -> None:
    entry = SOURCE_ROOT + "/swan_fleet_recovery.py"
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 12)
            or not sys.flags.isolated or not sys.flags.no_site or not sys.flags.dont_write_bytecode
            or sys.dont_write_bytecode is not True or sys.prefix != sys.base_prefix
            or (sys.executable, sys.prefix, tuple(sys.path)) != _python_layout(profile)
            or sys.argv[:1] != [entry] or __file__ != entry
            or os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
            or threading.current_thread() is not threading.main_thread()):
        raise RecoveryUnavailable("cold fixed isolated root recovery runtime required")
    _arguments(sys.argv[1:])
    for kind in ("net", "mnt", "pid"):
        own, init = os.stat(f"/proc/thread-self/ns/{kind}"), os.stat(f"/proc/1/ns/{kind}")
        if (own.st_dev, own.st_ino) != (init.st_dev, init.st_ino):
            raise RecoveryUnavailable("host namespace context required")


def _clocks() -> tuple[float, float]:
    wall, mono = time.time(), time.monotonic()
    if any(type(value) not in {int, float} or not math.isfinite(value) or value < 0
           for value in (wall, mono)):
        raise RecoveryUnavailable("recovery clock unavailable")
    return wall, mono


def _repository_name(name: str) -> bool:
    return name.partition(".")[0] in MODULES or name.startswith("swan_fleet_")


def _local_names() -> set[str]:
    return {name for name in sys.modules if name != __name__ and _repository_name(name)}


def _cold_cache() -> None:
    if _local_names():
        raise RecoveryUnavailable("repository module cache is not cold")


def _stamp(info: os.stat_result) -> tuple[int, ...]:
    return (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid,
        info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata(fd: int, kind: str) -> tuple[int, ...]:
    info = _stat(fd)
    modes = {0o700, 0o750, 0o755} if kind in {"directory", "binary"} else {0o600, 0o640, 0o644}
    predicate = stat.S_ISDIR if kind == "directory" else stat.S_ISREG
    if (not predicate(info.st_mode) or info.st_uid != 0 or info.st_gid != 0
            or stat.S_IMODE(info.st_mode) not in modes
            or kind != "directory" and info.st_nlink != 1 or os.get_inheritable(fd)):
        raise RecoveryUnavailable("unprotected recovery path")
    for name in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            os.getxattr(fd, name)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise RecoveryUnavailable("recovery ACL visibility unavailable") from None
        raise RecoveryUnavailable("recovery ACL is not permitted")
    if _stamp(_stat(fd)) != _stamp(info):
        raise RecoveryUnavailable("recovery metadata changed during inspection")
    return _stamp(info)


def _interpreter(fd: int) -> None:
    current, held = os.stat("/proc/thread-self/exe"), os.fstat(fd)
    if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino) or os.pread(fd, 4, 0) != b"\x7fELF":
        raise RecoveryUnavailable("current interpreter differs from held executable")


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise RecoveryUnavailable("duplicate recovery scope key")
        result[key] = value
    return result


def _reject(_value: str) -> None:
    raise RecoveryUnavailable("non-integer recovery scope number")


@dataclass(frozen=True)
class _Node:
    fd: int
    parent: int | None
    name: str
    kind: str
    identity: tuple[int, ...]


class RecoveryBundle:
    """Hold an independently pinned closed source snapshot through cleanup.

    Scope bytes are authenticated, not complete commissioning permission.
    No policy decode, provider request, service or installation action occurs.
    """

    def __init__(self, expected_sha256: str, *, expires_at: int) -> None:
        self._stack = ExitStack()
        self._nodes: dict[str, _Node] = {}
        self._loaded: dict[str, tuple[ModuleType, _Loader]] = {}
        self._closed, self._importing, self._ready, self._used = False, False, False, False
        self._pid, self._argv = os.getpid(), tuple(sys.argv)
        self._path, self._meta, self._hooks = tuple(sys.path), tuple(sys.meta_path), tuple(sys.path_hooks)
        self._deadline: float | None = None
        try:
            _runtime()
            _cold_cache()
            if not _sha(expected_sha256) or type(expires_at) is not int or not 0 < expires_at <= 9999999999:
                raise RecoveryUnavailable("independent scope digest and expiry required")
            wall, mono = _clocks()
            self._expires_at = expires_at
            self._expiry_deadline = mono + max(0, expires_at - wall)
            self._deadline = mono + AUTH_SECONDS
            raw = self._read(self._hold(SCOPE_PATH, "file"), MAX_SCOPE_BYTES)
            if hashlib.sha256(raw).hexdigest() != expected_sha256:
                raise RecoveryUnavailable("independent scope digest mismatch")
            value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs,
                parse_float=_reject, parse_constant=_reject)
            if (type(value) is not dict or set(value) != {"schema_version", "recovery_source_commit",
                    "python_profile", "python_sha256", "files", "expires_at", "commissioning"}
                    or type(value["schema_version"]) is not int or value["schema_version"] != 1
                    or type(value["recovery_source_commit"]) is not str
                    or re.fullmatch(r"[0-9a-f]{40}", value["recovery_source_commit"]) is None
                    or type(value["expires_at"]) is not int or value["expires_at"] != expires_at
                    or not _sha(value["python_sha256"])
                    or type(value["files"]) is not dict or set(value["files"]) != FILES
                    or any(not _sha(pin) for pin in value["files"].values())
                    or type(value["commissioning"]) is not dict or not value["commissioning"]):
                raise RecoveryUnavailable("incomplete recovery scope envelope")
            self.scope = self._scope = raw
            self.scope_sha256 = expected_sha256
            self.source_commit, self.python_profile = value["recovery_source_commit"], value["python_profile"]
            layout = _python_layout(self.python_profile)
            _runtime(self.python_profile)
            self._python = self._hold(layout[0], "binary")
            _interpreter(self._python.fd)
            if hashlib.sha256(self._read(self._python, MAX_PYTHON_BYTES)).hexdigest() != value["python_sha256"]:
                raise RecoveryUnavailable("interpreter digest mismatch")
            self._directory = self._hold(SOURCE_ROOT, "directory")
            self._inventory()
            sources: dict[str, bytes] = {}
            total = 0
            for name in sorted(FILES):
                raw = self._read(self._hold(SOURCE_ROOT + "/" + name, "file"), MAX_FILE_BYTES)
                total += len(raw)
                if total > MAX_SOURCE_BYTES or hashlib.sha256(raw).hexdigest() != value["files"][name]:
                    raise RecoveryUnavailable("source byte budget or digest mismatch")
                if name[:-3] in MODULES:
                    sources[name[:-3]] = raw
            self.sources = self._sources = MappingProxyType(sources)
            self._pins = (self.scope_sha256, self.source_commit, self.python_profile, layout,
                RECOVERY_ROOT, SOURCE_ROOT, SCOPE_PATH, INPUT_ROOT, FILES, MODULES, self._expires_at, self._expiry_deadline)
            self.check()
        except BaseException:
            self.close()
            raise RecoveryUnavailable("protected recovery source unavailable") from None

    def _budget(self) -> None:
        wall, mono = _clocks()
        if (wall >= self._expires_at or mono >= self._expiry_deadline
                or self._deadline is not None and mono >= self._deadline):
            raise RecoveryUnavailable("recovery scope expired or authentication budget exhausted")

    def _hold(self, path: str, kind: str) -> _Node:
        self._budget()
        full = PurePosixPath(path)
        if not full.is_absolute() or str(full) != path or ".." in full.parts:
            raise RecoveryUnavailable("noncanonical recovery path")
        parent = None
        for index in range(len(full.parts)):
            current = str(PurePosixPath(*full.parts[:index + 1]))
            item_kind = kind if index == len(full.parts) - 1 else "directory"
            if current not in self._nodes:
                name = "/" if index == 0 else full.parts[index]
                flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                if item_kind == "directory":
                    flags |= os.O_DIRECTORY
                fd = os.open(name, flags, dir_fd=parent)
                self._stack.callback(os.close, fd)
                self._nodes[current] = _Node(fd, parent, name, item_kind, _metadata(fd, item_kind))
            node = self._nodes[current]
            if node.kind != item_kind:
                raise RecoveryUnavailable("conflicting recovery path kinds")
            parent = node.fd
        return self._nodes[path]

    def _read(self, node: _Node, bound: int) -> bytes:
        if not 0 < os.fstat(node.fd).st_size <= bound:
            raise RecoveryUnavailable("recovery input size outside bound")
        raw = bytearray()
        while len(raw) <= bound:
            self._budget()
            block = os.read(node.fd, min(65536, bound + 1 - len(raw)))
            if not block:
                return bytes(raw)
            raw.extend(block)
        raise RecoveryUnavailable("recovery input byte budget exceeded")

    def _inventory(self) -> None:
        names: set[str] = set()
        with os.scandir(self._directory.fd) as entries:
            for entry in entries:
                self._budget()
                if entry.name not in FILES or entry.name in names:
                    raise RecoveryUnavailable("unexpected recovery source entry")
                names.add(entry.name)
        if names != FILES:
            raise RecoveryUnavailable("recovery source directory inventory differs")

    def check(self) -> None:
        """Recheck held source/runtime/import identities without rereading code."""
        try:
            _runtime(self.python_profile)
            self._budget()
            if (self._closed or os.getpid() != self._pid or tuple(sys.argv) != self._argv
                    or self.sources is not self._sources or self.scope is not self._scope
                    or self._pins != (self.scope_sha256, self.source_commit, self.python_profile,
                        _python_layout(self.python_profile), RECOVERY_ROOT, SOURCE_ROOT, SCOPE_PATH,
                        INPUT_ROOT, FILES, MODULES, self._expires_at, self._expiry_deadline)
                    or tuple(sys.path) != self._path or tuple(sys.path_hooks) != self._hooks
                    or tuple(sys.meta_path) != ((self._finder, *self._meta) if self._importing else self._meta)):
                raise RecoveryUnavailable("original recovery context changed")
            for node in self._nodes.values():
                if _metadata(node.fd, node.kind) != node.identity:
                    raise RecoveryUnavailable("retained recovery metadata changed")
                flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                if node.kind == "directory":
                    flags |= os.O_DIRECTORY
                named = os.open(node.name, flags, dir_fd=node.parent)
                try:
                    if _metadata(named, node.kind) != node.identity:
                        raise RecoveryUnavailable("recovery pathname changed")
                finally:
                    os.close(named)
            self._inventory()
            _interpreter(self._python.fd)
            if self._importing:
                if _local_names() != set(self._loaded) or self._ready and set(self._loaded) != MODULES:
                    raise RecoveryUnavailable("unreviewed or missing repository module")
                for name, (module, loader) in self._loaded.items():
                    origin = SOURCE_ROOT + "/" + name + ".py"
                    if (sys.modules.get(name) is not module or module.__name__ != name
                            or module.__file__ != origin or module.__loader__ is not loader
                            or module.__spec__ is None or module.__spec__.name != name
                            or module.__spec__.origin != origin or module.__spec__.loader is not loader
                            or module.__spec__.submodule_search_locations is not None):
                        raise RecoveryUnavailable("original recovery module displaced")
        except (OSError, ValueError, AttributeError):
            raise RecoveryUnavailable("protected recovery custody unavailable") from None

    def hold_input(self, name: str, expected_sha256: str) -> None:
        """Retain one fixed delivery input under an independent scope pin."""
        bounds = {"old.tar": 5 * 1024 * 1024, "new.tar": 5 * 1024 * 1024,
            "old-policy.json": 512 * 1024, "new-policy.json": 512 * 1024,
            "old-launch.json": 64 * 1024, "new-launch.json": 64 * 1024,
            "old-launch.service": 16 * 1024, "new-launch.service": 16 * 1024}
        if type(name) is not str or name not in bounds or not _sha(expected_sha256):
            raise RecoveryUnavailable("fixed pinned recovery input required")
        self.check()
        path = INPUT_ROOT + "/" + name
        if path in self._nodes:
            raise RecoveryUnavailable("recovery input already retained")
        raw = self._read(self._hold(path, "file"), bounds[name])
        if hashlib.sha256(raw).hexdigest() != expected_sha256:
            raise RecoveryUnavailable("recovery input digest mismatch")
        self.check()

    @contextmanager
    def imports(self) -> Iterator[MappingProxyType[str, ModuleType]]:
        """Load one exact closure from retained bytes; never add a search path."""
        if self._used:
            raise RecoveryUnavailable("recovery imports are single-use")
        self.check()
        _cold_cache()
        self._used = True
        self._finder = _Finder(self)
        self._importing = True
        sys.meta_path.insert(0, self._finder)
        try:
            for name in sorted(MODULES):
                importlib.import_module(name)
            self._ready = True
            self.check()
            self._deadline = None  # Authentication only; independent expiry stays active.
            yield MappingProxyType({name: row[0] for name, row in self._loaded.items()})
            self.check()
        finally:
            if self._finder in sys.meta_path:
                sys.meta_path.remove(self._finder)
            for name, (module, _) in self._loaded.items():
                if sys.modules.get(name) is module:
                    del sys.modules[name]
            self._importing = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()

    def __enter__(self) -> RecoveryBundle:
        return self

    def __exit__(self, *_args: object) -> None:
        try:
            self.check()
        finally:
            self.close()


class _Loader(importlib.abc.Loader):
    def __init__(self, bundle: RecoveryBundle, name: str) -> None:
        self.bundle, self.name, self.used = bundle, name, False

    def create_module(self, spec: Any) -> None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        if self.used:
            raise RecoveryUnavailable("recovery source loader cannot reload")
        self.used = True
        module.__file__ = SOURCE_ROOT + "/" + self.name + ".py"
        self.bundle._loaded[self.name] = module, self
        self.bundle.check()
        exec(compile(self.bundle.sources[self.name], module.__file__, "exec", dont_inherit=True),
            module.__dict__)
        self.bundle.check()


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, bundle: RecoveryBundle) -> None:
        self.bundle = bundle

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname in MODULES:
            if path is not None or target is not None or fullname in self.bundle._loaded:
                raise RecoveryUnavailable("recovery reload or package rejected")
            return importlib.machinery.ModuleSpec(fullname, _Loader(self.bundle, fullname),
                origin=SOURCE_ROOT + "/" + fullname + ".py", is_package=False)
        if _repository_name(fullname):
            raise RecoveryUnavailable("unreviewed recovery module")
        return None


def main() -> int:
    """Run one explicitly scoped transaction; publish success only after cleanup."""
    try:
        invocation = tuple(sys.argv)
        mode, pin, expires_at = _arguments(sys.argv[1:])
        with RecoveryBundle(pin, expires_at=expires_at) as bundle, bundle.imports() as modules:
            if tuple(sys.argv) != invocation:
                raise RecoveryUnavailable("parsed recovery invocation changed")
            commissioning = modules["swan_fleet_commissioning"]
            _envelope, scope = commissioning._scope(bundle.scope)
            for generation in ("old", "new"):
                bundle.hold_input(generation + ".tar", scope[generation]["archive_sha256"])
                bundle.hold_input(generation + "-policy.json", scope[generation]["policy_sha256"])
            preparation = mode in {"prepare-launch", "recover-launch"}
            if preparation and scope["schema_version"] != 2:
                raise RecoveryUnavailable("launcher preparation requires maintenance scope")
            if scope["schema_version"] == 2:
                for generation in ("old", "new"):
                    bundle.hold_input(generation + "-launch.json",
                        scope["launcher"][generation + "_policy_sha256"])
                    bundle.hold_input(generation + "-launch.service",
                        scope["launcher"][generation + "_unit_sha256"])
            bundle.check()
            operation = commissioning.prepare_launch if preparation else commissioning.commission
            result = operation(bundle.scope, source_check=bundle.check,
                recover=mode in {"recover", "recover-launch"})
            bundle.check()
        raw = json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
        if type(result) is not dict or len(raw.encode("utf-8")) > 4096:
            raise RecoveryUnavailable("bounded recovery result unavailable")
        sys.stdout.write(raw)
        sys.stdout.flush()
        return 0
    except (Exception, KeyboardInterrupt):
        try:
            sys.stderr.write("c-models: protected recovery unavailable; preserve all artifacts\n")
            sys.stderr.flush()
        except (OSError, ValueError, KeyboardInterrupt):
            pass
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
