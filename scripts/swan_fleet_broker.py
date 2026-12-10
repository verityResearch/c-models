#!/usr/bin/env python3
"""Cold protected broker entry; source only until separately approved installation.

Only stdlib imports precede protected source validation. The trusted bootstrap,
interpreter/OS and root administrator are assumptions, not self-attestation.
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
import os
from pathlib import PurePosixPath
import re
import signal
import stat
import sys
import threading
import time
from types import MappingProxyType, ModuleType
from typing import Any, Iterator

BROKER_ROOT = "/usr/local/libexec/c-models-fleet-broker"
MANIFEST_PATH = "/etc/c-models-fleet/bootstrap.json"
PYTHON_PATH = "/usr/bin/python3.12"
STDLIB_PATH = ("/usr/lib/python312.zip", "/usr/lib/python3.12", "/usr/lib/python3.12/lib-dynload")
PYTHON_PREFIXES = {
    "system-usr-3.12": "/usr",
    "cmodels-opt-3.12": "/opt/cmodels-python-3.12",
    "cmodels-opt-3.12.14": "/opt/cmodels-python-3.12.14",
}
MODULES = frozenset({
    "swan_fleet_account_census", "swan_fleet_activated_docker", "swan_fleet_assembly",
    "swan_fleet_cgroups", "swan_fleet_config", "swan_fleet_container_placement",
    "swan_fleet_coordinator", "swan_fleet_daemon_census", "swan_fleet_default_daemon",
    "swan_fleet_docker", "swan_fleet_gate", "swan_fleet_host_activity",
    "swan_fleet_identity", "swan_fleet_label_api", "swan_fleet_labels",
    "swan_fleet_launch", "swan_fleet_operator", "swan_fleet_policy",
    "swan_fleet_private_daemon", "swan_fleet_resources", "swan_fleet_runtime",
    "swan_fleet_server", "swan_fleet_service", "swan_fleet_subtree",
    "swan_fleet_work", "swan_runner_archive",
    "swan_fleet_work_selection", "build_english_judge_conversion_review_source_closure",
})
FILES = frozenset({"swan_fleet_broker.py", *(name + ".py" for name in MODULES)})
MAX_FILE_BYTES = 1024 * 1024
MAX_SOURCE_BYTES = 4 * 1024 * 1024
MAX_MANIFEST_BYTES = 16384
MAX_PYTHON_BYTES = 128 * 1024 * 1024
STARTUP_SECONDS = 10.0
_stat = os.fstat


class BootstrapUnavailable(ValueError):
    """No native admission may rely on unavailable source/runtime custody."""


def _arguments(args: list[str]) -> tuple[str | None, tuple[str, ...] | None]:
    """Closed entry grammar; the actual client replays its complete wire checks."""
    if (type(args) is not list or len(args) > 132
            or any(type(arg) is not str or not arg or "\0" in arg
                or any(0xd800 <= ord(c) <= 0xdfff for c in arg) for arg in args)):
        raise BootstrapUnavailable("invalid entry arguments")
    if not args:
        return None, None
    if args[:1] != ["operator"] or len(args) < 2:
        raise BootstrapUnavailable("explicit operator grammar required")
    action = args[1]
    if action in {"status", "drain", "resume"} and len(args) == 2:
        return action, None
    if action != "work" or len(args) < 4 or args[2] != "--":
        raise BootstrapUnavailable("explicit bounded work argv required")
    argv = args[3:]
    path = PurePosixPath(argv[0])
    if (len(argv) > 128 or sum(len(arg.encode("utf-8")) for arg in argv) > 2048
            or not path.is_absolute() or str(path) != argv[0] or ".." in path.parts
            or len(path.parts) > 32
            or argv[0] == "/" or argv[0].startswith("//") or "\\" in argv[0]
            or any(ord(c) < 32 or ord(c) == 127 for c in argv[0])):
        raise BootstrapUnavailable("invalid literal work arguments")
    wire = json.dumps({"action": action, "argv": argv}, ensure_ascii=False, separators=(",", ":")) + "\n"
    if len(wire.encode("utf-8")) > 4096:
        raise BootstrapUnavailable("operator frame exceeds bound")
    return action, tuple(argv)


def _python_layout(profile: str) -> tuple[str, str, tuple[str, ...]]:
    if type(profile) is not str or profile not in PYTHON_PREFIXES:
        raise BootstrapUnavailable("explicit reviewed interpreter profile required")
    prefix = PYTHON_PREFIXES[profile]
    if profile == "system-usr-3.12":
        return PYTHON_PATH, prefix, STDLIB_PATH
    return (prefix + "/bin/python3.12", prefix,
        (prefix + "/lib/python312.zip", prefix + "/lib/python3.12", prefix + "/lib/python3.12/lib-dynload"))


def _runtime(profile: str | None = None) -> None:
    if (sys.platform != "linux" or sys.version_info[:2] != (3, 12)
            or not sys.flags.isolated or not sys.flags.no_site or not sys.flags.dont_write_bytecode
            or sys.dont_write_bytecode is not True or sys.prefix != sys.base_prefix
            or sys.argv[:1] != [BROKER_ROOT + "/swan_fleet_broker.py"]
            or os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
            or __file__ != BROKER_ROOT + "/swan_fleet_broker.py"
            or threading.current_thread() is not threading.main_thread()):
        raise BootstrapUnavailable("cold fixed isolated root runtime required")
    layouts = tuple(_python_layout(name) for name in PYTHON_PREFIXES) if profile is None else (_python_layout(profile),)
    if (sys.executable, sys.prefix, tuple(sys.path)) not in layouts:
        raise BootstrapUnavailable("runtime differs from reviewed interpreter profile")
    _arguments(sys.argv[1:])
    for kind in ("net", "mnt", "pid"):
        own, init = os.stat(f"/proc/thread-self/ns/{kind}"), os.stat(f"/proc/1/ns/{kind}")
        if (own.st_dev, own.st_ino) != (init.st_dev, init.st_ino):
            raise BootstrapUnavailable("host namespace context required")


def _repository_name(name: str) -> bool:
    return name.partition(".")[0] in MODULES or name.startswith("swan_fleet_")


def _local_names() -> set[str]:
    return {name for name in sys.modules if name != __name__ and _repository_name(name)}


def _cold_cache() -> None:
    if _local_names():
        raise BootstrapUnavailable("repository module cache is not cold")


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
        raise BootstrapUnavailable("unprotected bootstrap path")
    for name in ("system.posix_acl_access", "system.posix_acl_default"):
        try:
            os.getxattr(fd, name)
        except OSError as exc:
            if exc.errno == errno.ENODATA:
                continue
            raise BootstrapUnavailable("bootstrap ACL visibility unavailable") from None
        raise BootstrapUnavailable("bootstrap ACL is not permitted")
    if _stamp(_stat(fd)) != _stamp(info):
        raise BootstrapUnavailable("bootstrap metadata changed during inspection")
    return _stamp(info)


def _interpreter(fd: int) -> None:
    current = os.stat("/proc/thread-self/exe")
    held = os.fstat(fd)
    if (current.st_dev, current.st_ino) != (held.st_dev, held.st_ino) or os.pread(fd, 4, 0) != b"\x7fELF":
        raise BootstrapUnavailable("current interpreter differs from the held executable")


@dataclass(frozen=True)
class _Node:
    fd: int
    parent: int | None
    name: str
    kind: str
    identity: tuple[int, ...]


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise BootstrapUnavailable("duplicate manifest key")
        value[key] = item
    return value


def _reject(_value: str) -> None:
    raise BootstrapUnavailable("non-integer manifest number")


def _sha(value: object) -> bool:
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


class Bundle:
    """Retain one exact protected release snapshot and its loaded module objects."""

    def __init__(self) -> None:
        self._stack = ExitStack()
        self._nodes: dict[str, _Node] = {}
        self._loaded: dict[str, tuple[ModuleType, _Loader]] = {}
        self._closed, self._importing, self._ready = False, False, False
        self._pid = os.getpid()
        self._argv = tuple(sys.argv)
        self._deadline: float | None = time.monotonic() + STARTUP_SECONDS
        self._path, self._meta, self._hooks = tuple(sys.path), tuple(sys.meta_path), tuple(sys.path_hooks)
        try:
            _runtime()
            _cold_cache()
            manifest = self._hold(MANIFEST_PATH, "file")
            raw = self._read(manifest, MAX_MANIFEST_BYTES)
            value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_pairs,
                parse_float=_reject, parse_constant=_reject)
            if (type(value) is not dict or set(value) != {"schema_version", "source_commit",
                    "policy_sha256", "python_sha256", "python_profile", "files"}
                    or type(value["schema_version"]) is not int or value["schema_version"] != 2
                    or type(value["source_commit"]) is not str
                    or re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", value["source_commit"]) is None
                    or not _sha(value["policy_sha256"]) or not _sha(value["python_sha256"])
                    or type(value["files"]) is not dict or set(value["files"]) != FILES
                    or any(not _sha(pin) for pin in value["files"].values())):
                raise BootstrapUnavailable("incomplete or malformed release manifest")
            self.policy_sha256, self.source_commit = value["policy_sha256"], value["source_commit"]
            self.python_profile = value["python_profile"]
            layout = _python_layout(self.python_profile)
            _runtime(self.python_profile)
            self._python = self._hold(layout[0], "binary")
            _interpreter(self._python.fd)
            if hashlib.sha256(self._read(self._python, MAX_PYTHON_BYTES)).hexdigest() != value["python_sha256"]:
                raise BootstrapUnavailable("interpreter digest mismatch")
            self._directory = self._hold(BROKER_ROOT, "directory")
            self._inventory()
            sources: dict[str, bytes] = {}
            total = 0
            for name in sorted(FILES):
                node = self._hold(BROKER_ROOT + "/" + name, "file")
                data = self._read(node, MAX_FILE_BYTES)
                total += len(data)
                if total > MAX_SOURCE_BYTES or hashlib.sha256(data).hexdigest() != value["files"][name]:
                    raise BootstrapUnavailable("source byte budget or digest mismatch")
                if name != "swan_fleet_broker.py": sources[name[:-3]] = data
            self.sources = self._sources = MappingProxyType(sources)
            self._pins = (self.policy_sha256, self.source_commit, BROKER_ROOT, MANIFEST_PATH,
                self.python_profile, layout)
            self.check()
        except BaseException:
            self.close()
            raise BootstrapUnavailable("protected broker release unavailable") from None

    def _budget(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise BootstrapUnavailable("bootstrap budget exhausted")

    def _hold(self, path: str, kind: str) -> _Node:
        self._budget()
        full = PurePosixPath(path)
        if not full.is_absolute() or str(full) != path or ".." in full.parts:
            raise BootstrapUnavailable("noncanonical bootstrap path")
        parent = None
        for index in range(len(full.parts)):
            current = str(PurePosixPath(*full.parts[:index + 1]))
            item_kind = kind if index == len(full.parts) - 1 else "directory"
            if current not in self._nodes:
                name = "/" if index == 0 else full.parts[index]
                flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                if item_kind == "directory": flags |= os.O_DIRECTORY
                fd = os.open(name, flags, dir_fd=parent)
                self._stack.callback(os.close, fd)
                self._nodes[current] = _Node(fd, parent, name, item_kind, _metadata(fd, item_kind))
            node = self._nodes[current]
            if node.kind != item_kind:
                raise BootstrapUnavailable("conflicting path kinds")
            parent = node.fd
        return self._nodes[path]

    def _read(self, node: _Node, bound: int) -> bytes:
        if not 0 < os.fstat(node.fd).st_size <= bound:
            raise BootstrapUnavailable("bootstrap input size outside bound")
        raw = bytearray()
        while len(raw) <= bound:
            self._budget()
            block = os.read(node.fd, min(65536, bound + 1 - len(raw)))
            if not block: return bytes(raw)
            raw.extend(block)
        raise BootstrapUnavailable("bootstrap input byte budget exceeded")

    def _inventory(self) -> None:
        names: set[str] = set()
        with os.scandir(self._directory.fd) as scan:
            for item in scan:
                if item.name not in FILES or item.name in names:
                    raise BootstrapUnavailable("unexpected source directory entry")
                names.add(item.name)
        if names != FILES:
            raise BootstrapUnavailable("source directory is incomplete")

    def check(self) -> None:
        """Recheck retained custody/search state without rereading source code."""
        try:
            _runtime(self.python_profile)
            self._budget()
            if (self._closed or os.getpid() != self._pid or self.sources is not self._sources
                    or tuple(sys.argv) != self._argv
                    or self._pins != (self.policy_sha256, self.source_commit, BROKER_ROOT, MANIFEST_PATH,
                        self.python_profile, _python_layout(self.python_profile))
                    or tuple(sys.path) != self._path or tuple(sys.path_hooks) != self._hooks
                    or tuple(sys.meta_path) != ((self._finder, *self._meta) if self._importing else self._meta)):
                raise BootstrapUnavailable("original bootstrap context changed")
            for node in self._nodes.values():
                if _metadata(node.fd, node.kind) != node.identity:
                    raise BootstrapUnavailable("retained source metadata changed")
                flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
                if node.kind == "directory": flags |= os.O_DIRECTORY
                named = os.open(node.name, flags, dir_fd=node.parent)
                try:
                    if _metadata(named, node.kind) != node.identity:
                        raise BootstrapUnavailable("source pathname changed")
                finally: os.close(named)
            self._inventory()
            _interpreter(self._python.fd)
            if self._importing:
                if _local_names() != set(self._loaded) or self._ready and set(self._loaded) != MODULES:
                    raise BootstrapUnavailable("unreviewed or missing repository module")
                for name, (module, loader) in self._loaded.items():
                    if (sys.modules.get(name) is not module or module.__name__ != name
                            or module.__file__ != BROKER_ROOT + "/" + name + ".py"
                            or module.__loader__ is not loader or module.__spec__ is None
                            or module.__spec__.loader is not loader):
                        raise BootstrapUnavailable("original loaded module displaced")
        except (OSError, ValueError, AttributeError):
            raise BootstrapUnavailable("protected broker custody unavailable") from None

    @contextmanager
    def imports(self) -> Iterator[MappingProxyType[str, ModuleType]]:
        """Load each reviewed module once from retained bytes, never path/pycache."""
        if self._importing or self._loaded:
            raise BootstrapUnavailable("bootstrap imports are single-use")
        _cold_cache()
        self._finder = _Finder(self)
        self._importing = True
        sys.meta_path.insert(0, self._finder)
        try:
            for name in sorted(MODULES): importlib.import_module(name)
            self._ready = True
            self.check()
            self._deadline = None
            yield MappingProxyType({name: record[0] for name, record in self._loaded.items()})
            self.check()
        finally:
            if self._finder in sys.meta_path: sys.meta_path.remove(self._finder)
            for name, (module, _) in self._loaded.items():
                if sys.modules.get(name) is module: del sys.modules[name]
            self._importing = False

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stack.close()

    def __enter__(self) -> Bundle: return self
    def __exit__(self, *_args: object) -> None: self.close()


class _Loader(importlib.abc.Loader):
    def __init__(self, bundle: Bundle, name: str) -> None:
        self.bundle, self.name, self.used = bundle, name, False

    def create_module(self, spec: Any) -> None: return None

    def exec_module(self, module: ModuleType) -> None:
        if self.used: raise BootstrapUnavailable("source loader cannot reload")
        self.used = True
        module.__file__ = BROKER_ROOT + "/" + self.name + ".py"
        self.bundle._loaded[self.name] = module, self
        self.bundle.check()
        code = compile(self.bundle.sources[self.name], module.__file__, "exec", dont_inherit=True)
        exec(code, module.__dict__)
        self.bundle.check()


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, bundle: Bundle) -> None: self.bundle = bundle

    def find_spec(self, fullname: str, path: Any = None, target: Any = None) -> Any:
        if fullname in MODULES:
            if path is not None or target is not None or fullname in self.bundle._loaded:
                raise BootstrapUnavailable("repository source reload or package rejected")
            return importlib.machinery.ModuleSpec(fullname, _Loader(self.bundle, fullname),
                origin=BROKER_ROOT + "/" + fullname + ".py", is_package=False)
        if _repository_name(fullname):
            raise BootstrapUnavailable("unreviewed repository module")
        return None


def _operator_entry(action: str, argv: tuple[str, ...] | None, invocation: tuple[str, ...]) -> int:
    """One protected client request; defer publication until custody cleanup."""
    may_have_run = False
    error, code = "OperatorUnavailable", None
    known_error: Exception | None = None
    try:
        with Bundle() as bundle, bundle.imports() as modules:
            if tuple(sys.argv) != invocation:
                raise BootstrapUnavailable("parsed invocation changed")
            client = modules["swan_fleet_operator"]
            bundle.check()
            may_have_run = True  # Unexpected library/cleanup faults cannot prove no send.
            try:
                result = client.operator_request(action,
                    argv=list(argv) if argv is not None else None, source_check=bundle.check)
            except client.OperatorUnavailable as exc:
                known_error = exc
                may_have_run = exc.request_may_have_run is not False
                if isinstance(exc, client.OperatorRejected) and exc.code in client.ERROR_CODES:
                    error, code = "OperatorRejected", exc.code
                raise
            bundle.check()
        # Never publish ACK/status while a context-manager custody check is pending.
        raw = json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n"
        if len(raw.encode("utf-8")) > 4096:
            raise BootstrapUnavailable("operator output exceeds bound")
        sys.stdout.write(raw)
        sys.stdout.flush()
        return 0
    except (Exception, KeyboardInterrupt) as exc:
        if exc is not known_error:
            error, code = "OperatorUnavailable", None
        value: dict[str, Any] = {"ok": False, "error": error, "request_may_have_run": may_have_run}
        if code is not None: value["code"] = code
        _failure(value)
        return 77 if code is not None else 78


def _failure(value: dict[str, Any]) -> None:
    try:
        sys.stderr.write(json.dumps(value, separators=(",", ":")) + "\n")
        sys.stderr.flush()
    except (OSError, ValueError, KeyboardInterrupt):
        pass  # Lost diagnostics never authorize retry or change the failed exit.


def main() -> int:
    """Fixed service/operator entry; deployment and OS trust remain external."""
    try:
        invocation = tuple(sys.argv)
        action, argv = _arguments(list(invocation[1:]))
    except (ValueError, TypeError, RecursionError):
        _failure({"ok": False, "error": "UsageError", "request_may_have_run": False})
        return 64
    if action is not None:
        return _operator_entry(action, argv, invocation)
    phase = "bootstrap"
    try:
        with Bundle() as bundle, bundle.imports() as modules:
            if tuple(sys.argv) != invocation:
                raise BootstrapUnavailable("parsed invocation changed")
            phase = "policy"
            policy = modules["swan_fleet_config"].load_policy(bundle.policy_sha256)
            bundle.check()
            phase = "server"
            with modules["swan_fleet_server"].FleetServer(policy, source_check=bundle.check) as owner:
                previous = {}
                try:
                    for signum in (signal.SIGTERM, signal.SIGINT):
                        previous[signum] = signal.signal(signum, lambda _signum, _frame: owner.request_stop())
                    owner.run()
                finally:
                    for signum, handler in previous.items(): signal.signal(signum, handler)
            phase = "cleanup"
            bundle.check()
        return 0
    except Exception:
        _failure({"ok": False, "error": "BrokerUnavailable", "phase": phase})
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
