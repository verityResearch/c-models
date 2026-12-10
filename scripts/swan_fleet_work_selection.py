"""Reviewed work selection and retained source/data observers; no executing CLI."""

from __future__ import annotations

from contextlib import ExitStack
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
import errno
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import stat
import time

from build_english_judge_conversion_review_source_closure import OfflineGitObjects, _run_bounded_git
from swan_fleet_gate import FleetUnavailable
import swan_fleet_policy as protected

MAX_COMMANDS = 16
MAX_SOURCE_FILES = 256
MAX_INPUTS = 32
MAX_OUTPUTS = 8
MAX_SOURCE_BYTES = 32 * 1024 * 1024
MAX_FILE_BYTES = 8 * 1024 * 1024
MAX_INPUT_BYTES = 8 * 1024**3
MAX_TOTAL_INPUT_BYTES = 16 * 1024**3
MAX_BINARY_BYTES = 128 * 1024 * 1024
MAX_COMMITS = 1024
MAX_GIT_BYTES = 64 * 1024 * 1024
SELECTION_SECONDS = 15.0
_stat = os.fstat


@dataclass(frozen=True)
class InputPin:
    """Exact reviewed input bytes; a digest alone does not approve data use."""

    path: str
    size: int
    sha256: str


@dataclass(frozen=True)
class WorkCommand:
    """Reviewed semantics/closure and data eligibility are independent obligations."""

    argv: tuple[str, ...]
    executable_sha256: str
    source_files: tuple[str, ...]
    inputs: tuple[InputPin, ...]
    outputs: tuple[str, ...]


@dataclass(frozen=True)
class SelectionPolicy:
    """Independently reviewed source/mainline identity and command catalog."""

    repo_root: str
    source_commit: str
    mainline_commit: str
    source_owner_uid: int
    git_sha256: str
    commands: tuple[WorkCommand, ...]


def _path(path: str, *, absolute: bool = True) -> None:
    if type(path) is not str or re.fullmatch(r"[A-Za-z0-9_./-]+", path) is None:
        raise FleetUnavailable("work access paths cannot contain unit specifiers")
    protected._canonical(path, absolute=absolute)


def _overlap(a: str, b: str) -> bool:
    x, y = PurePosixPath(a), PurePosixPath(b)
    return x == y or x in y.parents or y in x.parents


def validate_policy(p: SelectionPolicy) -> None:
    """Validate explicit immutable approval shape, without inspecting any host."""
    if (type(p) is not SelectionPolicy or type(p.commands) is not tuple
            or not 1 <= len(p.commands) <= MAX_COMMANDS
            or type(p.source_owner_uid) is not int or not 0 <= p.source_owner_uid < 2**32 - 1
            or any(type(oid) is not str or re.fullmatch(r"[0-9a-f]{40}", oid) is None
                   for oid in (p.source_commit, p.mainline_commit)) or not protected._sha(p.git_sha256)):
        raise FleetUnavailable("complete reviewed work-selection policy required")
    _path(p.repo_root)
    protected_paths = [p.repo_root + "/.git", "/usr/bin/git", "/etc/c-models-fleet",
        "/usr/local/libexec/c-models-fleet", "/usr/local/libexec/c-models-fleet-broker"]
    seen = set()
    for command in p.commands:
        if (type(command) is not WorkCommand or type(command.argv) is not tuple
                or not 0 < len(command.argv) <= 128
                or any(type(arg) is not str or not arg or "\0" in arg
                    or any(0xd800 <= ord(char) <= 0xdfff for char in arg) for arg in command.argv)
                or sum(len(arg.encode("utf-8", "strict")) for arg in command.argv) > 2048
                or command.argv in seen or not protected._sha(command.executable_sha256)
                or type(command.source_files) is not tuple or not 1 <= len(command.source_files) <= MAX_SOURCE_FILES
                or any(type(path) is not str for path in command.source_files)
                or len(set(command.source_files)) != len(command.source_files)
                or type(command.inputs) is not tuple or len(command.inputs) > MAX_INPUTS
                or type(command.outputs) is not tuple or not 1 <= len(command.outputs) <= MAX_OUTPUTS
                or any(type(path) is not str for path in command.outputs)):
            raise FleetUnavailable("complete unique work command required")
        seen.add(command.argv)
        _path(command.argv[0])
        for path in command.source_files: _path(path, absolute=False)
        input_paths = []
        for item in command.inputs:
            if (type(item) is not InputPin or type(item.size) is not int
                    or not 0 <= item.size <= MAX_INPUT_BYTES or not protected._sha(item.sha256)):
                raise FleetUnavailable("explicit bounded work input pin required")
            _path(item.path)
            input_paths.append(item.path)
        if (len(set(input_paths)) != len(input_paths)
                or sum(item.size for item in command.inputs) > MAX_TOTAL_INPUT_BYTES
                or len(set(command.outputs)) != len(command.outputs)):
            raise FleetUnavailable("duplicate or oversized work access policy")
        for output in command.outputs:
            _path(output)
        protected_paths.extend((command.argv[0], *input_paths,
            *(p.repo_root + "/" + path for path in command.source_files)))
    root = PurePosixPath(p.repo_root)
    for command in p.commands:
        for output in command.outputs:
            if (PurePosixPath(output) in (root, *root.parents)
                    or any(_overlap(output, path) for path in protected_paths)):
                raise FleetUnavailable("writable work output overlaps protected content")
            if any(other != output and _overlap(output, other) for other in command.outputs):
                raise FleetUnavailable("work output directories overlap")


def select_command(p: SelectionPolicy, args: list[str]) -> WorkCommand:
    validate_policy(p)
    if type(args) is not list or any(type(arg) is not str for arg in args):
        raise FleetUnavailable("literal work arguments required")
    for command in p.commands:
        if command.argv == tuple(args): return command
    raise FleetUnavailable("work command is not in the reviewed catalog")


def _tree(raw: bytes) -> dict[bytes, tuple[bytes, str]]:
    """Parse authenticated SHA1 tree bytes without trusting a separate listing."""
    entries: dict[bytes, tuple[bytes, str]] = {}
    position = 0
    while position < len(raw):
        end = raw.index(b"\0", position)
        mode, name = raw[position:end].split(b" ", 1)
        if (not name or b"/" in name or name in {b".", b".."} or name in entries
                or mode not in {b"40000", b"100644", b"100755", b"120000", b"160000"}
                or end + 21 > len(raw) or len(entries) >= 16384):
            raise FleetUnavailable("malformed source tree")
        entries[name] = mode, raw[end + 1:end + 21].hex()
        position = end + 21
    return entries


def _commit(raw: bytes) -> tuple[str, tuple[str, ...]]:
    header = raw.split(b"\n\n", 1)[0].split(b"\n")
    if not header or re.fullmatch(rb"tree [0-9a-f]{40}", header[0]) is None:
        raise FleetUnavailable("commit tree unavailable")
    parents = tuple(line[7:].decode("ascii") for line in header if line.startswith(b"parent "))
    if (sum(line.startswith(b"tree ") for line in header) != 1
            or len(parents) > 64 or len(set(parents)) != len(parents)
            or any(re.fullmatch(r"[0-9a-f]{40}", parent) is None for parent in parents)):
        raise FleetUnavailable("commit ancestry malformed")
    return header[0][5:].decode("ascii"), parents


@dataclass(frozen=True)
class _Node:
    fd: int
    path: str
    kind: str
    stamp: tuple[int, ...]


class SelectedWork:
    """Retain reviewed command/source/input/output custody; never launch or repair."""

    def __init__(self, policy: SelectionPolicy, args: list[str], *, uid: int, gid: int):
        self._stack = ExitStack()
        self._nodes: dict[str, _Node] = {}
        self.closed = False
        self.policy = self._policy = policy
        self.command = self._command = select_command(policy, args)
        self.argv = self._argv = self.command.argv
        self.uid, self.gid = uid, gid
        self._ids = (uid, gid)
        self._deadline: float | None = time.monotonic() + SELECTION_SECONDS
        try:
            if (any(type(value) is not int or not 0 < value < 2**32 - 1 for value in (uid, gid))
                    or uid == policy.source_owner_uid):
                raise FleetUnavailable("separate non-root work account required")
            self._hold(policy.repo_root, "directory")
            binary = self._hold("/usr/bin/git", "binary")
            self._digest(binary, MAX_BINARY_BYTES, policy.git_sha256)
            executable = self._hold(self.argv[0], "binary")
            self._digest(executable, MAX_BINARY_BYTES, self.command.executable_sha256)
            expected = self._sources()
            for path, data in expected.items():
                node = self._hold(policy.repo_root + "/" + path, "file")
                self._digest(node, MAX_FILE_BYTES, hashlib.sha256(data).hexdigest(), size=len(data))
            for pin in self.command.inputs:
                self._digest(self._hold(pin.path, "file"), MAX_INPUT_BYTES, pin.sha256, size=pin.size)
            for path in self.command.outputs: self._hold(path, "output")
            self.check()
            self._deadline = None
        except BaseException as error:
            self.close()
            if isinstance(error, Exception):
                raise FleetUnavailable("work selection unavailable; no launch performed") from None
            raise

    def _budget(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise FleetUnavailable("work selection deadline exhausted")

    def _metadata(self, fd: int, kind: str) -> tuple[int, ...]:
        self._budget()
        info = _stat(fd)
        directory = kind in {"directory", "output"}
        if (not (stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode))
                or info.st_mode & 0o7022 or (not directory and info.st_nlink != 1)
                or info.st_uid not in ({self.uid} if kind == "output" else {0, self.policy.source_owner_uid})
                or (kind == "output" and info.st_gid != self.gid)
                or os.get_inheritable(fd)):
            raise FleetUnavailable("work access ownership/type/mode unavailable")
        shift = 6 if info.st_uid == self.uid else 3 if info.st_gid == self.gid else 0
        wanted = 7 if kind == "output" else 5 if directory or kind == "binary" else 4
        if ((info.st_mode >> shift) & wanted) != wanted:
            raise FleetUnavailable("work account lacks declared access")
        for name in ("system.posix_acl_access", "system.posix_acl_default"):
            try: os.getxattr(fd, name)
            except OSError as error:
                if error.errno == errno.ENODATA: continue
                raise FleetUnavailable("work access ACL visibility unavailable") from error
            raise FleetUnavailable("expanded work access ACL denied")
        base = (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_gid)
        return base if kind == "output" else (*base, info.st_nlink, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def _hold(self, path: str, kind: str) -> _Node:
        if path in self._nodes:
            node = self._nodes[path]
            if node.kind != kind: raise FleetUnavailable("conflicting work path kinds")
            return node
        parent = None if path == "/" else self._hold(str(PurePosixPath(path).parent), "directory").fd
        fd = os.open(path if parent is None else PurePosixPath(path).name,
            os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK |
            (os.O_DIRECTORY if kind in {"directory", "output"} else 0), dir_fd=parent)
        self._stack.callback(os.close, fd)
        node = _Node(fd, path, kind, self._metadata(fd, kind))
        self._nodes[path] = node
        return node

    def _digest(self, node: _Node, maximum: int, pin: str, *, size: int | None = None) -> None:
        info = _stat(node.fd)
        if not 0 <= info.st_size <= maximum or (size is not None and info.st_size != size):
            raise FleetUnavailable("work file byte bound differs")
        if node.kind == "binary" and os.pread(node.fd, 4, 0) != b"\x7fELF":
            raise FleetUnavailable("work executable is not a native ELF")
        digest = hashlib.sha256()
        position = 0
        while position < info.st_size:
            self._budget()
            raw = os.pread(node.fd, min(65536, info.st_size - position), position)
            if not raw: raise FleetUnavailable("work file read incomplete")
            digest.update(raw)
            position += len(raw)
        if digest.hexdigest() != pin or self._metadata(node.fd, node.kind) != node.stamp:
            raise FleetUnavailable("work file bytes or metadata differ")

    def _sources(self) -> dict[str, bytes]:
        # Trust only this explicitly reviewed owner/root. Never wildcard Git's
        # safe-directory policy, inherit config overrides or enable lazy fetch.
        def runner(args: Sequence[str], limit: int) -> bytes:
            self._budget()
            result = _run_bounded_git((args[0], "-c", "safe.directory=" + self.policy.repo_root, *args[1:]), limit)
            self._budget()
            return result
        reader = OfflineGitObjects(Path(self.policy.repo_root), runner=runner)
        count = 0
        cache: dict[tuple[str, str], bytes] = {}
        def read(oid: str, kind: str, maximum: int) -> bytes:
            nonlocal count
            key = oid, kind
            if key not in cache:
                self._budget()
                raw = reader.object_bytes(oid, kind, maximum)
                count += len(raw)
                if count > MAX_GIT_BYTES: raise FleetUnavailable("work Git byte bound exceeded")
                cache[key] = raw
            return cache[key]
        pending, seen = deque([self.policy.mainline_commit]), set()
        root = None
        while pending:
            oid = pending.popleft()
            if oid in seen: continue
            if len(seen) >= MAX_COMMITS: raise FleetUnavailable("work ancestry bound exceeded")
            seen.add(oid)
            tree, parents = _commit(read(oid, "commit", 256 * 1024))
            if oid == self.policy.source_commit:
                root = tree
                break
            pending.extend(parents)
        if root is None: raise FleetUnavailable("selected source is outside reviewed mainline ancestry")
        sources = {}
        for path in self.command.source_files:
            oid = root
            parts = PurePosixPath(path).parts
            for index, part in enumerate(parts):
                mode, oid = _tree(read(oid, "tree", 2 * 1024 * 1024))[part.encode("ascii")]
                if mode not in ({b"100644", b"100755"} if index == len(parts) - 1 else {b"40000"}):
                    raise FleetUnavailable("source path is not a regular Git blob")
            sources[path] = read(oid, "blob", MAX_FILE_BYTES)
        if sum(map(len, sources.values())) > MAX_SOURCE_BYTES:
            raise FleetUnavailable("work source closure byte bound exceeded")
        return sources

    def check(self) -> None:
        """Recheck custody; do not reread input bytes or adopt replacements."""
        if (self.closed or self.policy is not self._policy or self.command is not self._command
                or self.argv is not self._argv or (self.uid, self.gid) != self._ids):
            raise FleetUnavailable("original work selection unavailable")
        self._budget()
        for node in self._nodes.values():
            if self._metadata(node.fd, node.kind) != node.stamp:
                raise FleetUnavailable("work selection metadata changed")
            named = os.stat(node.path, follow_symlinks=False)
            if (named.st_dev, named.st_ino) != node.stamp[:2]:
                raise FleetUnavailable("work selection path changed")

    def close(self) -> None:
        """Close owned observers only; never stop work or change any file."""
        if not self.closed:
            self.closed = True
            self._stack.close()

    def __enter__(self) -> SelectedWork:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
