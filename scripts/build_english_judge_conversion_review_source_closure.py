#!/usr/bin/env python3
"""Build the exact, non-authoritative D-20260829-04 source closure.

This command is intentionally offline and stdout-only.  It reads the two
policy-fixed Python blobs from the exact bootstrap-denial-hardening Git
commit, proves their recursive repository-local import closure, and emits a
canonical source-closure manifest.  The V1 policy has empty roots, so the
manifest grants no request, review, publication, or downstream authority.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import hashlib
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from types import ModuleType
from typing import Any, Callable, Mapping, NoReturn, Sequence


TARGET_IMPLEMENTATION_COMMIT = (
    "a471cd78d3df56db9a2dca2f2cf5ba3cc30f0932"
)
TARGET_IMPLEMENTATION_TREE = "6c985e1f48e8ae9f1bc89c91b2b3854b8499dd9a"
BOOTSTRAP_PATH = "scripts/bootstrap_english_judge_conversion_review_validator.py"
ENTRYPOINT_PATH = "scripts/validate_english_judge_conversion_review.py"
POLICY_PATH = "docs/reference/english_judge_conversion_review_policy.v1.json"
POLICY_FILE_SHA256 = (
    "ad9e88e9ce11a97762b60992c91ba94bf49fa08dcdbc58334d0307f36fabfae9"
)
POLICY_ENGINE_FILE_SHA256 = (
    "d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a"
)
GIT_BINARY = "/usr/bin/git"

_OID_RE = re.compile(r"[0-9a-f]{40}\Z")
_TREE_RECORD_RE = re.compile(
    rb"(?P<mode>[0-7]{6}) (?P<kind>blob|tree|commit) "
    rb"(?P<oid>[0-9a-f]{40})\t(?P<path>.+)\Z"
)
_MAX_COMMAND_ARGUMENTS = 32
_MAX_ARGUMENT_BYTES = 16 * 1024
_MAX_STDERR_BYTES = 64 * 1024
_MAX_COMMIT_BYTES = 1024 * 1024
_MAX_TREE_BYTES = 16 * 1024 * 1024
_MAX_TREE_LISTING_BYTES = 32 * 1024 * 1024
_COMMAND_TIMEOUT_SECONDS = 15.0
_READ_CHUNK_BYTES = 64 * 1024


class SourceClosureError(ValueError):
    """The exact offline source closure could not be established."""


@dataclass(frozen=True, slots=True)
class ExpectedSource:
    blob_sha1: str
    byte_length: int
    sha256: str


EXPECTED_SOURCES: Mapping[str, ExpectedSource] = {
    BOOTSTRAP_PATH: ExpectedSource(
        blob_sha1="c73795b64dfe2bba2662c0c9964fb5f3fee540eb",
        byte_length=25_396,
        sha256="dd329c00d5e06cbc995e84f8a042d1a23225668fcb9622b3248e0749cb3770b8",
    ),
    ENTRYPOINT_PATH: ExpectedSource(
        blob_sha1="2daa821f3334edf2c08ab08face0d17f41e104cd",
        byte_length=118_719,
        sha256="d11e3f915ae84fe85cd28ba9fc8722d2a10ccabb8d4843f10ba9162bb0bfc98a",
    ),
}

# This is a second, syntax-level seal over the exact Git-bound bytes.  The
# targeted checks below provide useful denial reasons, while this digest makes
# their allow-list fail closed against indirect dynamic lookup, aliasing, or
# control-flow rewrites that the finite syntactic checks do not enumerate.
EXPECTED_NORMALIZED_AST_SHA256: Mapping[str, str] = {
    BOOTSTRAP_PATH: (
        "44f204485c7abd3709ac0f9be4c0b58ce523dc1fcca42a6dcbace5c27d1aa9d7"
    ),
    ENTRYPOINT_PATH: (
        "70b24fe15d63de9acd5e18fc1934b9ab1ac0ca87e0055c272efc99d7c1ab11b9"
    ),
}


@dataclass(frozen=True, slots=True)
class TreeEntry:
    mode: str
    kind: str
    oid: str
    path: str


GitRunner = Callable[[Sequence[str], int], bytes]


def _fail(message: str) -> NoReturn:
    raise SourceClosureError(message)


def _kill_process_group(process: subprocess.Popen[bytes]) -> bool:
    """Best-effort group kill with no unbounded reap."""
    # The group can outlive its leader.  Signal it even when poll() has already
    # reaped the direct child, because a descendant may still hold an output
    # pipe and otherwise escape the bounded command lifetime.
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    if process.poll() is not None:
        return True
    try:
        process.wait(timeout=0.5)
        return True
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=0.5)
        return True
    except subprocess.TimeoutExpired:
        return process.poll() is not None


def _run_bounded_git(argv: Sequence[str], stdout_limit: int) -> bytes:
    """Run one read-only Git command with bounded pipes and wall time."""
    if type(stdout_limit) is not int or not 0 <= stdout_limit <= (
            _MAX_TREE_LISTING_BYTES):
        _fail("Git stdout limit is outside the fixed source-closure bound")
    if not 1 <= len(argv) <= _MAX_COMMAND_ARGUMENTS:
        _fail("Git argument count is outside the fixed source-closure bound")
    total_argument_bytes = 0
    for argument in argv:
        if type(argument) is not str or "\0" in argument:
            _fail("Git argument is not one NUL-free string")
        try:
            total_argument_bytes += len(argument.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise SourceClosureError("Git argument is not valid UTF-8") from exc
    if total_argument_bytes > _MAX_ARGUMENT_BYTES:
        _fail("Git arguments exceed the fixed source-closure byte bound")

    environment = {
        "GIT_CONFIG_COUNT": "0",
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_NO_LAZY_FETCH": "1",
        "GIT_NO_REPLACE_OBJECTS": "1",
        "GIT_OPTIONAL_LOCKS": "0",
        "GIT_TERMINAL_PROMPT": "0",
        "LANG": "C",
        "LC_ALL": "C",
    }
    try:
        process = subprocess.Popen(
            tuple(argv),
            cwd="/",
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            close_fds=True,
            start_new_session=True,
        )
    except OSError as exc:
        raise SourceClosureError(f"cannot execute held offline Git: {exc}") from exc
    selector: selectors.BaseSelector | None = None
    streams: dict[int, tuple[Any, int, bytearray]] = {}
    stdout_descriptor = -1
    stderr_descriptor = -1
    try:
        if process.stdout is None or process.stderr is None:
            _fail("offline Git did not expose both bounded output pipes")
        selector = selectors.DefaultSelector()
        stdout_descriptor = process.stdout.fileno()
        stderr_descriptor = process.stderr.fileno()
        streams = {
            stdout_descriptor: (process.stdout, stdout_limit, bytearray()),
            stderr_descriptor: (
                process.stderr, _MAX_STDERR_BYTES, bytearray()),
        }
        deadline = time.monotonic() + _COMMAND_TIMEOUT_SECONDS
        for descriptor in streams:
            os.set_blocking(descriptor, False)
            selector.register(descriptor, selectors.EVENT_READ)
        while selector.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _fail("offline Git exceeded its wall-time bound")
            events = selector.select(min(remaining, 0.25))
            for key, _mask in events:
                descriptor = int(key.fd)
                stream, limit, collected = streams[descriptor]
                try:
                    chunk = os.read(descriptor, _READ_CHUNK_BYTES)
                except BlockingIOError:
                    continue
                if not chunk:
                    selector.unregister(descriptor)
                    stream.close()
                    continue
                collected.extend(chunk)
                if len(collected) > limit:
                    _fail("offline Git output exceeded its fixed byte bound")
        remaining = max(0.0, deadline - time.monotonic())
        try:
            return_code = process.wait(timeout=remaining)
        except subprocess.TimeoutExpired as exc:
            raise SourceClosureError(
                "offline Git exceeded its wall-time bound"
            ) from exc
    except BaseException as exc:
        if not _kill_process_group(process):
            raise SourceClosureError(
                "offline Git failure left an unreaped process"
            ) from exc
        raise
    finally:
        if selector is not None:
            selector.close()
        for stream, _limit, _collected in streams.values():
            if not stream.closed:
                stream.close()
        if process.poll() is None:
            _kill_process_group(process)

    stdout = bytes(streams[stdout_descriptor][2])
    stderr = bytes(streams[stderr_descriptor][2])
    if return_code != 0:
        detail = stderr.decode("utf-8", "replace").strip()
        if len(detail) > 512:
            detail = detail[:512] + "..."
        raise SourceClosureError(
            f"offline Git failed with exit {return_code}: {detail}"
        )
    return stdout


def _direct_repo_root(value: str | os.PathLike[str]) -> Path:
    try:
        supplied = Path(os.path.abspath(os.fspath(value)))
        resolved = supplied.resolve(strict=True)
        status = os.lstat(supplied)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise SourceClosureError(f"repository root cannot be held: {exc}") from exc
    if supplied != resolved or not stat.S_ISDIR(status.st_mode):
        _fail("repository root must be one direct, non-symlink directory")
    return supplied


def _require_offline_git_binary() -> None:
    try:
        status = os.lstat(GIT_BINARY)
    except OSError as exc:
        raise SourceClosureError(f"cannot inspect canonical Git: {exc}") from exc
    if not stat.S_ISREG(status.st_mode) or status.st_uid != 0 \
            or status.st_nlink != 1 or status.st_mode & 0o022:
        _fail("canonical Git must be root-owned, singly linked, and non-writable")


class OfflineGitObjects:
    """Bounded exact-object reader with no ref or network interface."""

    def __init__(
        self,
        repo_root: str | os.PathLike[str],
        *,
        runner: GitRunner | None = None,
    ) -> None:
        self.repo_root = _direct_repo_root(repo_root)
        self._runner = runner or _run_bounded_git
        if runner is None:
            _require_offline_git_binary()

    def _git(self, arguments: Sequence[str], stdout_limit: int) -> bytes:
        if not arguments or arguments[0] not in {"cat-file", "ls-tree"}:
            _fail("source closure permits only cat-file and ls-tree")
        argv = (
            GIT_BINARY,
            "--no-pager",
            "--no-replace-objects",
            "-C",
            str(self.repo_root),
            *arguments,
        )
        return self._runner(argv, stdout_limit)

    def object_bytes(self, oid: str, kind: str, maximum: int) -> bytes:
        if _OID_RE.fullmatch(oid) is None or kind not in {"blob", "commit", "tree"}:
            _fail("Git object request is malformed")
        actual_kind = self._git(("cat-file", "-t", oid), 16)
        if actual_kind != f"{kind}\n".encode("ascii"):
            _fail(f"Git object {oid} is not the required {kind}")
        raw_size = self._git(("cat-file", "-s", oid), 32)
        if re.fullmatch(rb"(0|[1-9][0-9]*)\n", raw_size) is None:
            _fail("Git object size is not one canonical decimal line")
        size = int(raw_size)
        if size > maximum:
            _fail(f"Git {kind} exceeds its fixed source-closure bound")
        payload = self._git(("cat-file", kind, oid), maximum)
        if len(payload) != size:
            _fail(f"Git {kind} byte count differs from cat-file size")
        framed = f"{kind} {size}\0".encode("ascii") + payload
        observed = hashlib.sha1(framed, usedforsecurity=False).hexdigest()
        if observed != oid:
            _fail(f"Git {kind} object ID does not replay from exact bytes")
        return payload

    def tree_entries(self, tree_oid: str) -> dict[str, TreeEntry]:
        self.object_bytes(tree_oid, "tree", _MAX_TREE_BYTES)
        listing = self._git(
            ("ls-tree", "-r", "-z", "--full-tree", tree_oid),
            _MAX_TREE_LISTING_BYTES,
        )
        return parse_tree_listing(listing)


def parse_tree_listing(data: bytes) -> dict[str, TreeEntry]:
    """Parse exact ``git ls-tree -rz --full-tree`` bytes."""
    if type(data) is not bytes or not data or not data.endswith(b"\0"):
        _fail("Git tree listing is empty, truncated, or not NUL-delimited")
    entries: dict[str, TreeEntry] = {}
    for record in data[:-1].split(b"\0"):
        match = _TREE_RECORD_RE.fullmatch(record)
        if match is None:
            _fail("Git tree listing contains a malformed record")
        try:
            path = match.group("path").decode("utf-8", "strict")
        except UnicodeDecodeError as exc:
            raise SourceClosureError("Git tree path is not valid UTF-8") from exc
        if not path or path.startswith("/") or "\\" in path or any(
                part in {"", ".", ".."} for part in path.split("/")):
            _fail("Git tree path is not one canonical repository path")
        if path in entries:
            _fail("Git tree listing repeats a repository path")
        entries[path] = TreeEntry(
            mode=match.group("mode").decode("ascii"),
            kind=match.group("kind").decode("ascii"),
            oid=match.group("oid").decode("ascii"),
            path=path,
        )
    return entries


def _module_name(path: str) -> tuple[str, bool] | None:
    if not path.endswith(".py"):
        return None
    parts = path[:-3].split("/")
    is_package = bool(parts and parts[-1] == "__init__")
    if is_package:
        parts.pop()
    if not parts or any(not part.isidentifier() for part in parts):
        return None
    return ".".join(parts), is_package


def _repo_module_index(
    entries: Mapping[str, TreeEntry],
) -> dict[str, tuple[str, ...]]:
    modules: dict[str, list[str]] = {}
    for path, entry in entries.items():
        parsed = _module_name(path)
        if parsed is None:
            continue
        module, _is_package = parsed
        if entry.kind != "blob" or entry.mode not in {"100644", "100755"}:
            modules.setdefault(module, []).append(path)
            continue
        modules.setdefault(module, []).append(path)
    return {name: tuple(sorted(paths)) for name, paths in modules.items()}


def _dotted_name(node: ast.AST, aliases: Mapping[str, str]) -> str | None:
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        parent = _dotted_name(node.value, aliases)
        return f"{parent}.{node.attr}" if parent is not None else None
    return None


def _targets_sys_import_state(node: ast.AST, aliases: Mapping[str, str]) -> bool:
    dotted = _dotted_name(node, aliases)
    if dotted is not None and (
            dotted == "sys.path"
            or dotted.startswith("sys.path.")
            or dotted in {"sys.meta_path", "sys.path_hooks", "sys.path_importer_cache"}
            or dotted.startswith("sys.meta_path.")
            or dotted.startswith("sys.path_hooks.")
            or dotted.startswith("sys.path_importer_cache.")
            or dotted == "os.environ"
            or dotted.startswith("os.environ.")):
        return True
    if isinstance(node, ast.Subscript):
        return _targets_sys_import_state(node.value, aliases)
    if isinstance(node, (ast.Tuple, ast.List)):
        return any(_targets_sys_import_state(item, aliases) for item in node.elts)
    return False


def _assigned_call(tree: ast.AST, name: str) -> ast.Call | None:
    matches: list[ast.Call] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == name \
                and isinstance(node.value, ast.Call):
            matches.append(node.value)
    return matches[0] if len(matches) == 1 else None


def _require_name(node: ast.AST, expected: str) -> bool:
    return isinstance(node, ast.Name) and node.id == expected


def _require_exact_bootstrap_loader(
    tree: ast.Module,
    approved: Mapping[str, list[ast.Call]],
) -> None:
    """Bind the sole bootstrap exception to its exact held-source sequence."""
    if any(len(nodes) != 1 for nodes in approved.values()):
        _fail("bootstrap must contain exactly one approved held-source load sequence")
    functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == "_load_exact_validator"
    ]
    if len(functions) != 1:
        _fail("bootstrap held-source loader function is missing or ambiguous")
    loader_function = functions[0]
    function_nodes = set(ast.walk(loader_function))
    calls = {name: nodes[0] for name, nodes in approved.items()}
    if any(call not in function_nodes for call in calls.values()):
        _fail("bootstrap dynamic load escaped its exact loader function")

    spec_call = calls["importlib.util.spec_from_file_location"]
    module_call = calls["importlib.util.module_from_spec"]
    exec_call = calls["loader.exec_module"]
    if not (
        len(spec_call.args) == 2
        and _require_name(spec_call.args[0], "_VALIDATOR_MODULE_NAME")
        and _require_name(spec_call.args[1], "source_path")
        and len(spec_call.keywords) == 1
        and spec_call.keywords[0].arg == "loader"
        and _require_name(spec_call.keywords[0].value, "loader")
        and len(module_call.args) == 1
        and _require_name(module_call.args[0], "spec")
        and not module_call.keywords
        and len(exec_call.args) == 1
        and _require_name(exec_call.args[0], "module")
        and not exec_call.keywords
        and spec_call.lineno < module_call.lineno < exec_call.lineno
    ):
        _fail("bootstrap held-source calls do not have the exact bound shape/order")
    loader_assignment = _assigned_call(loader_function, "loader")
    spec_assignment = _assigned_call(loader_function, "spec")
    module_assignment = _assigned_call(loader_function, "module")
    if not (
        loader_assignment is not None
        and _require_name(loader_assignment.func, "_HeldSourceLoader")
        and len(loader_assignment.args) == 3
        and all(
            _require_name(value, expected)
            for value, expected in zip(
                loader_assignment.args,
                ("_VALIDATOR_MODULE_NAME", "source_path", "source"),
            )
        )
        and not loader_assignment.keywords
        and spec_assignment is spec_call
        and module_assignment is module_call
    ):
        _fail("bootstrap loader identity is not bound to the held validator bytes")

    with_bindings = []
    for node in ast.walk(loader_function):
        if not isinstance(node, (ast.With, ast.AsyncWith)):
            continue
        for item in node.items:
            if isinstance(item.context_expr, ast.Call) \
                    and _require_name(item.context_expr.func, "_hold_exact_validator") \
                    and len(item.context_expr.args) == 1 \
                    and _require_name(item.context_expr.args[0], "root") \
                    and isinstance(item.optional_vars, (ast.Tuple, ast.List)) \
                    and len(item.optional_vars.elts) == 2 \
                    and _require_name(item.optional_vars.elts[0], "source_path") \
                    and _require_name(item.optional_vars.elts[1], "source"):
                with_bindings.append(item)
    if len(with_bindings) != 1:
        _fail("bootstrap loader does not consume one exact held validator pair")

    path_bindings: list[ast.Call] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) \
                and node.targets[0].id == "VALIDATOR_RELATIVE_PATH" \
                and isinstance(node.value, ast.Call):
            path_bindings.append(node.value)
    if not (
        len(path_bindings) == 1
        and _require_name(path_bindings[0].func, "Path")
        and len(path_bindings[0].args) == 1
        and isinstance(path_bindings[0].args[0], ast.Constant)
        and path_bindings[0].args[0].value == ENTRYPOINT_PATH
        and not path_bindings[0].keywords
    ):
        _fail("bootstrap validator path is not the exact policy entrypoint")


def analyze_source_safety(path: str, data: bytes) -> ast.Module:
    """Reject dynamic-code and import-path mutation outside the one bootstrap."""
    if data.startswith(b"\xef\xbb\xbf"):
        _fail(f"Python source contains a BOM: {path}")
    try:
        text = data.decode("utf-8", "strict")
        tree = ast.parse(text, filename=path)
    except (UnicodeDecodeError, SyntaxError, ValueError) as exc:
        raise SourceClosureError(f"Python source is not exact parseable UTF-8: {path}") from exc

    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for item in node.names:
                if item.asname is not None and item.name.split(".", 1)[0] in {
                        "sys", "os", "builtins", "importlib", "runpy"}:
                    _fail(f"Python source aliases a sensitive module: {path}")
                local = item.asname or item.name.split(".", 1)[0]
                resolved = item.name if item.asname else local
                if local in aliases and aliases[local] != resolved:
                    _fail(f"Python source rebinds an import alias: {path}")
                aliases[local] = resolved
        elif isinstance(node, ast.ImportFrom) and node.module:
            for item in node.names:
                if item.name != "*":
                    local = item.asname or item.name
                    resolved = f"{node.module}.{item.name}"
                    if node.module in {"sys", "os", "builtins", "importlib", "runpy"} \
                            and item.name in {
                                "path", "meta_path", "path_hooks",
                                "path_importer_cache", "environ", "eval", "exec",
                                "__import__", "import_module", "run_module", "run_path",
                            }:
                        _fail(f"Python source aliases sensitive import state: {path}")
                    if local in aliases and aliases[local] != resolved:
                        _fail(f"Python source rebinds an import alias: {path}")
                    aliases[local] = resolved

    approved: dict[str, list[ast.Call]] = {
        "importlib.util.spec_from_file_location": [],
        "importlib.util.module_from_spec": [],
        "loader.exec_module": [],
    }
    forbidden_calls = {
        "__import__",
        "builtins.__import__",
        "eval",
        "builtins.eval",
        "exec",
        "builtins.exec",
        "compile",
        "builtins.compile",
        "importlib.import_module",
        "runpy.run_module",
        "runpy.run_path",
    }
    mutating_methods = {
        "append", "clear", "extend", "insert", "pop", "remove", "reverse",
        "setdefault", "sort", "update", "__delitem__", "__iadd__", "__imul__",
        "__ior__", "__setitem__",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) \
                and node.id in {"eval", "exec", "__import__"}:
            _fail(f"Python source references a forbidden dynamic builtin: {path}")
        if isinstance(node, ast.Attribute) \
                and (_dotted_name(node, aliases) or "") in {
                    "builtins.eval", "builtins.exec", "builtins.__import__",
                }:
            _fail(f"Python source references a forbidden dynamic builtin: {path}")
        targets: Sequence[ast.AST] = ()
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if isinstance(node, ast.Assign):
                targets = node.targets
                assigned_value: ast.AST | None = node.value
            else:
                targets = (node.target,)
                assigned_value = node.value
        elif isinstance(node, ast.Delete):
            targets = node.targets
            assigned_value = None
        else:
            assigned_value = None
        if any(_targets_sys_import_state(target, aliases) for target in targets):
            _fail(f"Python source mutates import state: {path}")
        if assigned_value is not None \
                and _targets_sys_import_state(assigned_value, aliases):
            _fail(f"Python source aliases mutable import state: {path}")

        if not isinstance(node, ast.Call):
            continue
        called = _dotted_name(node.func, aliases)
        if called is None:
            continue
        if called in forbidden_calls or called.endswith(".load_module"):
            _fail(f"Python source uses forbidden dynamic code/import call: {path}")
        if called.endswith(".import_module") and called != (
                "importlib.util.spec_from_file_location"):
            _fail(f"Python source uses an unapproved dynamic import: {path}")
        import_surfaces = (
            "sys.path", "sys.meta_path", "sys.path_hooks",
            "sys.path_importer_cache", "os.environ",
        )
        if any(called.startswith(f"{surface}.") for surface in import_surfaces) \
                and called.rsplit(".", 1)[-1] in mutating_methods:
            _fail(f"Python source mutates import state: {path}")
        if called in {"setattr", "builtins.setattr", "delattr", "builtins.delattr"} \
                and len(node.args) >= 2 \
                and _dotted_name(node.args[0], aliases) == "sys" \
                and isinstance(node.args[1], ast.Constant) \
                and node.args[1].value in {
                    "path", "meta_path", "path_hooks", "path_importer_cache",
                }:
            _fail(f"Python source mutates import state through {called}: {path}")
        if called in {"getattr", "builtins.getattr"} and len(node.args) >= 2 \
                and isinstance(node.args[1], ast.Constant) \
                and (
                    (
                        (_dotted_name(node.args[0], aliases) or "").startswith(
                            "importlib"
                        )
                        and node.args[1].value in {
                            "import_module", "load_module", "exec_module",
                        }
                    )
                    or (
                        _dotted_name(node.args[0], aliases) == "builtins"
                        and node.args[1].value in {"eval", "exec", "__import__"}
                    )
                    or (
                        _dotted_name(node.args[0], aliases) == "sys"
                        and node.args[1].value in {
                            "path", "meta_path", "path_hooks",
                            "path_importer_cache",
                        }
                    )
                    or (
                        _dotted_name(node.args[0], aliases) == "os"
                        and node.args[1].value == "environ"
                    )
                ):
            _fail(f"Python source aliases forbidden dynamic code/import: {path}")

        if called in approved:
            if path != BOOTSTRAP_PATH:
                _fail("only the policy-fixed bootstrap may dynamically load source")
            approved[called].append(node)
        elif called.endswith(".exec_module") \
                or called.endswith(".spec_from_file_location") \
                or called.endswith(".module_from_spec"):
            _fail(f"Python source uses an unapproved source loader: {path}")

    if path == BOOTSTRAP_PATH:
        _require_exact_bootstrap_loader(tree, approved)
    if path != BOOTSTRAP_PATH and any(approved.values()):
        _fail("non-bootstrap source contains a bootstrap-only load operation")
    expected_ast_sha256 = EXPECTED_NORMALIZED_AST_SHA256.get(path)
    if expected_ast_sha256 is not None:
        normalized_ast = ast.dump(
            tree,
            annotate_fields=True,
            include_attributes=False,
        ).encode("utf-8")
        if hashlib.sha256(normalized_ast).hexdigest() != expected_ast_sha256:
            _fail(
                "Python source normalized AST differs from the exact "
                f"a471cd78 source: {path}"
            )
    return tree


def _import_targets(path: str, tree: ast.Module) -> tuple[str, ...]:
    parsed = _module_name(path)
    if parsed is None:
        _fail(f"source closure path is not one importable Python path: {path}")
    module, is_package = parsed
    package_parts = module.split(".") if is_package else module.split(".")[:-1]
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            targets.update(item.name for item in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                remove = node.level - 1
                if remove > len(package_parts):
                    _fail(f"relative import escapes source closure root: {path}")
                base_parts = package_parts[:len(package_parts) - remove]
                if node.module:
                    base_parts.extend(node.module.split("."))
                base = ".".join(base_parts)
            else:
                base = node.module or ""
            if base:
                targets.add(base)
            for item in node.names:
                if item.name != "*":
                    targets.add(".".join(filter(None, (base, item.name))))
    return tuple(sorted(targets))


def resolve_repo_local_source_closure(
    entries: Mapping[str, TreeEntry],
    initial_sources: Mapping[str, bytes],
    read_blob: Callable[[str], bytes],
) -> dict[str, bytes]:
    """Resolve static imports against the exact Git tree, recursively."""
    modules = _repo_module_index(entries)
    selected = dict(initial_sources)
    pending = list(sorted(initial_sources, reverse=True))
    while pending:
        path = pending.pop()
        tree = analyze_source_safety(path, selected[path])
        for target in _import_targets(path, tree):
            parts = target.split(".")
            for end in range(1, len(parts) + 1):
                candidate_module = ".".join(parts[:end])
                candidates = modules.get(candidate_module, ())
                if not candidates:
                    continue
                if len(candidates) != 1:
                    _fail(f"repository-local import is ambiguous: {candidate_module}")
                candidate = candidates[0]
                entry = entries[candidate]
                if entry.kind != "blob" or entry.mode not in {"100644", "100755"}:
                    _fail(f"repository-local import is not one regular Git blob: {candidate}")
                if candidate not in selected:
                    selected[candidate] = read_blob(candidate)
                    pending.append(candidate)
    return selected


class _HeldPolicyEngineLoader(importlib.abc.SourceLoader):
    """Execute the already authenticated a471cd78 validator bytes once."""

    def __init__(self, source: bytes, filename: str) -> None:
        self._source = source
        self._filename = filename
        self.read_count = 0

    def get_filename(self, fullname: str) -> str:
        if fullname != "_a471cd78_conversion_review_policy_engine":
            raise ImportError("held policy-engine loader received another module")
        return self._filename

    def get_data(self, path: str) -> bytes:
        if path != self._filename or self.read_count != 0:
            raise OSError("held policy-engine loader refused another byte read")
        self.read_count += 1
        return self._source


def _load_policy_engine(source: bytes) -> ModuleType:
    if hashlib.sha256(source).hexdigest() != POLICY_ENGINE_FILE_SHA256:
        _fail("policy engine is not the exact a471cd78 validator blob")
    name = "_a471cd78_conversion_review_policy_engine"
    if name in sys.modules:
        _fail("held policy-engine module name is already occupied")
    filename = str(Path(__file__).resolve().parent / Path(ENTRYPOINT_PATH).name)
    loader = _HeldPolicyEngineLoader(source, filename)
    spec = importlib.util.spec_from_file_location(name, filename, loader=loader)
    if spec is None or spec.loader is not loader:
        _fail("cannot construct the held policy-engine module specification")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        loader.exec_module(module)
    except Exception as exc:
        raise SourceClosureError(
            f"exact a471cd78 policy engine could not load: {exc}"
        ) from exc
    finally:
        removed = sys.modules.pop(name, None)
        if removed is not module:
            _fail("held policy-engine module registration changed while loading")
    if loader.read_count != 1:
        _fail("held policy engine did not consume exactly one source image")
    if getattr(module, "POLICY_FILE_SHA256", None) != POLICY_FILE_SHA256:
        _fail("held policy engine pins a different policy")
    return module


def _require_pinned_policy(
    engine: ModuleType,
    value: Mapping[str, Any],
) -> Mapping[str, Any]:
    try:
        encoded = engine.canonical_json_bytes(value, pretty=True)
    except engine.ConversionReviewValidationError as exc:
        raise SourceClosureError(f"V1 policy cannot be canonicalized: {exc}") from exc
    if hashlib.sha256(encoded).hexdigest() != POLICY_FILE_SHA256:
        _fail("V1 policy object differs from the exact pinned policy bytes")
    try:
        engine._require_policy_v1_fail_closed(value)
    except engine.ConversionReviewValidationError as exc:
        raise SourceClosureError(f"V1 policy is not fail-closed: {exc}") from exc
    return value


def _policy(repo_root: Path, engine: ModuleType) -> Mapping[str, Any]:
    try:
        with engine.HeldCanonicalJson.open(
            repo_root / POLICY_PATH,
            label="conversion-review policy",
            expected_sha256=POLICY_FILE_SHA256,
        ) as held:
            value = held.value
            if not isinstance(value, Mapping):
                _fail("conversion-review policy is not an object")
            _require_pinned_policy(engine, value)
            held.assert_unchanged()
            return value
    except engine.ConversionReviewValidationError as exc:
        raise SourceClosureError(f"cannot hold the pinned V1 policy: {exc}") from exc


def build_source_closure(
    repo_root: str | os.PathLike[str],
    *,
    runner: GitRunner | None = None,
    policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct and policy-validate the exact a471cd78 source manifest."""
    root = _direct_repo_root(repo_root)
    reader = OfflineGitObjects(root, runner=runner)
    commit_bytes = reader.object_bytes(
        TARGET_IMPLEMENTATION_COMMIT, "commit", _MAX_COMMIT_BYTES)
    first_line = commit_bytes.split(b"\n", 1)[0]
    expected_tree_line = f"tree {TARGET_IMPLEMENTATION_TREE}".encode("ascii")
    if first_line != expected_tree_line:
        _fail("implementation commit does not bind the pinned tree")
    entries = reader.tree_entries(TARGET_IMPLEMENTATION_TREE)

    source_bytes: dict[str, bytes] = {}
    for path, expected in EXPECTED_SOURCES.items():
        entry = entries.get(path)
        if entry is None or entry.mode != "100644" or entry.kind != "blob" \
                or entry.oid != expected.blob_sha1:
            _fail(f"policy source path has wrong Git mode/type/blob: {path}")
        payload = reader.object_bytes(entry.oid, "blob", expected.byte_length)
        if len(payload) != expected.byte_length \
                or hashlib.sha256(payload).hexdigest() != expected.sha256:
            _fail(f"policy source bytes differ from the a471cd78 binding: {path}")
        source_bytes[path] = payload

    def read_imported_blob(path: str) -> bytes:
        entry = entries[path]
        return reader.object_bytes(entry.oid, "blob", 1024 * 1024)

    resolved = resolve_repo_local_source_closure(
        entries, source_bytes, read_imported_blob)
    if set(resolved) != set(EXPECTED_SOURCES):
        extras = sorted(set(resolved) - set(EXPECTED_SOURCES))
        _fail(f"a471cd78 source closure gained repository-local imports: {extras}")

    engine = _load_policy_engine(resolved[ENTRYPOINT_PATH])
    active_policy = (
        _policy(root, engine)
        if policy is None else _require_pinned_policy(engine, policy)
    )
    validator_constraints = active_policy.get("validator_constraints")
    if not isinstance(validator_constraints, Mapping) \
            or validator_constraints.get("bootstrap_path") != BOOTSTRAP_PATH \
            or validator_constraints.get("source_path") != ENTRYPOINT_PATH:
        _fail("policy-fixed bootstrap or entrypoint path drifted")

    bindings = {
        path: {
            "byte_length": len(resolved[path]),
            "sha256": hashlib.sha256(resolved[path]).hexdigest(),
        }
        for path in sorted(resolved)
    }
    inventory: dict[str, Any] = {
        "file_count": len(bindings),
        "byte_length": sum(item["byte_length"] for item in bindings.values()),
        "files": bindings,
    }
    inventory["inventory_sha256"] = engine.canonical_object_sha256(
        inventory)
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "kind": "english_judge_conversion_review_validator_source_closure",
        "implementation_commit": TARGET_IMPLEMENTATION_COMMIT,
        "implementation_tree": TARGET_IMPLEMENTATION_TREE,
        "entrypoint": ENTRYPOINT_PATH,
        "files": inventory,
    }
    manifest["manifest_sha256"] = engine.canonical_object_sha256(manifest)
    try:
        engine.validate_schema(inventory, "file_inventory", active_policy)
        engine.validate_schema(
            manifest, "source_closure_manifest", active_policy)
    except engine.ConversionReviewValidationError as exc:
        raise SourceClosureError(
            f"constructed source closure fails the pinned policy engine: {exc}"
        ) from exc
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="direct checkout containing the exact a471cd78 Git objects",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    arguments = _parser().parse_args(argv)
    try:
        manifest = build_source_closure(arguments.repo_root)
    except SourceClosureError as exc:
        sys.stderr.write(f"source-closure build denied: {exc}\n")
        return 2
    sys.stderr.write(
        "NON-AUTHORITATIVE: V1 empty-root source-closure candidate; "
        "no positive-review or production-activation success, pair-result "
        "validation or construction, ptrace-runtime or fresh-remote "
        "validation, governance acceptance, request, review, publication, or "
        "downstream authority.\n"
    )
    rendered = json.dumps(
        manifest,
        allow_nan=False,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"
    sys.stdout.buffer.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
