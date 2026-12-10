#!/usr/bin/env python3
"""Pre-import provenance bootstrap for the English corpus A/B."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence


_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parent
_BOUND_CODE_SCOPES = (
    "gem_pipeline",
    "scripts",
    "english_meaning_pipeline",
)


def _tracked_authority_sources(git_sha: str) -> tuple[str, ...]:
    return tuple(
        relative
        for relative in _git_text(
            "ls-tree", "-r", "--name-only", git_sha, "--", *_BOUND_CODE_SCOPES
        ).splitlines()
        if relative.endswith(".py")
    )


def _actual_authority_sources() -> tuple[str, ...]:
    sources = []
    for relative_root in _BOUND_CODE_SCOPES:
        root = _REPO / relative_root
        for current, directories, files in os.walk(root, followlinks=False):
            for directory in directories:
                candidate = Path(current, directory)
                if candidate.is_symlink():
                    raise RuntimeError(
                        f"authority source tree contains a symlink: {candidate}"
                    )
            for filename in files:
                if filename.endswith(".py"):
                    sources.append(
                        str(Path(current, filename).relative_to(_REPO))
                    )
    return tuple(sorted(sources))


def _assert_no_preloaded_authority_modules() -> None:
    bootstrap = Path(__file__).resolve()
    roots = tuple((_REPO / relative).resolve() for relative in _BOUND_CODE_SCOPES)
    authority_names = {
        "english_corpus_ab_impl",
        "checkpoint_metadata",
        "continuation_inputs",
        "reasoning_envelope",
        "src_root_loader",
        "tokenizer",
        "train_tokenizer",
        "generate_english_candidates",
        "english_generation_manifest",
        "verified_dataset_io",
        "logic_oracle",
        "finite_monadic_logic",
        "finite_set_relation",
        "finite_relational_logic",
        "english_families",
        "family_contract",
    }
    offenders = []
    for name, module in tuple(sys.modules.items()):
        if (
            name in authority_names
            or name == "src"
            or name.startswith("src.")
            or name == "english_topics"
            or name.startswith("english_topics.")
            or name.startswith("family_")
            or name.startswith("_cmodels_english_")
        ):
            offenders.append(name)
            continue
        module_file = getattr(module, "__file__", None)
        if not module_file:
            continue
        try:
            resolved = Path(module_file).resolve()
        except OSError:
            continue
        if resolved == bootstrap:
            continue
        if any(resolved == root or root in resolved.parents for root in roots):
            offenders.append(name)
    if offenders:
        raise RuntimeError(
            "English corpus A/B refuses preloaded repository modules: "
            + ", ".join(sorted(offenders))
        )


def _git_text(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=_REPO, text=True, stderr=subprocess.STDOUT
        ).strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"Git provenance command failed: git {' '.join(args)}"
        ) from exc


def _git_bytes(*args: str) -> bytes:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=_REPO, stderr=subprocess.STDOUT
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"Git provenance command failed: git {' '.join(args)}"
        ) from exc


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return (
        int(value.st_dev),
        int(value.st_ino),
        int(value.st_mode),
        int(value.st_nlink),
        int(value.st_size),
        int(value.st_mtime_ns),
        int(value.st_ctime_ns),
    )


def _read_fd(fd: int, size: int) -> bytes:
    chunks = []
    offset = 0
    while offset < size:
        chunk = os.pread(fd, min(1024 * 1024, size - offset), offset)
        if not chunk:
            raise RuntimeError("authority source ended before its held size")
        chunks.append(chunk)
        offset += len(chunk)
    return b"".join(chunks)


class _PreImportAuthority:
    def __init__(self) -> None:
        self.git_sha = _git_text("rev-parse", "HEAD")
        self._fds: dict[str, tuple[int, tuple[int, ...], str]] = {}
        self._dir_fds: dict[str, tuple[int, tuple[int, ...]]] = {}
        self._assert_clean()
        tracked = _tracked_authority_sources(self.git_sha)
        if not tracked:
            raise RuntimeError("Git authority scopes contain no tracked files")
        try:
            held_directories: set[str] = set(_BOUND_CODE_SCOPES)
            for relative in tracked:
                parent = Path(relative).parent
                while str(parent) not in (".", ""):
                    if any(
                        parent == Path(root) or Path(root) in parent.parents
                        for root in _BOUND_CODE_SCOPES
                    ):
                        held_directories.add(str(parent))
                    parent = parent.parent
            for relative in sorted(held_directories):
                self._hold_directory(relative)
            for relative in sorted(set(tracked)):
                self._hold(relative)
        except BaseException:
            self.close()
            raise

    def _assert_clean(self) -> None:
        if _git_text("rev-parse", "HEAD") != self.git_sha:
            raise RuntimeError("Git HEAD changed during English corpus A/B")
        untracked = _git_text(
            "ls-files",
            "--others",
            "--",
            *_BOUND_CODE_SCOPES,
        )
        untracked_sources = [
            relative for relative in untracked.splitlines() if relative.endswith(".py")
        ]
        if untracked_sources:
            raise RuntimeError(
                "English corpus A/B requires committed authority code; untracked: "
                + ", ".join(untracked_sources)
            )
        tracked_sources = tuple(sorted(_tracked_authority_sources(self.git_sha)))
        actual_sources = _actual_authority_sources()
        if actual_sources != tracked_sources:
            missing = sorted(set(tracked_sources) - set(actual_sources))
            extra = sorted(set(actual_sources) - set(tracked_sources))
            raise RuntimeError(
                "English corpus A/B authority source allowlist mismatch; "
                f"missing={missing}, extra={extra}"
            )
        for relative in _BOUND_CODE_SCOPES:
            status = subprocess.run(
                ["git", "diff", "--quiet", self.git_sha, "--", relative],
                cwd=_REPO,
                check=False,
            ).returncode
            if status != 0:
                raise RuntimeError(
                    "English corpus A/B requires clean committed code: "
                    f"{relative}"
                )

    def _hold(self, relative: str) -> None:
        path = _REPO / relative
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise RuntimeError(
                f"cannot hold authority source {relative}: {exc}"
            ) from exc
        try:
            descriptor = os.fstat(fd)
            path_stat = os.lstat(path)
            identity = _identity(descriptor)
            if (
                not stat.S_ISREG(descriptor.st_mode)
                or descriptor.st_nlink != 1
                or identity != _identity(path_stat)
            ):
                raise RuntimeError(
                    f"authority source is not one singly-linked regular file: {relative}"
                )
            data = _read_fd(fd, descriptor.st_size)
            expected = _git_bytes("show", f"{self.git_sha}:{relative}")
            if data != expected:
                raise RuntimeError(
                    f"authority source differs from committed bytes: {relative}"
                )
            self._fds[relative] = (
                fd,
                identity,
                hashlib.sha256(data).hexdigest(),
            )
        except BaseException:
            os.close(fd)
            raise

    def _hold_directory(self, relative: str) -> None:
        path = _REPO / relative
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_DIRECTORY", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise RuntimeError(
                f"cannot hold authority directory {relative}: {exc}"
            ) from exc
        try:
            descriptor = os.fstat(fd)
            identity = _identity(descriptor)
            if (
                not stat.S_ISDIR(descriptor.st_mode)
                or identity != _identity(os.lstat(path))
            ):
                raise RuntimeError(
                    f"authority directory identity is invalid: {relative}"
                )
            self._dir_fds[relative] = (fd, identity)
        except BaseException:
            os.close(fd)
            raise

    def assert_unchanged(self) -> None:
        self._assert_clean()
        for relative, (fd, identity, sha256) in self._fds.items():
            path = _REPO / relative
            descriptor = os.fstat(fd)
            if identity != _identity(descriptor) or identity != _identity(
                os.lstat(path)
            ):
                raise RuntimeError(
                    f"authority source changed during English corpus A/B: {relative}"
                )
            if hashlib.sha256(
                _read_fd(fd, descriptor.st_size)
            ).hexdigest() != sha256:
                raise RuntimeError(
                    f"held authority bytes changed during English corpus A/B: {relative}"
                )
        for relative, (fd, identity) in self._dir_fds.items():
            if identity != _identity(os.fstat(fd)) or identity != _identity(
                os.lstat(_REPO / relative)
            ):
                raise RuntimeError(
                    "authority directory changed during English corpus A/B: "
                    f"{relative}"
                )

    def report(self) -> dict[str, Any]:
        self.assert_unchanged()
        return {
            "git_sha": self.git_sha,
            "git_objects": {
                relative: _git_text("rev-parse", f"{self.git_sha}:{relative}")
                for relative in _BOUND_CODE_SCOPES
            },
            "held_file_sha256": {
                relative: sha256
                for relative, (_fd, _identity_value, sha256) in self._fds.items()
            },
        }

    def publish_report(self, path: Path, payload: Mapping[str, Any]) -> None:
        """Publish only inside pre/post authority checks; retract on failure."""
        self.assert_unchanged()
        path.parent.mkdir(parents=True, exist_ok=True)
        directory_fd = os.open(
            path.parent,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_DIRECTORY", 0),
        )
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
        )
        temporary_name = Path(temporary).name
        published_identity = None
        try:
            try:
                os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
            except FileNotFoundError:
                pass
            else:
                raise FileExistsError(f"refusing to overwrite report {path}")
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2, sort_keys=True)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())
            try:
                os.link(
                    temporary_name,
                    path.name,
                    src_dir_fd=directory_fd,
                    dst_dir_fd=directory_fd,
                    follow_symlinks=False,
                )
            except FileExistsError as exc:
                raise FileExistsError(
                    f"refusing to overwrite report {path}"
                ) from exc
            os.unlink(temporary_name, dir_fd=directory_fd)
            published_identity = _identity(
                os.stat(path.name, dir_fd=directory_fd, follow_symlinks=False)
            )
            os.fsync(directory_fd)
            try:
                self.assert_unchanged()
            except BaseException as authority_error:
                try:
                    current = os.stat(
                        path.name, dir_fd=directory_fd, follow_symlinks=False
                    )
                    if (
                        published_identity == _identity(current)
                        and stat.S_ISREG(current.st_mode)
                    ):
                        os.unlink(path.name, dir_fd=directory_fd)
                        os.fsync(directory_fd)
                    try:
                        os.stat(
                            path.name,
                            dir_fd=directory_fd,
                            follow_symlinks=False,
                        )
                    except FileNotFoundError:
                        raise authority_error
                    raise RuntimeError(
                        f"unsafe report remains after failed retraction: {path}"
                    ) from authority_error
                except OSError as retract_error:
                    raise RuntimeError(
                        f"failed to retract unsafe report {path}: {retract_error}"
                    ) from authority_error
        finally:
            try:
                os.unlink(temporary_name, dir_fd=directory_fd)
            except FileNotFoundError:
                pass
            os.close(directory_fd)

    def close(self) -> None:
        for fd, _identity_value, _sha256 in self._fds.values():
            os.close(fd)
        self._fds.clear()
        for fd, _identity_value in self._dir_fds.values():
            os.close(fd)
        self._dir_fds.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def main(argv: Sequence[str] | None = None) -> int:
    if __name__ != "__main__":
        raise RuntimeError(
            "English corpus A/B bootstrap must run as a fresh script process"
        )
    with _PreImportAuthority() as authority:
        _assert_no_preloaded_authority_modules()
        previous_cache_prefix = sys.pycache_prefix
        with tempfile.TemporaryDirectory(
            prefix="cmodels-english-ab-pycache-"
        ) as cache_prefix:
            if os.listdir(cache_prefix):
                raise RuntimeError("private authority bytecode cache is not empty")
            sys.pycache_prefix = cache_prefix
            try:
                if str(_HERE) not in sys.path:
                    sys.path.insert(0, str(_HERE))
                implementation = importlib.import_module(
                    "english_corpus_ab_impl"
                )
                if (
                    tuple(implementation._BOUND_CODE_SCOPES)
                    != _BOUND_CODE_SCOPES
                ):
                    raise RuntimeError(
                        "bootstrap and implementation authority scopes differ"
                    )
                report_path, report = implementation.prepare_report(
                    argv, code_provenance=authority.report()
                )
                try:
                    authority.publish_report(report_path, report)
                except (FileExistsError, RuntimeError, ValueError) as exc:
                    raise SystemExit(f"ERROR: {exc}") from exc
                print(json.dumps(report, indent=2, sort_keys=True))
                return 0
            finally:
                sys.pycache_prefix = previous_cache_prefix


if __name__ == "__main__":
    raise SystemExit(main())
