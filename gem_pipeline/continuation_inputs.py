"""Exact-input helpers for continuation training stages.

Converters in the data factories intentionally accept filesystem paths so they
can stream very large corpora.  Continuation trainers still need those paths to
name immutable bytes: a live path must not be reopened after validation or be
silently rebound between conversion and training.  These helpers bridge the
two contracts with private, bounded-memory copies and descriptor-held outputs.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
import stat
import tempfile
import unicodedata
from typing import Any, Callable, Iterator, Mapping, Sequence

from checkpoint_metadata import (
    CheckpointMetadataError,
    RegularFileSnapshot,
    snapshot_regular_file,
)


@dataclass(frozen=True)
class ConvertedInputSnapshot:
    """One held verified source and the exact JSONL derived from it."""

    source: RegularFileSnapshot
    converted: RegularFileSnapshot


def _path_key(path: str | os.PathLike[str]) -> str:
    absolute = os.path.abspath(os.fspath(path))
    parent = os.path.realpath(os.path.dirname(absolute) or ".")
    return unicodedata.normalize(
        "NFC", os.path.join(parent, os.path.basename(absolute))
    ).casefold()


def paths_alias(
    left: str | os.PathLike[str],
    right: str | os.PathLike[str],
) -> bool:
    """Conservatively detect lexical, symlink, case, Unicode, and inode aliases."""

    if _path_key(left) == _path_key(right):
        return True
    try:
        if os.path.samefile(left, right):
            return True
    except (FileNotFoundError, NotADirectoryError, OSError):
        pass
    return (
        unicodedata.normalize("NFC", os.path.realpath(os.path.abspath(left))).casefold()
        == unicodedata.normalize("NFC", os.path.realpath(os.path.abspath(right))).casefold()
    )


def reject_path_aliases(
    labeled_paths: Sequence[tuple[str, str | os.PathLike[str]]],
) -> None:
    """Reject duplicate physical roles before a run can overwrite or double-read."""

    for index, (left_label, left_path) in enumerate(labeled_paths):
        for right_label, right_path in labeled_paths[index + 1 :]:
            if paths_alias(left_path, right_path):
                raise CheckpointMetadataError(
                    f"{left_label} and {right_label} must name distinct files: "
                    f"{left_path!s} aliases {right_path!s}"
                )


def _copy_snapshot(snapshot: RegularFileSnapshot, destination: str) -> None:
    digest = hashlib.sha256()
    with snapshot.open_binary() as source, open(destination, "xb") as target:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
            target.write(chunk)
        target.flush()
        os.fsync(target.fileno())
    if digest.hexdigest() != snapshot.sha256:
        raise CheckpointMetadataError(
            f"private copy of {snapshot.label} did not match its held digest"
        )
    os.chmod(destination, stat.S_IRUSR)


def _require_publishable_destination(path: str, label: str) -> None:
    try:
        current = os.lstat(path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise CheckpointMetadataError(
            f"{label} destination could not be inspected at {path}: {exc}"
        ) from exc
    if not stat.S_ISREG(current.st_mode):
        raise CheckpointMetadataError(
            f"{label} destination must be absent or a regular non-symlink file: {path}"
        )


@contextmanager
def private_build_path(
    destination: str | os.PathLike[str],
    *,
    filename: str = "output.jsonl",
) -> Iterator[str]:
    """Yield an unpredictable private build path on the destination filesystem."""

    destination_abs = os.path.abspath(os.fspath(destination))
    parent = os.path.dirname(destination_abs) or "."
    os.makedirs(parent, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".cmodels-continuation-", dir=parent
    ) as workdir:
        yield os.path.join(workdir, filename)


@contextmanager
def publish_private_regular_file(
    private_path: str | os.PathLike[str],
    destination: str | os.PathLike[str],
    *,
    label: str,
) -> Iterator[RegularFileSnapshot]:
    """Atomically publish private bytes, then hold the exact published inode."""

    private = os.path.abspath(os.fspath(private_path))
    destination_abs = os.path.abspath(os.fspath(destination))
    _require_publishable_destination(destination_abs, label)
    with snapshot_regular_file(
        private, label=f"private {label}"
    ) as private_snapshot:
        expected_sha256 = private_snapshot.sha256
    os.replace(private, destination_abs)
    with snapshot_regular_file(destination_abs, label=label) as published:
        if published.sha256 != expected_sha256:
            raise CheckpointMetadataError(
                f"{label} changed while it was atomically published at "
                f"{destination_abs}"
            )
        yield published


@contextmanager
def convert_snapshot_to_jsonl(
    source_snapshot: RegularFileSnapshot,
    output_path: str | os.PathLike[str],
    converter: Callable[..., Any],
    *,
    output_label: str,
    converter_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[RegularFileSnapshot]:
    """Convert one existing held snapshot into a held published JSONL."""

    reject_path_aliases((
        (source_snapshot.label, source_snapshot.source_path),
        (output_label, output_path),
    ))
    output_abs = os.path.abspath(os.fspath(output_path))
    kwargs = dict(converter_kwargs or {})
    with private_build_path(output_abs) as private_output:
        private_source = os.path.join(
            os.path.dirname(private_output), "source.json"
        )
        _copy_snapshot(source_snapshot, private_source)
        converter(private_source, private_output, **kwargs)
        with publish_private_regular_file(
            private_output, output_abs, label=output_label
        ) as output_snapshot:
            yield output_snapshot


@contextmanager
def snapshot_replayed_jsonl(
    source_path: str | os.PathLike[str],
    prebuilt_path: str | os.PathLike[str],
    converter: Callable[..., Any],
    *,
    converter_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[ConvertedInputSnapshot]:
    """Compare held prebuilt bytes to strict conversion of held source bytes.

    This proves rendering identity, not the converter's admission authority or
    permitted use. Callers must select a qualified converter and validate the
    resulting rows before constructing a trainer. No input file is overwritten.
    """
    reject_path_aliases((("replay source", source_path),
                         ("prebuilt JSONL", prebuilt_path)))
    kwargs = dict(converter_kwargs or {})
    if kwargs.get("require_verification", True) is not True:
        raise ValueError("replay requires require_verification=True")
    kwargs["require_verification"] = True
    with snapshot_regular_file(source_path, label="replay source") as source:
        with snapshot_regular_file(prebuilt_path, label="prebuilt JSONL") as prebuilt:
            with tempfile.TemporaryDirectory(prefix="cmodels-replay-") as workdir:
                replay_path = os.path.join(workdir, "replay.jsonl")
                with convert_snapshot_to_jsonl(
                    source, replay_path, converter, output_label="replayed JSONL",
                    converter_kwargs=kwargs,
                ) as replay:
                    with prebuilt.open_binary() as actual, replay.open_binary() as expected:
                        while True:
                            actual_chunk = actual.read(1024 * 1024)
                            expected_chunk = expected.read(1024 * 1024)
                            if actual_chunk != expected_chunk:
                                raise CheckpointMetadataError(
                                    "prebuilt JSONL differs from held source replay")
                            if not actual_chunk:
                                break
                    source.assert_unchanged()
                    prebuilt.assert_unchanged()
                    yield ConvertedInputSnapshot(source=source, converted=prebuilt)


@contextmanager
def snapshot_converted_jsonl(
    source_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    converter: Callable[..., Any],
    *,
    source_label: str,
    output_label: str,
    converter_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[ConvertedInputSnapshot]:
    """Convert held source bytes and hold the exact atomically-published JSONL."""

    reject_path_aliases(
        ((source_label, source_path), (output_label, output_path))
    )
    with snapshot_regular_file(source_path, label=source_label) as source_snapshot:
        with convert_snapshot_to_jsonl(
            source_snapshot,
            output_path,
            converter,
            output_label=output_label,
            converter_kwargs=converter_kwargs,
        ) as output_snapshot:
            yield ConvertedInputSnapshot(
                source=source_snapshot,
                converted=output_snapshot,
            )
