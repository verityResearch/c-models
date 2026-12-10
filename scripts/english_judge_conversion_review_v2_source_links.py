"""Resolve synthetic release links without opening an escaping file."""

import os
import stat
from collections import deque

from english_judge_conversion_review_v2_runtime_bytes import read_runtime_file_bytes
from validate_english_judge_conversion_review import (
    ConversionReviewValidationError, _identity, _open_direct_parent,
)


def read_release_member(
    root: str, member: str, *, expected_length: int, expected_sha256: str,
) -> bytes:
    """Copy a member through bounded in-release links, then a direct held read.

    Caller-supplied root and expectations are not authenticated enrollment.
    This does not materialize or seal a runtime. Every observed link is checked
    for drift before returning; privileged adversarial filesystem control is
    outside this diagnostic's guarantees.
    """
    if type(root) is not str or len(root) > 4096 or not root.startswith("/") or root == "/" \
            or os.path.normpath(root) != root or root.endswith("/"):
        raise ConversionReviewValidationError("release root must be direct absolute text")
    if type(member) is not str or not member or len(member) > 4096 or member.startswith("/") \
            or "\x00" in member or any(p in {"", ".", ".."} for p in member.split("/")):
        raise ConversionReviewValidationError("release member must be a normalized relative path")
    # Validate that the supplied root itself has no symlink ancestors.
    _, root_fd, _ = _open_direct_parent(root + "/sentinel", label="release root")
    try:
        root_identity = _identity(os.fstat(root_fd))
    finally:
        os.close(root_fd)
    pending = deque(member.split("/"))
    resolved: list[str] = []
    links: list[tuple[str, tuple[int, ...], str]] = []
    directories = {root: root_identity}
    steps = 0
    try:
        while pending:
            steps += 1
            if steps > 1024 or len(pending) > 1024:
                raise ConversionReviewValidationError("release path expansion limit")
            part = pending.popleft()
            if part in {"", "."}:
                continue
            if part == "..":
                if not resolved:
                    raise ConversionReviewValidationError("release link escapes root")
                resolved.pop()
                continue
            candidate = root + "/" + "/".join([*resolved, part])
            if len(candidate) > 4096:
                raise ConversionReviewValidationError("release resolved path limit")
            _, parent, leaf = _open_direct_parent(candidate, label="release member")
            try:
                before = os.stat(leaf, dir_fd=parent, follow_symlinks=False)
                if stat.S_ISLNK(before.st_mode):
                    if len(links) >= 40:
                        raise ConversionReviewValidationError("release link cycle or limit")
                    target = os.readlink(leaf, dir_fd=parent)
                    if not target or len(target) > 4096:
                        raise ConversionReviewValidationError("release link target limit")
                    if _identity(before) != _identity(os.stat(
                        leaf, dir_fd=parent, follow_symlinks=False,
                    )):
                        raise ConversionReviewValidationError("release link changed")
                    links.append((candidate, _identity(before), target))
                    if target.startswith("/"):
                        if not target.startswith(root + "/"):
                            raise ConversionReviewValidationError("release link escapes root")
                        resolved = []
                        target = target[len(root) + 1:]
                    pending.extendleft(reversed(target.split("/")))
                else:
                    if pending and not stat.S_ISDIR(before.st_mode):
                        raise ConversionReviewValidationError("release intermediate is not a directory")
                    if stat.S_ISDIR(before.st_mode):
                        prior = directories.setdefault(candidate, _identity(before))
                        if prior != _identity(before):
                            raise ConversionReviewValidationError("release directory changed")
                    resolved.append(part)
            finally:
                os.close(parent)
        data = read_runtime_file_bytes(
            root + "/" + "/".join(resolved),
            expected_length=expected_length, expected_sha256=expected_sha256,
        )
        for path, identity, target in links:
            _, parent, leaf = _open_direct_parent(path, label="release link recheck")
            try:
                if _identity(os.stat(leaf, dir_fd=parent, follow_symlinks=False)) != identity \
                        or os.readlink(leaf, dir_fd=parent) != target:
                    raise ConversionReviewValidationError("release link changed after acquisition")
            finally:
                os.close(parent)
        for path, identity in directories.items():
            _, descriptor, _ = _open_direct_parent(path + "/sentinel", label="release directory recheck")
            try:
                if _identity(os.fstat(descriptor)) != identity:
                    raise ConversionReviewValidationError("release directory changed after acquisition")
            finally:
                os.close(descriptor)
        return data
    except OSError as exc:
        raise ConversionReviewValidationError("release member acquisition failed") from exc
