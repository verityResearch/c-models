"""Descriptor-held binary acquisition for synthetic runtime development."""

import hashlib
import os
import stat

from validate_english_judge_conversion_review import (
    ConversionReviewValidationError, _open_direct_parent, _identity,
    _read_exact_descriptor_bytes, _direct_path_status,
)


def read_runtime_file_bytes(path: str, *, expected_length: int, expected_sha256: str) -> bytes:
    """Read one direct regular singly linked file against supplied expectations.

    Expectations are caller-supplied, not authenticated enrollment. Returning
    immutable bytes does not seal a filesystem or authorize their execution.
    Source symlink resolution is deliberately unsupported by this primitive.
    """
    if type(path) is not str:
        raise ConversionReviewValidationError("runtime path must be exact text")
    if type(expected_length) is not int or not 0 <= expected_length <= 64 * 1024 * 1024:
        raise ConversionReviewValidationError("runtime byte length is not bounded")
    if type(expected_sha256) is not str or len(expected_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in expected_sha256
    ):
        raise ConversionReviewValidationError("runtime digest is not canonical")
    absolute, parent, leaf = _open_direct_parent(path, label="synthetic runtime")
    descriptor = None
    try:
        descriptor = os.open(leaf, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size != expected_length:
            raise ConversionReviewValidationError("runtime file metadata differs")
        data = _read_exact_descriptor_bytes(descriptor, expected_length, label="synthetic runtime")
        after = os.fstat(descriptor)
        if _identity(before) != _identity(after) or _identity(after) != _identity(
            _direct_path_status(absolute, label="synthetic runtime")
        ):
            raise ConversionReviewValidationError("runtime file identity changed")
        if hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ConversionReviewValidationError("runtime file digest differs")
        return data
    except OSError as exc:
        raise ConversionReviewValidationError("runtime file acquisition failed") from exc
    finally:
        try:
            if descriptor is not None:
                os.close(descriptor)
        finally:
            os.close(parent)
