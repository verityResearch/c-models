"""Synthetic private-copy staging, deliberately separate from runtime sealing."""

from collections.abc import Iterator
from contextlib import contextmanager
import os
import stat
from pathlib import Path
from tempfile import TemporaryDirectory

from english_judge_conversion_review_v2_runtime_bytes import read_runtime_file_bytes
from english_judge_conversion_review_v2_source_links import read_release_member
from validate_english_judge_conversion_review import ConversionReviewValidationError, _identity, _open_direct_parent


def _verify_staged_tree(destination: Path, members: tuple[tuple[str, int, str, bool], ...],
                        *, directory_mode: int = 0o700) -> dict[str, tuple[int, ...]]:
    """Check a caller-private tree; this observation is not a persistent seal."""
    expected_files = {name: (length, digest, executable) for name, length, digest, executable in members}
    expected_dirs = {"."}
    for name in expected_files:
        expected_dirs.update(str(p) for p in Path(name).parents)
    observed_files: set[str] = set()
    observed_dirs: set[str] = set()
    identities: dict[str, tuple[int, ...]] = {}
    def reject_walk_error(error: OSError) -> None:
        raise ConversionReviewValidationError("staged inventory traversal incomplete") from error
    for directory, folders, files in os.walk(destination, followlinks=False, onerror=reject_walk_error):
        current = Path(directory)
        relative = str(current.relative_to(destination))
        metadata = current.lstat()
        if not stat.S_ISDIR(metadata.st_mode) or stat.S_IMODE(metadata.st_mode) != directory_mode:
            raise ConversionReviewValidationError("staged directory metadata differs")
        observed_dirs.add(relative)
        identities[relative] = _identity(metadata)
        for name in folders:
            if (current / name).is_symlink():
                raise ConversionReviewValidationError("staged directory link")
        for name in files:
            path = current / name
            logical = str(path.relative_to(destination))
            if logical not in expected_files:
                raise ConversionReviewValidationError("unexpected staged file")
            length, digest, executable = expected_files[logical]
            metadata = path.lstat()
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_nlink != 1 \
                    or stat.S_IMODE(metadata.st_mode) != (0o555 if executable else 0o444):
                raise ConversionReviewValidationError("staged file metadata differs")
            read_runtime_file_bytes(str(path), expected_length=length, expected_sha256=digest)
            observed_files.add(logical)
            identities[logical] = _identity(metadata)
    if observed_files != set(expected_files) or observed_dirs != expected_dirs:
        raise ConversionReviewValidationError("staged inventory differs")
    return identities


@contextmanager
def stage_release_members(
    root: str, members: tuple[tuple[str, int, str, bool], ...], *, scratch_parent: str,
    read_only_traversal: bool = False,
) -> Iterator[Path]:
    """Yield a temporary independent copy, NOT a sealed or enrolled runtime.

    Members are (relative name, byte length, SHA-256, executable). The caller
    must supply private trusted scratch. Owner-controlled permissions do not
    prevent owner writes; a separate privileged seal/confinement gate is needed.
    Opt-in read_only_traversal finalizes directories to 0555 for a future
    privilege-dropped child, without relaxing the private scratch boundary.
    """
    if type(read_only_traversal) is not bool:
        raise ConversionReviewValidationError("traversal option must be an exact Boolean")
    _validate_members(members)
    if type(scratch_parent) is not str:
        raise ConversionReviewValidationError("scratch parent must be exact text")
    _, descriptor, _ = _open_direct_parent(scratch_parent + "/sentinel", label="private scratch")
    try:
        metadata = os.fstat(descriptor)
        if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) & 0o077:
            raise ConversionReviewValidationError("scratch parent must be private and caller-owned")
    finally:
        os.close(descriptor)
    with TemporaryDirectory(prefix="synthetic-runtime-", dir=scratch_parent) as temporary:
        destination = Path(temporary)
        _copy_members(root, members, destination, read_only_traversal=read_only_traversal)
        directory_mode = 0o555 if read_only_traversal else 0o700
        identities = _verify_staged_tree(destination, members, directory_mode=directory_mode)
        yield destination
        if _verify_staged_tree(destination, members, directory_mode=directory_mode) != identities:
            raise ConversionReviewValidationError("staged identity changed during use")


def _validate_members(members: tuple[tuple[str, int, str, bool], ...]) -> None:
    if type(members) is not tuple or not 0 < len(members) <= 4096:
        raise ConversionReviewValidationError("staging inventory is not bounded")
    names: set[str] = set()
    required_directories: set[str] = set()
    total = 0
    for entry in members:
        if type(entry) is not tuple or len(entry) != 4:
            raise ConversionReviewValidationError("staging member shape differs")
        name, length, digest, executable = entry
        if type(name) is not str or not name or len(name) > 4096 or "\x00" in name \
                or name.startswith("/") or any(p in {"", ".", ".."} for p in name.split("/")):
            raise ConversionReviewValidationError("staging member name differs")
        parents = {str(parent) for parent in Path(name).parents if str(parent) != "."}
        if name in names or name in required_directories or parents & names:
            raise ConversionReviewValidationError("staging member collision")
        if type(length) is not int or not 0 <= length <= 64 * 1024 * 1024 \
                or type(digest) is not str or len(digest) != 64 \
                or any(c not in "0123456789abcdef" for c in digest) \
                or type(executable) is not bool:
            raise ConversionReviewValidationError("staging expectations differ")
        names.add(name)
        required_directories.update(parents)
        total += length
    if total > 256 * 1024 * 1024:
        raise ConversionReviewValidationError("staging aggregate limit")


def _copy_members(root: str, members: tuple[tuple[str, int, str, bool], ...],
                  destination: Path, *, read_only_traversal: bool) -> None:
    for name, length, digest, executable in members:
        data = read_release_member(root, name, expected_length=length, expected_sha256=digest)
        target = destination / name
        parent = destination
        for part in Path(name).parts[:-1]:
            parent = parent / part
            parent.mkdir(mode=0o700, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
            os.fchmod(stream.fileno(), 0o555 if executable else 0o444)
    directory_mode = 0o555 if read_only_traversal else 0o700
    if read_only_traversal:
        for directory, _, _ in os.walk(destination, topdown=False, followlinks=False):
            os.chmod(directory, directory_mode)


def populate_release_members(root: str, members: tuple[tuple[str, int, str, bool], ...],
                             *, destination: str) -> dict[str, tuple[int, ...]]:
    """Populate empty caller-owned storage; leave disposal to its mount owner.

    Trusted exclusive destination required. Failure may leave partial files;
    caller must discard its owned storage without executing or releasing data.
    Returned identities are a copy baseline, not a seal or runtime authority.
    """
    _validate_members(members)
    if type(destination) is not str:
        raise ConversionReviewValidationError("destination must be exact text")
    _, descriptor, _ = _open_direct_parent(destination + "/sentinel", label="owned snapshot")
    try:
        metadata = os.fstat(descriptor)
        if metadata.st_uid != os.geteuid() or stat.S_IMODE(metadata.st_mode) != 0o700:
            raise ConversionReviewValidationError("destination must be private and caller-owned")
        if os.listdir(descriptor):
            raise ConversionReviewValidationError("destination must be empty")
    finally:
        os.close(descriptor)
    target = Path(destination)
    _copy_members(root, members, target, read_only_traversal=True)
    return _verify_staged_tree(target, members, directory_mode=0o555)
