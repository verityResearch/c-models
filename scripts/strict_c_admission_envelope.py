"""Authenticated strict-C admission envelopes and durable publication.

The composite admission lane needs one crash-consistent object containing both
the admitted samples and the exact run/checkpoint contract that authorized
them.  This module deliberately does not know the admission policy.  It owns
only the envelope integrity and destination transaction boundary.

Resume callers must hold :func:`admission_destination_transaction` from the
initial load through publication.  A loaded capability is valid only for that
lease, process, and destination identity.
"""

from __future__ import annotations

import copy
import ctypes
import errno
import hashlib
import json
import os
import re
import secrets
import stat
import sys
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping, Sequence

try:
    from .strict_c_holdout_guard import assert_strict_c_holdout_disjoint
except ImportError:  # Direct script imports place scripts/ on sys.path.
    from strict_c_holdout_guard import assert_strict_c_holdout_disjoint


ADMISSION_ENVELOPE_SCHEMA_VERSION = 2
MAX_ADMISSION_ENVELOPE_BYTES = 1024 * 1024 * 1024
MAX_ADMISSION_DIRECTORY_ENTRIES = 100_000
_DIGEST_RE = re.compile(r"[0-9a-f]{64}")
_SAMPLES_DIGEST_DOMAIN = b"strict-c-admission-samples-v1\0"
_ENVELOPE_DIGEST_DOMAIN = b"strict-c-admission-envelope-v1\0"
# Share the destination lock namespace with every verified-dataset writer.
# Composite envelopes need stronger publication semantics, but they must still
# serialize against legacy admission and merge writers for the same path.
_LOCK_PREFIX = ".verified-dataset-"
_TEMP_PREFIX = ".strict-c-admission-stage-"


class AdmissionEnvelopeError(ValueError):
    """The serialized admission envelope violates its integrity contract."""


class AdmissionPublicationError(RuntimeError):
    """A destination cannot be safely loaded or atomically published."""


def _canonical_json_bytes(value: Any) -> bytes:
    try:
        encoded = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        return encoded.encode("utf-8")
    except (TypeError, ValueError, UnicodeEncodeError) as exc:
        raise AdmissionEnvelopeError(
            f"admission envelope is not canonical JSON: {exc}"
        ) from exc


def _json_clone(value: Any) -> Any:
    """Copy through canonical JSON so tuples and custom mappings cannot leak."""
    return json.loads(_canonical_json_bytes(value).decode("utf-8"))


def _sha256(domain: bytes, value: Any) -> str:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(_canonical_json_bytes(value))
    return digest.hexdigest()


def admission_samples_sha256(samples: Sequence[Mapping[str, Any]]) -> str:
    """Return the domain-separated digest of canonical admitted samples."""
    return _sha256(_SAMPLES_DIGEST_DOMAIN, samples)


def _unsigned_envelope(payload: Mapping[str, Any]) -> dict[str, Any]:
    unsigned = copy.deepcopy(dict(payload))
    manifest = unsigned.get("admission_manifest")
    if isinstance(manifest, dict):
        manifest.pop("envelope_sha256", None)
    return unsigned


def admission_envelope_sha256(payload: Mapping[str, Any]) -> str:
    """Hash the canonical envelope with only its recursive hash omitted."""
    return _sha256(_ENVELOPE_DIGEST_DOMAIN, _unsigned_envelope(payload))


def build_admission_envelope(
    samples: Sequence[Mapping[str, Any]],
    admission_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a canonical schema-v2 envelope with embedded integrity digests.

    ``admission_manifest`` may contain arbitrary policy-owned fields such as
    ``run_contract`` and ``checkpoint``.  Stale caller-supplied integrity fields
    are replaced so resume code can rebuild directly from a prior manifest.
    """
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)):
        raise TypeError("samples must be a sequence of JSON objects")
    if not isinstance(admission_manifest, Mapping):
        raise TypeError("admission_manifest must be a mapping")
    samples_copy = _json_clone(samples)
    if not isinstance(samples_copy, list) or any(
        not isinstance(sample, dict) for sample in samples_copy
    ):
        raise AdmissionEnvelopeError("samples must contain only JSON objects")
    manifest_copy = _json_clone(admission_manifest)
    if not isinstance(manifest_copy, dict):
        raise AdmissionEnvelopeError("admission_manifest must be a JSON object")
    manifest_copy.pop("samples_sha256", None)
    manifest_copy.pop("envelope_sha256", None)
    manifest_copy["samples_sha256"] = admission_samples_sha256(samples_copy)
    payload: dict[str, Any] = {
        "schema_version": ADMISSION_ENVELOPE_SCHEMA_VERSION,
        "admission_manifest": manifest_copy,
        "samples": samples_copy,
    }
    manifest_copy["envelope_sha256"] = admission_envelope_sha256(payload)
    return validate_admission_envelope(payload)


def validate_admission_envelope(
    payload: Any,
    *,
    source: str = "<admission envelope>",
) -> dict[str, Any]:
    """Validate shape and both canonical digests; return a detached JSON copy."""
    if not isinstance(source, str):
        raise TypeError("source must be str")
    if not isinstance(payload, dict):
        raise AdmissionEnvelopeError(f"{source}: envelope must be a JSON object")
    if set(payload) != {"schema_version", "admission_manifest", "samples"}:
        raise AdmissionEnvelopeError(
            f"{source}: envelope keys must be exactly schema_version, "
            "admission_manifest, samples"
        )
    version = payload["schema_version"]
    if (
        isinstance(version, bool)
        or not isinstance(version, int)
        or version != ADMISSION_ENVELOPE_SCHEMA_VERSION
    ):
        raise AdmissionEnvelopeError(
            f"{source}: schema_version must equal "
            f"{ADMISSION_ENVELOPE_SCHEMA_VERSION}"
        )
    manifest = payload["admission_manifest"]
    samples = payload["samples"]
    if not isinstance(manifest, dict):
        raise AdmissionEnvelopeError(
            f"{source}: admission_manifest must be a JSON object"
        )
    if not isinstance(samples, list) or any(
        not isinstance(sample, dict) for sample in samples
    ):
        raise AdmissionEnvelopeError(
            f"{source}: samples must be a JSON array of objects"
        )
    assert_strict_c_holdout_disjoint(
        samples,
        source=f"authenticated Strict-C admission envelope {source}",
    )
    for field in ("samples_sha256", "envelope_sha256"):
        value = manifest.get(field)
        if not isinstance(value, str) or _DIGEST_RE.fullmatch(value) is None:
            raise AdmissionEnvelopeError(
                f"{source}: admission_manifest.{field} must be lowercase SHA-256"
            )
    expected_samples = admission_samples_sha256(samples)
    if manifest["samples_sha256"] != expected_samples:
        raise AdmissionEnvelopeError(
            f"{source}: admission_manifest.samples_sha256 mismatch"
        )
    expected_envelope = admission_envelope_sha256(payload)
    if manifest["envelope_sha256"] != expected_envelope:
        raise AdmissionEnvelopeError(
            f"{source}: admission_manifest.envelope_sha256 mismatch"
        )
    detached = _json_clone(payload)
    if len(_canonical_json_bytes(detached)) + 1 > MAX_ADMISSION_ENVELOPE_BYTES:
        raise AdmissionEnvelopeError(
            f"{source}: admission envelope exceeds the publication byte limit"
        )
    return detached


def _reject_duplicate_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise AdmissionEnvelopeError(f"duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise AdmissionEnvelopeError(f"non-finite JSON number is forbidden: {value}")


def parse_admission_envelope(
    raw: str | bytes | bytearray,
    *,
    source: str = "<admission envelope>",
) -> dict[str, Any]:
    """Strictly parse JSON (including recursive duplicate-key rejection)."""
    if not isinstance(source, str):
        raise TypeError("source must be str")
    if isinstance(raw, (bytes, bytearray)):
        if len(raw) > MAX_ADMISSION_ENVELOPE_BYTES:
            raise AdmissionEnvelopeError(
                f"{source}: admission envelope exceeds the publication byte limit"
            )
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            raise AdmissionEnvelopeError(f"{source}: invalid UTF-8") from exc
    elif isinstance(raw, str):
        if len(raw.encode("utf-8")) > MAX_ADMISSION_ENVELOPE_BYTES:
            raise AdmissionEnvelopeError(
                f"{source}: admission envelope exceeds the publication byte limit"
            )
        text = raw
    else:
        raise TypeError("raw envelope must be str or bytes")
    try:
        payload = json.loads(
            text,
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except AdmissionEnvelopeError as exc:
        raise AdmissionEnvelopeError(f"{source}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise AdmissionEnvelopeError(f"{source}: malformed JSON: {exc}") from exc
    return validate_admission_envelope(payload, source=source)


def encode_admission_envelope(payload: Mapping[str, Any]) -> bytes:
    """Validate and encode one canonical envelope with a trailing newline."""
    validated = validate_admission_envelope(payload)
    encoded = _canonical_json_bytes(validated) + b"\n"
    if len(encoded) > MAX_ADMISSION_ENVELOPE_BYTES:
        raise AdmissionEnvelopeError(
            "admission envelope exceeds the publication byte limit"
        )
    return encoded


@dataclass(frozen=True)
class DestinationIdentity:
    """Exact regular-file identity used by resume compare-and-swap."""

    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def from_stat(cls, info: os.stat_result) -> "DestinationIdentity":
        return cls(
            int(info.st_dev),
            int(info.st_ino),
            int(info.st_size),
            int(info.st_mtime_ns),
            int(info.st_ctime_ns),
        )

    def matches(self, info: os.stat_result) -> bool:
        return self == self.from_stat(info)

    def matches_after_rename(self, info: os.stat_result) -> bool:
        """Match content state while allowing rename-induced ctime changes."""
        return (
            self.device == int(info.st_dev)
            and self.inode == int(info.st_ino)
            and self.size == int(info.st_size)
            and self.mtime_ns == int(info.st_mtime_ns)
        )


@dataclass(frozen=True)
class BoundAdmissionEnvelope:
    """Validated envelope bound to one live destination transaction."""

    payload: dict[str, Any]
    identity: DestinationIdentity
    content_sha256: str
    _lease_token: str
    _pid: int

    @property
    def samples(self) -> list[dict[str, Any]]:
        return self.payload["samples"]

    @property
    def admission_manifest(self) -> dict[str, Any]:
        return self.payload["admission_manifest"]


@dataclass
class _StagedFile:
    name: str
    descriptor: int
    identity: DestinationIdentity
    content_sha256: str


def _identity_key(info: os.stat_result) -> tuple[int, int]:
    return int(info.st_dev), int(info.st_ino)


def _require_private_regular(
    info: os.stat_result,
    *,
    label: str,
    private_mode: bool = False,
) -> None:
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise AdmissionPublicationError(
            f"{label} must be a singly-linked regular file"
        )
    if private_mode and stat.S_IMODE(info.st_mode) & 0o077:
        raise AdmissionPublicationError(f"{label} must not grant group/other access")


def _read_descriptor(descriptor: int, maximum_bytes: int) -> bytes:
    if (
        isinstance(maximum_bytes, bool)
        or not isinstance(maximum_bytes, int)
        or maximum_bytes < 1
    ):
        raise ValueError("maximum_bytes must be a positive int")
    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = os.read(descriptor, min(1024 * 1024, maximum_bytes + 1 - total))
        if not chunk:
            break
        chunks.append(chunk)
        total += len(chunk)
        if total > maximum_bytes:
            raise AdmissionPublicationError(
                f"admission envelope exceeds {maximum_bytes} bytes"
            )
    return b"".join(chunks)


def _write_all(descriptor: int, content: bytes) -> None:
    view = memoryview(content)
    while view:
        written = os.write(descriptor, view)
        if written <= 0:
            raise OSError("short write while staging admission envelope")
        view = view[written:]


def _renameat2(
    directory_descriptor: int,
    source_name: str,
    destination_name: str,
    flag: int,
) -> None:
    if not sys.platform.startswith("linux"):
        raise AdmissionPublicationError(
            "strict admission publication requires Linux renameat2"
        )
    libc = ctypes.CDLL(None, use_errno=True)
    rename = getattr(libc, "renameat2", None)
    if rename is None:
        raise AdmissionPublicationError("Linux renameat2 is unavailable")
    rename.argtypes = (
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    )
    rename.restype = ctypes.c_int
    result = rename(
        directory_descriptor,
        os.fsencode(source_name),
        directory_descriptor,
        os.fsencode(destination_name),
        flag,
    )
    if result == 0:
        return
    error = ctypes.get_errno()
    if error in (errno.ENOSYS, errno.ENOTSUP, errno.EINVAL):
        raise AdmissionPublicationError(
            f"required renameat2 operation is unsupported: {os.strerror(error)}"
        )
    raise OSError(error, os.strerror(error), destination_name)


def _rename_noreplace(
    directory_descriptor: int, source_name: str, destination_name: str
) -> None:
    _renameat2(directory_descriptor, source_name, destination_name, 1)


def _rename_exchange(
    directory_descriptor: int, source_name: str, destination_name: str
) -> None:
    _renameat2(directory_descriptor, source_name, destination_name, 2)


class AdmissionDestinationLease:
    """Held parent/lock/destination transaction for one admission envelope."""

    def __init__(self, path: str | bytes | os.PathLike[str], *, blocking: bool):
        if not isinstance(path, (str, bytes, os.PathLike)):
            raise TypeError("admission destination must be str/bytes/PathLike")
        if not isinstance(blocking, bool):
            raise TypeError("blocking must be bool")
        absolute = os.path.abspath(os.fsdecode(path))
        basename = os.path.basename(absolute)
        if basename in {"", ".", ".."} or "/" in basename or "\x00" in basename:
            raise ValueError("admission destination must name one file")
        requested_parent = os.path.dirname(absolute) or "."
        os.makedirs(requested_parent, exist_ok=True)
        self._parent_path = os.path.realpath(requested_parent)
        self.path = os.path.join(self._parent_path, basename)
        self._destination_name = basename
        self._blocking = blocking
        self._pid = os.getpid()
        self._token = secrets.token_hex(32)
        self._directory_descriptor = -1
        self._directory_identity: tuple[int, int] | None = None
        self._lock_descriptor = -1
        self._lock_name = self._lock_basename()
        lock_digest = self._lock_name.removeprefix(_LOCK_PREFIX).removesuffix(
            ".lock.tmp"
        )
        self._stage_prefix = f"{_TEMP_PREFIX}{lock_digest}-"
        self._lock_identity: tuple[int, int] | None = None
        self._loaded: BoundAdmissionEnvelope | None = None
        self._loaded_descriptor = -1
        self._active = False

    def _lock_basename(self) -> str:
        key = unicodedata.normalize("NFC", self.path).casefold()
        digest = hashlib.sha256(os.fsencode(key)).hexdigest()
        return f"{_LOCK_PREFIX}{digest}.lock.tmp"

    def __enter__(self) -> "AdmissionDestinationLease":
        try:
            flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
            flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            self._directory_descriptor = os.open(self._parent_path, flags)
            directory_info = os.fstat(self._directory_descriptor)
            path_info = os.stat(self._parent_path, follow_symlinks=False)
            if (
                not stat.S_ISDIR(directory_info.st_mode)
                or _identity_key(directory_info) != _identity_key(path_info)
            ):
                raise AdmissionPublicationError(
                    "admission destination parent changed during open"
                )
            self._directory_identity = _identity_key(directory_info)
            self._open_lock()
            self._active = True
            self._assert_transaction_current()
            self._cleanup_stale_stages()
            return self
        except BaseException:
            self.close()
            raise

    def _open_lock(self) -> None:
        try:
            import fcntl
        except ImportError as exc:  # pragma: no cover - POSIX repository baseline
            raise AdmissionPublicationError("admission lock requires POSIX flock") from exc
        flags = os.O_RDWR | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            descriptor = os.open(
                self._lock_name,
                flags | os.O_CREAT | os.O_EXCL,
                0o600,
                dir_fd=self._directory_descriptor,
            )
        except FileExistsError:
            descriptor = os.open(
                self._lock_name, flags, dir_fd=self._directory_descriptor
            )
        self._lock_descriptor = descriptor
        opened = os.fstat(descriptor)
        bound = os.stat(
            self._lock_name,
            dir_fd=self._directory_descriptor,
            follow_symlinks=False,
        )
        _require_private_regular(opened, label="admission lock", private_mode=True)
        _require_private_regular(bound, label="admission lock", private_mode=True)
        if _identity_key(opened) != _identity_key(bound):
            raise AdmissionPublicationError("admission lock entry changed during open")
        self._lock_identity = _identity_key(opened)
        operation = fcntl.LOCK_EX | (0 if self._blocking else fcntl.LOCK_NB)
        try:
            fcntl.flock(descriptor, operation)
        except BlockingIOError as exc:
            raise AdmissionPublicationError(
                f"another writer owns admission destination {self.path}"
            ) from exc

    def _require_active(self) -> None:
        if not self._active or self._pid != os.getpid():
            raise AdmissionPublicationError(
                "admission destination lease is inactive or belongs to another process"
            )

    def _assert_transaction_current(self) -> None:
        if self._directory_descriptor < 0 or self._lock_descriptor < 0:
            raise AdmissionPublicationError("admission destination lease is not open")
        directory_open = os.fstat(self._directory_descriptor)
        directory_bound = os.stat(self._parent_path, follow_symlinks=False)
        if (
            not stat.S_ISDIR(directory_open.st_mode)
            or self._directory_identity != _identity_key(directory_open)
            or self._directory_identity != _identity_key(directory_bound)
        ):
            raise AdmissionPublicationError("admission destination parent was replaced")
        lock_open = os.fstat(self._lock_descriptor)
        try:
            lock_bound = os.stat(
                self._lock_name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
        except OSError as exc:
            raise AdmissionPublicationError("admission lock entry disappeared") from exc
        _require_private_regular(lock_open, label="admission lock", private_mode=True)
        _require_private_regular(lock_bound, label="admission lock", private_mode=True)
        if (
            self._lock_identity != _identity_key(lock_open)
            or self._lock_identity != _identity_key(lock_bound)
        ):
            raise AdmissionPublicationError("admission lock entry was replaced")

    def _stat_destination(self) -> os.stat_result | None:
        try:
            return os.stat(
                self._destination_name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise AdmissionPublicationError(
                f"cannot inspect admission destination: {exc}"
            ) from exc

    def _cleanup_stale_stages(self) -> None:
        """Remove only unambiguous pre-install crash leftovers.

        A stage beside an existing destination may be either a harmless
        pre-exchange leftover or the displaced bytes from a crash immediately
        after ``RENAME_EXCHANGE``.  Path names alone cannot distinguish those
        states.  Preserve both objects and fail closed instead of deleting
        potentially authoritative bytes.
        """
        pattern = re.compile(
            rf"{re.escape(self._stage_prefix)}[0-9a-f]{{48}}\.tmp"
        )
        removed = False
        names: list[str] = []
        try:
            with os.scandir(self._directory_descriptor) as entries:
                for count, entry in enumerate(entries, start=1):
                    if count > MAX_ADMISSION_DIRECTORY_ENTRIES:
                        raise AdmissionPublicationError(
                            "admission destination directory exceeds the "
                            "entry limit"
                        )
                    if pattern.fullmatch(entry.name) is not None:
                        names.append(entry.name)
        except OSError as exc:
            raise AdmissionPublicationError(
                f"cannot inspect admission staging directory: {exc}"
            ) from exc
        if names and self._stat_destination() is not None:
            raise AdmissionPublicationError(
                "ambiguous admission stage and destination preserved; "
                "manual recovery is required"
            )
        for name in names:
            try:
                info = os.stat(
                    name,
                    dir_fd=self._directory_descriptor,
                    follow_symlinks=False,
                )
            except OSError as exc:
                raise AdmissionPublicationError(
                    f"cannot inspect stale admission stage {name}: {exc}"
                ) from exc
            _require_private_regular(
                info, label=f"stale admission stage {name}", private_mode=True
            )
            if hasattr(os, "geteuid") and info.st_uid != os.geteuid():
                raise AdmissionPublicationError(
                    f"stale admission stage {name} has another owner"
                )
            if not self._unlink_if_identity(name, _identity_key(info)):
                raise AdmissionPublicationError(
                    f"stale admission stage {name} changed during cleanup"
                )
            removed = True
        if removed:
            os.fsync(self._directory_descriptor)
        self._assert_transaction_current()

    def _open_destination(self) -> int:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        try:
            return os.open(
                self._destination_name, flags, dir_fd=self._directory_descriptor
            )
        except OSError as exc:
            raise AdmissionPublicationError(
                "admission destination must be an existing non-symlink regular file"
            ) from exc

    def load_existing(
        self, *, maximum_bytes: int = MAX_ADMISSION_ENVELOPE_BYTES
    ) -> BoundAdmissionEnvelope:
        """Strictly load and retain the exact destination inode for resume CAS."""
        self._require_active()
        self._assert_transaction_current()
        if self._loaded_descriptor >= 0:
            os.close(self._loaded_descriptor)
            self._loaded_descriptor = -1
            self._loaded = None
        descriptor = self._open_destination()
        try:
            opened_before = os.fstat(descriptor)
            bound_before = self._stat_destination()
            if bound_before is None:
                raise AdmissionPublicationError("admission destination disappeared")
            _require_private_regular(opened_before, label="admission destination")
            _require_private_regular(bound_before, label="admission destination")
            if _identity_key(opened_before) != _identity_key(bound_before):
                raise AdmissionPublicationError(
                    "admission destination changed during open"
                )
            content = _read_descriptor(descriptor, maximum_bytes)
            opened_after = os.fstat(descriptor)
            bound_after = self._stat_destination()
            identity = DestinationIdentity.from_stat(opened_before)
            _require_private_regular(
                opened_after, label="admission destination"
            )
            if bound_after is not None:
                _require_private_regular(
                    bound_after, label="admission destination"
                )
            if (
                bound_after is None
                or not identity.matches(opened_after)
                or not identity.matches(bound_after)
            ):
                raise AdmissionPublicationError(
                    "admission destination changed while being read"
                )
            payload = parse_admission_envelope(content, source=self.path)
            loaded = BoundAdmissionEnvelope(
                payload=payload,
                identity=identity,
                content_sha256=hashlib.sha256(content).hexdigest(),
                _lease_token=self._token,
                _pid=self._pid,
            )
            self._loaded_descriptor = descriptor
            self._loaded = loaded
            return loaded
        except BaseException:
            os.close(descriptor)
            raise

    def _stage(self, payload: Mapping[str, Any]) -> _StagedFile:
        content = encode_admission_envelope(payload)
        self._assert_transaction_current()
        for _ in range(128):
            name = f"{self._stage_prefix}{secrets.token_hex(24)}.tmp"
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
            try:
                descriptor = os.open(
                    name, flags, 0o600, dir_fd=self._directory_descriptor
                )
                break
            except FileExistsError:
                continue
        else:  # pragma: no cover - cryptographically implausible
            raise AdmissionPublicationError("could not allocate admission staging file")
        owned_identity = _identity_key(os.fstat(descriptor))
        try:
            _write_all(descriptor, content)
            os.fsync(descriptor)
            opened = os.fstat(descriptor)
            bound = os.stat(
                name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
            _require_private_regular(opened, label="admission staging file")
            _require_private_regular(bound, label="admission staging file")
            if _identity_key(opened) != _identity_key(bound):
                raise AdmissionPublicationError("admission staging file was replaced")
            return _StagedFile(
                name=name,
                descriptor=descriptor,
                identity=DestinationIdentity.from_stat(opened),
                content_sha256=hashlib.sha256(content).hexdigest(),
            )
        except BaseException:
            os.close(descriptor)
            self._unlink_if_identity(name, owned_identity)
            raise

    def _unlink_if_identity(
        self, name: str, expected: tuple[int, int] | None
    ) -> bool:
        if not name:
            return False
        try:
            current = os.stat(
                name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
        except OSError:
            return False
        if expected is not None and _identity_key(current) != expected:
            return False
        try:
            os.unlink(name, dir_fd=self._directory_descriptor)
            return True
        except OSError:
            return False

    def _assert_loaded_current(self, expected: BoundAdmissionEnvelope) -> None:
        if (
            expected is not self._loaded
            or expected._lease_token != self._token
            or expected._pid != self._pid
            or self._loaded_descriptor < 0
        ):
            raise AdmissionPublicationError(
                "resume expected identity was not loaded by this transaction"
            )
        opened = os.fstat(self._loaded_descriptor)
        bound = self._stat_destination()
        _require_private_regular(opened, label="admission destination")
        if bound is not None:
            _require_private_regular(bound, label="admission destination")
        if (
            bound is None
            or not expected.identity.matches(opened)
            or not expected.identity.matches(bound)
        ):
            raise AdmissionPublicationError(
                "admission destination identity changed before resume publication"
            )
        descriptor = self._open_destination()
        try:
            current = os.fstat(descriptor)
            _require_private_regular(current, label="admission destination")
            if not expected.identity.matches(current):
                raise AdmissionPublicationError(
                    "admission destination identity changed before resume publication"
                )
            content = _read_descriptor(descriptor, MAX_ADMISSION_ENVELOPE_BYTES)
            after = os.fstat(descriptor)
            _require_private_regular(after, label="admission destination")
            if (
                not expected.identity.matches(after)
                or hashlib.sha256(content).hexdigest() != expected.content_sha256
            ):
                raise AdmissionPublicationError(
                    "admission destination bytes changed before resume publication"
                )
        finally:
            os.close(descriptor)

    def assert_existing_current(self, expected: BoundAdmissionEnvelope) -> None:
        """Reassert one loaded resume object without publishing a replacement."""
        self._require_active()
        self._assert_transaction_current()
        self._assert_loaded_current(expected)

    def _assert_named_file(
        self,
        name: str,
        identity: DestinationIdentity,
        content_sha256: str,
    ) -> None:
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        descriptor = os.open(name, flags, dir_fd=self._directory_descriptor)
        try:
            opened = os.fstat(descriptor)
            bound = os.stat(
                name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
            _require_private_regular(opened, label="published admission file")
            _require_private_regular(bound, label="published admission file")
            content = _read_descriptor(
                descriptor, MAX_ADMISSION_ENVELOPE_BYTES
            )
            opened_after = os.fstat(descriptor)
            bound_after = os.stat(
                name,
                dir_fd=self._directory_descriptor,
                follow_symlinks=False,
            )
            _require_private_regular(
                opened_after, label="published admission file"
            )
            _require_private_regular(
                bound_after, label="published admission file"
            )
            if (
                not identity.matches_after_rename(opened)
                or not identity.matches_after_rename(bound)
                or not identity.matches_after_rename(opened_after)
                or not identity.matches_after_rename(bound_after)
                or hashlib.sha256(content).hexdigest() != content_sha256
            ):
                raise AdmissionPublicationError(
                    "published admission file differs from staged identity"
                )
        finally:
            os.close(descriptor)

    def publish_fresh(
        self, payload: Mapping[str, Any]
    ) -> DestinationIdentity:
        """Atomically create a new destination; never replace any path."""
        self._require_active()
        self._assert_transaction_current()
        if self._stat_destination() is not None:
            raise AdmissionPublicationError(
                "fresh admission destination already exists; refusing to overwrite"
            )
        staged = self._stage(payload)
        installed = False
        try:
            self._assert_transaction_current()
            if self._stat_destination() is not None:
                raise AdmissionPublicationError(
                    "fresh admission destination appeared before publication"
                )
            try:
                _rename_noreplace(
                    self._directory_descriptor,
                    staged.name,
                    self._destination_name,
                )
            except FileExistsError as exc:
                raise AdmissionPublicationError(
                    "fresh admission destination appeared before publication"
                ) from exc
            installed = True
            try:
                self._assert_named_file(
                    self._destination_name, staged.identity, staged.content_sha256
                )
                self._assert_transaction_current()
                result = DestinationIdentity.from_stat(
                    os.stat(
                        self._destination_name,
                        dir_fd=self._directory_descriptor,
                        follow_symlinks=False,
                    )
                )
                os.fsync(self._directory_descriptor)
            except BaseException:
                if self._unlink_if_identity(
                    self._destination_name,
                    (staged.identity.device, staged.identity.inode),
                ):
                    installed = False
                    try:
                        os.fsync(self._directory_descriptor)
                    except OSError:
                        pass
                raise
            staged.name = ""
            return result
        finally:
            try:
                os.close(staged.descriptor)
            except OSError:
                pass
            if staged.name and not installed:
                self._unlink_if_identity(
                    staged.name,
                    (staged.identity.device, staged.identity.inode),
                )

    def _rollback_exchange(
        self, staged: _StagedFile, expected: BoundAdmissionEnvelope
    ) -> None:
        # Destination must still be our staged inode.  The displaced inode may
        # be either ``expected`` or a noncooperating writer that won the narrow
        # race immediately before RENAME_EXCHANGE; swapping first preserves
        # whichever object was displaced.
        self._assert_named_file(
            self._destination_name, staged.identity, staged.content_sha256
        )
        _rename_exchange(
            self._directory_descriptor, staged.name, self._destination_name
        )
        self._assert_named_file(staged.name, staged.identity, staged.content_sha256)
        try:
            self._assert_named_file(
                self._destination_name, expected.identity, expected.content_sha256
            )
        except AdmissionPublicationError:
            # A pre-exchange competitor is restored byte-for-byte even though
            # it cannot satisfy this transaction's expected identity.
            pass
        try:
            os.fsync(self._directory_descriptor)
        except OSError:
            pass

    def publish_resume(
        self,
        payload: Mapping[str, Any],
        *,
        expected: BoundAdmissionEnvelope,
    ) -> DestinationIdentity:
        """Atomically replace exactly the loaded destination identity.

        Linux ``RENAME_EXCHANGE`` turns the replacement into a real CAS: the
        displaced path is inspected after the atomic swap.  If a noncooperating
        writer won the race, the swap is reversed before an error is reported.
        """
        self._require_active()
        self._assert_transaction_current()
        self._assert_loaded_current(expected)
        staged = self._stage(payload)
        exchanged = False
        committed = False
        try:
            self._assert_transaction_current()
            self._assert_loaded_current(expected)
            _rename_exchange(
                self._directory_descriptor, staged.name, self._destination_name
            )
            exchanged = True
            try:
                self._assert_named_file(
                    self._destination_name,
                    staged.identity,
                    staged.content_sha256,
                )
                self._assert_named_file(
                    staged.name, expected.identity, expected.content_sha256
                )
                self._assert_transaction_current()
                result = DestinationIdentity.from_stat(
                    os.stat(
                        self._destination_name,
                        dir_fd=self._directory_descriptor,
                        follow_symlinks=False,
                    )
                )
                os.fsync(self._directory_descriptor)
            except BaseException:
                self._rollback_exchange(staged, expected)
                exchanged = False
                raise
            try:
                removed = self._unlink_if_identity(
                    staged.name,
                    (expected.identity.device, expected.identity.inode),
                )
                if not removed:
                    raise AdmissionPublicationError(
                        "displaced admission destination changed before cleanup"
                    )
            except BaseException:
                self._rollback_exchange(staged, expected)
                exchanged = False
                raise
            staged.name = ""
            committed = True
            if self._loaded_descriptor >= 0:
                try:
                    os.close(self._loaded_descriptor)
                except OSError:
                    pass
            self._loaded_descriptor = -1
            self._loaded = None
            return result
        finally:
            try:
                os.close(staged.descriptor)
            except OSError:
                pass
            if staged.name:
                if exchanged and not committed:
                    # A failed rollback leaves ambiguous authority.  Never
                    # unlink either name by path in that state.
                    pass
                else:
                    self._unlink_if_identity(
                        staged.name,
                        (staged.identity.device, staged.identity.inode),
                    )

    def close(self) -> None:
        owner = self._pid == os.getpid()
        self._active = False
        if self._loaded_descriptor >= 0:
            try:
                os.close(self._loaded_descriptor)
            except OSError:
                pass
            self._loaded_descriptor = -1
            self._loaded = None
        if self._lock_descriptor >= 0:
            try:
                if owner:
                    import fcntl

                    fcntl.flock(self._lock_descriptor, fcntl.LOCK_UN)
            finally:
                os.close(self._lock_descriptor)
                self._lock_descriptor = -1
        if self._directory_descriptor >= 0:
            os.close(self._directory_descriptor)
            self._directory_descriptor = -1

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()


@contextmanager
def admission_destination_transaction(
    path: str | bytes | os.PathLike[str],
    *,
    blocking: bool = True,
) -> Iterator[AdmissionDestinationLease]:
    """Hold one stable destination transaction across load/verify/publication."""
    lease = AdmissionDestinationLease(path, blocking=blocking)
    with lease:
        yield lease
