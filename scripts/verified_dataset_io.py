"""Shared verified-dataset IO — the single read/write path for the verified-sample corpus (axis-C I-8).

ONE place that knows the on-disk shapes, so the schema contract can't drift across tools (codex F1/F2):
  - legacy bare JSON array               -> schema_version 0/1 (iter-1/iter-2 corpora)
  - {"schema_version": N, "samples": [...]} -> iter-3 axis-C versioned wrapper

All readers (the strict-C converter, merge, the generators) and writers go through here. Lead owns the
READ side (`load_verified_dataset`); agent's writers migrate to `write_verified_dataset`. This module is the
SSOT that retires the per-tool duplicates (`admit_output_candidates.load_dataset`, the converter's local
fallback, merge's `write_dataset_atomic`).

Canonical contract notes:
  - A `schema_version` NEWER than EXPECTED is LOUD-REJECTed (never silently mis-read a future schema).
  - A `bool` schema_version is malformed and rejected. `bool` is an `int` subclass, so a bare `isinstance(
    v, int)` would accept `True` as version 1; this SSOT rejects it. (Intentionally stricter than the
    pre-centralization `admit_output_candidates.load_dataset`, which accepted it; adopting this module
    tightens that edge.)
"""
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import threading
import unicodedata
from contextlib import contextmanager
from typing import Any, BinaryIO, Dict, Iterable, Iterator, List, TextIO

try:
    from .strict_c_holdout_guard import assert_strict_c_holdout_disjoint
except ImportError:  # Direct script imports place scripts/ on sys.path.
    from strict_c_holdout_guard import assert_strict_c_holdout_disjoint

# Optional streaming backend (F-R3-1). ijson lets us stream array items instead of building the
# whole file string + full parse tree at once, which OOMs at ~10M rows. Guarded so its absence
# never breaks the in-RAM path; declared in strict_c_pipeline/requirements.txt.
try:
    import ijson
except Exception:  # pragma: no cover - exercised only when ijson isn't installed
    ijson = None

EXPECTED_SCHEMA_VERSION = 2  # iter-3 axis-C. Bump when the sample schema changes; older readers LOUD-REJECT.

# Files larger than this stream via ijson (see _stream_verified_dataset); at or below it the
# in-RAM json.load path is byte-identical to before. 256 MiB is well above every corpus the
# pipeline emits today, so present-day files keep the exact fast path. Overridable (tests).
STREAM_THRESHOLD_BYTES = 256 * 1024 * 1024
_TRANSACTION_STATE = threading.local()


def resolve_c_audit_dataset(
    repo_root: str | os.PathLike[str],
    *,
    override: str | os.PathLike[str] | None = None,
) -> str:
    """Resolve the live strict-C corpus used by repository audit tools.

    ``high_fidelity_c_gold.json`` was retired, while several older audits
    still named it directly.  An explicit override is authoritative and must
    exist; otherwise prefer the legacy file when present and fall back to the
    current ``dataset.json`` corpus.  Missing inputs fail loudly so an audit
    cannot silently emit a C-empty result.
    """
    root = os.path.abspath(os.fspath(repo_root))
    verified_dir = os.path.join(
        root, "strict_c_pipeline", "data", "verified"
    )
    if override is not None:
        selected = os.path.abspath(os.fspath(override))
        if not os.path.isfile(selected):
            raise FileNotFoundError(
                f"explicit C audit dataset does not exist: {selected}"
            )
        return selected

    candidates = (
        os.path.join(verified_dir, "high_fidelity_c_gold.json"),
        os.path.join(verified_dir, "dataset.json"),
    )
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(
        "no strict-C audit dataset found; tried " + ", ".join(candidates)
    )


def verified_dataset_path_key(path: str | bytes | os.PathLike) -> str:
    """Canonical comparison key for conservative path-alias rejection."""
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise TypeError(
            "verified dataset path must be str/bytes/PathLike, got "
            f"{type(path).__name__}"
        )
    absolute = os.path.abspath(os.fsdecode(path))
    parent = os.path.realpath(os.path.dirname(absolute) or ".")
    basename = os.path.basename(absolute)
    if basename in {"", ".", ".."}:
        raise ValueError("verified dataset destination must name a file")
    canonical = os.path.join(parent, basename)
    # macOS's supported scripts lane commonly uses a case-insensitive,
    # Unicode-normalizing filesystem. Equivalent destination spellings must
    # still converge on one lock. On case-sensitive POSIX this only
    # over-serializes names that differ by case/normalization; it cannot merge
    # their dataset contents because each writer still publishes its own path.
    return unicodedata.normalize("NFC", canonical).casefold()


def verified_dataset_paths_alias(
    left: str | bytes | os.PathLike,
    right: str | bytes | os.PathLike,
) -> bool:
    """Return whether two spellings can name the same existing or future file.

    ``verified_dataset_path_key`` catches lexical, case, and Unicode aliases for
    destinations that may not exist yet.  Final-component symlinks and hard
    links need extra checks because append-mode audit logs follow those links.
    """
    left_key = verified_dataset_path_key(left)
    right_key = verified_dataset_path_key(right)
    if left_key == right_key:
        return True

    left_real = os.path.realpath(os.path.abspath(os.fsdecode(left)))
    right_real = os.path.realpath(os.path.abspath(os.fsdecode(right)))
    if (
        unicodedata.normalize("NFC", left_real).casefold()
        == unicodedata.normalize("NFC", right_real).casefold()
    ):
        return True

    try:
        return os.path.samefile(left, right)
    except (FileNotFoundError, NotADirectoryError, OSError):
        return False


def open_disjoint_append_log(
    path: str | bytes | os.PathLike,
    *,
    protected_paths: Iterable[str | bytes | os.PathLike] = (),
) -> TextIO:
    """Open one append log without following or sharing an input inode.

    Append mode follows symlinks and mutates hard-linked inputs in place.  Audit
    logs sit beside verified datasets and candidate roots, so fail closed unless
    the opened path is a regular, singly-linked file whose inode differs from
    every protected input checked by the caller.
    """
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise TypeError(
            "append log path must be str/bytes/PathLike, got "
            f"{type(path).__name__}"
        )
    decoded = os.fsdecode(path)
    directory = os.path.realpath(
        os.path.dirname(os.path.abspath(decoded)) or "."
    )
    os.makedirs(directory, exist_ok=True)
    destination = os.path.join(directory, os.path.basename(decoded))
    # O_NONBLOCK is inert for regular files but prevents a FIFO/device spelling
    # from hanging before fstat can reject its type.
    flags = os.O_WRONLY | os.O_APPEND | getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0)
    created = False
    try:
        try:
            fd = os.open(destination, flags | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
        except FileExistsError:
            fd = os.open(destination, flags)
    except OSError as exc:
        raise ValueError(
            f"append log must be a regular non-symlink file: {decoded}: {exc}"
        ) from exc

    opened_identity: tuple[int, int] | None = None
    try:
        opened = os.fstat(fd)
        bound = os.lstat(destination)
        identity = (int(opened.st_dev), int(opened.st_ino))
        opened_identity = identity
        if (
            not stat.S_ISREG(opened.st_mode)
            or opened.st_nlink != 1
            or identity != (int(bound.st_dev), int(bound.st_ino))
        ):
            raise ValueError(
                f"append log must be a singly-linked regular file: {decoded}"
            )
        for protected in protected_paths:
            try:
                protected_stat = os.stat(protected)
            except (FileNotFoundError, NotADirectoryError):
                continue
            except OSError as exc:
                raise ValueError(
                    f"could not inspect protected input {protected}: {exc}"
                ) from exc
            if identity == (
                int(protected_stat.st_dev),
                int(protected_stat.st_ino),
            ):
                raise ValueError(
                    f"append log aliases protected input {protected}"
                )
        return os.fdopen(fd, "a", encoding="utf-8")
    except BaseException:
        os.close(fd)
        if created and opened_identity is not None:
            try:
                current = os.lstat(destination)
                if opened_identity == (
                    int(current.st_dev),
                    int(current.st_ino),
                ):
                    os.unlink(destination)
            except OSError:
                pass
        raise


def _verified_dataset_lock_path(path: str | bytes | os.PathLike) -> str:
    """Return one stable adjacent lock path for equivalent destination paths."""
    absolute = os.path.abspath(os.fsdecode(path))
    parent = os.path.realpath(os.path.dirname(absolute) or ".")
    lock_key = verified_dataset_path_key(path)
    digest = hashlib.sha256(os.fsencode(lock_key)).hexdigest()
    return os.path.join(parent, f".verified-dataset-{digest}.lock.tmp")


@contextmanager
def verified_dataset_transaction_lock(
    path: str | bytes | os.PathLike,
    *,
    blocking: bool = True,
):
    """Serialize one verified-dataset read/modify/write transaction.

    Atomic replacement protects a single write from truncation, but it cannot
    prevent two admission processes from reading the same old corpus and then
    replacing each other's distinct promotions. Writers hold this stable
    adjacent lock from their initial load through their final publication.
    """
    if not isinstance(blocking, bool):
        raise TypeError(
            "verified_dataset_transaction_lock: blocking must be bool, got "
            f"{type(blocking).__name__}"
        )
    # Same-thread nesting is required because the public writer also acquires
    # this lock.  Admission callers hold it across read/modify/write; their
    # final writer call must reuse that exact lease rather than deadlock on a
    # second open-file description.
    key = verified_dataset_path_key(path)
    leases = getattr(_TRANSACTION_STATE, "leases", None)
    if leases is None:
        leases = {}
        _TRANSACTION_STATE.leases = leases
    existing = leases.get(key)
    if existing is not None:
        lease, depth = existing
        if getattr(lease, "_pid", None) == os.getpid():
            lease._require_active()
            lease._assert_transaction_current()
            leases[key] = (lease, depth + 1)
            try:
                yield lease
            finally:
                current = leases.get(key)
                if current is not None and current[0] is lease:
                    if current[1] <= 1:
                        leases.pop(key, None)
                    else:
                        leases[key] = (lease, current[1] - 1)
            return
        # Forked children inherit descriptors but never authority.  Close the
        # inherited references before attempting a new lock, otherwise the
        # child's own inherited flock can make its acquisition self-deadlock.
        lease.close()
        leases.pop(key, None)

    # One hardened lock implementation and filename namespace must cover both
    # legacy verified datasets and manifest-bound composite envelopes.  A
    # second lock namespace would let either writer overwrite the other.
    from strict_c_admission_envelope import admission_destination_transaction

    with admission_destination_transaction(path, blocking=blocking) as lease:
        leases[key] = (lease, 1)
        try:
            yield lease
        finally:
            current = leases.get(key)
            if current is not None and current[0] is lease:
                leases.pop(key, None)


def _check_schema_version(version: Any, source: str) -> None:
    """Validate a wrapper's schema_version against the loader contract. Shared by the in-RAM
    (`unwrap_verified_payload`) and streaming (`_stream_verified_dataset`) paths so the
    bool/non-int/negative rejection and the NEWER-than-expected LOUD-REJECT can't drift."""
    if isinstance(version, bool) or not isinstance(version, int) or version < 0:
        raise ValueError(f"{source}: schema_version must be a non-negative int; got {version!r}")
    if version > EXPECTED_SCHEMA_VERSION:
        raise ValueError(
            f"{source}: schema_version={version} is NEWER than this loader understands "
            f"(max={EXPECTED_SCHEMA_VERSION}); refusing to silently mis-read a future schema.")


def _strict_json_loads(content: str, source: str) -> Any:
    """Parse standards-compliant finite JSON with unique keys at every depth."""
    def reject_duplicates(pairs: list[tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{source}: duplicate JSON key: {key!r}")
            result[key] = value
        return result

    def reject_nonfinite(token: str) -> Any:
        raise ValueError(f"{source}: non-finite JSON number: {token}")

    def finite_float(token: str) -> float:
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"{source}: non-finite JSON number: {token}")
        return value

    return json.loads(
        content,
        object_pairs_hook=reject_duplicates,
        parse_constant=reject_nonfinite,
        parse_float=finite_float,
    )


def _validated_manifest_samples(data: Any, source: str) -> List[Dict[str, Any]]:
    """Validate a manifest-bearing envelope before exposing any sample."""
    from strict_c_admission_envelope import validate_admission_envelope

    return validate_admission_envelope(data, source=source)["samples"]


def _normalize_stream_json_error(source: str) -> ValueError:
    """Normalize backend-specific malformed/overflow failures to one contract."""
    return ValueError(
        f"{source}: malformed JSON or non-finite JSON number"
    )


def _inspect_stream_json(handle: BinaryIO, source: str) -> tuple[str, bool]:
    """Validate a large JSON document fully before exposing its first row.

    The preflight stays bounded: it retains only one key set per active object.
    A second ijson pass yields rows lazily after the whole document has proved
    syntactically complete, finite, duplicate-free, and shape-compatible.
    """
    if ijson is None:
        raise RuntimeError("ijson is required to inspect a large dataset")
    root_kind: str | None = None
    object_keys: list[set[str]] = []
    pending_top_key: str | None = None
    top_value_events: dict[str, str] = {}
    top_values: dict[str, Any] = {}
    try:
        for prefix, event, value in ijson.parse(handle, use_float=True):
            depth_before = len(object_keys)
            if root_kind is None:
                if prefix != "" or event not in {"start_array", "start_map"}:
                    raise ValueError(
                        f"{source}: expected a JSON array (legacy) or a "
                        "{schema_version, samples} dict"
                    )
                root_kind = "array" if event == "start_array" else "object"

            if (
                pending_top_key is not None
                and depth_before == 1
                and event != "map_key"
            ):
                top_value_events[pending_top_key] = event
                top_values[pending_top_key] = value
                pending_top_key = None

            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError(
                    f"{source}: non-finite JSON number: {value!r}"
                )
            if event == "start_map":
                object_keys.append(set())
            elif event == "map_key":
                if not object_keys:
                    raise ValueError(f"{source}: malformed JSON object")
                if value in object_keys[-1]:
                    raise ValueError(
                        f"{source}: duplicate JSON key: {value!r}"
                    )
                object_keys[-1].add(value)
                if len(object_keys) == 1:
                    pending_top_key = value
            elif event == "end_map":
                if not object_keys:
                    raise ValueError(f"{source}: malformed JSON object")
                object_keys.pop()
    except Exception as exc:
        json_error = getattr(ijson, "JSONError", None)
        if (
            isinstance(exc, OverflowError)
            or (json_error is not None and isinstance(exc, json_error))
        ):
            raise _normalize_stream_json_error(source) from exc
        raise

    if root_kind is None:
        raise ValueError(
            f"{source}: expected a JSON array (legacy) or a "
            "{schema_version, samples} dict"
        )
    if root_kind == "array":
        return root_kind, False

    has_manifest = "admission_manifest" in top_value_events
    if has_manifest:
        return root_kind, True
    if top_value_events.get("samples") != "start_array":
        raise ValueError(
            f"{source}: expected a JSON array (legacy) or a "
            "{schema_version, samples} dict; got malformed object wrapper"
        )
    _check_schema_version(top_values.get("schema_version", 0), source)
    return root_kind, False


def _stream_wrapper_has_admission_manifest(path: str) -> bool:
    """Validate a large wrapper and report whether it is manifest-bound."""
    with open(path, "rb") as handle:
        root_kind, has_manifest = _inspect_stream_json(handle, path)
    return root_kind == "object" and has_manifest


def _load_manifest_envelope_from_handle(
    handle: BinaryIO, source: str
) -> List[Dict[str, Any]]:
    """Strictly parse one open bounded envelope, including duplicate keys."""
    from strict_c_admission_envelope import (
        MAX_ADMISSION_ENVELOPE_BYTES,
        AdmissionEnvelopeError,
        parse_admission_envelope,
    )

    content = handle.read(MAX_ADMISSION_ENVELOPE_BYTES + 1)
    if len(content) > MAX_ADMISSION_ENVELOPE_BYTES:
        raise AdmissionEnvelopeError(
            f"{source}: admission envelope exceeds the publication byte limit"
        )
    return parse_admission_envelope(content, source=source)["samples"]


def _reject_oversized_unstreamed_object(path: str, size: int) -> None:
    """Bound object wrappers before a no-ijson whole-file fallback read."""
    if ijson is not None or _peek_first_nonws(path) != "{":
        return
    from strict_c_admission_envelope import (
        MAX_ADMISSION_ENVELOPE_BYTES,
        AdmissionEnvelopeError,
    )

    if size > MAX_ADMISSION_ENVELOPE_BYTES:
        raise AdmissionEnvelopeError(
            f"{path}: JSON object exceeds the admission-envelope read limit"
        )


def _peek_first_nonws(path: str) -> str:
    """Return the first non-whitespace character of `path` ('' if empty). Cheap peek used to
    pick the ijson prefix: '[' = legacy bare array, '{' = versioned {schema_version, samples}."""
    with open(path, "r") as f:
        while True:
            chunk = f.read(4096)
            if not chunk:
                return ""
            for ch in chunk:
                if not ch.isspace():
                    return ch


class _UniqueJSONObject(dict[str, Any]):
    """ijson map type that preserves duplicate rejection on the yield pass."""

    def __init__(self, source: str):
        super().__init__()
        self._source = source

    def __setitem__(self, key: str, value: Any) -> None:
        if key in self:
            raise ValueError(f"{self._source}: duplicate JSON key: {key!r}")
        super().__setitem__(key, value)


def _iter_ijson_items(
    handle: BinaryIO, prefix: str, source: str
) -> Iterator[Dict[str, Any]]:
    try:
        yield from ijson.items(
            handle,
            prefix,
            map_type=lambda: _UniqueJSONObject(source),
            use_float=True,
        )
    except Exception as exc:
        json_error = getattr(ijson, "JSONError", None)
        if (
            isinstance(exc, OverflowError)
            or (json_error is not None and isinstance(exc, json_error))
        ):
            raise _normalize_stream_json_error(source) from exc
        raise
    finally:
        handle.close()


def _iter_stream_verified_dataset(path: str, source: str) -> Any:
    """Return an ijson iterator for a large verified dataset, or None without ijson."""
    if ijson is None:
        sys.stderr.write(
            f"[verified_dataset_io] WARNING: {source} exceeds the streaming threshold "
            f"({STREAM_THRESHOLD_BYTES} bytes) but the optional 'ijson' package is not installed; "
            f"falling back to in-RAM json.load (may OOM on a very large corpus). "
            f"Run 'pip install ijson' to enable streaming.\n")
        return None
    handle = open(path, "rb")
    try:
        root_kind, has_manifest = _inspect_stream_json(handle, source)
        handle.seek(0)
        if root_kind == "array":
            return _iter_ijson_items(handle, "item", source)
        if has_manifest:
            try:
                return iter(_load_manifest_envelope_from_handle(handle, source))
            finally:
                handle.close()
        return _iter_ijson_items(handle, "samples.item", source)
    except BaseException:
        handle.close()
        raise


def _stream_verified_dataset(path: str, source: str) -> Any:
    """Stream over-threshold files through ijson, returning a list for legacy callers."""
    iterator = _iter_stream_verified_dataset(path, source)
    if iterator is None:
        return None
    return list(iterator)


def unwrap_verified_payload(data: Any, source: str = "<dataset>") -> List[Dict[str, Any]]:
    """Return the sample list from already-parsed JSON, accepting both on-disk shapes.

    Separated from `load_verified_dataset` so callers that already hold parsed JSON (or want to validate an
    in-memory payload) reuse the exact same contract.
    """
    # Per sp T10:10Z 60th-pass Pass E H2 HIGH (Tier 1a): pre-fix used `source` in
    # error messages (lines 38/41/45) without validating string type; non-string
    # source caused format/concat failure when emitting the error itself.
    if not isinstance(source, str):
        raise TypeError(
            f"unwrap_verified_payload: source must be str for error-diagnostic safety, "
            f"got {type(source).__name__} (Pass E H2 Tier 1a; sp 60th)")
    if isinstance(data, list):
        return data  # legacy bare array (schema_version 0/1, pre-axis-C)
    if isinstance(data, dict) and "admission_manifest" in data:
        return _validated_manifest_samples(data, source)
    if isinstance(data, dict) and isinstance(data.get("samples"), list):
        _check_schema_version(data.get("schema_version", 0), source)
        return data["samples"]
    raise ValueError(
        f"{source}: expected a JSON array (legacy) or a {{schema_version, samples}} dict; "
        f"got {type(data).__name__}")


def load_verified_dataset(
    path: str | bytes | os.PathLike,
    *,
    missing_ok: bool = False,
    empty_ok: bool = False,
) -> List[Dict[str, Any]]:
    """Read `path` and return its list of sample dicts (legacy array or v2 wrapper).

    Fresh-start semantics for the corpus-WRITER callers (strict_c/english mains + admission), which treat a
    missing or empty corpus file as "start fresh" rather than an error (codex F3 — these must not regress
    when migrated onto this SSOT):
      - ``missing_ok=True`` -> a nonexistent path returns ``[]`` (no FileNotFoundError).
      - ``empty_ok=True``   -> an empty / whitespace-only file returns ``[]`` (no JSONDecodeError).
    Both default ``False`` so callers that REQUIRE the file (e.g. the converter, which does its own existence
    check) keep the strict raise.
    """
    # Per sp T10:10Z 60th-pass Pass E H1 HIGH (Tier 1a): pre-fix accepted any `path`
    # type; None/non-str slipped through to AttributeError on os.path operations
    # downstream. Validate at entry for actionable diagnostic.
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise TypeError(
            f"load_verified_dataset: path must be str/bytes/PathLike, got "
            f"{type(path).__name__} (Pass E H1 Tier 1a; sp 60th)")
    # Per sp T10:10Z 60th-pass Pass E H3 HIGH (Tier 1a): missing_ok/empty_ok bool
    # params unvalidated; pattern-asymmetric with schema_version's explicit bool-
    # rejection (lines 37+76). Apply consistent isinstance check (bool ⊂ int gotcha;
    # truthy non-bool would silently activate the missing/empty short-circuits).
    if not isinstance(missing_ok, bool):
        raise TypeError(
            f"load_verified_dataset: missing_ok must be bool, got "
            f"{type(missing_ok).__name__} (Pass E H3 Tier 1a; sp 60th)")
    if not isinstance(empty_ok, bool):
        raise TypeError(
            f"load_verified_dataset: empty_ok must be bool, got "
            f"{type(empty_ok).__name__} (Pass E H3 Tier 1a; sp 60th)")
    path = os.fsdecode(path)
    if missing_ok and not os.path.exists(path):
        return []
    # Large-corpus streaming (F-R3-1): above STREAM_THRESHOLD_BYTES, stream items via ijson so a
    # ~10M-row corpus doesn't OOM on json.load's whole-file string + full parse tree. Below the
    # threshold (every corpus the pipeline emits today) the in-RAM path below is unchanged.
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    if size > STREAM_THRESHOLD_BYTES:
        _reject_oversized_unstreamed_object(path, size)
        streamed = _stream_verified_dataset(path, source=path)
        if streamed is not None:
            return streamed
        # ijson unavailable -> _stream_verified_dataset already warned; fall through to json.load.
    with open(path, "r") as f:
        content = f.read()
    if empty_ok and not content.strip():
        return []
    return unwrap_verified_payload(_strict_json_loads(content, path), source=path)


def iter_verified_dataset(
    path: str | bytes | os.PathLike,
    *,
    missing_ok: bool = False,
    empty_ok: bool = False,
) -> Iterator[Dict[str, Any]]:
    """Iterate verified samples, streaming large ijson-readable corpora.

    This is the low-memory API for converters. `load_verified_dataset` remains
    list-returning for legacy callers that need random access or full materialization.
    """
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise TypeError(
            f"iter_verified_dataset: path must be str/bytes/PathLike, got "
            f"{type(path).__name__}")
    if not isinstance(missing_ok, bool):
        raise TypeError(
            f"iter_verified_dataset: missing_ok must be bool, got "
            f"{type(missing_ok).__name__}")
    if not isinstance(empty_ok, bool):
        raise TypeError(
            f"iter_verified_dataset: empty_ok must be bool, got "
            f"{type(empty_ok).__name__}")
    path = os.fsdecode(path)
    if missing_ok and not os.path.exists(path):
        return iter(())
    try:
        size = os.path.getsize(path)
    except OSError:
        size = 0
    if size > STREAM_THRESHOLD_BYTES:
        _reject_oversized_unstreamed_object(path, size)
        streamed = _iter_stream_verified_dataset(path, source=path)
        if streamed is not None:
            return streamed
    with open(path, "r") as f:
        content = f.read()
    if empty_ok and not content.strip():
        return iter(())
    return iter(unwrap_verified_payload(_strict_json_loads(content, path), source=path))


def _existing_path_has_admission_manifest(path: str) -> bool:
    """Return whether an existing destination is a manifest-bound envelope."""
    if not os.path.lexists(path):
        return False
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise ValueError(
            f"cannot safely inspect existing verified dataset {path}: {exc}"
        ) from exc
    if size > STREAM_THRESHOLD_BYTES:
        if ijson is None:
            raise ValueError(
                "refusing to overwrite a large existing dataset without ijson "
                "to inspect its wrapper contract"
            )
        first = _peek_first_nonws(path)
        return first == "{" and _stream_wrapper_has_admission_manifest(path)
    with open(path, "r") as handle:
        content = handle.read()
    if not content.strip():
        return False
    parsed = _strict_json_loads(content, path)
    return isinstance(parsed, dict) and "admission_manifest" in parsed


def write_verified_dataset(
    path: str | bytes | os.PathLike,
    samples: Iterable[Dict[str, Any]],
    *,
    schema_version: int = EXPECTED_SCHEMA_VERSION,
) -> None:
    """Atomically write `samples` in the versioned {schema_version, samples} shape.

    Atomic via a sibling tempfile + `os.replace` so a crash mid-write never leaves a truncated dataset for
    the next stage to consume.
    """
    # Per sp T10:10Z 60th-pass Pass E H1 HIGH (Tier 1a): path entry-validation.
    if not isinstance(path, (str, bytes, os.PathLike)):
        raise TypeError(
            f"write_verified_dataset: path must be str/bytes/PathLike, got "
            f"{type(path).__name__} (Pass E H1 Tier 1a; sp 60th)")
    path = os.fsdecode(path)
    # Per sp T10:10Z 60th-pass Pass E C1 CRITICAL (Tier 1a): samples iterability.
    # Pre-fix `list(samples)` on non-iterable raised generic TypeError downstream;
    # validate at boundary so error message names the contract violation.
    # Use try-iter via iter() to handle generator/list/tuple/set uniformly without
    # consuming the iterator twice.
    try:
        iter(samples)
    except TypeError:
        raise TypeError(
            f"write_verified_dataset: samples must be iterable, got "
            f"{type(samples).__name__} (Pass E C1 CRITICAL Tier 1a; sp 60th)")
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version < 0:
        raise ValueError(f"schema_version must be a non-negative int; got {schema_version!r}")
    sample_list = list(samples)
    payload = {"schema_version": schema_version, "samples": sample_list}
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    with verified_dataset_transaction_lock(path):
        if _existing_path_has_admission_manifest(path):
            raise ValueError(
                "refusing to overwrite a manifest-bound admission envelope with "
                "the legacy verified-dataset writer"
            )
        assert_strict_c_holdout_disjoint(
            sample_list,
            source=f"verified dataset {path}",
        )
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w") as f:
                try:
                    json.dump(payload, f, indent=2, allow_nan=False)
                except ValueError as exc:
                    if "Out of range float values" in str(exc):
                        raise ValueError(
                            f"{path}: non-finite JSON number"
                        ) from exc
                    raise
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


# Alias matching the existing `write_dataset_atomic` naming convention (admit/merge) + agent's stated
# migration expectation, so the writer migration imports the name it already planned for.
write_verified_dataset_atomic = write_verified_dataset
