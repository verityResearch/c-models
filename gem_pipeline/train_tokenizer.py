"""Train the byte-level BPE tokenizer on the verified C+English corpus.

Corpus text matches what the trainer encodes (ReasoningModelTrainer.load_jsonl_data):
  f"{instruction}\n{response}". Run BEFORE model training.
"""
import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from itertools import chain
from typing import BinaryIO, Iterable, List, TextIO, TypeAlias

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import ReasoningTokenizer
from reasoning_envelope import (
    CANONICAL_REASONING_FORMAT,
    LEGACY_REASONING_FORMAT,
    normalize_reasoning_format,
    validate_reasoning_response_for_format,
)

_SCRIPTS_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "scripts",
)
if _SCRIPTS_DIR not in sys.path:
    sys.path.append(_SCRIPTS_DIR)
from strict_c_holdout_guard import (  # noqa: E402
    StrictCHoldoutCatalog,
    assert_strict_c_holdout_disjoint,
    load_canonical_strict_c_holdout_catalog,
)

DEFAULT_SOURCES = [
    "strict_c_pipeline/data/verified/dataset.jsonl",
    "english_meaning_pipeline/data/verified/dataset.jsonl",
]
DEFAULT_OUT = "gem_pipeline/artifacts/tokenizer.think-v1.json"

JsonlSource: TypeAlias = str | os.PathLike[str] | TextIO
_MAX_JSON_INTEGER_DIGITS = 4096
_MAX_CANONICAL_SOURCE_BYTES = 1024 * 1024 * 1024
_MAX_CANONICAL_LINE_BYTES = 16 * 1024 * 1024
_MAX_CANONICAL_SOURCES = 32
_SOURCE_SPOOL_MEMORY_BYTES = 8 * 1024 * 1024
MAX_CANONICAL_SOURCE_BYTES = _MAX_CANONICAL_SOURCE_BYTES
MAX_CANONICAL_MANIFEST_BYTES = 1024 * 1024
CANONICAL_TOKENIZER_DERIVATION = "canonical-think-v1-byte-bpe-v1"
_EXPECTED_SPECIAL_IDS = {
    "<pad>": 0,
    "<bos>": 1,
    "<eos>": 2,
    "<thought>": 3,
    "</thought>": 4,
    "<think>": 5,
    "</think>": 6,
}


def _unique_json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value):
    raise ValueError(f"non-finite JSON constant {value}")


def _bounded_json_int(value: str) -> int:
    digits = value.lstrip("-")
    if len(digits) > _MAX_JSON_INTEGER_DIGITS:
        raise ValueError(
            "JSON integer exceeds the bounded parser digit limit "
            f"({_MAX_JSON_INTEGER_DIGITS})")
    return int(value)


def _finite_json_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"non-finite JSON number {value!r}")
    return parsed


def _load_strict_json(text: str, *, source: str):
    try:
        return json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
            parse_int=_bounded_json_int,
            parse_float=_finite_json_float,
        )
    except (json.JSONDecodeError, ValueError, RecursionError) as exc:
        raise ValueError(f"{source}: malformed JSON: {exc}") from exc


def _validate_training_row(
    item,
    *,
    source: str,
    reasoning_format: str,
    holdout_catalog: StrictCHoldoutCatalog,
) -> str:
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("instruction"), str)
        or not isinstance(item.get("response"), str)
    ):
        raise ValueError(f"{source}: expected string instruction/response")
    if not item["instruction"]:
        raise ValueError(f"{source}: instruction must be nonempty")
    if "reasoning_format" in item:
        declared = item["reasoning_format"]
        if not isinstance(declared, str) or declared != reasoning_format:
            raise ValueError(
                f"{source}: row reasoning_format={declared!r} conflicts with "
                f"expected reasoning_format={reasoning_format!r}")
    for field in ("instruction", "response"):
        try:
            item[field].encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(
                f"{source}: {field} contains invalid Unicode: {exc}") from exc
    assert_strict_c_holdout_disjoint(
        [{
            "instruction": item["instruction"],
            "response": item["response"],
        }],
        source=source,
        catalog=holdout_catalog,
    )
    try:
        validate_reasoning_response_for_format(
            item["response"], reasoning_format)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source}: {exc}") from exc
    return f"{item['instruction']}\n{item['response']}"


def iter_canonical_tokenizer_training_rows(
    handle: BinaryIO,
    *,
    source_label: str,
) -> Iterable[str]:
    """Yield the exact canonical text projection used to train a tokenizer."""
    holdout_catalog = load_canonical_strict_c_holdout_catalog()
    byte_count = 0
    row_count = 0
    line_number = 0
    while True:
        raw_line = handle.readline(_MAX_CANONICAL_LINE_BYTES + 1)
        if not raw_line:
            break
        line_number += 1
        byte_count += len(raw_line)
        if byte_count > _MAX_CANONICAL_SOURCE_BYTES:
            raise ValueError(
                f"{source_label}: source exceeds "
                f"{_MAX_CANONICAL_SOURCE_BYTES} bytes")
        if len(raw_line) > _MAX_CANONICAL_LINE_BYTES:
            raise ValueError(
                f"{source_label}:{line_number}: JSONL line exceeds "
                f"{_MAX_CANONICAL_LINE_BYTES} bytes")
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{source_label}:{line_number}: invalid UTF-8: {exc}") from exc
        if not line.strip():
            continue
        item = _load_strict_json(
            line, source=f"{source_label}:{line_number}")
        row_count += 1
        yield _validate_training_row(
            item,
            source=f"{source_label}:{line_number}",
            reasoning_format=CANONICAL_REASONING_FORMAT,
            holdout_catalog=holdout_catalog,
        )
    if row_count == 0:
        raise ValueError(f"{source_label}: no canonical training rows")


def validate_training_jsonl_reasoning_format(
    lines: Iterable[str],
    reasoning_format: object,
    *,
    source_label: str,
) -> int:
    """Strictly validate every nonblank training row's declared envelope."""
    normalized = normalize_reasoning_format(reasoning_format)
    holdout_catalog = load_canonical_strict_c_holdout_catalog()
    row_count = 0
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise ValueError(
                f"{source_label}:{line_number}: expected a text JSONL line")
        if len(line.encode("utf-8")) > _MAX_CANONICAL_LINE_BYTES:
            raise ValueError(
                f"{source_label}:{line_number}: JSONL line exceeds "
                f"{_MAX_CANONICAL_LINE_BYTES} bytes")
        if not line.strip():
            continue
        item = _load_strict_json(
            line, source=f"{source_label}:{line_number}")
        _validate_training_row(
            item,
            source=f"{source_label}:{line_number}",
            reasoning_format=normalized,
            holdout_catalog=holdout_catalog,
        )
        row_count += 1
    if row_count == 0:
        raise ValueError(f"{source_label}: no training rows")
    return row_count


def detect_training_jsonl_reasoning_format(
    lines: Iterable[str],
    *,
    source_label: str,
) -> tuple[str, int]:
    """Detect one homogeneous leading-envelope format and validate all rows."""
    holdout_catalog = load_canonical_strict_c_holdout_catalog()
    detected = None
    row_count = 0
    for line_number, line in enumerate(lines, start=1):
        if not isinstance(line, str):
            raise ValueError(
                f"{source_label}:{line_number}: expected a text JSONL line")
        if len(line.encode("utf-8")) > _MAX_CANONICAL_LINE_BYTES:
            raise ValueError(
                f"{source_label}:{line_number}: JSONL line exceeds "
                f"{_MAX_CANONICAL_LINE_BYTES} bytes")
        if not line.strip():
            continue
        item = _load_strict_json(
            line, source=f"{source_label}:{line_number}")
        response = item.get("response") if isinstance(item, dict) else None
        if isinstance(response, str) and response.startswith("<think>"):
            row_format = CANONICAL_REASONING_FORMAT
        elif isinstance(response, str) and response.startswith("<thought>"):
            row_format = LEGACY_REASONING_FORMAT
        else:
            raise ValueError(
                f"{source_label}:{line_number}: response must begin with a "
                "supported reasoning envelope")
        if detected is not None and row_format != detected:
            raise ValueError(
                f"{source_label}:{line_number}: mixed reasoning formats "
                f"{detected!r} and {row_format!r}")
        detected = row_format
        _validate_training_row(
            item,
            source=f"{source_label}:{line_number}",
            reasoning_format=row_format,
            holdout_catalog=holdout_catalog,
        )
        row_count += 1
    if detected is None:
        raise ValueError(f"{source_label}: no training rows")
    return detected, row_count


def _build_corpus_lines(lines: Iterable[str]) -> Iterable[str]:
    holdout_catalog = load_canonical_strict_c_holdout_catalog()
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        # codex MED: a non-dict row (JSON list/scalar) would TypeError on
        # item['instruction']; non-string fields must not reach BpeTrainer.
        if (not isinstance(item, dict)
                or not isinstance(item.get("instruction"), str)
                or not isinstance(item.get("response"), str)):
            continue
        if "reasoning_format" in item:
            declared = item["reasoning_format"]
            try:
                if not isinstance(declared, str):
                    raise ValueError("explicit format must be text")
                validate_reasoning_response_for_format(item["response"], declared)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"tokenizer corpus: reasoning_format {declared!r}: {exc}") from exc
        assert_strict_c_holdout_disjoint(
            [{
                "instruction": item["instruction"],
                "response": item["response"],
            }],
            source="tokenizer corpus",
            catalog=holdout_catalog,
        )
        yield f"{item['instruction']}\n{item['response']}"


def build_corpus(sources: Iterable[JsonlSource]) -> Iterable[str]:
    for source in sources:
        if isinstance(source, (str, bytes, os.PathLike)):
            if not os.path.exists(source):
                continue
            with open(source, "r", encoding="utf-8") as handle:
                yield from _build_corpus_lines(handle)
            continue
        source.seek(0)
        yield from _build_corpus_lines(source)


# P2-F5 (codex audit): the toy corpus is a unit-test fixture only. Previously
# train_to_file silently substituted it whenever build_corpus yielded nothing,
# masking upstream conversion failure (missing/invalid dataset.jsonl) by writing
# a tokenizer trained on 2 strings. It now fails closed unless explicitly opted in.
_TOY_CORPUS = ["int main(void){return 0;}", "<think>reason</think>answer"]


def _classify_sources(
    sources: Iterable[JsonlSource],
) -> "tuple[list, list, list]":
    """Split sources into (valid, missing, invalid) by usable-line content.

    valid   = path exists and yielded at least one instruction/response pair
    missing = path does not exist
    invalid = path exists but produced no usable lines (all blank/bad-JSON)
    """
    valid, missing, invalid = [], [], []
    for source in sources:
        if (isinstance(source, (str, bytes, os.PathLike))
                and not os.path.exists(source)):
            missing.append(source)
            continue
        if any(True for _ in build_corpus([source])):
            valid.append(source)
        else:
            invalid.append(source)
    return valid, missing, invalid


def train_to_file(
    sources: List[JsonlSource],
    out_path: str,
    vocab_size: int = 4096,
    allow_toy_fallback: bool = False,
) -> int:
    corpus_iter = iter(build_corpus(sources))
    try:
        first = next(corpus_iter)
    except StopIteration:
        # P2-F5: fail closed on an empty corpus rather than silently training on
        # the toy fixture, which would mask an upstream conversion failure.
        if not allow_toy_fallback:
            valid, missing, invalid = _classify_sources(sources)
            raise ValueError(
                "train_to_file: built corpus is EMPTY; refusing to write a tokenizer "
                "(pass allow_toy_fallback=True only for unit tests). "
                f"sources: {len(valid)} valid, {len(missing)} missing, {len(invalid)} invalid. "
                f"missing={missing} invalid={invalid}"
            )
        corpus = iter(_TOY_CORPUS)
    else:
        corpus = chain([first], corpus_iter)
    tok = ReasoningTokenizer.train(corpus, vocab_size=vocab_size)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    tok.save(out_path)
    return tok.vocab_size


def _source_identity(path: str) -> tuple[int, ...]:
    """Return a no-follow identity for one regular corpus source."""
    try:
        info = os.lstat(path)
    except OSError as exc:
        raise ValueError(f"tokenizer source is unavailable: {path}: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(
            f"tokenizer source must be a regular non-symlink file: {path}")
    return (
        int(info.st_dev), int(info.st_ino), int(info.st_mode), int(info.st_size),
        int(info.st_mtime_ns), int(info.st_ctime_ns),
    )


def _capture_canonical_source(path: str) -> dict:
    """Capture exact source bytes and validate canonical training rows."""
    spool = tempfile.SpooledTemporaryFile(
        max_size=_SOURCE_SPOOL_MEMORY_BYTES, mode="w+b")
    try:
        holdout_catalog = load_canonical_strict_c_holdout_catalog()
        identity = _source_identity(path)
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
        flags |= getattr(os, "O_NONBLOCK", 0)
        flags |= getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(path, flags)
        except OSError as exc:
            raise ValueError(
                f"could not open tokenizer source {path}: {exc}") from exc
        try:
            opened = os.fstat(fd)
            if not stat.S_ISREG(opened.st_mode) or (
                int(opened.st_dev), int(opened.st_ino)
            ) != identity[:2]:
                raise ValueError(
                    f"tokenizer source changed before capture: {path}")
            digest = hashlib.sha256()
            byte_count = 0
            row_count = 0
            with os.fdopen(os.dup(fd), "rb") as handle:
                line_number = 0
                while True:
                    raw_line = handle.readline(_MAX_CANONICAL_LINE_BYTES + 1)
                    if not raw_line:
                        break
                    line_number += 1
                    byte_count += len(raw_line)
                    if byte_count > _MAX_CANONICAL_SOURCE_BYTES:
                        raise ValueError(
                            f"tokenizer source exceeds "
                            f"{_MAX_CANONICAL_SOURCE_BYTES} bytes: {path}")
                    if len(raw_line) > _MAX_CANONICAL_LINE_BYTES:
                        raise ValueError(
                            f"{path}:{line_number}: JSONL line exceeds "
                            f"{_MAX_CANONICAL_LINE_BYTES} bytes")
                    digest.update(raw_line)
                    try:
                        line = raw_line.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise ValueError(
                            f"tokenizer source is not UTF-8: {path}: "
                            f"{exc}") from exc
                    if not line.strip():
                        continue
                    item = _load_strict_json(
                        line, source=f"{path}:{line_number}")
                    row = _validate_training_row(
                        item,
                        source=f"{path}:{line_number}",
                        reasoning_format=CANONICAL_REASONING_FORMAT,
                        holdout_catalog=holdout_catalog,
                    ).encode("utf-8")
                    spool.write(len(row).to_bytes(8, "big"))
                    spool.write(row)
                    row_count += 1
            after = os.fstat(fd)
            if (
                int(after.st_dev), int(after.st_ino), int(after.st_mode),
                int(after.st_size), int(after.st_mtime_ns), int(after.st_ctime_ns),
            ) != identity:
                raise ValueError(
                    f"tokenizer source changed during capture: {path}")
        finally:
            os.close(fd)
        if _source_identity(path) != identity:
            raise ValueError(
                f"tokenizer source path changed during capture: {path}")
        if not row_count:
            raise ValueError(
                f"tokenizer source has no canonical training rows: {path}")
        spool.seek(0)
        return {
            "path": path,
            "identity": identity,
            "sha256": digest.hexdigest(),
            "row_count": row_count,
            "row_spool": spool,
        }
    except BaseException:
        spool.close()
        raise


def _iter_captured_rows(source: dict) -> Iterable[str]:
    spool = source["row_spool"]
    spool.seek(0)
    while True:
        length_bytes = spool.read(8)
        if not length_bytes:
            return
        if len(length_bytes) != 8:
            raise ValueError("captured tokenizer row spool is truncated")
        length = int.from_bytes(length_bytes, "big")
        payload = spool.read(length)
        if len(payload) != length:
            raise ValueError("captured tokenizer row spool is truncated")
        yield payload.decode("utf-8")


def _assert_captured_source_unchanged(source: dict) -> None:
    if _source_identity(source["path"]) != source["identity"]:
        raise ValueError(
            f"tokenizer source changed after capture: {source['path']}")


def _sha256_path(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def validate_canonical_tokenizer_manifest(
    manifest_bytes: bytes,
    *,
    tokenizer: ReasoningTokenizer,
    tokenizer_sha256: str,
    required_source_sha256: str | None = None,
    source_label: str = "tokenizer manifest",
) -> dict:
    """Validate canonical tokenizer provenance for training and later corpora.

    Schema 1 records only the corpora that trained the tokenizer. Schema 2
    preserves that list and separately records corpora consumed with the exact
    unchanged token IDs under ``compatible_sources``.
    """
    if not isinstance(manifest_bytes, bytes):
        raise TypeError("manifest_bytes must be bytes")
    if len(manifest_bytes) > MAX_CANONICAL_MANIFEST_BYTES:
        raise ValueError(
            f"{source_label}: manifest exceeds "
            f"{MAX_CANONICAL_MANIFEST_BYTES} bytes")
    try:
        manifest_text = manifest_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{source_label}: invalid UTF-8: {exc}") from exc
    payload = _load_strict_json(manifest_text, source=source_label)
    if not isinstance(payload, dict):
        raise ValueError(f"{source_label}: expected a JSON object")
    schema_version = payload.get("schema_version")
    if isinstance(schema_version, bool) or schema_version not in (1, 2):
        raise ValueError(
            f"{source_label}: unsupported schema_version={schema_version!r}")
    expected_keys = {
        "schema_version", "reasoning_format", "sources", "tokenizer",
    }
    if schema_version == 2:
        expected_keys.add("compatible_sources")
    if set(payload) != expected_keys:
        raise ValueError(
            f"{source_label}: expected exact keys {sorted(expected_keys)}")
    if payload.get("reasoning_format") != CANONICAL_REASONING_FORMAT:
        raise ValueError(
            f"{source_label}: reasoning_format must be "
            f"{CANONICAL_REASONING_FORMAT!r}")
    if not tokenizer.has_native_think_tokens:
        raise ValueError(
            f"{source_label}: think-v1 requires native <think> token IDs")
    tokenizer_record = payload.get("tokenizer")
    if not isinstance(tokenizer_record, dict):
        raise ValueError(f"{source_label}: tokenizer record must be an object")
    expected_tokenizer_keys = {"sha256", "vocab_size", "special_ids"}
    if set(tokenizer_record) != expected_tokenizer_keys:
        raise ValueError(
            f"{source_label}: tokenizer record expected exact keys "
            f"{sorted(expected_tokenizer_keys)}")
    if tokenizer_record.get("sha256") != tokenizer_sha256:
        raise ValueError(
            f"{source_label}: tokenizer SHA-256 does not match held bytes")
    recorded_vocab_size = tokenizer_record.get("vocab_size")
    if (
        isinstance(recorded_vocab_size, bool)
        or not isinstance(recorded_vocab_size, int)
        or recorded_vocab_size != tokenizer.vocab_size
    ):
        raise ValueError(
            f"{source_label}: tokenizer vocab_size does not match held bytes")
    special_ids = tokenizer_record.get("special_ids")
    if (
        not isinstance(special_ids, dict)
        or set(special_ids) != set(_EXPECTED_SPECIAL_IDS)
        or any(
            isinstance(special_ids[token], bool)
            or not isinstance(special_ids[token], int)
            or special_ids[token] != expected
            for token, expected in _EXPECTED_SPECIAL_IDS.items()
        )
    ):
        raise ValueError(
            f"{source_label}: tokenizer special_ids do not match think-v1")
    sources = payload.get("sources")
    compatible_sources = (
        payload.get("compatible_sources") if schema_version == 2 else [])
    if not isinstance(sources, list) or not sources:
        raise ValueError(f"{source_label}: sources must be a nonempty list")
    if not isinstance(compatible_sources, list) or (
            schema_version == 2 and not compatible_sources):
        raise ValueError(
            f"{source_label}: compatible_sources must be a nonempty list")
    if len(sources) + len(compatible_sources) > _MAX_CANONICAL_SOURCES:
        raise ValueError(
            f"{source_label}: total sources exceeds the maximum of "
            f"{_MAX_CANONICAL_SOURCES}")
    source_digests = []
    source_paths = []
    for group_name, records in (
        ("sources", sources), ("compatible_sources", compatible_sources),
    ):
        for index, source in enumerate(records):
            label = f"{source_label}: {group_name}[{index}]"
            if not isinstance(source, dict):
                raise ValueError(f"{label} must be an object")
            expected_source_keys = {"path", "sha256", "row_count"}
            if set(source) != expected_source_keys:
                raise ValueError(
                    f"{label} expected exact keys {sorted(expected_source_keys)}")
            path = source.get("path")
            digest = source.get("sha256")
            row_count = source.get("row_count")
            if not isinstance(path, str) or not path:
                raise ValueError(f"{label}.path must be a nonempty string")
            try:
                path.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError(f"{label}.path contains invalid Unicode") from exc
            if not _is_sha256(digest):
                raise ValueError(f"{label}.sha256 must be a lowercase SHA-256")
            if (isinstance(row_count, bool) or not isinstance(row_count, int)
                    or row_count < 1):
                raise ValueError(f"{label}.row_count must be a positive integer")
            source_paths.append(path)
            source_digests.append(digest)
    if len(set(source_paths)) != len(source_paths):
        raise ValueError(
            f"{source_label}: source and compatible-source paths must be distinct")
    if (
        required_source_sha256 is not None
        and required_source_sha256 not in source_digests
    ):
        raise ValueError(
            f"{source_label}: current training JSONL SHA-256 is absent from "
            "the tokenizer's training or explicitly compatible sources")
    return payload


def read_canonical_tokenizer_manifest(handle, *, source_label: str) -> bytes:
    """Read one bounded manifest from an already-held binary descriptor."""
    payload = handle.read(MAX_CANONICAL_MANIFEST_BYTES + 1)
    if len(payload) > MAX_CANONICAL_MANIFEST_BYTES:
        raise ValueError(
            f"{source_label}: manifest exceeds "
            f"{MAX_CANONICAL_MANIFEST_BYTES} bytes")
    return payload


def count_canonical_manifest_source_rows(
    handle: BinaryIO,
    *,
    source_label: str,
) -> int:
    """Validate one bounded strict-JSONL source and count object rows."""
    byte_count = 0
    row_count = 0
    line_number = 0
    while True:
        raw_line = handle.readline(_MAX_CANONICAL_LINE_BYTES + 1)
        if not raw_line:
            break
        line_number += 1
        byte_count += len(raw_line)
        if byte_count > _MAX_CANONICAL_SOURCE_BYTES:
            raise ValueError(
                f"{source_label}: source exceeds "
                f"{_MAX_CANONICAL_SOURCE_BYTES} bytes")
        if len(raw_line) > _MAX_CANONICAL_LINE_BYTES:
            raise ValueError(
                f"{source_label}:{line_number}: JSONL line exceeds "
                f"{_MAX_CANONICAL_LINE_BYTES} bytes")
        try:
            line = raw_line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(
                f"{source_label}:{line_number}: invalid UTF-8: {exc}") from exc
        if not line.strip():
            continue
        row = _load_strict_json(
            line, source=f"{source_label}:{line_number}")
        if not isinstance(row, dict):
            raise ValueError(
                f"{source_label}:{line_number}: row must be an object")
        row_count += 1
    if row_count == 0:
        raise ValueError(f"{source_label}: no JSONL object rows")
    return row_count


def _file_identity(path: str) -> tuple[int, int]:
    info = os.lstat(path)
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"published tokenizer artifact is not regular: {path}")
    return int(info.st_dev), int(info.st_ino)


def _assert_published_link(
    path: str,
    *,
    owned_identity: tuple[int, int],
    expected_sha256: str,
) -> None:
    if _file_identity(path) != owned_identity:
        raise ValueError(f"published tokenizer artifact was replaced: {path}")
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    flags |= getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        opened = os.fstat(fd)
        if (int(opened.st_dev), int(opened.st_ino)) != owned_identity:
            raise ValueError(
                f"published tokenizer artifact changed while opening: {path}")
        digest = hashlib.sha256()
        while True:
            chunk = os.read(fd, 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
        if digest.hexdigest() != expected_sha256:
            raise ValueError(
                f"published tokenizer artifact digest mismatch: {path}")
    finally:
        os.close(fd)
    if _file_identity(path) != owned_identity:
        raise ValueError(f"published tokenizer artifact was replaced: {path}")


def _fsync_directory(path: str) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    fd = os.open(path, flags)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def train_canonical_bundle(
    sources: List[str],
    out_path: str,
    vocab_size: int = 4096,
) -> int:
    """Train and atomically publish a native think-v1 tokenizer + manifest."""
    if not sources or not all(isinstance(path, str) and path for path in sources):
        raise ValueError("canonical tokenizer training needs named source paths")
    if len(sources) > _MAX_CANONICAL_SOURCES:
        raise ValueError(
            f"canonical tokenizer training accepts at most "
            f"{_MAX_CANONICAL_SOURCES} sources")
    out_path = os.fspath(out_path)
    manifest_path = out_path + ".manifest.json"
    for destination in (out_path, manifest_path):
        if os.path.lexists(destination):
            raise FileExistsError(
                f"refusing to overwrite tokenizer artifact: {destination}")

    captured = []
    try:
        for path in sources:
            captured.append(_capture_canonical_source(path))
    except BaseException:
        for source in captured:
            source["row_spool"].close()
        raise
    identities = [source["identity"][:2] for source in captured]
    if len(set(identities)) != len(identities):
        for source in captured:
            source["row_spool"].close()
        raise ValueError("canonical tokenizer sources must be distinct files")
    corpus = (
        row
        for source in captured
        for row in _iter_captured_rows(source)
    )
    try:
        tokenizer = ReasoningTokenizer.train(corpus, vocab_size=vocab_size)
    finally:
        for source in captured:
            source["row_spool"].close()
    if not tokenizer.has_native_think_tokens:
        raise ValueError(
            "canonical tokenizer training did not produce native think IDs 5/6")
    for source in captured:
        _assert_captured_source_unchanged(source)

    directory = os.path.dirname(out_path) or "."
    os.makedirs(directory, exist_ok=True)
    token_tmp = None
    manifest_tmp = None
    manifest_tmp_fd = -1
    token_identity = None
    manifest_identity = None
    try:
        token_tmp_fd, token_tmp = tempfile.mkstemp(
            prefix=".tokenizer.tmp.", dir=directory)
        os.close(token_tmp_fd)
        manifest_tmp_fd, manifest_tmp = tempfile.mkstemp(
            prefix=".tokenizer-manifest.tmp.", dir=directory)
        tokenizer.save(token_tmp)
        os.chmod(token_tmp, 0o644)
        with open(token_tmp, "rb") as handle:
            os.fsync(handle.fileno())
        tokenizer_sha256 = _sha256_path(token_tmp)
        token_identity = _file_identity(token_tmp)
        manifest = {
            "schema_version": 1,
            "reasoning_format": "think-v1",
            "sources": [
                {
                    "path": source["path"],
                    "sha256": source["sha256"],
                    "row_count": source["row_count"],
                }
                for source in captured
            ],
            "tokenizer": {
                "sha256": tokenizer_sha256,
                "vocab_size": tokenizer.vocab_size,
                "special_ids": {
                    token: tokenizer._tk.token_to_id(token)
                    for token in (
                        "<pad>", "<bos>", "<eos>", "<thought>",
                        "</thought>", "<think>", "</think>",
                    )
                },
            },
        }
        with os.fdopen(manifest_tmp_fd, "w", encoding="utf-8") as handle:
            manifest_tmp_fd = -1
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.chmod(manifest_tmp, 0o644)
        manifest_sha256 = _sha256_path(manifest_tmp)
        manifest_identity = _file_identity(manifest_tmp)
        for source in captured:
            _assert_captured_source_unchanged(source)

        os.link(token_tmp, out_path)
        os.link(manifest_tmp, manifest_path)
        os.unlink(token_tmp)
        token_tmp = None
        os.unlink(manifest_tmp)
        manifest_tmp = None
        _fsync_directory(directory)
        _assert_published_link(
            out_path,
            owned_identity=token_identity,
            expected_sha256=tokenizer_sha256,
        )
        _assert_published_link(
            manifest_path,
            owned_identity=manifest_identity,
            expected_sha256=manifest_sha256,
        )
    finally:
        if manifest_tmp_fd >= 0:
            os.close(manifest_tmp_fd)
        for temporary in (token_tmp, manifest_tmp):
            if temporary is None:
                continue
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
        # Once a name is linked into the public directory, never unlink it in a
        # rollback path: ownership-check-then-unlink is itself racy and could
        # delete a peer replacement. Consumers treat the strictly validated
        # manifest as the commit marker, so incomplete or mismatched remnants
        # fail closed and require deliberate operator cleanup before retry.
    return tokenizer.vocab_size


def main() -> None:
    ap = argparse.ArgumentParser(description="Train gem_pipeline BPE tokenizer")
    ap.add_argument("--sources", nargs="*", default=DEFAULT_SOURCES)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--vocab-size", type=int, default=4096)
    args = ap.parse_args()
    n = train_canonical_bundle(args.sources, args.out, args.vocab_size)
    print(f"Trained tokenizer (vocab_size={n}) -> {args.out}")


if __name__ == "__main__":
    main()
