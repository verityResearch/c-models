"""Held canonical SFT preparation for ZeRO; conversion/admission remains upstream."""
from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any, Iterator

import torch

from checkpoint_metadata import RegularFileSnapshot, snapshot_regular_file
from continuation_inputs import reject_path_aliases
from main import ReasoningModelTrainer, SFTGOLoss
from reasoning_envelope import CANONICAL_REASONING_FORMAT
from tokenizer import ReasoningTokenizer
from train_scaled import LazySFTBatches, _assert_corpus_gradient, _validate_training_seq_len
from train_tokenizer import (
    read_canonical_tokenizer_manifest, validate_canonical_tokenizer_manifest,
    validate_training_jsonl_reasoning_format,
)
from zero3_training_state import canonical, require_hash


@dataclass
class PreparedSFTWindows:
    """Exclusively owned preparation valid only inside hold_prepared_windows.

    Matching held hashes and tokenizer provenance do not admit samples or
    authenticate their verifier/judge. The caller must establish those separately.
    """
    batches: LazySFTBatches
    tokenizer: ReasoningTokenizer
    corpus_sha256: str
    tokenizer_sha256: str
    preparation_sha256: str
    shuffle_seed: int
    row_count: int
    _sources: tuple[RegularFileSnapshot, ...] = field(repr=False)
    _settings: bytes = field(repr=False)
    _open: bool = field(default=True, repr=False)
    _claimed: bool = field(default=False, repr=False)

    def assert_ready(self) -> None:
        """Check custody and supported configuration without rereading the corpus."""
        if not self._open:
            raise RuntimeError("prepared SFT inputs are closed")
        for source in self._sources:
            source.assert_unchanged()
        if (_batch_settings(self.batches) != self._settings
                or self.batches.trainer.tokenizer is not self.tokenizer
                or len(self.batches._offsets) != self.row_count):
            raise RuntimeError("prepared SFT configuration changed outside its owner")


def _batch_settings(batches: LazySFTBatches) -> bytes:
    return canonical({name: getattr(batches, name) for name in (
        "seq_len", "seq_len_buckets", "batch_size", "alpha_diff", "num_groups",
        "cache_size", "row_token_cache", "doxastele_mask_cache")})


@contextmanager
def hold_prepared_windows(
    jsonl_path: Path, tokenizer_path: Path, manifest_path: Path, *,
    expected_jsonl_sha256: str, expected_tokenizer_sha256: str, expected_manifest_sha256: str,
    max_input_bytes: int, seq_len: int, window_size: int, shuffle_seed: int,
    alpha_diff: float = 0.0, num_groups: int = 4, cache_size: int = 2,
    seq_len_buckets: list[int] | None = None, row_token_cache: bool = False,
    doxastele_mask_cache: bool = False,
) -> Iterator[PreparedSFTWindows]:
    """Prepare exact held JSONL/tokenizer bytes without constructing model weights.

    Requires externally established expected hashes. There is no conversion,
    verifier invocation, tokenizer rebuild or admission claim. Retain independent
    admission/source/lineage receipts through the caller's complete run.
    Current shared JSONL loading materializes rows; this is not a streaming
    100B-token loader or a hard host-memory cap.
    """
    _validate_training_seq_len(seq_len)
    for value in (window_size, max_input_bytes, num_groups):
        if type(value) is not int or value < 1:
            raise ValueError("window size, input bound and group count must be positive integers")
    if type(shuffle_seed) is not int or not 0 <= shuffle_seed < 2**64:
        raise ValueError("shuffle seed must be an unsigned 64-bit integer")
    if type(cache_size) is not int or cache_size < 0:
        raise ValueError("cache size must be a nonnegative integer")
    if type(row_token_cache) is not bool or type(doxastele_mask_cache) is not bool:
        raise ValueError("cache switches must be booleans")
    SFTGOLoss(alpha_diff=alpha_diff, num_groups=num_groups)
    paths = (jsonl_path, tokenizer_path, manifest_path)
    labels = ("training JSONL", "tokenizer", "tokenizer manifest")
    digests = (expected_jsonl_sha256, expected_tokenizer_sha256, expected_manifest_sha256)
    for digest in digests:
        require_hash(digest)
    reject_path_aliases(list(zip(labels, paths)))
    with ExitStack() as stack:
        sources = tuple(stack.enter_context(snapshot_regular_file(path, label=label,
            max_bytes=max_input_bytes, require_single_link=True)) for path, label in zip(paths, labels))
        for source, expected in zip(sources, digests):
            if source.sha256 != expected:
                raise ValueError(f"{source.label} differs from the expected input hash")
        corpus, tokenizer_source, manifest_source = sources
        with tokenizer_source.open_binary() as handle:
            tokenizer = ReasoningTokenizer.from_bytes(handle.read(), source=str(tokenizer_path))
        with manifest_source.open_binary() as handle:
            validate_canonical_tokenizer_manifest(
                read_canonical_tokenizer_manifest(handle, source_label=str(manifest_path)),
                tokenizer=tokenizer, tokenizer_sha256=tokenizer_source.sha256,
                required_source_sha256=corpus.sha256, source_label=str(manifest_path))
        with corpus.open_text() as handle:
            count = validate_training_jsonl_reasoning_format(
                handle, CANONICAL_REASONING_FORMAT, source_label=str(jsonl_path))
        with corpus.open_text() as handle:
            rows = ReasoningModelTrainer._load_jsonl_sft_rows(handle, source_label=str(jsonl_path))
        if len(rows) != count:
            raise ValueError("canonical input and prepared row counts differ")
        # Use the existing exact-type batch/cache path with a parameterless CPU
        # module. Never give this preparer the partitioned model or an optimizer.
        with torch.device("cpu"):
            trainer = ReasoningModelTrainer(torch.nn.Identity(), tokenizer=tokenizer, device=torch.device("cpu"))
            batches = LazySFTBatches(trainer, rows, seq_len, window_size, alpha_diff, num_groups,
                cache_size=cache_size, seq_len_buckets=seq_len_buckets,
                row_token_cache=row_token_cache, doxastele_mask_cache=doxastele_mask_cache)
        stack.callback(batches.close)
        del rows
        batches.preflight_truncation(allow_truncation=False, context="ZeRO SFT preparation")
        if alpha_diff > 0:
            _assert_corpus_gradient(batches.difficulty_scalars, window_size, num_groups=num_groups)
        settings = _batch_settings(batches)
        descriptor = {"format": "c-models-prepared-sft-windows-v1",
            "corpus_sha256": corpus.sha256, "tokenizer_sha256": tokenizer_source.sha256,
            "tokenizer_manifest_sha256": manifest_source.sha256, "settings": settings.decode(),
            "rows": count, "windows": len(batches), "shuffle_seed": shuffle_seed,
            "shuffle_policy": "rows-then-windows-each-epoch",
            "reasoning_format": CANONICAL_REASONING_FORMAT}
        prepared = PreparedSFTWindows(batches, tokenizer, corpus.sha256, tokenizer_source.sha256,
            hashlib.sha256(canonical(descriptor)).hexdigest(), shuffle_seed, count, sources, settings)
        try:
            prepared.assert_ready()
            yield prepared
            prepared.assert_ready()
        finally:
            prepared._open = False
