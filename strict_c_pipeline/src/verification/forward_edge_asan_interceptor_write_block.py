"""Bind one immutable exact-span decode to the write-trace selector.

The GNU tool runner already authenticates held object bytes and produces a
gap-free exact-span manifest.  This module adds only runtime load-bias
arithmetic and conservative per-instruction write classification.  It performs
no decoding, ptrace operation, process read, or write-footprint inference.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re

from .forward_edge_disassembly import ExactDecodedInstruction
from .forward_edge_tool_runner import (
    ImmutableObjectDecodeResult,
    ToolRunnerError,
)
from .forward_edge_x86_memory_write_classification import (
    POLICY_SHA256,
    X86MemoryWriteClassification,
    classify_x86_memory_write_requirement,
)


SCHEMA_VERSION = 1
BACKEND = "asan-interceptor-on-demand-write-block-x86_64-v1"
_DOMAIN = b"c-models/asan-interceptor/on-demand-write-block/v1\0"
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1
_TOKEN = object()


class WriteBlockClassificationError(RuntimeError):
    """One exact decoder result cannot support a trace-mode decision."""


def _canonical_bytes(payload: object) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")


@dataclass(frozen=True, slots=True, init=False)
class AsanInterceptorWriteBlock:
    """One exact basic block and its conservative trace-mode decision."""

    object_index: int
    load_bias: int
    virtual_start: int
    virtual_end: int
    runtime_start: int
    runtime_end: int
    decoder_request_sha256: str
    decoder_result_sha256: str
    write_classification_policy_sha256: str
    classifications: tuple[X86MemoryWriteClassification, ...]
    requires_single_step: bool
    schema_version: int
    backend: str
    non_authoritative: bool
    block_sha256: str
    _source_result: ImmutableObjectDecodeResult = field(
        repr=False,
        compare=False,
    )

    def __init__(
        self,
        token: object,
        *,
        source_result: ImmutableObjectDecodeResult,
        load_bias: int,
        classifications: tuple[X86MemoryWriteClassification, ...],
        block_sha256: str,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("ASan write block is builder-minted")
        decoded = source_result.manifest.decoded_spans[0]
        values: dict[str, object] = {
            "object_index": source_result.request.object_index,
            "load_bias": load_bias,
            "virtual_start": decoded.span.start_virtual_address,
            "virtual_end": decoded.span.end_virtual_address,
            "runtime_start": load_bias + decoded.span.start_virtual_address,
            "runtime_end": load_bias + decoded.span.end_virtual_address,
            "decoder_request_sha256": source_result.request_sha256,
            "decoder_result_sha256": source_result.digest(),
            "write_classification_policy_sha256": POLICY_SHA256,
            "classifications": classifications,
            "requires_single_step": any(
                row.requires_single_step for row in classifications
            ),
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "non_authoritative": True,
            "block_sha256": block_sha256,
            "_source_result": source_result,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self._validate()

    def _payload(self) -> dict[str, object]:
        return {
            "backend": self.backend,
            "classifications": [
                row.canonical_payload() for row in self.classifications
            ],
            "decoder_request_sha256": self.decoder_request_sha256,
            "decoder_result_sha256": self.decoder_result_sha256,
            "load_bias": self.load_bias,
            "non_authoritative": self.non_authoritative,
            "object_index": self.object_index,
            "requires_single_step": self.requires_single_step,
            "runtime_end": self.runtime_end,
            "runtime_start": self.runtime_start,
            "schema_version": self.schema_version,
            "virtual_end": self.virtual_end,
            "virtual_start": self.virtual_start,
            "write_classification_policy_sha256":
                self.write_classification_policy_sha256,
        }

    def _validate(self) -> None:
        try:
            self._source_result.canonical_bytes()
        except (AttributeError, ToolRunnerError, TypeError, ValueError) as exc:
            raise WriteBlockClassificationError(
                "ASan write block decoder result is stale"
            ) from exc
        decoded_spans = self._source_result.manifest.decoded_spans
        if (
            type(self.object_index) is not int
            or self.object_index != self._source_result.request.object_index
            or type(self.load_bias) is not int
            or not 0 <= self.load_bias <= _UINT64_MAX
            or type(decoded_spans) is not tuple
            or len(decoded_spans) != 1
            or self._source_result.request.spans != (decoded_spans[0].span,)
            or self.virtual_start != decoded_spans[0].span.start_virtual_address
            or self.virtual_end != decoded_spans[0].span.end_virtual_address
            or self.virtual_start > _UINT64_MAX - self.load_bias
            or self.virtual_end > _UINT64_MAX - self.load_bias
            or self.runtime_start != self.load_bias + self.virtual_start
            or self.runtime_end != self.load_bias + self.virtual_end
            or self.decoder_request_sha256
            != self._source_result.request_sha256
            or self.decoder_result_sha256 != self._source_result.digest()
            or self.write_classification_policy_sha256 != POLICY_SHA256
            or type(self.classifications) is not tuple
            or not self.classifications
            or len(self.classifications) != len(decoded_spans[0].instructions)
            or self.requires_single_step
            is not any(row.requires_single_step for row in self.classifications)
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BACKEND
            or self.non_authoritative is not True
            or type(self.block_sha256) is not str
            or _SHA256_RE.fullmatch(self.block_sha256) is None
            or self.block_sha256
            != hashlib.sha256(_DOMAIN + _canonical_bytes(self._payload())).hexdigest()
        ):
            raise WriteBlockClassificationError(
                "ASan write block classification is stale"
            )
        for instruction, classification in zip(
            decoded_spans[0].instructions,
            self.classifications,
            strict=True,
        ):
            expected_address = self.load_bias + instruction.address
            expected = classify_x86_memory_write_requirement(
                expected_address,
                instruction.raw_bytes,
                instruction.mnemonic,
                instruction.operands,
            )
            if classification != expected:
                raise WriteBlockClassificationError(
                    "ASan write block instruction classification differs"
                )

    def canonical_bytes(self) -> bytes:
        self._validate()
        return _canonical_bytes({
            **self._payload(),
            "block_sha256": self.block_sha256,
        })


def bind_asan_interceptor_write_block(
    source_result: ImmutableObjectDecodeResult,
    *,
    load_bias: int,
) -> AsanInterceptorWriteBlock:
    """Bind one exact decoded basic block to its conservative trace mode."""

    if type(source_result) is not ImmutableObjectDecodeResult:
        raise WriteBlockClassificationError(
            "ASan write block requires an immutable decoder result"
        )
    if type(load_bias) is not int or not 0 <= load_bias <= _UINT64_MAX:
        raise WriteBlockClassificationError(
            "ASan write block load bias is malformed"
        )
    try:
        source_result.canonical_bytes()
        spans = source_result.manifest.decoded_spans
    except (AttributeError, ToolRunnerError, TypeError, ValueError) as exc:
        raise WriteBlockClassificationError(
            "ASan write block decoder result is stale"
        ) from exc
    if (
        type(spans) is not tuple
        or len(spans) != 1
        or source_result.request.spans != (spans[0].span,)
    ):
        raise WriteBlockClassificationError(
            "ASan write block requires one exact decoded span"
        )
    instructions = spans[0].instructions
    if (
        any(type(row) is not ExactDecodedInstruction for row in instructions)
        or any(row.terminator != "none" for row in instructions[:-1])
        or instructions[-1].terminator == "none"
    ):
        raise WriteBlockClassificationError(
            "ASan write block is not one complete basic block"
        )
    if spans[0].span.end_virtual_address > _UINT64_MAX - load_bias:
        raise WriteBlockClassificationError(
            "ASan write block runtime span exceeds uint64"
        )
    classifications = tuple(
        classify_x86_memory_write_requirement(
            load_bias + instruction.address,
            instruction.raw_bytes,
            instruction.mnemonic,
            instruction.operands,
        )
        for instruction in instructions
    )
    payload = {
        "backend": BACKEND,
        "classifications": [
            row.canonical_payload() for row in classifications
        ],
        "decoder_request_sha256": source_result.request_sha256,
        "decoder_result_sha256": source_result.digest(),
        "load_bias": load_bias,
        "non_authoritative": True,
        "object_index": source_result.request.object_index,
        "requires_single_step": any(
            row.requires_single_step for row in classifications
        ),
        "runtime_end": load_bias + spans[0].span.end_virtual_address,
        "runtime_start": load_bias + spans[0].span.start_virtual_address,
        "schema_version": SCHEMA_VERSION,
        "virtual_end": spans[0].span.end_virtual_address,
        "virtual_start": spans[0].span.start_virtual_address,
        "write_classification_policy_sha256": POLICY_SHA256,
    }
    block_sha256 = hashlib.sha256(
        _DOMAIN + _canonical_bytes(payload)
    ).hexdigest()
    return AsanInterceptorWriteBlock(
        _TOKEN,
        source_result=source_result,
        load_bias=load_bias,
        classifications=classifications,
        block_sha256=block_sha256,
    )


__all__ = [
    "BACKEND",
    "SCHEMA_VERSION",
    "AsanInterceptorWriteBlock",
    "WriteBlockClassificationError",
    "bind_asan_interceptor_write_block",
]
