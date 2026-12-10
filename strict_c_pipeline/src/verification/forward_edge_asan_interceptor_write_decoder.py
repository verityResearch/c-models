"""Preloaded immutable-object decoder for selective ASan write tracing."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import struct
import time
from typing import Callable

from .forward_edge_asan_interceptor_write_block import (
    AsanInterceptorWriteBlock,
    bind_asan_interceptor_write_block,
)
from .forward_edge_asan_interceptor_write_protocol import WriteBlockRequest
from .forward_edge_live_object_policy import LiveObjectPolicy
from .forward_edge_tool_runner import (
    ExactSpan,
    IncompleteExactSpanError,
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodePreamble,
    ImmutableObjectDecodeResult,
    ImmutableObjectDecodeSnapshot,
    ImmutableDockerToolSession,
    RunnerContract,
    ToolRunnerError,
    decode_immutable_object_spans,
    derive_immutable_object_decode_suffix,
    prepare_immutable_object_decode_suffixes,
)


# One compact suffix span may be indexed per byte in the worst-case one-byte
# instruction stream. Keep probe and cache capacities coupled so a single
# authenticated decode cannot silently evict coverage it just indexed.
_MAX_PROBE_BYTES = 64 * 1024
_INITIAL_PROBE_BYTES = 4 * 1024
_MAX_X86_INSTRUCTION_BYTES = 15
_GENERIC_BOUNDARY_RETRIES = 2
_MAX_OBJECT_BYTES = 256 * 1024 * 1024
_MAX_RESOLVED_BLOCKS = 64 * 1024
_UINT64_MAX = (1 << 64) - 1


class AsanWriteDecoderError(RuntimeError):
    """Immutable carriers or a requested basic block differ from policy."""


def _check_deadline(deadline: float) -> None:
    if (
        isinstance(deadline, bool)
        or not isinstance(deadline, (int, float))
        or not math.isfinite(float(deadline))
        or time.monotonic() >= float(deadline)
    ):
        raise AsanWriteDecoderError("ASan write decoder deadline expired")


def _validate_exact_object(
    raw: bytes,
    size: int,
    digest: str,
    deadline: float,
) -> bytes:
    _check_deadline(deadline)
    if (
        type(raw) is not bytes
        or len(raw) != size
        or not 0 < size <= _MAX_OBJECT_BYTES
    ):
        raise AsanWriteDecoderError("ASan write decoder object bytes differ")
    hasher = hashlib.sha256()
    for offset in range(0, size, 1 << 20):
        _check_deadline(deadline)
        hasher.update(raw[offset:offset + (1 << 20)])
    if hasher.hexdigest() != digest:
        raise AsanWriteDecoderError("ASan write decoder object bytes differ")
    return raw


def _elf_profile(raw: bytes) -> tuple[str, tuple[tuple[int, int], ...]]:
    if len(raw) < 64 or raw[:6] != b"\x7fELF\x02\x01":
        raise AsanWriteDecoderError("ASan write decoder requires ELF64 LE")
    try:
        elf_type = struct.unpack_from("<H", raw, 16)[0]
        phoff = struct.unpack_from("<Q", raw, 32)[0]
        phentsize, phnum = struct.unpack_from("<HH", raw, 54)
    except struct.error as exc:
        raise AsanWriteDecoderError(
            "ASan write decoder ELF header is truncated"
        ) from exc
    if (
        elf_type not in {2, 3}
        or phentsize != 56
        or not 1 <= phnum <= 1024
        or phoff + phentsize * phnum > len(raw)
    ):
        raise AsanWriteDecoderError(
            "ASan write decoder ELF header differs"
        )
    executable: list[tuple[int, int]] = []
    for ordinal in range(phnum):
        offset = phoff + ordinal * phentsize
        kind, flags = struct.unpack_from("<II", raw, offset)
        file_offset, virtual, _physical, file_size, memory_size = (
            struct.unpack_from("<QQQQQ", raw, offset + 8)
        )
        if (
            file_size > memory_size
            or file_offset > len(raw)
            or file_size > len(raw) - file_offset
            or virtual > _UINT64_MAX - memory_size
        ):
            raise AsanWriteDecoderError(
                "ASan write decoder ELF segment differs"
            )
        if kind == 1 and flags & 1 and file_size:
            executable.append((virtual, virtual + file_size))
    if not executable:
        raise AsanWriteDecoderError(
            "ASan write decoder lacks an executable segment"
        )
    return ("ET_EXEC" if elf_type == 2 else "ET_DYN"), tuple(executable)


@dataclass(frozen=True, slots=True)
class _Carrier:
    path: str
    digest: str
    raw: bytes
    elf_type: str
    executable: tuple[tuple[int, int], ...]


class PreloadedAsanWriteDecoder:
    """Resolve and cache exact basic blocks from preauthenticated carriers."""

    def __init__(
        self,
        policy: LiveObjectPolicy,
        object_bytes: tuple[bytes, ...],
        *,
        contract: RunnerContract,
        docker_prefix: tuple[str, ...],
        deadline_monotonic: float,
        decode: Callable[..., ImmutableObjectDecodeResult] = (
            decode_immutable_object_spans
        ),
    ) -> None:
        if (
            type(policy) is not LiveObjectPolicy
            or type(object_bytes) is not tuple
            or len(object_bytes) != len(policy.manifest.objects)
            or type(contract) is not RunnerContract
            or type(docker_prefix) is not tuple
            or not docker_prefix
            or any(type(part) is not str or not part for part in docker_prefix)
            or not callable(decode)
        ):
            raise ValueError("ASan write decoder configuration is malformed")
        policy.canonical_bytes()
        _check_deadline(deadline_monotonic)
        carriers: list[_Carrier] = []
        for item, retained in zip(
            policy.manifest.objects,
            object_bytes,
            strict=True,
        ):
            _check_deadline(deadline_monotonic)
            raw = _validate_exact_object(
                retained,
                item.size,
                item.sha256,
                deadline_monotonic,
            )
            elf_type, executable = _elf_profile(raw)
            carriers.append(_Carrier(
                item.canonical_path,
                item.sha256,
                raw,
                elf_type,
                executable,
            ))
        self._policy = policy
        self._contract = contract
        self._docker_prefix = docker_prefix
        self._deadline = float(deadline_monotonic)
        self._decode = decode
        self._carriers = tuple(carriers)
        self._snapshots: tuple[ImmutableObjectDecodeSnapshot, ...] = ()
        self._tool_sessions: dict[int, ImmutableDockerToolSession] = {}
        self._blocks: dict[
            tuple[str, int, int], AsanInterceptorWriteBlock
        ] = {}
        self._resolved_blocks: dict[
            tuple[int, int],
            tuple[int, ImmutableObjectDecodeResult],
        ] = {}
        self._bound_blocks: dict[
            tuple[int, int, int],
            AsanInterceptorWriteBlock,
        ] = {}
        self._preambles: dict[int, ImmutableObjectDecodePreamble] = {}
        if decode is decode_immutable_object_spans:
            try:
                for carrier in self._carriers:
                    snapshot = ImmutableObjectDecodeSnapshot(
                        carrier.raw, carrier.digest,
                    )
                    self._snapshots = (*self._snapshots, snapshot)
            except BaseException:
                # All cleanup state already exists, so the normal exhaustive
                # path drains every created snapshot. A failed close retains
                # exact ordinals on self for __del__ to retry.
                self.close()
                raise

    def _effective_deadline(self, deadline: float) -> float:
        _check_deadline(deadline)
        effective = min(self._deadline, float(deadline))
        _check_deadline(effective)
        return effective

    def _remember_pending_block(
        self,
        block: AsanInterceptorWriteBlock,
        decoder_request_sha256: str,
        object_index: int,
        load_bias: int,
    ) -> None:
        key = (
            decoder_request_sha256,
            object_index,
            load_bias,
        )
        self._blocks.pop(key, None)
        if len(self._blocks) >= _MAX_RESOLVED_BLOCKS:
            self._blocks.pop(next(iter(self._blocks)))
        self._blocks[key] = block

    def _decode_span(
        self,
        carrier: _Carrier,
        object_index: int,
        span: ExactSpan,
        deadline: float,
    ) -> ImmutableObjectDecodeResult:
        request = ImmutableObjectDecodeRequest(
            object_index,
            carrier.path,
            carrier.digest,
            carrier.elf_type,
            (span,),
        )
        if self._snapshots:
            snapshot = self._snapshots[object_index]
            tool_session = self._tool_sessions.get(object_index)
            if tool_session is None:
                tool_session = ImmutableDockerToolSession(
                    snapshot,
                    carrier.raw,
                    carrier.digest,
                    self._contract,
                    self._docker_prefix,
                    deadline_monotonic=deadline,
                )
                self._tool_sessions[object_index] = tool_session
            try:
                result = self._decode(
                    carrier.raw,
                    request=request,
                    contract=self._contract,
                    deadline_monotonic=deadline,
                    docker_prefix=self._docker_prefix,
                    preamble=self._preambles.get(object_index),
                    snapshot=snapshot,
                    tool_session=tool_session,
                )
            except BaseException:
                if not tool_session.binds(
                    snapshot, carrier.digest, self._contract
                ):
                    tool_session.close(
                        deadline_monotonic=time.monotonic()
                        + min(5.0, float(self._contract.timeout_seconds))
                    )
                    self._tool_sessions.pop(object_index, None)
                raise
        else:
            result = self._decode(
                carrier.raw,
                request=request,
                contract=self._contract,
                deadline_monotonic=deadline,
                docker_prefix=self._docker_prefix,
                preamble=self._preambles.get(object_index),
            )
        preamble = getattr(result, "preamble", None)
        if preamble is not None:
            if type(preamble) is not ImmutableObjectDecodePreamble:
                raise AsanWriteDecoderError(
                    "ASan write decoder preamble has the wrong type"
                )
            self._preambles[object_index] = preamble
        return result

    def close(self) -> None:
        """Release reusable held snapshots; safe to call repeatedly."""

        first_error: BaseException | None = None
        for object_index, session in tuple(self._tool_sessions.items()):
            try:
                session.close(
                    deadline_monotonic=time.monotonic()
                    + min(5.0, float(self._contract.timeout_seconds))
                )
            except BaseException as exc:
                if first_error is None:
                    first_error = exc
            else:
                self._tool_sessions.pop(object_index, None)
        snapshots = self._snapshots
        self._snapshots = ()
        snapshot_cleanup_failed = False
        for snapshot in snapshots:
            try:
                snapshot.close()
            except BaseException as exc:
                snapshot_cleanup_failed = True
                if first_error is None:
                    first_error = exc
        if snapshot_cleanup_failed:
            # Snapshot tuple positions are object indices. Keep every ordinal
            # until a complete retry succeeds; compacting only failed entries
            # can route later object-indexed work to the wrong snapshot.
            self._snapshots = snapshots
        if first_error is not None:
            raise first_error

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def resolve(
        self,
        stopped_rip: int,
        object_index: int,
        load_bias: int,
        deadline: float,
    ) -> tuple[int, int, str]:
        effective = self._effective_deadline(deadline)
        if (
            type(stopped_rip) is not int
            or type(object_index) is not int
            or type(load_bias) is not int
            or not 0 <= object_index < len(self._carriers)
            or not 0 <= load_bias < stopped_rip <= _UINT64_MAX
        ):
            raise AsanWriteDecoderError(
                "ASan write decoder stop identity is malformed"
            )
        carrier = self._carriers[object_index]
        virtual_start = stopped_rip - load_bias
        covering = tuple(
            end
            for start, end in carrier.executable
            if start <= virtual_start < end
        )
        if len(covering) != 1:
            raise AsanWriteDecoderError(
                "ASan write decoder stop lacks one executable segment"
            )
        cache_key = (object_index, virtual_start)
        bound_key = (object_index, virtual_start, load_bias)
        cached_bound = self._bound_blocks.get(bound_key)
        if cached_bound is not None:
            block = cached_bound
            block.canonical_bytes()
            if (
                block.object_index != object_index
                or block.load_bias != load_bias
                or block.runtime_start != stopped_rip
            ):
                raise AsanWriteDecoderError(
                    "ASan write decoder cached block differs from stop"
                )
            self._bound_blocks.pop(bound_key)
            self._bound_blocks[bound_key] = block
            self._remember_pending_block(
                block,
                block.decoder_request_sha256,
                object_index,
                load_bias,
            )
            return (
                block.virtual_start,
                block.virtual_end,
                block.decoder_request_sha256,
            )
        cached = self._resolved_blocks.get(cache_key)
        if cached is not None:
            virtual_end, source = cached
            if type(source) is ImmutableObjectDecodeResult:
                exact = derive_immutable_object_decode_suffix(
                    source,
                    ExactSpan(virtual_start, virtual_end),
                    deadline_monotonic=effective,
                )
            else:
                exact = source
            block = bind_asan_interceptor_write_block(
                exact,
                load_bias=load_bias,
            )
            if block.runtime_start != stopped_rip:
                raise AsanWriteDecoderError(
                    "ASan write decoder block starts at another stop"
                )
            self._resolved_blocks.pop(cache_key)
            self._resolved_blocks[cache_key] = cached
            if len(self._bound_blocks) >= _MAX_RESOLVED_BLOCKS:
                self._bound_blocks.pop(next(iter(self._bound_blocks)))
            self._bound_blocks[bound_key] = block
            self._remember_pending_block(
                block, exact.request_sha256, object_index, load_bias
            )
            return virtual_start, virtual_end, exact.request_sha256
        maximum_probe_end = min(
            covering[0],
            virtual_start + _MAX_PROBE_BYTES,
        )
        probe: ImmutableObjectDecodeResult | None = None
        first_manifest_error: ToolRunnerError | None = None
        probe_end = min(
            maximum_probe_end,
            virtual_start + _INITIAL_PROBE_BYTES,
        )
        boundary_retries = _GENERIC_BOUNDARY_RETRIES
        attempted_probe_states: set[tuple[int, str | int]] = set()
        while probe_end > virtual_start:
            window_end = probe_end
            round_failed_end: int | None = None
            minimum_probe_end = max(
                virtual_start + 1,
                window_end - (_MAX_X86_INSTRUCTION_BYTES - 1),
            )
            for attempt in range(_MAX_X86_INSTRUCTION_BYTES):
                _check_deadline(effective)
                preamble = self._preambles.get(object_index)
                preamble_evidence = getattr(
                    preamble,
                    "evidence_sha256",
                    None,
                )
                attempt_state = (
                    probe_end,
                    ""
                    if preamble is None
                    else preamble_evidence
                    if type(preamble_evidence) is str
                    else id(preamble),
                )
                if attempt_state in attempted_probe_states:
                    # A later authenticated prefix can place an older
                    # bisection endpoint inside a new exhaustive window.
                    # Skip that already-decoded state; the bounded window and
                    # outer shrink still make strict forward progress.
                    probe_end -= 1
                    if probe_end < minimum_probe_end:
                        break
                    continue
                attempted_probe_states.add(attempt_state)
                try:
                    probe = self._decode_span(
                        carrier,
                        object_index,
                        ExactSpan(virtual_start, probe_end),
                        effective,
                    )
                    break
                except IncompleteExactSpanError as exc:
                    if first_manifest_error is None:
                        first_manifest_error = exc
                    if not virtual_start < exc.retry_end < probe_end:
                        raise
                    prefix = exc.prefix_result
                    if prefix is not None:
                        if (
                            type(prefix) is not ImmutableObjectDecodeResult
                            or prefix.request.object_index != object_index
                            or prefix.request.canonical_path != carrier.path
                            or prefix.request.elf_sha256 != carrier.digest
                            or prefix.request.elf_type != carrier.elf_type
                            or prefix.request.spans
                            != (ExactSpan(virtual_start, exc.retry_end),)
                        ):
                            raise AsanWriteDecoderError(
                                "authenticated prefix result differs from probe"
                            )
                        prefix.canonical_bytes(effective)
                        if prefix.preamble is not None:
                            self._preambles[object_index] = prefix.preamble
                        probe = prefix
                        # The runner authenticated this complete contiguous
                        # prefix even though the requested tail was unusable.
                        # Continue from it with bounded exhaustive recovery
                        # instead of misreporting the prefix as a full block.
                        boundary_retries = _MAX_X86_INSTRUCTION_BYTES
                        break
                    probe_end = exc.retry_end
                except ToolRunnerError as exc:
                    if (
                        str(exc)
                        != "immutable exact-span manifest construction failed"
                    ):
                        raise
                    if first_manifest_error is None:
                        first_manifest_error = exc
                    round_failed_end = (
                        probe_end
                        if round_failed_end is None
                        else max(round_failed_end, probe_end)
                    )
                    probe_end -= 1
                    if (
                        attempt + 1 >= boundary_retries
                        or probe_end < minimum_probe_end
                    ):
                        break
            if probe is not None:
                if any(
                    row.terminator != "none"
                    for row in probe.manifest.decoded_spans[0].instructions
                ):
                    break
                # A complete unterminated window authenticates every byte
                # through its exact endpoint. Grow from that endpoint across
                # one bounded x86 instruction even when reaching it required
                # shortening a failed request; the larger failed endpoint
                # does not invalidate the complete contiguous prefix.
                decoded_end = probe.request.spans[0].end_virtual_address
                if decoded_end < maximum_probe_end:
                    probe = None
                    # A complete unterminated prefix authenticates the bytes
                    # below this boundary.  Growth failures can therefore be
                    # searched across the full x86 instruction-length bound;
                    # retain the two-attempt fast path before that evidence.
                    boundary_retries = _MAX_X86_INSTRUCTION_BYTES
                    probe_end = min(
                        maximum_probe_end,
                        decoded_end + _MAX_X86_INSTRUCTION_BYTES,
                    )
                    continue
                break
            shrink_end = round_failed_end or window_end
            window_size = shrink_end - virtual_start
            if window_size <= 1:
                break
            probe_end = virtual_start + max(1, window_size // 2)
        if probe is None:
            assert first_manifest_error is not None
            raise first_manifest_error
        instructions = probe.manifest.decoded_spans[0].instructions
        terminal = next(
            (
                row
                for row in instructions
                if row.terminator != "none"
            ),
            None,
        )
        if terminal is None:
            span = probe.request.spans[0]
            tail = instructions[-1] if instructions else None
            tail_mnemonic = getattr(tail, "mnemonic", "unknown")
            tail_raw = getattr(tail, "raw_bytes", b"")
            if type(tail_raw) is not bytes:
                tail_raw = b""
            tail_text = (
                "none"
                if tail is None
                else (
                    f"0x{tail.address:x}:{tail_mnemonic}:"
                    f"{tail_raw.hex()}"
                )
            )
            retry_text = (
                f"0x{first_manifest_error.retry_end:x}"
                if isinstance(first_manifest_error, IncompleteExactSpanError)
                else "none"
            )
            active_preamble = self._preambles.get(object_index)
            preamble_evidence = getattr(
                active_preamble,
                "evidence_sha256",
                None,
            )
            preamble_text = (
                preamble_evidence
                if type(preamble_evidence) is str
                else "none"
            )
            raise AsanWriteDecoderError(
                "ASan write decoder probe found no bounded terminator: "
                f"object={object_index} load_bias=0x{load_bias:x} "
                f"span=0x{span.start_virtual_address:x}-"
                f"0x{span.end_virtual_address:x} "
                f"instructions={len(instructions)} tail={tail_text} "
                f"retry_end={retry_text} "
                f"attempt_states={len(attempted_probe_states)} "
                f"preamble={preamble_text}"
            )
        virtual_end = terminal.address + len(terminal.raw_bytes)
        if type(probe) is ImmutableObjectDecodeResult:
            suffix_spans, exact = prepare_immutable_object_decode_suffixes(
                probe,
                deadline_monotonic=effective,
            )
            cached_suffixes = tuple(
                (span, probe)
                for span in suffix_spans
            )
        else:
            exact = self._decode_span(
                carrier,
                object_index,
                ExactSpan(virtual_start, virtual_end),
                effective,
            )
            cached_suffixes = ((exact.request.spans[0], exact),)
        block = bind_asan_interceptor_write_block(
            exact,
            load_bias=load_bias,
        )
        if block.runtime_start != stopped_rip:
            raise AsanWriteDecoderError(
                "ASan write decoder block starts at another stop"
            )
        for suffix_span, suffix_source in cached_suffixes:
            suffix_start = suffix_span.start_virtual_address
            suffix_end = suffix_span.end_virtual_address
            suffix_key = (object_index, suffix_start)
            self._resolved_blocks.pop(suffix_key, None)
            if len(self._resolved_blocks) >= _MAX_RESOLVED_BLOCKS:
                evicted = next(iter(self._resolved_blocks))
                self._resolved_blocks.pop(evicted)
            self._resolved_blocks[suffix_key] = (suffix_end, suffix_source)
        if len(self._bound_blocks) >= _MAX_RESOLVED_BLOCKS:
            self._bound_blocks.pop(next(iter(self._bound_blocks)))
        self._bound_blocks[bound_key] = block
        self._remember_pending_block(
            block, exact.request_sha256, object_index, load_bias
        )
        return virtual_start, virtual_end, exact.request_sha256

    def decode(
        self,
        request: WriteBlockRequest,
        deadline: float,
    ) -> AsanInterceptorWriteBlock:
        self._effective_deadline(deadline)
        if type(request) is not WriteBlockRequest:
            raise AsanWriteDecoderError(
                "ASan write decoder request has the wrong type"
            )
        block = self._blocks.pop(
            (
                request.decoder_request_sha256,
                request.object_index,
                request.load_bias,
            ),
            None,
        )
        if (
            type(block) is not AsanInterceptorWriteBlock
            or block.object_index != request.object_index
            or block.load_bias != request.load_bias
            or block.virtual_start != request.virtual_start
            or block.virtual_end != request.virtual_end
            or block.runtime_start != request.stopped_rip
        ):
            raise AsanWriteDecoderError(
                "ASan write decoder request lacks its resolved block"
            )
        return block


__all__ = [
    "AsanWriteDecoderError",
    "PreloadedAsanWriteDecoder",
]
