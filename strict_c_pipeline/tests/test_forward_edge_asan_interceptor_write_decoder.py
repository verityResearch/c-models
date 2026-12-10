"""Tests for the preloaded on-demand ASan write decoder."""

from __future__ import annotations

import hashlib
from pathlib import Path
from types import SimpleNamespace
import struct
import time

import pytest

from src.verification import (
    forward_edge_asan_interceptor_write_decoder as write_decoder,
)
from src.verification.forward_edge_asan_interceptor_write_block import (
    AsanInterceptorWriteBlock,
)
from src.verification.forward_edge_asan_interceptor_write_protocol import (
    WriteTraceProtocolSession,
)
from src.verification.forward_edge_live_object_policy import LiveObjectPolicy
from src.verification.forward_edge_tool_runner import (
    ExactSpan,
    IncompleteExactSpanError,
    RunnerContract,
    ToolRunnerError,
)


NONCE = "1" * 32


def _elf() -> bytes:
    raw = bytearray(512)
    raw[:16] = b"\x7fELF\x02\x01\x01" + b"\0" * 9
    struct.pack_into("<H", raw, 16, 2)
    struct.pack_into("<Q", raw, 32, 64)
    struct.pack_into("<HH", raw, 54, 56, 1)
    struct.pack_into("<II", raw, 64, 1, 5)
    struct.pack_into("<QQQQQ", raw, 72, 0, 0x1000, 0, 512, 512)
    return bytes(raw)


def _policy(
    monkeypatch: pytest.MonkeyPatch,
    path: Path,
    *,
    canonical_path: str | None = None,
) -> LiveObjectPolicy:
    raw = path.read_bytes()
    policy = object.__new__(LiveObjectPolicy)
    object.__setattr__(
        policy,
        "manifest",
        SimpleNamespace(objects=(
            SimpleNamespace(
                canonical_path=canonical_path or str(path),
                sha256=hashlib.sha256(raw).hexdigest(),
                size=len(raw),
            ),
        )),
    )
    monkeypatch.setattr(
        LiveObjectPolicy,
        "canonical_bytes",
        lambda self: b"policy",
    )
    return policy


def _contract() -> RunnerContract:
    return object.__new__(RunnerContract)


def test_probe_capacity_matches_compact_suffix_cache() -> None:
    assert write_decoder._MAX_PROBE_BYTES == 64 * 1024
    assert write_decoder._INITIAL_PROBE_BYTES == 4 * 1024
    assert write_decoder._MAX_RESOLVED_BLOCKS == write_decoder._MAX_PROBE_BYTES


def test_preloaded_decoder_grows_complete_unterminated_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        terminator = "none" if len(calls) == 1 else "ret"
        return _result(request, (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\xc3",
                terminator=terminator,
            ),
        ))

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    decoder._carriers = (
        write_decoder._Carrier(
            decoder._carriers[0].path,
            decoder._carriers[0].digest,
            decoder._carriers[0].raw,
            decoder._carriers[0].elf_type,
            ((0x1000, 0x20000),),
        ),
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls[:2]] == [
        0x2010,
        0x201F,
    ]


def test_preloaded_decoder_grows_from_shortened_complete_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        if len(calls) == 1:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        terminal = "call_direct" if len(calls) == 3 else "none"
        return _result(request, (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\xe8\x00\x00\x00\x00",
                terminator=terminal,
            ),
        ))

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    decoder._carriers = (
        write_decoder._Carrier(
            decoder._carriers[0].path,
            decoder._carriers[0].digest,
            decoder._carriers[0].raw,
            decoder._carriers[0].elf_type,
            ((0x1000, 0x20000),),
        ),
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x2010,
        0x200F,
        0x201E,
        0x1015,
    ]


def _result(request, instructions):
    return SimpleNamespace(
        request=request,
        request_sha256=request.digest(),
        manifest=SimpleNamespace(decoded_spans=(
            SimpleNamespace(
                span=request.spans[0],
                instructions=instructions,
            ),
        )),
    )


def test_preloaded_decoder_resolves_once_and_consumes_cached_block(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    bind_calls = 0

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        start = request.spans[0].start_virtual_address
        if len(calls) == 1:
            instructions = (
                SimpleNamespace(
                    address=start,
                    raw_bytes=b"\x90",
                    terminator="none",
                ),
                SimpleNamespace(
                    address=start + 1,
                    raw_bytes=b"\xc3",
                    terminator="ret",
                ),
            )
        else:
            instructions = (
                SimpleNamespace(
                    address=start,
                    raw_bytes=b"\x90",
                    terminator="none",
                ),
                SimpleNamespace(
                    address=start + 1,
                    raw_bytes=b"\xc3",
                    terminator="ret",
                ),
            )
        return _result(request, instructions)

    def bind(result, *, load_bias):
        nonlocal bind_calls
        bind_calls += 1
        block = object.__new__(AsanInterceptorWriteBlock)
        values = {
            "object_index": result.request.object_index,
            "load_bias": load_bias,
            "virtual_start": result.request.spans[0].start_virtual_address,
            "virtual_end": result.request.spans[0].end_virtual_address,
            "runtime_start": (
                load_bias
                + result.request.spans[0].start_virtual_address
            ),
            "runtime_end": (
                load_bias
                + result.request.spans[0].end_virtual_address
            ),
            "decoder_request_sha256": result.request_sha256,
        }
        for name, value in values.items():
            object.__setattr__(block, name, value)
        return block

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        bind,
    )
    monkeypatch.setattr(
        AsanInterceptorWriteBlock,
        "canonical_bytes",
        lambda _self: b"{}",
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    virtual_start, virtual_end, digest = decoder.resolve(
        0x1010,
        0,
        0,
        time.monotonic() + 5,
    )
    assert (virtual_start, virtual_end) == (0x1010, 0x1012)
    assert len(calls) == 2
    assert calls[0].end_virtual_address == 0x1200
    assert calls[1].end_virtual_address == 0x1012

    cached = decoder.resolve(
        0x2010,
        0,
        0x1000,
        time.monotonic() + 5,
    )
    assert cached == (virtual_start, virtual_end, digest)
    assert len(calls) == 2
    assert decoder.resolve(
        0x1010,
        0,
        0,
        time.monotonic() + 5,
    ) == (virtual_start, virtual_end, digest)
    assert tuple(decoder._bound_blocks) == (
        (0, virtual_start, 0x1000),
        (0, virtual_start, 0),
    )

    session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=7,
    )
    request = session.begin_stopped_block(
        stopped_rip=0x1010,
        object_index=0,
        load_bias=0,
        virtual_start=virtual_start,
        virtual_end=virtual_end,
        decoder_request_sha256=digest,
    )
    block = decoder.decode(request, time.monotonic() + 5)
    assert block.runtime_start == 0x1010
    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="lacks its resolved block",
    ):
        decoder.decode(request, time.monotonic() + 5)

    cached_session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=8,
    )
    cached_request = cached_session.begin_stopped_block(
        stopped_rip=0x2010,
        object_index=0,
        load_bias=0x1000,
        virtual_start=virtual_start,
        virtual_end=virtual_end,
        decoder_request_sha256=digest,
    )
    cached_block = decoder.decode(
        cached_request,
        time.monotonic() + 5,
    )
    assert cached_block.runtime_start == 0x2010
    repeated = decoder.resolve(
        0x2010,
        0,
        0x1000,
        time.monotonic() + 5,
    )
    assert repeated == cached
    repeated_session = WriteTraceProtocolSession(
        session_nonce=NONCE,
        tracee_pid=9,
    )
    repeated_request = repeated_session.begin_stopped_block(
        stopped_rip=0x2010,
        object_index=0,
        load_bias=0x1000,
        virtual_start=virtual_start,
        virtual_end=virtual_end,
        decoder_request_sha256=digest,
    )
    assert decoder.decode(
        repeated_request, time.monotonic() + 5
    ) is cached_block
    assert bind_calls == 2


def test_preloaded_decoder_bounds_pending_blocks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(write_decoder, "_MAX_RESOLVED_BLOCKS", 2)
    decoder = object.__new__(write_decoder.PreloadedAsanWriteDecoder)
    decoder._blocks = {}
    blocks = tuple(
        SimpleNamespace(
            decoder_request_sha256=f"{index:064x}",
            object_index=0,
            load_bias=index,
        )
        for index in range(3)
    )

    for block in blocks:
        decoder._remember_pending_block(
            block,
            block.decoder_request_sha256,
            block.object_index,
            block.load_bias,
        )

    assert len(decoder._blocks) == 2
    assert (
        blocks[0].decoder_request_sha256,
        blocks[0].object_index,
        blocks[0].load_bias,
    ) not in decoder._blocks


def test_preloaded_decoder_reuses_runner_minted_preamble(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    minted_preamble = object.__new__(
        write_decoder.ImmutableObjectDecodePreamble
    )

    def decode(_raw, *, request, preamble=None, **_kwargs):
        calls.append(preamble)
        start = request.spans[0].start_virtual_address
        return SimpleNamespace(
            **vars(_result(request, (
                SimpleNamespace(
                    address=start,
                    raw_bytes=b"\xc3",
                    terminator="ret",
                ),
            ))),
            preamble=minted_preamble,
        )

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert calls == [None, minted_preamble]
    assert decoder._preambles == {0: minted_preamble}


def test_preloaded_decoder_caches_runner_minted_suffixes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    exact = object.__new__(
        write_decoder.ImmutableObjectDecodeResult
    )
    exact_request = SimpleNamespace(
        spans=(SimpleNamespace(
            start_virtual_address=0x1010,
            end_virtual_address=0x1013,
        ),),
    )
    object.__setattr__(exact, "request", exact_request)
    object.__setattr__(exact, "request_sha256", "a" * 64)
    suffix = SimpleNamespace(
        request_sha256="b" * 64,
        request=SimpleNamespace(
            spans=(SimpleNamespace(
                start_virtual_address=0x1011,
                end_virtual_address=0x1013,
            ),),
        ),
    )

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        start = request.spans[0].start_virtual_address
        instructions = (
            SimpleNamespace(
                address=start,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=start + 1,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=start + 2,
                raw_bytes=b"\xc3",
                terminator="ret",
            ),
        )
        object.__setattr__(
            exact,
            "manifest",
            SimpleNamespace(decoded_spans=(
                SimpleNamespace(
                    span=request.spans[0],
                    instructions=instructions,
                ),
            )),
        )
        return exact

    monkeypatch.setattr(
        write_decoder,
        "prepare_immutable_object_decode_suffixes",
        lambda _result, **_kwargs: (
            (
                exact_request.spans[0],
                suffix.request.spans[0],
                SimpleNamespace(
                    start_virtual_address=0x1012,
                    end_virtual_address=0x1013,
                ),
            ),
            exact,
        ),
    )
    monkeypatch.setattr(
        write_decoder,
        "derive_immutable_object_decode_suffix",
        lambda result, span, **_kwargs: (
            result
            if span.start_virtual_address == 0x1010
            else suffix
        ),
    )
    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=(
                load_bias
                + result.request.spans[0].start_virtual_address
            )
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    monkeypatch.setattr(write_decoder, "_MAX_RESOLVED_BLOCKS", 3)
    decoder._resolved_blocks[(0, 0x1011)] = (0x1013, exact)
    decoder._resolved_blocks[(0, 0x1000)] = (0x1001, exact)

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)
    decoder.resolve(0x1011, 0, 0, time.monotonic() + 5)

    assert len(calls) == 1
    assert calls[0].end_virtual_address == 0x1200
    assert tuple(decoder._resolved_blocks) == (
        (0, 0x1010),
        (0, 0x1012),
        (0, 0x1011),
    )
    assert decoder._resolved_blocks[(0, 0x1011)] == (0x1013, exact)


def test_preloaded_decoder_rejects_stale_carrier_before_decode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    policy = _policy(monkeypatch, path)
    item = policy.manifest.objects[0]
    item.sha256 = "0" * 64

    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="bytes differ",
    ):
        write_decoder.PreloadedAsanWriteDecoder(
            policy,
            (_elf(),),
            contract=_contract(),
            docker_prefix=("docker",),
            deadline_monotonic=time.monotonic() + 5,
            decode=lambda *_args, **_kwargs: None,
        )


def test_preloaded_decoder_rejects_executable_segment_past_eof(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = bytearray(_elf())
    struct.pack_into("<Q", raw, 72, len(raw) - 8)
    path = tmp_path / "app"
    path.write_bytes(raw)

    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="ELF segment differs",
    ):
        write_decoder.PreloadedAsanWriteDecoder(
            _policy(monkeypatch, path),
            (bytes(raw),),
            contract=_contract(),
            docker_prefix=("docker",),
            deadline_monotonic=time.monotonic() + 5,
            decode=lambda *_args, **_kwargs: None,
        )


def test_preloaded_decoder_uses_retained_bytes_not_tracee_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    raw = _elf()
    path.write_bytes(raw)
    policy = _policy(
        monkeypatch,
        path,
        canonical_path="/sbx/app",
    )

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        policy,
        (raw,),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=lambda *_args, **_kwargs: None,
    )

    assert decoder._carriers[0].path == "/sbx/app"
    assert decoder._carriers[0].raw is raw


def test_preloaded_decoder_rejects_unbounded_block_and_deadline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())

    def decode(_raw, *, request, **_kwargs):
        return _result(request, (
            SimpleNamespace(
                address=request.spans[0].start_virtual_address,
                raw_bytes=b"\x90",
                terminator="none",
            ),
        ))

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="no bounded terminator",
    ):
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)
    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="deadline expired",
    ):
        decoder.resolve(0x1010, 0, 0, time.monotonic() - 1)


@pytest.mark.parametrize(
    "deadline",
    (True, float("nan"), float("inf"), float("-inf"), "never"),
)
def test_preloaded_decoder_rejects_malformed_deadlines(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    deadline: object,
) -> None:
    path = tmp_path / "app"
    raw = _elf()
    path.write_bytes(raw)
    policy = _policy(monkeypatch, path)

    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="deadline expired",
    ):
        write_decoder.PreloadedAsanWriteDecoder(
            policy,
            (raw,),
            contract=_contract(),
            docker_prefix=("docker",),
            deadline_monotonic=deadline,  # type: ignore[arg-type]
            decode=lambda *_args, **_kwargs: None,
        )

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        policy,
        (raw,),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=lambda *_args, **_kwargs: None,
    )
    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match="deadline expired",
    ):
        decoder.resolve(
            0x1010, 0, 0, deadline,  # type: ignore[arg-type]
        )


def test_preloaded_decoder_shortens_probe_to_exact_instruction_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        if len(calls) == 1:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        instructions = (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=span.start_virtual_address + 1,
                raw_bytes=b"\xc3",
                terminator="ret",
            ),
        )
        return _result(request, instructions)

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x1200,
        0x11FF,
        0x1012,
    ]


def test_preloaded_decoder_jumps_to_authenticated_prefix_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        if len(calls) == 1:
            raise IncompleteExactSpanError(0x1100)
        instructions = (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=span.start_virtual_address + 1,
                raw_bytes=b"\xc3",
                terminator="ret",
            ),
        )
        return _result(request, instructions)

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x1200,
        0x1100,
        0x1012,
    ]


def test_preloaded_decoder_does_not_oscillate_after_short_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        end = span.end_virtual_address
        if len(calls) == 1:
            raise IncompleteExactSpanError(0x1018)
        if end == 0x1018:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        terminator = "ret" if end > 0x1018 else "none"
        return _result(request, (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\xc3",
                terminator=terminator,
            ),
        ))

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x1200,
        0x1018,
        0x1014,
        0x1023,
        0x1011,
    ]


def test_preloaded_decoder_skips_preloaded_probe_state_cycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        end = span.end_virtual_address
        if len(calls) == 1:
            raise IncompleteExactSpanError(0x11F1)
        if end in {0x11F1, 0x11FF, 0x1200}:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        return _result(request, (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\x90",
                terminator="none",
            ),
        ))

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    decoder._preambles[0] = SimpleNamespace(evidence_sha256="a" * 64)

    with pytest.raises(
        IncompleteExactSpanError,
        match="incomplete tail",
    ):
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)
    ends = [span.end_virtual_address for span in calls]
    assert ends.count(0x1200) == 1
    assert len(ends) == len(set(ends))


def test_preloaded_decoder_grows_from_authenticated_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        end = span.end_virtual_address
        if len(calls) == 1:
            raise IncompleteExactSpanError(0x42946)
        if end in {0x42945, 0x42946, 0x42953, 0x42954, 0x42955}:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        terminal = "ret" if end >= 0x4295E else "none"
        return _result(request, (
            SimpleNamespace(
                address=0x4295D if terminal == "ret" else 0x42930,
                raw_bytes=b"\xc3" if terminal == "ret" else b"\x90",
                terminator=terminal,
            ),
        ))

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    decoder._carriers = (
        write_decoder._Carrier(
            decoder._carriers[0].path,
            decoder._carriers[0].digest,
            decoder._carriers[0].raw,
            decoder._carriers[0].elf_type,
            ((0x1000, 0x50000),),
        ),
    )

    decoder.resolve(0x42930, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x43930,
        0x42946,
        0x4293B,
        0x4294A,
        0x42959,
        0x42968,
        0x4295E,
    ]


def test_preloaded_decoder_exhausts_boundaries_after_short_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        end = span.end_virtual_address
        if len(calls) == 1:
            raise IncompleteExactSpanError(0x30B38)
        if end in {
            0x30B35,
            0x30B36,
            0x30B37,
            0x30B38,
            0x30B47,
        }:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        terminal = "conditional" if end >= 0x30B56 else "none"
        return _result(request, (
            SimpleNamespace(
                address=0x30B44 if terminal != "none" else 0x30B30,
                raw_bytes=b"\x74\x10" if terminal != "none" else b"\x90",
                terminator=terminal,
            ),
        ))

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )
    decoder._carriers = (
        write_decoder._Carrier(
            decoder._carriers[0].path,
            decoder._carriers[0].digest,
            decoder._carriers[0].raw,
            decoder._carriers[0].elf_type,
            ((0x1000, 0x50000),),
        ),
    )

    decoder.resolve(0x30B30, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x31B30,
        0x30B38,
        0x30B34,
        0x30B43,
        0x30B52,
        0x30B61,
        0x30B46,
    ]


def test_preloaded_decoder_reuses_authenticated_prefix_result(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        start = request.spans[0].start_virtual_address
        prefix_request = type(request)(
            request.object_index,
            request.canonical_path,
            request.elf_sha256,
            request.elf_type,
            (ExactSpan(start, 0x1100),),
        )
        prefix = _result(prefix_request, (
            SimpleNamespace(
                address=start,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=start + 1,
                raw_bytes=b"\xc3",
                terminator="ret",
            ),
        ))
        prefix.preamble = None
        prefix.canonical_bytes = lambda _deadline: b"prefix"
        raise IncompleteExactSpanError(
            0x1100,
            prefix_result=prefix,
        )

    def prepare(prefix, *, deadline_monotonic):
        start = prefix.request.spans[0].start_virtual_address
        exact_request = type(prefix.request)(
            prefix.request.object_index,
            prefix.request.canonical_path,
            prefix.request.elf_sha256,
            prefix.request.elf_type,
            (ExactSpan(start, start + 2),),
        )
        exact = _result(exact_request, prefix.manifest.decoded_spans[0].instructions)
        return (exact_request.spans[0],), exact

    monkeypatch.setattr(
        write_decoder,
        "ImmutableObjectDecodeResult",
        SimpleNamespace,
    )
    monkeypatch.setattr(
        write_decoder,
        "prepare_immutable_object_decode_suffixes",
        prepare,
    )
    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [0x1200]


def test_preloaded_decoder_grows_unterminated_authenticated_prefix(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        start = request.spans[0].start_virtual_address
        if len(calls) == 1:
            prefix_request = type(request)(
                request.object_index,
                request.canonical_path,
                request.elf_sha256,
                request.elf_type,
                (ExactSpan(start, 0x1100),),
            )
            prefix = _result(prefix_request, (
                SimpleNamespace(
                    address=start,
                    raw_bytes=b"\x90",
                    terminator="none",
                ),
            ))
            prefix.preamble = None
            prefix.canonical_bytes = lambda _deadline: b"prefix"
            raise IncompleteExactSpanError(
                0x1100,
                prefix_result=prefix,
            )
        terminal = SimpleNamespace(
            address=start + 1,
            raw_bytes=b"\xc3",
            terminator="ret",
        )
        return _result(request, (terminal,))

    monkeypatch.setattr(
        write_decoder,
        "ImmutableObjectDecodeResult",
        SimpleNamespace,
    )
    monkeypatch.setattr(
        write_decoder,
        "prepare_immutable_object_decode_suffixes",
        lambda result, *, deadline_monotonic: (
            (ExactSpan(
                result.request.spans[0].start_virtual_address,
                result.request.spans[0].start_virtual_address + 2,
            ),),
            result,
        ),
    )
    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert [span.end_virtual_address for span in calls] == [
        0x1200,
        0x110F,
    ]


def test_preloaded_decoder_reports_unterminated_probe_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())

    def decode(_raw, *, request, **_kwargs):
        return _result(request, (
            SimpleNamespace(
                address=request.spans[0].start_virtual_address,
                raw_bytes=b"\x90",
                mnemonic="nop",
                terminator="none",
            ),
        ))

    monkeypatch.setattr(write_decoder, "_MAX_PROBE_BYTES", 0x10)
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    with pytest.raises(
        write_decoder.AsanWriteDecoderError,
        match=(
            r"object=0 load_bias=0x0 span=0x1010-0x1020 "
            r"instructions=1 tail=0x1010:nop:90 retry_end=none "
            r"attempt_states=1 preamble=none"
        ),
    ):
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)


@pytest.mark.parametrize("retry_end", (0x1200, 0x1010))
def test_preloaded_decoder_rejects_unusable_prefix_boundary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retry_end: int,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    failure = IncompleteExactSpanError(retry_end)

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        raise failure

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    with pytest.raises(IncompleteExactSpanError) as observed:
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert observed.value is failure
    assert len(calls) == 1


def test_preloaded_decoder_bounds_probe_boundary_retries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    failure = ToolRunnerError(
        "immutable exact-span manifest construction failed"
    )

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        raise failure

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    with pytest.raises(ToolRunnerError) as observed:
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert observed.value is failure
    assert len(calls) == 17
    assert calls[-1].end_virtual_address == 0x1011


def test_preloaded_decoder_shrinks_past_irrelevant_manifest_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []

    def decode(_raw, *, request, **_kwargs):
        span = request.spans[0]
        calls.append(span)
        if span.end_virtual_address - span.start_virtual_address > 64:
            raise ToolRunnerError(
                "immutable exact-span manifest construction failed"
            )
        instructions = (
            SimpleNamespace(
                address=span.start_virtual_address,
                raw_bytes=b"\x90",
                terminator="none",
            ),
            SimpleNamespace(
                address=span.start_virtual_address + 1,
                raw_bytes=b"\xc3",
                terminator="ret",
            ),
        )
        return _result(request, instructions)

    monkeypatch.setattr(
        write_decoder,
        "bind_asan_interceptor_write_block",
        lambda result, *, load_bias: SimpleNamespace(
            runtime_start=load_bias
            + result.request.spans[0].start_virtual_address
        ),
    )
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    widths = [
        span.end_virtual_address - span.start_virtual_address
        for span in calls
    ]
    assert widths == [496, 495, 248, 247, 124, 123, 62, 2]


def test_preloaded_decoder_does_not_retry_non_manifest_tool_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    path.write_bytes(_elf())
    calls = []
    failure = ToolRunnerError("GNU exact-span decoder deadline has expired")

    def decode(_raw, *, request, **_kwargs):
        calls.append(request.spans[0])
        raise failure

    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (_elf(),),
        contract=_contract(),
        docker_prefix=("docker",),
        deadline_monotonic=time.monotonic() + 5,
        decode=decode,
    )

    with pytest.raises(ToolRunnerError) as observed:
        decoder.resolve(0x1010, 0, 0, time.monotonic() + 5)

    assert observed.value is failure
    assert len(calls) == 1


def test_preloaded_production_decoder_owns_reusable_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "app"
    raw = _elf()
    path.write_bytes(raw)
    decoder = write_decoder.PreloadedAsanWriteDecoder(
        _policy(monkeypatch, path),
        (raw,),
        contract=_contract(),
        docker_prefix=("/usr/bin/docker",),
        deadline_monotonic=time.monotonic() + 5,
    )

    assert len(decoder._snapshots) == 1
    snapshot = decoder._snapshots[0]
    with snapshot.borrow(
        raw, hashlib.sha256(raw).hexdigest()
    ) as (snapshot_path, _fd, _identity):
        assert Path(snapshot_path).is_file()
    decoder.close()

    assert decoder._snapshots == ()
    assert not Path(snapshot_path).exists()
    decoder.close()


def test_preloaded_decoder_constructor_drains_all_created_snapshots(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = _elf()
    path = tmp_path / "app"
    path.write_bytes(raw)
    item = SimpleNamespace(
        canonical_path=str(path),
        sha256=hashlib.sha256(raw).hexdigest(),
        size=len(raw),
    )
    policy = object.__new__(LiveObjectPolicy)
    object.__setattr__(
        policy,
        "manifest",
        SimpleNamespace(objects=(item, item, item)),
    )
    monkeypatch.setattr(
        LiveObjectPolicy,
        "canonical_bytes",
        lambda self: b"policy",
    )
    construction_failure = OSError("third snapshot construction failed")
    cleanup_failure = OSError("first snapshot cleanup failed")
    created: list[object] = []
    events: list[str] = []

    class Snapshot:
        def __init__(self, _raw: bytes, _digest: str) -> None:
            if len(created) == 2:
                raise construction_failure
            self.name = f"snapshot:{len(created)}"
            created.append(self)

        def close(self) -> None:
            events.append(self.name)
            if self.name == "snapshot:0":
                raise cleanup_failure

    monkeypatch.setattr(
        write_decoder,
        "ImmutableObjectDecodeSnapshot",
        Snapshot,
    )

    with pytest.raises(OSError) as observed:
        write_decoder.PreloadedAsanWriteDecoder(
            policy,
            (raw, raw, raw),
            contract=_contract(),
            docker_prefix=("docker",),
            deadline_monotonic=time.monotonic() + 5,
        )

    assert observed.value is cleanup_failure
    assert events[:2] == ["snapshot:0", "snapshot:1"]


def test_preloaded_decoder_close_drains_resources_after_session_failure() -> None:
    events: list[str] = []
    failure = ToolRunnerError("first session cleanup failed")

    class Session:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def close(self, *, deadline_monotonic: float) -> None:
            assert deadline_monotonic > time.monotonic()
            events.append(f"session:{self.name}")
            if self.fail:
                raise failure

    class Snapshot:
        def __init__(self, name: str, *, fail: bool = False) -> None:
            self.name = name
            self.fail = fail

        def close(self) -> None:
            events.append(f"snapshot:{self.name}")
            if self.fail:
                raise OSError(f"snapshot {self.name} cleanup failed")

    decoder = object.__new__(write_decoder.PreloadedAsanWriteDecoder)
    decoder._contract = SimpleNamespace(timeout_seconds=5)
    failed = Session("failed", fail=True)
    failed_snapshot = Snapshot("first", fail=True)
    later_snapshot = Snapshot("second")
    decoder._tool_sessions = {0: failed, 1: Session("later")}
    decoder._snapshots = (failed_snapshot, later_snapshot)

    with pytest.raises(ToolRunnerError) as observed:
        decoder.close()

    assert observed.value is failure
    assert events == [
        "session:failed",
        "session:later",
        "snapshot:first",
        "snapshot:second",
    ]
    assert decoder._tool_sessions == {0: failed}
    assert decoder._snapshots == (failed_snapshot, later_snapshot)

    failed.fail = False
    failed_snapshot.fail = False
    decoder.close()
    assert decoder._tool_sessions == {}
    assert decoder._snapshots == ()
    assert events[-3:] == [
        "session:failed",
        "snapshot:first",
        "snapshot:second",
    ]
