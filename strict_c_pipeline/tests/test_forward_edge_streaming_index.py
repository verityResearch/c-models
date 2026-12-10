"""Hostile contracts for descriptor-held whole-object boundary indexes."""

from __future__ import annotations

import copy
import hashlib
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import threading
import time

import pytest

from src.verification import forward_edge_streaming_index as indexer
from src.verification import forward_edge_tool_runner as runner
from src.verification.forward_edge_disassembly import ToolVersions
from src.verification.forward_edge_object_closure import (
    ET_EXEC,
    ClosureObject,
    ExecutableLoadSegment,
)
from src.verification.forward_edge_startup_relocations import (
    resolve_startup_relocations,
)


TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
VERSION_OUTPUT = (
    "__CMODELS_READELF__\n"
    f"{TOOLS.readelf}\n"
    "__CMODELS_OBJDUMP__\n"
    f"{TOOLS.objdump}\n"
    "__CMODELS_NM__\n"
    f"{TOOLS.nm}\n"
    "__CMODELS_VERSIONS_END__\n"
).encode("ascii")


def _object_and_bytes() -> tuple[ClosureObject, bytes]:
    raw = bytearray(0x1200)
    raw[0x1000] = 0x90
    raw[0x1001:0x1006] = b"\xe8\x02\x00\x00\x00"
    raw[0x1006] = 0xC3
    held = bytes(raw)
    closure_object = ClosureObject(
        "/fixture/app",
        ET_EXEC,
        hashlib.sha256(held).hexdigest(),
        len(held),
        None,
        (),
        (ExecutableLoadSegment(0x400000, 0x100, 0x1000, 0x100, 0x1000),),
        "root",
    )
    return closure_object, held


def _transcript(*rows: bytes, final_newline: bool = True) -> bytes:
    raw = b"/sbx/final.elf: file format elf64-x86-64\n\n" + b"\n".join(rows)
    return raw + (b"\n" if final_newline else b"")


ROWS = (
    b"  400000: 90                            nop",
    b"  400001: e8 02 00 00 00                call   400008 <target>",
    b"  400006: c3                            ret",
)


def _spool(tmp_path: Path, raw: bytes, *, linked: bool = False) -> int:
    path = tmp_path / f"spool-{time.monotonic_ns()}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    os.fchmod(fd, 0o600)
    if not linked:
        os.unlink(path)
    os.pwrite(fd, raw, 0)
    return fd


def _build(tmp_path: Path, raw: bytes | None = None):
    closure_object, held = _object_and_bytes()
    transcript = _transcript(*ROWS) if raw is None else raw
    fd = _spool(tmp_path, transcript)
    try:
        return indexer.build_packed_object_boundary_index(
            object_index=0,
            closure_object=closure_object,
            held_bytes=held,
            spool_fd=fd,
            spool_byte_count=len(transcript),
            spool_sha256=hashlib.sha256(transcript).hexdigest(),
            deadline_monotonic=time.monotonic() + 2,
        )
    finally:
        os.close(fd)


def test_packed_index_binds_big_endian_rows_raw_bytes_offsets_and_gaps(
    tmp_path: Path,
) -> None:
    result = _build(tmp_path)

    assert indexer._ROW.size == 41
    assert result.row_count == 3
    assert len(result.packed_rows) == 123
    assert result.packed_rows[:8] == (0x400000).to_bytes(8, "big")
    assert result.rx_file_bytes == 0x100
    assert result.indexed_bytes == 7
    assert result.gap_bytes == 0x100 - 7
    assert result.terminator_counts == (1, 1, 0, 0, 0, 0, 1, 0, 0)
    assert result.immutable_tool_provenance_bound is False
    assert result.complete_decoder_graph is False
    assert result.non_authoritative is True
    assert result.row_at(0x400001) == indexer.PackedBoundaryRow(
        0x400001,
        0x1001,
        5,
        b"\xe8\x02\x00\x00\x00",
        "call_direct",
        0x400008,
    )
    assert result.row_at(0x400002) is None
    assert tuple(item.virtual_address for item in result.iter_rows()) == (
        0x400000,
        0x400001,
        0x400006,
    )


def test_canonical_revalidation_does_not_redecode_all_packed_rows(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _build(tmp_path)
    monkeypatch.setattr(
        indexer,
        "_unpack_row",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("canonical revalidation must not decode every row")
        ),
    )
    assert result.digest() == hashlib.sha256(result.canonical_bytes()).hexdigest()


def test_dense_short_lines_parse_with_one_compaction_per_chunk(
    tmp_path: Path,
) -> None:
    transcript = _transcript(*(b"x" for _ in range(50_000)), ROWS[0])
    result = _build(tmp_path, transcript)
    assert result.row_count == 1
    assert result.row_at(0x400000) is not None


def test_transient_source_segment_mutation_cannot_change_file_offset_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = bytearray(0x1300)
    raw[0x1000] = 0x90
    raw[0x1100] = 0x90
    held = bytes(raw)
    original_segment = ExecutableLoadSegment(
        0x400000, 0x100, 0x1000, 0x100, 0x1000
    )
    alternate_segment = ExecutableLoadSegment(
        0x400000, 0x100, 0x1100, 0x100, 0x100
    )
    closure_object = ClosureObject(
        "/fixture/race",
        ET_EXEC,
        hashlib.sha256(held).hexdigest(),
        len(held),
        None,
        (),
        (original_segment,),
        "root",
    )
    transcript = _transcript(ROWS[0])
    fd = _spool(tmp_path, transcript)
    original_translate = indexer._translate_row

    def mutate_original_while_translating(*args, **kwargs):
        object.__setattr__(
            closure_object, "executable_segments", (alternate_segment,)
        )
        try:
            return original_translate(*args, **kwargs)
        finally:
            object.__setattr__(
                closure_object, "executable_segments", (original_segment,)
            )

    monkeypatch.setattr(indexer, "_translate_row", mutate_original_while_translating)
    try:
        result = indexer.build_packed_object_boundary_index(
            object_index=0,
            closure_object=closure_object,
            held_bytes=held,
            spool_fd=fd,
            spool_byte_count=len(transcript),
            spool_sha256=hashlib.sha256(transcript).hexdigest(),
            deadline_monotonic=time.monotonic() + 2,
        )
    finally:
        os.close(fd)
    assert result.row_at(0x400000).file_offset == 0x1000


@pytest.mark.parametrize(
    ("transcript", "pattern"),
    [
        (_transcript(ROWS[0], ROWS[0]), "descend|duplicate|overlap"),
        (_transcript(ROWS[1], ROWS[0]), "descend|duplicate|overlap"),
        (
            _transcript(b"  400000: 91                            nop"),
            "raw bytes",
        ),
        (_transcript(b"x" * (8 * 1024 + 1)), "line exceeds"),
        (_transcript(b"header\xff"), "strict ASCII"),
        (_transcript(*ROWS, final_newline=False), "unterminated"),
    ],
)
def test_stream_parser_rejects_hostile_rows_and_transport(
    tmp_path: Path,
    transcript: bytes,
    pattern: str,
) -> None:
    with pytest.raises(indexer.StreamingBoundaryIndexError, match=pattern):
        _build(tmp_path, transcript)


def test_spool_must_remain_empty_origin_unlinked_private_binding(
    tmp_path: Path,
) -> None:
    closure_object, held = _object_and_bytes()
    transcript = _transcript(*ROWS)
    fd = _spool(tmp_path, transcript, linked=True)
    try:
        with pytest.raises(indexer.StreamingBoundaryIndexError, match="private"):
            indexer.build_packed_object_boundary_index(
                object_index=0,
                closure_object=closure_object,
                held_bytes=held,
                spool_fd=fd,
                spool_byte_count=len(transcript),
                spool_sha256=hashlib.sha256(transcript).hexdigest(),
            )
    finally:
        os.close(fd)


def test_row_cap_rejects_before_excess_index_can_mint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(indexer, "MAX_ROWS_PER_OBJECT", 2)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="row count"):
        _build(tmp_path)


def test_object_index_copy_pickle_blob_and_flag_mutations_reject(
    tmp_path: Path,
) -> None:
    result = _build(tmp_path)
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(result)
    with pytest.raises(TypeError):
        copy.copy(result)

    stale = _build(tmp_path)
    object.__setattr__(stale, "packed_rows", stale.packed_rows[:-1] + b"\x01")
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="stale|padding"):
        stale.canonical_bytes()

    stale = _build(tmp_path)
    object.__setattr__(stale, "complete_decoder_graph", True)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="stale"):
        stale.row_at(0x400000)

    stale = _build(tmp_path)
    object.__setattr__(stale, "spool_sha256", "0" * 64)
    object.__setattr__(stale, "immutable_tool_provenance_bound", True)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="stale"):
        stale.canonical_bytes()


def test_canonical_and_lookup_do_not_reread_mutated_rows_after_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _build(tmp_path)
    original_spool_sha256 = result.spool_sha256
    original_revalidate = indexer.PackedObjectBoundaryIndex._revalidate

    def mutate_scalar_after_validation(self, *args, **kwargs) -> None:
        original_revalidate(self, *args, **kwargs)
        object.__setattr__(self, "spool_sha256", "0" * 64)

    monkeypatch.setattr(
        indexer.PackedObjectBoundaryIndex,
        "_revalidate",
        mutate_scalar_after_validation,
    )
    encoded = result.canonical_bytes()
    assert original_spool_sha256.encode("ascii") in encoded
    assert (b'"spool_sha256":"' + b"0" * 64 + b'"') not in encoded

    monkeypatch.setattr(
        indexer.PackedObjectBoundaryIndex, "_revalidate", original_revalidate
    )
    rows_result = _build(tmp_path)

    def mutate_rows_after_validation(self, *args, **kwargs) -> None:
        original_revalidate(self, *args, **kwargs)
        object.__setattr__(self, "packed_rows", bytes(len(self.packed_rows)))

    monkeypatch.setattr(
        indexer.PackedObjectBoundaryIndex,
        "_revalidate",
        mutate_rows_after_validation,
    )
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="changed"):
        tuple(rows_result.iter_rows())


def test_deadline_and_cancellation_interrupt_revalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _build(tmp_path)
    calls = 0

    def advancing_clock() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls < 3 else 2.0

    monkeypatch.setattr(indexer.time, "monotonic", advancing_clock)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="expired"):
        result.canonical_bytes(deadline_monotonic=1.0)

    monkeypatch.undo()
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="cancelled"):
        result.canonical_bytes(cancel_event=cancelled)


@pytest.mark.parametrize(
    "overrides",
    [
        {"shared_timeout_seconds": 0},
        {"per_object_stdout_cap_bytes": indexer.MAX_STDOUT_BYTES + 1},
        {"total_stdout_cap_bytes": 1, "per_object_stdout_cap_bytes": 2},
        {"stderr_cap_bytes": 0},
        {"max_rows_per_object": indexer.MAX_ROWS_PER_OBJECT + 1},
        {"max_total_rows": 1, "max_rows_per_object": 2},
    ],
)
def test_streaming_contract_rejects_incoherent_or_excessive_caps(
    overrides: dict[str, int],
) -> None:
    runner_contract = runner.RunnerContract("sha256:" + "7" * 64, TOOLS, 10)
    with pytest.raises(ValueError, match="streaming|exceeds"):
        indexer.StreamingIndexContract(runner_contract, **overrides)


def test_direct_object_index_constructor_is_closed() -> None:
    with pytest.raises(TypeError, match="builder-minted"):
        indexer.PackedObjectBoundaryIndex(  # type: ignore[call-arg]
            object(),
            object_index=0,
            closure_object=object(),
            closure_snapshot=object(),
            closure_state=(),
            held_bytes=b"",
            packed_rows=b"",
            spool_sha256="0" * 64,
            spool_byte_count=1,
            deadline_monotonic=None,
        )


def test_injected_executor_cannot_mint_immutable_tool_provenance() -> None:
    startup_tests = pytest.importorskip("test_forward_edge_startup_relocations")
    source = resolve_startup_relocations(startup_tests._pinned_startup())
    manifest, _held = source.require_held_closure()
    calls = 0

    def fake_spool_executor(*_args: object, **_kwargs: object) -> object:
        nonlocal calls
        calls += 1
        raise AssertionError("injected executor must not run")

    contract = indexer.StreamingIndexContract(
        runner.RunnerContract(manifest.image_sha256, TOOLS, 10)
    )
    with pytest.raises(TypeError, match="production executor"):
        indexer.build_held_closure_boundary_index(
            source,
            contract=contract,
            docker_prefix=("/usr/bin/docker",),
            _spool_executor=fake_spool_executor,
        )
    assert calls == 0


def _private_closure_index(tmp_path: Path):
    startup_tests = pytest.importorskip("test_forward_edge_startup_relocations")
    source = resolve_startup_relocations(startup_tests._pinned_startup())
    manifest, held = source.require_held_closure()
    indexes = []
    deadline = time.monotonic() + 10
    for ordinal, (closure_object, raw) in enumerate(zip(manifest.objects, held)):
        selected: tuple[int, int] | None = None
        for segment in closure_object.executable_segments:
            offset = raw.find(
                b"\x90", segment.file_offset, segment.file_offset + segment.file_size
            )
            if offset >= 0:
                selected = (
                    segment.virtual_address + offset - segment.file_offset,
                    offset,
                )
                break
        if selected is None:
            pytest.skip("pinned closure object has no single-byte NOP")
        address, _offset = selected
        transcript = _transcript(
            f"  {address:x}: 90                            nop".encode("ascii")
        )
        fd = _spool(tmp_path, transcript)
        try:
            indexes.append(indexer._build_packed_object_boundary_index(
                object_index=ordinal,
                closure_object=closure_object,
                held_bytes=raw,
                spool_fd=fd,
                spool_byte_count=len(transcript),
                spool_sha256=hashlib.sha256(transcript).hexdigest(),
                deadline_monotonic=deadline,
            ))
        finally:
            os.close(fd)
    contract = indexer.StreamingIndexContract(
        runner.RunnerContract(manifest.image_sha256, TOOLS, 10)
    )
    result = indexer.HeldClosureBoundaryIndex(
        indexer._TOKEN,
        source,
        manifest,
        held,
        tuple(indexes),
        contract,
        None,
        deadline,
    )
    return source, result


def test_closure_index_rejects_stale_source_and_serialization(
    tmp_path: Path,
) -> None:
    source, result = _private_closure_index(tmp_path)
    assert result.immutable_tool_provenance_bound is False
    with pytest.raises(TypeError, match="serialized"):
        pickle.dumps(result)
    object.__setattr__(source, "verifier_authority", True)
    with pytest.raises(Exception, match="provenance|flags|stale"):
        result.canonical_bytes()


def test_closure_digest_binds_the_complete_streaming_contract(
    tmp_path: Path,
) -> None:
    source, first = _private_closure_index(tmp_path)
    manifest, held = source.require_held_closure()
    changed_contract = indexer.StreamingIndexContract(
        runner.RunnerContract(manifest.image_sha256, TOOLS, 11),
        shared_timeout_seconds=121,
    )
    second = indexer.HeldClosureBoundaryIndex(
        indexer._TOKEN,
        source,
        manifest,
        held,
        first.object_indexes,
        changed_contract,
        None,
        time.monotonic() + 5,
    )
    assert first.streaming_contract_sha256 != second.streaming_contract_sha256
    assert first.digest() != second.digest()


def test_direct_construction_without_registered_evidence_cannot_elevate(
    tmp_path: Path,
) -> None:
    source, closure = _private_closure_index(tmp_path)
    manifest, _held = source.require_held_closure()
    item = closure.object_indexes[0]
    command = runner._docker_command(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_0123456789abcdef01234567",
        "/tmp/final.elf",
        closure._contract.runner.image_sha256,
        manifest.objects[0].sha256,
        (
            "/usr/bin/objdump", "-d", "-w", "-M", "intel",
            "--show-raw-insn", "--disassemble-zeroes", runner._CONTAINER_ELF,
        ),
    )
    forged_result = runner.SpooledCommandResult(
        0,
        item.spool_sha256,
        hashlib.sha256(b"").hexdigest(),
        item.spool_byte_count,
        0,
        1,
        1,
        2,
        2,
        stdout_complete=True,
        stderr_complete=True,
    )
    forged_absence = runner._ContainerAbsenceReceipt(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_0123456789abcdef01234567",
    )
    assert not hasattr(indexer, "_RECEIPT_TOKEN")
    assert not hasattr(runner, "_register_production_spooled_result")
    assert not hasattr(runner, "_register_absence_receipt")
    with pytest.raises(ValueError, match="receipt inputs"):
        indexer._ImmutableToolReceipt(
            item,
            manifest.objects[0],
            closure._contract,
            closure._contract_state,
            forged_result,
            command,
            forged_absence,
        )


def test_closure_index_rejects_index_splice_and_contract_rewrite(
    tmp_path: Path,
) -> None:
    _source, result = _private_closure_index(tmp_path)
    object.__setattr__(result, "object_indexes", list(result.object_indexes))
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="lineage|stale"):
        result.canonical_bytes()

    _source, result = _private_closure_index(tmp_path)
    rewritten_tools = ToolVersions(
        readelf="GNU readelf 2.43",
        objdump="GNU objdump 2.43",
        nm="GNU nm 2.43",
    )
    object.__setattr__(result._contract.runner, "tool_versions", rewritten_tools)
    rewritten_digest = hashlib.sha256(
        b'["GNU readelf 2.43","GNU objdump 2.43","GNU nm 2.43"]'
    ).hexdigest()
    object.__setattr__(result, "tool_versions_sha256", rewritten_digest)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="lineage|stale"):
        result.canonical_bytes()


def test_contract_rejects_impossible_five_object_aggregate_before_mint(
    tmp_path: Path,
) -> None:
    source, _result = _private_closure_index(tmp_path)
    manifest, held = source.require_held_closure()
    assert len(manifest.objects) == len(held) == 5
    with pytest.raises(ValueError, match="five nonempty indexes"):
        indexer.StreamingIndexContract(
            runner.RunnerContract(manifest.image_sha256, TOOLS, 10),
            max_rows_per_object=1,
            max_total_rows=4,
        )


def test_failed_version_container_cleanup_never_publishes_cache(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = "sha256:" + "7" * 64
    contract = runner.RunnerContract(image, TOOLS, 10)
    docker_prefix = ("/usr/bin/docker",)
    cache_key = ((os.path.realpath(docker_prefix[0]),), image)

    def fake_executor(
        _command: tuple[str, ...],
        *,
        stdout_fd: int,
        stderr_fd: int,
        **_kwargs: object,
    ) -> runner.SpooledCommandResult:
        os.pwrite(stdout_fd, VERSION_OUTPUT, 0)
        stdout = os.fstat(stdout_fd)
        stderr = os.fstat(stderr_fd)
        return runner.SpooledCommandResult(
            0,
            hashlib.sha256(VERSION_OUTPUT).hexdigest(),
            hashlib.sha256(b"").hexdigest(),
            len(VERSION_OUTPUT),
            0,
            stdout.st_dev,
            stdout.st_ino,
            stderr.st_dev,
            stderr.st_ino,
            stdout_complete=True,
            stderr_complete=True,
        )

    with runner._VERSION_CACHE_LOCK:
        runner._VERIFIED_VERSION_CONTRACTS.pop(cache_key, None)
    monkeypatch.setattr(runner, "_run_spooled_capped", fake_executor)
    monkeypatch.setattr(runner, "_is_production_spooled_result", lambda *_args: True)
    monkeypatch.setattr(runner, "_cleanup_container_verified", lambda *_args: None)
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="absence"):
        indexer._ensure_tool_versions_spooled(
            directory=str(tmp_path),
            docker_prefix=docker_prefix,
            snapshot_path=str(tmp_path / "unused.elf"),
            elf_sha256="0" * 64,
            contract=contract,
            check=lambda: None,
            cancel_event=None,
            spool_executor=fake_executor,
            stdout_cap_bytes=65_536,
            stderr_cap_bytes=65_536,
            deadline=time.monotonic() + 5,
        )
    with runner._VERSION_CACHE_LOCK:
        assert cache_key not in runner._VERIFIED_VERSION_CONTRACTS


def test_owned_fd_cleanup_attempts_every_descriptor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[int] = []
    first_error = OSError("first close failed")

    def close(fd: int) -> None:
        events.append(fd)
        if fd == 10:
            raise first_error

    monkeypatch.setattr(indexer.os, "close", close)

    with pytest.raises(OSError) as raised:
        indexer._close_owned_fds(10, -1, 11, 12)
    assert raised.value is first_error
    assert events == [10, 11, 12]


def test_owned_fd_cleanup_preserves_active_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[int] = []
    primary = KeyboardInterrupt()

    def close(fd: int) -> None:
        events.append(fd)
        if fd in (10, 11):
            raise OSError(f"close {fd} failed")

    monkeypatch.setattr(indexer.os, "close", close)

    try:
        raise primary
    except KeyboardInterrupt as raised:
        indexer._close_owned_fds(10, 11, 12)
        assert raised is primary
    assert events == [10, 11, 12]
    assert primary.__notes__ == [
        "descriptor rollback also failed: OSError('close 10 failed')",
        "descriptor rollback also failed: OSError('close 11 failed')",
    ]


def test_private_spool_rollback_preserves_setup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = set(os.listdir("/proc/self/fd"))
    real_close = os.close
    setup_error = RuntimeError("chmod failed")
    cleanup_error = OSError("spool close failed")

    monkeypatch.setattr(
        indexer.os,
        "fchmod",
        lambda *_args: (_ for _ in ()).throw(setup_error),
    )

    def close_then_fail(fd: int) -> None:
        real_close(fd)
        raise cleanup_error

    monkeypatch.setattr(indexer.os, "close", close_then_fail)

    with pytest.raises(RuntimeError) as raised:
        indexer._private_spool(str(tmp_path), "rollback.spool")
    assert raised.value is setup_error
    assert raised.value.__notes__ == [
        "descriptor rollback also failed: OSError('spool close failed')"
    ]
    assert set(os.listdir("/proc/self/fd")) == before
    assert not (tmp_path / "rollback.spool").exists()


def test_private_spool_retries_setup_interruptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fchmod = os.fchmod
    real_unlink = os.unlink
    real_fstat = os.fstat
    chmod_calls = 0
    unlink_calls = 0
    fstat_calls = 0

    def interrupt_chmod_once(fd: int, mode: int) -> None:
        nonlocal chmod_calls
        chmod_calls += 1
        if chmod_calls == 1:
            raise InterruptedError
        real_fchmod(fd, mode)

    def interrupt_unlink_once(path: str) -> None:
        nonlocal unlink_calls
        unlink_calls += 1
        if unlink_calls == 1:
            raise InterruptedError
        real_unlink(path)

    def interrupt_fstat_once(fd: int) -> os.stat_result:
        nonlocal fstat_calls
        fstat_calls += 1
        if fstat_calls == 1:
            raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(indexer.os, "fchmod", interrupt_chmod_once)
    monkeypatch.setattr(indexer.os, "unlink", interrupt_unlink_once)
    monkeypatch.setattr(indexer.os, "fstat", interrupt_fstat_once)
    fd = indexer._private_spool(str(tmp_path), "interruptions.spool")
    try:
        assert chmod_calls == 2
        assert unlink_calls == 2
        assert fstat_calls == 2
        assert not (tmp_path / "interruptions.spool").exists()
    finally:
        os.close(fd)


def test_private_spool_persistent_setup_interruption_rolls_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = set(os.listdir("/proc/self/fd"))
    calls = 0

    def always_interrupt(_fd: int, _mode: int) -> None:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "fchmod", always_interrupt)
    with pytest.raises(InterruptedError):
        indexer._private_spool(str(tmp_path), "persistent.spool")
    assert calls == 3
    assert set(os.listdir("/proc/self/fd")) == before
    assert not (tmp_path / "persistent.spool").exists()


def test_private_spool_path_rollback_fault_preserves_setup_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "rollback-fault.spool"
    setup_error = RuntimeError("chmod failed")
    real_unlink = os.unlink
    unlink_calls = 0

    monkeypatch.setattr(
        indexer.os,
        "fchmod",
        lambda *_args: (_ for _ in ()).throw(setup_error),
    )

    def interrupt_unlink(_path: str) -> None:
        nonlocal unlink_calls
        unlink_calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "unlink", interrupt_unlink)
    try:
        with pytest.raises(RuntimeError) as raised:
            indexer._private_spool(str(tmp_path), path.name)
        assert raised.value is setup_error
        assert unlink_calls == 3
        assert raised.value.__notes__ == [
            "spool path rollback also failed: InterruptedError()"
        ]
        assert path.exists()
    finally:
        if path.exists():
            real_unlink(path)


def test_spool_pair_stats_retries_whole_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd = indexer._private_spool(str(tmp_path), "pair.stdout")
    stderr_fd = indexer._private_spool(str(tmp_path), "pair.stderr")
    real_fstat = os.fstat
    stdout_calls = 0
    stderr_calls = 0

    def interrupt_stderr_once(fd: int) -> os.stat_result:
        nonlocal stdout_calls, stderr_calls
        if fd == stdout_fd:
            stdout_calls += 1
        elif fd == stderr_fd:
            stderr_calls += 1
            if stderr_calls == 1:
                raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(indexer.os, "fstat", interrupt_stderr_once)
    try:
        stdout_stat, stderr_stat = indexer._spool_pair_stats(
            stdout_fd, stderr_fd
        )
        assert stdout_stat.st_ino != stderr_stat.st_ino
        assert stdout_calls == 2
        assert stderr_calls == 2
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spool_pair_stats_bounds_persistent_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd = indexer._private_spool(str(tmp_path), "persistent.stdout")
    stderr_fd = indexer._private_spool(str(tmp_path), "persistent.stderr")
    real_fstat = os.fstat
    stdout_calls = 0
    stderr_calls = 0

    def interrupt_stderr(fd: int) -> os.stat_result:
        nonlocal stdout_calls, stderr_calls
        if fd == stdout_fd:
            stdout_calls += 1
        elif fd == stderr_fd:
            stderr_calls += 1
            raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(indexer.os, "fstat", interrupt_stderr)
    try:
        with pytest.raises(
            indexer.StreamingBoundaryIndexError, match="became unavailable"
        ):
            indexer._spool_pair_stats(stdout_fd, stderr_fd)
        assert stdout_calls == 3
        assert stderr_calls == 3
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize(
    ("stdout_fd", "stderr_fd"),
    [(2, 4), (4, 2), (4, 4), (True, 4), (4, False)],
)
def test_spool_pair_stats_rejects_invalid_descriptors(
    stdout_fd: int,
    stderr_fd: int,
) -> None:
    with pytest.raises(TypeError, match="distinct exact ints"):
        indexer._spool_pair_stats(stdout_fd, stderr_fd)


def test_exact_spool_reader_handles_interruption_and_short_reads(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b"short-read-fixture"
    fd = _spool(tmp_path, raw)
    real_pread = os.pread
    calls = 0

    def interrupt_then_shorten(
        target_fd: int, byte_count: int, offset: int
    ) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        return real_pread(target_fd, min(byte_count, 3), offset)

    monkeypatch.setattr(indexer.os, "pread", interrupt_then_shorten)
    try:
        assert indexer._read_exact_spool(fd, len(raw)) == raw
        assert calls == 8
    finally:
        os.close(fd)


def test_exact_spool_reader_bounds_persistent_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fd = _spool(tmp_path, b"fixture")
    calls = 0

    def always_interrupt(_fd: int, _count: int, _offset: int) -> bytes:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "pread", always_interrupt)
    try:
        with pytest.raises(
            indexer.StreamingBoundaryIndexError, match="cannot be read"
        ):
            indexer._read_exact_spool(fd, 7)
        assert calls == 3
    finally:
        os.close(fd)


def test_exact_spool_reader_rejects_early_eof_and_growth(tmp_path: Path) -> None:
    fd = _spool(tmp_path, b"fixture")
    try:
        with pytest.raises(indexer.StreamingBoundaryIndexError, match="ended before"):
            indexer._read_exact_spool(fd, 8)
        with pytest.raises(indexer.StreamingBoundaryIndexError, match="grew"):
            indexer._read_exact_spool(fd, 6)
    finally:
        os.close(fd)


@pytest.mark.parametrize(
    ("fd", "byte_count", "error"),
    [
        (2, 0, TypeError),
        (True, 0, TypeError),
        (3, -1, ValueError),
        (3, indexer.MAX_STDOUT_BYTES + 1, ValueError),
        (3, False, ValueError),
    ],
)
def test_exact_spool_reader_rejects_invalid_inputs(
    fd: int,
    byte_count: int,
    error: type[Exception],
) -> None:
    with pytest.raises(error):
        indexer._read_exact_spool(fd, byte_count)


def test_snapshot_writer_finalization_retries_each_syscall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fd = _spool(tmp_path, b"snapshot")
    real_fsync = os.fsync
    real_fchmod = os.fchmod
    fsync_calls = 0
    fchmod_calls = 0

    def interrupt_each_fsync_once(target_fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fsync_calls in (1, 3):
            raise InterruptedError
        real_fsync(target_fd)

    def interrupt_fchmod_once(target_fd: int, mode: int) -> None:
        nonlocal fchmod_calls
        fchmod_calls += 1
        if fchmod_calls == 1:
            raise InterruptedError
        real_fchmod(target_fd, mode)

    monkeypatch.setattr(indexer.os, "fsync", interrupt_each_fsync_once)
    monkeypatch.setattr(indexer.os, "fchmod", interrupt_fchmod_once)
    try:
        indexer._finalize_snapshot_writer(fd)
        assert fsync_calls == 4
        assert fchmod_calls == 2
        assert os.fstat(fd).st_mode & 0o777 == runner._SNAPSHOT_MODE
    finally:
        os.close(fd)


def test_snapshot_writer_finalization_bounds_persistent_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fd = _spool(tmp_path, b"snapshot")
    calls = 0

    def always_interrupt(_fd: int) -> None:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "fsync", always_interrupt)
    try:
        with pytest.raises(
            indexer.StreamingBoundaryIndexError, match="cannot be finalized"
        ):
            indexer._finalize_snapshot_writer(fd)
        assert calls == 3
    finally:
        os.close(fd)


@pytest.mark.parametrize("fd", [2, True])
def test_snapshot_writer_finalization_rejects_invalid_fd(fd: int) -> None:
    with pytest.raises(TypeError, match="exact int"):
        indexer._finalize_snapshot_writer(fd)


def test_spool_duplicate_rollback_preserves_binding_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "caller.spool")
    before = set(os.listdir("/proc/self/fd"))
    real_close = os.close
    binding_error = RuntimeError("inheritable failed")
    cleanup_error = OSError("held close failed")

    monkeypatch.setattr(
        indexer.os,
        "set_inheritable",
        lambda *_args: (_ for _ in ()).throw(binding_error),
    )

    def close_then_fail(fd: int) -> None:
        real_close(fd)
        raise cleanup_error

    monkeypatch.setattr(indexer.os, "close", close_then_fail)
    try:
        with pytest.raises(RuntimeError) as raised:
            indexer._spool_binding(caller_fd, 0)
        assert raised.value is binding_error
        assert raised.value.__notes__ == [
            "descriptor rollback also failed: OSError('held close failed')"
        ]
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        real_close(caller_fd)


def test_spool_binding_retries_whole_caller_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "snapshot.spool")
    real_fstat = os.fstat
    calls = 0

    def interrupt_caller_once(fd: int) -> os.stat_result:
        nonlocal calls
        if fd == caller_fd:
            calls += 1
            if calls == 1:
                raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(indexer.os, "fstat", interrupt_caller_once)
    held_fd = -1
    try:
        held_fd, _identity, _offset = indexer._spool_binding(caller_fd, 0)
        assert calls == 2
    finally:
        indexer._close_owned_fds(held_fd, caller_fd)


def test_spool_binding_retries_duplicate_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "duplicate.spool")
    real_dup = os.dup
    calls = 0

    def interrupt_once(fd: int) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        return real_dup(fd)

    monkeypatch.setattr(indexer.os, "dup", interrupt_once)
    held_fd = -1
    try:
        held_fd, _identity, _offset = indexer._spool_binding(caller_fd, 0)
        assert calls == 2
    finally:
        indexer._close_owned_fds(held_fd, caller_fd)


def test_spool_binding_retries_held_setup_interruptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "held.spool")
    real_set_inheritable = os.set_inheritable
    real_fstat = os.fstat
    held_fd = -1
    inheritable_calls = 0
    held_fstat_calls = 0

    def interrupt_inheritable_once(fd: int, inheritable: bool) -> None:
        nonlocal inheritable_calls
        inheritable_calls += 1
        if inheritable_calls == 1:
            raise InterruptedError
        real_set_inheritable(fd, inheritable)

    def interrupt_held_fstat_once(fd: int) -> os.stat_result:
        nonlocal held_fstat_calls
        if fd != caller_fd:
            held_fstat_calls += 1
            if held_fstat_calls == 1:
                raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(indexer.os, "set_inheritable", interrupt_inheritable_once)
    monkeypatch.setattr(indexer.os, "fstat", interrupt_held_fstat_once)
    try:
        held_fd, _identity, _offset = indexer._spool_binding(caller_fd, 0)
        assert inheritable_calls == 2
        assert held_fstat_calls == 2
    finally:
        indexer._close_owned_fds(held_fd, caller_fd)


def test_spool_binding_persistent_snapshot_interruption_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "persistent-snapshot.spool")
    calls = 0

    def always_interrupt(_fd: int) -> os.stat_result:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "fstat", always_interrupt)
    try:
        with pytest.raises(indexer.StreamingBoundaryIndexError, match="unavailable"):
            indexer._spool_binding(caller_fd, 0)
        assert calls == 3
    finally:
        os.close(caller_fd)


def test_spool_binding_persistent_held_interruption_closes_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    caller_fd = indexer._private_spool(str(tmp_path), "persistent-held.spool")
    before = set(os.listdir("/proc/self/fd"))
    calls = 0

    def always_interrupt(_fd: int, _inheritable: bool) -> None:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(indexer.os, "set_inheritable", always_interrupt)
    try:
        with pytest.raises(InterruptedError):
            indexer._spool_binding(caller_fd, 0)
        assert calls == 3
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(caller_fd)


def test_final_spool_attestation_retries_whole_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fstat = os.fstat
    caller_fd = -1
    caller_calls = 0
    held_calls = 0

    def interrupt_final_caller_once(fd: int) -> os.stat_result:
        nonlocal caller_calls, held_calls
        if fd == caller_fd:
            caller_calls += 1
            if caller_calls == 2:
                raise InterruptedError
        else:
            held_calls += 1
        return real_fstat(fd)

    closure_object, held = _object_and_bytes()
    transcript = _transcript(*ROWS)
    caller_fd = _spool(tmp_path, transcript)
    monkeypatch.setattr(indexer.os, "fstat", interrupt_final_caller_once)
    try:
        result = indexer.build_packed_object_boundary_index(
            object_index=0,
            closure_object=closure_object,
            held_bytes=held,
            spool_fd=caller_fd,
            spool_byte_count=len(transcript),
            spool_sha256=hashlib.sha256(transcript).hexdigest(),
        )
        assert result.row_count == 3
        assert caller_calls == 3
        assert held_calls == 3
    finally:
        os.close(caller_fd)


def test_final_spool_attestation_persistent_interruption_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_fstat = os.fstat
    caller_fd = -1
    caller_calls = 0

    def interrupt_final_caller(fd: int) -> os.stat_result:
        nonlocal caller_calls
        if fd == caller_fd:
            caller_calls += 1
            if caller_calls >= 2:
                raise InterruptedError
        return real_fstat(fd)

    closure_object, held = _object_and_bytes()
    transcript = _transcript(*ROWS)
    caller_fd = _spool(tmp_path, transcript)
    monkeypatch.setattr(indexer.os, "fstat", interrupt_final_caller)
    try:
        with pytest.raises(
            indexer.StreamingBoundaryIndexError, match="became unavailable"
        ):
            indexer.build_packed_object_boundary_index(
                object_index=0,
                closure_object=closure_object,
                held_bytes=held,
                spool_fd=caller_fd,
                spool_byte_count=len(transcript),
                spool_sha256=hashlib.sha256(transcript).hexdigest(),
            )
        assert caller_calls == 4
    finally:
        os.close(caller_fd)


@pytest.mark.parametrize("persistent", [False, True])
def test_final_spool_growth_probe_retries_interruptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    persistent: bool,
) -> None:
    real_pread = os.pread
    transcript = _transcript(*ROWS)
    probe_calls = 0

    def interrupt_growth_probe(
        fd: int, byte_count: int, offset: int
    ) -> bytes:
        nonlocal probe_calls
        if byte_count == 1 and offset == len(transcript):
            probe_calls += 1
            if persistent or probe_calls == 1:
                raise InterruptedError
        return real_pread(fd, byte_count, offset)

    monkeypatch.setattr(indexer.os, "pread", interrupt_growth_probe)
    if persistent:
        with pytest.raises(
            indexer.StreamingBoundaryIndexError, match="growth probe failed"
        ):
            _build(tmp_path, transcript)
        assert probe_calls == 3
    else:
        assert _build(tmp_path, transcript).row_count == 3
        assert probe_calls == 2


def test_version_cleanup_interrupt_still_closes_spool_fds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = "sha256:" + "7" * 64
    contract = runner.RunnerContract(image, TOOLS, 10)
    docker_prefix = ("/usr/bin/docker",)
    cache_key = ((os.path.realpath(docker_prefix[0]),), image)
    before = set(os.listdir("/proc/self/fd"))

    def fake_executor(
        _command: tuple[str, ...],
        *,
        stdout_fd: int,
        stderr_fd: int,
        **_kwargs: object,
    ) -> runner.SpooledCommandResult:
        os.pwrite(stdout_fd, VERSION_OUTPUT, 0)
        stdout = os.fstat(stdout_fd)
        stderr = os.fstat(stderr_fd)
        return runner.SpooledCommandResult(
            0,
            hashlib.sha256(VERSION_OUTPUT).hexdigest(),
            hashlib.sha256(b"").hexdigest(),
            len(VERSION_OUTPUT),
            0,
            stdout.st_dev,
            stdout.st_ino,
            stderr.st_dev,
            stderr.st_ino,
            stdout_complete=True,
            stderr_complete=True,
        )

    with runner._VERSION_CACHE_LOCK:
        runner._VERIFIED_VERSION_CONTRACTS.pop(cache_key, None)
    monkeypatch.setattr(runner, "_is_production_spooled_result", lambda *_args: True)
    monkeypatch.setattr(
        runner,
        "_cleanup_container_verified",
        lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    with pytest.raises(KeyboardInterrupt):
        indexer._ensure_tool_versions_spooled(
            directory=str(tmp_path),
            docker_prefix=docker_prefix,
            snapshot_path=str(tmp_path / "unused.elf"),
            elf_sha256="0" * 64,
            contract=contract,
            check=lambda: None,
            cancel_event=None,
            spool_executor=fake_executor,
            stdout_cap_bytes=65_536,
            stderr_cap_bytes=65_536,
            deadline=time.monotonic() + 5,
        )
    assert set(os.listdir("/proc/self/fd")) == before


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit five-object immutable-Docker streaming-index check",
)
def test_live_production_path_mints_receipt_backed_five_object_closure() -> None:
    docker = shutil.which("docker")
    if docker is None:
        pytest.skip("Docker is required")
    startup_tests = pytest.importorskip("test_forward_edge_startup_relocations")
    source = resolve_startup_relocations(startup_tests._pinned_startup())
    manifest, _held = source.require_held_closure()
    inspected = subprocess.run(
        [docker, "image", "inspect", "--format={{.Id}}", manifest.image_sha256],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if inspected.returncode != 0 or inspected.stdout.strip() != manifest.image_sha256:
        pytest.skip("immutable verifier image is unavailable")
    result = indexer.build_held_closure_boundary_index(
        source,
        contract=indexer.StreamingIndexContract(
            runner.RunnerContract(manifest.image_sha256, TOOLS, 10),
        ),
        docker_prefix=(docker,),
    )
    assert len(result.object_indexes) == len(result._tool_receipts or ()) == 5
    assert result.immutable_tool_provenance_bound is True
    assert all(
        receipt.valid_for(
            item,
            closure_object,
            result._contract,
            result._contract_state,
        )
        for receipt, item, closure_object in zip(
            result._tool_receipts or (),
            result.object_indexes,
            manifest.objects,
        )
    )
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.test_evolution_authority is False
