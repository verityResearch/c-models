"""Reachability and capacity tests for G6C exact-span planning."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import time

import pytest

from src.verification import forward_edge_reachable_spans as planner
from src.verification import forward_edge_streaming_index as indexer
from src.verification.forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from src.verification.forward_edge_object_closure import (
    ET_EXEC,
    ClosureObject,
    ExecutableLoadSegment,
)


BASE = 0x400000
SOURCE = "a" * 64


def _spool(tmp_path: Path, raw: bytes) -> int:
    path = tmp_path / f"reachable-{time.monotonic_ns()}"
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    os.unlink(path)
    os.pwrite(fd, raw, 0)
    return fd


def _index(tmp_path: Path, *, broken_direct: bool = False):
    raw = bytearray(0x1200)
    code = (
        b"\x90"                    # 400000 nop
        + (b"\x75\x01" if broken_direct else b"\x75\x03")
        + b"\xff\xd0"             # 400003 call rax
        + b"\xc3"                  # 400005 ret
        + b"\x0f\x05"             # 400006 syscall
        + b"\xc3"                  # 400008 ret
        + b"\x00" * 7
        + b"\x90"                  # 400010 unreachable nop
    )
    raw[0x1000:0x1000 + len(code)] = code
    held = bytes(raw)
    closure = ClosureObject(
        "/fixture/app",
        ET_EXEC,
        hashlib.sha256(held).hexdigest(),
        len(held),
        None,
        (),
        (ExecutableLoadSegment(BASE, 0x100, 0x1000, 0x100, 0x1000),),
        "root",
    )
    conditional_target = BASE + (4 if broken_direct else 6)
    transcript = (
        b"/fixture/app: file format elf64-x86-64\n\n"
        b"  400000: 90                            nop\n"
        + (
            f"  400001: 75 {conditional_target - (BASE + 3):02x}"
            f"                         jne    {conditional_target:x}\n"
        ).encode()
        + b"  400003: ff d0                         call   rax\n"
        + b"  400005: c3                            ret\n"
        + b"  400006: 0f 05                         syscall\n"
        + b"  400008: c3                            ret\n"
        + b"  400010: 90                            nop\n"
    )
    fd = _spool(tmp_path, transcript)
    try:
        return indexer.build_packed_object_boundary_index(
            object_index=0,
            closure_object=closure,
            held_bytes=held,
            spool_fd=fd,
            spool_byte_count=len(transcript),
            spool_sha256=hashlib.sha256(transcript).hexdigest(),
        )
    finally:
        os.close(fd)


def _rule(*, target: int = BASE + 6, site: int = BASE + 3) -> IndirectSiteRule:
    location = ObjectRelativeLocation(0, site)
    targets = (ObjectRelativeLocation(0, target),)
    pin = derive_indirect_site_authority_pin(
        authority_source_sha256=SOURCE,
        site=location,
        terminator="call_indirect",
        allowed_targets=targets,
        authority_kind="independent_trusted",
    )
    return IndirectSiteRule(
        location,
        "call_indirect",
        targets,
        "independent_trusted",
        SOURCE,
        pin,
    )


def _derive(tmp_path: Path, rules: tuple[IndirectSiteRule, ...]):
    return planner._derive_components(
        (_index(tmp_path),),
        (ObjectRelativeLocation(0, BASE),),
        rules,
        forbidden_authority_sha256s=frozenset(),
        deadline_monotonic=time.monotonic() + 5,
    )


def test_reachability_emits_only_reached_rows_and_splits_rule_target_entry(
    tmp_path: Path,
) -> None:
    requests, rows, spans = _derive(tmp_path, (_rule(),))

    assert rows == (6,)
    assert spans == (2,)
    assert requests[0].spans == (
        planner.ExactSpan(BASE, BASE + 6),
        planner.ExactSpan(BASE + 6, BASE + 9),
    )
    assert all(span.start_virtual_address != BASE + 0x10 for span in requests[0].spans)


def test_reachable_indirect_without_rule_fails_closed(tmp_path: Path) -> None:
    with pytest.raises(planner.ReachableSpanPlanError, match="lacks one exact rule"):
        _derive(tmp_path, ())


def test_malformed_multi_rule_tuple_fails_with_domain_error(tmp_path: Path) -> None:
    with pytest.raises(planner.ReachableSpanPlanError, match="exact canonical"):
        planner._derive_components(
            (_index(tmp_path),),
            (ObjectRelativeLocation(0, BASE),),
            (object(), object()),  # type: ignore[arg-type]
            forbidden_authority_sha256s=frozenset(),
            deadline_monotonic=time.monotonic() + 5,
        )


def test_rule_target_and_direct_target_must_be_exact_starts(tmp_path: Path) -> None:
    with pytest.raises(planner.ReachableSpanPlanError, match="not a linear-sweep"):
        _derive(tmp_path, (_rule(target=BASE + 7),))
    with pytest.raises(planner.ReachableSpanPlanError, match="not a linear-sweep"):
        planner._derive_components(
            (_index(tmp_path, broken_direct=True),),
            (ObjectRelativeLocation(0, BASE),),
            (_rule(),),
            forbidden_authority_sha256s=frozenset(),
            deadline_monotonic=time.monotonic() + 5,
        )


def test_unreachable_rule_and_index_evidence_collision_reject(tmp_path: Path) -> None:
    extra = _rule(site=BASE + 0x10)
    with pytest.raises(planner.ReachableSpanPlanError, match="unreachable authority"):
        _derive(tmp_path, tuple(sorted((_rule(), extra))))
    with pytest.raises(planner.ReachableSpanPlanError, match="collides"):
        planner._derive_components(
            (_index(tmp_path),),
            (ObjectRelativeLocation(0, BASE),),
            (_rule(),),
            forbidden_authority_sha256s=frozenset({SOURCE}),
            deadline_monotonic=time.monotonic() + 5,
        )


def test_planner_uses_one_validated_packed_snapshot_not_hot_row_revalidation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _index(tmp_path)
    monkeypatch.setattr(
        indexer.PackedObjectBoundaryIndex,
        "row_at",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("planner must binary-search its validated snapshot")
        ),
    )
    requests, rows, _spans = planner._derive_components(
        (item,),
        (ObjectRelativeLocation(0, BASE),),
        (_rule(),),
        forbidden_authority_sha256s=frozenset(),
        deadline_monotonic=time.monotonic() + 5,
    )
    assert rows == (6,)
    assert requests[0].object_index == 0


def test_packed_snapshot_freezes_all_lookup_metadata(tmp_path: Path) -> None:
    item = _index(tmp_path)
    snapshot = item.require_packed_snapshot()
    assert snapshot.object_index == item.object_index
    assert snapshot.canonical_path == item.canonical_path
    assert snapshot.elf_type == item.elf_type
    assert snapshot.elf_sha256 == item.elf_sha256
    assert snapshot.row_count == item.row_count
    assert snapshot.packed_rows is item.packed_rows

    object.__setattr__(item, "canonical_path", "/hostile/replacement")
    assert snapshot.canonical_path == "/fixture/app"
    with pytest.raises(indexer.StreamingBoundaryIndexError, match="stale"):
        item.require_packed_snapshot()


def test_span_capacity_deadline_and_public_constructor_are_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planner, "MAX_SPANS", 1)
    with pytest.raises(planner.ReachableSpanPlanError, match="span count"):
        _derive(tmp_path, (_rule(),))
    monkeypatch.setattr(planner, "MAX_SPANS", 4_096)
    monkeypatch.setattr(planner, "MAX_DECODED_INSTRUCTIONS", 5)
    with pytest.raises(planner.ReachableSpanPlanError, match="graph capacity"):
        _derive(tmp_path, (_rule(),))
    with pytest.raises(planner.ReachableSpanPlanError, match="deadline"):
        planner._derive_components(
            (_index(tmp_path),),
            (ObjectRelativeLocation(0, BASE),),
            (_rule(),),
            forbidden_authority_sha256s=frozenset(),
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(TypeError, match="builder-minted"):
        planner.ReachableSpanPlanningInventory(  # type: ignore[call-arg]
            object(), index=object(), roots=object(), rules=(),
            requests=(), row_counts=(), span_counts=(),
            boundary_index_sha256="0" * 64,
            root_authority_sha256="0" * 64,
            deadline_monotonic=None,
        )
