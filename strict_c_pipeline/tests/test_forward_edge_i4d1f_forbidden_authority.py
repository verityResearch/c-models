from __future__ import annotations

from dataclasses import fields
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle

import pytest

from src.verification import forward_edge_i4d1f_forbidden_authority as POLICY


REPORT = (
    Path(__file__).resolve().parents[2]
    / "docs/reports/forward_edge_confined_history_same_carrier_i4d1f_20260720.json"
)


def canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def artifact_document() -> dict[str, object]:
    return json.loads(POLICY._ARTIFACT.read_bytes())


def write_canonical(path: Path, document: object) -> None:
    path.write_bytes(canonical(document) + b"\n")


def test_pinned_artifact_loads_exact_prior_report_exclusions() -> None:
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    report_raw = REPORT.read_bytes()
    derived = POLICY.derive_i4d1f_forbidden_digest_rows(report_raw)

    assert hashlib.sha256(report_raw).hexdigest() == POLICY.SOURCE_REPORT_RAW_SHA256
    assert source.forbidden_digest_rows == derived
    assert len(source.forbidden_digest_rows) == 33
    assert len(source.forbidden_authority_source_sha256s) == 36
    assert source.forbidden_authority_source_sha256s == tuple(
        sorted(set(source.forbidden_authority_source_sha256s))
    )
    assert {
        POLICY.SOURCE_REPORT_RAW_SHA256,
        POLICY.ARTIFACT_SHA256,
        POLICY.ARTIFACT_RAW_SHA256,
    } <= set(source.forbidden_authority_source_sha256s)
    assert {
        row.sha256 for row in source.forbidden_digest_rows
    } <= set(source.forbidden_authority_source_sha256s)


def test_artifact_has_exact_bytes_and_both_pinned_digests() -> None:
    raw = POLICY._ARTIFACT.read_bytes()
    document = artifact_document()
    assert raw == canonical(document) + b"\n"
    assert hashlib.sha256(raw).hexdigest() == POLICY.ARTIFACT_RAW_SHA256
    assert document["artifact_sha256"] == POLICY.ARTIFACT_SHA256
    assert hashlib.sha256(
        POLICY._DOMAIN + canonical(document["artifact"])
    ).hexdigest() == POLICY.ARTIFACT_SHA256


def test_loader_is_zero_argument_and_retains_narrow_non_authority_flags() -> None:
    assert tuple(
        inspect.signature(
            POLICY.load_phase1d5_i4d1f_forbidden_authority_sources
        ).parameters
    ) == ()
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    assert source.known_i4d1f_forbidden_source_set_bound is True
    assert source.coverage_derivation_absence_proven is False
    assert source.non_authoritative is True
    assert source.live_collector_provenance_bound is False
    assert source.gap_free_history is False
    assert source.confinement_complete is False
    assert source.verifier_authority is False
    assert source.rollout_authority is False
    assert source.test_evolution_authority is False


def test_source_ids_are_exact_complete_and_unique() -> None:
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    assert tuple(row.source_id for row in source.forbidden_digest_rows) == POLICY._SOURCE_IDS
    assert len(POLICY._SOURCE_IDS) == 33
    assert len(set(POLICY._SOURCE_IDS)) == 33
    assert len({row.sha256 for row in source.forbidden_digest_rows}) == 33


def test_source_cannot_be_caller_minted_or_pickled() -> None:
    with pytest.raises(TypeError, match="loader-minted"):
        POLICY.I4D1FForbiddenAuthoritySources(object(), raw=b"{}", rows=())
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    with pytest.raises(TypeError, match="serialized as authority"):
        pickle.dumps(source)


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("artifact_sha256", "0" * 64),
        ("source_commit", "0" * 40),
        ("forbidden_digest_rows", ()),
        ("forbidden_authority_source_sha256s", ()),
        ("known_i4d1f_forbidden_source_set_bound", False),
        ("coverage_derivation_absence_proven", True),
        ("non_authoritative", False),
        ("verifier_authority", True),
        ("_raw", b"{}"),
    ),
)
def test_public_and_retained_mutation_fails_closed(name: str, value: object) -> None:
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    object.__setattr__(source, name, value)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError):
        source.canonical_payload()


def test_full_field_morph_does_not_transfer_mint_identity() -> None:
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    replacement = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    for definition in fields(source):
        object.__setattr__(source, definition.name, getattr(replacement, definition.name))
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="provenance"):
        source.canonical_payload()


def test_canonical_payload_binds_effective_set_and_exact_boundaries() -> None:
    source = POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()
    payload = source.canonical_payload()
    assert payload["effective_forbidden_authority_source_sha256s"] == list(
        source.forbidden_authority_source_sha256s
    )
    assert payload["known_i4d1f_forbidden_source_set_bound"] is True
    assert payload["coverage_derivation_absence_proven"] is False
    assert payload["non_authoritative"] is True
    assert hashlib.sha256(source.canonical_bytes()).hexdigest()


@pytest.mark.parametrize(
    "mutation",
    (
        "missing_row",
        "extra_row",
        "reordered_rows",
        "duplicate_digest",
        "changed_digest",
        "changed_commit",
        "changed_report_root",
        "unknown_outer_key",
        "unknown_inner_key",
    ),
)
def test_rehashed_artifact_content_forgery_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    document = artifact_document()
    artifact = document["artifact"]
    rows = artifact["forbidden_digest_rows"]
    if mutation == "missing_row":
        rows.pop()
    elif mutation == "extra_row":
        rows.append(dict(rows[-1]))
    elif mutation == "reordered_rows":
        rows.reverse()
    elif mutation == "duplicate_digest":
        rows[1]["sha256"] = rows[0]["sha256"]
    elif mutation == "changed_digest":
        rows[0]["sha256"] = "0" * 64
    elif mutation == "changed_commit":
        artifact["source_commit"] = "0" * 40
    elif mutation == "changed_report_root":
        artifact["source_report_raw_sha256"] = "0" * 64
    elif mutation == "unknown_outer_key":
        document["extra"] = False
    elif mutation == "unknown_inner_key":
        artifact["extra"] = False
    document["artifact_sha256"] = hashlib.sha256(
        POLICY._DOMAIN + canonical(artifact)
    ).hexdigest()
    forged = tmp_path / "forged.json"
    write_canonical(forged, document)
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


@pytest.mark.parametrize(
    "raw",
    (
        b'[{"artifact":{}}]\n',
        b'{"artifact":{},"artifact":{},"artifact_sha256":"' + b"0" * 64 + b'"}\n',
        b'{"artifact":{"value":NaN},"artifact_sha256":"' + b"0" * 64 + b'"}\n',
        b"[" * 10_000 + b"]" * 10_000,
    ),
)
def test_strict_json_hostile_shapes_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: bytes,
) -> None:
    forged = tmp_path / "hostile.json"
    forged.write_bytes(raw)
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_noncanonical_whitespace_fails_before_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    forged = tmp_path / "spaced.json"
    forged.write_text(json.dumps(artifact_document(), indent=2), encoding="ascii")
    monkeypatch.setattr(POLICY, "_ARTIFACT", forged)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="canonical|digest"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_symlink_fifo_empty_and_oversize_artifacts_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target.json"
    target.write_bytes(POLICY._ARTIFACT.read_bytes())
    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(target)
    monkeypatch.setattr(POLICY, "_ARTIFACT", symlink)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="unavailable"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    monkeypatch.setattr(POLICY, "_ARTIFACT", fifo)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="regular file"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()

    for name, raw in (("empty", b""), ("oversize", b"x" * (POLICY._MAX_ARTIFACT_BYTES + 1))):
        path = tmp_path / name
        path.write_bytes(raw)
        monkeypatch.setattr(POLICY, "_ARTIFACT", path)
        with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="regular file"):
            POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_parent_symlink_traversal_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = tmp_path / "real"
    real.mkdir()
    artifact = real / "artifact.json"
    artifact.write_bytes(POLICY._ARTIFACT.read_bytes())
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(POLICY, "_ARTIFACT", linked / artifact.name)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="symlink traversal"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_missing_no_follow_support_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(POLICY.os, "O_NOFOLLOW")
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="no-follow"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_short_descriptor_read_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(POLICY._ARTIFACT.read_bytes())
    monkeypatch.setattr(POLICY, "_ARTIFACT", artifact)
    monkeypatch.setattr(POLICY.os, "read", lambda _fd, _size: b"")
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="changed"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_descriptor_metadata_race_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(POLICY._ARTIFACT.read_bytes())
    monkeypatch.setattr(POLICY, "_ARTIFACT", artifact)
    original_read = POLICY.os.read
    changed = False

    def racing_read(fd: int, size: int) -> bytes:
        nonlocal changed
        result = original_read(fd, size)
        if result and not changed:
            changed = True
            current = artifact.stat().st_mtime_ns
            os.utime(artifact, ns=(current + 1_000_000, current + 1_000_000))
        return result

    monkeypatch.setattr(POLICY.os, "read", racing_read)
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="changed"):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


def test_descriptor_path_replacement_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = tmp_path / "artifact.json"
    artifact.write_bytes(POLICY._ARTIFACT.read_bytes())
    replacement = tmp_path / "replacement.json"
    replacement.write_bytes(b"replacement")
    monkeypatch.setattr(POLICY, "_ARTIFACT", artifact)
    original_read = POLICY.os.read
    replaced = False

    def replacing_read(fd: int, size: int) -> bytes:
        nonlocal replaced
        result = original_read(fd, size)
        if result and not replaced:
            replaced = True
            os.replace(replacement, artifact)
        return result

    monkeypatch.setattr(POLICY.os, "read", replacing_read)
    with pytest.raises(
        POLICY.I4D1FForbiddenAuthorityError,
        match="changed",
    ):
        POLICY.load_phase1d5_i4d1f_forbidden_authority_sources()


@pytest.mark.parametrize(
    ("path", "value"),
    (
        (("unexpected",), False),
        (("history_sources", 0, "unexpected"), "0" * 64),
        (("coverage", "new_sha256"), "0" * 64),
        (("saved_carrier", "published_before_binding"), False),
        (("replay_summary", "decoder_gap_count"), 1),
        (("boundaries", "verifier_authority"), True),
    ),
)
def test_report_shape_digest_addition_and_boundary_drift_fail_closed(
    path: tuple[object, ...], value: object
) -> None:
    document = json.loads(REPORT.read_bytes())
    target: object = document
    for item in path[:-1]:
        target = target[item]
    target[path[-1]] = value
    raw = json.dumps(document).encode("ascii")
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError):
        POLICY.derive_i4d1f_forbidden_digest_rows(raw)


def test_report_missing_reordered_or_duplicate_digest_fails_closed() -> None:
    document = json.loads(REPORT.read_bytes())
    document["history_sources"].pop()
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="history"):
        POLICY.derive_i4d1f_forbidden_digest_rows(canonical(document))

    document = json.loads(REPORT.read_bytes())
    document["history_sources"][1]["plan_sha256"] = document["history_sources"][0]["plan_sha256"]
    with pytest.raises(POLICY.I4D1FForbiddenAuthorityError, match="unique|incomplete|canonical|coverage"):
        POLICY.derive_i4d1f_forbidden_digest_rows(canonical(document))


def test_report_duplicate_key_nonfinite_nonobject_and_oversize_fail_closed() -> None:
    hostile = (
        b'{"schema":"x","schema":"y"}',
        b'{"value":Infinity}',
        b"[]",
        b"{" + b" " * POLICY._MAX_REPORT_BYTES + b"}",
    )
    for raw in hostile:
        with pytest.raises(POLICY.I4D1FForbiddenAuthorityError):
            POLICY.derive_i4d1f_forbidden_digest_rows(raw)
