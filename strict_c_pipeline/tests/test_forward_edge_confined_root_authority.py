from __future__ import annotations

import ast
from dataclasses import fields
import hashlib
import inspect
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess

import pytest

from src.verification import forward_edge_confined_root_authority as ROOTS
from src.verification.forward_edge_live_decoder import (
    derive_complete_graph_root_authority_pin,
)
from src.verification.forward_edge_live_object_policy import (
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_startup_relocations import (
    resolve_startup_relocations,
)
from src.verification.forward_edge_startup_roots import extract_startup_roots


REPO = Path(__file__).resolve().parents[2]
FIXTURE_SCRIPT = REPO / "scripts/audits/forward_edge_f6_phase1d1_probe.py"


def canonical(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("ascii")


def artifact_document() -> dict[str, object]:
    return json.loads(ROOTS._ARTIFACT.read_bytes())


def test_exact_artifact_loads_fourteen_roots_across_five_objects() -> None:
    source = ROOTS.load_phase1d5_confined_root_authority()
    assert len(source.roots) == ROOTS.ROOT_COUNT == 14
    assert len(source.root_entries) == 14
    assert tuple(sorted(row.target for row in source.roots)) == source.root_entries
    histogram = tuple(
        sum(entry.object_index == index for entry in source.root_entries)
        for index in range(5)
    )
    assert histogram == (6, 1, 2, 2, 3)
    assert source.root_authority_source_sha256 == source.artifact_sha256
    assert source.root_authority_sha256 == derive_complete_graph_root_authority_pin(
        authority_source_sha256=source.artifact_sha256,
        root_entries=source.root_entries,
    )


def test_artifact_semantic_and_raw_hashes_are_exact() -> None:
    raw = ROOTS._ARTIFACT.read_bytes()
    document = artifact_document()
    assert raw == canonical(document) + b"\n"
    assert hashlib.sha256(raw).hexdigest() == ROOTS.ARTIFACT_RAW_SHA256
    assert document["artifact_sha256"] == ROOTS.ARTIFACT_SHA256
    assert hashlib.sha256(
        ROOTS._DOMAIN + canonical(document["artifact"])
    ).hexdigest() == ROOTS.ARTIFACT_SHA256


def test_loader_is_zero_argument_and_authority_flags_stay_false() -> None:
    assert tuple(
        inspect.signature(ROOTS.load_phase1d5_confined_root_authority).parameters
    ) == ()
    with pytest.raises(TypeError):
        ROOTS.load_phase1d5_confined_root_authority(  # type: ignore[call-arg]
            ROOTS._ARTIFACT
        )
    source = ROOTS.load_phase1d5_confined_root_authority()
    assert source.exact_confined_startup_roots_bound is True
    assert source.non_authoritative is True
    assert source.live_collector_provenance_bound is False
    assert source.gap_free_history is False
    assert source.confinement_complete is False
    assert source.verifier_authority is False
    assert source.rollout_authority is False
    assert source.test_evolution_authority is False


def test_module_has_no_i4d1f_dependency() -> None:
    source = Path(ROOTS.__file__).read_text(encoding="utf-8")
    assert "i4d1f" not in source.lower()


def _fixture_literals() -> tuple[str, tuple[str, ...]]:
    tree = ast.parse(FIXTURE_SCRIPT.read_text(encoding="utf-8"))
    values: dict[str, object] = {}
    for node in tree.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"_CONFINED_APP_SOURCE", "_APP_FLAGS"}
        ):
            values[node.targets[0].id] = ast.literal_eval(node.value)
    source = values.get("_CONFINED_APP_SOURCE")
    flags = values.get("_APP_FLAGS")
    if type(source) is not str or type(flags) is not tuple:
        pytest.skip("canonical confined fixture source or flags are unavailable")
    return source, flags


def test_live_local_exact_fixture_reconstructs_every_artifact_row(
    tmp_path: Path,
) -> None:
    compiler = shutil.which("gcc")
    if compiler is None:
        pytest.skip("GCC is unavailable")
    fixture_source, flags = _fixture_literals()
    policy = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    manifest = policy.manifest
    source_path = tmp_path / "phase1d5_confined.c"
    app_path = tmp_path / "app"
    source_path.write_text(fixture_source, encoding="ascii")
    os.utime(source_path, (0, 0), follow_symlinks=False)
    completed = subprocess.run(
        [compiler, *flags, source_path.name, "-o", app_path.name],
        cwd=tmp_path,
        env={**os.environ, "SOURCE_DATE_EPOCH": "0", "TZ": "UTC"},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=30,
        check=False,
    )
    if completed.returncode != 0:
        pytest.skip("canonical confined fixture cannot compile on this host")
    try:
        held = (app_path.read_bytes(),) + tuple(
            Path(item.canonical_path).read_bytes()
            for item in manifest.objects[1:]
        )
    except OSError:
        pytest.skip("matching host closure bytes are unavailable")
    if any(
        len(raw) != expected.size
        or hashlib.sha256(raw).hexdigest() != expected.sha256
        for raw, expected in zip(held, manifest.objects, strict=True)
    ):
        pytest.skip("current host objects differ from the pinned closure")
    d8i0 = extract_startup_roots(manifest, held)
    d8i1 = resolve_startup_relocations(d8i0)
    assert d8i0.digest() == ROOTS.D8I0_SHA256
    assert d8i1.digest() == ROOTS.D8I1_SHA256
    loaded = ROOTS.load_phase1d5_confined_root_authority()
    assert tuple(
        row.resolved_root_canonical_row for row in loaded.roots
    ) == tuple(ROOTS._freeze(row.canonical_payload()) for row in d8i1.roots)


def test_source_cannot_be_caller_minted_or_pickled() -> None:
    with pytest.raises(TypeError, match="loader-minted"):
        ROOTS.ConfinedRootAuthority(object(), raw=b"{}", roots=())
    with pytest.raises(TypeError, match="serialized as authority"):
        pickle.dumps(ROOTS.load_phase1d5_confined_root_authority())


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("artifact_sha256", "0" * 64),
        ("d8i0_sha256", "0" * 64),
        ("roots", ()),
        ("root_entries", ()),
        ("root_authority_sha256", "0" * 64),
        ("exact_confined_startup_roots_bound", False),
        ("non_authoritative", False),
        ("verifier_authority", True),
        ("_raw", b"{}"),
    ),
)
def test_public_and_retained_mutation_fails_closed(name: str, value: object) -> None:
    source = ROOTS.load_phase1d5_confined_root_authority()
    object.__setattr__(source, name, value)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError):
        source.canonical_payload()


def test_full_field_morph_does_not_transfer_external_mint() -> None:
    source = ROOTS.load_phase1d5_confined_root_authority()
    replacement = ROOTS.load_phase1d5_confined_root_authority()
    for definition in fields(source):
        object.__setattr__(
            source, definition.name, getattr(replacement, definition.name)
        )
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="provenance"):
        source.canonical_payload()


@pytest.mark.parametrize(
    "mutation",
    (
        "missing_row",
        "extra_row",
        "changed_target",
        "changed_full_row",
        "changed_row_digest",
        "wrong_d8i0",
        "wrong_d8i1",
        "wrong_closure",
        "unknown_outer",
        "unknown_inner",
    ),
)
def test_rehashed_shape_or_lineage_forgery_fails_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mutation: str,
) -> None:
    document = artifact_document()
    artifact = document["artifact"]
    rows = artifact["roots"]
    if mutation == "missing_row":
        rows.pop()
        artifact["root_count"] = len(rows)
    elif mutation == "extra_row":
        rows.append(dict(rows[-1]))
        artifact["root_count"] = len(rows)
    elif mutation == "changed_target":
        rows[0]["target"][1] += 1
    elif mutation == "changed_full_row":
        rows[0]["resolved_root"][6] += 1
    elif mutation == "changed_row_digest":
        rows[0]["row_sha256"] = "0" * 64
    elif mutation == "wrong_d8i0":
        artifact["d8i0_sha256"] = "0" * 64
    elif mutation == "wrong_d8i1":
        artifact["d8i1_sha256"] = "0" * 64
    elif mutation == "wrong_closure":
        artifact["closure_sha256"] = "0" * 64
    elif mutation == "unknown_outer":
        document["extra"] = False
    elif mutation == "unknown_inner":
        artifact["extra"] = False
    document["artifact_sha256"] = hashlib.sha256(
        ROOTS._DOMAIN + canonical(artifact)
    ).hexdigest()
    forged = tmp_path / "forged.json"
    forged.write_bytes(canonical(document) + b"\n")
    monkeypatch.setattr(ROOTS, "_ARTIFACT", forged)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError):
        ROOTS.load_phase1d5_confined_root_authority()


@pytest.mark.parametrize(
    "raw",
    (
        b"[]\n",
        b'{"artifact":{},"artifact":{},"artifact_sha256":"' + b"0" * 64 + b'"}\n',
        b'{"artifact":{"value":NaN},"artifact_sha256":"' + b"0" * 64 + b'"}\n',
        b"",
    ),
)
def test_hostile_json_shapes_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, raw: bytes
) -> None:
    path = tmp_path / "hostile.json"
    path.write_bytes(raw)
    monkeypatch.setattr(ROOTS, "_ARTIFACT", path)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError):
        ROOTS.load_phase1d5_confined_root_authority()


def test_symlink_fifo_hardlink_and_parent_symlink_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "target.json"
    target.write_bytes(ROOTS._ARTIFACT.read_bytes())
    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(target)
    monkeypatch.setattr(ROOTS, "_ARTIFACT", symlink)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError):
        ROOTS.load_phase1d5_confined_root_authority()

    fifo = tmp_path / "fifo"
    os.mkfifo(fifo)
    monkeypatch.setattr(ROOTS, "_ARTIFACT", fifo)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="regular file"):
        ROOTS.load_phase1d5_confined_root_authority()

    hardlink = tmp_path / "hardlink.json"
    os.link(target, hardlink)
    monkeypatch.setattr(ROOTS, "_ARTIFACT", hardlink)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="regular file"):
        ROOTS.load_phase1d5_confined_root_authority()

    real = tmp_path / "real"
    real.mkdir()
    nested = real / "artifact.json"
    nested.write_bytes(
        ROOTS._ARTIFACT.read_bytes()
        if ROOTS._ARTIFACT.is_file()
        else target.read_bytes()
    )
    linked = tmp_path / "linked"
    linked.symlink_to(real, target_is_directory=True)
    monkeypatch.setattr(ROOTS, "_ARTIFACT", linked / nested.name)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="symlink traversal"):
        ROOTS.load_phase1d5_confined_root_authority()


def test_path_replacement_during_read_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(ROOTS._ARTIFACT.read_bytes())
    monkeypatch.setattr(ROOTS, "_ARTIFACT", path)
    original_read = ROOTS.os.read
    changed = False

    def racing_read(fd: int, size: int) -> bytes:
        nonlocal changed
        result = original_read(fd, size)
        if result and not changed:
            changed = True
            path.rename(tmp_path / "old.json")
            path.write_bytes(b"replacement\n")
        return result

    monkeypatch.setattr(ROOTS.os, "read", racing_read)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="changed"):
        ROOTS.load_phase1d5_confined_root_authority()


def test_path_replacement_after_final_file_fstat_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "artifact.json"
    path.write_bytes(ROOTS._ARTIFACT.read_bytes())
    monkeypatch.setattr(ROOTS, "_ARTIFACT", path)
    original_stat = ROOTS.os.stat
    named_stats = 0

    def racing_stat(value, *args, **kwargs):
        nonlocal named_stats
        if value == path.name and kwargs.get("dir_fd") is not None:
            named_stats += 1
            if named_stats == 2:
                path.rename(tmp_path / "old.json")
                path.write_bytes(b"replacement\n")
        return original_stat(value, *args, **kwargs)

    monkeypatch.setattr(ROOTS.os, "stat", racing_stat)
    with pytest.raises(ROOTS.ConfinedRootAuthorityError, match="changed"):
        ROOTS.load_phase1d5_confined_root_authority()
