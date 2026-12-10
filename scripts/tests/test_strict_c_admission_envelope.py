"""Focused contract tests for strict-C admission envelope publication."""

import copy
import json
import multiprocessing
import os
import sys
import threading
import warnings

import pytest


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import strict_c_admission_envelope as envelope
from verified_dataset_io import load_verified_dataset


def _payload(*values):
    return envelope.build_admission_envelope(
        [{"value": value} for value in values],
        {
            "run_contract": {"target": 2, "oracle": "gcc-13"},
            "checkpoint": {"sequence": len(values)},
        },
    )


def _stage_names(directory):
    return [
        path.name
        for path in directory.iterdir()
        if path.name.startswith(envelope._TEMP_PREFIX)
    ]


def _crash_after_staging(path):
    with envelope.admission_destination_transaction(path) as transaction:
        transaction._stage(_payload("orphaned"))
        os._exit(23)


def test_build_embeds_arbitrary_manifest_fields_and_refreshes_digests():
    manifest = {
        "run_contract": {"root_sha256": "a" * 64},
        "checkpoint": {"cursor": 19},
        "extra_policy": ["round-robin-v1", {"require_target": True}],
        "samples_sha256": "0" * 64,
        "envelope_sha256": "0" * 64,
    }
    payload = envelope.build_admission_envelope([{"verified": True}], manifest)
    assert set(payload) == {"schema_version", "admission_manifest", "samples"}
    assert payload["schema_version"] == 2
    assert payload["admission_manifest"]["run_contract"] == manifest["run_contract"]
    assert payload["admission_manifest"]["checkpoint"] == manifest["checkpoint"]
    assert payload["admission_manifest"]["samples_sha256"] != "0" * 64
    assert payload["admission_manifest"]["envelope_sha256"] != "0" * 64
    assert envelope.validate_admission_envelope(payload) == payload


def test_parse_rejects_duplicate_keys_at_any_depth():
    payload = _payload("one")
    raw = json.dumps(payload, separators=(",", ":"))
    raw = raw.replace(
        '"checkpoint":{"sequence":1}',
        '"checkpoint":{"sequence":1,"sequence":1}',
    )
    with pytest.raises(envelope.AdmissionEnvelopeError, match="duplicate JSON key"):
        envelope.parse_admission_envelope(raw, source="duplicate.json")


def test_validation_rejects_sample_digest_and_self_hash_tampering():
    payload = _payload("one")
    sample_tamper = copy.deepcopy(payload)
    sample_tamper["samples"][0]["value"] = "forged"
    with pytest.raises(envelope.AdmissionEnvelopeError, match="samples_sha256 mismatch"):
        envelope.validate_admission_envelope(sample_tamper)

    manifest_tamper = copy.deepcopy(payload)
    manifest_tamper["admission_manifest"]["checkpoint"]["sequence"] = 999
    with pytest.raises(envelope.AdmissionEnvelopeError, match="envelope_sha256 mismatch"):
        envelope.validate_admission_envelope(manifest_tamper)


def test_encoding_enforces_publication_byte_limit(monkeypatch):
    payload = _payload("one")
    monkeypatch.setattr(envelope, "MAX_ADMISSION_ENVELOPE_BYTES", 32)
    with pytest.raises(envelope.AdmissionEnvelopeError, match="byte limit"):
        envelope.encode_admission_envelope(payload)


def test_parse_rejects_raw_input_over_publication_limit(monkeypatch):
    raw = envelope.encode_admission_envelope(_payload("one"))
    monkeypatch.setattr(envelope, "MAX_ADMISSION_ENVELOPE_BYTES", len(raw) - 1)
    with pytest.raises(envelope.AdmissionEnvelopeError, match="byte limit"):
        envelope.parse_admission_envelope(raw)


def test_destination_scan_enforces_entry_limit(monkeypatch, tmp_path):
    (tmp_path / "unrelated-a").write_text("a", encoding="utf-8")
    (tmp_path / "unrelated-b").write_text("b", encoding="utf-8")
    monkeypatch.setattr(envelope, "MAX_ADMISSION_DIRECTORY_ENTRIES", 2)
    with pytest.raises(
        envelope.AdmissionPublicationError, match="directory exceeds"
    ):
        with envelope.admission_destination_transaction(tmp_path / "out.json"):
            pytest.fail("oversized destination directory must not authenticate")


@pytest.mark.parametrize("constant", ["NaN", "Infinity", "-Infinity"])
def test_parse_rejects_nonfinite_numbers(constant):
    with pytest.raises(envelope.AdmissionEnvelopeError, match="non-finite"):
        envelope.parse_admission_envelope(constant)


def test_fresh_publish_round_trips_through_existing_dataset_loader(tmp_path):
    path = tmp_path / "admitted.json"
    payload = _payload("one", "two")
    with envelope.admission_destination_transaction(path) as transaction:
        identity = transaction.publish_fresh(payload)

    assert identity.device == path.stat().st_dev
    assert identity.inode == path.stat().st_ino
    assert load_verified_dataset(path) == payload["samples"]
    assert envelope.parse_admission_envelope(path.read_bytes()) == payload
    assert _stage_names(tmp_path) == []


def test_fresh_no_clobber_preserves_existing_bytes(tmp_path):
    path = tmp_path / "admitted.json"
    original = b"peer-owned bytes\n"
    path.write_bytes(original)
    with envelope.admission_destination_transaction(path) as transaction:
        with pytest.raises(envelope.AdmissionPublicationError, match="already exists"):
            transaction.publish_fresh(_payload("new"))
    assert path.read_bytes() == original
    assert _stage_names(tmp_path) == []


@pytest.mark.parametrize("kind", ["symlink", "hardlink"])
def test_resume_rejects_symlink_and_hardlink_destinations(tmp_path, kind):
    source = tmp_path / "source.json"
    source.write_bytes(envelope.encode_admission_envelope(_payload("old")))
    path = tmp_path / "admitted.json"
    if kind == "symlink":
        path.symlink_to(source)
    else:
        os.link(source, path)

    with envelope.admission_destination_transaction(path) as transaction:
        with pytest.raises(envelope.AdmissionPublicationError):
            transaction.load_existing()
    assert source.read_bytes() == envelope.encode_admission_envelope(_payload("old"))


def test_resume_exchange_publishes_only_loaded_identity(tmp_path):
    path = tmp_path / "admitted.json"
    old_payload = _payload("old")
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(old_payload)

    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()
        new_identity = transaction.publish_resume(
            _payload("old", "new"), expected=loaded
        )

    assert new_identity.inode == path.stat().st_ino
    assert envelope.parse_admission_envelope(path.read_bytes())["samples"] == [
        {"value": "old"},
        {"value": "new"},
    ]
    assert _stage_names(tmp_path) == []


def test_resume_rejects_destination_identity_swap_byte_preserving(tmp_path):
    path = tmp_path / "admitted.json"
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))

    competitor = tmp_path / "competitor.json"
    competitor_bytes = envelope.encode_admission_envelope(_payload("competitor"))
    competitor.write_bytes(competitor_bytes)
    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()
        os.replace(competitor, path)
        with pytest.raises(
            envelope.AdmissionPublicationError,
            match="identity changed|singly-linked",
        ):
            transaction.publish_resume(_payload("new"), expected=loaded)

    assert path.read_bytes() == competitor_bytes
    assert _stage_names(tmp_path) == []


def test_resume_rejects_same_inode_byte_mutation(tmp_path):
    path = tmp_path / "admitted.json"
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))

    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()
        forged = envelope.encode_admission_envelope(_payload("forged"))
        path.write_bytes(forged)
        with pytest.raises(envelope.AdmissionPublicationError, match="identity changed|bytes changed"):
            transaction.publish_resume(_payload("new"), expected=loaded)
    assert path.read_bytes() == forged
    assert _stage_names(tmp_path) == []


def test_resume_rejects_hardlink_created_after_load(tmp_path):
    path = tmp_path / "admitted.json"
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))

    before = path.read_bytes()
    alias = tmp_path / "late-hardlink.json"
    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()
        os.link(path, alias)
        with pytest.raises(
            envelope.AdmissionPublicationError, match="singly-linked"
        ):
            transaction.publish_resume(_payload("new"), expected=loaded)
    assert path.read_bytes() == before
    assert alias.read_bytes() == before
    assert _stage_names(tmp_path) == []


def test_resume_capability_cannot_cross_transactions(tmp_path):
    path = tmp_path / "admitted.json"
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))
    with envelope.admission_destination_transaction(path) as first:
        loaded = first.load_existing()
    with envelope.admission_destination_transaction(path) as second:
        with pytest.raises(envelope.AdmissionPublicationError, match="not loaded"):
            second.publish_resume(_payload("new"), expected=loaded)
    assert envelope.parse_admission_envelope(path.read_bytes())["samples"] == [
        {"value": "old"}
    ]


def test_stage_error_before_fresh_install_preserves_absence_and_cleans(tmp_path, monkeypatch):
    path = tmp_path / "admitted.json"

    def fail_write(_descriptor, _content):
        raise OSError("injected stage failure")

    monkeypatch.setattr(envelope, "_write_all", fail_write)
    with envelope.admission_destination_transaction(path) as transaction:
        with pytest.raises(OSError, match="injected stage failure"):
            transaction.publish_fresh(_payload("new"))
    assert not path.exists()
    assert _stage_names(tmp_path) == []


def test_next_transaction_cleans_stage_left_by_preinstall_crash(tmp_path):
    path = tmp_path / "admitted.json"
    # This crash test needs a fresh process, not inherited capabilities. Avoid
    # forking the suite after other modules have started background threads.
    worker = multiprocessing.get_context("spawn").Process(
        target=_crash_after_staging, args=(path,)
    )
    worker.start()
    try:
        worker.join(timeout=10)
    finally:
        if worker.is_alive():
            worker.kill()
            worker.join(timeout=5)
    assert worker.exitcode == 23
    assert not path.exists()
    assert len(_stage_names(tmp_path)) == 1

    with envelope.admission_destination_transaction(path) as transaction:
        assert _stage_names(tmp_path) == []
        transaction.publish_fresh(_payload("recovered"))
    assert envelope.parse_admission_envelope(path.read_bytes())["samples"] == [
        {"value": "recovered"}
    ]


def test_crash_recovery_fixture_is_safe_with_background_thread(tmp_path, monkeypatch):
    ready = threading.Event()
    stop = threading.Event()
    get_context = multiprocessing.get_context

    def require_spawn(method):
        assert method == "spawn", "crash fixture must not fork the threaded test process"
        return get_context(method)

    monkeypatch.setattr(multiprocessing, "get_context", require_spawn)

    def background():
        ready.set()
        stop.wait()

    thread = threading.Thread(target=background)
    thread.start()
    try:
        assert ready.wait(timeout=5)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            test_next_transaction_cleans_stage_left_by_preinstall_crash(tmp_path)
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_stage_beside_destination_is_preserved_as_ambiguous(tmp_path):
    path = tmp_path / "admitted.json"
    old_bytes = envelope.encode_admission_envelope(_payload("old"))
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))

    with envelope.admission_destination_transaction(path) as transaction:
        staged = transaction._stage(_payload("possibly-displaced"))
        staged_path = tmp_path / staged.name
        staged_bytes = staged_path.read_bytes()
        os.close(staged.descriptor)

    with pytest.raises(
        envelope.AdmissionPublicationError,
        match="ambiguous admission stage and destination preserved",
    ):
        with envelope.admission_destination_transaction(path):
            pytest.fail("ambiguous recovery state must not authenticate")

    assert path.read_bytes() == old_bytes
    assert staged_path.read_bytes() == staged_bytes


def test_fresh_directory_sync_error_rolls_back_and_cleans(tmp_path, monkeypatch):
    path = tmp_path / "admitted.json"
    real_fsync = envelope.os.fsync
    failed = False

    with envelope.admission_destination_transaction(path) as transaction:
        directory_descriptor = transaction._directory_descriptor

        def fail_once(descriptor):
            nonlocal failed
            if descriptor == directory_descriptor and not failed:
                failed = True
                raise OSError("injected directory fsync failure")
            return real_fsync(descriptor)

        monkeypatch.setattr(envelope.os, "fsync", fail_once)
        with pytest.raises(OSError, match="injected directory fsync failure"):
            transaction.publish_fresh(_payload("new"))

    assert not path.exists()
    assert _stage_names(tmp_path) == []


def test_fresh_post_rename_validation_error_rolls_back(tmp_path, monkeypatch):
    path = tmp_path / "admitted.json"

    def fail_validation(*_args, **_kwargs):
        raise envelope.AdmissionPublicationError("injected post-rename failure")

    monkeypatch.setattr(
        envelope.AdmissionDestinationLease, "_assert_named_file", fail_validation
    )
    with envelope.admission_destination_transaction(path) as transaction:
        with pytest.raises(
            envelope.AdmissionPublicationError, match="injected post-rename failure"
        ):
            transaction.publish_fresh(_payload("new"))
    assert not path.exists()
    assert _stage_names(tmp_path) == []


def test_resume_directory_sync_error_restores_old_bytes(tmp_path, monkeypatch):
    path = tmp_path / "admitted.json"
    old_payload = _payload("old")
    old_bytes = envelope.encode_admission_envelope(old_payload)
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(old_payload)

    real_fsync = envelope.os.fsync
    failed = False
    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()
        directory_descriptor = transaction._directory_descriptor

        def fail_once(descriptor):
            nonlocal failed
            if descriptor == directory_descriptor and not failed:
                failed = True
                raise OSError("injected directory fsync failure")
            return real_fsync(descriptor)

        monkeypatch.setattr(envelope.os, "fsync", fail_once)
        with pytest.raises(OSError, match="injected directory fsync failure"):
            transaction.publish_resume(_payload("new"), expected=loaded)

    assert path.read_bytes() == old_bytes
    assert _stage_names(tmp_path) == []


def test_resume_atomic_exchange_restores_preexchange_competitor(tmp_path, monkeypatch):
    path = tmp_path / "admitted.json"
    with envelope.admission_destination_transaction(path) as transaction:
        transaction.publish_fresh(_payload("old"))

    competitor = tmp_path / "competitor.json"
    competitor_bytes = envelope.encode_admission_envelope(_payload("competitor"))
    competitor.write_bytes(competitor_bytes)
    real_exchange = envelope._rename_exchange
    raced = False

    with envelope.admission_destination_transaction(path) as transaction:
        loaded = transaction.load_existing()

        def race_then_exchange(directory_descriptor, source_name, destination_name):
            nonlocal raced
            if not raced:
                raced = True
                os.replace(competitor, path)
            return real_exchange(
                directory_descriptor, source_name, destination_name
            )

        monkeypatch.setattr(envelope, "_rename_exchange", race_then_exchange)
        with pytest.raises(envelope.AdmissionPublicationError):
            transaction.publish_resume(_payload("new"), expected=loaded)

    assert path.read_bytes() == competitor_bytes
    assert _stage_names(tmp_path) == []


def test_replaced_lock_blocks_publication_without_output_mutation(tmp_path):
    path = tmp_path / "admitted.json"
    moved_lock = tmp_path / "moved.lock"
    with envelope.admission_destination_transaction(path) as transaction:
        os.rename(
            transaction._lock_name,
            moved_lock.name,
            src_dir_fd=transaction._directory_descriptor,
            dst_dir_fd=transaction._directory_descriptor,
        )
        replacement = tmp_path / transaction._lock_name
        replacement.write_bytes(b"")
        replacement.chmod(0o600)
        with pytest.raises(envelope.AdmissionPublicationError, match="lock entry was replaced"):
            transaction.publish_fresh(_payload("new"))
    assert not path.exists()


def test_replaced_parent_blocks_publication_without_output_mutation(tmp_path):
    parent = tmp_path / "destination"
    parent.mkdir()
    path = parent / "admitted.json"
    moved_parent = tmp_path / "moved-destination"
    with envelope.admission_destination_transaction(path) as transaction:
        parent.rename(moved_parent)
        parent.mkdir()
        with pytest.raises(envelope.AdmissionPublicationError, match="parent was replaced"):
            transaction.publish_fresh(_payload("new"))
    assert not path.exists()
    assert not (moved_parent / "admitted.json").exists()
