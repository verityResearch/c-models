"""Tests for verified_dataset_io — the shared I-8 verified-dataset reader/writer SSOT (axis-C).

Pins the load/write contract that the converter, merge, and the generators all rely on so the schema can't
drift across tools (codex F1/F2).
"""
import json
import multiprocessing
import os
import sys
import tempfile
import time
import unicodedata

import pytest

from _fork_inheritance_fixture import isolated_fork_inheritance_test

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import verified_dataset_io as dataset_io
import strict_c_admission_envelope as envelope
from strict_c_admission_envelope import (
    AdmissionEnvelopeError,
    admission_destination_transaction,
    build_admission_envelope,
    encode_admission_envelope,
)

from verified_dataset_io import (
    EXPECTED_SCHEMA_VERSION,
    _verified_dataset_lock_path,
    iter_verified_dataset,
    load_verified_dataset,
    open_disjoint_append_log,
    unwrap_verified_payload,
    verified_dataset_transaction_lock,
    verified_dataset_paths_alias,
    write_verified_dataset,
    write_verified_dataset_atomic,
)


def _locked_append_worker(path, value, start):
    start.wait(timeout=10)
    with verified_dataset_transaction_lock(path):
        rows = load_verified_dataset(path)
        time.sleep(0.1)
        rows.append({"value": value})
        write_verified_dataset_atomic(path, rows)


def _append_log_open_worker(path, result):
    try:
        handle = open_disjoint_append_log(path)
    except BaseException as exc:
        result.put(type(exc).__name__)
    else:
        handle.close()
        result.put("opened")


def _legacy_write_worker(path, started, result):
    started.set()
    try:
        write_verified_dataset(path, [{"value": "legacy"}])
    except BaseException as exc:
        result.put((type(exc).__name__, str(exc)))
    else:
        result.put(("written", ""))


def _try_nonblocking_lock_worker(path, result):
    try:
        with verified_dataset_transaction_lock(path, blocking=False):
            result.put("acquired")
    except BaseException as exc:
        result.put(type(exc).__name__)


def test_atomic_alias_is_same_callable():
    # agent's writer migration imports `write_verified_dataset_atomic`; it must be the same writer.
    assert write_verified_dataset_atomic is write_verified_dataset


def test_transaction_lock_serializes_read_modify_write_union(tmp_path):
    path = tmp_path / "worker.json"
    write_verified_dataset_atomic(path, [])
    ctx = multiprocessing.get_context("spawn")
    start = ctx.Event()
    workers = [
        ctx.Process(target=_locked_append_worker, args=(str(path), value, start))
        for value in ("a", "b")
    ]
    for worker in workers:
        worker.start()
    start.set()
    for worker in workers:
        worker.join(timeout=20)
        assert worker.exitcode == 0
    assert {row["value"] for row in load_verified_dataset(path)} == {"a", "b"}


def test_transaction_lock_is_stable_and_nonblocking_contention_fails(tmp_path):
    path = tmp_path / "worker.json"
    equivalent = tmp_path / "." / "worker.json"
    assert _verified_dataset_lock_path(path) == _verified_dataset_lock_path(
        equivalent
    )
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    with verified_dataset_transaction_lock(path) as outer:
        with verified_dataset_transaction_lock(equivalent, blocking=False) as nested:
            assert nested is outer
        worker = ctx.Process(
            target=_try_nonblocking_lock_worker,
            args=(str(equivalent), result),
        )
        worker.start()
        worker.join(timeout=20)
        assert worker.exitcode == 0
        assert result.get(timeout=1) == "AdmissionPublicationError"


def test_legacy_and_composite_writers_share_one_hardened_lock(tmp_path):
    path = tmp_path / "worker.json"
    with admission_destination_transaction(path) as composite:
        assert composite._lock_name == os.path.basename(
            _verified_dataset_lock_path(path)
        )
        with pytest.raises(RuntimeError, match="another writer"):
            with verified_dataset_transaction_lock(path, blocking=False):
                pytest.fail("legacy writer acquired composite destination lock")


def test_forked_child_drops_inherited_reentrant_lock_state(tmp_path, request):
    if isolated_fork_inheritance_test(request.node.nodeid):
        return
    path = tmp_path / "worker.json"
    ctx = multiprocessing.get_context("fork")
    result = ctx.Queue()
    with verified_dataset_transaction_lock(path):
        worker = ctx.Process(
            target=_try_nonblocking_lock_worker,
            args=(str(path), result),
        )
        worker.start()
        worker.join(timeout=10)
        if worker.is_alive():
            worker.terminate()
            worker.join(timeout=5)
            pytest.fail("forked child self-deadlocked on inherited lock state")
        assert worker.exitcode == 0
        assert result.get(timeout=1) == "AdmissionPublicationError"


def test_writer_boundary_lock_prevents_composite_publish_race(tmp_path):
    path = tmp_path / "worker.json"
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    expected = encode_admission_envelope(payload)
    ctx = multiprocessing.get_context("spawn")
    started = ctx.Event()
    result = ctx.Queue()
    with admission_destination_transaction(path) as composite:
        worker = ctx.Process(
            target=_legacy_write_worker,
            args=(str(path), started, result),
        )
        worker.start()
        assert started.wait(timeout=10)
        time.sleep(0.1)
        composite.publish_fresh(payload)
    worker.join(timeout=20)
    assert worker.exitcode == 0
    outcome, message = result.get(timeout=1)
    assert outcome == "ValueError"
    assert "manifest-bound" in message
    assert path.read_bytes() == expected


def test_transaction_lock_key_converges_case_and_unicode_spellings(tmp_path):
    mixed_case = tmp_path / "Worker-CAFÉ.json"
    lower_decomposed = tmp_path / unicodedata.normalize(
        "NFD", "worker-café.json"
    )
    assert _verified_dataset_lock_path(
        mixed_case
    ) == _verified_dataset_lock_path(lower_decomposed)


def test_path_alias_check_follows_symlinks_and_hardlinks(tmp_path):
    original = tmp_path / "original.json"
    original.write_text("[]", encoding="utf-8")
    symlink = tmp_path / "symlink.json"
    symlink.symlink_to(original)
    hardlink = tmp_path / "hardlink.json"
    os.link(original, hardlink)
    assert verified_dataset_paths_alias(original, symlink)
    assert verified_dataset_paths_alias(original, hardlink)


def test_append_log_failure_cleanup_preserves_replacement(tmp_path, monkeypatch):
    audit = tmp_path / "audit.jsonl"
    moved = tmp_path / "owned-audit.jsonl"
    protected = tmp_path / "protected.json"
    protected.write_text("protected", encoding="utf-8")
    real_stat = os.stat

    def replace_then_fail(path, *args, **kwargs):
        if os.fspath(path) == os.fspath(protected):
            os.replace(audit, moved)
            audit.write_text("competitor", encoding="utf-8")
            raise OSError("injected protected-path failure")
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", replace_then_fail)
    with pytest.raises(ValueError, match="could not inspect protected input"):
        open_disjoint_append_log(audit, protected_paths=[protected])
    assert audit.read_text(encoding="utf-8") == "competitor"
    assert moved.exists()


def test_append_log_interrupt_cleans_owned_file(tmp_path):
    audit = tmp_path / "audit.jsonl"

    def interrupting_paths():
        yield tmp_path / "missing"
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        open_disjoint_append_log(
            audit, protected_paths=interrupting_paths()
        )
    assert not audit.exists()


def test_append_log_rejects_fifo_without_blocking(tmp_path):
    fifo = tmp_path / "audit.fifo"
    os.mkfifo(fifo)
    ctx = multiprocessing.get_context("spawn")
    result = ctx.Queue()
    worker = ctx.Process(
        target=_append_log_open_worker, args=(str(fifo), result)
    )
    worker.start()
    worker.join(timeout=5)
    if worker.is_alive():
        worker.terminate()
        worker.join(timeout=5)
        pytest.fail("append-log opener blocked on a FIFO")
    assert worker.exitcode == 0
    assert result.get(timeout=1) == "ValueError"


def test_transaction_lock_releases_after_exception(tmp_path):
    path = tmp_path / "worker.json"
    with pytest.raises(ValueError, match="boom"):
        with verified_dataset_transaction_lock(path):
            raise ValueError("boom")
    with verified_dataset_transaction_lock(path, blocking=False):
        pass


def test_legacy_bare_array_returned_as_is():
    assert unwrap_verified_payload([{"a": 1}, {"b": 2}]) == [{"a": 1}, {"b": 2}]


def test_v2_wrapper_unwraps_to_samples():
    payload = {"schema_version": 2, "samples": [{"a": 1}]}
    assert unwrap_verified_payload(payload) == [{"a": 1}]


def test_manifest_envelope_is_validated_before_samples_are_exposed(tmp_path):
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    path = tmp_path / "bound.json"
    path.write_bytes(encode_admission_envelope(payload))
    assert unwrap_verified_payload(payload, source=str(path)) == [
        {"verified": True}
    ]
    assert load_verified_dataset(path) == [{"verified": True}]
    assert list(iter_verified_dataset(path)) == [{"verified": True}]

    payload["samples"][0]["verified"] = False
    with pytest.raises(AdmissionEnvelopeError, match="samples_sha256 mismatch"):
        unwrap_verified_payload(payload, source=str(path))


def test_manifest_file_duplicate_key_is_rejected_before_unwrap(tmp_path):
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    raw = encode_admission_envelope(payload).decode("utf-8")
    raw = raw.replace('"run_contract":{}', '"run_contract":{},"run_contract":{}')
    path = tmp_path / "duplicate.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        load_verified_dataset(path)


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e400"])
@pytest.mark.parametrize("streaming", [False, True], ids=["in-memory", "streaming"])
def test_readers_reject_nonfinite_json_numbers(
    tmp_path, monkeypatch, number, streaming
):
    if streaming and dataset_io.ijson is None:
        pytest.skip("ijson unavailable")
    path = tmp_path / "nonfinite.json"
    path.write_text(f'[{{"value":{number}}}]', encoding="utf-8")
    monkeypatch.setattr(
        dataset_io,
        "STREAM_THRESHOLD_BYTES",
        0 if streaming else 1024 * 1024,
    )
    with pytest.raises(ValueError, match="non-finite JSON number"):
        load_verified_dataset(path)
    with pytest.raises(ValueError, match="non-finite JSON number"):
        list(iter_verified_dataset(path))


def test_streaming_reader_rejects_recursive_duplicate_keys_before_exposure(
    tmp_path, monkeypatch
):
    if dataset_io.ijson is None:
        pytest.skip("ijson unavailable")
    path = tmp_path / "duplicate-stream.json"
    path.write_text(
        '[{"safe":1},{"nested":{"value":1,"value":2}}]',
        encoding="utf-8",
    )
    monkeypatch.setattr(dataset_io, "STREAM_THRESHOLD_BYTES", 0)
    with pytest.raises(ValueError, match="duplicate JSON key.*value"):
        load_verified_dataset(path)
    with pytest.raises(ValueError, match="duplicate JSON key.*value"):
        iter_verified_dataset(path)


def test_streaming_validation_and_iteration_share_one_open_file(
    tmp_path, monkeypatch
):
    real_ijson = dataset_io.ijson
    if real_ijson is None:
        pytest.skip("ijson unavailable")
    path = tmp_path / "dataset.json"
    replacement = tmp_path / "replacement.json"
    original_rows = [{"value": "validated"}]
    replacement_rows = [{"value": "not-validated"}]
    path.write_text(json.dumps(original_rows), encoding="utf-8")
    replacement.write_text(json.dumps(replacement_rows), encoding="utf-8")

    class ReplacingIjson:
        JSONError = getattr(real_ijson, "JSONError", None)

        @staticmethod
        def parse(handle, use_float=True):
            yield from real_ijson.parse(handle, use_float=use_float)
            os.replace(replacement, path)

        @staticmethod
        def items(handle, prefix, map_type=None, use_float=True):
            yield from real_ijson.items(
                handle,
                prefix,
                map_type=map_type,
                use_float=use_float,
            )

    monkeypatch.setattr(dataset_io, "STREAM_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(dataset_io, "ijson", ReplacingIjson)
    assert list(iter_verified_dataset(path)) == original_rows
    assert json.loads(path.read_text(encoding="utf-8")) == replacement_rows


@pytest.mark.parametrize(
    "raw",
    [
        '{}',
        '{"schema_version":2}',
        '{"schema_version":2,"samples":{}}',
    ],
)
def test_streaming_wrapper_preserves_in_memory_shape_rejection(
    tmp_path, monkeypatch, raw
):
    if dataset_io.ijson is None:
        pytest.skip("ijson unavailable")
    path = tmp_path / "malformed-wrapper.json"
    path.write_text(raw, encoding="utf-8")
    monkeypatch.setattr(dataset_io, "STREAM_THRESHOLD_BYTES", 0)
    with pytest.raises(ValueError, match="expected a JSON array"):
        load_verified_dataset(path)
    with pytest.raises(ValueError, match="expected a JSON array"):
        iter_verified_dataset(path)


def test_large_manifest_path_bypasses_tolerant_streaming(tmp_path, monkeypatch):
    if dataset_io.ijson is None:
        pytest.skip("ijson unavailable")
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    path = tmp_path / "large-bound.json"
    path.write_bytes(encode_admission_envelope(payload))
    monkeypatch.setattr(dataset_io, "STREAM_THRESHOLD_BYTES", 1)
    assert load_verified_dataset(path) == [{"verified": True}]
    assert list(iter_verified_dataset(path)) == [{"verified": True}]


def test_no_ijson_oversized_object_rejects_before_whole_file_read(
    tmp_path, monkeypatch
):
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    raw = encode_admission_envelope(payload)
    path = tmp_path / "oversized-bound.json"
    path.write_bytes(raw)
    monkeypatch.setattr(dataset_io, "ijson", None)
    monkeypatch.setattr(dataset_io, "STREAM_THRESHOLD_BYTES", 1)
    monkeypatch.setattr(envelope, "MAX_ADMISSION_ENVELOPE_BYTES", len(raw) - 1)
    with pytest.raises(AdmissionEnvelopeError, match="read limit"):
        load_verified_dataset(path)
    with pytest.raises(AdmissionEnvelopeError, match="read limit"):
        iter_verified_dataset(path)


def test_legacy_writer_refuses_to_strip_manifest_envelope(tmp_path):
    payload = build_admission_envelope(
        [{"verified": True}], {"run_contract": {}, "checkpoint": {}}
    )
    path = tmp_path / "bound.json"
    original = encode_admission_envelope(payload)
    path.write_bytes(original)
    with pytest.raises(ValueError, match="manifest-bound"):
        write_verified_dataset(path, [])
    assert path.read_bytes() == original


def test_unknown_newer_schema_loud_rejected():
    with pytest.raises(ValueError, match="NEWER"):
        unwrap_verified_payload({"schema_version": EXPECTED_SCHEMA_VERSION + 1, "samples": []})


def test_bool_schema_version_rejected():
    # bool is an int subclass; a bare isinstance(int) would accept True as version 1. The SSOT rejects it.
    with pytest.raises(ValueError, match="non-negative int"):
        unwrap_verified_payload({"schema_version": True, "samples": []})


def test_malformed_payload_rejected():
    with pytest.raises(ValueError, match="expected a JSON array"):
        unwrap_verified_payload({"not_samples": []})
    with pytest.raises(ValueError, match="expected a JSON array"):
        unwrap_verified_payload("a string")


def test_write_then_load_roundtrips_versioned_shape_and_preserves_difficulty():
    samples = [{"quadruplet": {"code": "int f(){return 0;}"},
                "difficulty": {"scalar": 0.42, "signals": {}}}]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "ds.json")
        write_verified_dataset(path, samples)
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
        assert raw["schema_version"] == EXPECTED_SCHEMA_VERSION   # versioned wrapper on disk
        assert load_verified_dataset(path) == samples            # round-trips; difficulty preserved


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_writer_rejects_nonfinite_values_without_replacing_destination(
    tmp_path, value
):
    path = tmp_path / "dataset.json"
    original = b'{"preserved":true}\n'
    path.write_bytes(original)
    with pytest.raises(ValueError, match="non-finite JSON number"):
        write_verified_dataset(path, [{"value": value}])
    assert path.read_bytes() == original


@pytest.mark.parametrize("path_kind", ["str", "bytes", "pathlike"])
def test_read_write_roundtrip_accepts_every_documented_path_kind(
    tmp_path, path_kind
):
    path = tmp_path / "dataset.json"
    value = {
        "str": str(path),
        "bytes": os.fsencode(path),
        "pathlike": path,
    }[path_kind]
    rows = [{"path_kind": path_kind}]
    write_verified_dataset(value, rows)
    assert load_verified_dataset(value) == rows
    assert list(iter_verified_dataset(value)) == rows


def test_lock_path_accepts_non_utf8_posix_bytes(tmp_path):
    raw = os.fsencode(tmp_path) + b"/dataset-\xff.json"
    decoded = os.fsdecode(raw)
    assert _verified_dataset_lock_path(raw) == _verified_dataset_lock_path(
        decoded
    )
    with verified_dataset_transaction_lock(raw, blocking=False):
        write_verified_dataset(raw, [{"ok": True}])
    assert load_verified_dataset(raw) == [{"ok": True}]


def test_write_rejects_bad_schema_version():
    with tempfile.TemporaryDirectory() as d:
        with pytest.raises(ValueError):
            write_verified_dataset(os.path.join(d, "x.json"), [], schema_version=-1)


# --- fresh-start semantics (codex F3): writer-callers treat missing/empty corpus as "start fresh" ---
def test_missing_ok_returns_empty_but_default_raises():
    missing = "/nonexistent/dir/corpus.json"
    assert load_verified_dataset(missing, missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        load_verified_dataset(missing)  # default: a missing required file still raises


def test_c_audit_dataset_resolver_prefers_legacy_then_current(tmp_path):
    from verified_dataset_io import resolve_c_audit_dataset

    verified = tmp_path / "strict_c_pipeline" / "data" / "verified"
    verified.mkdir(parents=True)
    current = verified / "dataset.json"
    current.write_text("[]", encoding="utf-8")
    assert resolve_c_audit_dataset(tmp_path) == str(current)

    legacy = verified / "high_fidelity_c_gold.json"
    legacy.write_text("[]", encoding="utf-8")
    assert resolve_c_audit_dataset(tmp_path) == str(legacy)


def test_c_audit_dataset_resolver_fails_closed_on_bad_override(tmp_path):
    from verified_dataset_io import resolve_c_audit_dataset

    with pytest.raises(FileNotFoundError, match="explicit C audit dataset"):
        resolve_c_audit_dataset(tmp_path, override=tmp_path / "missing.json")


def test_c_audit_dataset_resolver_fails_when_no_source_exists(tmp_path):
    from verified_dataset_io import resolve_c_audit_dataset

    with pytest.raises(FileNotFoundError, match="no strict-C audit dataset"):
        resolve_c_audit_dataset(tmp_path)


def test_empty_ok_returns_empty_but_default_raises():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "empty.json")
        with open(p, "w", encoding="utf-8") as handle:
            handle.write("   \n")
        assert load_verified_dataset(p, empty_ok=True) == []
        with pytest.raises(ValueError):  # default: empty file -> JSONDecodeError (a ValueError subclass)
            load_verified_dataset(p)
