import copy
import sqlite3
import os
from cryptography.hazmat.primitives import serialization
from cli_judge_receipt import load_review_private_key
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from cli_judge_receipt import KIND, sign_observation, verify_observation, verify_and_record, capture_observation, digest


@pytest.fixture
def receipt():
    key = Ed25519PrivateKey.generate()  # Ephemeral test key; never a production root.
    payload = {"kind": KIND, "nonce": "a" * 64, "request_sha256": "b" * 64,
               "result_sha256": "c" * 64, "cli_sha256": "d" * 64,
               "source_pins": {"bridge": "e" * 64},
               "transcript_pins": {name: "f" * 64 for name in ("stdin", "stdout", "stderr", "command", "schema", "final_message")},
               "model_observed": "gpt-5.5", "effort_observed": "low", "training_eligible": False}
    envelope = sign_observation(payload, private_key=key, key_id="fixture")
    return key, payload, envelope


@pytest.mark.parametrize("kind", ["valid", "public_mode", "symlink", "hardlink", "malformed", "missing"])
def test_review_key_requires_private_owned_regular_file(tmp_path, kind):
    key = Ed25519PrivateKey.generate()
    path = tmp_path / "review.pem"
    if kind != "missing":
        path.write_bytes(key.private_bytes(serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8, serialization.NoEncryption()))
        path.chmod(0o600)
    if kind == "public_mode":
        path.chmod(0o644)
    elif kind == "symlink":
        link = tmp_path / "link.pem"
        link.symlink_to(path)
        path = link
    elif kind == "hardlink":
        os.link(path, tmp_path / "second.pem")
    elif kind == "malformed":
        path.write_bytes(b"not a private key")
    if kind != "valid":
        with pytest.raises(ValueError, match="unavailable or invalid"):
            load_review_private_key(path)
    else:
        loaded = load_review_private_key(path)
        key.public_key().verify(loaded.sign(b"fixture"), b"fixture")


def test_roundtrip_and_replay(receipt):
    key, payload, envelope = receipt
    used = set()
    kwargs = dict(public_key=key.public_key(), expected_key_id="fixture",
                  expected_observation=payload, used_nonces=used)
    assert verify_observation(envelope, **kwargs) == payload
    with pytest.raises(ValueError, match="Replayed"):
        verify_observation(envelope, **kwargs)


@pytest.mark.parametrize("extra", [b"", b"model: other\n", b"reasoning effort: high\n"])
def test_capture_binds_bytes_and_refuses_ambiguous_identity(extra):
    transcripts = {name: b"fixture" for name in ("stdin", "stdout", "command", "schema")}
    transcripts["stderr"] = b"model: gpt-5.5\nreasoning effort: low\n" + extra
    transcripts["final_message"] = b'{"verdict":"accept"}'
    kwargs = dict(request={"role": "judge", "phase": "review"}, result={"verdict": "accept"},
                  cli_sha256="a" * 64, source_pins={"bridge": "b" * 64},
                  transcripts=transcripts, nonce="c" * 64)
    if extra:
        with pytest.raises(ValueError, match="identity"):
            capture_observation(**kwargs)
    else:
        observed = capture_observation(**kwargs)
        assert observed["result_sha256"] == digest(kwargs["result"])
        assert observed["training_eligible"] is False
        transcripts["stdin"] = b"changed"
        assert capture_observation(**kwargs)["transcript_pins"] != observed["transcript_pins"]


@pytest.mark.parametrize("raw", [
    b'{"verdict":"reject","verdict":"accept"}',
    b'{"nested":{"a":1,"a":2}}',
    b'{"value":NaN}', b'{"value":Infinity}', b'{"value":-Infinity}',
])
def test_capture_rejects_ambiguous_or_nonfinite_final_message(raw):
    transcripts = {name: b"fixture" for name in ("stdin", "stdout", "command", "schema")}
    transcripts["stderr"] = b"model: gpt-5.5\nreasoning effort: low\n"
    transcripts["final_message"] = raw
    with pytest.raises(ValueError, match="Duplicate|Nonfinite"):
        capture_observation(request={"role": "judge"}, result={"verdict": "accept"},
            cli_sha256="a" * 64, source_pins={"bridge": "b" * 64},
            transcripts=transcripts, nonce="c" * 64)


@pytest.mark.parametrize("field", ["nonce", "request_sha256", "result_sha256", "cli_sha256"])
def test_changed_evidence_rejects_without_consuming_nonce(receipt, field):
    key, payload, envelope = receipt
    expected = copy.deepcopy(payload)
    expected[field] = "0" * 64
    used = set()
    with pytest.raises(ValueError, match="expected evidence"):
        verify_observation(envelope, public_key=key.public_key(), expected_key_id="fixture",
                           expected_observation=expected, used_nonces=used)
    assert not used


def test_tampered_payload_cannot_be_resigned_by_consumer(receipt):
    key, payload, envelope = receipt
    envelope["observation"]["source_pins"]["bridge"] = "0" * 64
    with pytest.raises(ValueError, match="signature"):
        verify_observation(envelope, public_key=key.public_key(), expected_key_id="fixture",
                           expected_observation=envelope["observation"], used_nonces=set())


def test_wrong_key_and_production_claim_reject(receipt):
    key, payload, envelope = receipt
    with pytest.raises(ValueError, match="signature"):
        verify_observation(envelope, public_key=Ed25519PrivateKey.generate().public_key(),
                           expected_key_id="fixture", expected_observation=payload, used_nonces=set())
    payload["training_eligible"] = True
    with pytest.raises(ValueError, match="Review-only"):
        sign_observation(payload, private_key=key, key_id="fixture")


def test_durable_replay_rejection_with_concurrent_connections(receipt, tmp_path):
    key, payload, envelope = receipt
    path = tmp_path / "receipts.sqlite"
    def consume():
        with closing(sqlite3.connect(path, timeout=10)) as db:
            try:
                verify_and_record(envelope, database=db, public_key=key.public_key(),
                    expected_key_id="fixture", expected_observation=payload)
                return "recorded"
            except ValueError as error:
                assert str(error) == "Replayed CLI receipt"
                return "replayed"
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: consume(), range(4)))
    assert results.count("recorded") == 1
    assert results.count("replayed") == 3
    assert consume() == "replayed"
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT count(*) FROM cli_review_receipts").fetchone()[0] == 1


def test_invalid_signature_does_not_consume_durable_nonce(receipt, tmp_path):
    key, payload, envelope = receipt
    with closing(sqlite3.connect(tmp_path / "receipts.sqlite")) as db:
        with pytest.raises(ValueError, match="signature"):
            verify_and_record(envelope, database=db,
                public_key=Ed25519PrivateKey.generate().public_key(),
                expected_key_id="fixture", expected_observation=payload)
        assert verify_and_record(envelope, database=db, public_key=key.public_key(),
            expected_key_id="fixture", expected_observation=payload) == payload


def test_memory_database_cannot_claim_durable_replay_protection(receipt):
    key, payload, envelope = receipt
    with closing(sqlite3.connect(":memory:")) as db:
        with pytest.raises(ValueError, match="Disk-backed"):
            verify_and_record(envelope, database=db, public_key=key.public_key(),
                expected_key_id="fixture", expected_observation=payload)


@pytest.mark.parametrize("setting", ["journal_mode=OFF", "journal_mode=MEMORY",
                                     "synchronous=OFF", "synchronous=NORMAL"])
def test_unsafe_database_settings_reject_before_consumption(receipt, tmp_path, setting):
    key, payload, envelope = receipt
    with closing(sqlite3.connect(tmp_path / "receipts.sqlite")) as db:
        db.execute("PRAGMA " + setting)
        with pytest.raises(ValueError, match="disk journal and FULL"):
            verify_and_record(envelope, database=db, public_key=key.public_key(),
                expected_key_id="fixture", expected_observation=payload)
        assert db.execute("SELECT name FROM sqlite_master WHERE name='cli_review_receipts'").fetchall() == []
