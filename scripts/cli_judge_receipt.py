"""Review-only host attestations, never provider identity or training authority.

The host owns key custody and durable/transactional replay storage. No key is
generated, enrolled, loaded, or trusted automatically; loading requires an explicit path.
"""
from __future__ import annotations

import base64
import hashlib
import json
import sqlite3
import os
import stat
from collections.abc import MutableSet

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey, Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import load_pem_private_key, Encoding, PublicFormat

KIND = "cmodels_cli_judge_host_observation_review_v2"
FIELDS = {"kind", "nonce", "request_sha256", "result_sha256", "cli_sha256",
          "source_pins", "transcript_pins", "model_observed", "effort_observed",
          "training_eligible"}


def load_review_private_key(path) -> Ed25519PrivateKey:
    """Load an explicitly selected private PEM; never create or enroll a key.

    Linux authoring lane only. Caller must choose a trusted parent directory;
    final-component nofollow does not authenticate an entire directory tree.
    """
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as handle:
            before = os.fstat(handle.fileno())
            if (not stat.S_ISREG(before.st_mode) or before.st_uid != os.getuid()
                    or before.st_nlink != 1 or stat.S_IMODE(before.st_mode) not in (0o400, 0o600)
                    or not 0 < before.st_size <= 4096):
                raise ValueError("Invalid review signing key file")
            raw = handle.read(4097)
            after = os.fstat(handle.fileno())
            if (len(raw) != before.st_size or
                    (before.st_size, before.st_mtime_ns, before.st_ctime_ns) !=
                    (after.st_size, after.st_mtime_ns, after.st_ctime_ns)):
                raise ValueError("Review signing key changed during read")
        key = load_pem_private_key(raw, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ValueError("Ed25519 review key required")
        return key
    except (OSError, ValueError, TypeError) as error:
        raise ValueError("Review signing key unavailable or invalid") from error


SEMANTIC_CHECK_ORDER = ("task_sufficiency", "semantic_consistency", "explanation_validity",
                        "adversarial_counterexample", "domain_constraints")


def downgrade_inconsistent_case(case):
    """D-20261002-02: an accept with any non-pass semantic check becomes uncertain (in place)."""
    if not isinstance(case, dict) or case.get("verdict") != "accept":
        return case
    checks = case.get("semantic_checks")
    if not isinstance(checks, dict):
        return case
    failing = [name for name in SEMANTIC_CHECK_ORDER
               if isinstance(checks.get(name), dict) and checks[name].get("status") != "pass"]
    if failing:
        case["verdict"] = "uncertain"
        case["reason"] = f"inconsistent accept: {failing[0]}={checks[failing[0]]['status']}"
    return case


def downgrade_inconsistent_accepts(value):
    """Deterministic, re-derivable downgrade of a raw judge output (copy; never mutates input)."""
    value = json.loads(json.dumps(value))
    if isinstance(value, dict) and isinstance(value.get("cases"), dict):
        for case in value["cases"].values():
            downgrade_inconsistent_case(case)
    else:
        downgrade_inconsistent_case(value)
    return value


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=True, allow_nan=False).encode()).hexdigest()


def review_key_fingerprint(key: Ed25519PrivateKey) -> str:
    return hashlib.sha256(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).hexdigest()


def read_evidence_bytes(path) -> bytes:
    """Read one bounded regular artifact without following a final symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as handle:
        before = os.fstat(handle.fileno())
        if not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or before.st_size > 16 * 1024 * 1024:
            raise ValueError("Invalid transcript artifact")
        raw = handle.read(16 * 1024 * 1024 + 1)
        after = os.fstat(handle.fileno())
        if len(raw) != before.st_size or (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns):
            raise ValueError("Transcript changed during read")
        return raw


def _sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("Expected lowercase SHA256")


def _validate(payload):
    if not isinstance(payload, dict) or set(payload) != FIELDS:
        raise ValueError("Invalid CLI observation fields")
    if payload["kind"] != KIND or payload["training_eligible"] is not False:
        raise ValueError("Review-only receipt required")
    for field in ("nonce", "request_sha256", "result_sha256", "cli_sha256"):
        _sha(payload[field])
    for field in ("source_pins", "transcript_pins"):
        pins = payload[field]
        if not isinstance(pins, dict) or not pins:
            raise ValueError("Nonempty evidence pins required")
        for name, pin in pins.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Invalid evidence name")
            _sha(pin)
    if set(payload["transcript_pins"]) != {"stdin", "stdout", "stderr", "command", "schema", "final_message"}:
        raise ValueError("Incomplete transcript evidence")
    if payload["model_observed"] not in ("gpt-5.5", "claude-sonnet-5") or payload["effort_observed"] != "low":
        raise ValueError("Unexpected observed model/effort")


def sign_observation(payload, *, private_key, key_id: str) -> dict:
    """Sign a host observation; caller must establish all facts before signing."""
    payload = json.loads(json.dumps(payload, allow_nan=False))
    _validate(payload)
    if not isinstance(key_id, str) or not key_id.strip():
        raise ValueError("Signer key id required")
    body = {"key_id": key_id, "observation": payload}
    signature = private_key.sign((KIND + "\0" + digest(body)).encode())
    return {**body, "signature_base64": base64.b64encode(signature).decode()}


def capture_observation(*, request: dict, result: dict, cli_sha256: str,
                        source_pins: dict, transcripts: dict, nonce: str) -> dict:
    """Bind successful runner output for later review; do not sign or admit it."""
    if request.get("role") != "judge":
        raise ValueError("Judge request required")
    if set(transcripts) != {"stdin", "stdout", "stderr", "command", "schema", "final_message"}:
        raise ValueError("Complete transcript required")
    if any(not isinstance(value, bytes) for value in transcripts.values()):
        raise ValueError("Transcript inputs must be exact bytes")
    def unique_pairs(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError("Duplicate final-message JSON key")
            value[key] = item
        return value

    def reject_constant(value):
        raise ValueError("Nonfinite final-message JSON value")

    final = json.loads(transcripts["final_message"], object_pairs_hook=unique_pairs,
                       parse_constant=reject_constant)
    model = request.get("model", "gpt-5.5")
    if model == "sonnet":
        if (transcripts["stdout"] != transcripts["final_message"] or not isinstance(final, dict)
                or final.get("type") != "result" or final.get("subtype") != "success"
                or final.get("is_error") is not False
                or set(final.get("modelUsage", {})) not in ({"claude-sonnet-5"}, {"claude-sonnet-5-5"})
                or type(final.get("num_turns")) is not int or not 1 <= final["num_turns"] <= 100):
            raise ValueError("Missing or ambiguous Sonnet runtime identity")
        command = json.loads(transcripts["command"], object_pairs_hook=unique_pairs,
                             parse_constant=reject_constant)
        if not isinstance(command, list):
            raise ValueError("Invalid Sonnet command")
        for flag, expected in (("--model", "sonnet"), ("--effort", "low"),
                               ("--max-turns", "100"), ("--tools", "")):
            if command.count(flag) != 1 or command.index(flag)+1 >= len(command) or command[command.index(flag)+1] != expected:
                raise ValueError("Unexpected Sonnet command identity/limits")
        final = final.get("structured_output")
    elif model != "gpt-5.5":
        raise ValueError("Unexpected requested judge")
    # The raw final message stays bound byte-for-byte via the transcripts. The
    # recorded result may differ only by the deterministic D-20261002-02 downgrade.
    if digest(downgrade_inconsistent_accepts(final)) != digest(result):
        raise ValueError("Final-message result mismatch")
    lines = transcripts["stderr"].decode("utf-8", errors="strict").splitlines()
    for prefix, expected in (("model:", "model: gpt-5.5"),
                             ("reasoning effort:", "reasoning effort: low")):
        if model == "gpt-5.5" and [line for line in lines if line.startswith(prefix)] != [expected]:
            raise ValueError("Missing or ambiguous CLI runtime identity")
    observation = {"kind": KIND, "nonce": nonce,
        "request_sha256": digest(request), "result_sha256": digest(result),
        "cli_sha256": cli_sha256, "source_pins": dict(source_pins),
        "transcript_pins": {name: hashlib.sha256(raw).hexdigest() for name, raw in transcripts.items()},
        "model_observed": "claude-sonnet-5" if model == "sonnet" else "gpt-5.5",
        "effort_observed": "low", "training_eligible": False}
    _validate(observation)
    return observation


def verify_observation(envelope, *, public_key: Ed25519PublicKey, expected_key_id: str,
                       expected_observation: dict, used_nonces: MutableSet[str]) -> dict:
    """Authenticate exact host evidence under an explicitly supplied review key.

    Returns no admission boolean. The caller must serialize persistent replay
    checks/updates; an in-memory set is sufficient only for isolated tests.
    """
    if not isinstance(envelope, dict) or set(envelope) != {"key_id", "observation", "signature_base64"}:
        raise ValueError("Invalid CLI receipt envelope")
    _validate(expected_observation)
    _validate(envelope["observation"])
    if not isinstance(expected_key_id, str) or not expected_key_id.strip() or envelope["key_id"] != expected_key_id:
        raise ValueError("Unexpected signer")
    if digest(envelope["observation"]) != digest(expected_observation):
        raise ValueError("Observation does not match expected evidence")
    try:
        signature = base64.b64decode(envelope["signature_base64"], validate=True)
        if len(signature) != 64 or base64.b64encode(signature).decode() != envelope["signature_base64"]:
            raise ValueError("Noncanonical signature")
        body = {key: envelope[key] for key in ("key_id", "observation")}
        public_key.verify(signature, (KIND + "\0" + digest(body)).encode())
    except (InvalidSignature, ValueError, TypeError) as error:
        raise ValueError("Invalid CLI receipt signature") from error
    nonce = envelope["observation"]["nonce"]
    if nonce in used_nonces:
        raise ValueError("Replayed CLI receipt")
    used_nonces.add(nonce)
    return json.loads(json.dumps(envelope["observation"]))


def verify_and_record(envelope, *, database: sqlite3.Connection,
                      public_key: Ed25519PublicKey, expected_key_id: str,
                      expected_observation: dict) -> dict:
    """Verify and durably consume a receipt in a caller-owned private SQLite DB.

    Caller supplies a disk-backed connection shared by all receipt consumers.
    Do not rotate/delete the database between runs. This transaction records
    receipt consumption only, not corpus admission or provider identity.
    """
    if database.in_transaction:
        raise ValueError("Receipt store requires an independent transaction")
    locations = database.execute("PRAGMA database_list").fetchall()
    if not any(row[1] == "main" and row[2] for row in locations):
        raise ValueError("Disk-backed receipt database required")
    journal = database.execute("PRAGMA main.journal_mode").fetchone()[0]
    synchronous = database.execute("PRAGMA main.synchronous").fetchone()[0]
    if journal not in ("delete", "truncate", "persist", "wal") or synchronous < 2:
        raise ValueError("Receipt database requires disk journal and FULL synchronization")
    observation = verify_observation(
        envelope, public_key=public_key, expected_key_id=expected_key_id,
        expected_observation=expected_observation, used_nonces=set())
    try:
        database.execute("BEGIN IMMEDIATE")
        database.execute("CREATE TABLE IF NOT EXISTS cli_review_receipts "
                         "(nonce TEXT PRIMARY KEY, key_id TEXT NOT NULL, receipt_sha256 TEXT NOT NULL)")
        database.execute("INSERT INTO cli_review_receipts VALUES (?, ?, ?)",
                         (observation["nonce"], expected_key_id, digest(envelope)))
        database.commit()
    except sqlite3.IntegrityError as error:
        database.rollback()
        raise ValueError("Replayed CLI receipt") from error
    except BaseException:
        database.rollback()
        raise
    return observation
