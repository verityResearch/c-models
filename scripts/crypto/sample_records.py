#!/usr/bin/env python3
"""Create and validate self-contained, OpenPGP-signed training-sample records."""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding, rsa

ROOT = Path(__file__).resolve().parents[2]
KMS_VERSION = (
    "projects/example-project/locations/us-central1/keyRings/"
    "my-gpg-keyring/cryptoKeys/example-key/cryptoKeyVersions/1"
)
KMS_ALGORITHM = "RSA_SIGN_PKCS1_4096_SHA256"
KMS_PUBLIC_SHA256 = "35a69ad8a069f7d357a8ec8e24eb40ecdce9b85034da22b201385d6b4188611f"
KMS_PUBLIC_PATH = ROOT / "docs/reference/training_sample_approval_kms.public.pem"
REGISTRY_PATH = ROOT / "docs/reference/training_sample_signers.v2.json"
REGISTRY_SIGNATURE_PATH = Path(str(REGISTRY_PATH) + ".sig")
ARTIFACT_KIND = "c-models-training-sample-openpgp-v1"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _no_constant(value):
    raise ValueError(f"nonfinite JSON value {value}")


def _json(raw: bytes):
    return json.loads(raw, object_pairs_hook=_pairs, parse_constant=_no_constant)


def _canonical(value: dict) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode()


def _utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("timestamp must be UTC RFC3339 ending in Z")
    parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("timestamp must be UTC")
    return parsed


def _kms_public_key():
    pem = KMS_PUBLIC_PATH.read_bytes()
    key = serialization.load_pem_public_key(pem)
    digest = hashlib.sha256(key.public_bytes(
        serialization.Encoding.DER,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    )).hexdigest()
    if digest != KMS_PUBLIC_SHA256 or not isinstance(key, rsa.RSAPublicKey) or key.key_size != 4096:
        raise ValueError("pinned KMS approval public key mismatch")
    return key


def _verify_kms_record(raw: bytes, signature: bytes) -> dict:
    try:
        _kms_public_key().verify(signature, raw, padding.PKCS1v15(), hashes.SHA256())
    except Exception as exc:
        raise ValueError("KMS approval signature verification failed") from exc
    return _json(raw)


def _load_registry() -> dict:
    record = _verify_kms_record(REGISTRY_PATH.read_bytes(), REGISTRY_SIGNATURE_PATH.read_bytes())
    if (not isinstance(record, dict) or set(record) != {"schema_version", "generated_at", "approval_key_version", "signers"}
            or type(record["schema_version"]) is not int or record["schema_version"] != 2
            or record["approval_key_version"] != KMS_VERSION or not isinstance(record["signers"], list)):
        raise ValueError("KMS signer registry schema/pin mismatch")
    _utc(record["generated_at"])
    by_id = {}
    fields = {"key_id", "certificate_path", "public_key_path", "fingerprint",
              "public_key_sha256", "status", "not_before", "not_after",
              "retired_at", "revoked_at", "reason"}
    for entry in record["signers"]:
        if (not isinstance(entry, dict) or set(entry) != fields
                or not isinstance(entry["key_id"], str) or not entry["key_id"]
                or not isinstance(entry["fingerprint"], str)
                or not re.fullmatch(r"[A-F0-9]{40,64}", entry["fingerprint"])
                or not isinstance(entry["public_key_sha256"], str)
                or not HEX64.fullmatch(entry["public_key_sha256"])
                or entry["status"] not in {"active", "retired", "revoked"}
                or not isinstance(entry["reason"], str)):
            raise ValueError("KMS signer registry entry malformed")
        for path_name in ("certificate_path", "public_key_path"):
            path = Path(entry[path_name])
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("registry paths must be repository-relative")
            resolved = (ROOT / path).resolve()
            if ROOT not in resolved.parents or not resolved.is_file():
                raise ValueError("registry path missing or escapes repository")
        start, end = _utc(entry["not_before"]), _utc(entry["not_after"])
        if end <= start:
            raise ValueError("invalid signer validity interval")
        for field in ("retired_at", "revoked_at"):
            if entry[field] is not None:
                _utc(entry[field])
        if entry["status"] == "active" and (entry["retired_at"] or entry["revoked_at"]):
            raise ValueError("active signer has retirement/revocation timestamp")
        if entry["status"] == "retired" and (not entry["retired_at"] or entry["revoked_at"]):
            raise ValueError("retired signer lifecycle mismatch")
        if entry["status"] == "revoked" and not entry["revoked_at"]:
            raise ValueError("revoked signer requires timestamp")
        if entry["key_id"] in by_id:
            raise ValueError("duplicate signer key_id")
        by_id[entry["key_id"]] = entry
    record["_by_id"] = by_id
    return record


def _gpg_key_details(pubkey: bytes) -> tuple[str, int, int]:
    with tempfile.TemporaryDirectory(prefix="sample-pubkey-") as directory:
        home = Path(directory) / "gnupg"
        home.mkdir(mode=0o700)
        path = Path(directory) / "signer.asc"
        path.write_bytes(pubkey)
        result = subprocess.run([
            "gpg", "--homedir", str(home), "--batch", "--with-colons",
            "--import-options", "show-only", "--dry-run", "--import", str(path),
        ], capture_output=True, text=True, timeout=30, check=False)
    if result.returncode:
        raise ValueError("embedded OpenPGP public key is invalid")
    primaries = [line.split(":") for line in result.stdout.splitlines() if line.startswith("pub:")]
    fingerprints = [line.split(":")[9] for line in result.stdout.splitlines() if line.startswith("fpr:")]
    if len(primaries) != 1 or len(fingerprints) != 1:
        raise ValueError("expected exactly one OpenPGP primary key")
    return fingerprints[0], int(primaries[0][3]), int(primaries[0][2])


def _validate_certificate(cert: dict, pubkey: bytes, entry: dict) -> str:
    required = {"schema_version", "key_id", "format", "algorithm", "bits", "fingerprint",
                "public_key_encoding", "public_key_file", "public_key_sha256", "purpose",
                "status", "not_before", "not_after", "retired_at", "revoked_at", "reason",
                "approval_key_version", "approval_algorithm"}
    if not isinstance(cert, dict) or set(cert) != required:
        raise ValueError("sample signer approval record schema mismatch")
    fp, algo, bits = _gpg_key_details(pubkey)
    pub_digest = hashlib.sha256(pubkey).hexdigest()
    if (type(cert["schema_version"]) is not int or cert["schema_version"] != 1
            or cert["format"] != "OpenPGP" or cert["algorithm"] != "RSA" or cert["bits"] != 4096
            or algo != 1 or bits != 4096
            or cert["public_key_encoding"] != "OpenPGP ASCII armor"
            or cert["purpose"] != "standalone OpenPGP signatures on individual training-sample records"
            or cert["approval_key_version"] != KMS_VERSION
            or cert["approval_algorithm"] != KMS_ALGORITHM
            or cert["key_id"] != entry["key_id"] or cert["fingerprint"] != fp
            or cert["public_key_sha256"] != pub_digest
            or entry["fingerprint"] != fp or entry["public_key_sha256"] != pub_digest
            or cert["public_key_file"] != Path(entry["public_key_path"]).name):
        raise ValueError("KMS-approved sample signer does not match exact OpenPGP public key")
    return fp


def _cert_bytes(entry: dict) -> tuple[bytes, dict]:
    cert_path = ROOT / entry["certificate_path"]
    cert_raw = cert_path.read_bytes()
    cert_sig = Path(str(cert_path) + ".sig").read_bytes()
    cert = _verify_kms_record(cert_raw, cert_sig)
    pubkey = (ROOT / entry["public_key_path"]).read_bytes()
    _validate_certificate(cert, pubkey, entry)
    return cert_raw, cert


def _active_entry(key_id: str | None = None) -> tuple[dict, dict, bytes]:
    registry = _load_registry()
    now = datetime.now(timezone.utc)
    active = [item for item in registry["signers"] if item["status"] == "active"
              and item["retired_at"] is None and item["revoked_at"] is None
              and _utc(item["not_before"]) <= now <= _utc(item["not_after"])]
    if key_id is not None:
        active = [item for item in active if item["key_id"] == key_id]
    if len(active) != 1:
        raise ValueError("select exactly one active signer from the KMS-signed registry")
    entry = active[0]
    cert_raw, cert = _cert_bytes(entry)
    if cert["status"] != "active" or cert["fingerprint"] != entry["fingerprint"]:
        raise ValueError("active registry entry does not match its approved certificate")
    pub = (ROOT / entry["public_key_path"]).read_bytes()
    return entry, cert, pub


def _safe_output(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".signed-sample-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sign_sample(args) -> None:
    if not HEX64.fullmatch(args.evidence_sha256):
        raise ValueError("evidence SHA-256 must be lowercase hex")
    sample = args.sample.read_bytes()
    entry, cert, pubkey = _active_entry(args.key_id)
    gnupghome = Path(args.gnupghome).expanduser().resolve()
    if not gnupghome.is_dir() or gnupghome.stat().st_mode & 0o077:
        raise ValueError("GNUPGHOME must exist and be private (mode 700)")
    status = subprocess.run([
        "gpg", "--homedir", str(gnupghome), "--batch", "--with-colons",
        "--list-secret-keys", entry["fingerprint"],
    ], capture_output=True, text=True, timeout=30, check=False)
    if status.returncode or entry["fingerprint"] not in status.stdout:
        raise ValueError("active KMS-approved sample signing secret key is unavailable")
    now = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    payload = {
        "schema_version": 1,
        "artifact_type": ARTIFACT_KIND,
        "sample_id": args.sample_id,
        "sample_base64": base64.b64encode(sample).decode("ascii"),
        "sample_sha256": hashlib.sha256(sample).hexdigest(),
        "evidence_sha256": args.evidence_sha256,
        "signing_time": now,
        "signer_certificate_base64": base64.b64encode((ROOT / entry["certificate_path"]).read_bytes()).decode("ascii"),
        "signer_certificate_signature_base64": base64.b64encode(Path(str(ROOT / entry["certificate_path"]) + ".sig").read_bytes()).decode("ascii"),
        "signer_public_key_base64": base64.b64encode(pubkey).decode("ascii"),
        "signer_key_id": entry["key_id"],
    }
    payload_bytes = _canonical(payload)
    with tempfile.TemporaryDirectory(prefix="sample-record-sign-") as directory:
        plain = Path(directory) / "record.json"
        signed = Path(directory) / "record.asc"
        plain.write_bytes(payload_bytes)
        result = subprocess.run([
            "gpg", "--homedir", str(gnupghome), "--batch", "--yes", "--no-tty",
            "--pinentry-mode", "loopback", "--passphrase", "", "--local-user", entry["fingerprint"],
            "--armor", "--sign", "--output", str(signed), str(plain),
        ], capture_output=True, text=True, timeout=60, check=False)
        if result.returncode:
            raise ValueError("GPG sample signing failed: " + result.stderr.strip())
        _safe_output(args.output, signed.read_bytes())


def verify_sample(args) -> dict:
    if not args.artifact.is_file() or args.artifact.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("signed sample asset exceeds 64 MiB limit")
    registry = _load_registry()
    with tempfile.TemporaryDirectory(prefix="sample-record-verify-") as directory:
        root = Path(directory)
        home = root / "gnupg"
        home.mkdir(mode=0o700)
        plain = root / "record.json"
        # First extraction is untrusted input. Its KMS approval and GPG signature
        # are validated below before the artifact is accepted.
        extracted = subprocess.run([
            "gpg", "--homedir", str(home), "--batch", "--no-tty", "--output", str(plain),
            "--decrypt", str(args.artifact),
        ], capture_output=True, timeout=60, check=False)
        if extracted.returncode and not plain.is_file():
            raise ValueError("OpenPGP signed message did not yield a payload")
        if not plain.is_file():
            raise ValueError("OpenPGP signed message did not yield a payload")
        payload_raw = plain.read_bytes()
    payload = _json(payload_raw)
    required = {"schema_version", "artifact_type", "sample_id", "sample_base64", "sample_sha256",
                "evidence_sha256", "signing_time", "signer_certificate_base64",
                "signer_certificate_signature_base64", "signer_public_key_base64", "signer_key_id"}
    if (not isinstance(payload, dict) or set(payload) != required
            or type(payload["schema_version"]) is not int or payload["schema_version"] != 1
            or payload["artifact_type"] != ARTIFACT_KIND
            or not isinstance(payload["sample_id"], str) or not payload["sample_id"]
            or not isinstance(payload["evidence_sha256"], str) or not HEX64.fullmatch(payload["evidence_sha256"])):
        raise ValueError("signed training-sample payload schema mismatch")
    try:
        sample = base64.b64decode(payload["sample_base64"], validate=True)
        cert_raw = base64.b64decode(payload["signer_certificate_base64"], validate=True)
        cert_sig = base64.b64decode(payload["signer_certificate_signature_base64"], validate=True)
        pubkey = base64.b64decode(payload["signer_public_key_base64"], validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("invalid sample asset base64 encoding") from exc
    if not isinstance(payload["sample_sha256"], str) or not HEX64.fullmatch(payload["sample_sha256"]):
        raise ValueError("invalid embedded sample digest")
    if hashlib.sha256(sample).hexdigest() != payload["sample_sha256"]:
        raise ValueError("embedded sample digest mismatch")
    cert = _verify_kms_record(cert_raw, cert_sig)
    # The signed approval file is resolved from the registry by matching the
    # certificate digest and identity; the embedded copy is exact-byte bound.
    entry = registry["_by_id"].get(payload["signer_key_id"])
    fingerprint, algo, bits = _gpg_key_details(pubkey)
    digest = hashlib.sha256(pubkey).hexdigest()
    if (algo != 1 or bits != 4096 or entry is None or entry["fingerprint"] != fingerprint
            or entry["public_key_sha256"] != digest
            or cert.get("key_id") != payload["signer_key_id"]):
        raise ValueError("embedded signer key is not KMS-approved for this identity")
    _validate_certificate(cert, pubkey, entry)
    cert_digest = hashlib.sha256(cert_raw).hexdigest()
    if cert_digest != hashlib.sha256((ROOT / entry["certificate_path"]).read_bytes()).hexdigest():
        raise ValueError("embedded signer approval differs from repository-approved certificate")
    signer_start, signer_end = _utc(cert["not_before"]), _utc(cert["not_after"])
    signed_at = _utc(payload["signing_time"])
    if not signer_start <= signed_at <= signer_end:
        raise ValueError("sample signature time outside approved signer validity")
    with tempfile.TemporaryDirectory(prefix="sample-gpg-verify-") as directory:
        home = Path(directory)
        home.chmod(0o700)
        pub_path = home / "signer.asc"
        pub_path.write_bytes(pubkey)
        imported = subprocess.run([
            "gpg", "--homedir", str(home), "--batch", "--no-tty", "--import", str(pub_path),
        ], capture_output=True, text=True, timeout=30, check=False)
        if imported.returncode:
            raise ValueError("could not import embedded approved GPG signer")
        result = subprocess.run([
            "gpg", "--homedir", str(home), "--batch", "--no-tty", "--status-fd=1",
            "--verify", str(args.artifact),
        ], capture_output=True, text=True, timeout=60, check=False)
        validsig = [line.split() for line in result.stdout.splitlines()
                    if line.startswith("[GNUPG:] VALIDSIG ")]
        if result.returncode or len(validsig) != 1 or validsig[0][2] != fingerprint:
            raise ValueError("standalone GPG signature verification failed or used another key")
        try:
            signature_epoch = int(validsig[0][4])
        except (IndexError, ValueError) as exc:
            raise ValueError("GPG signature timestamp missing") from exc
    if int(signed_at.timestamp()) != signature_epoch:
        raise ValueError("signed payload timestamp does not match OpenPGP signature time")
    now = _utc(args.policy_time) if args.policy_time else datetime.now(timezone.utc)
    eligible = bool(
        entry["status"] == "active"
        and entry["retired_at"] is None and entry["revoked_at"] is None
        and _utc(entry["not_before"]) <= now <= _utc(entry["not_after"])
        and _utc(entry["not_before"]) <= signed_at <= _utc(entry["not_after"])
    )
    return {
        "gpg_signature_valid": True,
        "historical_signature_valid": True,
        "new_admission_eligible": eligible,
        "key_id": payload["signer_key_id"],
        "fingerprint": fingerprint,
        "key_status": entry["status"],
        "signing_time": payload["signing_time"],
        "sample_sha256": payload["sample_sha256"],
        "evidence_sha256": payload["evidence_sha256"],
        "registry_generated_at": registry["generated_at"],
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sign = sub.add_parser("sign")
    sign.add_argument("sample", type=Path)
    sign.add_argument("output", type=Path)
    sign.add_argument("--sample-id", required=True)
    sign.add_argument("--evidence-sha256", required=True)
    sign.add_argument("--key-id")
    sign.add_argument("--gnupghome", default=os.environ.get("GNUPGHOME", str(Path.home() / ".gnupg")))
    verify = sub.add_parser("verify")
    verify.add_argument("artifact", type=Path)
    verify.add_argument("--policy-time")
    verify.add_argument("--require-admission-eligible", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "sign":
            sign_sample(args)
            print(f"signed {args.sample} -> {args.output}")
            return 0
        result = verify_sample(args)
        print(json.dumps(result, sort_keys=True))
        return 0 if (result["new_admission_eligible"] or not args.require_admission_eligible) else 4
    except (OSError, ValueError, TypeError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        print(f"sample-records: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
