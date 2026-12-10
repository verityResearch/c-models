"""Owner-certified, per-sample signature verification for provenance only.

This module authenticates exact sample bytes and evidence references. It does
not run the sample verifier, admit samples, or authorize training by itself.
"""
from __future__ import annotations

import hashlib
import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat, load_pem_private_key

CERT_NAMESPACE = "c-models-training-sample-signer-v1"
SAMPLE_NAMESPACE = b"c-models-training-sample-v1\0"
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
OWNER_SIGNERS = Path(__file__).resolve().parents[1] / "docs/reference/judge-owner.allowed_signers"


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def _no_constant(_value):
    raise ValueError("nonfinite JSON value")


def _utc(value: str) -> datetime:
    if not isinstance(value, str) or not value.endswith("Z"):
        raise ValueError("certificate time must be UTC RFC3339 ending in Z")
    parsed = datetime.fromisoformat(value[:-1] + "+00:00")
    if parsed.utcoffset() != timezone.utc.utcoffset(parsed):
        raise ValueError("certificate time must be UTC")
    return parsed


def _verify_owner_certificate(record_path: Path, signature_path: Path) -> dict:
    raw = record_path.read_bytes()
    signature = signature_path.read_bytes()
    with tempfile.TemporaryDirectory(prefix="cmodels-sample-cert-") as directory:
        root = Path(directory)
        allowed = root / "allowed_signers"
        sig = root / "certificate.sig"
        allowed.write_text(
            f'c-models-owner namespaces="{CERT_NAMESPACE}" {_owner_public_key()}\n',
            encoding="ascii",
        )
        sig.write_bytes(signature)
        result = subprocess.run(
            ["ssh-keygen", "-Y", "verify", "-f", str(allowed), "-I",
             "c-models-owner", "-n", CERT_NAMESPACE, "-s", str(sig)],
            input=raw, capture_output=True, timeout=10, check=False,
        )
    if result.returncode:
        raise ValueError("owner sample-signer certificate verification failed")
    _, record = _read_json_bytes(raw)
    required = {
        "schema_version", "key_id", "algorithm", "public_key_encoding",
        "public_key", "public_key_sha256", "purpose", "status",
        "not_before", "not_after", "retired_at", "revoked_at",
        "reason",
    }
    if not isinstance(record, dict) or set(record) != required:
        raise ValueError("sample-signer certificate schema mismatch")
    if (type(record["schema_version"]) is not int or record["schema_version"] != 1
            or not isinstance(record["key_id"], str) or not record["key_id"]
            or record["algorithm"] != "Ed25519"
            or record["public_key_encoding"] != "raw_hex"
            or record["purpose"] != "individual training-sample signatures only"
            or not isinstance(record["public_key"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", record["public_key"])):
        raise ValueError("sample-signer certificate policy mismatch")
    public = bytes.fromhex(record["public_key"])
    digest = hashlib.sha256(public).hexdigest()
    if (len(public) != 32 or record["public_key_sha256"] != digest
            or not HEX64.fullmatch(record["public_key_sha256"])):
        raise ValueError("sample-signer public-key fingerprint mismatch")
    if record["status"] not in {"active", "retired", "revoked"}:
        raise ValueError("unknown sample-signer lifecycle state")
    start = _utc(record["not_before"])
    end = _utc(record["not_after"])
    if end <= start:
        raise ValueError("invalid sample-signer validity interval")
    for field in ("retired_at", "revoked_at"):
        if record[field] is not None:
            _utc(record[field])
    if record["status"] == "active" and (record["retired_at"] or record["revoked_at"]):
        raise ValueError("active signer cannot have retirement/revocation time")
    if record["status"] == "retired" and (not record["retired_at"] or record["revoked_at"]):
        raise ValueError("retired signer lifecycle fields mismatch")
    if record["status"] == "revoked" and not record["revoked_at"]:
        raise ValueError("revoked signer requires revocation time")
    if not isinstance(record["reason"], str):
        raise ValueError("certificate reason must be text")
    record["_public_key_bytes"] = public
    return record


def sample_signing_payload(sample: bytes, *, sample_id: str,
                           evidence_sha256: str, key_id: str,
                           public_key_sha256: str, signing_time: str) -> bytes:
    """Return deterministic, length-delimited bytes to sign for one sample."""
    if not isinstance(sample, bytes):
        raise TypeError("sample must be exact bytes")
    if not isinstance(sample_id, str) or not sample_id or "\0" in sample_id:
        raise ValueError("sample_id must be nonempty text without NUL")
    if not isinstance(evidence_sha256, str) or not HEX64.fullmatch(evidence_sha256):
        raise ValueError("evidence_sha256 must be lowercase SHA-256 hex")
    if not isinstance(key_id, str) or not key_id or "\0" in key_id:
        raise ValueError("key_id must be nonempty text without NUL")
    if not isinstance(public_key_sha256, str) or not HEX64.fullmatch(public_key_sha256):
        raise ValueError("public_key_sha256 must be lowercase SHA-256 hex")
    _utc(signing_time)
    sample_hash = hashlib.sha256(sample).hexdigest().encode("ascii")
    id_bytes = sample_id.encode("utf-8")
    evidence = evidence_sha256.encode("ascii")
    key = key_id.encode("utf-8")
    timestamp = signing_time.encode("ascii")
    fingerprint = public_key_sha256.encode("ascii")
    return (SAMPLE_NAMESPACE + len(id_bytes).to_bytes(4, "big") + id_bytes
            + sample_hash + evidence + len(key).to_bytes(2, "big") + key
            + fingerprint + len(timestamp).to_bytes(2, "big") + timestamp)


def create_signature_envelope(*, key_id: str, public_key_sha256: str,
                              signing_time: str, signature: bytes) -> bytes:
    """Serialize a signature produced by an active, separately held key."""
    if not key_id or not isinstance(key_id, str):
        raise ValueError("key_id must be nonempty text")
    if not isinstance(public_key_sha256, str) or not HEX64.fullmatch(public_key_sha256):
        raise ValueError("public_key_sha256 must be lowercase SHA-256 hex")
    _utc(signing_time)
    if not isinstance(signature, bytes) or len(signature) != 64:
        raise ValueError("Ed25519 signature must be 64 bytes")
    return (json.dumps({
        "schema_version": 1,
        "key_id": key_id,
        "public_key_sha256": public_key_sha256,
        "signing_time": signing_time,
        "signature_hex": signature.hex(),
    }, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")


def verify_sample_signature(sample: bytes, signature: bytes, *, sample_id: str,
                            evidence_sha256: str, certificate_path: Path,
                            certificate_signature_path: Path,
                            policy_time: str | None = None) -> dict:
    """Verify signature validity separately from new-admission eligibility.

    `policy_time` is an explicit UTC RFC3339 timestamp. Historical verification
    checks cryptographic validity and certificate validity at signing_time;
    admission eligibility is evaluated at `policy_time` (defaults to now).
    """
    if not isinstance(signature, bytes):
        raise TypeError("signature must be exact bytes")
    cert = _verify_owner_certificate(certificate_path, certificate_signature_path)
    _, parsed = _read_json_bytes(signature)
    if (not isinstance(parsed, dict) or set(parsed) != {
            "schema_version", "key_id", "public_key_sha256", "signing_time", "signature_hex"}
            or type(parsed["schema_version"]) is not int or parsed["schema_version"] != 1
            or not isinstance(parsed["key_id"], str)
            or parsed["key_id"] != cert["key_id"]
            or not isinstance(parsed["public_key_sha256"], str)
            or parsed["public_key_sha256"] != cert["public_key_sha256"]
            or not HEX64.fullmatch(parsed["public_key_sha256"])
            or not isinstance(parsed["signature_hex"], str)
            or not re.fullmatch(r"[0-9a-f]{128}", parsed["signature_hex"])):
        raise ValueError("sample signature envelope mismatch")
    signed_at = _utc(parsed["signing_time"])
    try:
        raw_signature = bytes.fromhex(parsed["signature_hex"])
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid signature encoding") from exc
    try:
        Ed25519PublicKey.from_public_bytes(cert["_public_key_bytes"]).verify(
            raw_signature,
            sample_signing_payload(sample, sample_id=sample_id,
                                   evidence_sha256=evidence_sha256,
                                   key_id=cert["key_id"],
                                   public_key_sha256=cert["public_key_sha256"],
                                   signing_time=parsed["signing_time"]),
        )
    except Exception as exc:
        raise ValueError("sample signature verification failed") from exc
    start, end = _utc(cert["not_before"]), _utc(cert["not_after"])
    if not start <= signed_at <= end:
        raise ValueError("signature time outside signer certificate validity")
    when = _utc(policy_time) if policy_time is not None else datetime.now(timezone.utc)
    lifecycle_at = _utc(cert["revoked_at"] or cert["retired_at"]) if (cert["revoked_at"] or cert["retired_at"]) else None
    eligible = (cert["status"] == "active" and start <= when <= end)
    if lifecycle_at and when >= lifecycle_at:
        eligible = False
    return {
        "cryptographically_valid": True,
        "historical_signature_valid": True,
        "new_admission_eligible": eligible,
        "key_id": cert["key_id"],
        "key_status": cert["status"],
        "signing_time": parsed["signing_time"],
        "sample_sha256": hashlib.sha256(sample).hexdigest(),
        "evidence_sha256": evidence_sha256,
    }


def _read_json_bytes(raw: bytes):
    return raw, json.loads(raw, object_pairs_hook=_pairs, parse_constant=_no_constant)


def _owner_public_key() -> str:
    lines = [line for line in OWNER_SIGNERS.read_text(encoding="ascii").splitlines()
             if line.strip() and not line.lstrip().startswith("#")]
    if len(lines) != 1:
        raise ValueError("owner signer trust file must contain exactly one active key")
    fields = shlex.split(lines[0])
    if (len(fields) != 4 or fields[0] != "c-models-owner"
            or not fields[1].startswith("namespaces=") or fields[2] != "ssh-ed25519"):
        raise ValueError("owner signer trust record format mismatch")
    return " ".join(fields[2:4])


def sign_sample(sample: bytes, *, sample_id: str, evidence_sha256: str,
                private_key_path: Path, certificate_path: Path,
                certificate_signature_path: Path,
                signing_time: str | None = None) -> bytes:
    cert = _verify_owner_certificate(certificate_path, certificate_signature_path)
    now = signing_time or datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
    timestamp = _utc(now)
    if (cert["status"] != "active" or not _utc(cert["not_before"]) <= timestamp <= _utc(cert["not_after"])
            or cert["retired_at"] is not None or cert["revoked_at"] is not None):
        raise ValueError("sample signer certificate is not active at signing time")
    password = os.environ.get("TRAINING_SAMPLE_SIGNER_KEY_PASSWORD")
    private = load_pem_private_key(
        private_key_path.read_bytes(),
        password=password.encode("utf-8") if password is not None else None,
    )
    if not hasattr(private, "public_key"):
        raise ValueError("invalid private signing key")
    if not isinstance(private, Ed25519PrivateKey):
        raise ValueError("sample signer private key must be Ed25519")
    pub_bytes = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    if hashlib.sha256(pub_bytes).hexdigest() != cert["public_key_sha256"]:
        raise ValueError("private key does not match owner-certified signer")
    payload = sample_signing_payload(
        sample, sample_id=sample_id, evidence_sha256=evidence_sha256,
        key_id=cert["key_id"], public_key_sha256=cert["public_key_sha256"],
        signing_time=now,
    )
    return create_signature_envelope(
        key_id=cert["key_id"], public_key_sha256=cert["public_key_sha256"],
        signing_time=now, signature=private.sign(payload),
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sign = sub.add_parser("sign")
    verify = sub.add_parser("verify")
    for command in (sign, verify):
        command.add_argument("sample", type=Path)
        command.add_argument("signature", type=Path)
        command.add_argument("--sample-id", required=True)
        command.add_argument("--evidence-sha256", required=True)
        command.add_argument("--certificate", type=Path, required=True)
        command.add_argument("--certificate-signature", type=Path, required=True)
    sign.add_argument("--private-key", type=Path, required=True)
    verify.add_argument("--policy-time")
    verify.add_argument("--require-admission-eligible", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command == "sign":
            output = sign_sample(
                args.sample.read_bytes(), sample_id=args.sample_id,
                evidence_sha256=args.evidence_sha256,
                private_key_path=args.private_key,
                certificate_path=args.certificate,
                certificate_signature_path=args.certificate_signature,
            )
            args.signature.parent.mkdir(parents=True, exist_ok=True)
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(
                        dir=args.signature.parent, prefix=".sample-signature-",
                        delete=False) as handle:
                    temporary = Path(handle.name)
                    handle.write(output)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.link(temporary, args.signature)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
            print(f"signed {args.sample} -> {args.signature}")
            return 0
        result = verify_sample_signature(
            args.sample.read_bytes(), args.signature.read_bytes(),
            sample_id=args.sample_id, evidence_sha256=args.evidence_sha256,
            certificate_path=args.certificate,
            certificate_signature_path=args.certificate_signature,
            policy_time=args.policy_time,
        )
        print(json.dumps(result, sort_keys=True))
        return 0 if (result["new_admission_eligible"] or not args.require_admission_eligible) else 4
    except (OSError, ValueError, TypeError, json.JSONDecodeError, subprocess.SubprocessError) as exc:
        print(f"training-sample-signature: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
