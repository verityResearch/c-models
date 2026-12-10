"""Verify owner-certified CLI judge keys; no domain-admission authority."""
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from cli_judge_receipt import read_evidence_bytes

OWNER_PUBLIC_KEY = "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIBotpBHOssd+CfU23kdPZ8uZl4/ODZLzktBrvmI8PlaV"
NAMESPACE = "c-models-judge-key-v1"


def load_certified_judge_key(record_path, signature_path, *, expected_key_id,
                             expected_public_key_sha256):
    """Authenticate exact record bytes against the owner's explicitly chosen key.

    Expected judge ID/fingerprint must come from deployment policy, not the
    submitted receipt. A certified key authenticates host observations only.
    """
    raw = read_evidence_bytes(record_path)
    signature = read_evidence_bytes(signature_path)
    with tempfile.TemporaryDirectory(prefix="cmodels-owner-cert-") as directory:
        root = Path(directory)
        allowed = root / "allowed_signers"
        sig = root / "certificate.sig"
        allowed.write_text(f'c-models-owner namespaces="{NAMESPACE}" {OWNER_PUBLIC_KEY}\n')
        sig.write_bytes(signature)
        result = subprocess.run([
            "ssh-keygen", "-Y", "verify", "-f", str(allowed),
            "-I", "c-models-owner", "-n", NAMESPACE, "-s", str(sig),
        ], input=raw, capture_output=True, timeout=10, check=False)
    if result.returncode != 0:
        raise ValueError("Owner judge-key certificate verification failed")

    def pairs(items):
        value = {}
        for key, item in items:
            if key in value:
                raise ValueError("Duplicate certified record key")
            value[key] = item
        return value

    def nonfinite(value):
        raise ValueError("Nonfinite certified record value")

    record = json.loads(raw, object_pairs_hook=pairs, parse_constant=nonfinite)
    if (type(record.get("schema_version")) is not int or record["schema_version"] != 1
            or record.get("key_id") != expected_key_id
            or record.get("algorithm") != "Ed25519"
            or record.get("public_key_encoding") != "raw_hex"
            or record.get("purpose") != "CLI judge host-observation receipts; not provider identity"
            or record.get("training_authority") is not False):
        raise ValueError("Certified judge-key policy mismatch")
    public = bytes.fromhex(record["public_key"])
    fingerprint = hashlib.sha256(public).hexdigest()
    if (len(public) != 32 or fingerprint != expected_public_key_sha256
            or fingerprint != record.get("public_key_sha256")):
        raise ValueError("Certified judge-key fingerprint mismatch")
    return Ed25519PublicKey.from_public_bytes(public)
