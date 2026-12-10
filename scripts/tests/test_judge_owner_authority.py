from pathlib import Path

import pytest
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from judge_owner_authority import load_certified_judge_key

ROOT = Path(__file__).resolve().parents[2]
RECORD = ROOT / "docs/reference/judge-cli-20260917-01.public.json"
SIGNATURE = RECORD.with_suffix(RECORD.suffix + ".sig")
PIN = "9b053543daaefcd8850ad76bf091edba51775fb7992d52ff9a0f8e930430bdec"


def test_real_owner_certificate():
    key = load_certified_judge_key(RECORD, SIGNATURE,
        expected_key_id="judge-cli-20260917-01", expected_public_key_sha256=PIN)
    assert key.public_bytes(Encoding.Raw, PublicFormat.Raw).hex() == (
        "d5cc5070477158b246601b1959380f89c879a55f91aa9168266fcd9ea58009d8")


@pytest.mark.parametrize("fault", ["record", "signature", "id", "pin"])
def test_changed_certificate_or_policy_rejected(tmp_path, fault):
    record, signature = RECORD, SIGNATURE
    if fault == "record":
        record = tmp_path / "record.json"
        record.write_bytes(RECORD.read_bytes() + b" ")
    if fault == "signature":
        signature = tmp_path / "signature"
        signature.write_bytes(b"invalid signature")
    with pytest.raises(ValueError):
        load_certified_judge_key(record, signature,
            expected_key_id="other" if fault == "id" else "judge-cli-20260917-01",
            expected_public_key_sha256="0" * 64 if fault == "pin" else PIN)
