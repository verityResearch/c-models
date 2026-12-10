"""The parse-abstention ledger accounts for exactly the 11 quarantined rows.

Owner decision (2026-09-18): these are closed sample-format defects, not
analyzer gaps. This checks the committed ledger's shape and coverage from a
clone; it makes no claim about proof, admission, or training eligibility.
"""
import json
from pathlib import Path

import pytest

REFERENCE = Path(__file__).resolve().parents[2] / "docs/reference"
LEDGER = REFERENCE / "analyzer_parse_abstention_ledger.json"

REQUIRED_FIELDS = {
    "row_key_full", "row_key_short", "artifact_path", "parser_failure",
    "construct", "repair_instruction", "repair_kind", "quarantined",
}
VALID_REPAIR_KINDS = {"mechanical", "teacher_regeneration", "needs_closer_trace", "mechanical_shared_parser_config"}


@pytest.fixture(scope="module")
def ledger():
    return json.loads(LEDGER.read_text())


def test_status_and_count(ledger):
    assert ledger["status"] == "closed_sample_format_defect"
    assert ledger["row_count"] == 11
    assert len(ledger["rows"]) == 11


def test_rows_are_unique(ledger):
    keys = [row["row_key_full"] for row in ledger["rows"]]
    assert len(keys) == len(set(keys)) == 11
    shorts = [row["row_key_short"] for row in ledger["rows"]]
    assert len(shorts) == len(set(shorts)) == 11
    for full, short in zip(keys, shorts):
        assert full.endswith(short)


def test_every_row_has_required_fields_and_is_quarantined(ledger):
    for row in ledger["rows"]:
        assert REQUIRED_FIELDS <= set(row), row["row_key_short"]
        assert row["quarantined"] is True
        assert row["repair_kind"] in VALID_REPAIR_KINDS
        assert row["parser_failure"]
        assert row["construct"]
        assert row["repair_instruction"]


def test_no_row_claims_proof_or_admission(ledger):
    banned = ("proved", "admitted", "accepted", "training-eligible", "training_eligible")
    for row in ledger["rows"]:
        blob = json.dumps(row).lower()
        for word in banned:
            assert word not in blob, (row["row_key_short"], word)
