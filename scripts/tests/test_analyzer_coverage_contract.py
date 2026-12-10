"""The committed coverage contract accounts for every row of the pinned corpus.

This is the arithmetic the closure track is defined by: every one of the 800 rows
is either proved or bound to a named declining class. The census itself needs the
saved corpus, which is evidence rather than source, so the full row-for-row replay
lives in ``scripts/audits/analyzer_replay/reclass.py --check``. What is checkable
from a clone, and checked here, is that the committed document is internally
complete and consistent with the parity baseline manifest.
"""
import json
from pathlib import Path

import pytest

REFERENCE = Path(__file__).resolve().parents[2] / "docs/reference"
CONTRACT = REFERENCE / "analyzer_coverage_contract.json"
BASELINE = REFERENCE / "analyzer_parity_baseline.json"


@pytest.fixture(scope="module")
def contract():
    return json.loads(CONTRACT.read_text())


@pytest.fixture(scope="module")
def baseline():
    return json.loads(BASELINE.read_text())


def test_every_row_is_proved_or_named(contract):
    rows, non_proved = contract["rows"], contract["non_proved"]
    assert rows == 800
    assert len(contract["residual"]) == non_proved
    # Proved rows plus rows carrying at least one named residual is the whole corpus.
    named_rows = {entry["row"] for entry in contract["residual"]}
    assert contract["proved_roots_rows"] + len(named_rows) == rows


def test_every_residual_entry_carries_a_named_blocker(contract):
    for entry in contract["residual"]:
        assert entry["blocker"] and entry["blocker"].strip(), entry
        assert entry["row"], entry
        # A parse or missing-source row has no root; every other must name one.
        if entry["blocker"] not in ("parse blocker", "no active source"):
            assert entry["root"], entry


def test_residual_rows_exist_in_the_parity_baseline(contract, baseline):
    known = set(baseline["row_status"])
    unknown = sorted({e["row"] for e in contract["residual"]} - known)
    assert not unknown, unknown


def test_contract_records_the_analyzer_sources_it_was_measured_on(contract):
    pins = contract["source_pins"]
    assert pins, "the contract must record which analyzer produced it"
    names = {Path(p).name for p in pins}
    assert "forced_edge_state.py" in names and "forced_edge_audit.py" in names
    assert all(len(digest) == 64 for digest in pins.values())


def test_baseline_manifest_is_the_pinned_corpus(baseline):
    assert baseline["rows"] == 800
    assert baseline["inventory_sha256"] == (
        "01498cd96cf8dc8f0bfedf32b5f73e984db85c14722f0808982c46f5e13338a9")
    assert baseline["complete_roots"] == 704, "the v11 baseline frontier is 704"


def test_baseline_carries_no_candidate_sources(baseline):
    """Parity evidence is statuses and bounds; generated C never enters the repo."""
    blob = json.dumps(baseline)
    assert "active_source" not in blob or '"active_source"' not in blob
    for entry in baseline["row_status"].values():
        assert set(entry) <= {"statuses", "active_source_sha256", "roots", "parse_blocker"}


def test_contract_and_baseline_agree_on_what_is_proved(contract, baseline):
    """A row the contract calls fully proved has no blocker in the baseline record."""
    residual_rows = {e["row"] for e in contract["residual"]}
    proved_in_baseline = {
        key for key, entry in baseline["row_status"].items()
        if entry["roots"] and all(v.startswith("PROVED") for v in entry["roots"].values())}
    # Every row the baseline already proved must still be proved: none may appear
    # in the residual. This is the "no proof lost" invariant, checkable offline.
    assert not (proved_in_baseline & residual_rows)
