"""The converter rechecks holdout identities before replacing training JSONL."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from strict_c_holdout_guard import StrictCHoldoutOverlapError  # noqa: E402
from src.generation.converter import (  # noqa: E402
    convert_negatives_to_preference_jsonl,
    convert_to_jsonl,
)


HOLDOUT = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)


def _held_row() -> dict[str, object]:
    rows = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    assert isinstance(rows, list)
    row = copy.deepcopy(rows[0])
    row["verification"] = {"success": True}
    return row


@pytest.mark.parametrize(
    "converter",
    [convert_to_jsonl, convert_negatives_to_preference_jsonl],
)
def test_converter_rejects_overlap_and_preserves_existing_output(
    tmp_path,
    converter,
):
    source = tmp_path / "source.json"
    output = tmp_path / "training.jsonl"
    source.write_text(json.dumps([_held_row()]), encoding="utf-8")
    output.write_bytes(b"PRESERVE\n")
    with pytest.raises(StrictCHoldoutOverlapError, match="exact fingerprint"):
        converter(str(source), str(output))
    assert output.read_bytes() == b"PRESERVE\n"
    assert not (tmp_path / "training.jsonl.tmp").exists()


def test_converter_rejects_holdout_code_in_mutation_reference(tmp_path):
    held = _held_row()
    held_quad = held["quadruplet"]
    assert isinstance(held_quad, dict)
    row = {
        "quadruplet": {
            "instruction": "Repair novel code.",
            "reasoning": (
                "The repair follows ISO C11 6.5 and derives each bounded step."
            ),
            "code": "int novel(int x) { return x + 9; }",
            "original_code": held_quad["code"],
            "testbench": "int main(void) { return 0; }",
            "is_buggy": True,
        },
        "verification": {"success": True},
    }
    source = tmp_path / "source.json"
    output = tmp_path / "training.jsonl"
    source.write_text(json.dumps([row]), encoding="utf-8")
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"original_code.*code skeleton",
    ):
        convert_to_jsonl(str(source), str(output))
    assert not output.exists()
