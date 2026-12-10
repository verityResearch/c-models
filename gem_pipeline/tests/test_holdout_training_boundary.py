"""Prebuilt SFT and preference JSONL cannot bypass holdout disjointness."""

from __future__ import annotations

import io
import json
from pathlib import Path
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = REPO_ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from strict_c_holdout_guard import StrictCHoldoutOverlapError  # noqa: E402
from main import ReasoningModelTrainer, load_preference_pairs  # noqa: E402
from train_tokenizer import (  # noqa: E402
    build_corpus,
    detect_training_jsonl_reasoning_format,
)


HOLDOUT = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)


def _held_code() -> str:
    rows = json.loads(HOLDOUT.read_text(encoding="utf-8"))
    return str(rows[0]["quadruplet"]["code"])


def test_prebuilt_sft_loader_rejects_rendered_holdout_code():
    row = {
        "instruction": "Implement a fresh function.",
        "response": f"<think>\nDerive it.\n</think>\n{_held_code()}",
    }
    stream = io.StringIO(json.dumps(row) + "\n")
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"response.*code skeleton",
    ):
        ReasoningModelTrainer._load_jsonl_sft_rows(
            stream, source_label="prebuilt SFT"
        )


def test_generic_jsonl_loader_rejects_rendered_holdout_code():
    row = {
        "instruction": "Implement a fresh function.",
        "response": f"<think>\nDerive it.\n</think>\n{_held_code()}",
    }
    trainer = object.__new__(ReasoningModelTrainer)
    with pytest.raises(StrictCHoldoutOverlapError, match="code skeleton"):
        trainer.load_jsonl_data(io.StringIO(json.dumps(row) + "\n"))


def test_preference_loader_rejects_rendered_holdout_code():
    row = {
        "prompt": "Choose the correct implementation.",
        "chosen": f"<think>\nCorrect.\n</think>\n{_held_code()}",
        "rejected": "<think>\nIncorrect.\n</think>\nint novel(void){return 0;}",
    }
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"chosen.*code skeleton",
    ):
        load_preference_pairs(io.StringIO(json.dumps(row) + "\n"))


def test_english_training_rows_remain_accepted():
    row = {
        "instruction": "If P then Q and P, what follows?",
        "response": "<think>\nApply modus ponens.\n</think>\nQ",
    }
    stream = io.StringIO(json.dumps(row) + "\n")
    assert ReasoningModelTrainer._load_jsonl_sft_rows(
        stream, source_label="English"
    ) == [
        (
            f"{row['instruction']}\n{row['response']}",
            row["instruction"],
            None,
        )
    ]


def test_tokenizer_validation_rejects_rendered_holdout_code():
    row = {
        "instruction": "Implement a fresh function.",
        "response": f"<think>\nDerive it.\n</think>\n{_held_code()}",
    }
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"response.*code skeleton",
    ):
        detect_training_jsonl_reasoning_format(
            [json.dumps(row)],
            source_label="prebuilt tokenizer input",
        )


def test_tokenizer_corpus_builder_rejects_rendered_holdout_code():
    row = {
        "instruction": "Implement a fresh function.",
        "response": f"<think>\nDerive it.\n</think>\n{_held_code()}",
    }
    source = io.StringIO(json.dumps(row) + "\n")
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"response.*code skeleton",
    ):
        list(build_corpus([source]))
