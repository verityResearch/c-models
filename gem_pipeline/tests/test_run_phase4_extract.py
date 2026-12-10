"""run_phase4_disc_strength_ab._extract verified-dataset contract (codex HIGH 1 / MED 2 regressions).

The direct A/B runner must NOT train on rows the canonical converter/merge path rejects: require
verification.success, a finite [0,1] scalar (bool rejected), string fields, and normalize non-string reasoning.
"""
import os
import sys
import inspect
import json
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
from run_phase4_disc_strength_ab import _extract, _corpus_samples  # noqa: E402
import run_phase4_disc_strength_ab  # noqa: E402
from strict_c_holdout_guard import StrictCHoldoutOverlapError  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[2]
HOLDOUT = (
    REPO_ROOT
    / "docs/reports/capability_holdout_v2_20260808/strict_c.json"
)


def test_corpus_samples_accepts_bare_array_and_versioned_wrapper():
    """codex MED 3: the canonical runner accepts a bare array OR a {schema_version, samples}/{data} wrapper."""
    assert _corpus_samples([{"a": 1}]) == [{"a": 1}]
    assert _corpus_samples({"schema_version": 2, "samples": [{"a": 1}]}) == [{"a": 1}]
    assert _corpus_samples({"data": [{"b": 2}]}) == [{"b": 2}]
    assert _corpus_samples({"schema_version": 2}) == []          # no samples -> [] -> caller REFUSEs (fail-closed)


def _sample(success=True, scalar=0.5, reasoning="r", instr="i", code="c"):
    ver = {} if success is None else {"success": success}
    return {"quadruplet": {"instruction": instr, "reasoning": reasoning, "code": code},
            "verification": ver, "difficulty": {"scalar": scalar}}


def test_extract_requires_verification_success():
    assert _extract(_sample(success=True)) is not None
    assert _extract(_sample(success=False)) is None
    assert _extract(_sample(success=None)) is None                 # no success marker -> dropped (HIGH 1)


def test_extract_rejects_out_of_range_and_bool_scalar():
    assert _extract(_sample(scalar=1.5)) is None
    assert _extract(_sample(scalar=-0.1)) is None
    assert _extract(_sample(scalar=True)) is None                  # bool is not a valid scalar
    assert _extract(_sample(scalar=0.0)) is not None               # boundaries ok
    assert _extract(_sample(scalar=1.0)) is not None


def test_extract_normalizes_list_reasoning():
    r = _extract(_sample(reasoning=["a", "b"]))
    assert r is not None
    _, response, _ = r
    assert "['a', 'b']" not in response and "a b" in response       # joined, not Python-repr'd


def test_extract_accepts_valid_row():
    r = _extract(_sample(scalar=0.571))
    assert r == ("i", "<think>r</think>\nc", 0.571)


def test_extract_rejects_protected_holdout_code():
    held = json.loads(HOLDOUT.read_text(encoding="utf-8"))[0]
    sample = {
        "quadruplet": held["quadruplet"],
        "verification": {"success": True},
        "difficulty": {"scalar": 0.5},
    }
    with pytest.raises(
        StrictCHoldoutOverlapError,
        match=r"code.*(?:exact fingerprint|code skeleton)",
    ):
        _extract(sample)


def test_extract_accepts_all_aliases_and_rejects_conflicts():
    for alias in ("reasoning", "thought", "premise", "logic"):
        sample = _sample()
        sample["quadruplet"].pop("reasoning")
        sample["quadruplet"][alias] = "same"
        assert _extract(sample)[1] == "<think>same</think>\nc"

    sample = _sample(reasoning="one")
    sample["quadruplet"]["logic"] = "two"
    assert _extract(sample) is None


def test_extract_skips_nondict_sample_and_quadruplet():
    """codex MED 2: a non-dict row (or non-dict quadruplet) returns None, not a raw AttributeError."""
    assert _extract(["not", "a", "dict"]) is None
    assert _extract("schema_version") is None                      # versioned-wrapper key iteration case
    assert _extract({"quadruplet": ["x"], "verification": {"success": True},
                     "difficulty": {"scalar": 0.5}}) is None


def test_extract_normalizes_dict_reasoning():
    """codex LOW-MED 3: dict reasoning is flattened, not Python-repr'd into the target."""
    _, response, _ = _extract(_sample(reasoning={"step": "why"}))
    assert "{'step'" not in response and "why" in response


def test_phase4_runner_does_not_allocate_unused_reference_model():
    source = inspect.getsource(run_phase4_disc_strength_ab.main)

    assert "with_reference=False" in source


def test_phase4_runner_keeps_one_optimizer_across_epochs():
    source = inspect.getsource(run_phase4_disc_strength_ab.main)

    assert ".run_synthetic_sft(" not in source
    assert "for ep in range(epochs):" in source
    assert "torch.optim.AdamW" in source


def test_phase4_runner_disables_sftgo_scalar_metric_sync():
    source = inspect.getsource(run_phase4_disc_strength_ab.main)

    assert "sync_metrics=False" in source


def test_phase4_runner_uses_causal_forward_fast_path():
    source = inspect.getsource(run_phase4_disc_strength_ab.main)

    assert "trainer.forward_logits(batch.input_ids, None)" in source
    assert "trainer.forward_logits(batch.input_ids, batch.attention_mask)" not in source


def test_phase4_runner_does_not_sync_loss_each_batch():
    source = inspect.getsource(run_phase4_disc_strength_ab.main)

    assert "loss_t.detach().cpu()" not in source
    assert "ep_loss_sum" in source
