from __future__ import annotations

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

import english_corpus_ab_impl as english_ab
import run_english_corpus_ab as english_ab_bootstrap
from generate_english_candidates import build_family_candidate


ARCHITECTURE = {
    "d_model": 32,
    "num_heads": 4,
    "n_layers": 2,
    "n_kv_heads": 4,
    "seq_len": 512,
    "rope_theta": 10000.0,
    "d_ff": 128,
    "use_mla": False,
    "use_moe": False,
    "num_experts": 0,
    "moe_top_k": 2,
    "moe_aux_coef": 0.01,
}


def test_bootstrap_holds_authority_before_import(monkeypatch):
    events = []

    class Authority:
        def __enter__(self):
            events.append("held")
            return self

        def __exit__(self, *_args):
            events.append("closed")

        def publish_report(self, _path, _payload):
            events.append("published")

        def report(self):
            return {"git_sha": "bound"}

    class Implementation:
        _BOUND_CODE_SCOPES = english_ab_bootstrap._BOUND_CODE_SCOPES

        @staticmethod
        def prepare_report(_argv, *, code_provenance):
            events.append("implementation")
            assert code_provenance == {"git_sha": "bound"}
            return Path("unused"), {}

    def load(_name):
        assert events == ["held", "modules-clean"]
        assert english_ab_bootstrap.sys.pycache_prefix is not None
        assert not list(
            Path(english_ab_bootstrap.sys.pycache_prefix).iterdir()
        )
        events.append("imported")
        return Implementation

    monkeypatch.setattr(english_ab_bootstrap, "_PreImportAuthority", Authority)
    monkeypatch.setattr(english_ab_bootstrap, "__name__", "__main__")
    monkeypatch.setattr(
        english_ab_bootstrap,
        "_assert_no_preloaded_authority_modules",
        lambda: events.append("modules-clean"),
    )
    monkeypatch.setattr(english_ab_bootstrap.importlib, "import_module", load)

    assert english_ab_bootstrap.main([]) == 0
    assert events == [
        "held",
        "modules-clean",
        "imported",
        "implementation",
        "published",
        "closed",
    ]


def test_preloaded_repo_module_is_rejected(monkeypatch):
    module_name = "_english_ab_hostile_preload"
    module = ModuleType(module_name)
    module.__file__ = str(
        english_ab_bootstrap._REPO / "scripts/generate_english_candidates.py"
    )
    monkeypatch.setitem(sys.modules, module_name, module)

    with pytest.raises(RuntimeError, match=module_name):
        english_ab_bootstrap._assert_no_preloaded_authority_modules()


def test_preloaded_impl_is_rejected_without_origin(monkeypatch):
    module = ModuleType("english_corpus_ab_impl")
    module.__file__ = None
    monkeypatch.setitem(sys.modules, "english_corpus_ab_impl", module)

    with pytest.raises(RuntimeError, match="english_corpus_ab_impl"):
        english_ab_bootstrap._assert_no_preloaded_authority_modules()


def test_bootstrap_refuses_library_invocation():
    with pytest.raises(RuntimeError, match="fresh script process"):
        english_ab_bootstrap.main([])


def test_implementation_exposes_no_publisher_parameter():
    assert "report_publisher" not in english_ab.prepare_report.__code__.co_varnames


def test_preloaded_qualified_topic_is_rejected_without_origin(monkeypatch):
    module_name = "english_topics.family_hostile"
    module = ModuleType(module_name)
    module.__file__ = None
    monkeypatch.setitem(sys.modules, module_name, module)

    with pytest.raises(RuntimeError, match=module_name):
        english_ab_bootstrap._assert_no_preloaded_authority_modules()


def test_actual_authority_sources_include_ignored_python(tmp_path, monkeypatch):
    root = tmp_path / "authority"
    root.mkdir()
    ignored = root / "ignored.py"
    ignored.write_text("raise RuntimeError('must be seen')\n", encoding="utf-8")
    monkeypatch.setattr(english_ab_bootstrap, "_REPO", tmp_path)
    monkeypatch.setattr(
        english_ab_bootstrap, "_BOUND_CODE_SCOPES", ("authority",)
    )

    assert english_ab_bootstrap._actual_authority_sources() == (
        "authority/ignored.py",
    )


def test_bootstrap_retracts_report_when_postcheck_fails(tmp_path):
    authority = english_ab_bootstrap._PreImportAuthority.__new__(
        english_ab_bootstrap._PreImportAuthority
    )
    checks = 0

    def check():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("authority changed")

    authority.assert_unchanged = check
    report = tmp_path / "report.json"

    with pytest.raises(RuntimeError, match="authority changed"):
        authority.publish_report(report, {"unsafe": True})

    assert checks == 2
    assert not report.exists()


def test_bootstrap_does_not_suppress_failed_retraction(tmp_path, monkeypatch):
    authority = english_ab_bootstrap._PreImportAuthority.__new__(
        english_ab_bootstrap._PreImportAuthority
    )
    checks = 0

    def check():
        nonlocal checks
        checks += 1
        if checks == 2:
            raise RuntimeError("authority changed")

    real_unlink = english_ab_bootstrap.os.unlink

    def unlink(path, *args, **kwargs):
        if path == "report.json":
            raise PermissionError("simulated removal denial")
        return real_unlink(path, *args, **kwargs)

    authority.assert_unchanged = check
    monkeypatch.setattr(english_ab_bootstrap.os, "unlink", unlink)
    report = tmp_path / "report.json"

    with pytest.raises(RuntimeError, match="failed to retract unsafe report"):
        authority.publish_report(report, {"unsafe": True})

    assert report.exists()


def _row(index: int):
    return build_family_candidate(index, family_balance="registry")


def _write_dataset(path: Path, rows) -> None:
    path.write_text(json.dumps(list(rows)), encoding="utf-8")


def test_length_matched_baseline_is_deterministic_and_complete():
    baseline_source = [_row(0), _row(1)]
    treatment_source = [*baseline_source, _row(2), _row(3)]
    baseline = [
        {"instruction": row["instruction"], "response": row["response"]}
        for row in baseline_source
    ]
    treatment = [
        {"instruction": row["instruction"], "response": row["response"]}
        for row in treatment_source
    ]
    tokenizer = SimpleNamespace(encode=lambda text: list(text.encode()))

    first, first_stats = english_ab.length_matched_baseline(
        baseline,
        treatment,
        baseline_source,
        treatment_source,
        tokenizer,
        seq_len=4096,
        seed=17,
        max_token_mismatch_ratio=1.0,
    )
    second, second_stats = english_ab.length_matched_baseline(
        baseline,
        treatment,
        baseline_source,
        treatment_source,
        tokenizer,
        seq_len=4096,
        seed=17,
        max_token_mismatch_ratio=1.0,
    )

    assert first == second
    assert first_stats == second_stats
    assert len(first) == len(treatment)
    assert first[:2] == baseline
    assert first_stats["shared_exact_pairs"] == 2
    assert first_stats["baseline_unique_rows_used"] == 2


def test_corpus_relationships_require_strict_superset_and_disjoint_holdout():
    baseline = [_row(0), _row(1)]
    treatment = [*baseline, _row(2), _row(3)]
    holdout = [_row(4), _row(5)]

    result = english_ab.validate_corpus_relationships(
        baseline, treatment, holdout
    )

    assert result["baseline_rows"] == 2
    assert result["treatment_rows"] == 4
    assert result["added_treatment_rows"] == 2
    assert result["holdout_semantic_keys"] == 2
    with pytest.raises(ValueError, match="strict fingerprint superset"):
        english_ab.validate_corpus_relationships(
            baseline, list(baseline), holdout
        )
    with pytest.raises(ValueError, match="holdout fingerprint overlaps"):
        english_ab.validate_corpus_relationships(
            baseline, treatment, [_row(3)]
        )
    unclassified = [{
        "sample": {
            "instruction": "legacy",
            "thought": "legacy formal reasoning marker with enough words",
            "response": "legacy",
        }
    }]
    with pytest.raises(ValueError, match="without a semantic key"):
        english_ab.validate_corpus_relationships(
            unclassified,
            [*unclassified, _row(2)],
            holdout,
        )


def test_classifiable_training_subset_excludes_legacy_rows():
    current = _row(0)
    legacy = {
        "sample": {
            "instruction": "legacy instruction",
            "thought": "legacy thought",
            "response": "legacy response",
        }
    }
    training = [
        {"instruction": "legacy instruction", "response": "legacy response"},
        {"instruction": current["instruction"], "response": current["response"]},
    ]

    source, selected, excluded = english_ab.classifiable_training_subset(
        [legacy, current], training, label="test"
    )

    assert source == [current]
    assert selected == [training[1]]
    assert excluded == [0]


def test_bootstrap_report_refuses_overwrite(tmp_path):
    authority = english_ab_bootstrap._PreImportAuthority.__new__(
        english_ab_bootstrap._PreImportAuthority
    )
    authority.assert_unchanged = lambda: None
    report = tmp_path / "report.json"
    authority.publish_report(report, {"first": True})

    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        authority.publish_report(report, {"first": False})

    assert json.loads(report.read_text(encoding="utf-8")) == {"first": True}


def test_grpo_base_requires_stage_and_exact_digest():
    valid = SimpleNamespace(
        checkpoint_sha256="a" * 64,
        run_config={"stage": "grpo"},
    )
    english_ab.require_grpo_base(valid, "A" * 64)

    with pytest.raises(english_ab.CheckpointMetadataError, match="stage='grpo'"):
        english_ab.require_grpo_base(
            SimpleNamespace(
                checkpoint_sha256="a" * 64,
                run_config={"stage": "milestone1"},
            ),
            "a" * 64,
        )
    with pytest.raises(
        english_ab.CheckpointMetadataError, match="digest differs"
    ):
        english_ab.require_grpo_base(valid, "b" * 64)


def test_accepted_source_rows_requires_exhaustive_converter_decisions():
    rows = [{"id": 0}, {"id": 1}, {"id": 2}]
    telemetry = {
        "schema": "english-conversion-telemetry-v1",
        "source_rows": 3,
        "written_rows": 2,
        "dropped": {"missing_authoritative_verification": 1},
        "admitted_without_verification": 0,
        "admitted_with_invalid_oracle_sidecar": 0,
        "accepted_indices": [0, 2],
        "rejected_indices": {
            "missing_authoritative_verification": [1],
        },
    }

    assert english_ab.accepted_source_rows(
        rows, telemetry, converted_rows=2, label="test"
    ) == [rows[0], rows[2]]

    incomplete = {**telemetry, "rejected_indices": {
        "missing_authoritative_verification": [2],
    }}
    with pytest.raises(ValueError, match="accepted and rejected"):
        english_ab.accepted_source_rows(
            rows, incomplete, converted_rows=2, label="test"
        )


def test_run_binds_inputs_and_size_matches_arms(tmp_path, monkeypatch):
    baseline_path = tmp_path / "baseline.json"
    treatment_path = tmp_path / "treatment-additions.json"
    holdout_path = tmp_path / "holdout.json"
    _write_dataset(baseline_path, [_row(0), _row(1)])
    _write_dataset(treatment_path, [_row(2), _row(3)])
    _write_dataset(holdout_path, [_row(4), _row(5)])
    checkpoint = tmp_path / "base.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    checkpoint.write_bytes(b"checkpoint")
    tokenizer_path.write_bytes(b"tokenizer")

    snapshot = SimpleNamespace(
        tokenizer_sha256="1" * 64,
        checkpoint_sha256="2" * 64,
        sidecar_path=str(tmp_path / "base.train_state.pt"),
        sidecar_sha256="3" * 64,
        run_config={"reasoning_format": "think-v1", "stage": "grpo"},
        read_tokenizer_bytes=lambda: b"tokenizer",
    )
    bundle = SimpleNamespace(
        snapshot=snapshot,
        architecture=ARCHITECTURE,
        state={},
    )

    @contextmanager
    def fake_bundle(*_args, **_kwargs):
        yield bundle

    def converter(
        source,
        output,
        *,
        require_verification,
        report_row_decisions,
    ):
        assert require_verification is True
        assert report_row_decisions is True
        raw = json.loads(Path(source).read_text(encoding="utf-8"))
        with Path(output).open("w", encoding="utf-8") as handle:
            for row in raw:
                handle.write(json.dumps({
                    "instruction": row["instruction"],
                    "response": (
                        f"<think>\n{row['thought']}\n</think>\n"
                        f"{row['response']}"
                    ),
                }, sort_keys=True) + "\n")
        return {
            "schema": "english-conversion-telemetry-v1",
            "source_rows": len(raw),
            "written_rows": len(raw),
            "dropped": {
                "thought_gate": 0,
                "malformed": 0,
                "verification_rejected": 0,
                "missing_authoritative_verification": 0,
                "invalid_oracle_sidecar": 0,
            },
            "admitted_without_verification": 0,
            "admitted_with_invalid_oracle_sidecar": 0,
            "accepted_indices": list(range(len(raw))),
            "rejected_indices": {
                "thought_gate": [],
                "malformed": [],
                "verification_rejected": [],
                "missing_authoritative_verification": [],
                "invalid_oracle_sidecar": [],
            },
        }

    calls = []

    def train_arm(name, training_bytes, holdout_rows, **kwargs):
        rows = [line for line in training_bytes.splitlines() if line]
        calls.append((name, len(rows), len(holdout_rows), kwargs["seed"]))
        accuracy = 0.25 if name == "baseline" else 0.5
        return {
            "training_updates": 2,
            "final_training_metrics": {"loss": 1.0},
            "evaluation": {
                "rows": len(holdout_rows),
                "response_tokens": 8,
                "correct_tokens": int(accuracy * 8),
                "token_accuracy": accuracy,
                "mean_nll": 2.0 - accuracy,
                "perplexity": 1.0,
            },
            "elapsed_seconds": 0.1,
            "device": "cpu",
        }

    monkeypatch.setattr(
        english_ab, "load_checkpoint_consumer_bundle", fake_bundle
    )
    monkeypatch.setattr(
        english_ab.ReasoningTokenizer,
        "from_bytes",
        lambda *_args, **_kwargs: SimpleNamespace(
            vocab_size=128,
            encode=lambda text: text.split(),
        ),
    )
    monkeypatch.setattr(english_ab, "_load_english_converter", lambda: converter)
    monkeypatch.setattr(
        english_ab, "validate_training_jsonl_reasoning_format", lambda *_a, **_k: None
    )
    monkeypatch.setattr(english_ab, "_train_arm", train_arm)
    args = SimpleNamespace(
        base_weights=str(checkpoint),
        expected_base_sha256="2" * 64,
        tokenizer=str(tokenizer_path),
        baseline=str(baseline_path),
        treatment_additions=str(treatment_path),
        holdout=str(holdout_path),
        report=str(tmp_path / "report.json"),
        batch_size=2,
        seed=7,
        max_token_mismatch_ratio=1.0,
        arm_order="baseline-first",
    )

    report = english_ab.run(
        args,
        code_provenance={
            "git_sha": "4" * 40,
            "git_objects": {},
            "held_file_sha256": {},
        },
    )

    assert calls == [("baseline", 4, 2, 7), ("treatment", 4, 2, 7)]
    assert report["membership"]["added_treatment_rows"] == 2
    assert report["training_contract"]["effective_rows_per_arm"] == 4
    assert report["delta"]["token_accuracy"] == pytest.approx(0.25)
    assert report["inputs"]["base_sidecar_sha256"] == "3" * 64
    assert report["token_matching"]["shared_exact_pairs"] == 2
