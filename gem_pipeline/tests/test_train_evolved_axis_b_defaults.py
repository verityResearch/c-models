import json
import hashlib
import io
import os
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
sys.path.insert(0, GEM)

import train_evolved_weights as tew
import python_source_closure as source_closure
import axis_b_manifest


ARCH_ARGS = [
    "--d-model", "256",
    "--num-heads", "8",
    "--n-layers", "2",
    "--seq-len", "1152",
    "--no-use-moe",
]


class _StopBeforeSave(Exception):
    pass


def _tokenizer():
    tok = mock.MagicMock()
    tok.vocab_size = 4096
    return tok


def _trainer():
    trainer = mock.MagicMock()
    trainer.device = "cpu"
    trainer.run_synthetic_sft.return_value = [{"loss": 1.0}]
    trainer.synthetic_sft_refinement_phase.return_value = [
        {"loss": 0.5, "objective": "dpo"}
    ]
    trainer.model.state_dict.side_effect = _StopBeforeSave("stop before torch.save")
    return trainer


@contextmanager
def _fake_checkpoint_bundle(_checkpoint, tokenizer_path, requested, **_kwargs):
    architecture = {
        "d_model": 256,
        "num_heads": 8,
        "n_layers": 2,
        "n_kv_heads": 8,
        "seq_len": 1152,
        "rope_theta": 10000.0,
        "d_ff": 1024,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    architecture.update({
        key: value for key, value in requested.items() if value is not None})
    yield SimpleNamespace(
        architecture=architecture,
        state={},
        snapshot=SimpleNamespace(
            checkpoint_sha256="f" * 64,
            sidecar_sha256="e" * 64,
            tokenizer_sha256="0" * 64,
            run_config=dict(architecture),
            read_tokenizer_bytes=lambda: b"detached tokenizer",
        ),
    )


def _write_sft_converter(label):
    def _convert(_source, output, **_kwargs):
        with open(output, "w", encoding="utf-8") as handle:
            handle.write(json.dumps({
                "instruction": label,
                "response": "<thought>proof</thought>expected",
            }) + "\n")
    return _convert


def _write_default_preferences(_source, output, **_kwargs):
    with open(output, "w", encoding="utf-8") as handle:
        handle.write(json.dumps({
            "prompt": "default prompt",
            "chosen": "<thought>proof</thought>default chosen",
            "rejected": "<thought>proof</thought>default rejected",
        }) + "\n")
    return True


def _input_paths(tmp_path):
    paths = {
        "base": tmp_path / "combined.pt",
        "tokenizer": tmp_path / "tokenizer.json",
        "c": tmp_path / "c-evolved.json",
        "english": tmp_path / "english-evolved.json",
    }
    for path in paths.values():
        path.write_text("{}", encoding="utf-8")
    return paths


def _write_axis_b_manifest(path, preference_path, pair_count=1):
    root = path.parent
    for relative in source_closure.axis_b_source_entry_paths([103]):
        source = root / relative
        source.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            source.write_text("# closure fixture\n", encoding="utf-8")
    bindings = source_closure.axis_b_source_bindings(root, [103])
    evidence = [{
        "topic": 103,
        "idx": 0,
        "tier": 2,
        "quad_sha256": "1" * 64,
        "admission_result_sha256": "2" * 64,
        "verification_sha256": "3" * 64,
        "admitted": True,
        "verification_success": True,
    }]
    verifier = {
        "container_mode": True,
        "host_execution": False,
        "docker_image_digest": "sha256:" + "4" * 64,
        "gcc_major": 13,
        "c_standard": "c11",
        "compile_flags": list(axis_b_manifest.REQUIRED_GCC_FLAGS),
        "sanitizers": list(axis_b_manifest.REQUIRED_SANITIZERS),
        "bound_execution_checks": True,
    }
    path.write_text(json.dumps({
        "schema_version": axis_b_manifest.MANIFEST_SCHEMA_VERSION,
        "admission": dict(axis_b_manifest.ADMISSION_CONTRACT),
        "output_sha256": hashlib.sha256(preference_path.read_bytes()).hexdigest(),
        "pair_count": pair_count,
        "positive_sample_count": 1,
        "scope": {"tasks": [[103, 0, 2]], "task_count": 1},
        "reference_admission": axis_b_manifest.build_reference_admission_binding(
            evidence, verifier),
        "reference_reconciliation": {
            "profile": axis_b_manifest.REFERENCE_RECONCILIATION_PROFILE,
            "max_rounds": 1,
            "serial": True,
            "initial_failure_count": 0,
            "reconciled_count": 0,
            "entries": [],
            "evidence_sha256": axis_b_manifest.canonical_sha256([]),
        },
        "generator_skips": {},
        "accepted_provenance": [
            {"topic": 103, "idx": 0, "tier": 2, "mode": "off_by_one"}
        ] * pair_count,
        "token_budget_binding": {
            "tokenizer": "tokenizer.json",
            "tokenizer_sha256": "0" * 64,
            "counting": "ReasoningTokenizer.encode(prompt)+encode(response)",
            "seq_len": 1152,
            "headroom": 32,
            "max_tokens": 1120,
            "max_accepted_tokens": 0,
        },
        "source_bindings": bindings,
    }), encoding="utf-8")
    return root / "scripts/topic_families/family_topic_103.py"


@pytest.mark.parametrize(("raw", "message"), [
    (
        '{"prompt":"first","prompt":"last","chosen":"good",'
        '"rejected":"bad"}\n',
        "duplicate JSON key.*prompt",
    ),
    (
        '{"prompt":"p","chosen":"good","rejected":"bad",'
        '"future":NaN}\n',
        "non-finite JSON number.*NaN",
    ),
    (
        '{"prompt":"p","chosen":"good","rejected":"bad",'
        '"future":1e999}\n',
        "non-finite JSON number.*1e999",
    ),
])
def test_strict_preference_input_rejects_ambiguous_json(raw, message):
    with pytest.raises(ValueError, match=message):
        tew.load_preference_pairs(io.StringIO(raw), reject_invalid=True)


@pytest.mark.parametrize(("mutation", "message"), [
    (
        lambda raw: raw.replace(
            '"schema_version": 3',
            '"schema_version": 3, "schema_version": 3',
            1,
        ),
        "duplicate JSON key.*schema_version",
    ),
    (
        lambda raw: raw[:-1] + ', "future": NaN}',
        "non-finite JSON number.*NaN",
    ),
])
def test_prebuilt_axis_b_manifest_rejects_ambiguous_json(
        tmp_path, monkeypatch, mutation, message):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    raw = mutation(manifest.read_text(encoding="utf-8"))

    with pytest.raises(ValueError, match=message):
        tew._validate_prebuilt_axis_b_manifest(
            io.StringIO(raw),
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


def test_prebuilt_axis_b_manifest_rejects_schema_v2_synthetic_reference(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["schema_version"] = 2
    payload["admission"] = "family.gen_negatives(require_admit_c_quad=True)"
    payload.pop("reference_admission")
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match="schema-v3"):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


def test_prebuilt_axis_b_manifest_rejects_rehashed_false_reference_evidence(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    binding = payload["reference_admission"]
    binding["evidence"][0]["admitted"] = False
    binding["evidence_sha256"] = axis_b_manifest.canonical_sha256(
        binding["evidence"])
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match="is not admitted"):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


def test_default_refinement_uses_axis_b_contrastive_pairs_only(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _input_paths(tmp_path)
    out = tmp_path / "evolved.pt"
    pref = tmp_path / "valid_over_invalid.jsonl"
    trainer = _trainer()

    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=_tokenizer()), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tew, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tew, "_load_c_converter",
                           return_value=_write_sft_converter("c")), \
         mock.patch.object(tew, "_load_english_converter",
                           return_value=_write_sft_converter("english")), \
         mock.patch.object(
             tew, "materialize_strict_c_valid_over_invalid_pairs",
             side_effect=_write_default_preferences) as materialize, \
         mock.patch.object(sys, "argv", [
             "train_evolved_weights.py",
             "--base-weights", str(paths["base"]),
             "--tokenizer", str(paths["tokenizer"]),
             "--c-evolved", str(paths["c"]),
             "--eng-evolved", str(paths["english"]),
             "--out", str(out),
             "--strict-c-valid-over-invalid-pairs", str(pref),
         ] + ARCH_ARGS):
        with pytest.raises(_StopBeforeSave):
            tew.main()

    materialize.assert_called_once()
    assert materialize.call_args.kwargs["require_verification"] is True
    refinement_pairs = trainer.synthetic_sft_refinement_phase.call_args.args[0]
    assert [pair["chosen"] for pair in refinement_pairs] == [
        "<thought>proof</thought>default chosen"]


def test_prebuilt_axis_b_is_manifest_bound_and_not_rematerialized(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _input_paths(tmp_path)
    out = tmp_path / "evolved.pt"
    pref = tmp_path / "valid_over_invalid.jsonl"
    manifest = tmp_path / "valid_over_invalid.manifest.json"
    extra = tmp_path / "extra.jsonl"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    extra.write_text(json.dumps({
        "prompt": "extra prompt",
        "chosen": "<thought>proof</thought>extra chosen",
        "rejected": "<thought>proof</thought>extra rejected",
    }) + "\n", encoding="utf-8")
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    trainer = _trainer()

    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=_tokenizer()), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tew, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tew, "_load_c_converter",
                           return_value=_write_sft_converter("c")), \
         mock.patch.object(tew, "_load_english_converter",
                           return_value=_write_sft_converter("english")), \
         mock.patch.object(
             tew, "materialize_strict_c_valid_over_invalid_pairs") as materialize, \
         mock.patch.object(
             tew, "_prepare_evolved_stage_observation",
             wraps=tew._prepare_evolved_stage_observation) as prepare, \
         mock.patch.object(sys, "argv", [
             "train_evolved_weights.py",
             "--base-weights", str(paths["base"]),
             "--tokenizer", str(paths["tokenizer"]),
             "--c-evolved", str(paths["c"]),
             "--eng-evolved", str(paths["english"]),
             "--out", str(out),
             "--strict-c-valid-over-invalid-pairs", str(pref),
             "--use-prebuilt-strict-c-valid-over-invalid",
             "--strict-c-valid-over-invalid-manifest", str(manifest),
             "--extra-preference-pairs", str(extra),
         ] + ARCH_ARGS):
        with pytest.raises(_StopBeforeSave):
            tew.main()

    materialize.assert_not_called()
    refinement_pairs = trainer.synthetic_sft_refinement_phase.call_args.args[0]
    assert [pair["chosen"] for pair in refinement_pairs] == [
        "<thought>proof</thought>default chosen",
        "<thought>proof</thought>extra chosen",
    ]
    preference_inputs = prepare.call_args.kwargs["preference_inputs"]
    assert preference_inputs == [
        {
            "role": "default",
            "path": str(pref),
            "sha256": hashlib.sha256(pref.read_bytes()).hexdigest(),
            "pairs": 1,
            "manifest_path": str(manifest),
            "manifest_sha256": hashlib.sha256(
                manifest.read_bytes()).hexdigest(),
            "manifest_schema_version": axis_b_manifest.MANIFEST_SCHEMA_VERSION,
        },
        {
            "role": "extra",
            "path": str(extra),
            "sha256": hashlib.sha256(extra.read_bytes()).hexdigest(),
            "pairs": 1,
        },
    ]


def test_phase5_control_explicitly_omits_all_preference_refinement(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _input_paths(tmp_path)
    out = tmp_path / "control.pt"
    trainer = _trainer()

    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=_tokenizer()), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tew, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tew, "_load_c_converter",
                           return_value=_write_sft_converter("c")), \
         mock.patch.object(tew, "_load_english_converter",
                           return_value=_write_sft_converter("english")), \
         mock.patch.object(
             tew, "materialize_strict_c_valid_over_invalid_pairs") as materialize, \
         mock.patch.object(sys, "argv", [
             "train_evolved_weights.py",
             "--base-weights", str(paths["base"]),
             "--tokenizer", str(paths["tokenizer"]),
             "--c-evolved", str(paths["c"]),
             "--eng-evolved", str(paths["english"]),
             "--out", str(out),
             "--skip-default-preference-refinement",
             "--seed", "17",
         ] + ARCH_ARGS):
        with pytest.raises(_StopBeforeSave):
            tew.main()

    materialize.assert_not_called()
    trainer.synthetic_sft_refinement_phase.assert_not_called()


def test_phase5_control_rejects_extra_preferences(capsys):
    with mock.patch.object(sys, "argv", [
            "train_evolved_weights.py",
            "--skip-default-preference-refinement",
            "--extra-preference-pairs", "extra.jsonl",
    ]), pytest.raises(SystemExit) as exc:
        tew.main()
    assert exc.value.code == 2
    assert "forbids --extra-preference-pairs" in capsys.readouterr().err


def test_deterministic_training_requires_bound_cublas_environment(
        monkeypatch, capsys):
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with mock.patch.object(sys, "argv", [
            "train_evolved_weights.py", "--deterministic",
    ]), pytest.raises(SystemExit) as exc:
        tew.main()
    assert exc.value.code == 2
    assert "CUBLAS_WORKSPACE_CONFIG=:4096:8" in capsys.readouterr().err


def test_prebuilt_axis_b_manifest_rejects_stale_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    source = _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    source.write_text("after\n", encoding="utf-8")

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match="source digest is stale"):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


def test_prebuilt_axis_b_manifest_rejects_legacy_partial_source_profile(
        tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["source_bindings"].pop("profile")
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match="source-binding profile is stale"):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


@pytest.mark.parametrize(("tokenizer_sha256", "token_budget", "message"), [
    ("1" * 64, 1120, "tokenizer digest is stale"),
    ("0" * 64, 1119, "token budget does not match continuation"),
])
def test_prebuilt_axis_b_manifest_rejects_stale_token_binding(
        tmp_path, monkeypatch, tokenizer_sha256, token_budget, message):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match=message):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256=tokenizer_sha256,
            token_budget=token_budget,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


@pytest.mark.parametrize("provenance", [
    [],
    [{"topic": 103, "idx": 0, "tier": 2}],
    [{"topic": True, "idx": 0, "tier": 2, "mode": "off_by_one"}],
])
def test_prebuilt_axis_b_manifest_rejects_bad_pair_provenance(
        tmp_path, monkeypatch, provenance):
    monkeypatch.chdir(tmp_path)
    pref = tmp_path / "pairs.jsonl"
    manifest = tmp_path / "manifest.json"
    _write_default_preferences(None, pref)
    _write_axis_b_manifest(manifest, pref)
    monkeypatch.setattr(tew, "REPO_ROOT", tmp_path)
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload["accepted_provenance"] = provenance
    manifest.write_text(json.dumps(payload), encoding="utf-8")

    with manifest.open(encoding="utf-8") as handle, pytest.raises(
            ValueError, match="accepted provenance|provenance row"):
        tew._validate_prebuilt_axis_b_manifest(
            handle,
            preference_sha256=hashlib.sha256(pref.read_bytes()).hexdigest(),
            pair_count=1,
            tokenizer_sha256="0" * 64,
            token_budget=1120,
            preference_pairs=[json.loads(pref.read_text(encoding="utf-8"))],
            tokenizer=_tokenizer(),
        )


def test_extra_preference_pairs_are_explicit_opt_in(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    paths = _input_paths(tmp_path)
    out = tmp_path / "evolved.pt"
    pref = tmp_path / "valid_over_invalid.jsonl"
    legacy = tmp_path / "legacy_preference_pairs.jsonl"
    legacy.write_text(json.dumps({
        "prompt": "extra prompt",
        "chosen": "<thought>proof</thought>extra chosen",
        "rejected": "<thought>proof</thought>extra rejected",
    }) + "\n", encoding="utf-8")
    trainer = _trainer()

    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=_tokenizer()), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tew, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tew, "_load_c_converter",
                           return_value=_write_sft_converter("c")), \
         mock.patch.object(tew, "_load_english_converter",
                           return_value=_write_sft_converter("english")), \
         mock.patch.object(
             tew, "materialize_strict_c_valid_over_invalid_pairs",
             side_effect=_write_default_preferences), \
         mock.patch.object(sys, "argv", [
             "train_evolved_weights.py",
             "--base-weights", str(paths["base"]),
             "--tokenizer", str(paths["tokenizer"]),
             "--c-evolved", str(paths["c"]),
             "--eng-evolved", str(paths["english"]),
             "--out", str(out),
             "--strict-c-valid-over-invalid-pairs", str(pref),
             "--extra-preference-pairs", str(legacy),
         ] + ARCH_ARGS):
        with pytest.raises(_StopBeforeSave):
            tew.main()

    refinement_pairs = trainer.synthetic_sft_refinement_phase.call_args.args[0]
    assert [pair["chosen"] for pair in refinement_pairs] == [
        "<thought>proof</thought>default chosen",
        "<thought>proof</thought>extra chosen",
    ]


def test_canonical_checkpoint_rejects_legacy_preference_envelopes():
    with pytest.raises(ValueError, match="format mismatch"):
        tew._validate_preference_reasoning_format(
            [{
                "chosen": "<thought>legacy</thought>chosen",
                "rejected": "<thought>legacy</thought>rejected",
            }],
            "think-v1",
            source_label="legacy.jsonl",
        )


def test_existing_output_checkpoint_requires_overwrite(tmp_path):
    out = tmp_path / "evolved.pt"
    out.write_bytes(b"existing")

    with mock.patch.object(sys, "argv", ["train_evolved_weights.py", "--out", str(out)]):
        with pytest.raises(SystemExit) as exc:
            tew.main()

    assert "--overwrite" in str(exc.value)


def test_c_preference_converter_binds_strict_c_src_after_english_on_path():
    """Regression (c-models audit 2026-07-03): _load_c_preference_converter must bind to strict-C's `src`
    even when english_meaning_pipeline is already at sys.path[0] (the real call order: _load_c_converter ->
    _load_english_converter -> materialize_...-> _load_c_preference_converter). The old `if c_root not in
    sys.path` guard skipped the re-insert, so `from src...` resolved to english's src -> ImportError AFTER the
    full SFT pass. Front-move fixes it. Non-mocked: exercises the actual cross-`src` binding the other tests mock.
    """
    saved_path = list(sys.path)
    saved_mods = dict(sys.modules)
    try:
        # simulate a prior _load_english_converter having activated english's root at the front
        eng_root = os.path.abspath("english_meaning_pipeline")
        while eng_root in sys.path:
            sys.path.remove(eng_root)
        sys.path.insert(0, eng_root)
        fn = tew._load_c_preference_converter()          # must NOT raise ImportError
        assert callable(fn)
        assert fn.__name__ == "convert_negatives_to_preference_jsonl"
        assert "strict_c_pipeline" in os.path.abspath(fn.__code__.co_filename)  # bound to strict-C's src
    finally:
        sys.path[:] = saved_path
        sys.modules.clear()
        sys.modules.update(saved_mods)
