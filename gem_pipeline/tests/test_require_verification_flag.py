"""CONVDEFAULT (c-strict MED-1) regression: the gem training entrypoints must default to
FAIL-CLOSED. ``require_verification`` is True by default, so a corpus row carrying NO
verification marker is REJECTED -- matching merge_verified_samples.py and the oracle/judges
(which all fail closed). The opt-IN ``--require-verification`` flag was replaced by an opt-OUT
``--allow-unverified`` flag: passing it threads ``require_verification=False`` so a legacy/unmarked
corpus still runs (admit-on-trust, with a loud converter WARNING).

These tests assert ONLY that the posture is plumbed through; they abort ``run`` the instant the
(mocked) converter is reached, so no tokenizer build / training runs.
"""
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
GEM = os.path.dirname(HERE)
REPO = os.path.dirname(GEM)
# strict_c_pipeline first so ``src.generation.converter`` resolves to strict-C's.
sys.path.insert(0, os.path.join(REPO, "strict_c_pipeline"))
sys.path.insert(0, GEM)

from src_root_loader import activate_src_root
import train_synthetic_weights as tsw
from checkpoint_metadata import sha256_file, training_state_path
import train_scaled as ts
import train_evolved_weights as tew
import train_english_meaning as tem


@pytest.fixture(autouse=True)
def _activate_strict_c_src_root():
    """Keep direct src.generation.converter patches bound to strict-C."""
    activate_src_root("strict_c_pipeline")


class _StopAfterConvert(Exception):
    """Sentinel raised by the converter spy so run() aborts before training."""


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
    snapshot = SimpleNamespace(
        checkpoint_sha256="f" * 64,
        sidecar_sha256="e" * 64,
        tokenizer_sha256="0" * 64,
        run_config=dict(architecture),
        read_tokenizer_bytes=lambda: b"detached tokenizer",
    )
    yield SimpleNamespace(
        architecture=architecture, snapshot=snapshot, state={})


def _convert_spy():
    return mock.MagicMock(side_effect=_StopAfterConvert("reached converter"))


def _write_checkpoint_pair(
        _state, path, *, sidecar_writer, staged_validator=None,
        expected_stage=None, expected_reasoning_format=None,
        expected_tokenizer_sha256=None, expected_architecture=None,
        expected_vocab_size=None, expected_parent_lineage=None,
        expected_continuation_observation=None,
        expected_run_config=None, expected_sidecar_schema=None):
    assert expected_stage == "english_continuation"
    assert expected_reasoning_format == "thought-legacy"
    assert expected_tokenizer_sha256 == "0" * 64
    assert expected_sidecar_schema == "metadata-only-sidecar-v1"
    Path(path).write_bytes(b"combined")
    if staged_validator is not None:
        with Path(path).open("rb") as handle:
            staged_validator(handle)
    digest = sha256_file(path)
    sidecar = sidecar_writer(str(path), digest)
    payload = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert expected_architecture == {
        field: payload["run_config"][field]
        for field in expected_architecture
    }
    assert expected_vocab_size == payload["run_config"]["vocab_size"]
    assert expected_parent_lineage.checkpoint_path == payload["run_config"][
        "base_checkpoint"]
    assert expected_parent_lineage.checkpoint_sha256 == payload["run_config"][
        "base_checkpoint_sha256"]
    assert expected_parent_lineage.sidecar_sha256 == payload["run_config"][
        "base_checkpoint_training_state_sha256"]
    recorded_observation = dict(payload["run_config"][
        "english_continuation_observation"])
    recorded_observation.pop("checkpoint_sha256")
    recorded_observation.pop("observation_sha256")
    assert expected_continuation_observation == recorded_observation
    recorded_run_config = dict(payload["run_config"])
    recorded_run_config.pop("english_continuation_observation")
    recorded_run_config.pop("english_continuation_observation_sha256")
    assert expected_run_config == recorded_run_config
    return str(path), digest, str(sidecar), sha256_file(sidecar)


@pytest.mark.parametrize("flag", [True, False])
def test_train_synthetic_threads_require_verification(flag, tmp_path):
    ds = tmp_path / "dataset.json"
    ds.write_text("[]")  # must exist (run() guards on it) -- content unused (convert mocked)
    spy = _convert_spy()
    with mock.patch.object(tsw, "_load_c_converter", return_value=spy):
        with pytest.raises(_StopAfterConvert):
            tsw.run(dataset_json=str(ds), dataset_jsonl=str(tmp_path / "out.jsonl"),
                    checkpoint_path=str(tmp_path / "ckpt.pt"),
                    require_verification=flag)
    assert spy.call_args.kwargs.get("require_verification") is flag


def test_train_synthetic_defaults_to_fail_closed(tmp_path):
    ds = tmp_path / "dataset.json"
    ds.write_text("[]")
    spy = _convert_spy()
    with mock.patch.object(tsw, "_load_c_converter", return_value=spy):
        with pytest.raises(_StopAfterConvert):
            tsw.run(dataset_json=str(ds), dataset_jsonl=str(tmp_path / "out.jsonl"),
                    checkpoint_path=str(tmp_path / "ckpt.pt"))
    # Default (no flag) must FAIL CLOSED: require_verification True (CONVDEFAULT).
    assert spy.call_args.kwargs.get("require_verification") is True


def test_train_synthetic_main_default_fail_closed():
    """train_synthetic_weights.main() defaults to require_verification=True."""
    captured = {}

    def _fake_run(*args, **kwargs):
        captured.update(kwargs)

    with mock.patch("train_synthetic_weights.run", side_effect=_fake_run):
        with mock.patch.object(sys, "argv", ["train_synthetic_weights.py"]):
            tsw.main()
    assert captured.get("require_verification") is True


def test_train_synthetic_main_allow_unverified_opts_out():
    """--allow-unverified threads require_verification=False."""
    captured = {}

    def _fake_run(*args, **kwargs):
        captured.update(kwargs)

    with mock.patch("train_synthetic_weights.run", side_effect=_fake_run):
        with mock.patch.object(sys, "argv", ["train_synthetic_weights.py", "--allow-unverified"]):
            tsw.main()
    assert captured.get("require_verification") is False


def test_train_synthetic_main_threads_curated_corpus_cli_args():
    """Curated synthetic-weight launches must not require replacing the default
    verified dataset in place. The CLI should expose run()'s existing corpus,
    tokenizer, architecture, and curriculum knobs."""
    captured = {}

    def _fake_run(*args, **kwargs):
        captured.update(kwargs)

    argv = [
        "train_synthetic_weights.py",
        "--dataset-json", "strict_c_pipeline/data/verified/curated.strict_c.json",
        "--dataset-jsonl", "gem_pipeline/data/curated.strict_c.jsonl",
        "--tokenizer", "gem_pipeline/artifacts/curated.tokenizer.json",
        "--out", "gem_pipeline/checkpoints/curated_synthetic_weights.pt",
        "--seq-len", "1024",
        "--d-model", "128",
        "--num-heads", "4",
        "--n-layers", "3",
        "--vocab-size", "2048",
        "--batch-size", "8",
        "--alpha-diff", "0.25",
        "--use-moe",
        "--num-experts", "4",
        "--moe-top-k", "2",
        "--overwrite",
    ]
    with mock.patch("train_synthetic_weights.run", side_effect=_fake_run):
        with mock.patch.object(sys, "argv", argv):
            tsw.main()

    assert captured == {
        "dataset_json": "strict_c_pipeline/data/verified/curated.strict_c.json",
        "dataset_jsonl": "gem_pipeline/data/curated.strict_c.jsonl",
        "tokenizer_path": "gem_pipeline/artifacts/curated.tokenizer.json",
        "checkpoint_path": "gem_pipeline/checkpoints/curated_synthetic_weights.pt",
        "seq_len": 1024,
        "d_model": 128,
        "num_heads": 4,
        "n_layers": 3,
        "n_kv_heads": 0,
        "vocab_size": 2048,
        "batch_size": 8,
        "alpha_diff": 0.25,
        "use_moe": True,
        "num_experts": 4,
        "moe_top_k": 2,
        "rope_theta": 10000.0,
        "d_ff": 0,
        "use_mla": False,
        "moe_aux_coef": 0.01,
        "require_verification": True,
        "overwrite": True,
        "allow_truncation": False,
        "seed": 0,
        "deterministic_algorithms": False,
    }


@pytest.mark.parametrize("flag", [True, False])
def test_train_scaled_threads_require_verification(flag, tmp_path):
    spy = _convert_spy()
    with mock.patch.object(ts, "_load_c_converter", return_value=spy):
        with pytest.raises(_StopAfterConvert):
            ts.run(str(tmp_path / "ds.json"), str(tmp_path / "out.jsonl"),
                   str(tmp_path / "tok.json"), str(tmp_path / "ckpt.pt"),
                   require_verification=flag)
    assert spy.call_args.kwargs.get("require_verification") is flag


def test_train_scaled_run_defaults_to_fail_closed(tmp_path):
    spy = _convert_spy()
    with mock.patch.object(ts, "_load_c_converter", return_value=spy):
        with pytest.raises(_StopAfterConvert):
            ts.run(str(tmp_path / "ds.json"), str(tmp_path / "out.jsonl"),
                   str(tmp_path / "tok.json"), str(tmp_path / "ckpt.pt"))
    # run()'s own default must be fail-closed (CONVDEFAULT).
    assert spy.call_args.kwargs.get("require_verification") is True


def test_train_scaled_prebuilt_jsonl_skips_converter(tmp_path, capsys):
    """require_verification only applies on the convert path; --prebuilt-jsonl skips
    the converter entirely (and must not invoke it)."""
    spy = _convert_spy()
    jsonl = tmp_path / "out.jsonl"
    jsonl.write_text(
        '{"instruction":"q",'
        '"response":"<thought>proof</thought>a"}\n',
        encoding="utf-8")
    with mock.patch.object(ts, "_load_c_converter", return_value=spy):
        # prebuilt path reaches the tokenizer build next; abort there so we don't train.
        with mock.patch("train_scaled.train_to_file", side_effect=_StopAfterConvert):
            with pytest.raises(_StopAfterConvert):
                ts.run(str(tmp_path / "ds.json"), str(jsonl),
                       str(tmp_path / "tok.json"), str(tmp_path / "ckpt.pt"),
                       prebuilt_jsonl=True, require_verification=True)
    spy.assert_not_called()
    warning = capsys.readouterr().err
    assert "prebuilt JSONL skips admission verification" in warning
    assert "require_verification=True" in warning
    assert "do not establish verified training data" in warning


def test_train_scaled_main_default_is_fail_closed():
    """The CLI default (no flag) reaches run() as require_verification=True."""
    captured = {}

    def _fake_run(*args, **kwargs):
        captured.update(kwargs)

    with mock.patch("train_scaled.run", side_effect=_fake_run):
        with mock.patch.object(sys, "argv", ["train_scaled.py"]):
            ts.main()
    assert captured.get("require_verification") is True


def test_train_scaled_main_allow_unverified_opts_out():
    """--allow-unverified threads require_verification=False."""
    captured = {}

    def _fake_run(*args, **kwargs):
        captured.update(kwargs)

    argv = ["train_scaled.py", "--allow-unverified"]
    with mock.patch("train_scaled.run", side_effect=_fake_run):
        with mock.patch.object(sys, "argv", argv):
            ts.main()
    assert captured.get("require_verification") is False


# --- train_evolved_weights.py: both factory converters get the same posture ---

@pytest.mark.parametrize("argv,expected", [
    (["train_evolved_weights.py", "--d-model", "256", "--num-heads", "8",
      "--n-layers", "2", "--seq-len", "1152", "--no-use-moe"], True),
    (["train_evolved_weights.py", "--allow-unverified", "--d-model", "256",
      "--num-heads", "8", "--n-layers", "2", "--seq-len", "1152",
      "--no-use-moe"], False),
])
def test_train_evolved_threads_require_verification(
        argv, expected, tmp_path, monkeypatch):
    captured = {}

    def _spy(*args, **kwargs):
        captured.update(kwargs)
        raise _StopAfterConvert("reached C converter")

    monkeypatch.chdir(tmp_path)
    base = tmp_path / "base.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    c_evolved = tmp_path / "c-evolved.json"
    english_evolved = tmp_path / "english-evolved.json"
    out = tmp_path / "evolved.pt"
    for path in (base, tokenizer_path, c_evolved, english_evolved):
        path.write_text("{}", encoding="utf-8")
    input_args = [
        "--base-weights", str(base),
        "--tokenizer", str(tokenizer_path),
        "--c-evolved", str(c_evolved),
        "--eng-evolved", str(english_evolved),
        "--out", str(out),
    ]
    tok = mock.MagicMock(); tok.vocab_size = 4096
    with mock.patch.object(tew.ReasoningTokenizer, "from_bytes", return_value=tok), \
         mock.patch.object(tew, "create_train_from_scratch_trainer", return_value=mock.MagicMock()), \
         mock.patch.object(tew, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tew, "_load_c_converter", return_value=_spy), \
         mock.patch.object(sys, "argv", argv + input_args):
        with pytest.raises(_StopAfterConvert):
            tew.main()
    assert captured.get("require_verification") is expected


# --- train_english_meaning.py: continuation stage must match the same posture (codex F2) ---

@pytest.mark.parametrize("argv,expected", [
    (["train_english_meaning.py", "--d-model", "256", "--num-heads", "8",
      "--n-layers", "2", "--seq-len", "1152", "--no-use-moe"], True),
    (["train_english_meaning.py", "--allow-unverified", "--d-model", "256",
      "--num-heads", "8", "--n-layers", "2", "--seq-len", "1152",
      "--no-use-moe"], False),
])
def test_train_english_threads_require_verification(argv, expected, tmp_path):
    captured = {}

    def _spy(*args, **kwargs):
        captured.update(kwargs)
        raise _StopAfterConvert("reached English converter")

    tok = mock.MagicMock(); tok.vocab_size = 4096
    base = tmp_path / "base.pt"
    tokenizer_path = tmp_path / "tokenizer.json"
    dataset = tmp_path / "verified.json"
    dataset_jsonl = tmp_path / "converted.jsonl"
    out = tmp_path / "combined.pt"
    base.write_bytes(b"base")
    tokenizer_path.write_bytes(b"tokenizer")
    dataset.write_text("[]", encoding="utf-8")
    input_args = [
        "--base-weights", str(base),
        "--tokenizer", str(tokenizer_path),
        "--dataset-json", str(dataset),
        "--dataset-jsonl", str(dataset_jsonl),
        "--out", str(out),
    ]

    with mock.patch.object(tem.ReasoningTokenizer, "from_bytes", return_value=tok), \
         mock.patch.object(tem, "create_train_from_scratch_trainer", return_value=mock.MagicMock()), \
         mock.patch.object(tem, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tem, "_load_english_converter", return_value=_spy), \
         mock.patch.object(sys, "argv", argv + input_args):
        with pytest.raises(_StopAfterConvert):
            tem.main()
    assert captured.get("require_verification") is expected


def test_train_english_main_threads_curated_corpus_cli_args(tmp_path):
    """English continuation must be launchable from a curated verified dataset
    and matching tokenizer without editing train_english_meaning.py defaults."""
    tokenizer = mock.MagicMock()
    tokenizer.vocab_size = 4096
    trainer = mock.MagicMock()
    trainer.run_synthetic_sft.return_value = [{"loss": 1.0}]
    converted_bytes = (
        b'{"instruction":"q",'
        b'"response":"<thought>proof</thought>a"}\n')
    converter = mock.MagicMock(
        side_effect=lambda _source, output, **_kwargs: Path(output).write_bytes(
            converted_bytes
        )
    )
    out = tmp_path / "combined.pt"
    base = tmp_path / "base.pt"
    dataset = tmp_path / "curated_english.json"
    dataset_jsonl = tmp_path / "curated_english.jsonl"
    tok_path = tmp_path / "curated_tokenizer.json"
    base.write_bytes(b"base")
    dataset.write_text("[]")
    tok_path.write_text("tokenizer")

    argv = [
        "train_english_meaning.py",
        "--base-weights", str(base),
        "--dataset-json", str(dataset),
        "--dataset-jsonl", str(dataset_jsonl),
        "--tokenizer", str(tok_path),
        "--out", str(out),
        "--d-model", "256",
        "--num-heads", "8",
        "--n-layers", "2",
        "--seq-len", "768",
        "--no-use-moe",
    ]
    with mock.patch.object(tem.ReasoningTokenizer, "from_bytes", return_value=tokenizer) as load_tok, \
         mock.patch.object(tem, "create_train_from_scratch_trainer", return_value=trainer), \
         mock.patch.object(tem, "load_checkpoint_consumer_bundle",
                           new=_fake_checkpoint_bundle), \
         mock.patch.object(tem, "_assert_finite_checkpoint"), \
         mock.patch.object(
             tem,
             "_atomic_torch_save_pair_with_sha256",
             side_effect=_write_checkpoint_pair,
         ), \
         mock.patch.object(tem, "_load_english_converter", return_value=converter), \
         mock.patch.object(sys, "argv", argv):
        tem.main()

    load_tok.assert_called_once()
    assert load_tok.call_args.args[0] == b"detached tokenizer"
    converter.assert_called_once()
    assert converter.call_args.kwargs == {"require_verification": True}
    trainer.run_synthetic_sft.assert_called_once()
    jsonl_handle = trainer.run_synthetic_sft.call_args.args[0]
    assert not isinstance(jsonl_handle, (str, bytes, os.PathLike))
    assert trainer.run_synthetic_sft.call_args.kwargs == {
        "seq_len": 768,
        "alpha_diff": 0.0,
        "batch_size": 4,
        "allow_truncation": False,
        "shuffle_seed": 0,
        "learning_rate": 0.0002,
        "group_alpha": 0.5,
        "num_groups": 4,
        "doxastele_alpha": 0.3,
        "sync_metrics": False,
        "gradient_clip_norm": 1.0,
    }
    sidecar = torch.load(
        training_state_path(out), map_location="cpu", weights_only=True)
    assert sidecar["metadata_only"] is True
    assert sidecar["run_config"]["stage"] == "english_continuation"
    assert sidecar["run_config"]["num_heads"] == 8
    assert sidecar["run_config"]["seq_len"] == 768
    assert sidecar["run_config"]["dataset_json"] == str(dataset.resolve())
    assert sidecar["run_config"]["dataset_json_sha256"] == sha256_file(dataset)
    assert sidecar["run_config"]["jsonl"] == str(dataset_jsonl.resolve())
    assert sidecar["run_config"]["jsonl_sha256"] == sha256_file(dataset_jsonl)
    assert sidecar["run_config"]["base_checkpoint"] == str(base.resolve())
    assert sidecar["run_config"]["base_checkpoint_sha256"] == "f" * 64
    assert sidecar["run_config"]["epochs"] == 1
