"""Fast orchestration-sequence test for train_two_axis (Option B).

The 21-min `--smoke` path is the real end-to-end validation (it runs both stages on the full corpora). This
pins the two-stage CONTRACT for CI without training: two run() calls (disc_strength then kill_rate — each axis
where it grades), Stage A fresh, Stage B warm-started with fresh optimizer state,
shared tokenizer + prebuilt JSONL.
"""
import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # gem_pipeline/
import train_two_axis as tx  # noqa: E402
from train_scaled import _training_state_path  # noqa: E402


def test_shared_tokenizer_publishes_canonical_manifest(tmp_path):
    sources = []
    for name in ("disc", "kill"):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({
            "instruction": name,
            "response": "<think>proof</think>answer",
        }) + "\n", encoding="utf-8")
        sources.append(path)
    tokenizer_path = tmp_path / "shared.json"

    tx.build_shared_tokenizer(
        str(sources[0]), str(sources[1]), str(tokenizer_path),
        vocab_size=300)

    manifest_path = tmp_path / "shared.json.manifest.json"
    assert tokenizer_path.exists()
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["reasoning_format"] == "think-v1"
    assert [item["row_count"] for item in manifest["sources"]] == [1, 1]


def test_two_axis_orchestration_sequence(monkeypatch, tmp_path):
    calls = []

    def fake_run(dataset_json, jsonl_path, tokenizer_path, checkpoint_path, **kw):
        calls.append({"corpus": dataset_json, "ckpt": checkpoint_path, "resume": kw.get("resume"),
                      "init": kw.get("init_checkpoint_path"),
                      "prebuilt": kw.get("prebuilt_jsonl"), "rebuild_tok": kw.get("rebuild_tokenizer"),
                      "alpha": kw.get("alpha_diff")})
        open(checkpoint_path, "wb").write(b"w")

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    monkeypatch.setattr(tx, "build_shared_tokenizer", lambda *a, **k: 4096)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")

    tx.train_two_axis("disc.json", "kill.json", a, b,
                      disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
                      tokenizer_path=str(tmp_path / "tok.json"), alpha_diff=0.5, epochs=1, seed=0)

    # two stages, correct corpora in order (each axis where it grades)
    assert [c["corpus"] for c in calls] == ["disc.json", "kill.json"]
    # Stage A is fresh; Stage B is a new run initialized from Stage A weights.
    assert calls[0]["resume"] is False and calls[0]["init"] is None and calls[0]["ckpt"] == a
    assert calls[1]["resume"] is False and calls[1]["init"] == a and calls[1]["ckpt"] == b
    assert os.path.exists(b)
    # both stages: prebuilt JSONL, no tokenizer rebuild (shared tokenizer), DRO active on the stage's axis
    assert all(c["prebuilt"] and c["rebuild_tok"] is False and c["alpha"] == 0.5 for c in calls)


def test_stage_a_only_stops_after_stage_a(monkeypatch, tmp_path):
    """Owner call (d1196bf2): Stage A alone first (disc_strength-at-scale durability probe), Stage B only if
    A durable. --stage-a-only must run ONLY Stage A, skip the chain copy + Stage B, and return ckpt_b=None."""
    calls = []

    def fake_run(dataset_json, jsonl_path, tokenizer_path, checkpoint_path, **kw):
        calls.append({"corpus": dataset_json, "ckpt": checkpoint_path, "resume": kw.get("resume"),
                      "init": kw.get("init_checkpoint_path")})
        open(checkpoint_path, "wb").write(b"w")

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    monkeypatch.setattr(tx, "build_shared_tokenizer", lambda *a, **k: 4096)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")

    ckpt_a, ckpt_b = tx.train_two_axis(
        "disc.json", "kill.json", a, b,
        disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
        tokenizer_path=str(tmp_path / "tok.json"), alpha_diff=0.5, epochs=1, seed=0,
        stage_a_only=True)

    assert [c["corpus"] for c in calls] == ["disc.json"]      # ONLY Stage A ran
    assert calls[0]["resume"] is False and calls[0]["ckpt"] == a
    assert ckpt_a == a and ckpt_b is None                     # Stage B skipped, no ckpt_b returned
    assert not os.path.exists(b)                              # chain copy did NOT happen


def test_stage_b_only_chains_existing_stage_a(monkeypatch, tmp_path):
    """After the Stage A durability probe is accepted, Stage B must continue from that
    exact checkpoint without retraining Stage A."""
    calls = []

    def fake_run(dataset_json, jsonl_path, tokenizer_path, checkpoint_path, **kw):
        calls.append({"corpus": dataset_json, "ckpt": checkpoint_path,
                      "resume": kw.get("resume"),
                      "init": kw.get("init_checkpoint_path")})
        assert not os.path.exists(_training_state_path(checkpoint_path))
        open(checkpoint_path, "wb").write(b"stage-b")

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    def fail_if_rebuilt(*args, **kwargs):
        raise AssertionError("Stage B-only continuation must reuse the Stage A tokenizer")

    monkeypatch.setattr(tx, "build_shared_tokenizer", fail_if_rebuilt)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    tok = str(tmp_path / "tok.json")
    open(a, "wb").write(b"judged-stage-a")
    open(tok, "wb").write(b"existing-tokenizer")
    open(_training_state_path(b), "wb").write(b"stale-stage-b-state")

    ckpt_a, ckpt_b = tx.train_two_axis(
        "disc.json", "kill.json", a, b,
        disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
        tokenizer_path=tok, alpha_diff=0.5, epochs=1, seed=0,
        stage_b_only=True, restart_stage_b=True)

    assert [c["corpus"] for c in calls] == ["kill.json"]      # Stage A did NOT rerun
    assert calls[0]["resume"] is False and calls[0]["init"] == a and calls[0]["ckpt"] == b
    assert ckpt_a == a and ckpt_b == b
    assert open(b, "rb").read() == b"stage-b"


def test_stage_b_only_refuses_existing_stage_b_without_restart(monkeypatch, tmp_path):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    monkeypatch.setattr(tx, "build_shared_tokenizer", lambda *a, **k: 4096)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    tok = str(tmp_path / "tok.json")
    open(a, "wb").write(b"judged-stage-a")
    open(b, "wb").write(b"existing-stage-b")
    open(tok, "wb").write(b"existing-tokenizer")

    try:
        tx.train_two_axis(
            "disc.json", "kill.json", a, b,
            disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
            tokenizer_path=tok, alpha_diff=0.5, epochs=1, seed=0,
            stage_b_only=True)
    except SystemExit as exc:
        assert "--restart-stage-b" in str(exc)
    else:
        raise AssertionError("existing Stage B checkpoint should require --restart-stage-b")

    assert calls == []
    assert open(b, "rb").read() == b"existing-stage-b"


def test_full_chain_refuses_existing_stage_b_before_stage_a(monkeypatch, tmp_path):
    calls = []

    def fake_run(*args, **kwargs):
        calls.append((args, kwargs))

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    monkeypatch.setattr(tx, "build_shared_tokenizer", lambda *a, **k: 4096)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    open(_training_state_path(b), "wb").write(b"existing-stage-b-state")

    try:
        tx.train_two_axis(
            "disc.json", "kill.json", a, b,
            disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
            tokenizer_path=str(tmp_path / "tok.json"), alpha_diff=0.5, epochs=1, seed=0)
    except SystemExit as exc:
        assert "--restart-stage-b" in str(exc)
    else:
        raise AssertionError("existing Stage B state should require --restart-stage-b")

    assert calls == []
    assert not os.path.exists(a)


def test_stage_b_warm_start_removes_stale_output_state(monkeypatch, tmp_path):
    """Restarting Stage B must remove stale output state before a fresh warm start."""
    calls = []

    def fake_run(dataset_json, jsonl_path, tokenizer_path, checkpoint_path, **kw):
        calls.append({"corpus": dataset_json, "ckpt": checkpoint_path, "resume": kw.get("resume"),
                      "init": kw.get("init_checkpoint_path")})
        if kw.get("init_checkpoint_path"):
            assert not os.path.exists(_training_state_path(checkpoint_path))
        open(checkpoint_path, "wb").write(dataset_json.encode("utf-8"))

    monkeypatch.setattr(tx, "run", fake_run)
    monkeypatch.setattr(tx, "convert_both", lambda *a, **k: None)
    monkeypatch.setattr(tx, "build_shared_tokenizer", lambda *a, **k: 4096)
    a, b = str(tmp_path / "a.pt"), str(tmp_path / "b.pt")
    open(_training_state_path(b), "wb").write(b"stale-stage-b-state")

    tx.train_two_axis(
        "disc.json", "kill.json", a, b,
        disc_jsonl=str(tmp_path / "d.jsonl"), kill_jsonl=str(tmp_path / "k.jsonl"),
        tokenizer_path=str(tmp_path / "tok.json"), alpha_diff=0.5, epochs=1, seed=0,
        restart_stage_b=True)

    assert [c["corpus"] for c in calls] == ["disc.json", "kill.json"]
    assert calls[1]["resume"] is False and calls[1]["init"] == a and calls[1]["ckpt"] == b
