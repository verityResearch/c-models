"""Real canonical preparation and CPU loop tests; native ZeRO is qualified separately."""
import copy
import hashlib
import json
from pathlib import Path
import random
from types import SimpleNamespace

import pytest
import torch

from main import SFTGOLoss, TinyLanguageModel
from reasoning_envelope import CANONICAL_REASONING_FORMAT
from train_tokenizer import train_canonical_bundle
from zero3_backend import Zero3SFTBackend
from zero3_training_checkpoint import RestoredProgress
from zero3_training_inputs import hold_prepared_windows
import zero3_training_loop as loops
from zero3_training_state import bind_run, capture_rng, restore_rng, validate_progress
from test_zero3_backend import FakeEngine, config


@pytest.fixture(autouse=True)
def preserve_rng():
    rng = random.Random(71)
    before = capture_rng(rng, torch.device("cpu"))
    yield
    restore_rng(before, rng, torch.device("cpu"))


@pytest.fixture
def inputs(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"instruction": f"Reason about value {i}",
        "response": f"<think>The indicated value is {i}. Therefore the exact answer follows.</think>{i}"})
        + "\n" for i in range(33)))
    tokenizer = tmp_path / "tokenizer.json"
    train_canonical_bundle([str(corpus)], str(tokenizer), vocab_size=300)
    manifest = Path(str(tokenizer) + ".manifest.json")
    options = dict(expected_jsonl_sha256=hashlib.sha256(corpus.read_bytes()).hexdigest(),
        expected_tokenizer_sha256=hashlib.sha256(tokenizer.read_bytes()).hexdigest(),
        expected_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        max_input_bytes=2**20, seq_len=64, window_size=32, shuffle_seed=71)
    return SimpleNamespace(paths=(corpus, tokenizer, manifest), options=options)


def prepare(inputs, **changes):
    return hold_prepared_windows(*inputs.paths, **(inputs.options | changes))


def construct(prepared, *, epochs=3, provenance_change=None, binding_change=None):
    network = TinyLanguageModel(vocab_size=prepared.tokenizer.vocab_size, d_model=16,
        num_heads=2, n_layers=1, d_ff=32, seq_len=64, activation_checkpointing=True)
    network.embed.register_forward_hook(
        lambda m, a, out: torch.nn.functional.dropout(out, p=0.2, training=m.training))
    engine = FakeEngine(network)
    backend = Zero3SFTBackend(engine, config())
    criterion = SFTGOLoss()
    provenance = dict(source_commit="a" * 40, tokenizer_sha256=prepared.tokenizer_sha256,
        corpus_sha256=prepared.corpus_sha256, prepared_batches_sha256=prepared.preparation_sha256,
        admission_sha256="b" * 64, lineage_sha256="c" * 64,
        reasoning_format=CANONICAL_REASONING_FORMAT)
    provenance.update(provenance_change or {})
    kwargs = dict(epochs=epochs, windows_per_epoch=len(prepared.batches), rows=prepared.row_count, warmup_steps=2)
    kwargs.update(binding_change or {})
    binding = bind_run(backend, criterion, provenance=provenance, **kwargs)
    return loops.Zero3SFTLoop(backend, criterion, binding, prepared)


def trace(loop):
    result = []
    while (item := loop.step()) is not None:
        result.append((item.epoch, item.position, item.source_batch_index, item.update.outcome,
            item.update.window.loss.item() if item.update.window.loss is not None else None,
            loop.backend._counts, loop.progress(),
            loop.backend.engine.optimizer.optimizer.param_groups[0]["lr"]))
    return result


def compare(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            compare(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            compare(a, b)
    else:
        assert left == right


@pytest.fixture
def transparent_checkpoints(monkeypatch):
    stored = {}
    def save(backend, criterion, binding, progress, rng, directory, **kwargs):
        state = copy.deepcopy(dict(model=backend.engine.module.state_dict(),
            optimizer=backend.engine.optimizer.optimizer.state_dict(), counts=backend._counts,
            progress=progress, rng=capture_rng(rng, torch.device("cpu"))))
        stored[str(directory)] = state
        return "d" * 64
    def restore(backend, criterion, binding, rng, directory, **kwargs):
        value = stored[str(directory)]
        backend.engine.module.load_state_dict(value["model"])
        backend.engine.optimizer.optimizer.load_state_dict(value["optimizer"])
        backend._counts = value["counts"]
        backend.engine.global_steps, backend.engine.skipped_steps, backend.engine.global_samples = value["counts"]
        restore_rng(value["rng"], rng, torch.device("cpu"))
        progress = value["progress"]
        order = validate_progress(progress, binding, backend._counts, value["rng"]["batch"])
        return RestoredProgress(progress["epoch"], progress["next_window"], order)
    monkeypatch.setattr(loops, "save_training_checkpoint", save)
    monkeypatch.setattr(loops, "restore_training_checkpoint", restore)
    return stored


@pytest.mark.parametrize("cache", ["none", "row", "mask"])
def test_preparation_uses_cpu_parameterless_canonical_batcher(inputs, cache):
    with prepare(inputs, row_token_cache=cache == "row", doxastele_mask_cache=cache == "mask") as value:
        assert value.row_count == 33 and len(value.batches) == 2
        assert not list(value.batches.trainer.model.parameters())
        batch = value.batches[0]
        assert batch.input_ids.device.type == "cpu"
        assert batch.input_ids.shape == (32, 64)
        assert batch.labels[:, 1:].ne(-100).any()
        assert batch.doxastele_mask.any()
        assert getattr(value.batches.trainer, "sft_truncation_count", 0) == 0
    with pytest.raises(RuntimeError, match="closed"):
        value.assert_ready()


@pytest.mark.parametrize("field,value", [("window_size", True), ("window_size", 0),
    ("seq_len", 1), ("shuffle_seed", -1), ("shuffle_seed", True), ("max_input_bytes", 0),
    ("cache_size", -1), ("row_token_cache", 1), ("doxastele_mask_cache", "yes"),
    ("expected_jsonl_sha256", "bad"), ("expected_manifest_sha256", "0" * 64)])
def test_bad_preparation_refuses(inputs, field, value):
    with pytest.raises((ValueError, RuntimeError)):
        with prepare(inputs, **{field: value}):
            pytest.fail("invalid preparation accepted")


def test_missing_changed_or_alias_input_refuses(inputs):
    with pytest.raises((ValueError, RuntimeError), match="distinct"):
        with hold_prepared_windows(inputs.paths[0], inputs.paths[0], inputs.paths[2], **inputs.options):
            pytest.fail("alias accepted")
    inputs.paths[0].write_text(inputs.paths[0].read_text() + "\n")
    with pytest.raises(ValueError, match="hash"):
        with prepare(inputs):
            pytest.fail("changed input accepted")


def test_truncation_refuses_before_loop(inputs):
    with pytest.raises((ValueError, RuntimeError), match="truncat|sequence|seq_len"):
        with prepare(inputs, seq_len=2):
            pytest.fail("truncated inputs accepted")


def test_mutually_exclusive_caches_refuse(inputs):
    with pytest.raises(ValueError, match="mutually"):
        with prepare(inputs, row_token_cache=True, doxastele_mask_cache=True):
            pytest.fail("incompatible caches accepted")


@pytest.mark.parametrize("settings", [{"seq_len_buckets": [32, 64]},
    {"shuffle_seed": 72}, {"cache_size": 1}])
def test_preparation_identity_binds_plan_policy(inputs, settings):
    with prepare(inputs) as one, prepare(inputs, **settings) as two:
        assert one.preparation_sha256 != two.preparation_sha256
        assert one.corpus_sha256 == two.corpus_sha256


@pytest.mark.parametrize("change", [{"prepared_batches_sha256": "0" * 64},
    {"corpus_sha256": "0" * 64}, {"tokenizer_sha256": "0" * 64}])
def test_loop_refuses_unjoined_inputs(inputs, change):
    with prepare(inputs) as value, pytest.raises(ValueError, match="binding"):
        construct(value, provenance_change=change)


@pytest.mark.parametrize("change", [{"rows": 34}, {"windows_per_epoch": 3}])
def test_loop_refuses_wrong_inventory(inputs, change):
    with prepare(inputs) as value, pytest.raises(ValueError, match="binding"):
        construct(value, binding_change=change)


def test_loop_owns_all_rows_and_windows_each_epoch(inputs):
    with prepare(inputs) as value:
        loop = construct(value)
        results = trace(loop)
        assert len(results) == 6 and loop.complete
        assert loop.backend._counts == (6, 0, 99)
        for epoch in range(3):
            items = [item for item in results if item[0] == epoch]
            assert sorted(item[2] for item in items) == [0, 1]
            assert sorted(items[0][6]["row_order"]) == list(range(33))
        assert results[0][6]["row_order"] != results[2][6]["row_order"]
        assert loop.step() is None


def test_window_evidence_counts_actual_rows_and_causal_targets(inputs):
    with prepare(inputs) as value:
        loop = construct(value, epochs=1)
        total_rows = total_tokens = 0
        observed_sizes = []
        while not loop.complete:
            source_index = loop.progress()["order"][loop.progress()["next_window"]]
            batch = value.batches[source_index]
            expected_rows = batch.labels.shape[0]
            supervised = batch.labels[:, 1:].ne(-100)
            if batch.attention_mask is not None:
                supervised &= batch.attention_mask[:, 1:].bool()
            expected_tokens = int(supervised.sum().item())
            before = loop.backend._counts
            item = loop.step()
            assert item.source_batch_index == source_index
            update = item.update
            assert update.outcome == "applied"
            assert update.window.rows == expected_rows
            assert update.window.supervised_tokens == expected_tokens
            assert update.window.backward_calls == expected_rows
            assert update.engine_samples - before[2] == expected_rows
            assert update.attempted_steps - before[0] == 1
            assert update.skipped_steps == before[1]
            total_rows += expected_rows
            total_tokens += expected_tokens
            observed_sizes.append(expected_rows)
        assert sorted(observed_sizes) == [1, 32]
        assert total_rows == value.row_count == 33
        assert total_tokens > 0
        assert loop.backend._counts == (2, 0, 33)


@pytest.mark.parametrize("saved_after", [0, 1, 2, 3, 6])
def test_stochastic_loop_resumes_mid_epoch_and_at_boundaries(inputs, transparent_checkpoints, saved_after):
    with prepare(inputs, row_token_cache=True) as value:
        original = construct(value)
        for _ in range(saved_after):
            original.step()
        path = inputs.paths[0].parent / "checkpoint"
        receipt = original.save(path, max_shard_bytes=2**20, max_state_bytes=2**20)
        expected = trace(original)
        model = copy.deepcopy(original.backend.engine.module.state_dict())
        optimizer = copy.deepcopy(original.backend.engine.optimizer.optimizer.state_dict())
        rng = capture_rng(original._rng, torch.device("cpu"))
    torch.manual_seed(193)
    random.seed(921)
    with prepare(inputs, row_token_cache=True) as value:
        resumed = construct(value)
        resumed.restore(path, expected_sha256=receipt, max_shard_bytes=2**20, max_state_bytes=2**20)
        assert trace(resumed) == expected
        compare(resumed.backend.engine.module.state_dict(), model)
        compare(resumed.backend.engine.optimizer.optimizer.state_dict(), optimizer)
        assert capture_rng(resumed._rng, torch.device("cpu")) == rng


def test_partial_or_external_mutation_failure_invalidates_loop(inputs, monkeypatch):
    with prepare(inputs) as value:
        loop = construct(value)
        before = loop.progress()
        def fail(*args):
            loop.backend.engine.global_steps = 1
            raise RuntimeError("injected partial failure")
        monkeypatch.setattr(loops, "run_scheduled_window", fail)
        with pytest.raises(RuntimeError, match="partial"):
            loop.step()
        assert loop.progress() == before
        with pytest.raises(RuntimeError, match="failed"):
            loop.step()
        assert loop.backend._failed


@pytest.mark.parametrize("fault", ["rows", "settings", "closed", "source"])
def test_owned_inputs_rechecked_before_every_window(inputs, fault):
    with pytest.raises((ValueError, RuntimeError)), prepare(inputs) as value:
        loop = construct(value)
        if fault == "rows":
            value.batches.shuffle_rows(random.Random(73))
        elif fault == "settings":
            value.batches.batch_size = 1
        elif fault == "closed":
            value._open = False
        else:
            inputs.paths[0].write_text(inputs.paths[0].read_text() + "\n")
        try:
            loop.step()
        finally:
            assert loop.backend._counts == (0, 0, 0) and loop.backend._failed


def test_no_two_loops_can_claim_one_preparation(inputs):
    with prepare(inputs) as value:
        construct(value)
        with pytest.raises(ValueError, match="unclaimed"):
            construct(value)


def test_restore_cannot_rewind_a_used_loop(inputs, transparent_checkpoints):
    with prepare(inputs) as value:
        loop = construct(value)
        loop.step()
        with pytest.raises(ValueError, match="unused"):
            loop.restore(Path("unused"), expected_sha256="0" * 64,
                         max_shard_bytes=2**20, max_state_bytes=2**20)
        assert loop.backend._failed


def test_late_restore_failure_rolls_back_rng(inputs, transparent_checkpoints, monkeypatch):
    with prepare(inputs) as value:
        source = construct(value)
        source.step()
        path = inputs.paths[0].parent / "checkpoint"
        receipt = source.save(path, max_shard_bytes=2**20, max_state_bytes=2**20)
    with prepare(inputs) as value:
        resumed = construct(value)
        before = capture_rng(resumed._rng, torch.device("cpu"))
        def fail(order):
            raise RuntimeError("row plan restore failed")
        monkeypatch.setattr(value.batches, "restore_row_order", fail)
        with pytest.raises(RuntimeError, match="row plan"):
            resumed.restore(path, expected_sha256=receipt, max_shard_bytes=2**20, max_state_bytes=2**20)
        assert capture_rng(resumed._rng, torch.device("cpu")) == before
        assert resumed.backend._failed


def test_step_does_not_expose_cached_tensors_to_engine(inputs, monkeypatch):
    with prepare(inputs) as value:
        loop = construct(value)
        index = loop._order[0]
        cached = value.batches[index]
        expected = cached.input_ids.clone()
        original = loops.run_scheduled_window
        def mutate_after_run(backend, criterion, binding, batch):
            result = original(backend, criterion, binding, batch)
            batch.input_ids.zero_()
            return result
        monkeypatch.setattr(loops, "run_scheduled_window", mutate_after_run)
        loop.step()
        assert torch.equal(cached.input_ids, expected)

def test_empty_and_overflow_windows_still_advance_consumed_cursor(inputs, monkeypatch):
    with prepare(inputs) as value:
        loop = construct(value, epochs=1)
        initial_weights = copy.deepcopy(loop.backend.engine.module.state_dict())
        original = loops.run_scheduled_window
        calls = []
        def controlled(backend, criterion, binding, batch):
            calls.append(1)
            hook = None
            if len(calls) == 1:
                batch.labels.fill_(-100)
            else:
                hook = backend.engine.module.lm_head.weight.register_hook(lambda grad: grad * float("nan"))
            try:
                return original(backend, criterion, binding, batch)
            finally:
                if hook is not None:
                    hook.remove()
        monkeypatch.setattr(loops, "run_scheduled_window", controlled)
        first, second = loop.step(), loop.step()
        assert first.update.outcome == "empty" and second.update.outcome == "overflow_skipped"
        assert first.update.window.supervised_tokens == 0
        assert first.update.window.backward_calls == 0
        assert first.update.applied_steps == second.update.applied_steps == 0
        assert second.update.window.supervised_tokens > 0
        assert second.update.engine_samples == second.update.window.rows
        compare(loop.backend.engine.module.state_dict(), initial_weights)
        assert (first.position, second.position) == (0, 1)
        assert loop.backend._counts[:2] == (1, 1)
        assert loop.complete and loop.step() is None
        assert loop.backend.engine.optimizer.optimizer.param_groups[0]["lr"] == 1e-4 / 2


def test_late_input_change_after_update_invalidates_reuse(inputs, monkeypatch):
    with pytest.raises((ValueError, RuntimeError)), prepare(inputs) as value:
        loop = construct(value)
        original = loops.run_scheduled_window
        def replace_after_step(*args):
            result = original(*args)
            corpus = inputs.paths[0]
            other = corpus.with_suffix(".replacement")
            other.write_bytes(corpus.read_bytes())
            other.replace(corpus)
            return result
        monkeypatch.setattr(loops, "run_scheduled_window", replace_after_step)
        try:
            loop.step()
        finally:
            assert loop.backend._counts[0] == 1 and loop.backend._failed


def test_full_profile_keeps_bounded_cache_and_preparation_options_compatible():
    from private_5b_profile import load_profile, summarize_profile
    profile = load_profile()
    assert summarize_profile(profile)["launch_ready"] is False
    training = profile["training"]
    assert training["row_token_cache"] is False
    assert training["doxastele_mask_cache"] is False
    assert training["batch_cache_size"] == 2

def test_difficulty_gate_is_preserved(inputs):
    with pytest.raises(RuntimeError, match="production gradient gate REFUSED"):
        with prepare(inputs, alpha_diff=0.3):
            pytest.fail("unstamped corpus passed the difficulty gate")


def test_row_parser_cannot_silently_drop_canonical_inputs(inputs, monkeypatch):
    from main import ReasoningModelTrainer
    original = ReasoningModelTrainer._load_jsonl_sft_rows
    monkeypatch.setattr(ReasoningModelTrainer, "_load_jsonl_sft_rows",
        lambda *args, **kwargs: original(*args, **kwargs)[:-1])
    with pytest.raises(ValueError, match="row counts"):
        with prepare(inputs):
            pytest.fail("row count drift accepted")


def test_failed_checkpoint_save_invalidates_loop(inputs, monkeypatch):
    with prepare(inputs) as value:
        loop = construct(value)
        def fail(*args, **kwargs):
            raise OSError("injected save failure")
        monkeypatch.setattr(loops, "save_training_checkpoint", fail)
        with pytest.raises(OSError, match="save failure"):
            loop.save(Path("unused"), max_shard_bytes=2**20, max_state_bytes=2**20)
        assert loop.backend._failed
        with pytest.raises(RuntimeError, match="failed"):
            loop.step()


def test_restore_requires_a_row_plan_even_when_native_state_loaded(inputs, transparent_checkpoints):
    path = inputs.paths[0].parent / "checkpoint"
    with prepare(inputs) as value:
        loop = construct(value)
        receipt = loop.save(path, max_shard_bytes=2**20, max_state_bytes=2**20)
    transparent_checkpoints[str(path)]["progress"]["row_order"] = None
    with prepare(inputs) as value:
        loop = construct(value)
        before = capture_rng(loop._rng, torch.device("cpu"))
        with pytest.raises(ValueError, match="row order"):
            loop.restore(path, expected_sha256=receipt, max_shard_bytes=2**20, max_state_bytes=2**20)
        assert capture_rng(loop._rng, torch.device("cpu")) == before
        assert loop.backend._failed


def test_secondary_rng_rollback_failure_requires_process_discard(inputs, transparent_checkpoints, monkeypatch):
    path = inputs.paths[0].parent / "checkpoint"
    with prepare(inputs) as value:
        loop = construct(value)
        receipt = loop.save(path, max_shard_bytes=2**20, max_state_bytes=2**20)
    with prepare(inputs) as value:
        loop = construct(value)
        def fail_plan(*args):
            raise RuntimeError("plan failure")
        def fail_rollback(*args):
            raise RuntimeError("rollback failure")
        monkeypatch.setattr(value.batches, "restore_row_order", fail_plan)
        monkeypatch.setattr(loops, "restore_rng", fail_rollback)
        with pytest.raises(RuntimeError, match="plan failure") as error:
            loop.restore(path, expected_sha256=receipt, max_shard_bytes=2**20, max_state_bytes=2**20)
        assert any("discard the process" in note for note in error.value.__notes__)
        assert loop.backend._failed


def test_window_boundary_does_not_copy_or_validate_full_permutations(inputs, monkeypatch):
    with prepare(inputs) as value:
        loop = construct(value)
        def forbid(*args, **kwargs):
            pytest.fail("full corpus permutation scan during one window")
        monkeypatch.setattr(value.batches, "row_order_state", forbid)
        monkeypatch.setattr(loops, "validate_progress", forbid)
        assert loop.step().position == 0


def test_invalid_cursor_refuses_before_update(inputs):
    with prepare(inputs) as value:
        loop = construct(value)
        loop._position = -1
        with pytest.raises(RuntimeError, match="consumed-window"):
            loop.step()
        assert loop.backend._counts == (0, 0, 0) and loop.backend._failed


def test_checkpoint_still_rechecks_complete_row_contents(inputs, transparent_checkpoints):
    with prepare(inputs) as value:
        loop = construct(value)
        value.batches._row_order.reverse()
        with pytest.raises(RuntimeError, match="row contents"):
            loop.save(Path("unused"), max_shard_bytes=2**20, max_state_bytes=2**20)
        assert not transparent_checkpoints and loop.backend._failed
