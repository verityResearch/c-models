import json
import os, sys, tempfile
from contextlib import contextmanager

import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))                                   # strict_c_pipeline/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "gem_pipeline"))  # gem_pipeline/
from tokenizer import ReasoningTokenizer, SPECIAL_TOKENS
from src.generation import student_interface

StudentGenerator = student_interface.StudentGenerator

OLD_MOCK = "// Student generated code\nvoid solve() { }"


def _bound_four_head_checkpoint(tmp_path):
    tok = ReasoningTokenizer.train(
        iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30),
        vocab_size=512,
    )
    tokenizer_path = tmp_path / "tok.json"
    checkpoint_path = tmp_path / "student.pt"
    tok.save(str(tokenizer_path))
    model = student_interface._gem_main.TinyLanguageModel(
        vocab_size=tok.vocab_size,
        d_model=64,
        num_heads=4,
        n_layers=2,
        seq_len=32,
    )
    same_shape_wrong_model = student_interface._gem_main.TinyLanguageModel(
        vocab_size=tok.vocab_size,
        d_model=64,
        num_heads=8,
        n_layers=2,
        seq_len=32,
    )
    assert {
        key: tuple(value.shape) for key, value in model.state_dict().items()
    } == {
        key: tuple(value.shape)
        for key, value in same_shape_wrong_model.state_dict().items()
    }
    torch.save(model.state_dict(), checkpoint_path)
    metadata = student_interface._gem_checkpoint_metadata
    metadata.save_metadata_sidecar(
        checkpoint_path,
        {
            "d_model": 64,
            "num_heads": 4,
            "n_layers": 2,
            "n_kv_heads": 4,
            "seq_len": 32,
            "rope_theta": 10000.0,
            "d_ff": 256,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "vocab_size": tok.vocab_size,
            "tokenizer_sha256": metadata.sha256_file(tokenizer_path),
        },
    )
    return checkpoint_path, tokenizer_path, model, tok._tk.to_str()


def _alternate_eight_head_bundle(tmp_path, tokenizer_path, vocab_size):
    alternate_tokenizer = tmp_path / "alternate-tok.json"
    tokenizer_payload = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    vocabulary = tokenizer_payload["model"]["vocab"]
    ordinary = sorted(
        (token_id, token)
        for token, token_id in vocabulary.items()
        if token_id >= len(SPECIAL_TOKENS)
    )
    first, second = ordinary[0][1], ordinary[1][1]
    vocabulary[first], vocabulary[second] = (
        vocabulary[second], vocabulary[first])
    alternate_tokenizer.write_text(
        json.dumps(tokenizer_payload), encoding="utf-8")

    torch.manual_seed(8675309)
    alternate_model = student_interface._gem_main.TinyLanguageModel(
        vocab_size=vocab_size,
        d_model=64,
        num_heads=8,
        n_layers=2,
        seq_len=32,
    )
    alternate_checkpoint = tmp_path / "alternate-student.pt"
    torch.save(alternate_model.state_dict(), alternate_checkpoint)
    metadata = student_interface._gem_checkpoint_metadata
    metadata.save_metadata_sidecar(
        alternate_checkpoint,
        {
            "d_model": 64,
            "num_heads": 8,
            "n_layers": 2,
            "n_kv_heads": 8,
            "seq_len": 32,
            "rope_theta": 10000.0,
            "d_ff": 256,
            "use_mla": False,
            "use_moe": False,
            "num_experts": 0,
            "moe_top_k": 2,
            "moe_aux_coef": 0.01,
            "vocab_size": vocab_size,
            "tokenizer_sha256": metadata.sha256_file(alternate_tokenizer),
        },
    )
    return alternate_checkpoint, alternate_tokenizer, alternate_model


def test_bound_checkpoint_rejects_same_shape_attention_head_override(tmp_path):
    checkpoint, tokenizer, _model, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))

    with pytest.raises(
        student_interface.CheckpointMetadataError,
        match=r"num-heads=8.*disagrees",
    ):
        StudentGenerator(
            checkpoint_path=str(checkpoint),
            tokenizer_path=str(tokenizer),
            num_heads=8,
        )


def test_bound_checkpoint_metadata_constructs_correct_attention_layout(tmp_path):
    checkpoint, tokenizer, expected, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))

    student = StudentGenerator(
        checkpoint_path=str(checkpoint),
        tokenizer_path=str(tokenizer),
    )

    assert student.model.num_heads == 4
    assert student.model.head_dim == 16
    assert student.model.seq_len == 32
    assert torch.equal(student.model.embed.weight.cpu(), expected.embed.weight)


def test_bound_student_reuses_copy_time_digests_without_sha_rereads(
        tmp_path, monkeypatch):
    checkpoint, tokenizer, expected, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    metadata = student_interface._gem_checkpoint_metadata

    def unexpected_sha_reread(_path):
        raise AssertionError(
            "student startup must reuse snapshot copy-time digests")

    monkeypatch.setattr(metadata, "sha256_file", unexpected_sha_reread)
    student = StudentGenerator(
        checkpoint_path=str(checkpoint), tokenizer_path=str(tokenizer))
    assert torch.equal(student.model.embed.weight.cpu(), expected.embed.weight)


def test_live_bundle_swap_after_validation_cannot_change_loaded_bytes(
        tmp_path, monkeypatch):
    checkpoint, tokenizer, expected, expected_tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    alternate_checkpoint, alternate_tokenizer, alternate_model = (
        _alternate_eight_head_bundle(
            tmp_path, tokenizer, expected.vocab_size))
    metadata = student_interface._gem_checkpoint_metadata
    original_validate = student_interface.validate_checkpoint_tokenizer_bytes
    swapped = False

    def validate_then_swap(*args, **kwargs):
        nonlocal swapped
        result = original_validate(*args, **kwargs)
        os.replace(alternate_checkpoint, checkpoint)
        os.replace(
            metadata.training_state_path(alternate_checkpoint),
            metadata.training_state_path(checkpoint),
        )
        os.replace(alternate_tokenizer, tokenizer)
        swapped = True
        return result

    monkeypatch.setattr(
        student_interface,
        "validate_checkpoint_tokenizer_bytes",
        validate_then_swap,
    )
    student = StudentGenerator(
        checkpoint_path=str(checkpoint),
        tokenizer_path=str(tokenizer),
    )

    assert swapped
    assert student.model.num_heads == 4
    assert torch.equal(student.model.embed.weight.cpu(), expected.embed.weight)
    assert not torch.equal(
        student.model.embed.weight.cpu(), alternate_model.embed.weight)
    assert student.tokenizer._tk.to_str() == expected_tokenizer_json
    assert (ReasoningTokenizer.load(str(tokenizer))._tk.to_str()
            != expected_tokenizer_json)
    assert metadata.load_checkpoint_run_config(checkpoint)["num_heads"] == 8


def test_private_checkpoint_snapshot_mutation_after_validation_is_rejected(
        tmp_path, monkeypatch):
    checkpoint, tokenizer, expected, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    alternate_checkpoint, _alternate_tokenizer, _alternate_model = (
        _alternate_eight_head_bundle(
            tmp_path, tokenizer, expected.vocab_size))
    original_validate = student_interface.validate_checkpoint_tokenizer_bytes
    original_snapshot = student_interface.snapshot_checkpoint_bundle
    active_snapshot = {}

    @contextmanager
    def capture_snapshot(*args, **kwargs):
        with original_snapshot(*args, **kwargs) as snapshot:
            active_snapshot["value"] = snapshot
            try:
                yield snapshot
            finally:
                active_snapshot.clear()

    def validate_then_overwrite_private_snapshot(*args, **kwargs):
        result = original_validate(*args, **kwargs)
        snapshot = active_snapshot["value"]
        os.lseek(snapshot._checkpoint_fd, 0, os.SEEK_SET)
        os.write(snapshot._checkpoint_fd, b"\x00")
        os.fsync(snapshot._checkpoint_fd)
        return result

    monkeypatch.setattr(
        student_interface,
        "snapshot_checkpoint_bundle",
        capture_snapshot,
    )
    monkeypatch.setattr(
        student_interface,
        "validate_checkpoint_tokenizer_bytes",
        validate_then_overwrite_private_snapshot,
    )
    with pytest.raises(
            student_interface.CheckpointMetadataError,
            match="anonymous checkpoint snapshot changed"):
        StudentGenerator(
            checkpoint_path=str(checkpoint),
            tokenizer_path=str(tokenizer),
        )


def test_missing_checkpoint_bootstrap_ignores_stale_live_sidecar(tmp_path):
    checkpoint, tokenizer, _model, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    os.unlink(checkpoint)
    assert os.path.exists(
        student_interface._gem_checkpoint_metadata.training_state_path(
            checkpoint))

    student = StudentGenerator(
        checkpoint_path=str(checkpoint),
        tokenizer_path=str(tokenizer),
        d_model=64,
        num_heads=4,
        seq_len=32,
    )

    assert student.model.d_model == 64
    assert student.model.num_heads == 4


def test_missing_checkpoint_bootstrap_rejects_checkpoint_appearance(
        tmp_path, monkeypatch):
    checkpoint, tokenizer, _model, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    metadata = student_interface._gem_checkpoint_metadata
    pending_checkpoint = tmp_path / "pending-student.pt"
    pending_sidecar = metadata.training_state_path(pending_checkpoint)
    os.replace(checkpoint, pending_checkpoint)
    os.replace(
        metadata.training_state_path(checkpoint), pending_sidecar)
    real_from_bytes = student_interface.ReasoningTokenizer.from_bytes

    def parse_then_publish(payload, **kwargs):
        parsed = real_from_bytes(payload, **kwargs)
        os.replace(pending_checkpoint, checkpoint)
        return parsed

    monkeypatch.setattr(
        student_interface.ReasoningTokenizer,
        "from_bytes",
        staticmethod(parse_then_publish),
    )
    with pytest.raises(
            student_interface.CheckpointMetadataError,
            match="checkpoint appeared during random bootstrap"):
        StudentGenerator(
            checkpoint_path=str(checkpoint),
            tokenizer_path=str(tokenizer),
            d_model=64,
            num_heads=4,
            seq_len=32,
        )


def test_missing_checkpoint_bootstrap_rejects_sidecar_appearance(
        tmp_path, monkeypatch):
    checkpoint, tokenizer, _model, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    metadata = student_interface._gem_checkpoint_metadata
    pending_checkpoint = tmp_path / "pending-student.pt"
    pending_sidecar = metadata.training_state_path(pending_checkpoint)
    os.replace(checkpoint, pending_checkpoint)
    os.replace(
        metadata.training_state_path(checkpoint), pending_sidecar)
    real_from_bytes = student_interface.ReasoningTokenizer.from_bytes

    def parse_then_publish(payload, **kwargs):
        parsed = real_from_bytes(payload, **kwargs)
        os.replace(pending_sidecar, metadata.training_state_path(checkpoint))
        return parsed

    monkeypatch.setattr(
        student_interface.ReasoningTokenizer,
        "from_bytes",
        staticmethod(parse_then_publish),
    )
    with pytest.raises(
            student_interface.CheckpointMetadataError,
            match="sidecar changed during random bootstrap"):
        StudentGenerator(
            checkpoint_path=str(checkpoint),
            tokenizer_path=str(tokenizer),
            d_model=64,
            num_heads=4,
            seq_len=32,
        )


def test_missing_checkpoint_bootstrap_rejects_tokenizer_symlink(tmp_path):
    checkpoint, tokenizer, _model, _tokenizer_json = (
        _bound_four_head_checkpoint(tmp_path))
    os.unlink(checkpoint)
    tokenizer_link = tmp_path / "tokenizer-link.json"
    tokenizer_link.symlink_to(tokenizer)

    with pytest.raises(
            student_interface.CheckpointMetadataError,
            match="non-symlink"):
        StudentGenerator(
            checkpoint_path=str(checkpoint),
            tokenizer_path=str(tokenizer_link),
            d_model=64,
            num_heads=4,
            seq_len=32,
        )


def test_student_does_real_generation_not_the_mock():
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30),
                                       vocab_size=512)
        tpath = os.path.join(tmp, "tok.json")
        tok.save(tpath)
        # no checkpoint -> random-init model (still REAL generation, not a stub)
        sg = StudentGenerator(checkpoint_path=os.path.join(tmp, "absent.pt"),
                              tokenizer_path=tpath, d_model=64, num_heads=4, seq_len=32)
        res = sg.generate_quadruplet("Recursion", max_new_tokens=8)
        assert {"topic", "instruction", "reasoning", "code", "testbench"} <= set(res)
        assert res["topic"] == "Recursion"
        # the hallmark of the de-mock: it is NOT the hardcoded stub
        assert res["code"] != OLD_MOCK
        assert "void solve() { }" not in res["code"]
        assert isinstance(res["reasoning"], str) and isinstance(res["code"], str)


@pytest.mark.parametrize(
    ("native", "reasoning_format", "open_tag", "close_tag"),
    (
        (True, "think-v1", "<think>", "</think>"),
        (True, "thought-legacy", "<thought>", "</thought>"),
        (False, "thought-legacy", "<thought>", "</thought>"),
    ),
)
def test_student_prompt_and_parser_follow_bound_tokenizer_schema(
        native, reasoning_format, open_tag, close_tag):
    prompts = []

    class FakeTokenizer:
        has_native_think_tokens = native
        eos_id = 2

        def encode(self, text):
            prompts.append(text)
            return [1, 3]

        def decode(self, ids):
            return f"proof{close_tag}int f(void){{return 1;}}"

    class FakeModel:
        def parameters(self):
            yield torch.zeros(1)

        def generate(self, input_ids, **kwargs):
            return torch.tensor(
                [input_ids[0].tolist() + [7, 2]], dtype=torch.long)

    student = object.__new__(StudentGenerator)
    student.tokenizer = FakeTokenizer()
    student.model = FakeModel()
    student.seq_len = 32
    student.reasoning_format = reasoning_format

    result = student.generate_quadruplet("schema", max_new_tokens=8)

    assert prompts == [f"Write strict ISO C11 for: schema\n{open_tag}\n"]
    assert result["reasoning"] == "proof"
    assert result["code"] == "int f(void){return 1;}"


def test_generate_quadruplet_returns_empty_quad_on_model_error():
    # A model.generate failure (OOM / device error) must NOT crash the STaR batch: the generator
    # returns an EMPTY quad (empty testbench/code) that the orchestrator treats as a rejected
    # sample (contract_violation) and moves past.
    with tempfile.TemporaryDirectory() as tmp:
        tok = ReasoningTokenizer.train(iter(["int main(void){return 0;}", "<thought>x</thought>y"] * 30),
                                       vocab_size=512)
        tpath = os.path.join(tmp, "tok.json")
        tok.save(tpath)
        sg = StudentGenerator(checkpoint_path=os.path.join(tmp, "absent.pt"),
                              tokenizer_path=tpath, d_model=64, num_heads=4, seq_len=32)

        def _boom(*a, **k):
            raise RuntimeError("CUDA out of memory")

        sg.model.generate = _boom
        res = sg.generate_quadruplet("Recursion", max_new_tokens=8)
        assert {"topic", "instruction", "reasoning", "code", "testbench"} <= set(res)
        assert res["topic"] == "Recursion"
        assert res["reasoning"] == "" and res["code"] == "" and res["testbench"] == ""
