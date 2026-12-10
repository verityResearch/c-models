from pathlib import Path
import subprocess
import sys

import torch

import star_loop
from src.generation import student_interface

ReasoningTokenizer = student_interface.ReasoningTokenizer


def test_star_loop_isolates_strict_main_after_gem_main_import():
    repo = Path(__file__).resolve().parents[2]
    gem = repo / "gem_pipeline"
    strict = repo / "strict_c_pipeline"
    script = f"""
import pathlib
import sys
sys.path.insert(0, {str(strict)!r})
sys.path.insert(0, {str(gem)!r})
import main
assert pathlib.Path(main.__file__).resolve() == pathlib.Path({str(gem / 'main.py')!r}).resolve()
from src.generation import student_interface
sys.path.insert(0, {str(strict)!r})
import star_loop
assert pathlib.Path(sys.modules['main'].__file__).resolve() == pathlib.Path({str(strict / 'main.py')!r}).resolve()
assert star_loop.load_existing_dataset.__module__ == 'main'
"""

    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=repo,
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_auto_selected_star_checkpoint_requires_bound_metadata(tmp_path):
    checkpoint = tmp_path / "star.pt"
    checkpoint.write_bytes(b"raw")
    try:
        star_loop._student_loader_kwargs(
            str(checkpoint),
            auto_selected_checkpoint=True,
            student_architecture=None,
        )
    except student_interface.CheckpointMetadataError as exc:
        assert "no bound training-state sidecar" in str(exc)
    else:  # pragma: no cover - explicit for actionable failure output
        raise AssertionError("auto-selected raw checkpoint inherited defaults")


def test_auto_selected_bound_checkpoint_defers_to_metadata(tmp_path):
    checkpoint = tmp_path / "star.pt"
    checkpoint.write_bytes(b"weights")
    (tmp_path / "star.train_state.pt").write_bytes(b"metadata")
    assert star_loop._student_loader_kwargs(
        str(checkpoint),
        auto_selected_checkpoint=True,
        student_architecture=None,
    ) == {}


def test_explicit_star_checkpoint_defers_to_bound_metadata():
    assert star_loop._student_loader_kwargs(
        "custom.pt",
        auto_selected_checkpoint=False,
        student_architecture=None,
    ) == {}


def test_explicit_raw_star_checkpoint_can_supply_complete_architecture():
    requested = {
        "d_model": 128,
        "num_heads": 4,
        "n_layers": 3,
        "n_kv_heads": 4,
        "seq_len": 256,
        "rope_theta": 10000.0,
        "d_ff": 512,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    assert star_loop._student_loader_kwargs(
        "custom.pt",
        auto_selected_checkpoint=False,
        student_architecture=requested,
    ) == requested


def test_star_student_loader_constructs_real_bound_current_model(tmp_path):
    tokenizer = ReasoningTokenizer.train(
        iter(["int main(void){return 0;}"] * 40), vocab_size=512
    )
    tokenizer_path = tmp_path / "tokenizer.json"
    checkpoint = tmp_path / "star.pt"
    tokenizer.save(str(tokenizer_path))
    model = student_interface._gem_main.TinyLanguageModel(
        vocab_size=tokenizer.vocab_size,
        d_model=64,
        num_heads=4,
        n_layers=2,
        seq_len=32,
    )
    torch.save(model.state_dict(), checkpoint)
    metadata = student_interface._gem_checkpoint_metadata
    metadata.save_metadata_sidecar(
        checkpoint,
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
            "vocab_size": tokenizer.vocab_size,
            "tokenizer_sha256": metadata.sha256_file(tokenizer_path),
        },
    )

    student = star_loop.StudentGenerator(
        str(checkpoint),
        tokenizer_path=str(tokenizer_path),
        **star_loop._student_loader_kwargs(
            str(checkpoint),
            auto_selected_checkpoint=True,
            student_architecture=None,
        ),
    )
    assert student.model.num_heads == 4
    assert student.seq_len == 32
