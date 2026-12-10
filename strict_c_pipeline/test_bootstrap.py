import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import pytest

# Add path
sys.path.append(os.path.abspath("strict_c_pipeline"))

from src.generation.orchestrator import PipelineOrchestrator
from src.generation.student_interface import (
    CheckpointMetadataError,
    StudentGenerator,
    training_state_path,
)
from src.generation.topic_tree import get_all_topics
from src.verification.engine import VerificationEngine


DEFAULT_CHECKPOINT = (
    "gem_pipeline/checkpoints/think_v1/combined_english_c_weights.pt")


async def run_bootstrap(
    checkpoint: str | os.PathLike[str] = DEFAULT_CHECKPOINT,
    topic_limit: int = 5,
    student_architecture: Mapping[str, Any] | None = None,
) -> int:
    print("Starting Bootstrap Test...")
    checkpoint_path = Path(checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint {checkpoint_path} not found.")

    architecture = student_architecture
    if (
        architecture is None
        and checkpoint_path == Path(DEFAULT_CHECKPOINT)
        and not Path(training_state_path(checkpoint_path)).is_file()
    ):
        raise CheckpointMetadataError(
            "default bootstrap checkpoint is an unbound historical artifact; "
            "use a current bound checkpoint or pass a complete verified "
            "student_architecture for a current raw model"
        )
    gen = StudentGenerator(
        str(checkpoint_path), **({} if architecture is None else dict(architecture))
    )
    verifier = VerificationEngine(container_mode=False)  # trusted hand-written fixtures
    orchestrator = PipelineOrchestrator(gen, verifier)

    topics = get_all_topics()[:topic_limit]
    print(f"Testing student generation on {len(topics)} topics...")

    results = await orchestrator.run_pipeline(topics)

    success_count = sum(1 for r in results if r["verification"]["success"])
    print(f"Success Count: {success_count}/{len(topics)}")
    if success_count != len(topics):
        raise RuntimeError(f"Bootstrap only admitted {success_count}/{len(topics)} topics.")

    for i, res in enumerate(results):
        status = "PASS" if res["verification"]["success"] else "FAIL"
        print(f"  - Topic {i+1}: {res['quadruplet']['topic']} [{status}]")
    return success_count


def test_bootstrap_missing_checkpoint_is_not_success(tmp_path):
    with pytest.raises(FileNotFoundError):
        asyncio.run(run_bootstrap(tmp_path / "missing.pt"))


def test_default_bootstrap_rejects_unbound_historical_artifact(monkeypatch):
    monkeypatch.setattr(Path, "exists", lambda _path: True)
    monkeypatch.setattr(Path, "is_file", lambda _path: False)
    with pytest.raises(CheckpointMetadataError, match="historical artifact"):
        asyncio.run(run_bootstrap(DEFAULT_CHECKPOINT))


def test_bootstrap_checkpoint_when_enabled():
    checkpoint = os.getenv("STRICT_C_BOOTSTRAP_CHECKPOINT", DEFAULT_CHECKPOINT)
    if os.getenv("STRICT_C_BOOTSTRAP_REQUIRED") != "1":
        pytest.skip("Set STRICT_C_BOOTSTRAP_REQUIRED=1 to run the checkpoint smoke.")
    assert Path(checkpoint).exists()
    asyncio.run(run_bootstrap(checkpoint))


if __name__ == "__main__":
    try:
        asyncio.run(run_bootstrap())
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
