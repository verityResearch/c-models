from pathlib import Path


REPO = Path(__file__).resolve().parents[2]


def test_prompt_api_sample_requester_is_not_live_repo_tooling():
    assert not (REPO / "scripts" / "generate_samples.py").exists()
