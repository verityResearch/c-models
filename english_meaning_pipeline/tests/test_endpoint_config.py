import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as eng_main
import evolve_dataset
from src.generation.teacher import TeacherModel
from src.verification.adversarial import AdversarialJudge
from src.verification.engine import VerificationEngine


def test_english_components_require_endpoint_without_env(monkeypatch):
    monkeypatch.delenv("ENGLISH_BASE_URL", raising=False)

    for factory in (
        lambda: TeacherModel(api_key="k"),
        lambda: VerificationEngine(api_key="k"),
        lambda: AdversarialJudge(api_key="k"),
    ):
        with pytest.raises(ValueError, match="ENGLISH_BASE_URL"):
            factory()


def test_english_components_use_env_endpoint(monkeypatch):
    monkeypatch.setenv("ENGLISH_BASE_URL", "http://env-endpoint.test:3000")

    teacher = TeacherModel(api_key="k")
    verifier = VerificationEngine(api_key="k")
    adversarial = AdversarialJudge(api_key="k")

    assert teacher.base_url == "http://env-endpoint.test:3000"
    assert verifier.base_url == "http://env-endpoint.test:3000"
    assert verifier.adv_judge.base_url == "http://env-endpoint.test:3000"
    assert adversarial.base_url == "http://env-endpoint.test:3000"


def test_main_requires_endpoint_when_no_base_url_or_env(monkeypatch, tmp_path, capsys):
    argv = [
        "main.py",
        "--target",
        "1",
        "--api-key",
        "k",
        "--output",
        str(tmp_path / "dataset.json"),
    ]

    monkeypatch.delenv("ENGLISH_BASE_URL", raising=False)
    monkeypatch.delenv("ENGLISH_GENERATOR_BASE_URL", raising=False)
    monkeypatch.delenv("ENGLISH_VALIDATOR_BASE_URL", raising=False)
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc:
        asyncio.run(eng_main.main())

    assert exc.value.code == 1
    assert "ENGLISH_BASE_URL" in capsys.readouterr().out


def test_evolve_requires_endpoint_when_env_missing(monkeypatch, capsys):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    monkeypatch.delenv("ENGLISH_BASE_URL", raising=False)
    monkeypatch.delenv("ENGLISH_GENERATOR_BASE_URL", raising=False)
    monkeypatch.delenv("ENGLISH_VALIDATOR_BASE_URL", raising=False)

    with pytest.raises(SystemExit) as exc:
        asyncio.run(evolve_dataset.main())

    assert exc.value.code == 1
    assert "ENGLISH_BASE_URL" in capsys.readouterr().out
