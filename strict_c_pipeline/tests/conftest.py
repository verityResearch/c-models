"""Shared fixtures for strict_c_pipeline tests."""
import pytest


@pytest.fixture
def state_proof_enabled(monkeypatch):
    """Enable the default-off ``STRICT_C_STATE_PROOF`` analyzer gate for one test."""
    monkeypatch.setenv("STRICT_C_STATE_PROOF", "1")
