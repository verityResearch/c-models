import pytest

from bound_verifier import make_bound_verifier


CONFIG = {
    "container_image": "sha256:" + "1" * 64,
    "exec_timeout": 5,
    "docker_timeout": 60,
    "require_distinct_outputs": True,
    "exec_cpus": "1",
    "exec_memory": "512m",
}


class ExactVerifier:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def test_make_bound_verifier_passes_and_checks_every_setting():
    verifier = make_bound_verifier(
        ExactVerifier, CONFIG, purpose="test")
    assert verifier.container_image == CONFIG["container_image"]
    assert verifier.require_distinct_outputs is True


class DriftedVerifier(ExactVerifier):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.exec_memory = "1g"


def test_make_bound_verifier_rejects_constructor_or_env_drift():
    with pytest.raises(RuntimeError, match="exec_memory"):
        make_bound_verifier(DriftedVerifier, CONFIG, purpose="test")
