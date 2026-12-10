"""Construct a verifier from immutable profile settings without env drift."""

from __future__ import annotations

from typing import Any, Callable, Mapping


def make_bound_verifier(
    verifier_factory: Callable[..., Any],
    config: Mapping[str, Any],
    *,
    purpose: str,
) -> Any:
    expected = {
        "container_mode": True,
        "container_image": config["container_image"],
        "exec_timeout": config["exec_timeout"],
        "docker_timeout": config["docker_timeout"],
        "require_distinct_outputs": config["require_distinct_outputs"],
        "exec_cpus": config["exec_cpus"],
        "exec_memory": config["exec_memory"],
    }
    verifier = verifier_factory(**expected)
    drift = {
        field: (value, getattr(verifier, field, None))
        for field, value in expected.items()
        if getattr(verifier, field, None) != value
    }
    if drift:
        raise RuntimeError(f"{purpose} verifier drifted from bound profile: {drift}")
    return verifier
