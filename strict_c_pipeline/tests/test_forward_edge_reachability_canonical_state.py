"""Exact-byte and capacity pins for reachability state composition."""

from __future__ import annotations

from types import ModuleType

import pytest

from src.verification import forward_edge_guarded_rule_reachability as guarded
from src.verification import forward_edge_lazy_jump_slot_rule_reachability as lazy
from src.verification import forward_edge_local_guarded_reachability as local
from src.verification import (
    forward_edge_missing_rip_resolver_rule_reachability as resolver,
)
from src.verification import forward_edge_ordinary_plt_rule_reachability as ordinary
from src.verification import forward_edge_partitioned_reachability as partitioned
from src.verification import (
    forward_edge_startup_singleton_rule_reachability as startup,
)


_CASES = (
    (guarded, "_canonical_bytes", "inventory_sha256"),
    (local, "_canonical_bytes", "inventory_sha256"),
    (partitioned, "_canonical_bytes", "contract_sha256"),
    (ordinary, "_canonical", "inventory_sha256"),
    (resolver, "_canonical", "inventory_sha256"),
    (startup, "_canonical", "inventory_sha256"),
    (lazy, "_canonical", "inventory_sha256"),
)


@pytest.mark.parametrize(("module", "canonical_name", "digest_key"), _CASES)
def test_canonical_state_is_byte_identical(
    module: ModuleType,
    canonical_name: str,
    digest_key: str,
) -> None:
    canonical = getattr(module, canonical_name)
    digest = "a" * 64
    payload = {
        "dispositions": [
            {"site": index, "status": "bound" if index % 2 else "missing"}
            for index in range(32)
        ],
        "reachable_row_counts": list(range(32)),
    }
    unsigned = canonical(payload)

    assert module._canonical_state(digest, unsigned) == canonical({
        digest_key: digest,
        "payload": payload,
    })


@pytest.mark.parametrize(("module", "_canonical_name", "_digest_key"), _CASES)
def test_canonical_state_retains_combined_capacity(
    module: ModuleType,
    _canonical_name: str,
    _digest_key: str,
) -> None:
    with pytest.raises(RuntimeError, match="capacity"):
        module._canonical_state(
            "a" * 64,
            b"x" * module.MAX_CANONICAL_BYTES,
        )
