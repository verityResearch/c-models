"""Source wrappers for diversity exploration generation."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Tuple


_SCRIPTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPTS not in sys.path:
    sys.path.insert(0, _SCRIPTS)

from all_families import ALL_FAMILIES  # noqa: E402
from generate_candidates import build_candidate  # noqa: E402
from composition.engine import _settle, compose_settled  # noqa: E402
from composition.primitives import load_full_pool  # noqa: E402
from masked_composition.audit import validate_masked_composition_sample  # noqa: E402
from masked_composition.generate_diverse import generate_sample as generate_masked_diverse  # noqa: E402


@dataclass(frozen=True)
class BuiltCandidate:
    source: str
    source_version: str
    quad: Dict[str, Any]
    meta: Dict[str, Any]


def _mark_exploration_quad(quad: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(quad)
    out.pop("_meta", None)
    out["candidate"] = True
    out["verified"] = False
    return out


class CompositionSource:
    source = "composition"
    source_version = "composition_v1"

    def __init__(self, depths: Iterable[int] = range(2, 11)) -> None:
        self.depths: Tuple[int, ...] = tuple(int(d) for d in depths)
        if not self.depths:
            raise ValueError("CompositionSource requires at least one depth")
        self.pool = load_full_pool()

    def build(self, serial: int) -> BuiltCandidate:
        idx = int(serial)
        depth = self.depths[idx % len(self.depths)]
        chain, _ref, seeds, exps = _settle(idx, depth, self.pool)
        quad = compose_settled(idx, depth, chain, seeds, exps)
        primitive_sequence = [prim.name for prim, _params in chain]
        return BuiltCandidate(
            source=self.source,
            source_version=self.source_version,
            quad=_mark_exploration_quad(quad),
            meta={
                "depth": depth,
                "primitive_sequence": primitive_sequence,
                "structural_audit": "source_verified_by_verify_composition",
            },
        )


class MaskedCompositionDiverseSource:
    source = "masked_composition_diverse"
    source_version = "masked_composition_diverse_v1"

    def build(self, serial: int) -> BuiltCandidate:
        raw = generate_masked_diverse(int(serial))
        ok, reason = validate_masked_composition_sample(raw)
        if not ok:
            raise ValueError(f"masked composition structural audit failed: {reason}")
        raw_meta = dict(raw.get("_meta") or {})
        return BuiltCandidate(
            source=self.source,
            source_version=self.source_version,
            quad=_mark_exploration_quad(raw),
            meta={
                "k": raw_meta.get("k"),
                "op_sequence": list(raw_meta.get("ops") or []),
                "pattern": list(raw_meta.get("pattern") or []),
                "pred_trap_kills": raw_meta.get("pred_trap_kills"),
                "target": raw_meta.get("target"),
                "structural_audit": "passed",
            },
        )


class LegacyFamilySource:
    source = "legacy_all_families"
    source_version = "all_families_background_v1"

    def build(self, serial: int) -> BuiltCandidate:
        serial = int(serial)
        family_count = len(ALL_FAMILIES)
        family_index = serial % family_count
        local_index = serial // family_count
        quad = build_candidate(local_index, family_index=family_index, complexity=serial % 4)
        return BuiltCandidate(
            source=self.source,
            source_version=self.source_version,
            quad=_mark_exploration_quad(quad),
            meta={
                "family_index": family_index,
                "local_index": local_index,
                "complexity": serial % 4,
                "structural_audit": "not_applicable",
            },
        )
