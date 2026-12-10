"""Deterministic source scheduling and gating for exploration candidates."""

from __future__ import annotations

import math
from collections import Counter
from itertools import cycle
from typing import Any, Dict, Mapping

from explore.novelty import NoveltyTracker


def make_weighted_schedule(
    source_weights: Mapping[str, float],
    slots: int = 100,
) -> list[str]:
    if not source_weights:
        raise ValueError("source_weights must not be empty")
    if slots <= 0:
        raise ValueError("slots must be positive")

    weights = [(name, float(weight)) for name, weight in source_weights.items()]
    if any(not math.isfinite(weight) for _name, weight in weights):
        raise ValueError("source_weights must contain only finite weights")
    if any(weight < 0 for _name, weight in weights):
        raise ValueError("source_weights must not contain negative weights")
    total = sum(weight for _name, weight in weights)
    if total <= 0:
        raise ValueError("source_weights must have a positive total")

    raw_counts = [(name, weight / total * slots) for name, weight in weights]
    counts = {name: int(raw) for name, raw in raw_counts}
    assigned = sum(counts.values())
    remainder = slots - assigned
    fractions = sorted(
        enumerate(raw_counts),
        key=lambda item: (-(item[1][1] - int(item[1][1])), item[0]),
    )
    for _idx, (name, _raw) in fractions[:remainder]:
        counts[name] += 1

    positioned: list[tuple[float, int, str]] = []
    for order, (name, _weight) in enumerate(weights):
        count = counts[name]
        for index in range(count):
            positioned.append(((index + 1) / (count + 1), order, name))
    return [name for _pos, _order, name in sorted(positioned)]


class DiversityMixer:
    def __init__(
        self,
        sources: Mapping[str, Any],
        source_weights: Mapping[str, float],
        writer: Any,
        max_code_skeleton: int = 1,
        max_instruction_template: int = 2,
        min_score: float = 0.15,
    ) -> None:
        missing = [name for name in source_weights if name not in sources]
        if missing:
            raise ValueError(f"source_weights reference unknown sources: {missing}")

        self.sources = dict(sources)
        self.source_weights = dict(source_weights)
        self.writer = writer
        self.schedule = make_weighted_schedule(source_weights)
        self.tracker = NoveltyTracker(
            max_code_skeleton=max_code_skeleton,
            max_instruction_template=max_instruction_template,
            min_score=min_score,
        )
        self.serials: Counter[str] = Counter()
        self.rejected: Counter[str] = Counter()

    def _reject(self, reason: str, event: Dict[str, Any]) -> None:
        clean_reason = reason or "rejected_unknown"
        self.rejected[clean_reason] += 1
        self.writer.reject(clean_reason, event)

    def run(self, count: int, max_attempts: int) -> Dict[str, Any]:
        accepted = 0
        attempts = 0

        for source_name in cycle(self.schedule):
            if accepted >= count or attempts >= max_attempts:
                break
            attempts += 1
            source = self.sources[source_name]
            serial = self.serials[source_name]
            self.serials[source_name] += 1

            try:
                built = source.build(serial)
            except Exception as exc:
                self._reject(
                    "structural_audit",
                    {"source": source_name, "serial": serial, "error": str(exc)},
                )
                continue

            decision = self.tracker.evaluate(
                built.quad,
                built.source,
                built.meta,
            )
            if not decision.accepted:
                reason = decision.reject_reason or "rejected_unknown"
                self._reject(
                    reason,
                    {
                        "source": built.source,
                        "source_version": built.source_version,
                        "serial": serial,
                        "novelty": decision.novelty,
                        "quality": decision.quality,
                    },
                )
                continue

            row = dict(built.quad)
            row["exploration"] = True
            row["candidate"] = True
            row["verified"] = False
            row["source"] = built.source
            row["source_version"] = built.source_version
            row["novelty"] = decision.novelty
            row["quality"] = decision.quality
            self.writer.accept(row)
            self.tracker.accept(decision)
            accepted += 1

        return {
            "accepted": accepted,
            "attempts": attempts,
            "rejected": dict(sorted(self.rejected.items())),
        }
