"""JSONL and manifest writer for exploration-grade candidates."""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict


_SAFE_REASON_RE = re.compile(r"[^A-Za-z0-9_-]+")


class ExplorationWriter:
    def __init__(self, output_dir: os.PathLike[str] | str, per_file: int = 1000) -> None:
        self.output_dir = Path(output_dir)
        self.reject_dir = self.output_dir / "rejects"
        self.manifest_dir = self.output_dir / "manifests"
        self.per_file = max(1, int(per_file))
        if self.output_dir.exists():
            marker_path = self.output_dir / ".per_file"
            if marker_path.exists():
                try:
                    marker_value = int(marker_path.read_text(encoding="utf-8").strip())
                except (OSError, ValueError) as exc:
                    raise ValueError("invalid .per_file marker") from exc
                if marker_value != self.per_file:
                    raise ValueError(".per_file marker does not match requested per_file")
            existing = [
                path for path in self.output_dir.iterdir()
                if path.name != ".per_file"
            ]
            if existing:
                raise ValueError("exploration output directory is not empty")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.reject_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / ".per_file").write_text(
            f"{self.per_file}\n",
            encoding="utf-8",
        )

        self.accepted = 0
        self.source_counts: Counter[str] = Counter()
        self.reject_counts: Counter[str] = Counter()
        self.novelty_scores: list[float] = []

    def _accept_path(self) -> Path:
        index = (self.accepted // self.per_file) + 1
        return self.output_dir / f"explore_{index:04d}.jsonl"

    @staticmethod
    def _append_jsonl(path: Path, event: Dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, sort_keys=True) + "\n")

    def accept(self, row: Dict[str, Any]) -> None:
        self._append_jsonl(self._accept_path(), row)
        self.accepted += 1
        source = row.get("source")
        if source is not None:
            self.source_counts[str(source)] += 1
        novelty = row.get("novelty")
        if isinstance(novelty, dict):
            score = novelty.get("score")
            if isinstance(score, (int, float)):
                self.novelty_scores.append(float(score))

    def reject(self, reason: str, event: Dict[str, Any]) -> None:
        clean_reason = _SAFE_REASON_RE.sub(
            "_",
            str(reason or "rejected_unknown"),
        ).strip("_")
        if not clean_reason:
            clean_reason = "rejected_unknown"
        self._append_jsonl(self.reject_dir / f"{clean_reason}.jsonl", event)
        self.reject_counts[clean_reason] += 1

    def write_manifest(self, metadata: Dict[str, Any]) -> Path:
        scores = self.novelty_scores
        novelty_summary = {
            "min": min(scores) if scores else None,
            "max": max(scores) if scores else None,
            "avg": (sum(scores) / len(scores)) if scores else None,
        }
        manifest = dict(metadata)
        manifest["counts"] = {
            "accepted": self.accepted,
            "accepted_by_source": dict(sorted(self.source_counts.items())),
            "rejected": dict(sorted(self.reject_counts.items())),
        }
        manifest["novelty"] = novelty_summary

        path = self.manifest_dir / "run_manifest.json"
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        tmp_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
        return path
