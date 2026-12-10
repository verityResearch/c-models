"""Topic coverage for English verified datasets.

Computes which current topic-tree entries already have verified samples and
which still need generation, so ``main.py --target-per-topic`` can route toward
coverage gaps instead of sampling uniformly forever.
"""
import collections
import glob
import json
import os
import sys
from typing import Dict, Iterable, List, Sequence

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import load_verified_dataset  # noqa: E402


def _topic_from_item(item) -> str:
    if not isinstance(item, dict):
        return ""
    sample = item.get("sample", item)
    if not isinstance(sample, dict):
        return ""
    topic = sample.get("topic")
    return topic if isinstance(topic, str) else ""


def topic_counts(dataset_paths: Sequence[str]) -> "collections.Counter":
    """Count verified English samples per topic across JSON datasets."""
    counts: "collections.Counter" = collections.Counter()
    for path in dataset_paths:
        if not os.path.exists(path):
            continue
        try:
            data = load_verified_dataset(path)
        except (json.JSONDecodeError, ValueError, OSError):
            continue
        if not isinstance(data, list):
            continue
        for item in data:
            topic = _topic_from_item(item)
            if topic:
                counts[topic] += 1
    return counts


def verified_dataset_paths(verified_dir: str = "english_meaning_pipeline/data/verified") -> List[str]:
    """All verified English *.json datasets in ``verified_dir``."""
    return sorted(glob.glob(os.path.join(verified_dir, "*.json")))


def coverage_report(counts: "collections.Counter", topics: Iterable[str]) -> Dict:
    """Return covered/missing/stale coverage for the current topic tree."""
    tree = list(topics)
    tset = set(tree)
    covered = sorted(t for t in tset if counts.get(t, 0) > 0)
    missing = sorted(t for t in tset if counts.get(t, 0) == 0)
    stale = sorted(t for t in counts if t not in tset)
    return {
        "total": len(tree),
        "covered": covered,
        "missing": missing,
        "stale": stale,
        "counts": {t: counts.get(t, 0) for t in tree},
    }


def topics_needing_samples(counts: "collections.Counter", topics: Sequence[str],
                           target_per_topic: int = 1) -> List[str]:
    """Return a weighted topic-selection pool for topics below target."""
    pool: List[str] = []
    for topic in topics:
        deficit = target_per_topic - counts.get(topic, 0)
        if deficit > 0:
            pool.extend([topic] * deficit)
    return pool


def write_lists(report: Dict, out_dir: str, domain: str) -> None:
    """Write clean expected/verified/missing topic lists for operators."""
    expected = sorted(report["counts"])
    _write(os.path.join(out_dir, f"expected_{domain}_topics.txt"), expected)
    _write(os.path.join(out_dir, f"verified_{domain}_topics.txt"), report["covered"])
    _write(os.path.join(out_dir, f"missing_{domain}_topics.txt"), report["missing"])


def _write(path: str, lines: List[str]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
