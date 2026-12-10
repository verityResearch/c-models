"""Topic coverage: which topics already have verified samples, and which still need them.

Replaces the stale, hand-maintained {expected,verified,missing}_*.txt files (which were
old-tree snapshots and, for missing_*, raw `diff` output) with a live computation from
the verified dataset(s) against the CURRENT topic tree. Lets generation target the gaps
instead of re-rolling already-covered topics uniformly at random.
"""
import collections
import glob
import json
import os
import sys
from typing import Dict, Iterable, List, Sequence

# F2 SSOT migration (codex T02:20Z triage; NEEDS-A-LOOK confirmed as REAL):
# verified_dataset_paths() returns glob over data/verified/*.json — those are
# ALL verified datasets (dataset.json, evolved_dataset.json, mutated_dataset.json,
# induced_*.json). Pre-migration `isinstance(data, list)` rejected v2 dicts as
# "not a list" and silently zeroed the topic-counts → the coverage dashboard
# reported zero topic coverage on v2 corpora, defeating gap-targeting.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import load_verified_dataset  # noqa: E402


def topic_counts(dataset_paths: Sequence[str]) -> "collections.Counter":
    """Count verified samples per topic across one or more verified JSON datasets.
    F2 SSOT-migrated: routes through load_verified_dataset to accept both
    legacy bare-array and v2 wrapper. Existing unreadable, corrupt, or
    unknown-schema inputs fail loudly: silently treating them as zero coverage
    can misdirect ``--target-per-topic`` generation and overwrite operator
    expectations. Missing optional paths remain ignorable."""
    counts: "collections.Counter" = collections.Counter()
    for path in dataset_paths:
        if not os.path.exists(path):
            if os.path.lexists(path):
                raise ValueError(
                    f"coverage dataset {path!r} is a broken symlink; refusing "
                    "to undercount topics"
                )
            continue
        try:
            data = load_verified_dataset(path)
        except (json.JSONDecodeError, ValueError, OSError) as exc:
            raise ValueError(
                f"coverage dataset {path!r} could not be loaded; refusing "
                f"to undercount topics: {exc}"
            ) from exc
        if not isinstance(data, list):
            raise ValueError(
                f"coverage dataset {path!r} did not decode to a sample list; "
                "refusing to undercount topics"
            )
        for item in data:
            quad = item.get("quadruplet", item) if isinstance(item, dict) else {}
            if not isinstance(quad, dict):
                continue
            topic = quad.get("topic")
            if isinstance(topic, str) and topic:
                counts[topic] += 1
    return counts


# Explicit BASE dataset allowlist. ``base_only`` is a coverage planning control, so defaulting a
# new file name to "base" is the risky direction: worker/probe/curated corpora can mask real base
# gaps. New base corpora must be added here intentionally.
_BASE_DATASET_FILENAMES = {"dataset.json"}


def is_base_dataset(path: str) -> bool:
    """True if `path` is an intentional fresh-base coverage dataset."""
    return os.path.basename(path).lower() in _BASE_DATASET_FILENAMES


def is_worker_dataset(path: str) -> bool:
    """True if `path` is a derived/worker dataset (not fresh base coverage)."""
    return not is_base_dataset(path)


def verified_dataset_paths(verified_dir: str = "strict_c_pipeline/data/verified",
                           base_only: bool = False) -> List[str]:
    """Verified *.json datasets. With base_only=True, exclude derived/worker datasets (evolved,
    mutated, induced, STaR, gold) so coverage counts only fresh BASE samples (audit LOW#4)."""
    paths = sorted(glob.glob(os.path.join(verified_dir, "*.json")))
    return [p for p in paths if is_base_dataset(p)] if base_only else paths


def coverage_report(counts: "collections.Counter", topics: Iterable[str]) -> Dict:
    """Coverage of `topics` given per-topic `counts`.

    Returns covered/missing (sorted), per-topic counts, and `stale` topics that appear
    in the data but no longer exist in the tree (renamed/removed)."""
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
    """A selection pool of topics still below `target_per_topic`, each repeated by its
    deficit. `random.choices` over this pool naturally weights toward the most-needed
    topics and never picks an already-satisfied one -- driving toward even coverage."""
    pool: List[str] = []
    for topic in topics:
        deficit = target_per_topic - counts.get(topic, 0)
        if deficit > 0:
            pool.extend([topic] * deficit)
    return pool


def write_lists(report: Dict, out_dir: str, domain: str) -> None:
    """Write accurate {expected,verified,missing}_<domain>_topics.txt (clean lists,
    not diff output) so the human-facing tracking files reflect reality."""
    expected = sorted(report["counts"])
    _write(os.path.join(out_dir, f"expected_{domain}_topics.txt"), expected)
    _write(os.path.join(out_dir, f"verified_{domain}_topics.txt"), report["covered"])
    _write(os.path.join(out_dir, f"missing_{domain}_topics.txt"), report["missing"])


def _write(path: str, lines: List[str]) -> None:
    with open(path, "w") as f:
        f.write("\n".join(lines) + ("\n" if lines else ""))
