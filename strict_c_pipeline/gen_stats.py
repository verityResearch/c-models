"""Sample-generation tuning dashboard.

Aggregates the oracle's verdict signal (the real fine-tuning lever) from the outputs the
pipeline already writes -- no instrumentation of the hot generation path, no LLM calls:

  - PASSES : strict_c_pipeline/data/verified/dataset.json
  - FAILS  : strict_c_pipeline/data/failed/triage_queue.jsonl (+ rejected.jsonl)

Reports yield, failure distribution by category and topic, the reasoning-gate rate, and the
top compiler/sanitizer diagnostics -- i.e. *where* generation is losing, so prompts/grounding
can be tuned at the failing categories.

Run from the repo root:  python strict_c_pipeline/gen_stats.py [--json]
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from typing import Any, Dict, List

# F2 SSOT migration (codex T02:20Z triage): DATASET is a verified dataset
# (read-only stats consumer; v2-aware via SSOT). QUEUE + REJECTED are jsonl
# (line-delimited; not the wrapped verified format) — stay as raw jsonl reads.
_STRICT_C_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_STRICT_C_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import load_verified_dataset  # noqa: E402

DATASET = "strict_c_pipeline/data/verified/dataset.json"
QUEUE = "strict_c_pipeline/data/failed/triage_queue.jsonl"
REJECTED = "strict_c_pipeline/data/failed/rejected.jsonl"

_DIAG = re.compile(
    r"-W[\w=+-]+|-fanalyzer[\w-]*|heap-\w+|stack-\w+|use-after-\w+|double-free|"
    r"undefined behavior|signed integer overflow|division by zero|"
    r"SIG[A-Z]+|assert(?:ion)?|incompatible[\w ]*type|implicit (?:declaration|conversion)",
    re.IGNORECASE,
)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _read_dataset(path: str) -> List[Dict[str, Any]]:
    """F2 SSOT-migrated: routes through verified_dataset_io to accept both
    legacy bare-array and v2 wrapper. Preserves existing soft-fail posture
    (return [] on corruption/missing/schema-issue) since this is a STATS
    reader, not an admission gate — silent-empty on unknown-newer-schema
    is acceptable behavior for a read-only stats dashboard."""
    if not os.path.exists(path):
        return []
    try:
        return load_verified_dataset(path)
    except (json.JSONDecodeError, ValueError, OSError):
        return []


def compute(dataset_path: str = DATASET, queue_path: str = QUEUE,
            rejected_path: str = REJECTED) -> Dict[str, Any]:
    passes = _read_dataset(dataset_path)
    fails = _read_jsonl(queue_path) + _read_jsonl(rejected_path)

    n_pass, n_fail = len(passes), len(fails)
    total = n_pass + n_fail

    by_category = Counter(e.get("category", "uncategorized") for e in fails)
    by_topic = Counter(e.get("topic", "Unknown") for e in fails)

    diagnostics: Counter = Counter()
    for e in fails:
        for err in e.get("errors", []):
            for tok in _DIAG.findall(str(err)):
                diagnostics[tok.lower()] += 1

    reasoning_gate = by_category.get("reasoning_gate", 0)

    return {
        "passed": n_pass,
        "failed": n_fail,
        "total_attempts": total,
        "yield_pct": round(100.0 * n_pass / total, 1) if total else 0.0,
        "reasoning_gate_fails": reasoning_gate,
        "reasoning_gate_pct_of_fails": round(100.0 * reasoning_gate / n_fail, 1) if n_fail else 0.0,
        "by_category": dict(by_category.most_common()),
        "by_topic_top": dict(by_topic.most_common(10)),
        "top_diagnostics": dict(diagnostics.most_common(15)),
    }


def _print(stats: Dict[str, Any]) -> None:
    print("=== Sample-Gen Tuning Dashboard ===")
    print(f"Verified (pass): {stats['passed']}   Failed: {stats['failed']}   "
          f"Yield: {stats['yield_pct']}%  ({stats['total_attempts']} attempts)")
    if not stats["total_attempts"]:
        print("(no data yet -- run generation first)")
        return
    print(f"Reasoning-gate fails: {stats['reasoning_gate_fails']} "
          f"({stats['reasoning_gate_pct_of_fails']}% of failures)")
    print("\nFailures by category (tune the biggest first):")
    for cat, n in stats["by_category"].items():
        print(f"  {n:>5}  {cat}")
    print("\nTop failing topics:")
    for topic, n in stats["by_topic_top"].items():
        print(f"  {n:>5}  {topic[:70]}")
    print("\nTop diagnostics:")
    for tok, n in stats["top_diagnostics"].items():
        print(f"  {n:>5}  {tok}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Sample-generation tuning stats")
    ap.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--queue", default=QUEUE)
    ap.add_argument("--rejected", default=REJECTED)
    args = ap.parse_args()
    stats = compute(args.dataset, args.queue, args.rejected)
    if args.json:
        print(json.dumps(stats, indent=2))
    else:
        _print(stats)


if __name__ == "__main__":
    main()
