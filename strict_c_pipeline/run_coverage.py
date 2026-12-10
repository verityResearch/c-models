"""Topic coverage report: what the verified dataset actually covers vs the current tree.

Replaces the stale/broken hand-made {expected,verified,missing}_c_topics.txt with an
accurate, automated computation. Run any time to see the gaps:

    python strict_c_pipeline/run_coverage.py                 # report
    python strict_c_pipeline/run_coverage.py --write         # also rewrite the .txt lists
    python strict_c_pipeline/run_coverage.py --target-per-topic 5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.generation.topic_tree import get_all_topics
from src.generation.coverage import (
    coverage_report, topic_counts, topics_needing_samples, verified_dataset_paths, write_lists)


def main():
    ap = argparse.ArgumentParser(description="Strict-C topic coverage report.")
    ap.add_argument("--verified-dir", default="strict_c_pipeline/data/verified")
    ap.add_argument("--write", action="store_true", help="rewrite expected/verified/missing .txt lists")
    ap.add_argument("--out-dir", default="strict_c_pipeline/data/coverage",
                    help="where --write puts the .txt lists")
    ap.add_argument("--target-per-topic", type=int, default=1)
    args = ap.parse_args()

    topics = get_all_topics()
    paths = verified_dataset_paths(args.verified_dir)
    counts = topic_counts(paths)
    report = coverage_report(counts, topics)

    print(f"datasets: {len(paths)} | tree topics: {report['total']}")
    print(f"covered (>=1 sample): {len(report['covered'])}")
    print(f"MISSING (0 samples):  {len(report['missing'])}")
    if report["stale"]:
        print(f"stale (in data, not in tree): {len(report['stale'])}")
    need = topics_needing_samples(counts, topics, args.target_per_topic)
    print(f"below target ({args.target_per_topic}/topic): {len(set(need))} topics, "
          f"{len(need)} samples to generate")

    print("\nmost-covered topics:")
    for t, c in sorted(report["counts"].items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {c:4d}  {t}")
    print("\nfirst missing topics:")
    for t in report["missing"][:10]:
        print(f"     0  {t}")

    if args.write:
        write_lists(report, args.out_dir, domain="c")
        print(f"\nwrote expected/verified/missing_c_topics.txt -> {args.out_dir}/")


if __name__ == "__main__":
    main()
