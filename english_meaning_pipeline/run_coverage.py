"""English topic coverage report.

Run any time to see verified coverage against the current English topic tree:

    python english_meaning_pipeline/run_coverage.py
    python english_meaning_pipeline/run_coverage.py --write
    python english_meaning_pipeline/run_coverage.py --target-per-topic 5
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.generation.coverage import (  # noqa: E402
    coverage_report,
    topic_counts,
    topics_needing_samples,
    verified_dataset_paths,
    write_lists,
)
from src.generation.topic_tree import get_all_topics  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="English topic coverage report.")
    ap.add_argument("--verified-dir", default="english_meaning_pipeline/data/verified")
    ap.add_argument("--write", action="store_true",
                    help="rewrite expected/verified/missing .txt lists")
    ap.add_argument("--out-dir", default="english_meaning_pipeline/data/coverage",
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
    for topic, count in sorted(report["counts"].items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {count:4d}  {topic}")
    print("\nfirst missing topics:")
    for topic in report["missing"][:10]:
        print(f"     0  {topic}")

    if args.write:
        write_lists(report, args.out_dir, domain="eng")
        print(f"\nwrote expected/verified/missing_eng_topics.txt -> {args.out_dir}/")


if __name__ == "__main__":
    main()
