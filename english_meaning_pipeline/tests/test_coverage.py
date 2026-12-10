import json
import os
import tempfile

from src.generation.coverage import (
    coverage_report,
    topic_counts,
    topics_needing_samples,
    write_lists,
)


TOPICS = [
    "Formal Logic: Syllogisms",
    "Formal Logic: Truth Tables",
    "Semantic Parsing: Ambiguity",
]


def _dataset(path, topics):
    with open(path, "w") as f:
        json.dump([{"sample": {"topic": t}} for t in topics], f)


def test_topic_counts_reads_english_sample_records():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dataset.json")
        _dataset(path, [TOPICS[0], TOPICS[0], TOPICS[2]])

        counts = topic_counts([path])

        assert counts[TOPICS[0]] == 2
        assert counts[TOPICS[1]] == 0
        assert counts[TOPICS[2]] == 1


def test_topics_needing_samples_weights_by_deficit():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dataset.json")
        _dataset(path, [TOPICS[0], TOPICS[2]])
        counts = topic_counts([path])

        pool = topics_needing_samples(counts, TOPICS, target_per_topic=2)

        assert pool == [TOPICS[0], TOPICS[1], TOPICS[1], TOPICS[2]]


def test_write_lists_emits_clean_missing_topics_not_diff_output():
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "dataset.json")
        _dataset(path, [TOPICS[0]])
        report = coverage_report(topic_counts([path]), TOPICS)

        write_lists(report, d, domain="eng")

        missing = open(os.path.join(d, "missing_eng_topics.txt")).read().splitlines()
        verified = open(os.path.join(d, "verified_eng_topics.txt")).read().splitlines()
        assert missing == [TOPICS[1], TOPICS[2]]
        assert verified == [TOPICS[0]]
        assert not any(line.startswith(("< ", "> ", "---")) for line in missing)
