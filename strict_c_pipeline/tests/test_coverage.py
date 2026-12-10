import os, sys, json, tempfile, collections
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # strict_c_pipeline/
from src.generation.coverage import (
    topic_counts, coverage_report, topics_needing_samples, write_lists,
    verified_dataset_paths, is_worker_dataset, is_base_dataset)

TOPICS = ["A: one", "A: two", "B: three", "B: four"]


def test_base_only_excludes_worker_datasets():
    # audit LOW#4: --target-per-topic coverage must count only fresh BASE samples, not derived worker
    # corpora (evolved/mutated/induced/STaR/gold) -- else a topic present only in a worker dataset
    # reads as "covered" and its real base gap is never filled.
    assert is_worker_dataset("x/evolved_dataset.json")
    assert is_worker_dataset("x/mutated_dataset.json")
    assert is_worker_dataset("x/inductive_dataset.json")
    assert is_worker_dataset("x/star_dataset_iter3.json")
    assert is_worker_dataset("x/high_fidelity_c_gold.json")
    assert is_worker_dataset("x/curated_f95_114_worker.json")
    assert is_worker_dataset("x/mellum_probe_dataset.json")
    assert is_worker_dataset("x/mellum_worker_dataset.json")
    assert is_worker_dataset("x/oss20b_worker_dataset.json")
    assert is_worker_dataset("x/dataset.stamped_sampleA.json")
    assert not is_worker_dataset("x/dataset.json")
    assert is_base_dataset("x/dataset.json")
    assert not is_base_dataset("x/dataset.stamped_sampleA.json")
    with tempfile.TemporaryDirectory() as d:
        _dataset(os.path.join(d, "dataset.json"), ["A: one"])
        _dataset(os.path.join(d, "evolved_dataset.json"), ["B: three"])
        _dataset(os.path.join(d, "mutated_dataset.json"), ["B: four"])
        _dataset(os.path.join(d, "mellum_probe_dataset.json"), ["A: two"])
        base = verified_dataset_paths(d, base_only=True)
        allp = verified_dataset_paths(d)
        assert [os.path.basename(p) for p in base] == ["dataset.json"]
        assert len(allp) == 4
        # a topic only in a worker dataset is NOT covered under base_only
        counts = topic_counts(base)
        assert counts.get("A: one") == 1
        assert "B: three" not in counts and "B: four" not in counts


def _dataset(path, topics):
    json.dump([{"quadruplet": {"topic": t, "code": "c"}} for t in topics], open(path, "w"))


def test_topic_counts_across_datasets():
    with tempfile.TemporaryDirectory() as d:
        _dataset(os.path.join(d, "a.json"), ["A: one", "A: one", "B: three"])
        _dataset(os.path.join(d, "b.json"), ["A: one", "B: four"])
        counts = topic_counts([os.path.join(d, "a.json"), os.path.join(d, "b.json"), os.path.join(d, "absent.json")])
        assert counts["A: one"] == 3 and counts["B: three"] == 1 and counts["B: four"] == 1


def test_topic_counts_fails_loudly_on_corrupt_existing_dataset():
    with tempfile.TemporaryDirectory() as d:
        valid = os.path.join(d, "valid.json")
        corrupt = os.path.join(d, "corrupt.json")
        _dataset(valid, ["A: one"])
        with open(corrupt, "w", encoding="utf-8") as handle:
            handle.write('{"schema_version": 2, "samples": [')

        with pytest.raises(ValueError, match="refusing to undercount topics"):
            topic_counts([valid, corrupt])


def test_topic_counts_fails_loudly_on_unknown_schema():
    with tempfile.TemporaryDirectory() as d:
        future = os.path.join(d, "future.json")
        with open(future, "w", encoding="utf-8") as handle:
            json.dump({"schema_version": 999, "samples": []}, handle)

        with pytest.raises(ValueError, match="could not be loaded"):
            topic_counts([future])


def test_topic_counts_fails_loudly_on_broken_dataset_symlink():
    with tempfile.TemporaryDirectory() as d:
        broken = os.path.join(d, "dataset.json")
        os.symlink(os.path.join(d, "missing-target.json"), broken)

        with pytest.raises(ValueError, match="broken symlink"):
            topic_counts([broken])


def test_coverage_report_covered_missing_stale():
    counts = collections.Counter({"A: one": 2, "B: three": 1, "Z: gone": 5})
    rep = coverage_report(counts, TOPICS)
    assert rep["total"] == 4
    assert rep["covered"] == ["A: one", "B: three"]
    assert rep["missing"] == ["A: two", "B: four"]
    assert rep["stale"] == ["Z: gone"]               # in data, not in current tree
    assert rep["counts"]["A: one"] == 2 and rep["counts"]["A: two"] == 0


def test_topics_needing_samples_weights_by_deficit():
    counts = collections.Counter({"A: one": 2, "B: three": 1})
    pool = topics_needing_samples(counts, TOPICS, target_per_topic=2)
    # A:one satisfied (2>=2) -> absent; A:two needs 2; B:three needs 1; B:four needs 2
    assert "A: one" not in pool
    assert pool.count("A: two") == 2 and pool.count("B: three") == 1 and pool.count("B: four") == 2


def test_topics_needing_samples_empty_when_all_satisfied():
    counts = collections.Counter({t: 3 for t in TOPICS})
    assert topics_needing_samples(counts, TOPICS, target_per_topic=1) == []


def test_write_lists_emits_clean_sorted_lists():
    with tempfile.TemporaryDirectory() as d:
        rep = coverage_report(collections.Counter({"A: one": 1}), TOPICS)
        write_lists(rep, d, domain="c")
        missing = open(os.path.join(d, "missing_c_topics.txt")).read().splitlines()
        verified = open(os.path.join(d, "verified_c_topics.txt")).read().splitlines()
        assert verified == ["A: one"]
        assert "A: two" in missing and "<" not in "".join(missing)   # clean list, not diff output
