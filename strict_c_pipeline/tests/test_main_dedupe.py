import json
from collections import Counter

from main import (
    build_avoid_examples_by_topic,
    cap_and_filter_unique_samples,
    filter_unique_samples,
    sample_fingerprint,
    sample_function_names,
    write_verified_samples,
)
from verified_dataset_io import load_verified_dataset  # main's import put scripts/ on sys.path


def make_sample(instruction, code="int f(void){return 1;}",
                testbench="int f(void); int main(void){return f()==1?0:1;}"):
    return {
        "quadruplet": {
            "instruction": instruction,
            "reasoning": "<citation>ISO C11</citation> <invariant>x</invariant>",
            "code": code,
            "testbench": testbench,
            "topic": "topic",
        },
        "verification": {"success": True},
    }


def test_sample_fingerprint_uses_training_fields():
    first = make_sample("task")
    same_with_other_topic = make_sample("task")
    same_with_other_topic["quadruplet"]["topic"] = "other"
    different_code = make_sample("task", code="int f(void){return 2;}")

    assert sample_fingerprint(first) == sample_fingerprint(same_with_other_topic)
    assert sample_fingerprint(first) != sample_fingerprint(different_code)


def test_filter_unique_samples_discards_existing_and_in_batch_duplicates():
    existing = make_sample("task")
    novel = make_sample("other task")
    duplicate = make_sample("task")
    second_novel_duplicate = make_sample("other task")
    seen = {sample_fingerprint(existing)}

    unique, duplicate_count = filter_unique_samples(
        [duplicate, novel, second_novel_duplicate], seen)

    assert unique == [novel]
    assert duplicate_count == 2
    assert sample_fingerprint(novel) in seen


def test_topic_cap_does_not_mark_deferred_sample_as_duplicate():
    over_quota = make_sample("reusable")
    over_quota["quadruplet"]["topic"] = "full"
    later_deficit = make_sample("reusable")
    later_deficit["quadruplet"]["topic"] = "open"
    seen = set()

    accepted, duplicate_count, over_quota_count = cap_and_filter_unique_samples(
        [over_quota],
        seen,
        Counter({"full": 1, "open": 0}),
        target_per_topic=1,
    )

    assert accepted == []
    assert duplicate_count == 0
    assert over_quota_count == 1
    assert sample_fingerprint(over_quota) not in seen

    accepted, duplicate_count, over_quota_count = cap_and_filter_unique_samples(
        [later_deficit],
        seen,
        Counter({"full": 1, "open": 0}),
        target_per_topic=1,
    )

    assert accepted == [later_deficit]
    assert duplicate_count == 0
    assert over_quota_count == 0
    assert sample_fingerprint(later_deficit) in seen


def test_write_verified_samples_persists_compacted_dataset(tmp_path):
    first = make_sample("task")
    output = tmp_path / "dataset.json"

    write_verified_samples(str(output), [first])

    # axis-C I-8 migration (33811e4): write_verified_samples now delegates to the shared SSOT writer, which
    # emits the versioned {schema_version, samples} wrapper instead of a bare array. Assert the new shape +
    # that the samples round-trip through the SSOT reader.
    assert json.loads(output.read_text()) == {"schema_version": 2, "samples": [first]}
    assert load_verified_dataset(str(output)) == [first]


def test_sample_function_names_extracts_c_functions_only():
    sample = make_sample(
        "task",
        code=(
            "unsigned sum_down_iter(unsigned n){"
            "if(n == 0u){return 0u;} return n;}"
        ),
    )

    assert sample_function_names(sample) == ["sum_down_iter"]


def test_build_avoid_examples_by_topic_keeps_recent_unique_names():
    first = make_sample("a", code="int first(void){return 1;}")
    second = make_sample("b", code="int second(void){return 2;}")
    duplicate = make_sample("c", code="int first(void){return 3;}")
    other_topic = make_sample("d", code="int other(void){return 4;}")
    other_topic["quadruplet"]["topic"] = "other"

    avoid = build_avoid_examples_by_topic(
        [first, second, duplicate, other_topic], limit=1)

    assert avoid["topic"] == ["second"]
    assert avoid["other"] == ["other"]
