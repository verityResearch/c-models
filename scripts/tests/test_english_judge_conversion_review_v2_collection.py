"""Pure partition checks are not evidence that pytest actually collected IDs."""

import pytest

from english_judge_conversion_review_v2_collection import compare_collected_ids


def fixture():
    return dict(full=("tests/a.py::test_a", "tests/b.py::test_b", "tests/c.py::test_c"),
                core=("tests/a.py::test_a",), shard_a=("tests/b.py::test_b",),
                shard_b=("tests/c.py::test_c",))


def test_exact_partition_counts_without_authority():
    result = compare_collected_ids(**fixture())
    assert result["counts"] == {"full": 3, "core": 1, "shard_a": 1, "shard_b": 1}
    assert result["collection_observed"] is False
    assert result["source_authenticated"] is False
    assert result["execution_verified"] is False


def test_collection_order_does_not_change_partition_result():
    values = fixture()
    expected = compare_collected_ids(**values)
    values["full"] = tuple(reversed(values["full"]))
    assert compare_collected_ids(**values) == expected


@pytest.mark.parametrize("lane", ["full", "core", "shard_a", "shard_b"])
@pytest.mark.parametrize("subclass_kind", ["tuple", "str"])
def test_exact_type_contract_rejects_subclasses(lane, subclass_kind):
    class TupleSubclass(tuple):
        pass

    class StrSubclass(str):
        pass

    values = fixture()
    if subclass_kind == "tuple":
        values[lane] = TupleSubclass(values[lane])
    else:
        values[lane] = (StrSubclass(values[lane][0]),)
    with pytest.raises(ValueError, match="required"):
        compare_collected_ids(**values)


@pytest.mark.parametrize("lane", ["full", "core", "shard_a", "shard_b"])
@pytest.mark.parametrize("bad", [(), [], ("",), (1,), ("x", "x"), ("x" * 4097,)])
def test_invalid_collections_reject(lane, bad):
    values = fixture()
    values[lane] = bad
    with pytest.raises(ValueError):
        compare_collected_ids(**values)


@pytest.mark.parametrize("change", ["gap", "extra", "overlap"])
def test_partition_drift_rejects(change):
    values = fixture()
    if change == "gap":
        values["full"] += ("tests/d.py::test_d",)
    elif change == "extra":
        values["shard_a"] += ("tests/d.py::test_d",)
    else:
        values["shard_a"] += values["core"]
    with pytest.raises(ValueError, match="partition"):
        compare_collected_ids(**values)


@pytest.mark.parametrize("lane", ["full", "core", "shard_a", "shard_b"])
def test_lane_count_limit_precedes_set_construction(lane):
    values = fixture()
    values[lane] = ("same",) * 100_001
    with pytest.raises(ValueError, match="bounded nonempty"):
        compare_collected_ids(**values)


def test_utf8_byte_limit_is_not_character_limit():
    values = fixture()
    values["full"] = ("\u20ac" * 1366,)
    with pytest.raises(ValueError, match="byte limit"):
        compare_collected_ids(**values)


def test_exact_utf8_byte_boundary_is_accepted():
    values = fixture()
    boundary = "\u20ac" * 1365 + "x"
    assert len(boundary.encode("utf-8")) == 4096
    values["full"] = (boundary, *values["full"][1:])
    values["core"] = (boundary,)
    assert compare_collected_ids(**values)["counts"]["full"] == 3


def test_aggregate_limit_counts_repeated_bytes_before_duplicate_check():
    values = fixture()
    # Repeated references keep this test small; each occurrence still counts
    # toward the declared byte budget. The next lane crosses exactly 64 MiB.
    values["full"] = ("x" * 4096,) * 16384
    with pytest.raises(ValueError, match="aggregate byte limit"):
        compare_collected_ids(**values)
