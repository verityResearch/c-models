import pytest

from authority_json import strict_json_loads


def test_strict_json_rejects_nested_duplicate_keys():
    with pytest.raises(ValueError, match="duplicate JSON key.*value"):
        strict_json_loads(
            '{"outer":{"value":1,"value":2}}', label="authority input")


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_strict_json_rejects_nonfinite_numbers(value):
    with pytest.raises(ValueError, match=f"non-finite JSON number.*{value}"):
        strict_json_loads(f'{{"value":{value}}}', label="authority input")


def test_strict_json_rejects_malformed_utf8():
    with pytest.raises(ValueError, match="not valid UTF-8 JSON"):
        strict_json_loads(b'{"value":"\xff"}', label="authority input")


def test_strict_json_accepts_finite_nested_values():
    assert strict_json_loads(
        b'{"outer":{"value":1.25e2},"items":[0,-3.5]}',
        label="authority input",
    ) == {"outer": {"value": 125.0}, "items": [0, -3.5]}
