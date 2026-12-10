import pytest
import teacher_factory_tool as tool


@pytest.mark.parametrize("domain", ["english", "strict_c"])
def test_registered_factory_example_remains_unverified(domain):
    family = next(iter(tool.registry(domain)))
    result = tool.generate(domain, family, 917000)
    assert result["example"]["instruction"]
    assert result["verified"] is False
    assert result["training_eligible"] is False
    assert len(result["source_sha256"]) == 64
    assert "thought" not in result["example"]
    assert tool.generate(domain, family, 917000) == result

@pytest.mark.parametrize("index", [True, -1, 916999, 927000, "917000"])
def test_index_bounds(index):
    with pytest.raises(ValueError):
        tool.generate("english", "unused", index)

@pytest.mark.parametrize("complexity", [True, 0, 4, "1"])
def test_complexity_bounds(complexity):
    with pytest.raises(ValueError):
        tool.generate("english", "unused", 917000, complexity)

def test_no_arbitrary_callable_or_command():
    with pytest.raises(ValueError, match="Unregistered"):
        tool.generate("english", "__import__('os').system('id')", 917000)
