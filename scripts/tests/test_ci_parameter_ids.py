"""Keep adversarial payloads intact without enormous pytest parameter IDs."""
import hashlib
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


HOOK = Path(__file__).resolve().parents[1] / "conftest.py"
SPEC = importlib.util.spec_from_file_location("cmodels_parameter_ids_fixture", HOOK)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("value", ["x" * 257, b"x" * 257, "\ud800" * 257, "🙂" * 257],
                         ids=["text", "bytes", "surrogates", "unicode"])
def test_large_values_have_deterministic_bounded_content_ids(value):
    original = value
    result = MODULE.pytest_make_parametrize_id(value, "raw")
    raw = value.encode("utf-8", errors="surrogatepass") if isinstance(value, str) else value
    expected = f"raw-{type(value).__name__}-len{len(value)}-sha256-{hashlib.sha256(raw).hexdigest()}"
    assert result == expected
    assert len(result) < 128
    assert MODULE.pytest_make_parametrize_id(value, "raw") == result
    assert value is original


@pytest.mark.parametrize("value", ["x" * 256, b"x" * 256, "", 1, None, ["x" * 10000]],
                         ids=["text-limit", "bytes-limit", "empty", "number", "none", "list"])
def test_short_values_and_non_scalars_keep_pytest_defaults(value):
    assert MODULE.pytest_make_parametrize_id(value, "raw") is None


def test_types_and_different_large_contents_keep_distinct_ids():
    assert len({
        MODULE.pytest_make_parametrize_id(value, "raw")
        for value in ("x" * 10000, b"x" * 10000, "y" * 10000)
    }) == 3


def test_real_pytest_preserves_cases_values_explicit_ids_and_durations(tmp_path):
    test = tmp_path / "test_example.py"
    test.write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('raw', ['x'*524288, b'x'*524288, 'short', 'x'*524288])\n"
        "def test_raw(raw):\n"
        "    assert raw == 'short' or (len(raw) == 524288 and raw[:1] in ('x', b'x'))\n"
        "@pytest.mark.parametrize('raw', [pytest.param('x'*524288, id='explicit-oversize')])\n"
        "def test_explicit(raw):\n"
        "    assert len(raw) == 524288\n"
    )
    command = [sys.executable, "-m", "pytest", "-q", "-W", "error"]
    before = subprocess.run(command + ["--collect-only"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=20)
    assert before.returncode == 0
    before_nodes = [line for line in before.stdout.splitlines() if "::" in line]
    assert len(before_nodes) == 5
    assert max(map(len, before_nodes)) > 524288
    shutil.copyfile(HOOK, tmp_path / "conftest.py")
    after = subprocess.run(
        command + ["--durations=0", "--durations-min=0", "--junitxml=result.xml"],
        cwd=tmp_path, capture_output=True, text=True, timeout=20,
    )
    assert after.returncode == 0
    cases = ET.parse(tmp_path / "result.xml").findall(".//testcase")
    assert len(cases) == 5
    names = [case.attrib["name"] for case in cases]
    assert len(set(names)) == 5
    assert "test_explicit[explicit-oversize]" in names
    assert "test_raw[short]" in names
    assert max(map(len, after.stdout.splitlines())) < 512
    assert "5 passed" in after.stdout
    assert "setup" in after.stdout and "call" in after.stdout and "teardown" in after.stdout
