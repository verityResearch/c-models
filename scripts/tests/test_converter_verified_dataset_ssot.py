"""Converters must bind the repository verified-dataset parser directly.

The former inline fallbacks duplicated only part of the dataset contract and
could silently activate whenever imports drifted. A converter is the final
bridge into training, so losing the SSOT is an authority failure, not a reason
to select a weaker parser.
"""

from pathlib import Path

import pytest


_ROOT = Path(__file__).resolve().parents[2]
_CONVERTERS = (
    _ROOT / "strict_c_pipeline/src/generation/converter.py",
    _ROOT / "english_meaning_pipeline/src/generation/converter.py",
)


@pytest.mark.parametrize("path", _CONVERTERS, ids=("strict-c", "english"))
def test_converter_binds_verified_dataset_ssot_without_inline_fallback(path):
    source = path.read_text(encoding="utf-8")
    assert "from verified_dataset_io import (" in source
    assert "load_verified_dataset as _load_verified_samples" in source
    assert "def _load_verified_samples(" not in source
    assert source.index("_SCRIPTS_DIR") < source.index(
        "from verified_dataset_io import ("
    )


@pytest.mark.parametrize(
    "forbidden",
    (
        "_EXPECTED_SCHEMA_VERSION",
        "_stream_verified_samples",
        "falling back to in-RAM json.load",
    ),
)
def test_strict_converter_has_no_shadow_dataset_parser(forbidden):
    source = _CONVERTERS[0].read_text(encoding="utf-8")
    assert forbidden not in source
