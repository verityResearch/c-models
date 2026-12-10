"""load_existing_dataset must fail CLOSED on a corrupt non-empty corpus.

Regression for the audit finding: the old read path swallowed JSONDecodeError and continued
from [], which the next atomic write then os.replace'd over the file -- destroying a recoverable
verified corpus with only the run's handful of new samples.
"""
import json
import os
import tempfile

import pytest

from main import load_existing_dataset


def test_missing_file_is_fresh_start():
    with tempfile.TemporaryDirectory() as d:
        assert load_existing_dataset(os.path.join(d, "nope.json")) == []


def test_empty_and_whitespace_file_is_fresh_start():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ds.json")
        open(p, "w").close()
        assert load_existing_dataset(p) == []
        with open(p, "w") as f:
            f.write("   \n\t  ")
        assert load_existing_dataset(p) == []


def test_valid_json_is_loaded():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ds.json")
        data = [{"quadruplet": {"instruction": "i", "code": "c", "testbench": "t"}}]
        with open(p, "w") as f:
            json.dump(data, f)
        assert load_existing_dataset(p) == data


def test_corrupt_nonempty_file_refuses_to_continue():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "ds.json")
        with open(p, "w") as f:
            f.write('[{"quadruplet": {"instruction": "i", "code": ')   # truncated JSON
        with pytest.raises(SystemExit):
            load_existing_dataset(p)
        # the corpus file is left untouched for recovery (not overwritten/emptied)
        assert os.path.exists(p) and os.path.getsize(p) > 0


@pytest.mark.parametrize(
    "raw",
    [
        '[{"value":NaN}]',
        '[{"value":1e400}]',
        '{"schema_version":2,"schema_version":2,"samples":[]}',
    ],
)
def test_parser_ambiguous_dataset_refuses_to_continue(tmp_path, raw):
    path = tmp_path / "dataset.json"
    path.write_text(raw, encoding="utf-8")
    with pytest.raises(SystemExit):
        load_existing_dataset(str(path))
    assert path.read_text(encoding="utf-8") == raw
