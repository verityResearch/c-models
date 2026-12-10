"""Structural contract; actual source/member bytes have a separate local receipt."""

import csv
from pathlib import Path, PurePosixPath
import re
from urllib.parse import urlsplit


ROOT = Path(__file__).resolve().parents[1] / "standalone_runtime"


def _read_rows(name, columns):
    with (ROOT / name).open(newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        assert reader.fieldnames == columns
        rows = list(reader)
    for row in rows:
        assert None not in row and all(isinstance(value, str) and value for value in row.values())
        assert re.fullmatch(r"[1-9][0-9]*", row["bytes"])
        assert re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
        path = PurePosixPath(row["path"])
        assert not path.is_absolute() and ".." not in path.parts
        assert str(path) == row["path"] and "\\" not in row["path"]
    assert [row["path"] for row in rows] == sorted({row["path"] for row in rows})
    return rows


def test_tokenizers_sources_and_notices_agree():
    sources = _read_rows("tokenizers-notice-sources.tsv", ["path", "bytes", "sha256", "url"])
    notices = _read_rows("tokenizers-notice-files.tsv", ["path", "source", "member", "bytes", "sha256"])
    source_paths = {row["path"] for row in sources}
    assert len(sources) == 129 and len(notices) == 250
    assert sum(int(row["bytes"]) for row in sources) == 13395194
    assert sum(int(row["bytes"]) for row in notices) == 1255666
    for row in sources:
        url = urlsplit(row["url"])
        assert url.scheme == "https" and not url.query and not url.fragment
        assert url.netloc in {"files.pythonhosted.org", "static.crates.io", "raw.githubusercontent.com"}
        if url.netloc == "raw.githubusercontent.com":
            assert "/4a8cdb44891ed57b8ff5a023b6bec7137c48708f/" in url.path
    for row in notices:
        assert row["source"] in source_paths
        member = PurePosixPath(row["member"])
        assert not member.is_absolute() and ".." not in member.parts
        assert str(member) == row["member"] and "\\" not in row["member"]
    embedded = {row["source"] for row in notices}
    assert source_paths - embedded == {"crates/defmt-parser-1.0.0.crate"}
    supplements = {row["path"]: row for row in sources if row["path"].startswith("defmt-parser-upstream/")}
    assert len(supplements) == 2
    for path, source in supplements.items():
        notice = next(row for row in notices if row["path"] == path)
        assert notice["source"] == path
        assert (notice["bytes"], notice["sha256"]) == (source["bytes"], source["sha256"])
