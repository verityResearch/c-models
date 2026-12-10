"""F-R3-1: size-gated ijson streaming path for the verified-dataset loader.

Whole-array json.load holds the entire file string PLUS the full parse tree, which OOMs at
~10M rows. Above a size threshold, load_verified_dataset streams items via ijson (constant-ish
memory); below it, the in-RAM json.load fast path is byte-identical to before.

These tests pin: (1) a v2 wrapper and a bare array both load IDENTICALLY via the streaming
path; (2) a sub-threshold file never takes the streaming path; (3) an over-threshold file with
ijson absent warns loudly and falls back to json.load (never hard-fails); (4) the schema
LOUD-REJECT contract holds on the streaming path too.

The loader under test is the SSOT scripts/verified_dataset_io.load_verified_dataset -- exactly
the function the strict-C converter binds as _load_verified_samples.
"""
import json
import os
import sys

import pytest

_STRICT_C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # strict_c_pipeline/
sys.path.insert(0, _STRICT_C)
_SCRIPTS = os.path.join(os.path.dirname(_STRICT_C), "scripts")           # repo-root scripts/
sys.path.insert(0, _SCRIPTS)

import verified_dataset_io as vdio  # noqa: E402


SAMPLES = [
    {"quadruplet": {"code": "int f(void){return 0;}"}, "difficulty": {"scalar": 0.42}},
    {"quadruplet": {"code": "int g(void){return 1;}"}, "n": 7},
]


def _write(path, obj):
    with open(path, "w") as f:
        json.dump(obj, f)


def test_converter_binds_shared_reader_and_iterator():
    from src.generation import converter

    assert converter._load_verified_samples is vdio.load_verified_dataset
    assert converter._iter_verified_samples is vdio.iter_verified_dataset


def test_streaming_wrapper_equals_in_ram(tmp_path, monkeypatch):
    pytest.importorskip("ijson")
    p = str(tmp_path / "wrapper.json")
    _write(p, {"schema_version": 2, "samples": SAMPLES})
    in_ram = vdio.load_verified_dataset(p)                       # huge default threshold -> in-RAM
    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)       # force the streaming path
    streamed = vdio.load_verified_dataset(p)
    assert streamed == in_ram == SAMPLES
    # floats stay float (ijson use_float=True), so downstream json.dumps never chokes on Decimal
    assert isinstance(streamed[0]["difficulty"]["scalar"], float)
    assert isinstance(streamed[1]["n"], int)


def test_streaming_bare_array_equals_in_ram(tmp_path, monkeypatch):
    pytest.importorskip("ijson")
    p = str(tmp_path / "bare.json")
    _write(p, SAMPLES)
    in_ram = vdio.load_verified_dataset(p)
    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)
    streamed = vdio.load_verified_dataset(p)
    assert streamed == in_ram == SAMPLES


def test_iter_verified_dataset_streams_without_materializing(tmp_path, monkeypatch):
    p = str(tmp_path / "bare.json")
    _write(p, SAMPLES)

    class FakeIjson:
        @staticmethod
        def parse(_handle, use_float=True):
            assert use_float is True
            yield "", "start_array", None
            yield "", "end_array", None

        @staticmethod
        def items(_handle, prefix, map_type=None, use_float=True):
            assert prefix == "item"
            assert callable(map_type)
            assert use_float is True
            yield SAMPLES[0]
            raise AssertionError("iterator consumed more than caller requested")

    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)
    monkeypatch.setattr(vdio, "ijson", FakeIjson)

    iterator = vdio.iter_verified_dataset(p)
    assert next(iterator) == SAMPLES[0]


def test_sub_threshold_file_never_streams(tmp_path, monkeypatch):
    p = str(tmp_path / "small.json")
    _write(p, SAMPLES)
    calls = {"n": 0}

    def _boom(*a, **k):
        calls["n"] += 1
        raise AssertionError("streaming path taken for a sub-threshold file")

    monkeypatch.setattr(vdio, "_stream_verified_dataset", _boom)
    # default threshold is 256 MiB; a tiny file must use the byte-identical in-RAM path
    assert vdio.load_verified_dataset(p) == SAMPLES
    assert calls["n"] == 0


def test_over_threshold_without_ijson_warns_and_falls_back(tmp_path, monkeypatch, capsys):
    p = str(tmp_path / "wrapper.json")
    _write(p, {"schema_version": 2, "samples": SAMPLES})
    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)       # force over-threshold
    monkeypatch.setattr(vdio, "ijson", None)                    # simulate ijson not installed
    result = vdio.load_verified_dataset(p)                       # must fall back, not hard-fail
    assert result == SAMPLES
    err = capsys.readouterr().err
    assert "ijson" in err and "WARNING" in err


def test_streaming_wrapper_newer_schema_still_loud_rejects(tmp_path, monkeypatch):
    pytest.importorskip("ijson")
    p = str(tmp_path / "v99.json")
    _write(p, {"schema_version": vdio.EXPECTED_SCHEMA_VERSION + 97, "samples": SAMPLES})
    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)
    with pytest.raises(ValueError, match="NEWER"):
        vdio.load_verified_dataset(p)


def test_convert_to_jsonl_via_streaming_preserves_float(tmp_path, monkeypatch):
    """End-to-end: the strict-C converter reads through the streamed loader and its json.dumps
    must not choke on a streamed float difficulty sidecar (the Decimal-serialization hazard)."""
    pytest.importorskip("ijson")
    from src.generation import converter

    sample = {
        "quadruplet": {
            "instruction": "Implement clamp per spec.",
            "reasoning": "Per ISO C11 and CWE-190, clamp x into [lo, hi] without overflow.",
            "code": "int f(void){return 0;}",
        },
        "verification": {"success": True},
        "difficulty": {"scalar": 0.42},
    }
    ip, op = str(tmp_path / "in.json"), str(tmp_path / "out.jsonl")
    _write(ip, {"schema_version": 2, "samples": [sample]})
    monkeypatch.setattr(vdio, "STREAM_THRESHOLD_BYTES", 0)       # force the converter's read to stream
    converter.convert_to_jsonl(ip, op)
    rows = [json.loads(line) for line in open(op)]
    assert len(rows) == 1
    assert rows[0]["difficulty"] == 0.42
