import os
import sys
from pathlib import Path

import pytest


HERE = Path(__file__).resolve().parent
GEM = HERE.parent
sys.path.insert(0, str(GEM))

from checkpoint_metadata import CheckpointMetadataError
from continuation_inputs import (
    private_build_path,
    publish_private_regular_file,
    reject_path_aliases,
    snapshot_converted_jsonl,
)


def _copy_converter(source: str, output: str, **_kwargs) -> None:
    Path(output).write_bytes(Path(source).read_bytes())


def test_conversion_uses_held_source_and_rejects_live_source_swap(tmp_path):
    source = tmp_path / "source.json"
    replacement = tmp_path / "replacement.json"
    output = tmp_path / "output.jsonl"
    source.write_bytes(b'[{"value":"original"}]\n')
    replacement.write_bytes(b'[{"value":"swapped"}]\n')
    consumed = {}

    def swapping_converter(private_source, private_output, **_kwargs):
        consumed["bytes"] = Path(private_source).read_bytes()
        Path(private_output).write_bytes(consumed["bytes"])
        os.replace(replacement, source)

    with pytest.raises(CheckpointMetadataError, match="changed"):
        with snapshot_converted_jsonl(
            source,
            output,
            swapping_converter,
            source_label="verified source",
            output_label="training JSONL",
        ):
            pass

    assert consumed["bytes"] == b'[{"value":"original"}]\n'


def test_published_jsonl_is_held_and_live_replacement_is_rejected(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "output.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    source.write_bytes(b"original\n")
    replacement.write_bytes(b"swapped\n")

    with pytest.raises(CheckpointMetadataError, match="changed"):
        with snapshot_converted_jsonl(
            source,
            output,
            _copy_converter,
            source_label="verified source",
            output_label="training JSONL",
        ) as snapshots:
            with snapshots.converted.open_text() as handle:
                assert handle.read() == "original\n"
            os.replace(replacement, output)


def test_same_byte_inode_replacement_is_still_rejected(tmp_path):
    source = tmp_path / "source.json"
    output = tmp_path / "output.jsonl"
    replacement = tmp_path / "replacement.jsonl"
    source.write_bytes(b"same bytes\n")
    replacement.write_bytes(b"same bytes\n")

    with pytest.raises(CheckpointMetadataError, match="changed"):
        with snapshot_converted_jsonl(
            source,
            output,
            _copy_converter,
            source_label="verified source",
            output_label="training JSONL",
        ):
            os.replace(replacement, output)


def test_private_publication_binds_the_exact_generated_bytes(tmp_path):
    destination = tmp_path / "combined.jsonl"
    with private_build_path(destination) as private:
        Path(private).write_bytes(b"c-row\nenglish-row\n")
        with publish_private_regular_file(
            private, destination, label="combined JSONL"
        ) as snapshot:
            assert snapshot.sha256
            with snapshot.open_binary() as handle:
                assert handle.read() == b"c-row\nenglish-row\n"
    assert destination.read_bytes() == b"c-row\nenglish-row\n"


def test_concurrent_private_builds_use_disjoint_directories(tmp_path):
    destination = tmp_path / "combined.jsonl"
    with private_build_path(destination) as first:
        with private_build_path(destination) as second:
            assert Path(first).parent != Path(second).parent
            assert Path(first).parent.parent == tmp_path
            assert Path(second).parent.parent == tmp_path


def test_source_and_output_alias_is_rejected_before_conversion(tmp_path):
    source = tmp_path / "source.json"
    source.write_text("[]", encoding="utf-8")
    called = False

    def converter(*_args, **_kwargs):
        nonlocal called
        called = True

    with pytest.raises(CheckpointMetadataError, match="must name distinct"):
        with snapshot_converted_jsonl(
            source,
            source,
            converter,
            source_label="verified source",
            output_label="training JSONL",
        ):
            pass
    assert called is False


def test_duplicate_hardlink_roles_are_rejected(tmp_path):
    first = tmp_path / "first.jsonl"
    alias = tmp_path / "alias.jsonl"
    first.write_text("{}\n", encoding="utf-8")
    os.link(first, alias)

    with pytest.raises(CheckpointMetadataError, match="aliases"):
        reject_path_aliases((
            ("first preference input", first),
            ("second preference input", alias),
        ))


def test_symlink_destination_is_not_replaced(tmp_path):
    source = tmp_path / "source.json"
    target = tmp_path / "target.jsonl"
    destination = tmp_path / "output.jsonl"
    source.write_text("[]", encoding="utf-8")
    target.write_text("keep", encoding="utf-8")
    destination.symlink_to(target)

    with pytest.raises(CheckpointMetadataError, match="non-symlink"):
        with snapshot_converted_jsonl(
            source,
            destination,
            _copy_converter,
            source_label="verified source",
            output_label="training JSONL",
        ):
            pass
    assert target.read_text(encoding="utf-8") == "keep"
