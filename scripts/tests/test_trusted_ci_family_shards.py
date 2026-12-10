import json
from pathlib import Path

import pytest

from trusted_ci_family_shards import (
    FamilyShardError,
    validate_family_shards,
)


REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / ".github" / "ci" / "trusted-scripts-family-shards.json"
FAMILY_DIR = REPO / "scripts" / "tests"
FAMILY_PATTERN = "test_family_topic_*_gen_negatives.py"


def _write_fixture(
    tmp_path: Path,
    *,
    discovered: tuple[str, ...],
    shards: dict[str, tuple[str, ...]],
) -> tuple[Path, Path]:
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    for name in discovered:
        (tests_dir / name).write_text("# fixture\n", encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "timing_source_commit": "0" * 40,
                "timing_evidence_sha256": "1" * 64,
                "shards": {
                    name: {
                        "runner": "maple-family",
                        "predicted_wall_seconds": 1.0,
                        "files": [f"tests/{file_name}" for file_name in files],
                    }
                    for name, files in shards.items()
                },
            }
        ),
        encoding="utf-8",
    )
    return manifest, tests_dir


def test_production_manifest_is_the_exact_measured_partition():
    shards = validate_family_shards(MANIFEST, FAMILY_DIR)
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))

    assert payload["schema_version"] == 1
    assert payload["timing_source_commit"] == (
        "414d085f9e4032d2458633ef22b5da0691e3c3cf"
    )
    assert payload["timing_evidence_sha256"] == (
        "8702d09eda8c463eeac10074e27686e5d4b3babb9a27bcba297cddb0619f4cce"
    )
    assert tuple(shards) == ("a", "b", "c", "d", "e", "f")
    assert [len(shards[name]) for name in shards] == [18, 17, 17, 17, 17, 17]
    assert payload["shards"]["a"]["runner"] == "maple-family"
    assert payload["shards"]["b"]["runner"] == "maple-family"
    assert payload["shards"]["a"]["predicted_wall_seconds"] == 2317.9
    assert payload["shards"]["b"]["predicted_wall_seconds"] == 2317.63

    discovered = {
        f"tests/{path.name}" for path in FAMILY_DIR.glob(FAMILY_PATTERN)
    }
    assigned = set().union(*map(set, shards.values()))
    assert assigned == discovered
    for left, left_files in shards.items():
        for right, right_files in shards.items():
            if left < right:
                assert set(left_files).isdisjoint(right_files)


def test_manifest_rejects_cross_shard_duplicates(tmp_path: Path):
    manifest, tests_dir = _write_fixture(
        tmp_path,
        discovered=(
            "test_family_topic_01_gen_negatives.py",
            "test_family_topic_02_gen_negatives.py",
            "test_family_topic_03_gen_negatives.py",
            "test_family_topic_04_gen_negatives.py",
            "test_family_topic_05_gen_negatives.py",
            "test_family_topic_06_gen_negatives.py",
        ),
        shards={
            "a": ("test_family_topic_01_gen_negatives.py",),
            "b": ("test_family_topic_01_gen_negatives.py",),
            "c": ("test_family_topic_02_gen_negatives.py",),
            "d": ("test_family_topic_03_gen_negatives.py",),
            "e": ("test_family_topic_04_gen_negatives.py",),
            "f": ("test_family_topic_05_gen_negatives.py",),
        },
    )

    with pytest.raises(FamilyShardError, match="assigned more than once"):
        validate_family_shards(manifest, tests_dir)


def test_manifest_rejects_unassigned_discovered_file(tmp_path: Path):
    manifest, tests_dir = _write_fixture(
        tmp_path,
        discovered=(
            "test_family_topic_01_gen_negatives.py",
            "test_family_topic_02_gen_negatives.py",
            "test_family_topic_03_gen_negatives.py",
            "test_family_topic_04_gen_negatives.py",
            "test_family_topic_05_gen_negatives.py",
            "test_family_topic_06_gen_negatives.py",
            "test_family_topic_07_gen_negatives.py",
        ),
        shards={
            "a": ("test_family_topic_01_gen_negatives.py",),
            "b": ("test_family_topic_02_gen_negatives.py",),
            "c": ("test_family_topic_03_gen_negatives.py",),
            "d": ("test_family_topic_04_gen_negatives.py",),
            "e": ("test_family_topic_05_gen_negatives.py",),
            "f": ("test_family_topic_06_gen_negatives.py",),
        },
    )

    with pytest.raises(FamilyShardError, match="unassigned family files"):
        validate_family_shards(manifest, tests_dir)


def test_manifest_rejects_stale_path(tmp_path: Path):
    manifest, tests_dir = _write_fixture(
        tmp_path,
        discovered=(
            "test_family_topic_01_gen_negatives.py",
            "test_family_topic_02_gen_negatives.py",
            "test_family_topic_03_gen_negatives.py",
            "test_family_topic_04_gen_negatives.py",
            "test_family_topic_05_gen_negatives.py",
            "test_family_topic_06_gen_negatives.py",
        ),
        shards={
            "a": ("test_family_topic_01_gen_negatives.py",),
            "b": ("test_family_topic_02_gen_negatives.py",),
            "c": ("test_family_topic_03_gen_negatives.py",),
            "d": ("test_family_topic_04_gen_negatives.py",),
            "e": ("test_family_topic_05_gen_negatives.py",),
            "f": ("test_family_topic_99_gen_negatives.py",),
        },
    )

    with pytest.raises(FamilyShardError, match="unknown family files"):
        validate_family_shards(manifest, tests_dir)
