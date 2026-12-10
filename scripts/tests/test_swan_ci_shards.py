"""The staged Swan partition must cover source tests exactly once."""

import copy
import json
from pathlib import Path
import subprocess

import pytest

from swan_ci_shards import ShardError, validate_manifest


REPO = Path(__file__).resolve().parents[2]
MANIFEST = REPO / ".github/ci/swan-staged-shards.json"


@pytest.fixture
def fixture_repo(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    payload = json.loads(MANIFEST.read_text())
    for lane in payload["lanes"].values():
        for path in lane["core_files"] + lane["family_files"]:
            target = tmp_path / path
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload))
    return tmp_path, manifest, payload


def test_repository_partition_covers_current_tests():
    lanes = validate_manifest(MANIFEST, REPO)
    assert set(lanes) == {"oracle-a", "oracle-b", "oracle-c", "model", "contracts"}


def test_fixture_partition(fixture_repo):
    repo, manifest, _ = fixture_repo
    assert len(validate_manifest(manifest, repo)) == 5


@pytest.mark.parametrize("mutation", [
    "duplicate", "omit", "stale", "wrong_role", "family_in_core",
    "unsafe_path", "missing_lane", "schema_bool", "activate", "extra_key",
    "invalid_timing_hash", "parity_omitted", "parity_moved",
    "named_family_in_core",
])
def test_rejects_manifest_drift(fixture_repo, mutation):
    repo, manifest, original = fixture_repo
    payload = copy.deepcopy(original)
    oracle = payload["lanes"]["oracle-a"]
    if mutation == "duplicate":
        oracle["core_files"].append(oracle["core_files"][0])
    elif mutation == "omit":
        oracle["core_files"].pop()
    elif mutation == "stale":
        oracle["core_files"].append("strict_c_pipeline/tests/test_stale.py")
    elif mutation == "wrong_role":
        oracle["runner"] = "swan-control"
    elif mutation == "family_in_core":
        oracle["core_files"].append(oracle["family_files"].pop())
    elif mutation == "unsafe_path":
        oracle["core_files"][0] = "strict_c_pipeline/../tests/test_bad.py"
    elif mutation == "missing_lane":
        del payload["lanes"]["model"]
    elif mutation == "schema_bool":
        payload["schema_version"] = True
    elif mutation == "activate":
        payload["status"] = "active"
    elif mutation == "extra_key":
        oracle["skip"] = True
    elif mutation == "invalid_timing_hash":
        payload["timing_evidence_sha256"] = "invalid"
    elif mutation == "parity_omitted":
        payload["parity"] = None
    elif mutation == "parity_moved":
        payload["parity"]["lane"] = "contracts"
    elif mutation == "named_family_in_core":
        path = "scripts/tests/test_family_topic_named_gen_negatives.py"
        (repo / path).touch()
        payload["lanes"]["contracts"]["core_files"].append(path)
    manifest.write_text(json.dumps(payload))
    with pytest.raises(ShardError):
        validate_manifest(manifest, repo)


@pytest.mark.parametrize("path", [
    "scripts/tests/test_new.py", "strict_c_pipeline/test_new.py",
    "gem_pipeline/tests/nested/new_test.py",
    "scripts/tests/test_family_topic_9999_gen_negatives.py",
])
def test_new_test_is_not_silently_omitted(fixture_repo, path):
    repo, manifest, _ = fixture_repo
    target = repo / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.touch()
    with pytest.raises(ShardError, match="unassigned"):
        validate_manifest(manifest, repo)


def test_missing_file_is_rejected(fixture_repo):
    repo, manifest, payload = fixture_repo
    (repo / payload["lanes"]["oracle-a"]["core_files"][0]).unlink()
    with pytest.raises(ShardError, match="unknown"):
        validate_manifest(manifest, repo)


def test_symlink_is_rejected(fixture_repo):
    repo, manifest, payload = fixture_repo
    target = repo / payload["lanes"]["oracle-a"]["core_files"][0]
    target.unlink()
    target.symlink_to(manifest)
    with pytest.raises(ShardError, match="symlink"):
        validate_manifest(manifest, repo)


def test_non_repository_fails_closed(tmp_path):
    with pytest.raises(ShardError, match="git"):
        validate_manifest(MANIFEST, tmp_path)


def test_duplicate_json_keys_fail_closed(fixture_repo):
    repo, manifest, _ = fixture_repo
    manifest.write_text('{"schema_version":1,"schema_version":1}')
    with pytest.raises(ShardError, match="duplicate"):
        validate_manifest(manifest, repo)
