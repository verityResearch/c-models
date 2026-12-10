"""Tests for exact, non-authoritative English-judge GGUF conversion replay."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import pytest


HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import replay_english_judge_gguf_conversion as replay  # noqa: E402


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def _write_converter(
    repo: Path,
    *,
    adapter_payload: bytes = b"adapter\n",
    unexpected_residue: bool = False,
) -> str:
    repo.mkdir()
    base_script = """\
import argparse
import os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("--outfile", required=True)
p.add_argument("--outtype", required=True)
a = p.parse_args()
assert a.outtype == "q8_0"
Path(a.outfile).write_bytes(b"base\\n")
cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
cache.mkdir(parents=True, exist_ok=True)
(cache / "base.cache").write_bytes(b"cache\\n")
"""
    adapter_script = f"""\
import argparse
import os
from pathlib import Path
p = argparse.ArgumentParser()
p.add_argument("source")
p.add_argument("--base", required=True)
p.add_argument("--outfile", required=True)
p.add_argument("--outtype", required=True)
a = p.parse_args()
assert a.outtype == "bf16"
Path(a.outfile).write_bytes({adapter_payload!r})
cache = Path(os.environ["TORCHINDUCTOR_CACHE_DIR"])
cache.mkdir(parents=True, exist_ok=True)
(cache / "adapter.cache").write_bytes(b"cache\\n")
{('(Path(a.outfile).parent / "unexpected.cache").write_bytes(b"residue\\n")' if unexpected_residue else '')}
"""
    (repo / "convert_hf_to_gguf.py").write_text(base_script, encoding="utf-8")
    (repo / "convert_lora_to_gguf.py").write_text(
        adapter_script, encoding="utf-8")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "test converter")
    return _git(repo, "rev-parse", "HEAD")


def _write_implementation(repo: Path) -> tuple[str, Path, Path]:
    scripts = repo / "scripts"
    scripts.mkdir(parents=True)
    running = scripts / "replay_english_judge_gguf_conversion.py"
    running.write_bytes((SCRIPTS / running.name).read_bytes())
    validator = scripts / "validate_english_judge_qlora_training_packet.py"
    validator.write_bytes((SCRIPTS / validator.name).read_bytes())
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@example.invalid")
    _git(repo, "add", ".")
    _git(repo, "commit", "-q", "-m", "test implementation")
    return _git(repo, "rev-parse", "HEAD"), running, validator


def _publish(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    path.chmod(0o444)


def _training_packet(root: Path, *, role: str, repository: str,
                     revision: str) -> str:
    adapter = root / "adapter"
    adapter.mkdir(parents=True)
    _publish(adapter / "adapter_config.json", b"{}\n")
    _publish(adapter / "adapter_model.safetensors", b"weights\n")
    body = {
        "schema": "english-judge-qlora-training-v1",
        "mode": "full_role_qlora_training",
        "non_authoritative": True,
        "role": role,
        "base_model": {
            "repository": repository,
            "revision": revision,
            "files": [],
            "files_sha256": replay.canonical_sha256([]),
            "total_bytes": 0,
            "weight_shards": 1,
        },
        "qlora": {"trainable_parameters": 7},
        "artifacts": {
            "adapter_config_sha256": hashlib.sha256(b"{}\n").hexdigest(),
        },
        **{field: False for field in replay.TRAINING_FALSE_FIELDS},
    }
    manifest = {**body, "manifest_sha256": replay.canonical_sha256(body)}
    _publish(root / "manifest.json", replay.canonical_bytes(
        manifest, pretty=True))
    return manifest["manifest_sha256"]


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
             *, converted_adapter: bytes = b"adapter\n",
             unexpected_residue: bool = False) -> dict[str, object]:
    revision = "1" * 40
    repository = "example/base"
    role = replay.SEMANTIC_ROLE
    packet = tmp_path / "packet"
    manifest_sha = _training_packet(
        packet, role=role, repository=repository, revision=revision)
    snapshot = tmp_path / revision
    snapshot.mkdir()
    converter = tmp_path / "converter"
    converter_commit = _write_converter(
        converter,
        adapter_payload=converted_adapter,
        unexpected_residue=unexpected_residue,
    )
    implementation = tmp_path / "implementation"
    implementation_commit, running_source, validator_source = \
        _write_implementation(implementation)
    monkeypatch.setattr(replay, "RUNNING_SOURCE_PATH", running_source)
    monkeypatch.setattr(replay, "VALIDATOR_SOURCE_PATH", validator_source)
    expected_base = tmp_path / "expected-base.gguf"
    expected_adapter = tmp_path / "expected-adapter.gguf"
    _publish(expected_base, b"base\n")
    _publish(expected_adapter, b"adapter\n")
    scratch = tmp_path
    output = tmp_path / "report.json"
    calls: list[str] = []

    def validate_base(*args, **kwargs):
        calls.append("base")
        return {"files": 0, "weight_shards": 1}

    def validate_adapter(*args, **kwargs):
        calls.append("adapter")
        return {"tensor_count": 2, "tensor_elements": 7}

    monkeypatch.setattr(
        replay.validator, "validate_base_snapshot", validate_base)
    monkeypatch.setattr(replay.validator, "validate_adapter", validate_adapter)
    return {
        "packet_dir": packet,
        "expected_manifest_sha256": manifest_sha,
        "base_snapshot_dir": snapshot,
        "role": role,
        "base_repository": repository,
        "base_revision": revision,
        "converter_repo": converter,
        "converter_repository": "ggml-org/llama.cpp",
        "converter_commit": converter_commit,
        "implementation_repo": implementation,
        "expected_implementation_commit": implementation_commit,
        "python_executable": sys.executable,
        "expected_base_gguf": expected_base,
        "expected_adapter_gguf": expected_adapter,
        "runtime_lora_scale": "4.0",
        "scratch_root": scratch,
        "output": output,
        "calls": calls,
    }


def test_exact_replay_publishes_sealed_false_authority_report(
        tmp_path, monkeypatch):
    kwargs = _fixture(tmp_path, monkeypatch)
    calls = kwargs.pop("calls")

    report = replay.run_conversion_replay(**kwargs)

    output = kwargs["output"]
    observed = json.loads(output.read_text(encoding="utf-8"))
    assert report == observed
    assert stat.S_IMODE(output.stat().st_mode) == 0o444
    assert output.stat().st_nlink == 1
    assert report["conversion_reproduced"] is True
    assert report["conversion_provenance_reviewed"] is False
    assert report["implementation"]["commit"] == \
        kwargs["expected_implementation_commit"]
    assert set(report["implementation"]["sources"]) == set(
        replay.IMPLEMENTATION_SOURCES)
    assert all(report[field] is False for field in replay.REPORT_FALSE_FIELDS)
    assert report["replay"]["base"]["exact_match"] is True
    assert report["replay"]["adapter"]["exact_match"] is True
    assert report["deployment"]["runtime_lora_scale"] == "4.0"
    assert report["deployment_sha256"] == replay.canonical_sha256(
        report["deployment"])
    report_body = {
        key: value for key, value in report.items() if key != "report_sha256"
    }
    assert report["report_sha256"] == replay.canonical_sha256(report_body)
    assert calls == ["base", "adapter", "base", "adapter"]
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-*"))


def test_publish_sealed_ignores_restrictive_umask(tmp_path):
    output = tmp_path / "report.json"
    previous_umask = os.umask(0o077)
    try:
        replay._publish_sealed(output, {"value": 1})
    finally:
        os.umask(previous_umask)

    assert stat.S_IMODE(os.lstat(output).st_mode) == 0o444


def test_publish_sealed_validation_failure_unlinks_and_allows_rerun(
        tmp_path, monkeypatch):
    output = tmp_path / "report.json"
    validate = replay._validate_sealed_publication
    with monkeypatch.context() as patch:
        patch.setattr(
            replay,
            "_validate_sealed_publication",
            lambda *args: (_ for _ in ()).throw(ValueError("forced failure")),
        )
        with pytest.raises(ValueError, match="forced failure"):
            replay._publish_sealed(output, {"value": 1})

    assert not output.exists()
    replay._publish_sealed(output, {"value": 2})
    validate(output, os.lstat(output))


def test_publish_sealed_does_not_unlink_replacement_on_validation_failure(
        tmp_path, monkeypatch):
    output = tmp_path / "report.json"

    def replace_and_fail(path: Path, _created: os.stat_result) -> None:
        path.unlink()
        path.write_text("replacement", encoding="utf-8")
        raise ValueError("forced replacement")

    monkeypatch.setattr(
        replay, "_validate_sealed_publication", replace_and_fail)
    with pytest.raises(ValueError, match="forced replacement"):
        replay._publish_sealed(output, {"value": 1})

    assert output.read_text(encoding="utf-8") == "replacement"


def test_replay_fails_closed_on_generated_byte_mismatch(tmp_path, monkeypatch):
    kwargs = _fixture(
        tmp_path, monkeypatch, converted_adapter=b"different\n")
    kwargs.pop("calls")

    with pytest.raises(ValueError, match="adapter GGUF replay mismatch"):
        replay.run_conversion_replay(**kwargs)

    assert not kwargs["output"].exists()
    assert not list(kwargs["scratch_root"].glob(
        "english-judge-gguf-replay-*"))


def test_primary_failure_is_not_masked_by_cleanup_residue(tmp_path, monkeypatch):
    kwargs = _fixture(
        tmp_path,
        monkeypatch,
        converted_adapter=b"different\n",
        unexpected_residue=True,
    )
    kwargs.pop("calls")

    with pytest.raises(ValueError, match="adapter GGUF replay mismatch") as error:
        replay.run_conversion_replay(**kwargs)

    assert any("scratch cleanup also failed" in note
               for note in error.value.__notes__)
    assert not kwargs["output"].exists()


def test_replay_rejects_noncanonical_scale_and_output_overwrite(
        tmp_path, monkeypatch):
    kwargs = _fixture(tmp_path, monkeypatch)
    kwargs.pop("calls")
    kwargs["runtime_lora_scale"] = "4.00"
    with pytest.raises(ValueError, match="canonical decimal"):
        replay.run_conversion_replay(**kwargs)

    kwargs["runtime_lora_scale"] = "4.0"
    kwargs["output"].write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        replay.run_conversion_replay(**kwargs)
    assert kwargs["output"].read_text(encoding="utf-8") == "keep"


def test_replay_rejects_dirty_converter(tmp_path, monkeypatch):
    kwargs = _fixture(tmp_path, monkeypatch)
    kwargs.pop("calls")
    (kwargs["converter_repo"] / "untracked.txt").write_text(
        "dirty", encoding="utf-8")

    with pytest.raises(ValueError, match="converter worktree must be clean"):
        replay.run_conversion_replay(**kwargs)

    assert not kwargs["output"].exists()


def test_replay_rejects_dirty_or_unrelated_implementation(
        tmp_path, monkeypatch):
    kwargs = _fixture(tmp_path, monkeypatch)
    kwargs.pop("calls")
    (kwargs["implementation_repo"] / "dirty.txt").write_text(
        "dirty", encoding="utf-8")
    with pytest.raises(ValueError, match="implementation worktree must be clean"):
        replay.run_conversion_replay(**kwargs)

    (kwargs["implementation_repo"] / "dirty.txt").unlink()
    monkeypatch.setattr(
        replay, "RUNNING_SOURCE_PATH", kwargs["converter_repo"]
        / "convert_hf_to_gguf.py")
    with pytest.raises(ValueError, match="running replay source"):
        replay.run_conversion_replay(**kwargs)


def test_replay_rejects_actual_scratch_input_overlap(tmp_path, monkeypatch):
    kwargs = _fixture(tmp_path, monkeypatch)
    kwargs.pop("calls")
    kwargs["scratch_root"] = kwargs["packet_dir"]

    with pytest.raises(ValueError, match="scratch root overlaps an input root"):
        replay.run_conversion_replay(**kwargs)

    assert not kwargs["output"].exists()
    assert not list(kwargs["packet_dir"].glob(
        "english-judge-gguf-replay-*"))
