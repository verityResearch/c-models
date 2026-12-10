import argparse
import json
import sys
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import admit_output_candidates as admit  # noqa: E402


def _candidate() -> dict:
    return {
        "instruction": "Return zero.",
        "reasoning": "The function returns zero directly.",
        "code": "int f(void) { return 0; }",
        "testbench": (
            "#include <assert.h>\nint f(void);\n"
            "int main(void) { assert(f() == 0); return 0; }\n"
        ),
        "topic": "fresh admission contract",
    }


def _args(
    source: Path,
    *,
    fresh: bool = True,
    resume: bool = False,
    target: int = 0,
    require_target: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        source=[str(source)],
        exclude=[],
        audit_log=None,
        seed=None,
        fresh=fresh,
        resume=resume,
        out="unused-by-locked-entrypoint",
        target=target,
        require_target=require_target,
        max_new=100,
        container_image=admit.DEFAULT_CONTAINER_IMAGE,
        exec_memory="256m",
        host=False,
        skip_reject_log=[],
        save_every=10,
    )


def _stub_runtime(monkeypatch, *, admitted: bool) -> None:
    monkeypatch.setattr(admit, "VerificationEngine", lambda **_kwargs: object())
    monkeypatch.setattr(admit, "record_admit_outcome", lambda **_kwargs: None)
    monkeypatch.setattr(admit, "emit_summary_to", lambda _stream: None)
    monkeypatch.setattr(admit, "stamp_sample_with_difficulty", lambda _sample: None)
    monkeypatch.setattr(
        admit,
        "admit_c_quad",
        lambda *_args, **_kwargs: {
            "admitted": admitted,
            "verification": {
                "success": admitted,
                "failure_kind": None if admitted else "compilation",
                "errors": [],
            },
        },
    )


@pytest.mark.parametrize("mode", ["neither", "both"])
def test_cli_requires_exactly_one_start_mode(monkeypatch, tmp_path, mode):
    argv = [
        "admit_output_candidates.py",
        "--out",
        str(tmp_path / "out.json"),
        "--source",
        str(tmp_path / "candidate.jsonl"),
    ]
    if mode == "both":
        argv.extend(["--seed", str(tmp_path / "seed.json"), "--fresh"])
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc_info:
        admit.main()

    assert exc_info.value.code == 2


def test_cli_require_target_requires_positive_target(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_output_candidates.py",
            "--fresh",
            "--out",
            str(tmp_path / "out.json"),
            "--source",
            str(tmp_path / "candidate.jsonl"),
            "--require-target",
        ],
    )

    with pytest.raises(SystemExit) as exc_info:
        admit.main()

    assert exc_info.value.code == 2


def test_fresh_starts_empty_without_loading_any_dataset(monkeypatch, tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text(json.dumps(_candidate()) + "\n", encoding="utf-8")
    out = tmp_path / "fresh.json"
    _stub_runtime(monkeypatch, admitted=True)

    def unexpected_load(_path):
        raise AssertionError("--fresh must not load seed or output datasets")

    monkeypatch.setattr(admit, "load_dataset", unexpected_load)

    rc = admit._main_locked(_args(source), None, out, sources=[source])

    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == admit.EXPECTED_SCHEMA_VERSION
    assert len(payload["samples"]) == 1


@pytest.mark.parametrize("entry_kind", ["file", "directory", "symlink", "dangling"])
def test_fresh_refuses_every_existing_output_entry(
    monkeypatch, tmp_path, entry_kind
):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    out = tmp_path / "fresh.json"
    if entry_kind == "file":
        out.write_text("existing", encoding="utf-8")
    elif entry_kind == "directory":
        out.mkdir()
    elif entry_kind == "symlink":
        target = tmp_path / "existing-target.json"
        target.write_text("existing", encoding="utf-8")
        out.symlink_to(target)
    else:
        out.symlink_to(tmp_path / "missing-target.json")
    monkeypatch.setattr(
        admit,
        "VerificationEngine",
        lambda **_kwargs: pytest.fail("verifier must not start"),
    )

    with pytest.raises(ValueError, match="--fresh requires a new --out path"):
        admit._main_locked(_args(source), None, out, sources=[source])


def test_fresh_refuses_output_alias_of_candidate_source(tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="--out aliases candidate source"):
        admit._main_locked(_args(source), None, source, sources=[source])


def test_seed_mode_requires_existing_seed(tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    missing_seed = tmp_path / "missing-seed.json"

    with pytest.raises(ValueError, match="--seed must name an existing"):
        admit._main_locked(
            _args(source, fresh=False),
            missing_seed,
            tmp_path / "worker.json",
            sources=[source],
        )


def test_seed_mode_refuses_existing_output_and_requires_explicit_resume(tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    admit.write_dataset_atomic(seed, [])
    admit.write_dataset_atomic(out, [])

    with pytest.raises(ValueError, match="--seed requires a new --out path"):
        admit._main_locked(
            _args(source, fresh=False),
            seed,
            out,
            sources=[source],
        )


@pytest.mark.parametrize("entry_kind", ["missing", "directory", "symlink"])
def test_resume_requires_existing_real_output(tmp_path, entry_kind):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    out = tmp_path / "worker.json"
    if entry_kind == "directory":
        out.mkdir()
    elif entry_kind == "symlink":
        target = tmp_path / "target.json"
        admit.write_dataset_atomic(target, [])
        out.symlink_to(target)

    with pytest.raises(ValueError, match="--resume requires"):
        admit._main_locked(
            _args(source, fresh=False, resume=True),
            None,
            out,
            sources=[source],
        )


def test_require_target_returns_nonzero_and_failure_status_when_exhausted(
    monkeypatch, tmp_path, capsys
):
    source = tmp_path / "candidate.jsonl"
    source.write_text(json.dumps(_candidate()) + "\n", encoding="utf-8")
    out = tmp_path / "fresh.json"
    _stub_runtime(monkeypatch, admitted=False)

    rc = admit._main_locked(
        _args(source, target=1, require_target=True),
        None,
        out,
        sources=[source],
    )

    captured = capsys.readouterr()
    assert rc != 0
    assert '"status": "target_not_reached"' in captured.out
    assert '"target_reached": false' in captured.out
    assert "ERROR: required target 1 not reached" in captured.err
    assert json.loads(out.read_text(encoding="utf-8"))["samples"] == []


def test_require_target_returns_zero_only_after_target_reached(
    monkeypatch, tmp_path, capsys
):
    source = tmp_path / "candidate.jsonl"
    source.write_text(json.dumps(_candidate()) + "\n", encoding="utf-8")
    out = tmp_path / "fresh.json"
    _stub_runtime(monkeypatch, admitted=True)

    rc = admit._main_locked(
        _args(source, target=1, require_target=True),
        None,
        out,
        sources=[source],
    )

    captured = capsys.readouterr()
    assert rc == 0
    assert '"status": "target_reached"' in captured.out
    assert '"target_reached": true' in captured.out
    assert len(json.loads(out.read_text(encoding="utf-8"))["samples"]) == 1


def test_partial_required_target_can_resume_explicitly(monkeypatch, tmp_path):
    first = _candidate()
    second = {**first, "instruction": "Return one.", "code": "int g(void){return 1;}"}
    first_source = tmp_path / "first.jsonl"
    second_source = tmp_path / "second.jsonl"
    first_source.write_text(json.dumps(first) + "\n", encoding="utf-8")
    second_source.write_text(json.dumps(second) + "\n", encoding="utf-8")
    out = tmp_path / "worker.json"
    _stub_runtime(monkeypatch, admitted=True)

    first_rc = admit._main_locked(
        _args(first_source, target=2, require_target=True),
        None,
        out,
        sources=[first_source],
    )
    second_rc = admit._main_locked(
        _args(
            second_source,
            fresh=False,
            resume=True,
            target=2,
            require_target=True,
        ),
        None,
        out,
        sources=[second_source],
    )

    assert first_rc == 2
    assert second_rc == 0
    assert len(json.loads(out.read_text(encoding="utf-8"))["samples"]) == 2


@pytest.mark.parametrize(
    "sample,match",
    [
        (
            {
                "quadruplet": _candidate(),
                "verified": False,
                "verification": {"success": True},
            },
            "verified=true",
        ),
        (
            {
                "quadruplet": _candidate(),
                "verified": True,
                "verification": {"success": False},
            },
            "verification.success=true",
        ),
        (
            {
                "quadruplet": _candidate(),
                "verified": True,
                "verification": {
                    "success": True,
                    "failure_kind": "compilation",
                },
            },
            "failure_kind",
        ),
        (
            {
                "quadruplet": _candidate(),
                "verified": True,
                "verification": {"success": True, "errors": ["stale"]},
            },
            "must have no errors",
        ),
        (
            {
                "quadruplet": _candidate(),
                "verified": True,
                "verification": {"success": True},
            },
            "must have no errors",
        ),
    ],
)
def test_resume_rejects_forged_or_contradictory_prefix_byte_preservingly(
    monkeypatch, tmp_path, sample, match
):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    out = tmp_path / "worker.json"
    admit.write_dataset_atomic(out, [sample])
    before = out.read_bytes()
    monkeypatch.setattr(
        admit,
        "VerificationEngine",
        lambda **_kwargs: pytest.fail("verifier must not start"),
    )

    with pytest.raises(ValueError, match=match):
        admit._main_locked(
            _args(source, fresh=False, resume=True),
            None,
            out,
            sources=[source],
        )

    assert out.read_bytes() == before


def test_resume_rejects_duplicate_verified_prefix_byte_preservingly(
    monkeypatch, tmp_path
):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")
    out = tmp_path / "worker.json"
    sample = {
        "quadruplet": _candidate(),
        "verified": True,
        "verification": {
            "success": True,
            "failure_kind": None,
            "errors": [],
        },
    }
    admit.write_dataset_atomic(out, [sample, sample])
    before = out.read_bytes()
    monkeypatch.setattr(
        admit,
        "VerificationEngine",
        lambda **_kwargs: pytest.fail("verifier must not start"),
    )

    with pytest.raises(ValueError, match="duplicates an earlier"):
        admit._main_locked(
            _args(source, fresh=False, resume=True),
            None,
            out,
            sources=[source],
        )

    assert out.read_bytes() == before


def test_locked_entrypoint_rejects_nonpositive_required_target(tmp_path):
    source = tmp_path / "candidate.jsonl"
    source.write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="requires --target greater than zero"):
        admit._main_locked(
            _args(source, target=0, require_target=True),
            None,
            tmp_path / "fresh.json",
            sources=[source],
        )
