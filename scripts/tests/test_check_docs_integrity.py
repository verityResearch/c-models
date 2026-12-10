"""Regression tests for repository documentation integrity checks."""

from pathlib import Path

from scripts import check_docs_integrity


def _state(tmp_path: Path, content: str) -> Path:
    path = tmp_path / check_docs_integrity.RESUME_STATE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def test_resume_state_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    _state(tmp_path, '{"active_work":{"status":true,"status":false}}')
    errors: list[str] = []

    check_docs_integrity.check_resume_state(tmp_path, errors)

    assert len(errors) == 1
    assert "duplicate JSON key: 'status'" in errors[0]


def test_resume_state_accepts_one_object(tmp_path: Path) -> None:
    _state(tmp_path, '{"schema_version":2,"active_work":{}}')
    errors: list[str] = []

    check_docs_integrity.check_resume_state(tmp_path, errors)

    assert errors == []


def test_resume_state_rejects_nonobject_and_nonfinite(tmp_path: Path) -> None:
    errors: list[str] = []
    _state(tmp_path, "[]")
    check_docs_integrity.check_resume_state(tmp_path, errors)
    assert "top-level value is not an object" in errors.pop()

    _state(tmp_path, '{"value":NaN}')
    check_docs_integrity.check_resume_state(tmp_path, errors)
    assert "non-finite JSON value: NaN" in errors.pop()
