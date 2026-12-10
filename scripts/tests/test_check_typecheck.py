"""Tests for the repository-owned Pyright launcher."""

from __future__ import annotations

import check_typecheck


def test_build_command_binds_invoking_python(monkeypatch):
    monkeypatch.setattr(
        check_typecheck.sys, "executable", "/opt/c-models/.venv/bin/python")

    command = check_typecheck.build_command(output_json=False)

    assert command == [
        "npx",
        "--yes",
        "pyright@1.1.411",
        "--pythonpath",
        "/opt/c-models/.venv/bin/python",
        "-p",
        "pyrightconfig.json",
    ]


def test_build_command_preserves_json_output_mode(monkeypatch):
    monkeypatch.setattr(
        check_typecheck.sys, "executable", "/opt/c-models/.venv/bin/python")

    command = check_typecheck.build_command(output_json=True)

    assert command[-1] == "--outputjson"
