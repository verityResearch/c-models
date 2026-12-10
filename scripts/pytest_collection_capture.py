"""Pytest observations for trusted diagnostics, not source/runtime attestation.

Use a new instance in a fresh pytest process. This plugin neither selects tests
nor changes outcomes, and performs no filesystem writes. Callers must preserve
source identity, environment and the returned observations separately.
"""

from collections.abc import Generator
import json
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import pytest

from bounded_diagnostic_process import run_bounded_diagnostic


def _source_observation(rootdir: str) -> dict[str, object]:
    """Read Git identity at the actual pytest root; never source attestation."""
    env = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "GIT_CONFIG_NOSYSTEM": "1",
           "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_OPTIONAL_LOCKS": "0", "GIT_TERMINAL_PROMPT": "0"}
    try:
        def query(arguments: list[str]) -> str:
            result = run_bounded_diagnostic(["/usr/bin/git", "-C", rootdir, *arguments], timeout=5, env=env)
            if result.returncode != 0:
                raise RuntimeError("Git identity unavailable")
            return result.stdout
        head = query(["rev-parse", "--verify", "HEAD"]).strip()
        if re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", head) is None:
            raise RuntimeError("Git identity malformed")
        toplevel = query(["rev-parse", "--show-toplevel"]).removesuffix("\n")
        if not toplevel or "\n" in toplevel or not Path(toplevel).is_absolute():
            raise RuntimeError("Git root malformed")
        clean = query(["status", "--porcelain=v1", "--untracked-files=normal"]) == ""
        return {"status": "observed", "head": head, "git_toplevel": str(Path(toplevel).resolve(strict=True)),
                "worktree_clean": clean}
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return {"status": "unavailable", "head": None, "git_toplevel": None, "worktree_clean": None}


class CollectionCapture:
    """Record actual collection, deselection and test-phase hook reports."""

    def __init__(self, *, emit_trailer: bool = False, lane: str = "full") -> None:
        if type(emit_trailer) is not bool or type(lane) is not str or re.fullmatch(r"[a-z][a-z0-9_-]{0,63}", lane) is None:
            raise ValueError("exact diagnostic trailer configuration required")
        self.emit_trailer = emit_trailer
        self.lane = lane
        self.rootdir = ""
        self.collection_only = False
        self.source_start: dict[str, object] = {"status": "unavailable"}
        self.source_finish: dict[str, object] = {"status": "unavailable"}
        self.selected: list[str] = []
        self.deselected: list[str] = []
        self.collection_reports: list[dict[str, str]] = []
        self.test_reports: list[dict[str, str]] = []
        self.argv: list[str] = []
        self.plugins: list[str] = []
        self.finished: int | None = None

    def pytest_configure(self, config: Any) -> None:
        self.rootdir = str(Path(config.rootpath).resolve(strict=True))
        self.collection_only = bool(config.option.collectonly)
        self.source_start = _source_observation(self.rootdir)
        self.argv = list(config.invocation_params.args)
        for plugin in config.pluginmanager.get_plugins():
            self.pytest_plugin_registered(plugin)

    def pytest_plugin_registered(self, plugin: Any) -> None:
        # This historic hook includes registrations before our own and catches
        # later conftest/dynamic plugins, even if subsequently unregistered.
        name = getattr(
            plugin, "__name__", type(plugin).__module__ + "." + type(plugin).__qualname__
        )
        if name not in self.plugins:
            self.plugins.append(name)

    def pytest_collection_finish(self, session: Any) -> None:
        self.selected = [item.nodeid for item in session.items]

    def pytest_deselected(self, items: Any) -> None:
        self.deselected.extend(item.nodeid for item in items)

    def pytest_collectreport(self, report: Any) -> None:
        self.collection_reports.append(self._report(report, "collect"))

    def pytest_runtest_logreport(self, report: Any) -> None:
        self.test_reports.append(self._report(report, report.when))

    @pytest.hookimpl(wrapper=True, tryfirst=True)
    def pytest_sessionfinish(self, session: Any, exitstatus: Any) -> Generator[None, Any, Any]:
        # Observe after ordinary finish hooks and terminal-reporter warning
        # accounting; the original exitstatus argument can already be stale.
        result = yield
        self.source_finish = _source_observation(self.rootdir)
        self.finished = int(session.exitstatus)
        terminalreporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if self.emit_trailer and terminalreporter is not None:
            kind = "COLLECTION" if self.collection_only else "EXECUTION"
            terminalreporter.write_line("CMODELS_" + kind + "=" + json.dumps(
                {"lane": self.lane, "observation": self.result(self.finished)}, sort_keys=True,
            ))
        return result

    @staticmethod
    def _report(report: Any, phase: str) -> dict[str, str]:
        return {
            "nodeid": report.nodeid,
            "phase": phase,
            "outcome": report.outcome,
            "detail": str(report.longrepr) if report.longrepr is not None else "",
        }

    def result(self, exit_code: int) -> dict[str, object]:
        """Return diagnostic observations only after a matching session finish."""
        if type(exit_code) is not int or self.finished is None or exit_code != self.finished:
            raise ValueError("matching terminal pytest exit status required")
        return {
            "exit_code": exit_code,
            "selected": list(self.selected),
            "deselected": list(self.deselected),
            "collection_reports": [dict(row) for row in self.collection_reports],
            "test_reports": [dict(row) for row in self.test_reports],
            "argv": list(self.argv),
            "python_version": sys.version,
            "python_executable": sys.executable,
            "pytest_version": pytest.__version__,
            "plugins": sorted(self.plugins),
            "rootdir": self.rootdir,
            "collection_only": self.collection_only,
            "source_start": dict(self.source_start),
            "source_finish": dict(self.source_finish),
            "source_head_unchanged": (self.source_start.get("status") == "observed"
                                      and self.source_finish.get("status") == "observed"
                                      and self.source_start.get("head") == self.source_finish.get("head")
                                      and self.source_start.get("git_toplevel") == self.source_finish.get("git_toplevel")),
            "source_authenticated": False,
            "production_authority": False,
        }
