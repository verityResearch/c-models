#!/usr/bin/env python3
"""Operator-only bounded GitHub transport. No CLI, credential discovery or installer."""

from __future__ import annotations

from contextlib import ExitStack
import json
import os
import re
import select
import stat
import subprocess
import sys

import swan_fleet_account_census as account
from swan_fleet_coordinator import _unique_object
from swan_fleet_gate import FleetUnavailable
import swan_fleet_host_activity as queries
import swan_fleet_policy as protected


REPOSITORY = "TonyRHouston/c-models"
PREFIX = "repos/" + REPOSITORY + "/actions/runners"
GH = "/usr/bin/gh"
MAX_REPLY = 2 * 1024 * 1024


def request_command(method: str, endpoint: str) -> tuple[str, ...]:
    """Restrict writes to one on label; never bulk replace/delete labels."""
    if type(method) is not str or type(endpoint) is not str or len(endpoint) > 256:
        raise FleetUnavailable("unsupported operator label endpoint")
    suffix = endpoint.removeprefix(PREFIX)
    allowed = (method == "GET" and re.fullmatch(r"\?per_page=100&page=[1-8]|/[1-9][0-9]{0,18}", suffix)
        or method == "DELETE" and re.fullmatch(r"/[1-9][0-9]{0,18}/labels/on", suffix)
        or method == "POST" and re.fullmatch(r"/[1-9][0-9]{0,18}/labels", suffix))
    if not endpoint.startswith(PREFIX) or not allowed:
        raise FleetUnavailable("unsupported operator label endpoint")
    return (GH, "api", "--hostname", "github.com", "--method", method,
        "--header", "Accept: application/vnd.github+json", "--header", "X-GitHub-Api-Version: 2022-11-28",
        endpoint, *(("--raw-field", "labels[]=on") if method == "POST" else ()))


def _run(fd: int, argv: tuple[str, ...], directory: str, budget: account._Budget) -> bytes:
    """Bound output while reading; the deadline also bounds native DNS/network waits."""
    queries._remaining(budget)
    environment = {"PATH":"/usr/bin:/bin", "LC_ALL":"C", "HOME":"/nonexistent",
        "GH_CONFIG_DIR":directory, "GH_PROMPT_DISABLED":"1", "GH_NO_UPDATE_NOTIFIER":"1"}
    with subprocess.Popen(argv, executable=f"/proc/self/fd/{fd}", pass_fds=(fd,),
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            cwd="/", env=environment) as child:
        try:
            assert child.stdout is not None
            raw = bytearray()
            while True:
                if not select.select([child.stdout], [], [], queries._remaining(budget))[0]:
                    raise FleetUnavailable("operator API deadline exceeded")
                block = os.read(child.stdout.fileno(), min(8192, MAX_REPLY + 1 - len(raw)))
                if not block:
                    break
                raw.extend(block)
                budget.bytes += len(block)
                budget.check()
                if len(raw) > MAX_REPLY:
                    raise FleetUnavailable("operator API output exceeded bound")
            if child.wait(timeout=queries._remaining(budget)) != 0:
                # Never include server/CLI output or credentials in exceptions.
                raise FleetUnavailable("operator API request failed")
            return bytes(raw)
        finally:
            if child.poll() is None:
                child.kill()  # Only this owned API client, never a runner/job.
                child.wait(timeout=1)


class GhLabelAPI:
    """Privileged operator configuration only; no CI request can supply it."""

    def __init__(self, config_directory: str, gh_sha256: str):
        protected._canonical(config_directory, absolute=True)
        if (type(gh_sha256) is not str or re.fullmatch(r"[0-9a-f]{64}", gh_sha256) is None
                or not config_directory.isascii() or len(config_directory) > 4096):
            raise FleetUnavailable("explicit protected operator configuration required")
        self.directory, self.pin = config_directory, gh_sha256
        self._original = (config_directory, gh_sha256)

    def _check(self) -> None:
        if (sys.platform != "linux" or os.getresuid() != (0, 0, 0) or os.getresgid() != (0, 0, 0)
                or (self.directory, self.pin) != self._original):
            raise FleetUnavailable("label API requires its original privileged operator context")

    def request(self, method: str, endpoint: str, budget: account._Budget) -> dict:
        """Join bounded replies to unchanged protected source and operator context."""
        command = request_command(method, endpoint)
        self._check()
        try:
            with ExitStack() as stack:
                directory = stack.enter_context(protected._anchored(self.directory, "directory"))
                if (stat.S_IMODE(protected._metadata(directory, "directory").st_mode) != 0o700
                        or set(os.listdir(directory)) != {"hosts.yml", "config.yml"}):
                    raise FleetUnavailable("operator credential directory is not private and fixed")
                for name in ("hosts.yml", "config.yml"):
                    fd = stack.enter_context(protected._anchored(self.directory + "/" + name, "file"))
                    info = protected._metadata(fd, "file")
                    if (stat.S_IMODE(info.st_mode) not in {0o400, 0o600}
                            or not (1 if name == "hosts.yml" else 0) <= info.st_size <= 65536):
                        raise FleetUnavailable("operator credential file is not private and bounded")
                executable = stack.enter_context(protected._anchored(GH, "file"))
                # Each bounded ELF is hashed twice under the unchanged request
                # deadline. Do not charge repeated native-source reads against
                # the transaction's separate API reply-byte allowance.
                binary_budget = account._Budget()
                binary_budget.deadline = budget.deadline
                queries._binary(executable, self.pin, binary_budget)
                raw = _run(executable, command, self.directory, budget)
                self._check()
                queries._binary(executable, self.pin, binary_budget)
                value = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=_unique_object,
                    parse_constant=lambda _: (_ for _ in ()).throw(ValueError("nonfinite JSON")))
                if type(value) is not dict:
                    raise FleetUnavailable("operator API did not return an object")
            budget.check()
            self._check()
            return value
        except (OSError, ValueError, TypeError, RecursionError, subprocess.SubprocessError) as exc:
            raise FleetUnavailable("operator label API unavailable") from exc
