"""Fixed synthetic outer-service command construction, not an execution API."""

from pathlib import Path
import json
import os
import re
import sys
import uuid

from audits.probe_english_judge_supervisor import _cleanup_unit
from bounded_diagnostic_process import run_bounded_diagnostic
from english_judge_conversion_review_v2_descendants import observe_process_identity

_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C", "SYSTEMD_PAGER": "cat"}


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise RuntimeError("duplicate worker evidence field")
        value[key] = item
    return value


def synthetic_service_command() -> tuple[str, list[str]]:
    """Build only the fixed worker invocation; no caller command or options.

    Worker packaging and outer cleanup observation remain prerequisites.
    This function does not launch a service or grant runtime authority.
    """
    unit = "cmodels-synthetic-supervisor-" + uuid.uuid4().hex + ".service"
    worker = Path(__file__).resolve().parent / "audits" / "english_judge_synthetic_service_worker.py"
    command = ["/usr/bin/systemd-run", "--unit=" + unit, "--pipe", "--wait"]
    for setting in ("Type=exec", "Delegate=yes", "KillMode=control-group", "SendSIGKILL=yes",
                    "RuntimeMaxSec=60s", "TimeoutStopSec=5s", "MemoryMax=768M", "TasksMax=16",
                    "CPUQuota=25%", "Restart=no"):
        command.extend(["-p", setting])
    command.extend([sys.executable, "-I", "-B", "-S", str(worker)])
    return unit, command


def run_worker_death_probe() -> dict[str, object]:
    """Explicit root-only fixed fixture; report only after observed cleanup.

    Requires an idle approved compute lane. No enrolled runtime or model input.
    No CLI is provided; caller must preserve terminal evidence and run scope.
    """
    if sys.platform != "linux" or os.geteuid() != 0:
        raise RuntimeError("worker-death probe requires explicit Linux root")
    unit, command = synthetic_service_command()
    try:
        result = run_bounded_diagnostic(command, timeout=75, env=_ENV)
        if result.returncode == 0 or len(result.stdout) > 4096:
            raise RuntimeError("worker did not produce bounded failure evidence")
        marker = json.loads(result.stdout, object_pairs_hook=_unique_object)
        if not isinstance(marker, dict) or set(marker) != {"kind", "child_pid", "child_identity", "worker_pid", "group", "production_authority"} \
                or marker["kind"] != "synthetic_worker_death_ready" or marker["production_authority"] is not False:
            raise RuntimeError("worker readiness evidence malformed")
        for name in ("worker_pid", "child_pid"):
            if type(marker[name]) is not int or not 1 < marker[name] <= 0x7fffffff:
                raise RuntimeError("worker identity malformed")
        if marker["worker_pid"] == marker["child_pid"]:
            raise RuntimeError("worker and child identities must differ")
        identity = marker["child_identity"]
        if type(identity) is not dict or set(identity) != {"starttime", "proc_device", "proc_inode"} \
                or any(type(value) is not int or not 0 <= value < 2**64 for value in identity.values()) \
                or identity["starttime"] == 0 or identity["proc_inode"] == 0:
            raise RuntimeError("original child identity malformed")
        group_root = Path("/sys/fs/cgroup/system.slice") / unit
        if type(marker["group"]) is not str or Path(marker["group"]).parent != group_root \
                or re.fullmatch(r"cmodels-synthetic-[0-9a-f]{32}", Path(marker["group"]).name) is None:
            raise RuntimeError("worker group is outside owned service")
        state = run_bounded_diagnostic(["/usr/bin/systemctl", "show", unit, "-p", "Result", "-p", "ExecMainCode",
                                "-p", "ExecMainStatus", "-p", "MainPID", "-p", "ControlGroup"],
                                       timeout=5, env=_ENV)
        fields: dict[str, str] = {}
        for line in state.stdout.splitlines():
            key, separator, value = line.partition("=")
            if not separator or key in fields:
                raise RuntimeError("worker terminal evidence malformed")
            fields[key] = value
        if state.returncode != 0 or fields != {"Result": "signal", "ExecMainCode": "2", "ExecMainStatus": "9",
                                                "MainPID": "0", "ControlGroup": ""}:
            raise RuntimeError("worker SIGKILL cleanup not observed")
        try:
            self_before = observe_process_identity(os.getpid())
            if self_before["proc_device"] != identity["proc_device"]:
                raise RuntimeError("worker child proc view changed")
            try:
                child_now = observe_process_identity(marker["child_pid"])
                if child_now["proc_device"] != self_before["proc_device"]:
                    raise RuntimeError("worker child proc view changed")
                # Proc inode numbers can change after cache eviction while a
                # process survives. Only a different starttime disproves this
                # original PID lifetime; same-tick reuse conservatively denies.
                child_present = child_now["starttime"] == identity["starttime"]
            except (FileNotFoundError, ProcessLookupError):
                child_present = False
            self_after = observe_process_identity(os.getpid())
            if any(self_after[key] != self_before[key] for key in ("starttime", "proc_device")):
                raise RuntimeError("worker child proc view changed during observation")
        except OSError as error:
            raise RuntimeError("worker child proc view unavailable") from error
        if group_root.exists() or child_present:
            raise RuntimeError("worker descendants or service group remain")
        report = {"kind": "synthetic_service_worker_death_probe", "unit": unit,
                  "worker_sigkill_observed": True, "service_group_absent_before_cleanup": True,
                  "child_absent": True, "child_absence_scope": "original_process_identity",
                  "child_identity": dict(identity), "runtime_enrolled": False, "production_authority": False}
    finally:
        _cleanup_unit(unit)
    return report
