"""Real kernel leases serialize admission against independent work."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import threading

import pytest

from swan_fleet_gate import FleetBusy, FleetGate, FleetUnavailable


def _ready():
    return None


def _gate(tmp_path):
    root = tmp_path / "fleet"
    FleetGate.initialize(root, owner_uid=os.getuid())
    return FleetGate(root, owner_uid=os.getuid())


def test_failed_resume_sync_restores_drain_before_return(tmp_path, monkeypatch):
    original_fsync = os.fsync
    failure = OSError("injected resume directory sync failure")
    calls = []

    def fail_first_sync(descriptor):
        calls.append(descriptor)
        if len(calls) == 1:
            raise failure
        original_fsync(descriptor)

    with _gate(tmp_path) as gate:
        monkeypatch.setattr(os, "fsync", fail_first_sync)
        with pytest.raises(FleetUnavailable) as caught:
            gate.resume(_ready)
        assert caught.value.__cause__ is failure
        assert len(calls) >= 3  # Failed unlink sync, restored marker, directory.
        assert gate.status() == {"drained": True, "leased": False}
        with pytest.raises(FleetBusy):
            gate.admit_ci(_ready)
        with FleetGate(tmp_path / "fleet", owner_uid=os.getuid()) as reopened:
            assert reopened.status()["drained"] is True


def test_failed_resume_unlink_preserves_existing_drain(tmp_path, monkeypatch):
    failure = OSError("injected resume unlink failure")
    original_unlink = os.unlink

    def fail_marker_unlink(path, *args, **kwargs):
        if path == "drain":
            raise failure
        return original_unlink(path, *args, **kwargs)

    with _gate(tmp_path) as gate:
        marker = tmp_path / "fleet" / "drain"
        identity = marker.stat().st_ino
        monkeypatch.setattr(os, "unlink", fail_marker_unlink)
        with pytest.raises(FleetUnavailable) as caught:
            gate.resume(_ready)
        assert caught.value.__cause__ is failure
        assert marker.stat().st_ino == identity
        assert gate.status() == {"drained": True, "leased": False}


def test_failed_resume_and_restore_report_original_and_rollback_failures(
        tmp_path, monkeypatch):
    original_open = os.open
    original_fsync = os.fsync
    failure = OSError("injected resume directory sync failure")
    sync_calls = []

    def fail_first_sync(descriptor):
        sync_calls.append(descriptor)
        if len(sync_calls) == 1:
            raise failure
        original_fsync(descriptor)

    def deny_marker_creation(path, flags, *args, **kwargs):
        if path == "drain" and flags & os.O_CREAT:
            raise PermissionError("injected drain recreation failure")
        return original_open(path, flags, *args, **kwargs)

    with _gate(tmp_path) as gate:
        monkeypatch.setattr(os, "fsync", fail_first_sync)
        monkeypatch.setattr(os, "open", deny_marker_creation)
        with pytest.raises(FleetUnavailable, match="stop admission") as caught:
            gate.resume(_ready)
        assert caught.value.__cause__ is failure
        assert "injected drain recreation failure" in str(caught.value)
        # With both writes unavailable, the coordinator must stop serving.
        # Do not claim an absent marker was durably restored by an exception.
        assert not (tmp_path / "fleet" / "drain").exists()


def test_new_gate_starts_drained(tmp_path):
    with _gate(tmp_path) as gate:
        assert gate.status() == {"drained": True, "leased": False}
        with pytest.raises(FleetBusy):
            gate.admit_ci(_ready)


def test_multiple_ci_leases_exclude_work_until_last_release(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        first = gate.admit_ci(_ready)
        second = gate.admit_ci(_ready)
        try:
            gate.begin_drain()
            with pytest.raises(FleetBusy):
                gate.reserve_work(_ready)
            first.close()
            with pytest.raises(FleetBusy):
                gate.reserve_work(_ready)
        finally:
            first.close()
            second.close()
        with gate.reserve_work(_ready):
            assert gate.status() == {"drained": True, "leased": True}
            with pytest.raises(FleetBusy):
                gate.resume(_ready)
            with pytest.raises(FleetBusy):
                gate.reserve_work(_ready)
        gate.resume(_ready)
        assert gate.status() == {"drained": False, "leased": False}


def test_work_requires_prior_persistent_drain(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        with pytest.raises(FleetBusy, match="drain"):
            gate.reserve_work(_ready)


def test_readiness_failure_releases_no_admission_and_keeps_drain(tmp_path):
    def unavailable():
        raise FleetUnavailable("uncertain census")

    with _gate(tmp_path) as gate:
        for action in (gate.resume, gate.reserve_work):
            with pytest.raises(FleetUnavailable, match="uncertain"):
                action(unavailable)
            assert gate.status() == {"drained": True, "leased": False}
        gate.resume(_ready)
        with pytest.raises(FleetUnavailable):
            gate.admit_ci(unavailable)
        assert gate.status() == {"drained": False, "leased": False}


def test_drain_linearizes_after_inflight_admission(tmp_path):
    with _gate(tmp_path) as first, FleetGate(
            tmp_path / "fleet", owner_uid=os.getuid()) as second:
        first.resume(_ready)
        entered = threading.Event()
        release = threading.Event()
        drained = threading.Event()
        leases = []
        errors = []

        def readiness():
            entered.set()
            assert release.wait(3)

        def admit():
            try:
                leases.append(first.admit_ci(readiness))
            except BaseException as exc:
                errors.append(exc)

        def drain():
            try:
                second.begin_drain()
                drained.set()
            except BaseException as exc:
                errors.append(exc)

        worker = threading.Thread(target=admit)
        drainer = threading.Thread(target=drain)
        worker.start()
        try:
            assert entered.wait(3)
            drainer.start()
            assert not drained.wait(0.05)
        finally:
            release.set()
            worker.join(3)
            if drainer.ident is not None:
                drainer.join(3)
        try:
            assert not errors
            assert not worker.is_alive() and not drainer.is_alive()
            assert drained.is_set()
            with pytest.raises(FleetBusy):
                second.admit_ci(_ready)
            with pytest.raises(FleetBusy):
                second.reserve_work(_ready)
        finally:
            for lease in leases:
                lease.close()
        with second.reserve_work(_ready):
            pass


@pytest.mark.parametrize("name,mutation", [
    (name, mutation)
    for name in ("transition.lock", "work.lock", "drain")
    for mutation in ("missing", "replacement", "symlink", "mode")
    if not (name == "drain" and mutation in {"missing", "replacement"})
])
def test_changed_coordination_files_fail_closed(tmp_path, name, mutation):
    with _gate(tmp_path) as gate:
        path = tmp_path / "fleet" / name
        if mutation == "missing":
            path.unlink()
        elif mutation == "replacement":
            path.rename(path.with_suffix(".preserved"))
            path.write_text("drain\n" if name == "drain" else "")
            path.chmod(0o600)
        elif mutation == "symlink":
            path.rename(path.with_suffix(".preserved"))
            path.symlink_to(path.with_suffix(".preserved"))
        else:
            path.chmod(0o666)
        with pytest.raises(FleetUnavailable):
            gate.status()


def test_replaced_state_directory_is_not_followed(tmp_path):
    with _gate(tmp_path) as gate:
        root = tmp_path / "fleet"
        root.rename(tmp_path / "preserved")
        FleetGate.initialize(root, owner_uid=os.getuid())
        with pytest.raises(FleetUnavailable):
            gate.status()


def test_reinitialization_refuses_existing_state(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        with pytest.raises(FleetUnavailable):
            FleetGate.initialize(tmp_path / "fleet", owner_uid=os.getuid())
        assert gate.status() == {"drained": False, "leased": False}


def test_reopened_gate_rejects_replaced_lock_while_old_lease_survives(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        with gate.admit_ci(_ready):
            gate.begin_drain()
            path = tmp_path / "fleet/work.lock"
            path.rename(tmp_path / "preserved.lock")
            path.touch(mode=0o600)
            with pytest.raises(FleetUnavailable, match="identity"):
                FleetGate(tmp_path / "fleet", owner_uid=os.getuid())


@pytest.mark.parametrize("data", [None, "", "{}", "tampered"])
def test_missing_or_malformed_identity_seal_rejects_reopen(tmp_path, data):
    with _gate(tmp_path):
        seal = tmp_path / "fleet/identity.json"
        if data is None:
            seal.unlink()
        else:
            seal.write_text(data)
        with pytest.raises(FleetUnavailable):
            FleetGate(tmp_path / "fleet", owner_uid=os.getuid())


def test_worker_process_death_releases_kernel_lease_without_resume(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        child = subprocess.Popen(
            [sys.executable, "-u", "-c",
             "import os,sys,time; from pathlib import Path; "
             "from swan_fleet_gate import FleetGate; "
             "gate=FleetGate(Path(sys.argv[1]),owner_uid=os.getuid()); "
             "lease=gate.admit_ci(lambda:None); print('leased'); time.sleep(30)",
             str(tmp_path / "fleet")], stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True)
        try:
            import select
            assert child.stdout is not None
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == "leased"
            gate.begin_drain()
            with pytest.raises(FleetBusy):
                gate.reserve_work(_ready)
            child.kill()
            assert child.wait(timeout=5) != 0
            with gate.reserve_work(_ready):
                pass
            assert gate.status()["drained"] is True
        finally:
            if child.poll() is None:
                child.kill()
            child.communicate(timeout=5)


def test_initial_state_permissions_are_private(tmp_path):
    with _gate(tmp_path):
        root = tmp_path / "fleet"
        assert root.stat().st_mode & 0o777 == 0o700
        for entry in root.iterdir():
            assert entry.stat().st_mode & 0o777 == 0o600


def test_unknown_owner_or_uninitialized_state_fails_closed(tmp_path):
    with pytest.raises(FleetUnavailable):
        FleetGate(tmp_path / "missing", owner_uid=os.getuid())
    with _gate(tmp_path):
        with pytest.raises(FleetUnavailable):
            FleetGate(tmp_path / "fleet", owner_uid=os.getuid() + 1)


@pytest.mark.parametrize("timeout", [float("nan"), float("inf"), 0, -1, 61, True])
def test_invalid_transition_timeout_is_rejected(tmp_path, timeout):
    with _gate(tmp_path):
        with pytest.raises(FleetUnavailable):
            FleetGate(tmp_path / "fleet", owner_uid=os.getuid(),
                      transition_timeout=timeout)


def test_transition_contention_is_bounded(tmp_path):
    import fcntl
    with _gate(tmp_path):
        with (tmp_path / "fleet/transition.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with FleetGate(tmp_path / "fleet", owner_uid=os.getuid(),
                           transition_timeout=0.02) as gate:
                with pytest.raises(FleetUnavailable, match="timeout"):
                    gate.status()
        with FleetGate(tmp_path / "fleet", owner_uid=os.getuid()) as gate:
            assert gate.status() == {"drained": True, "leased": False}


def test_drain_survives_gate_reopen(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        gate.begin_drain()
    with FleetGate(tmp_path / "fleet", owner_uid=os.getuid()) as reopened:
        with pytest.raises(FleetBusy):
            reopened.admit_ci(_ready)


def test_existing_drain_retries_failed_durability_before_success(tmp_path, monkeypatch):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        real_sync = os.fsync
        sync_attempts = []

        def failed_sync(descriptor):
            sync_attempts.append(descriptor)
            raise OSError("storage sync unavailable")

        monkeypatch.setattr(os, "fsync", failed_sync)
        with pytest.raises(FleetUnavailable, match="storage sync"):
            gate.begin_drain()
        assert (tmp_path / "fleet/drain").exists()
        with pytest.raises(FleetUnavailable, match="storage sync"):
            gate.begin_drain()
        assert len(sync_attempts) == 2
        monkeypatch.setattr(os, "fsync", real_sync)
        gate.begin_drain()
        assert gate.status()["drained"] is True


def test_ci_lease_survives_gate_metadata_close(tmp_path):
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        lease = gate.admit_ci(_ready)
    try:
        with FleetGate(tmp_path / "fleet", owner_uid=os.getuid()) as reopened:
            reopened.begin_drain()
            with pytest.raises(FleetBusy):
                reopened.reserve_work(_ready)
    finally:
        lease.close()


def test_closing_parent_lease_does_not_unlock_inherited_child(tmp_path):
    # Use a fresh outer interpreter so the real inner fork does not inherit
    # pytest/plugin background threads or change the inheritance semantics.
    code = """
import os, sys
from pathlib import Path
from swan_fleet_gate import FleetGate
gate = FleetGate(Path(sys.argv[1]), owner_uid=os.getuid())
lease = gate.admit_ci(lambda: None)
read_fd, write_fd = os.pipe()
pid = os.fork()
if pid == 0:
    os.close(write_fd)
    os.read(read_fd, 1)
    os._exit(0)
os.close(read_fd)
lease.close()
print('inherited', flush=True)
sys.stdin.readline()
os.write(write_fd, b'x')
os.close(write_fd)
os.waitpid(pid, 0)
print('released', flush=True)
sys.stdin.readline()
"""
    import select
    with _gate(tmp_path) as gate:
        gate.resume(_ready)
        child = subprocess.Popen(
            [sys.executable, "-u", "-c", code, str(tmp_path / "fleet")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            assert child.stdout is not None and child.stdin is not None
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == "inherited"
            gate.begin_drain()
            with pytest.raises(FleetBusy):
                gate.reserve_work(_ready)
            child.stdin.write("continue\n")
            child.stdin.flush()
            assert select.select([child.stdout], [], [], 5)[0]
            assert child.stdout.readline().strip() == "released"
            with gate.reserve_work(_ready):
                pass
            child.stdin.write("done\n")
            child.stdin.flush()
            assert child.wait(timeout=5) == 0
        finally:
            # The new session belongs only to this disposable fixture.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.communicate(timeout=5)
