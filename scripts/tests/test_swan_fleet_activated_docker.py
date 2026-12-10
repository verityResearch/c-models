"""Socket activation requires shared kernel objects, never a substituted peer."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import os
import select
import socket
import subprocess
import sys
from types import SimpleNamespace
from typing import cast

import pytest

import swan_fleet_activated_docker as module
import swan_fleet_account_census as account
import swan_fleet_cgroups as groups
import swan_fleet_daemon_census as census
import swan_fleet_docker as docker
from swan_fleet_coordinator import socket_peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import ExecutableIdentity, LinuxIdentityProbe, ProcessIdentity, ServiceIdentity
from test_swan_fleet_docker import policy as docker_policy, response, sample, server
from test_swan_fleet_daemon_census import native_target


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux activated Docker")
CTX = ("00000000-2e70-4341-8e4e-8b67b2adbaa3", (5, 21), (5, 22))
CGNS = (5, 23)


def policy():
    return module.ActivatedPolicy(docker_policy(), "cm-role.socket", CTX, CGNS,
        "/usr/lib/systemd/systemd", "d" * 64, "/init.scope")


@pytest.mark.parametrize("selected", [None, True, "/var/run/docker/libnetwork/ABCDEF123456.sock",
    "/tmp/libnetwork/abcdef123456.sock", "/var/run/docker/libnetwork/abcdef123456.sock/extra"])
def test_explicit_internal_profile_rejects_unreviewed_paths(selected):
    with pytest.raises(FleetUnavailable):
        module._listener_paths(replace(policy(), libnetwork_socket=selected))

def test_explicit_internal_profile_is_version_pinned():
    p = replace(policy(), libnetwork_socket="/var/run/docker/libnetwork/abcdef123456.sock")
    p = replace(p, docker=replace(p.docker, engine_version="29.1.3"))
    assert module._listener_paths(p) == (p.docker.socket, "/var/run/docker/metrics.sock", p.libnetwork_socket)
    with pytest.raises(FleetUnavailable):
        module._listener_paths(replace(p, docker=replace(p.docker, engine_version="30.0.0")))

@pytest.mark.parametrize("fault", ["none", "missing", "wrong_api", "extra", "late_api"])
def test_shared_api_identity_with_explicit_internal_listeners(fault):
    from types import SimpleNamespace
    p = replace(policy(), libnetwork_socket="/var/run/docker/libnetwork/abcdef123456.sock")
    p = replace(p, docker=replace(p.docker, engine_version="29.1.3"))
    paths = module._listener_paths(p)
    endpoints = tuple(census.Endpoint(8, 9+i, 10+i, socket.AF_UNIX, socket.SOCK_STREAM, 0,
        os.fsencode(path), True) for i, path in enumerate(paths))
    left, right = endpoints[:1], endpoints
    if fault == "missing": right = right[:-1]
    elif fault == "wrong_api": right = (replace(right[0], inode=999), *right[1:])
    elif fault == "extra": right = (*right, replace(right[-1], address=b"/extra.sock"))
    observer = object.__new__(module._ActivatedIdentity)
    observer.activated = p
    observer.endpoint = replace(left[0], inode=999) if fault == "late_api" else None
    observer._lives = lambda **kwargs: None
    observer.listeners = [SimpleNamespace(check=lambda: left), SimpleNamespace(check=lambda: right)]
    if fault == "none": assert observer._shared() == left[0]
    else:
        with pytest.raises(FleetUnavailable): observer._shared()


def unit_bytes(p=None):
    p = policy() if p is None else p
    return (f"Id={p.socket_unit}\nLoadState=loaded\nActiveState=active\nSubState=running\n"
        f"Listen={p.docker.socket} (Stream)\nAccept=no\nTriggers={p.docker.unit}\n"
        "InvocationID=" + "e" * 32 + "\nJob=\nNeedDaemonReload=no\n").encode()


def test_socket_state_requires_active_exact_single_trigger():
    assert module._socket_state(policy(), unit_bytes()) == "e" * 32
    for old, new in [(b"Accept=no", b"Accept=yes"), (b"ActiveState=active", b"ActiveState=inactive"),
                     (b"Job=\n", b"Job=12\n"), (b"NeedDaemonReload=no", b"NeedDaemonReload=yes")]:
        with pytest.raises(FleetUnavailable):
            module._socket_state(policy(), unit_bytes().replace(old, new))


def test_activated_profile_is_explicit_not_direct_peer_fallback():
    with pytest.raises(FleetUnavailable):
        module._policy(cast(module.ActivatedPolicy, docker_policy()))
    with pytest.raises(FleetUnavailable):
        module._policy(replace(policy(), manager_cgroup="/"))


@pytest.mark.parametrize("key,value", [("Id", "other.socket"), ("LoadState", "not-found"),
    ("SubState", "listening"), ("SubState", "dead"), ("Listen", "/other (Stream)"),
    ("Listen", "/run/cm-role/docker.sock (Datagram)"), ("Listen", ""),
    ("Triggers", "cm-role.service other.service"), ("Triggers", ""),
    ("InvocationID", "0" * 32), ("InvocationID", "E" * 32), ("InvocationID", "1")])
def test_socket_unit_mismatch_refuses(key, value):
    lines = unit_bytes().decode().splitlines()
    raw = "\n".join(key + "=" + value if line.startswith(key + "=") else line for line in lines)
    with pytest.raises(FleetUnavailable):
        module._socket_state(policy(), (raw + "\n").encode())


@pytest.mark.parametrize("raw", [b"", b"Id=x\n", b"x" * 65537,
    unit_bytes() + b"Id=cm-role.socket\n", unit_bytes() + b"Extra=1\n", unit_bytes()[:-1]])
def test_incomplete_or_oversized_unit_never_means_active(raw):
    with pytest.raises(FleetUnavailable):
        module._socket_state(policy(), raw)


@pytest.mark.parametrize("changes", [dict(socket_unit="--bad.socket"), dict(socket_unit="x.service"),
    dict(socket_unit="x\nsocket"), dict(manager_sha256="d" * 63), dict(manager_sha256=True),
    dict(manager_cgroup="/"), dict(manager_executable="relative"),
    dict(cgroup_namespace=(True, 5)), dict(host_context=(CTX[0], (0, 1), CTX[2])),
    dict(host_context=("00000000-a278-42f7-8da0-34d92e3aebcc", CTX[1], CTX[2]))])
def test_bad_policy_denied_before_connection(monkeypatch, changes):
    monkeypatch.setattr(docker, "_DaemonSession", lambda *args: pytest.fail("invalid policy reached transport"))
    with pytest.raises((FleetUnavailable, ValueError)):
        module.observe_activated_daemon(replace(policy(), **changes))


@pytest.fixture
def activated_seams(monkeypatch):
    p = policy()
    manager = ProcessIdentity(1, 0, 11, (0, 0, 0, 0), (0, 0, 0, 0), p.manager_cgroup,
        ExecutableIdentity(p.manager_executable, 1, 2, 3, 4, 5))
    daemon = replace(manager, pid=22, ppid=1, starttime=22, cgroup=p.docker.cgroup,
        executable=replace(manager.executable, path=p.docker.executable))
    state = SimpleNamespace(processes={1: manager, 22: daemon}, alive=True, peers=[], owned=[], fds={},
        context=CTX, namespace=CGNS, units=0, scopes=[], views=[], listeners=[], bad_scope=False,
        socket_invocation="e" * 32, digest_ok=True)
    state.service = ServiceIdentity(p.docker.unit, "loaded", "active", p.docker.cgroup, "c" * 32, 22)

    class Probe(LinuxIdentityProbe):
        def process(self, pid):
            return state.processes[pid]

        def service(self, unit):
            return state.service

        def open_pidfd(self, pid):
            fd = os.pidfd_open(os.getpid())
            state.fds[fd] = pid
            state.owned.append(fd)
            return fd

        def pidfd_pid(self, fd):
            os.fstat(fd)
            return state.fds.get(fd, 1)

        def pidfd_alive(self, fd):
            return state.alive and super().pidfd_alive(fd)

        def close_pidfd(self, fd):
            del state.fds[fd]
            super().close_pidfd(fd)

    class View:
        def __init__(self, pid, proc, stack, context):
            self.pid = pid
            state.views.append(self)

        def check(self):
            pass

    class Scope:
        def __init__(self, path):
            self.cgroup, self.closed = path, False
            self.identity = groups.ScopeIdentity(CTX[0], CTX[1], CGNS, 7, 8, 9)
            state.scopes.append(self)

        def observe(self):
            value = groups.Population(True, state.bad_scope)
            return groups.PopulationObservation(self.cgroup, self.identity, value, value)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.closed = True

    class Listener:
        def __init__(self, view, process, pidfd, paths, stack, budget, *, allow_unrelated=False):
            self.targeted, self.calls = allow_unrelated, 0
            self.endpoint = census.Endpoint(8, 9, 10, socket.AF_UNIX, socket.SOCK_STREAM, 0,
                                            os.fsencode(paths[0]), True)
            state.listeners.append(self)

        def check(self):
            self.calls += 1
            return (self.endpoint,)

    def unit(*args):
        state.units += 1
        return state.socket_invocation

    @contextmanager
    def peer(connection):
        with socket_peer(connection) as original:
            value = replace(original, pid=1, uid=0, gid=0)
            state.peers.append(value)
            yield value

    monkeypatch.setattr(module, "_unit", unit)
    monkeypatch.setattr(docker, "_require_root", lambda: None)
    monkeypatch.setattr(docker, "LinuxIdentityProbe", Probe)
    monkeypatch.setattr(docker, "_metadata", lambda fd, gid: docker._stamp(os.fstat(fd), endpoint=gid is not None))
    monkeypatch.setattr(docker, "_daemon_digest", lambda pid, expected:
        (p.manager_sha256 if pid == 1 else p.docker.executable_sha256) if state.digest_ok else "0" * 64)
    monkeypatch.setattr(docker, "socket_peer", peer)
    monkeypatch.setattr(module, "_HostView", View)
    monkeypatch.setattr(account, "_validate_proc", lambda fd: state.context)
    monkeypatch.setattr(groups, "_context", lambda: (CTX[0], CTX[1], state.namespace))
    monkeypatch.setattr(groups, "CgroupPopulationGuard", Scope)
    monkeypatch.setattr(census, "ListenerGuard", Listener)
    return state


def test_actual_api_retains_both_original_lifetimes_and_shared_listener(tmp_path, activated_seams):
    state = activated_seams
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, requests):
        result = module.observe_activated_daemon(replace(policy(), docker=docker_policy(path)))
        assert len(requests) == 8
    assert result.docker.pid == 22 and result.manager_starttime == 11
    assert result.authority == "activated_daemon_observation_not_readiness"
    assert result.docker.containers == () and state.units == 2
    assert [listener.targeted for listener in state.listeners] == [True, False]
    assert [listener.calls for listener in state.listeners] == [2, 2]
    assert all(scope.closed for scope in state.scopes) and not state.fds
    for fd in [*state.owned, *(peer.pidfd for peer in state.peers)]:
        with pytest.raises(OSError):
            os.fstat(fd)


@pytest.mark.parametrize("state_name", ["created", "running", "paused", "exited", "dead"])
def test_any_default_container_state_blocks_empty(tmp_path, activated_seams, state_name):
    item = {"Id": "b" * 64, "State": state_name, "ImageID": docker.APPROVED_IMAGE}
    with server(tmp_path, [response(value) for value in sample([item]) * 2]) as (path, requests):
        with pytest.raises(FleetBusy):
            module.require_empty_activated_daemon(replace(policy(), docker=docker_policy(path)))
        assert len(requests) == 8


@pytest.mark.parametrize("change", ["cookie", "both-cookies", "unit", "service", "manager", "daemon", "scope",
    "namespace", "context", "digest", "dead", "deadline"])
def test_late_drift_never_returns_activated_success(tmp_path, activated_seams, monkeypatch, change):
    state = activated_seams
    native_finish = docker._DaemonSession.finish

    def finish(session):
        result = native_finish(session)
        if change in {"cookie", "both-cookies"}:
            for listener in (state.listeners if change == "both-cookies" else state.listeners[1:]):
                listener.endpoint = replace(listener.endpoint, cookie=99)
        elif change == "unit":
            state.socket_invocation = "f" * 32
        elif change == "service":
            state.service = replace(state.service, invocation_id="f" * 32)
        elif change in {"manager", "daemon"}:
            pid = 1 if change == "manager" else 22
            state.processes[pid] = replace(state.processes[pid], starttime=99)
        elif change == "scope":
            state.bad_scope = True
        elif change == "namespace":
            state.namespace = (5, 99)
        elif change == "context":
            state.context = (CTX[0], (5, 99), CTX[2])
        elif change == "digest":
            state.digest_ok = False
        elif change == "dead":
            state.alive = False
        else:
            monkeypatch.setattr(module.time, "monotonic", lambda: session.deadline + 1)
        return result

    monkeypatch.setattr(docker._DaemonSession, "finish", finish)
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, requests):
        with pytest.raises(FleetUnavailable):
            module.observe_activated_daemon(replace(policy(), docker=docker_policy(path)))
        assert len(requests) == 8
    assert not state.fds and all(scope.closed for scope in state.scopes)


def test_inactive_service_refuses_before_connect(tmp_path, activated_seams, monkeypatch):
    state = activated_seams
    state.service = replace(state.service, active_state="inactive")
    monkeypatch.setattr(docker._DaemonSession, "_request", lambda *args: pytest.fail("inactive service connected"))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
        path = str(tmp_path / "inactive.sock")
        endpoint.bind(path)
        with pytest.raises(FleetUnavailable, match="active MainPID"):
            module.observe_activated_daemon(replace(policy(), docker=docker_policy(path)))


@pytest.mark.parametrize("pid,uid,gid", [(22, 0, 0), (1, 1001, 0), (1, 0, 1001), (0, 0, 0)])
def test_daemon_pid_is_never_substituted_for_actual_manager_peer(activated_seams, pid, uid, gid):
    with ExitStack() as stack:
        guard = module._ActivatedIdentity(policy(), stack, module.time.monotonic() + 5)
        with pytest.raises(FleetUnavailable, match="PID1"):
            guard.check(module.Peer(pid, uid, gid, guard.fds[0][0]))


@pytest.mark.parametrize("pid,changes", [(1, dict(ppid=2)), (1, dict(uids=(1, 0, 0, 0))),
    (1, dict(cgroup="/other")), (22, dict(ppid=4)), (22, dict(gids=(0, 0, 7, 0))),
    (22, dict(starttime=0))])
def test_initial_root_process_profile_is_mandatory(activated_seams, pid, changes):
    state = activated_seams
    state.processes[pid] = replace(state.processes[pid], **changes)
    with ExitStack() as stack, pytest.raises(FleetUnavailable, match="root identity"):
        module._ActivatedIdentity(policy(), stack, module.time.monotonic() + 5)
    assert not state.fds


def test_activation_finish_is_one_shot_even_after_failure(activated_seams):
    with ExitStack() as stack:
        guard = module._ActivatedIdentity(policy(), stack, module.time.monotonic() + 5)
        activated_seams.socket_invocation = "f" * 32
        with pytest.raises(FleetUnavailable, match="invocation"):
            guard.finish_activation()
        with pytest.raises(FleetUnavailable, match="consumed"):
            guard.finish_activation()


@pytest.mark.parametrize("failure", ["inactive", "denied", "malformed"])
def test_socket_unit_failure_prevents_any_api_connection(tmp_path, activated_seams, monkeypatch, failure):
    def unavailable(*args):
        raise PermissionError("unit inaccessible") if failure == "denied" else FleetUnavailable(failure)
    monkeypatch.setattr(module, "_unit", unavailable)
    monkeypatch.setattr(docker._DaemonSession, "_request", lambda *args: pytest.fail("unit failure connected"))
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
        path = str(tmp_path / "inactive-unit.sock")
        endpoint.bind(path)
        with pytest.raises(FleetUnavailable):
            module.observe_activated_daemon(replace(policy(), docker=docker_policy(path)))


@pytest.mark.parametrize("invalid", [None, 1, "yes", [], {}])
def test_targeted_listener_mode_requires_exact_boolean(invalid):
    with pytest.raises(FleetUnavailable):
        census.ListenerGuard(cast(census.View, object()), cast(ProcessIdentity, object()), -1,
            ("/run/docker.sock",), ExitStack(), census.Budget(), allow_unrelated=invalid)


@pytest.mark.parametrize("result", ["success", "too-large", "nonzero", "timeout", "malformed"])
def test_bounded_unit_reader_owns_and_reaps_only_its_query(monkeypatch, result):
    real_popen = subprocess.Popen
    children = []
    if result == "success":
        code = "import sys; sys.stdout.buffer.write(" + repr(unit_bytes()) + ")"
    elif result == "too-large":
        code = "import sys; sys.stdout.buffer.write(b'x'*70000); sys.stdout.flush()"
    elif result == "nonzero":
        code = "raise SystemExit(1)"
    elif result == "timeout":
        code = "import time; time.sleep(10)"
    else:
        code = "print('invalid')"
    def owned(argv, **kwargs):
        assert argv[:3] == ["/usr/bin/systemctl", "show", "cm-role.socket"]
        assert kwargs["env"] == {"PATH": "/usr/bin:/bin", "LC_ALL": "C"}
        child = real_popen([sys.executable, "-I", "-c", code], **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(module.subprocess, "Popen", owned)
    deadline = module.time.monotonic() + (0.2 if result == "timeout" else 5)
    if result == "success":
        assert module._unit(policy(), deadline) == "e" * 32
    else:
        with pytest.raises(FleetUnavailable):
            module._unit(policy(), deadline)
    assert len(children) == 1 and children[0].poll() is not None


def test_private_listener_remains_strict_but_manager_can_target_one(tmp_path):
    with native_target(tmp_path) as (view, original, peer, paths, stack, _):
        targeted = census.ListenerGuard(view, original, peer.pidfd, paths[:1], stack,
            census.Budget(), allow_unrelated=True)
        values = targeted.check()
        assert len(values) == 1 and values[0].address == os.fsencode(paths[0])
        strict = census.ListenerGuard(view, original, peer.pidfd, paths[:1], stack, census.Budget())
        with pytest.raises(FleetUnavailable):
            strict.check()


@pytest.mark.parametrize("targeted", [False, True])
def test_only_targeted_mode_tolerates_unrelated_post_scan_fd_churn(tmp_path, monkeypatch, targeted):
    with native_target(tmp_path) as (view, original, peer, paths, stack, _):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack,
            census.Budget(), allow_unrelated=targeted)
        original_map, calls = guard._map, 0
        def changing(thread):
            nonlocal calls
            calls += 1
            value = original_map(thread)
            if calls % 2 == 0:
                value[100000] = "pipe:[123]"  # unrelated second-map seam only
            return value
        monkeypatch.setattr(guard, "_map", changing)
        if targeted:
            assert len(guard.check()) == 2
        else:
            with pytest.raises(FleetUnavailable, match="FD table"):
                guard.check()


def test_targeted_mode_still_requires_matching_fd_to_survive_second_map(tmp_path, monkeypatch):
    with native_target(tmp_path) as (view, original, peer, paths, stack, _):
        guard = census.ListenerGuard(view, original, peer.pidfd, paths, stack,
            census.Budget(), allow_unrelated=True)
        original_map, calls = guard._map, 0
        def changed(thread):
            nonlocal calls
            calls += 1
            value = original_map(thread)
            if calls % 2 == 0:
                value = {number: "missing" if target.startswith("socket:") else target
                         for number, target in value.items()}
            return value
        monkeypatch.setattr(guard, "_map", changed)
        with pytest.raises(FleetUnavailable, match="FD table"):
            guard.check()


def test_native_inherited_socket_peer_is_creator_not_acceptor(tmp_path):
    code = ("import os,socket,sys; s=socket.socket(fileno=int(sys.argv[1])); "
            "c,_=s.accept(); c.recv(1); c.sendall(str(os.getpid()).encode()); c.close(); "
            "print('ready',flush=True); sys.stdin.readline()")
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        path = str(tmp_path / "inherited.sock")
        listener.bind(path)
        listener.listen()
        with subprocess.Popen([sys.executable, "-I", "-c", code, str(listener.fileno())],
                pass_fds=(listener.fileno(),), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True) as child:
            try:
                assert child.stdout is not None and child.stdin is not None
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
                    connection.settimeout(3)
                    connection.connect(path)
                    with socket_peer(connection) as peer:
                        connection.sendall(b"x")
                        assert int(connection.recv(40)) == child.pid
                        assert peer.pid == os.getpid() and peer.pid != child.pid
                        assert select.select([child.stdout], [], [], 3)[0]
                        assert child.stdout.readline() == "ready\n"
                        with ExitStack() as stack:
                            pidfd = os.pidfd_open(child.pid)
                            stack.callback(os.close, pidfd)
                            duplicate = census._getfd(pidfd, listener.fileno())
                            stack.callback(os.close, duplicate)
                            assert census._endpoint(duplicate) == census._endpoint(listener.fileno())
                            assert not os.get_inheritable(duplicate)
                child.stdin.write("stop\n")
                child.stdin.flush()
                child.wait(timeout=3)
            finally:
                if child.poll() is None:
                    child.kill()  # only this newly owned fixture acceptor
                    child.wait(timeout=3)
