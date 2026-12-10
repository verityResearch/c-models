"""Owned real sockets and assemblies; root/protected/native positives are seams."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
import stat
import sys
import threading
from types import SimpleNamespace

import pytest

import swan_fleet_server as server
import swan_fleet_assembly as assembly
import swan_fleet_coordinator as lifecycle
import swan_fleet_operator as operator
from swan_fleet_gate import FleetGate, FleetUnavailable
from test_swan_fleet_assembly import configured  # noqa: F401
from test_swan_fleet_work import controller, fleet_resources, scope  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux owned admission listener")


@pytest.fixture
def endpoint(configured, tmp_path_factory, monkeypatch):
    # Keep real ancestry/inode/FD checks, normalizing only privileged metadata.
    path = tmp_path_factory.mktemp("broker") / "admission.sock"
    monkeypatch.setattr(server, "BROKER_PATH", str(path))
    monkeypatch.setattr(server.private, "_metadata",
        lambda fd, kind, gid=0: server.private._stamp(os.fstat(fd), kind))
    configured.native_traversal = server._require_traversable
    # Private pytest ancestors are not the installed root-protected public path.
    monkeypatch.setattr(server, "_require_traversable", lambda parent: None)
    original = server._entry_identity
    def root_metadata(info):
        normalized = list(info)
        normalized[4] = normalized[5] = 0
        return original(os.stat_result(normalized))
    monkeypatch.setattr(server, "_entry_identity", root_metadata)
    return path


def start(owner):
    errors = []
    def run():
        try: owner.run()
        except BaseException as exc: errors.append(exc)
    thread = threading.Thread(target=run)
    thread.start()
    return thread, errors


def exchange(path, raw=b'{"action":"status"}\n'):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(str(path))
        client.sendall(raw)
        reply = bytearray()
        while block := client.recv(4097): reply.extend(block)
        assert len(reply) <= lifecycle.MAX_FRAME
        return json.loads(reply)


def test_real_listener_serves_one_status_then_eof_and_removes_only_own_socket(configured, endpoint):
    owner = server.FleetServer(configured.policy)
    assert type(owner.assembly) is assembly.FleetAssembly
    assert stat.S_IMODE(endpoint.stat().st_mode) == 0o666
    assert not owner.listener.get_inheritable()
    assert owner.listener.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN) == 1
    # Kernel socket and filesystem inode are intentionally distinct objects.
    assert os.fstat(owner.listener.fileno()).st_dev != endpoint.stat().st_dev
    thread, errors = start(owner)
    try:
        assert exchange(endpoint) == {"ok": True, "fatal": None, "jobs": [],
            "work": False, "drained": True, "leased": False}
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors
    assert not endpoint.exists() and owner.assembly._closed
    owner.close()


@pytest.mark.parametrize("kind", ["file", "directory", "socket", "symlink", "fifo"])
def test_never_adopts_or_removes_a_preexisting_entry(configured, endpoint, kind):
    held = None
    if kind == "file": endpoint.write_text("preserve")
    elif kind == "directory": endpoint.mkdir()
    elif kind == "socket":
        held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        held.bind(str(endpoint))
    elif kind == "symlink": endpoint.symlink_to(endpoint.parent / "absent")
    else: os.mkfifo(endpoint)
    original = endpoint.lstat()
    try:
        with pytest.raises((OSError, FleetUnavailable)): server.FleetServer(configured.policy)
        assert endpoint.lstat() == original
        with FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) as gate:
            assert gate.status()["drained"]
    finally:
        if held is not None: held.close()


def test_competing_server_cannot_touch_first_admission_or_listener(configured, endpoint):
    with server.FleetServer(configured.policy) as first:
        first.assembly.gate.resume(lambda: None)
        original = endpoint.stat()
        with pytest.raises(FleetUnavailable): server.FleetServer(configured.policy)
        first.check()
        assert endpoint.stat() == original
        assert not first.assembly.gate.status()["drained"]


def test_replaced_endpoint_is_not_unlinked_even_while_all_original_handles_close(configured, endpoint):
    owner = server.FleetServer(configured.policy)
    moved = endpoint.with_name("retained.sock")
    endpoint.rename(moved)
    endpoint.write_text("other owner")
    with pytest.raises(FleetUnavailable): owner.check()
    with pytest.raises(FleetUnavailable): owner.close()
    assert endpoint.read_text() == "other owner" and moved.is_socket()
    assert owner.listener.fileno() == -1 and owner.assembly._closed
    owner.close()


def test_stop_preserves_started_work_without_service_stop_or_label_restore(configured, endpoint):
    owner = server.FleetServer(configured.policy)
    thread, errors = start(owner)
    try:
        assert exchange(endpoint, b'{"action":"drain"}\n')["accepted"]
        assert exchange(endpoint, b'{"action":"work","argv":["/usr/bin/true"]}\n')["accepted"]
        assert owner.assembly.gate.status() == {"drained": True, "leased": True}
        manager = configured.managers[id(owner.assembly.work)]
        calls = len(configured.github.calls)
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors
    assert not manager.stops() and len(configured.github.calls) == calls
    with FleetGate(Path(configured.policy.state_root), owner_uid=os.getuid()) as gate:
        assert gate.status()["drained"]


def test_close_while_serving_requests_stop_but_does_not_race_current_handler(configured, endpoint, monkeypatch):
    owner = server.FleetServer(configured.policy)
    entered, release = threading.Event(), threading.Event()
    original = owner.assembly.handle_connection
    def blocked(connection, **kwargs):
        entered.set()
        assert release.wait(5)
        original(connection, **kwargs)
    monkeypatch.setattr(owner.assembly, "handle_connection", blocked)
    thread, errors = start(owner)
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(5)
        client.connect(str(endpoint))
        client.sendall(b'{"action":"status"}\n')
        try:
            assert entered.wait(5)
            with pytest.raises(FleetUnavailable): owner.run()
            with pytest.raises(FleetUnavailable): owner.close()
            assert not owner.assembly._closed and endpoint.is_socket()
        finally:
            release.set()
            thread.join(timeout=6)
    assert not thread.is_alive() and not errors and owner.assembly._closed


def test_endpoint_drift_during_dispatch_denies_before_ack_and_retains_work(configured, endpoint, monkeypatch):
    owner = server.FleetServer(configured.policy)
    original = owner.assembly.coordinator.dispatch
    moved = endpoint.with_name("retained.sock")
    def changed(peer, request):
        result = original(peer, request)
        if request["action"] == "work":
            endpoint.rename(moved)
            endpoint.write_text("replacement")
        return result
    monkeypatch.setattr(owner.assembly.coordinator, "dispatch", changed)
    thread, errors = start(owner)
    try:
        assert exchange(endpoint, b'{"action":"drain"}\n')["accepted"]
        result = exchange(endpoint, b'{"action":"work","argv":["/usr/bin/true"]}\n')
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and errors
    assert result == {"ok": False, "error": "FleetUnavailable"}
    assert endpoint.read_text() == "replacement" and moved.is_socket()
    assert owner.assembly._closed and not configured.managers[id(owner.assembly.work)].stops()


def test_missing_parent_never_gets_created(configured, endpoint):
    endpoint.parent.rmdir()
    with pytest.raises((OSError, FleetUnavailable)): server.FleetServer(configured.policy)
    assert not endpoint.parent.exists()


@pytest.mark.parametrize("change", ["mode", "entry_fd", "listener", "assembly", "parent"])
def test_observable_custody_changes_fail_closed(configured, endpoint, change):
    owner = server.FleetServer(configured.policy)
    if change == "mode": endpoint.chmod(0o600)
    elif change == "entry_fd": os.set_inheritable(owner._entry_fd, True)
    elif change == "listener": owner.listener = object()
    elif change == "assembly": owner.assembly = object()
    else: endpoint.parent.rename(endpoint.parent.with_name(endpoint.parent.name + "-moved"))
    try:
        with pytest.raises(FleetUnavailable): owner.check()
        assert owner._assembly.coordinator.fatal
        assert owner._assembly.gate.status()["drained"]
    finally:
        try: owner.close()
        except FleetUnavailable: pass
    assert owner._assembly._closed and owner._listener.fileno() == -1


def test_idle_loop_polls_lifetimes_and_fault_stops_serving(configured, endpoint, monkeypatch):
    owner = server.FleetServer(configured.policy)
    polls = []
    original = owner.assembly.poll
    def poll():
        polls.append(True)
        original()
        if len(polls) == 3: raise FleetUnavailable("injected late poll fault")
    monkeypatch.setattr(owner.assembly, "poll", poll)
    thread, errors = start(owner)
    thread.join(timeout=6)
    if thread.is_alive():
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and errors and len(polls) == 3
    assert not endpoint.exists() and owner.assembly._closed


@pytest.mark.parametrize("raw", [b"not json\n", b'{"action":"status","action":"work"}\n',
    b'{"action":"status"}\n{}\n', b"x" * 4097])
def test_bad_requests_do_not_end_server_or_get_a_second_dispatch(configured, endpoint, raw):
    owner = server.FleetServer(configured.policy)
    thread, errors = start(owner)
    try:
        assert exchange(endpoint, raw) == {"ok": False, "error": "ValueError"}
        assert exchange(endpoint)["ok"] is True
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors


@pytest.mark.parametrize("stage", ["bind", "chmod", "listen", "final_check"])
def test_partial_startup_closes_all_original_descriptors(configured, endpoint, monkeypatch, stage):
    before = len(os.listdir("/proc/thread-self/fd"))
    def fail(*a, **k): raise FleetUnavailable("injected construction fault")
    if stage == "bind":
        original = socket.socket.bind
        def bind(subject, path):
            if path == str(endpoint): fail()
            return original(subject, path)
        monkeypatch.setattr(socket.socket, "bind", bind)
    elif stage == "listen": monkeypatch.setattr(socket.socket, stage, fail)
    elif stage == "chmod": monkeypatch.setattr(server.os, "chmod", fail)
    else: monkeypatch.setattr(server.FleetServer, "check", fail)
    with pytest.raises(FleetUnavailable): server.FleetServer(configured.policy)
    assert len(os.listdir("/proc/thread-self/fd")) == before
    assert not endpoint.exists()


def test_no_global_umask_change_and_listener_is_not_live_before_permission_setup(configured, endpoint, monkeypatch):
    def no_umask(*a): pytest.fail("global umask mutation")
    original = os.chmod
    calls = []
    def chmod(path, mode):
        assert str(path).startswith("/proc/thread-self/fd/") and mode == 0o666
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            with pytest.raises(ConnectionRefusedError): client.connect(str(endpoint))
        calls.append((path, mode))
        original(path, mode)
    monkeypatch.setattr(server.os, "umask", no_umask)
    monkeypatch.setattr(server.os, "chmod", chmod)
    with server.FleetServer(configured.policy) as owner: owner.check()
    assert len(calls) == 1


def test_fatal_coordinator_stops_idle_server_without_waiting_for_another_client(configured, endpoint):
    owner = server.FleetServer(configured.policy)
    owner.assembly.coordinator.fatal = "reconcile"
    thread, errors = start(owner)
    thread.join(timeout=1)
    was_alive = thread.is_alive()
    owner.request_stop()
    thread.join(timeout=6)
    assert not was_alive and errors and owner.assembly._closed


def test_unknown_uid_is_denied_without_reading_a_request(configured, endpoint, monkeypatch):
    original = lifecycle.socket_peer
    @contextmanager
    def unknown(connection):
        with original(connection) as peer: yield replace(peer, uid=65533, gid=65533)
    monkeypatch.setattr(lifecycle, "socket_peer", unknown)
    monkeypatch.setattr(lifecycle, "read_request", lambda *a: pytest.fail("unknown UID read a frame"))
    owner = server.FleetServer(configured.policy)
    thread, errors = start(owner)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(5)
            client.connect(str(endpoint))
            assert json.loads(client.recv(4096)) == {"ok": False, "error": "PermissionError"}
            assert client.recv(1) == b""
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors


def test_stalled_frame_is_bounded_and_next_client_still_works(configured, endpoint, monkeypatch):
    monkeypatch.setattr(lifecycle, "FRAME_TIMEOUT", 0.05)
    owner = server.FleetServer(configured.policy)
    thread, errors = start(owner)
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.settimeout(2)
            client.connect(str(endpoint))
            client.sendall(b'{"action":')
            assert json.loads(client.recv(4096)) == {"ok": False, "error": "FleetUnavailable"}
            assert client.recv(1) == b""
        assert exchange(endpoint)["ok"]
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors


def test_known_runner_cannot_drain_but_permission_denial_does_not_kill_server(configured, endpoint, monkeypatch):
    original = lifecycle.socket_peer
    @contextmanager
    def runner(connection):
        with original(connection) as peer: yield replace(peer, uid=configured.policy.roles[0].uid)
    monkeypatch.setattr(lifecycle, "socket_peer", runner)
    owner = server.FleetServer(configured.policy)
    thread, errors = start(owner)
    try:
        assert exchange(endpoint, b'{"action":"drain"}\n') == {"ok": False, "error": "PermissionError"}
        assert exchange(endpoint)["ok"] is True
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors


def test_actual_operator_client_and_server_share_typed_protocol(configured, endpoint, monkeypatch):
    owner = server.FleetServer(configured.policy)
    monkeypatch.setattr(operator, "BROKER_PATH", str(endpoint))
    monkeypatch.setattr(operator, "_context", lambda: None)
    # Only the root endpoint/protection assertion is injected. Client framing,
    # original native pidfd and exact reply/EOF validation remain real.
    original = operator.socket_peer
    @contextmanager
    def root_peer(connection):
        with original(connection) as peer: yield replace(peer, uid=0, gid=0)
    @contextmanager
    def protected_endpoint():
        owner.check()
        yield owner.check
        owner.check()
    monkeypatch.setattr(operator, "socket_peer", root_peer)
    monkeypatch.setattr(operator, "_endpoint", protected_endpoint)
    thread, errors = start(owner)
    try:
        assert operator.operator_request("status")["drained"]
        assert operator.operator_request("drain")["accepted"]
        assert operator.operator_request("work", argv=["/usr/bin/true"])["accepted"]
        with pytest.raises(operator.OperatorRejected): operator.operator_request("resume")
        assert owner.assembly.gate.status() == {"drained": True, "leased": True}
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors
    assert not configured.managers[id(owner.assembly.work)].stops()


def test_lost_entry_custody_on_startup_leaves_stale_socket_for_reconciliation(configured, endpoint, monkeypatch):
    original = os.open
    before = len(os.listdir("/proc/thread-self/fd"))
    def opening(path, flags, *a, **k):
        if path == endpoint.name and flags & os.O_PATH: raise OSError("injected lost entry custody")
        return original(path, flags, *a, **k)
    monkeypatch.setattr(server.os, "open", opening)
    with pytest.raises(OSError): server.FleetServer(configured.policy)
    assert endpoint.is_socket() and len(os.listdir("/proc/thread-self/fd")) == before


def test_failed_unlink_still_closes_assembly_and_preserves_entry(configured, endpoint, monkeypatch):
    owner = server.FleetServer(configured.policy)
    def fail(*a, **k): raise OSError("injected unlink fault")
    monkeypatch.setattr(server.os, "unlink", fail)
    with pytest.raises(FleetUnavailable): owner.close()
    assert endpoint.is_socket() and owner.assembly._closed and owner.listener.fileno() == -1


def test_missing_entry_on_shutdown_is_uncertain_not_a_cleanup_success(configured, endpoint):
    owner = server.FleetServer(configured.policy)
    endpoint.unlink()
    with pytest.raises(FleetUnavailable): owner.close()
    assert owner.assembly._closed and owner.listener.fileno() == -1


def test_public_endpoint_requires_traversable_parent(configured, endpoint, monkeypatch):
    monkeypatch.setattr(server, "_require_traversable", configured.native_traversal)
    endpoint.parent.chmod(0o700)
    with pytest.raises(FleetUnavailable): server.FleetServer(configured.policy)
    assert not endpoint.exists()


def test_bootstrap_custody_denies_before_owner_construction(configured, endpoint, monkeypatch):
    def lost(): raise ValueError("source custody unavailable")
    monkeypatch.setattr(server, "FleetAssembly", lambda *a: pytest.fail("bad source constructed assembly"))
    with pytest.raises(ValueError): server.FleetServer(configured.policy, source_check=lost)
    assert not endpoint.exists()


def test_late_bootstrap_custody_failure_denies_ack_and_preserves_work(configured, endpoint, monkeypatch):
    state = {"valid": True}
    def source_check():
        if not state["valid"]: raise ValueError("lost protected source")
    owner = server.FleetServer(configured.policy, source_check=source_check)
    original = owner.assembly.coordinator.dispatch
    def changed(peer, request):
        result = original(peer, request)
        if request["action"] == "work": state["valid"] = False
        return result
    monkeypatch.setattr(owner.assembly.coordinator, "dispatch", changed)
    thread, errors = start(owner)
    try:
        assert exchange(endpoint, b'{"action":"drain"}\n')["accepted"]
        result = exchange(endpoint, b'{"action":"work","argv":["/usr/bin/true"]}\n')
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and errors
    assert result == {"ok": False, "error": "FleetUnavailable"}
    assert owner.assembly._closed and not configured.managers[id(owner.assembly.work)].stops()


def test_displaced_source_check_is_not_accepted(configured, endpoint):
    with server.FleetServer(configured.policy, source_check=lambda: None) as owner:
        owner._source_check = lambda: None
        with pytest.raises(FleetUnavailable): owner.check()
        assert owner.assembly.coordinator.fatal is not None
        assert owner.assembly._owned_gate.status()["drained"]


@pytest.mark.parametrize("mode", ["term", "int", "source", "install_failure"])
def test_bootstrap_main_composes_real_server_and_restores_signals(configured, endpoint, monkeypatch, capsys, mode):
    import swan_fleet_broker as broker
    events, owners, handlers = [], [], {}
    old = {broker.signal.SIGTERM: object(), broker.signal.SIGINT: object()}
    class Bundle:
        policy_sha256 = "a" * 64
        valid = True
        def __enter__(self): return self
        def __exit__(self, *args): events.append("bundle_closed")
        def check(self):
            events.append("custody")
            if not self.valid: raise broker.BootstrapUnavailable("lost source")
        @contextmanager
        def imports(self):
            yield {"swan_fleet_config": SimpleNamespace(load_policy=load),
                "swan_fleet_server": SimpleNamespace(FleetServer=construct)}
    bundle = Bundle()
    def load(pin):
        assert pin == bundle.policy_sha256 and not owners
        events.append("policy")
        return configured.policy
    def construct(policy, *, source_check):
        assert events == ["policy", "custody"] and source_check == bundle.check
        owner = server.FleetServer(policy, source_check=source_check)
        owners.append(owner)
        return owner
    def install(signum, handler):
        if handler is old[signum]:
            assert owners[0]._closed == (mode != "install_failure")
            # Normal/faulted run() closes first. Failed signal installation
            # restores before the surrounding owner context performs cleanup.
            handlers.pop(signum)
            return None
        if mode == "install_failure" and signum == broker.signal.SIGINT:
            raise OSError("synthetic signal install failure")
        handlers[signum] = handler
        if mode == "source": bundle.valid = False
        elif signum == (broker.signal.SIGTERM if mode == "term" else broker.signal.SIGINT):
            handler(signum, None)
        return old[signum]
    monkeypatch.setattr(broker, "Bundle", lambda: bundle)
    monkeypatch.setattr(broker.sys, "argv", [broker.BROKER_ROOT + "/swan_fleet_broker.py"])
    monkeypatch.setattr(broker.signal, "signal", install)
    assert broker.main() == (0 if mode in {"term", "int"} else 78)
    assert len(owners) == 1 and type(owners[0]) is server.FleetServer
    assert not handlers and owners[0]._closed and owners[0].assembly._closed
    assert not endpoint.exists() and events[-1] == "bundle_closed"
    assert not configured.managers[id(owners[0].assembly.work)].stops()
    captured = capsys.readouterr()
    assert captured.out == ""
    if mode in {"term", "int"}:
        assert captured.err == ""
    else:
        assert json.loads(captured.err) == {
            "ok": False, "error": "BrokerUnavailable", "phase": "server"}


@pytest.mark.parametrize("fault", ["none", "source", "cleanup"])
def test_operator_entry_uses_real_socket_and_preserves_started_work(configured, endpoint, monkeypatch, capsys, fault):
    import swan_fleet_broker as broker
    owner = server.FleetServer(configured.policy)
    state = {"started": False}
    original_dispatch = owner.assembly.coordinator.dispatch
    def dispatch(peer, request):
        result = original_dispatch(peer, request)
        if request["action"] == "work": state["started"] = True
        return result
    monkeypatch.setattr(owner.assembly.coordinator, "dispatch", dispatch)
    # Only installed Bundle/root/path positives are seams. Real client/server,
    # pidfds, bytes, framing, actual coordinator and work EX lease remain used.
    class Bundle:
        def __enter__(self): return self
        def __exit__(self, *args):
            if fault == "cleanup" and state["started"]: raise broker.BootstrapUnavailable("cleanup lost")
        def check(self):
            if fault == "source" and state["started"]: raise broker.BootstrapUnavailable("source lost")
        @contextmanager
        def imports(self): yield {"swan_fleet_operator": operator}
    monkeypatch.setattr(broker, "Bundle", Bundle)
    monkeypatch.setattr(operator, "BROKER_PATH", str(endpoint))
    monkeypatch.setattr(operator, "_context", lambda: None)
    original_peer = operator.socket_peer
    @contextmanager
    def root_peer(connection):
        with original_peer(connection) as peer: yield replace(peer, uid=0, gid=0)
    @contextmanager
    def protected_endpoint():
        owner.check()
        yield owner.check
        owner.check()
    monkeypatch.setattr(operator, "socket_peer", root_peer)
    monkeypatch.setattr(operator, "_endpoint", protected_endpoint)
    thread, errors = start(owner)
    try:
        prefix = [broker.BROKER_ROOT + "/swan_fleet_broker.py", "operator"]
        monkeypatch.setattr(sys, "argv", [*prefix, "drain"])
        assert broker.main() == 0 and json.loads(capsys.readouterr().out)["accepted"]
        monkeypatch.setattr(sys, "argv", [*prefix, "work", "--", "/usr/bin/true"])
        assert broker.main() == (0 if fault == "none" else 78)
        captured = capsys.readouterr()
        if fault == "none": assert json.loads(captured.out)["accepted"] and not captured.err
        else: assert not captured.out and json.loads(captured.err)["request_may_have_run"] is True
        assert state["started"] and owner.assembly.coordinator.work is not None
        assert owner.assembly.gate.status() == {"drained": True, "leased": True}
        assert not configured.managers[id(owner.assembly.work)].stops()
    finally:
        owner.request_stop()
        thread.join(timeout=6)
    assert not thread.is_alive() and not errors
    assert not configured.managers[id(owner.assembly.work)].stops()
