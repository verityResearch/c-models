"""Operator transport: root/custody seams never authorize native deployment."""

from contextlib import contextmanager
from dataclasses import replace
import json
import os
import socket
import stat
import struct
import sys
import threading
from types import SimpleNamespace

import pytest

import swan_fleet_operator as client
import swan_fleet_identity as identity
from test_swan_fleet_coordinator import fleet  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux operator pidfd transport")

ACK = b'{"ok":true,"accepted":true}\n'
STATUS = {"ok": True, "fatal": None, "jobs": [], "work": False, "drained": True, "leased": False}


@pytest.fixture
def transport(monkeypatch):
    """Real pidfds; root credentials, endpoint custody, clock and I/O are seams."""
    state = SimpleNamespace(now=10.0, cost=0.1, sent=[], chunks=[ACK[:9], ACK[9:], b""],
        timeouts=[], fd=None, closed=False, received=0, connections=0, fault=None,
        credentials=(os.getpid(), 0, 0), alive=True, uid=(0, 0, 0), checks=0)
    monkeypatch.setattr(client.os, "getresuid", lambda: state.uid)
    monkeypatch.setattr(client.os, "getresgid", lambda: (0, 0, 0))
    monkeypatch.setattr(client.time, "monotonic", lambda: state.now)

    @contextmanager
    def endpoint():
        def check():
            state.checks += 1
            if state.fault == "path" and state.sent:
                raise OSError("injected replaced endpoint")
        check()
        yield check
        check()
    monkeypatch.setattr(client, "_endpoint", endpoint)

    class Connection:
        family = socket.AF_UNIX
        def __enter__(self): return self
        def __exit__(self, *args): state.closed = True
        def settimeout(self, value): state.timeouts.append(value)
        def connect(self, path):
            assert path == "/run/c-models-fleet/admission.sock"
            state.connections += 1
            state.now += state.cost
            if state.fault == "connect": raise OSError("injected connect failure")
        def getsockopt(self, level, option, *args):
            assert level == socket.SOL_SOCKET
            if option == 77:
                if state.fault == "pidfd": raise OSError("unsupported pidfd")
                state.fd = os.pidfd_open(os.getpid())
                os.set_inheritable(state.fd, True)
                return state.fd
            return struct.pack("iII", *state.credentials)
        def sendall(self, data):
            assert not os.get_inheritable(state.fd)
            state.sent.append(data)
            state.now += state.cost
            if state.fault == "send": raise OSError("partial write")
        def recv(self, count):
            state.received += 1
            state.now += state.cost
            if state.fault == "recv" or not state.chunks: raise TimeoutError("no EOF")
            data = state.chunks.pop(0)
            if len(data) > count: state.chunks.insert(0, data[count:])
            if state.fault == "uid": state.uid = (0, 1000, 0)
            return data[:count]
    monkeypatch.setattr(client.socket, "socket", lambda *args: Connection())
    probe = identity.LinuxIdentityProbe()
    monkeypatch.setattr(client.identity, "LinuxIdentityProbe", lambda: SimpleNamespace(
        pidfd_identity=lambda fd: tuple(x + 1 for x in probe.pidfd_identity(fd))
            if state.fault == "descriptor" and state.received else probe.pidfd_identity(fd),
        pidfd_pid=probe.pidfd_pid,
        pidfd_alive=lambda fd: False if state.fault == "death" and state.received else state.alive))
    yield state
    if state.connections: assert state.closed
    if state.fd is not None:
        with pytest.raises(OSError): os.fstat(state.fd)


@pytest.mark.parametrize("action", ["drain", "resume", "work", "status"])
def test_one_bounded_exchange_preserves_literal_request(transport, action):
    argv = ["/usr/bin/printf", "%s", "$HOME; untouched", "é"] if action == "work" else None
    if action == "status": transport.chunks = [json.dumps(STATUS).encode() + b"\n", b""]
    result = client.operator_request(action, argv=argv)
    expected = {"action": action}
    if argv is not None: expected["argv"] = argv
    assert json.loads(transport.sent[0]) == expected
    assert result == (STATUS if action == "status" else {"ok": True, "accepted": True})
    assert transport.connections == 1 and len(transport.sent) == 1
    assert transport.timeouts == sorted(transport.timeouts, reverse=True)
    assert all(0 < timeout <= client.BROKER_TIMEOUT for timeout in transport.timeouts)


def test_operator_handshake_budget_covers_maple_cold_bootstrap():
    assert client.BROKER_TIMEOUT >= 90.0


@pytest.mark.parametrize("action,argv", [(None, None), ([], None), ("ci-start", None),
    ("listener-prepare", None), ("status", []), ("work", None), ("work", []),
    ("work", ["true"]), ("work", ["/bin/../bin/true"]), ("work", ["/bin/true", ""]),
    ("work", ["/bin/true", "\0"]), ("work", ["/bin/true", "\ud800"]),
    ("work", ["/bin/true", True]), ("work", ["/bin/true"] * 129),
    ("work", ["/bin/true", "é" * 1024]), ("work", ["/bin/true", "\x01" * 1000])])
def test_invalid_request_never_connects(transport, action, argv):
    with pytest.raises(client.OperatorUnavailable) as caught:
        client.operator_request(action, argv=argv)
    assert caught.value.request_may_have_run is False
    assert transport.connections == 0


@pytest.mark.parametrize("fault,uncertain", [("connect", False), ("pidfd", False),
    ("send", True), ("recv", True), ("path", True), ("death", True),
    ("descriptor", True), ("uid", True)])
def test_fault_has_explicit_uncertainty_and_never_retries(transport, fault, uncertain):
    transport.fault = fault
    with pytest.raises(client.OperatorUnavailable) as caught:
        client.operator_request("work", argv=["/bin/true", "secret-argument"])
    assert caught.value.request_may_have_run is uncertain
    assert transport.connections == 1 and len(transport.sent) <= 1
    assert "secret-argument" not in str(caught.value)


@pytest.mark.parametrize("uid", [(1000, 1000, 1000), (1000, 0, 0), (0, 0, 1000)])
def test_all_operator_uids_must_be_root_before_connecting(transport, uid):
    transport.uid = uid
    with pytest.raises(client.OperatorUnavailable): client.operator_request("status")
    assert transport.connections == 0


@pytest.mark.parametrize("credentials", [(os.getpid(), 1000, 0), (os.getpid(), 0, 1000),
    (0, 0, 0), (1, 0, 0)])
def test_wrong_peer_cannot_receive_the_request(transport, credentials):
    transport.credentials = credentials
    with pytest.raises(client.OperatorUnavailable) as caught: client.operator_request("drain")
    assert caught.value.request_may_have_run is False and not transport.sent


@pytest.mark.parametrize("alive", [False, None, 0, 1, "alive"])
def test_ambiguous_liveness_is_not_root_peer_authority(transport, alive):
    transport.alive = alive
    with pytest.raises(client.OperatorUnavailable): client.operator_request("resume")
    assert not transport.sent


@pytest.mark.parametrize("raw", [b"", ACK[:-1], ACK * 2, ACK + b"x", b"x" * 4097,
    b'{"ok":true,"ok":true,"accepted":true}\n', b'{"ok":1,"accepted":true}\n',
    b'{"ok":true,"accepted":1}\n', b'{"ok":true,"accepted":true,"extra":0}\n',
    b'{"ok":false,"error":"unknown-sensitive-message"}\n', b'{"ok":NaN}\n',
    b'[]\n', b'\xff\n', b'{"ok":true,"accepted":true}\n '])
def test_malformed_or_unbounded_response_is_unknown(transport, raw):
    transport.chunks = [raw, b""]
    with pytest.raises(client.OperatorUnavailable) as caught: client.operator_request("drain")
    assert caught.value.request_may_have_run is True
    assert "unknown-sensitive-message" not in str(caught.value)


@pytest.mark.parametrize("code", ["FleetBusy", "FleetUnavailable", "PermissionError", "ValueError"])
def test_broker_rejection_does_not_prove_no_side_effects(transport, code):
    transport.chunks = [json.dumps({"ok": False, "error": code}).encode() + b"\n", b""]
    with pytest.raises(client.OperatorRejected) as caught: client.operator_request("drain")
    assert caught.value.code == code and caught.value.request_may_have_run is True


@pytest.mark.parametrize("key,value", [("ok", 1), ("fatal", 0), ("jobs", ["a", "a"]),
    ("jobs", ["b", "a"]), ("jobs", "a"), ("jobs", ["bad\nname"]),
    ("work", 1), ("drained", None), ("leased", "false"), ("extra", True)])
def test_status_is_exact_typed_observation(transport, key, value):
    transport.chunks = [json.dumps({**STATUS, key: value}).encode() + b"\n", b""]
    with pytest.raises(client.OperatorUnavailable): client.operator_request("status")


def test_one_deadline_covers_partial_reply_and_eof(transport):
    transport.cost = 4.0
    transport.chunks = [bytes([b]) for b in ACK] + [b""]
    with pytest.raises(client.OperatorUnavailable): client.operator_request("resume")
    assert transport.received < len(ACK)


def test_full_ack_without_eof_is_not_success(transport):
    transport.chunks = [ACK]
    with pytest.raises(client.OperatorUnavailable): client.operator_request("drain")


@pytest.mark.parametrize("gid", [(1000, 1000, 1000), (1000, 0, 0), (0, 0, 1000), (0, 1000, 0)])
def test_all_operator_gids_must_be_root(transport, monkeypatch, gid):
    monkeypatch.setattr(client.os, "getresgid", lambda: gid)
    with pytest.raises(client.OperatorUnavailable): client.operator_request("drain")
    assert not transport.connections


def test_non_linux_never_connects(transport, monkeypatch):
    monkeypatch.setattr(client.sys, "platform", "darwin")
    with pytest.raises(client.OperatorUnavailable): client.operator_request("status")
    assert not transport.connections


@pytest.mark.parametrize("late", [False, True])
def test_custody_error_before_send_is_not_an_attempt(transport, monkeypatch, late):
    @contextmanager
    def endpoint():
        if not late: raise OSError("unprotected ancestry")
        def check(): raise OSError("changed endpoint after connect")
        yield check
    monkeypatch.setattr(client, "_endpoint", endpoint)
    with pytest.raises(client.OperatorUnavailable) as caught: client.operator_request("drain")
    assert not caught.value.request_may_have_run and not transport.sent
    assert transport.connections == int(late)


def test_request_is_frozen_before_path_checks(transport, monkeypatch):
    args = ["/bin/true"]
    @contextmanager
    def endpoint():
        args[:] = ["/bin/false"]
        yield lambda: None
    monkeypatch.setattr(client, "_endpoint", endpoint)
    client.operator_request("work", argv=args)
    assert json.loads(transport.sent[0])["argv"] == ["/bin/true"]


@pytest.mark.parametrize("point,uncertain", [(1, False), (2, False), (3, True), (4, True)])
def test_source_custody_required_through_final_return(transport, point, uncertain):
    calls = []
    def check():
        calls.append(len(transport.sent))
        if len(calls) == point: raise ValueError("secret source failure")
    with pytest.raises(client.OperatorUnavailable) as caught:
        client.operator_request("drain", source_check=check)
    assert caught.value.request_may_have_run is uncertain
    assert len(transport.sent) == int(uncertain)
    assert len(calls) == point


def test_source_check_latency_uses_original_budget(transport):
    def delayed(): transport.now += client.BROKER_TIMEOUT + 1
    with pytest.raises(client.OperatorUnavailable) as caught:
        client.operator_request("drain", source_check=delayed)
    assert not caught.value.request_may_have_run and not transport.connections


@pytest.mark.parametrize("point", ["before-connect", "after-path"])
def test_deadline_includes_path_custody(transport, monkeypatch, point):
    @contextmanager
    def endpoint():
        if point == "before-connect": transport.now += client.BROKER_TIMEOUT + 1
        yield lambda: None
        if point == "after-path": transport.now += client.BROKER_TIMEOUT + 1
    monkeypatch.setattr(client, "_endpoint", endpoint)
    with pytest.raises(client.OperatorUnavailable) as caught: client.operator_request("resume")
    assert caught.value.request_may_have_run == (point == "after-path")


@pytest.mark.parametrize("key,value", [("st_uid", 1000), ("st_gid", 1000), ("st_nlink", 2),
    ("st_mode", stat.S_IFSOCK | 0o664), ("st_mode", stat.S_IFSOCK | 0o777),
    ("st_mode", stat.S_IFREG | 0o600), ("st_mode", stat.S_IFLNK | 0o600)])
def test_socket_type_permissions_and_custody_are_mandatory(key, value):
    fields = dict(st_dev=1, st_ino=2, st_mode=stat.S_IFSOCK | 0o600,
        st_uid=0, st_gid=0, st_nlink=1, st_ctime_ns=1234)
    fields[key] = value
    with pytest.raises(client.FleetUnavailable): client._socket_stamp(SimpleNamespace(**fields))


@pytest.fixture
def endpoint_tree(tmp_path, monkeypatch):
    """Real directory/socket descriptors; ancestor custody and root owner are seams."""
    path = tmp_path / "admission.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    path.chmod(0o600)
    monkeypatch.setattr(client, "BROKER_PATH", str(path))
    descriptors = []
    @contextmanager
    def anchored(directory, kind):
        assert directory == str(path.parent) and kind == "directory"
        parent = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
        descriptors.append(parent)
        try: yield parent
        finally: os.close(parent)
    monkeypatch.setattr(client.protected, "_anchored", anchored)
    stamp = client._socket_stamp
    def root_stamp(info):
        return stamp(SimpleNamespace(**{key: 0 if key in {"st_uid", "st_gid"} else getattr(info, key)
            for key in ("st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_ctime_ns")}))
    monkeypatch.setattr(client, "_socket_stamp", root_stamp)
    native_open = os.open
    def track(name, flags, *args, **kwargs):
        fd = native_open(name, flags, *args, **kwargs)
        if flags & os.O_PATH:
            assert flags & os.O_NOFOLLOW and not os.get_inheritable(fd)
            descriptors.append(fd)
        return fd
    monkeypatch.setattr(client.os, "open", track)
    yield path
    server.close()
    for descriptor in descriptors:
        with pytest.raises(OSError): os.fstat(descriptor)


def test_actual_socket_descriptor_retained_until_final_check(endpoint_tree):
    with client._endpoint() as check:
        check()
        check()


@pytest.mark.parametrize("fault", ["replace", "unlink", "permissions"])
def test_actual_socket_drift_denies_and_closes_owned_handles(endpoint_tree, fault):
    path = endpoint_tree
    replacement = None
    try:
        with pytest.raises(client.FleetUnavailable):
            with client._endpoint() as check:
                if fault == "replace":
                    path.rename(path.with_suffix(".old"))
                    replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                    replacement.bind(str(path))
                    path.chmod(0o600)
                elif fault == "unlink": path.unlink()
                else: path.chmod(0o666)  # Even another allowed mode is changed custody.
                check()
    finally:
        if replacement is not None: replacement.close()


@pytest.mark.parametrize("kind", ["link", "file"])
def test_nonsocket_path_is_never_followed(endpoint_tree, kind):
    path = endpoint_tree
    path.rename(path.with_suffix(".old"))
    if kind == "link": path.symlink_to(path.with_suffix(".old"))
    else: path.write_bytes(b"not a socket")
    with pytest.raises(client.FleetUnavailable):
        with client._endpoint(): pytest.fail("nonsocket endpoint accepted")


def test_worktree_native_context_refuses_without_creating_state(tmp_path, monkeypatch):
    if os.getuid() == 0: pytest.skip("ordinary-user native refusal")
    path = tmp_path / "does-not-exist.sock"
    monkeypatch.setattr(client, "BROKER_PATH", str(path))
    with pytest.raises(client.OperatorUnavailable) as caught: client.operator_request("status")
    assert caught.value.request_may_have_run is False and not path.exists()


def test_actual_unprivileged_broker_cannot_receive_work_arguments(tmp_path, monkeypatch):
    if os.getuid() == 0: pytest.skip("ordinary-user native peer refusal")
    path = str(tmp_path / "untrusted.sock")
    monkeypatch.setattr(client, "BROKER_PATH", path)
    monkeypatch.setattr(client.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(client.os, "getresgid", lambda: (0, 0, 0))
    @contextmanager
    def endpoint(): yield lambda: None  # Caller/path injected, peer identity is native.
    monkeypatch.setattr(client, "_endpoint", endpoint)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    server.settimeout(5)
    received, errors = [], []
    def serve():
        try:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(5)
                received.append(connection.recv(4096))
        except BaseException as exc: errors.append(exc)
    worker = threading.Thread(target=serve)
    worker.start()
    try:
        with pytest.raises(client.OperatorUnavailable) as caught:
            client.operator_request("work", argv=["/bin/true", "not-disclosed"])
        assert caught.value.request_may_have_run is False
    finally:
        worker.join(timeout=6)
        server.close()
    assert not worker.is_alive() and not errors and received == [b""]


@pytest.mark.parametrize("lost", [False, True])
def test_real_socket_work_ack_or_loss_preserves_coordinator_lease(fleet, tmp_path, monkeypatch, lost):
    coordinator, gate, host, *_ = fleet
    path = str(tmp_path / "admission.sock")
    monkeypatch.setattr(client, "BROKER_PATH", path)
    monkeypatch.setattr(client.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(client.os, "getresgid", lambda: (0, 0, 0))
    @contextmanager
    def endpoint(): yield lambda: None  # Explicit native path-custody seam.
    monkeypatch.setattr(client, "_endpoint", endpoint)
    original_peer = client.socket_peer
    @contextmanager
    def root_peer(connection):
        with original_peer(connection) as peer: yield replace(peer, uid=0, gid=0)
    monkeypatch.setattr(client, "socket_peer", root_peer)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    server.settimeout(5)
    errors = []
    def serve():
        try:
            connection, _ = server.accept()
            with connection:
                if lost:
                    from swan_fleet_coordinator import read_request, socket_peer
                    with socket_peer(connection) as peer:
                        coordinator.dispatch(peer, read_request(connection))
                else: coordinator.handle_connection(connection)
        except BaseException as exc: errors.append(exc)
    worker = threading.Thread(target=serve)
    worker.start()
    try:
        if lost:
            with pytest.raises(client.OperatorUnavailable) as caught:
                client.operator_request("work", argv=["/bin/true"])
            assert caught.value.request_may_have_run is True
        else: assert client.operator_request("work", argv=["/bin/true"]) == {"ok": True, "accepted": True}
    finally:
        worker.join(timeout=6)
        server.close()
    assert not worker.is_alive() and not errors
    assert coordinator.work is not None and not host.work.closed
    assert gate.status() == {"drained": True, "leased": True}
    assert host.calls.count(("launch", ("/bin/true",))) == 1
