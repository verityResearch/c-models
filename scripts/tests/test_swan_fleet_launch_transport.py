"""Root identity is injected in positive protocol tests; native peers only deny."""

import json
import os
from pathlib import Path
import socket
import struct
import sys
import threading
from types import SimpleNamespace

import pytest

import swan_fleet_identity as identity
import swan_fleet_launch as launch
from test_swan_fleet_launch import launcher, native_fixture, prepare, encoded, digest  # noqa: F401
from test_swan_fleet_runtime import candidate  # noqa: F401
from test_swan_fleet_archive_binding import bound  # noqa: F401
from test_swan_fleet_policy import tree  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux launch peer lifetime")


@pytest.fixture
def transport(monkeypatch):
    """Actual pidfd ownership; root credentials and socket I/O are explicit seams."""
    probe = identity.LinuxIdentityProbe()
    state = SimpleNamespace(now=10.0, cost=0.1, fault=None, sent=[], received=0,
                            chunks=[launch.BROKER_ACK[:9], launch.BROKER_ACK[9:], b""],
                            timeouts=[], fd=None, closed=False, credentials=(os.getpid(), 0, 0),
                            alive=True, changed=False)

    class Connection:
        def __enter__(self): return self
        def __exit__(self, *args): state.closed = True
        def settimeout(self, value): state.timeouts.append(value)
        def connect(self, path):
            assert path == "/run/c-models-fleet/admission.sock"
            state.now += state.cost
            if state.fault == "connect": raise OSError("injected unavailable socket")
        def getsockopt(self, level, option, *args):
            assert level == socket.SOL_SOCKET
            if option == 77:
                if state.fault == "pidfd": raise OSError("SO_PEERPIDFD unavailable")
                state.fd = os.pidfd_open(os.getpid())
                os.set_inheritable(state.fd, True)
                return state.fd
            assert option == socket.SO_PEERCRED
            if state.fault == "credentials": raise OSError("credentials unavailable")
            return struct.pack("iII", *state.credentials)
        def sendall(self, data):
            assert not os.get_inheritable(state.fd)
            state.now += state.cost
            if state.fault == "send": raise OSError("lost send")
            state.sent.append(data)
        def recv(self, count):
            state.received += 1
            state.now += state.cost
            if state.fault == "recv": raise TimeoutError("no reply")
            if state.fault == "no_eof" and not state.chunks: raise TimeoutError("ACK without EOF")
            data = state.chunks.pop(0)
            if len(data) > count:
                state.chunks.insert(0, data[count:])
            return data[:count]

    def descriptor(fd):
        result = probe.pidfd_identity(fd)
        return (result[0], result[1] + 1) if state.changed and state.received else result
    fake_probe = SimpleNamespace(pidfd_identity=descriptor,
        pidfd_pid=lambda fd: probe.pidfd_pid(fd),
        pidfd_alive=lambda fd: state.alive if state.fault != "death_after_ack" or not state.received else False)
    monkeypatch.setattr(identity, "LinuxIdentityProbe", lambda: fake_probe)
    monkeypatch.setattr(socket, "socket", lambda *args: Connection())
    monkeypatch.setattr(launch.time, "monotonic", lambda: state.now)
    try:
        yield state
    finally:
        assert state.closed
        if state.fd is not None:
            with pytest.raises(OSError): os.fstat(state.fd)


@pytest.mark.parametrize("action,role", [("listener-launch", None), ("listener-prepare", "oracle-a")])
def test_exact_root_ack_and_eof_with_one_deadline(transport, action, role):
    launch._broker_handshake(action, role)
    expected = {"action": action}
    if role is not None: expected["role"] = role
    assert transport.sent == [(json.dumps(expected, separators=(",", ":")) + "\n").encode()]
    assert transport.received == 3  # Full ACK does not bypass the EOF read.
    assert all(0 < value <= launch.BROKER_TIMEOUT for value in transport.timeouts)
    assert transport.timeouts == sorted(transport.timeouts, reverse=True)
    assert transport.timeouts[-1] < transport.timeouts[0]


def test_broker_handshake_budget_covers_maple_cold_bootstrap():
    assert launch.BROKER_TIMEOUT >= 90.0


@pytest.mark.parametrize("fault", ["connect", "pidfd", "credentials", "send", "recv", "no_eof", "death_after_ack"])
def test_transport_failures_close_the_original_owned_descriptor(transport, fault):
    transport.fault = fault
    if fault == "no_eof": transport.chunks = [launch.BROKER_ACK]
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")


@pytest.mark.parametrize("credentials", [(123, 1000, 0), (123, 0, 1000), (0, 0, 0), (1, 0, 0)])
def test_wrong_root_peer_is_rejected_before_sending(transport, credentials):
    transport.credentials = credentials
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")
    assert transport.sent == []


@pytest.mark.parametrize("alive", [False, None, 0, 1, "alive"])
def test_unknown_or_dead_peer_is_rejected_before_sending(transport, alive):
    transport.alive = alive
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")
    assert transport.sent == []


@pytest.mark.parametrize("raw", [b"", b'{"ok":false}\n', launch.BROKER_ACK[:-1],
                               launch.BROKER_ACK + b"x", launch.BROKER_ACK * 2,
                               b'{"accepted":true,"ok":true}\n', b"x" * 1000])
def test_non_exact_reply_is_not_an_ack(transport, raw):
    transport.chunks = [raw, b""]
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")


def test_replaced_peer_descriptor_after_ack_is_rejected(transport):
    transport.changed = True
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")


def test_total_deadline_is_not_reset_by_partial_ack(transport):
    transport.cost = 4.0
    transport.chunks = [bytes([value]) for value in launch.BROKER_ACK] + [b""]
    with pytest.raises(launch.LaunchUnavailable, match="deadline"):
        launch._broker_handshake("listener-launch")
    assert transport.received < len(launch.BROKER_ACK)


@pytest.mark.parametrize("action,role", [("work", None), ("listener-launch", "oracle-a"),
                                       ("listener-prepare", None), ("listener-prepare", "../evil")])
def test_invalid_launch_protocol_never_opens_a_socket(monkeypatch, action, role):
    monkeypatch.setattr(socket, "socket", lambda *args: pytest.fail("socket opened"))
    with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake(action, role)


def test_native_unprivileged_socket_cannot_impersonate_root(tmp_path, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("native ordinary-user denial requires a non-root test account")
    path = str(tmp_path / "broker.sock")
    monkeypatch.setattr(launch, "BROKER_PATH", path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(path)
    server.listen(1)
    server.settimeout(5)
    received = []
    errors = []
    def serve():
        try:
            connection, _ = server.accept()
            with connection:
                connection.settimeout(5)
                received.append(connection.recv(4096))
        except Exception as exc:
            errors.append(exc)
    thread = threading.Thread(target=serve)
    thread.start()
    try:
        with pytest.raises(launch.LaunchUnavailable): launch._broker_handshake("listener-launch")
    finally:
        thread.join(timeout=6)
        server.close()
    assert not thread.is_alive() and not errors and received == [b""]


@pytest.mark.parametrize("fault", [None, "active", "substate", "main", "control", "missing"])
def test_root_preparation_is_only_the_actual_start_pre_control_pid(native_fixture, fault):
    f = native_fixture
    f.properties.update(ActiveState="activating", SubState="start-pre", MainPID="0", ControlPID=str(f.process.pid))
    if fault == "active": f.properties["ActiveState"] = "active"
    elif fault == "substate": f.properties["SubState"] = "start"
    elif fault == "main": f.properties["MainPID"] = str(f.process.pid)
    elif fault == "control": f.properties["ControlPID"] = "0"
    elif fault == "missing": del f.properties["ControlPID"]
    if fault is None:
        assert launch._service_binding(f.result.role, f.result.unit_text, f.process, preparing=True) == "a" * 32
    else:
        with pytest.raises(launch.LaunchUnavailable):
            launch._service_binding(f.result.role, f.result.unit_text, f.process, preparing=True)


@pytest.mark.parametrize("mutate", [False, True])
def test_root_preparation_checks_protected_inputs_after_ack(launcher, monkeypatch, mutate):
    prepare(launcher)
    monkeypatch.setattr(os, "getresuid", lambda: (0,) * 3)
    monkeypatch.setattr(os, "getresgid", lambda: (0,) * 3)
    calls = []
    def handshake(action, role):
        calls.append((action, role))
        if mutate:
            Path(launcher.doc["python"]["path"]).write_bytes(b"replaced during handshake")
    monkeypatch.setattr(launch, "_broker_handshake", handshake)
    if mutate:
        with pytest.raises(launch.LaunchUnavailable):
            launch.prepare_service_start(launcher.path, expected_sha256=digest(encoded(launcher.doc)))
    else:
        launch.prepare_service_start(launcher.path, expected_sha256=digest(encoded(launcher.doc)))
    assert calls == [("listener-prepare", launcher.doc["role"])]


def test_non_root_preparation_refuses_before_policy_access(monkeypatch):
    monkeypatch.setattr(os, "getresuid", lambda: (1000,) * 3)
    monkeypatch.setattr(launch, "_prepared", lambda *args: pytest.fail("policy accessed"))
    with pytest.raises(launch.LaunchUnavailable, match="root service"):
        launch.prepare_service_start(Path("/nonexistent/launch.json"), expected_sha256="a" * 64)
