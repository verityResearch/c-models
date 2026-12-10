"""Real Unix framing/FDs; positive protected root/service identities are injected."""

from contextlib import ExitStack, contextmanager
from dataclasses import replace
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

import swan_fleet_docker as docker
from swan_fleet_coordinator import socket_peer
from swan_fleet_gate import FleetBusy, FleetUnavailable
from swan_fleet_identity import ExecutableIdentity, LinuxIdentityProbe, ProcessIdentity, ServiceIdentity, _executable


BOOT = "00000000-2e70-4341-8e4e-8b67b2adbaa3"
ERRORS = (FleetUnavailable, ValueError, RecursionError, http.client.HTTPException)
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux native fleet prerequisite")


def policy(path="/run/cm-role/docker.sock"):
    return docker.DockerPolicy(path, 0, "cm-role.service", "/cm.slice/cm-role.service",
                               "/usr/bin/dockerd", "a" * 64, BOOT, "reviewed-engine-id",
                               "29.1.3", "/var/lib/cm-role/data")


def sample(containers=None):
    containers = [] if containers is None else containers
    return [
        {"Version": "29.1.3", "Os": "linux", "Arch": "amd64",
         "ApiVersion": "1.52", "MinAPIVersion": "1.44"},
        {"ID": "reviewed-engine-id", "ServerVersion": "29.1.3",
         "DockerRootDir": "/var/lib/cm-role/data", "OSType": "linux", "Architecture": "x86_64",
         "CgroupDriver": "systemd", "CgroupVersion": "2", "Driver": "overlayfs",
         "DriverStatus": [["driver-type", "io.containerd.snapshotter.v1"]],
         "Containers": len(containers)},
        {"Id": docker.APPROVED_IMAGE, "Os": "linux", "Architecture": "amd64",
         "Descriptor": {"digest": docker.APPROVED_IMAGE,
                        "mediaType": "application/vnd.oci.image.manifest.v1+json", "size": 752}},
        containers,
    ]


def container(state="exited", ident="b"):
    return {"Id": ident * 64, "State": state, "ImageID": docker.APPROVED_IMAGE}


def response(value, *, chunked=False):
    body = json.dumps(value).encode()
    headers = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
    if chunked:
        # Split across JSON tokens; the parser must not depend on one chunk.
        pieces = [body[i:i + 7] for i in range(0, len(body), 7)]
        return headers + b"Transfer-Encoding: chunked\r\n\r\n" + b"".join(
            f"{len(piece):x}\r\n".encode() + piece + b"\r\n" for piece in pieces) + b"0\r\n\r\n"
    return headers + f"Content-Length: {len(body)}\r\n\r\n".encode() + body


@contextmanager
def server(tmp_path, responses):
    path = str(tmp_path / "engine.sock")
    requests, errors = [], []
    stopped = threading.Event()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
        listener.bind(path)
        listener.listen()
        listener.settimeout(0.02)

        def run():
            for output in responses:
                while not stopped.is_set():
                    try:
                        connection, _ = listener.accept()
                        break
                    except TimeoutError:
                        continue
                    except OSError:
                        return
                else:
                    return
                with connection:
                    connection.settimeout(1)
                    try:
                        request = b""
                        while b"\r\n\r\n" not in request and len(request) <= 4096:
                            block = connection.recv(1024)
                            if not block:
                                break
                            request += block
                        requests.append(request)
                        if callable(output):
                            output(connection)
                        else:
                            connection.sendall(output)
                    except (BrokenPipeError, ConnectionResetError):
                        pass  # Explicit denial tests may close without reading.
                    except Exception as exc:
                        errors.append(exc)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            yield path, requests
        finally:
            stopped.set()
            worker.join(2)
            assert not worker.is_alive()
            assert not errors


class Probe(LinuxIdentityProbe):
    def __init__(self):
        self.process_value = ProcessIdentity(os.getpid(), os.getppid(), 37, (0, 0, 0, 0),
            (0, 0, 0, 0), "/cm.slice/cm-role.service", ExecutableIdentity("/usr/bin/dockerd", 1, 2, 3, 4, 5))
        self.service_value = ServiceIdentity("cm-role.service", "loaded", "active",
            "/cm.slice/cm-role.service", "c" * 32, os.getpid())
        self.digest = "a" * 64
        self.boot = BOOT

    def process(self, pid):
        assert pid == os.getpid()
        return self.process_value

    def service(self, unit):
        assert unit == "cm-role.service"
        return self.service_value

    def worker_digest(self, pid, expected):
        assert pid == os.getpid()
        return self.digest

    def boot_id(self):
        return self.boot


@pytest.fixture
def native_seams(monkeypatch):
    """Only root/service metadata injected; sockets, path bindings and pidfds real."""
    probe = Probe()
    peers = []
    monkeypatch.setattr(docker, "_require_root", lambda: None)
    monkeypatch.setattr(docker, "LinuxIdentityProbe", lambda: probe)
    monkeypatch.setattr(docker, "_daemon_digest", lambda pid, expected: probe.digest)
    monkeypatch.setattr(docker, "_metadata", lambda fd, gid:
                        docker._stamp(os.fstat(fd), endpoint=gid is not None))

    @contextmanager
    def privileged_peer(connection):
        with socket_peer(connection) as original:
            peer = replace(original, uid=0, gid=0)
            peers.append(peer)
            yield peer

    monkeypatch.setattr(docker, "socket_peer", privileged_peer)
    return probe, peers


@pytest.mark.parametrize("chunked", [False, True])
def test_actual_unix_double_census(tmp_path, native_seams, chunked):
    with server(tmp_path, [response(value, chunked=chunked) for value in sample() * 2]) as (path, requests):
        observed = docker.observe_daemon(policy(path))
    assert observed.containers == ()
    assert observed.authority == "daemon_api_observation_not_readiness"
    assert observed.pid == os.getpid() and observed.starttime == 37
    assert observed.invocation_id == "c" * 32
    assert observed.image_id == docker.APPROVED_IMAGE
    assert [request.split(b" ")[1].decode() for request in requests] == [
        "/v1.52/" + endpoint for endpoint in docker._ENDPOINTS] * 2
    assert all(request.startswith(b"GET ") and b"Connection: close\r\n" in request for request in requests)
    for peer in native_seams[1]:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


@pytest.fixture
def retained_session(tmp_path, native_seams):
    """Retain eight actual API peer pidfds after the complete double census."""
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, _requests):
        with ExitStack() as stack:
            session = docker._DaemonSession(policy(path), stack, time.monotonic() + 5)
            session.sample()
            session.sample()
            yield session
    for peer in native_seams[1]:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


def test_retained_peers_share_only_current_service_and_digest_observations(
        retained_session, native_seams, monkeypatch):
    session, (probe, _peers) = retained_session, native_seams
    services, digests = [], []
    def service(unit):
        services.append(unit)
        return probe.service_value
    def digest(pid, expected):
        digests.append((pid, expected))
        return probe.digest
    monkeypatch.setattr(probe, "service", service)
    monkeypatch.setattr(docker, "_daemon_digest", digest)
    for boundary in (1, 2):
        session.check()
        assert len(services) == 2 * boundary
        assert len(digests) == boundary
    assert len(session.identity.peers) == 8


@pytest.mark.parametrize("phase", ["before", "after_digest"])
@pytest.mark.parametrize("fault", ["pid", "identity", "dead", "unknown_liveness"])
def test_retained_inner_peer_refuses_lifetime_drift(
        retained_session, native_seams, monkeypatch, phase, fault):
    session, (probe, _peers) = retained_session, native_seams
    target = session.identity.peers[3].pidfd
    changed = [phase == "before"]
    method = {"pid": "pidfd_pid", "identity": "pidfd_identity"}.get(fault, "pidfd_alive")
    original = getattr(probe, method)
    def observed(fd):
        value = original(fd)
        if fd != target or not changed[0]:
            return value
        return {"pid": os.getpid() + 1, "identity": (-1, -1),
                "dead": False, "unknown_liveness": 1}[fault]
    def digest(pid, expected):
        changed[0] = True
        return probe.digest
    monkeypatch.setattr(probe, method, observed)
    monkeypatch.setattr(docker, "_daemon_digest", digest)
    with pytest.raises(FleetUnavailable):
        session.check()


@pytest.mark.parametrize("field,value", [("uid", 1000), ("gid", 1000), ("pid", 1)])
def test_retained_inner_peer_requires_original_root_daemon(retained_session, field, value):
    peers = retained_session.identity.peers
    peers[3] = replace(peers[3], **{field: value})
    with pytest.raises(FleetUnavailable):
        retained_session.check()


@pytest.mark.parametrize("fault", ["service", "mainpid", "process", "executable", "boot",
                                  "digest", "deadline", "socket", "peers", "original"])
def test_retained_boundary_refuses_drift_during_digest(
        retained_session, native_seams, monkeypatch, fault):
    session, (probe, _peers) = retained_session, native_seams
    def digest(pid, expected):
        if fault == "service":
            probe.service_value = replace(probe.service_value, invocation_id="d" * 32)
        elif fault == "mainpid":
            probe.service_value = replace(probe.service_value, main_pid=1)
        elif fault == "process":
            probe.process_value = replace(probe.process_value, starttime=38)
        elif fault == "executable":
            probe.process_value = replace(probe.process_value,
                executable=replace(probe.process_value.executable, ino=99))
        elif fault == "boot":
            probe.boot = "changed"
        elif fault == "digest":
            return "0" * 64
        elif fault == "deadline":
            session.deadline = time.monotonic() - 1
        elif fault == "socket":
            path = Path(session.policy.socket)
            path.rename(path.with_name("preserved.sock"))
        elif fault == "peers":
            session.identity.peers.pop(3)
        else:
            session.identity.original = None
        return probe.digest
    monkeypatch.setattr(docker, "_daemon_digest", digest)
    with pytest.raises(FleetUnavailable):
        session.check()


def test_retained_service_observation_follows_final_peer_checks(
        retained_session, native_seams, monkeypatch):
    session, (probe, _peers) = retained_session, native_seams
    target, hashed = session.identity.peers[3].pidfd, []
    original = probe.pidfd_alive
    def alive(fd):
        value = original(fd)
        if fd == target and hashed:
            probe.service_value = replace(probe.service_value, invocation_id="d" * 32)
        return value
    def digest(pid, expected):
        hashed.append(True)
        return probe.digest
    monkeypatch.setattr(probe, "pidfd_alive", alive)
    monkeypatch.setattr(docker, "_daemon_digest", digest)
    with pytest.raises(FleetUnavailable):
        session.check()


def test_retained_boundary_requires_existing_original(retained_session):
    retained_session.identity.original = None
    with pytest.raises(FleetUnavailable):
        retained_session.check()


def test_retained_boundary_preserves_subclass_identity_checks(retained_session):
    session = retained_session
    calls = []
    class AlternateIdentity(docker._DaemonIdentity):
        def check(self, peer, *, digest=False):
            calls.append((peer, digest))
            super().check(peer, digest=digest)
    alternate = AlternateIdentity(session.policy)
    alternate.original = session.identity.original
    alternate.peers = session.identity.peers
    session.identity = alternate
    session.check()
    assert calls == [(peer, index == 7) for index, peer in enumerate(alternate.peers)]


@pytest.mark.parametrize("state", sorted(docker._STATES))
def test_every_container_state_blocks_empty(tmp_path, native_seams, state):
    values = sample([container(state)])
    with server(tmp_path, [response(value) for value in values * 2]) as (path, _):
        with pytest.raises(FleetBusy, match="residue"):
            docker.require_empty_daemon(policy(path))


def test_empty_prerequisite_returns_exact_none(tmp_path, native_seams):
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, _):
        assert docker.require_empty_daemon(policy(path)) is None


@pytest.mark.parametrize("index,key,value", [
    (0, "Version", "29.1.2"), (0, "Os", "windows"), (0, "Arch", "arm64"),
    (0, "ApiVersion", "1.51"), (0, "MinAPIVersion", "1.53"),
    (0, "ApiVersion", None), (0, "ApiVersion", 1.52), (0, "MinAPIVersion", True),
    (1, "ID", "wrong-instance"), (1, "ServerVersion", "29.2.0"),
    (1, "DockerRootDir", "/var/lib/docker"), (1, "OSType", "windows"),
    (1, "Architecture", "aarch64"), (1, "CgroupDriver", "cgroupfs"),
    (1, "CgroupVersion", 2), (1, "Driver", "overlay2"), (1, "DriverStatus", []),
    (1, "Containers", True), (1, "Containers", -1), (1, "Containers", 1),
    (2, "Id", "sha256:" + "d" * 64), (2, "Id", "cmodels-strict-c-verifier:ubuntu24"),
    (2, "Os", "windows"), (2, "Architecture", "arm64"),
])
def test_identity_response_refusals(index, key, value):
    values = sample()
    values[index][key] = value
    with pytest.raises(FleetUnavailable):
        docker._api_sample(policy(), values)


@pytest.mark.parametrize("index,key", [(i, key) for i, obj in enumerate(sample()[:3]) for key in obj])
def test_every_required_identity_field_is_required(index, key):
    values = sample()
    del values[index][key]
    with pytest.raises(FleetUnavailable):
        docker._api_sample(policy(), values)


@pytest.mark.parametrize("mutation", ["null", "object", "duplicate", "id", "state", "image", "too-many"])
def test_bad_census_is_unknown_not_empty(mutation):
    rows = [container()]
    if mutation == "null":
        rows = None
    elif mutation == "object":
        rows = {}
    elif mutation == "duplicate":
        rows *= 2
    elif mutation == "too-many":
        rows *= docker._CONTAINERS + 1
    else:
        rows[0][{"id": "Id", "state": "State", "image": "ImageID"}[mutation]] = "unknown"
    values = sample()
    values[1]["Containers"] = len(rows) if rows is not None else 0
    values[3] = rows
    with pytest.raises(FleetUnavailable):
        docker._api_sample(policy(), values)


def test_census_order_is_not_identity():
    rows = [container("running", "e"), container("created", "d")]
    assert docker._api_sample(policy(), sample(rows)) == docker._api_sample(policy(), sample(rows[::-1]))


@pytest.mark.parametrize("state", ["created", "exited"])
def test_second_census_change_is_unavailable(tmp_path, native_seams, state):
    with server(tmp_path, [response(value) for value in sample() + sample([container(state)])]) as (path, _):
        with pytest.raises(FleetUnavailable, match="census changed"):
            docker.observe_daemon(policy(path))


@pytest.mark.parametrize("wire", [
    b"", b"HTTP/1.1 200 OK\nContent-Length: 2\n\n[]",
    b"HTTP/1.1 500 Bad\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n[]",
    response([]) + b"[]", response([])[:-1],
    response([]).replace(b"Content-Length: 2", b"Content-Length: 3"),
    response([]).replace(b"Content-Length: 2", b"Content-Length: -2"),
    response([]).replace(b"Content-Length: 2", b"Content-Length: 999999999"),
    response([]).replace(b"Content-Length: 2", b"Content-Length: 2\r\ncontent-length: 2"),
    response([]).replace(b"Content-Length: 2", b"Transfer-Encoding: chunked\r\nContent-Length: 2"),
    response([]).replace(b"Content-Length: 2\r\n", b""),
    response([]).replace(b"Content-Length: 2", b"Transfer-Encoding: gzip"),
    response([]).replace(b"Content-Type:", b" Content-Type:"),
    response([]).replace(b"application/json", b"text/html"),
    response([]).replace(b"Content-Length:", b"Content-Encoding: gzip\r\nContent-Length:"),
    response([], chunked=True)[:-2], response([], chunked=True)[:-5],
    response([], chunked=True).replace(b"2\r\n[]\r\n", b"2\r\n[]xx"),
    response([], chunked=True).replace(b"2\r\n[]\r\n", b"-2\r\n[]\r\n"),
    response([], chunked=True).replace(b"2\r\n[]\r\n", b"100000000\r\n[]\r\n"),
    response([], chunked=True).replace(b"0\r\n\r\n", b"0\r\nx: y\r\n\r\n"),
])
def test_invalid_http_never_becomes_empty(wire):
    with pytest.raises(ERRORS):
        docker._decode(wire)


@pytest.mark.parametrize("body", [b'{"x":0,"x":1}', b'[{"x":0,"x":1}]', b"NaN", b"Infinity",
    b"-Infinity", b"1e999", b"[] []", b"\xff", b"[" * 65 + b"]" * 65],
    ids=["duplicate", "nested-duplicate", "nan", "inf", "negative-inf", "overflow",
         "trailing", "invalid-utf8", "excess-depth"])
def test_invalid_json(body):
    wire = b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n" + (
        f"Content-Length: {len(body)}\r\n\r\n".encode()) + body
    with pytest.raises(ERRORS):
        docker._decode(wire)


def test_body_and_wire_bounds(monkeypatch):
    monkeypatch.setattr(docker, "_BODY_BYTES", 8)
    for chunked in (False, True):
        with pytest.raises(FleetUnavailable):
            docker._decode(response("too much data", chunked=chunked))
    monkeypatch.setattr(docker, "_WIRE_BYTES", 16)
    with pytest.raises(FleetUnavailable):
        docker._decode(response([]))


def test_slow_socket_uses_one_deadline(tmp_path, monkeypatch):
    def drip(connection):
        for block in (b"H", b"T", b"T", b"P"):
            connection.sendall(block)
            time.sleep(0.03)
    with server(tmp_path, [drip]) as (path, _):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(path)
            started = time.monotonic()
            with pytest.raises((TimeoutError, FleetUnavailable)):
                docker._read_json(connection, "info", started + 0.06)
            assert time.monotonic() - started < 0.5


@pytest.mark.parametrize("endpoint", ["containers/json", "containers/json?all=1&limit=1",
    "containers/json?all=1&filters={}", "containers/create", "../info", "http://host/info", "info\r\nX:1"])
def test_only_fixed_get_endpoints(endpoint):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        with pytest.raises(FleetUnavailable, match="endpoint"):
            docker._read_json(connection, endpoint, time.monotonic() + 1)


@pytest.mark.parametrize("field,value", [
    ("socket", "/run/../docker.sock"), ("socket", "tcp://host:2375"),
    ("socket", "/run/" + "x" * 108), ("socket_gid", True), ("socket_gid", -1),
    ("socket_gid", 2**32 - 1), ("socket_gid", 2**32),
    ("unit", "evil.service\nOther=x"), ("executable_sha256", "latest"),
    ("engine_id", ""), ("engine_version", "latest"), ("boot_id", "0" * 36),
])
def test_policy_refused_before_socket_use(monkeypatch, field, value):
    def unexpected():
        pytest.fail("invalid policy reached the host privilege check")

    monkeypatch.setattr(docker, "_require_root", unexpected)
    with pytest.raises((FleetUnavailable, ValueError)):
        docker.observe_daemon(replace(policy(), **{field: value}))


@pytest.mark.parametrize("change", ["boot", "digest", "uid", "gid", "cgroup", "executable",
    "mainpid", "invocation", "inactive", "dead", "unknown-liveness", "wrong-pidfd"])
def test_native_identity_refusals(tmp_path, native_seams, monkeypatch, change):
    probe, peers = native_seams
    if change in {"boot", "digest"}:
        setattr(probe, change, "wrong")
    elif change in {"uid", "gid", "cgroup", "executable"}:
        fields = {"uid": {"uids": (1000,) * 4}, "gid": {"gids": (1000,) * 4},
                  "cgroup": {"cgroup": "/other.service"}, "executable": {
                      "executable": replace(probe.process_value.executable, path="/usr/bin/proxy")}}
        probe.process_value = replace(probe.process_value, **fields[change])
    elif change in {"mainpid", "invocation", "inactive"}:
        fields = {"mainpid": {"main_pid": 1}, "invocation": {"invocation_id": "0" * 32},
                  "inactive": {"active_state": "inactive"}}
        probe.service_value = replace(probe.service_value, **fields[change])
    elif change == "wrong-pidfd":
        monkeypatch.setattr(probe, "pidfd_pid", lambda fd: os.getpid() + 1)
    else:
        monkeypatch.setattr(probe, "pidfd_alive", lambda fd: False if change == "dead" else 1)
    with server(tmp_path, [response({})]) as (path, _):
        with pytest.raises(FleetUnavailable):
            docker.observe_daemon(policy(path))
    for peer in peers:
        with pytest.raises(OSError):
            os.fstat(peer.pidfd)


def test_live_daemon_identity_change_during_response(tmp_path, native_seams):
    probe, _peers = native_seams
    def changed(connection):
        connection.sendall(response(sample()[0]))
        probe.service_value = replace(probe.service_value, invocation_id="d" * 32)
    with server(tmp_path, [changed]) as (path, _):
        with pytest.raises(FleetUnavailable, match="changed"):
            docker.observe_daemon(policy(path))


def test_socket_replacement_during_response(tmp_path, native_seams):
    def changed(connection):
        Path(tmp_path / "engine.sock").rename(tmp_path / "preserved.sock")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as replacement:
            replacement.bind(str(tmp_path / "engine.sock"))
            connection.sendall(response(sample()[0]))
    with server(tmp_path, [changed]) as (path, _):
        with pytest.raises(FleetUnavailable, match="binding changed"):
            docker.observe_daemon(policy(path))


def test_native_nonroot_context_is_not_eligible():
    if os.geteuid() == 0:
        pytest.skip("native non-root refusal requires an ordinary user")
    with pytest.raises(FleetUnavailable, match="privileged"):
        docker._require_root()


def test_json_depth_ignores_escaped_string_contents():
    value = {"brackets": '[{\\\"' * 100, "float": 1.5}
    assert docker._decode(response(value)) == value
    assert docker._json(b"[" * 64 + b"]" * 64)


def test_identity_without_root_peer_is_denied(tmp_path, native_seams, monkeypatch):
    if os.geteuid() == 0:
        pytest.skip("native non-root peer case requires an ordinary user")
    monkeypatch.setattr(docker, "socket_peer", socket_peer)
    with server(tmp_path, [response(sample()[0])]) as (path, requests):
        with pytest.raises(FleetUnavailable, match="root lifetime"):
            docker.observe_daemon(policy(path))
    assert not requests or requests == [b""]


def test_environment_cannot_change_endpoint(tmp_path, native_seams, monkeypatch):
    monkeypatch.setenv("DOCKER_HOST", "tcp://untrusted.example:2375")
    monkeypatch.setenv("DOCKER_CONTEXT", "other")
    monkeypatch.setenv("DOCKER_API_VERSION", "1.12")
    monkeypatch.setenv("HTTP_PROXY", "http://untrusted.example")
    with server(tmp_path, [response(value) for value in sample() * 2]) as (path, requests):
        docker.observe_daemon(policy(path))
    assert len(requests) == 8


def test_whole_observation_deadline_is_not_reset(tmp_path, native_seams, monkeypatch):
    monkeypatch.setattr(docker, "_SECONDS", 0.06)
    def slow(connection):
        time.sleep(0.035)
        connection.sendall(response(sample()[0]))
    with server(tmp_path, [slow, slow]) as (path, _):
        with pytest.raises(FleetUnavailable):
            docker.observe_daemon(policy(path))


def test_socket_byte_limit_is_enforced_before_eof(tmp_path, monkeypatch):
    monkeypatch.setattr(docker, "_WIRE_BYTES", 64)
    with server(tmp_path, [b"x" * 1024]) as (path, _):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.connect(path)
            with pytest.raises(FleetUnavailable, match="wire bound"):
                docker._read_json(connection, "info", time.monotonic() + 1)


def test_expired_deadline_does_not_send(tmp_path):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        with pytest.raises(FleetUnavailable, match="deadline"):
            docker._read_json(connection, "info", time.monotonic() - 1)


@pytest.mark.parametrize("gid", [0, 1001])
@pytest.mark.parametrize("endpoint", [False, True])
@pytest.mark.parametrize("change", ["valid", "uid", "mode", "type", "acl", "acl-error", "changed"])
def test_metadata_boundary(tmp_path, monkeypatch, gid, endpoint, change):
    target = tmp_path / "metadata-fixture"
    target.mkdir()
    fd = os.open(target, os.O_RDONLY | os.O_DIRECTORY)
    actual_fstat = os.fstat
    root = SimpleNamespace(st_dev=1, st_ino=2, st_uid=0, st_gid=gid, st_nlink=1,
                           st_ctime_ns=123, st_mode=(stat.S_IFSOCK | 0o660) if endpoint
                           else (stat.S_IFDIR | 0o755))
    if change == "uid":
        root.st_uid = 1000
    elif change == "mode":
        root.st_mode |= 0o002
    elif change == "type":
        root.st_mode = stat.S_IFREG | 0o660
    reads = 0
    def metadata(number):
        nonlocal reads
        if number != fd:
            return actual_fstat(number)
        reads += 1
        if change == "changed" and reads > 1:
            root.st_ino += 1
        return root
    def acl(path, name):
        assert path == f"/proc/thread-self/fd/{fd}"
        if change == "acl":
            return b"present"
        import errno
        raise OSError(errno.EACCES if change == "acl-error" else errno.ENODATA, "fixture")
    monkeypatch.setattr(docker.os, "fstat", metadata)
    monkeypatch.setattr(docker.os, "getxattr", acl)
    try:
        if change == "valid":
            assert docker._metadata(fd, gid if endpoint else None)
        else:
            with pytest.raises(FleetUnavailable):
                docker._metadata(fd, gid if endpoint else None)
    finally:
        os.close(fd)


@pytest.mark.parametrize("gid,actual_gid,mode,valid", [
    (0, 0, 0o600, True), (0, 0, 0o660, True),
    (1001, 1001, 0o660, True), (1001, 1001, 0o600, False),
    (1001, 0, 0o660, False), (1001, 1002, 0o660, False),
    (0, 1001, 0o660, False), (1001, 1001, 0o666, False),
])
def test_exact_socket_group_and_mode(monkeypatch, gid, actual_gid, mode, valid):
    import errno

    info = SimpleNamespace(st_dev=1, st_ino=2, st_uid=0, st_gid=actual_gid,
                           st_nlink=1, st_ctime_ns=123, st_mode=stat.S_IFSOCK | mode)
    monkeypatch.setattr(docker.os, "fstat", lambda fd: info)

    def no_acl(path, name):
        raise OSError(errno.ENODATA, "fixture")

    monkeypatch.setattr(docker.os, "getxattr", no_acl)
    if valid:
        assert docker._metadata(71, gid)
    else:
        with pytest.raises(FleetUnavailable):
            docker._metadata(71, gid)


@pytest.mark.skipif(os.getgid() == 0, reason="ordinary non-root group fixture")
def test_actual_role_socket_mode_and_gid(tmp_path, monkeypatch):
    """Real socket/GID/mode/xattrs; only root ownership is injected."""
    path = tmp_path / "role.sock"
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
        endpoint.bind(str(path))
        path.chmod(0o660)
        fd = os.open(path, os.O_PATH | os.O_CLOEXEC | os.O_NOFOLLOW)
        actual_fstat = os.fstat

        def metadata(number):
            info = actual_fstat(number)
            if number != fd:
                return info
            return SimpleNamespace(**{name: (0 if name == "st_uid" else getattr(info, name))
                for name in ("st_dev", "st_ino", "st_mode", "st_uid", "st_gid", "st_nlink", "st_ctime_ns")})

        monkeypatch.setattr(docker.os, "fstat", metadata)
        try:
            assert docker._metadata(fd, os.getgid())
            with pytest.raises(FleetUnavailable):
                docker._metadata(fd, 0)
            path.chmod(0o600)
            with pytest.raises(FleetUnavailable):
                docker._metadata(fd, os.getgid())
        finally:
            os.close(fd)


def test_daemon_digest_accepts_size_above_worker_cap(tmp_path, monkeypatch):
    payload = tmp_path / "large-daemon"
    with payload.open("wb") as stream:
        stream.truncate(83_879_288)  # Observed authoring-host dockerd size.
    expected = _executable("/usr/bin/dockerd", payload.stat())
    native_open = os.open
    def open_executable(path, flags, **kwargs):
        if path == f"/proc/{os.getpid()}/exe":
            path = payload
        return native_open(path, flags, **kwargs)
    monkeypatch.setattr(docker.os, "open", open_executable)
    result = docker._daemon_digest(os.getpid(), expected)
    with payload.open("rb") as stream:
        assert result == hashlib.file_digest(stream, "sha256").hexdigest()


@pytest.mark.parametrize("change", ["empty", "too-large", "initial-change", "short-read", "late-change"])
def test_daemon_digest_refusals_close_fd(tmp_path, monkeypatch, change):
    payload = tmp_path / "daemon"
    payload.write_bytes(b"daemon bytes" if change != "empty" else b"")
    expected = _executable("/usr/bin/dockerd", payload.stat())
    if change == "initial-change":
        expected = replace(expected, ino=expected.ino + 1)
    if change == "too-large":
        monkeypatch.setattr(docker, "_DAEMON_EXECUTABLE_BYTES", 4)
    native_open, native_read = os.open, os.read
    descriptors = []
    def open_executable(path, flags, **kwargs):
        if path == f"/proc/{os.getpid()}/exe":
            fd = native_open(payload, flags, **kwargs)
            descriptors.append(fd)
            return fd
        return native_open(path, flags, **kwargs)
    def read_executable(fd, amount):
        if fd in descriptors and change == "short-read":
            return b""
        result = native_read(fd, amount)
        if fd in descriptors and change == "late-change" and result:
            os.utime(payload, ns=(1, 1))
        return result
    monkeypatch.setattr(docker.os, "open", open_executable)
    monkeypatch.setattr(docker.os, "read", read_executable)
    with pytest.raises(FleetUnavailable):
        docker._daemon_digest(os.getpid(), expected)
    for fd in descriptors:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_original_native_server_exit_is_not_adopted(tmp_path):
    path = str(tmp_path / "native-child.sock")
    code = """
import socket, sys
with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
    listener.bind(sys.argv[1])
    listener.listen()
    listener.settimeout(2)
    print('ready', flush=True)
    connection, _ = listener.accept()
    with connection:
        connection.settimeout(2)
        connection.recv(1)
"""
    child = subprocess.Popen([sys.executable, "-I", "-c", code, path], stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE)
    try:
        import select
        assert child.stdout is not None
        assert select.select([child.stdout], [], [], 2)[0]
        assert child.stdout.readline() == b"ready\n"
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(2)
            connection.connect(path)
            with socket_peer(connection) as peer:
                assert peer.pid == child.pid
                assert LinuxIdentityProbe().pidfd_alive(peer.pidfd) is True
                connection.sendall(b"x")
                assert child.wait(timeout=2) == 0
                assert LinuxIdentityProbe().pidfd_alive(peer.pidfd) is False
                # Only root credentials are injected; the original child pidfd
                # really exited. No PID lookup or re-enrollment may rescue it.
                with pytest.raises(FleetUnavailable, match="live (root lifetime|pidfd)"):
                    docker._DaemonIdentity(policy()).check(replace(peer, uid=0, gid=0))
    finally:
        if child.poll() is None:
            child.terminate()
        child.communicate(timeout=3)


@pytest.mark.parametrize("endpoint", [0, 1, 2])
def test_second_identity_sample_cannot_change(tmp_path, native_seams, endpoint):
    second = sample()
    key = ("Version", "ID", "Id")[endpoint]
    second[endpoint][key] = "changed"
    with server(tmp_path, [response(value) for value in sample() + second]) as (path, _):
        with pytest.raises(FleetUnavailable):
            docker.observe_daemon(policy(path))


@pytest.mark.parametrize("descriptor", [None,
    {"digest": "sha256:" + "f" * 64, "mediaType": "application/vnd.oci.image.manifest.v1+json", "size": 752},
    {"digest": docker.APPROVED_IMAGE, "mediaType": "application/vnd.oci.image.config.v1+json", "size": 752},
    {"digest": docker.APPROVED_IMAGE, "mediaType": "application/vnd.oci.image.manifest.v1+json", "size": True},
])
def test_image_descriptor_must_join_the_approved_manifest(descriptor):
    values = sample()
    values[2]["Descriptor"] = descriptor
    with pytest.raises(FleetUnavailable):
        docker._api_sample(policy(), values)


def test_socket_fd_cleanup_on_malformed_api(tmp_path, native_seams):
    before = set(os.listdir("/proc/thread-self/fd"))
    with server(tmp_path, [response({}) for _ in range(4)]) as (path, _):
        with pytest.raises(FleetUnavailable):
            docker.observe_daemon(policy(path))
    assert set(os.listdir("/proc/thread-self/fd")) == before
