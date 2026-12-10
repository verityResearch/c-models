"""Protected CLI source integration; installed/root positive observations are seams."""

from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

import swan_fleet_broker as broker
import swan_fleet_operator as client
from test_swan_fleet_operator import ACK, STATUS, transport  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux protected operator entry")


@pytest.fixture
def entry(transport, monkeypatch):
    state = SimpleNamespace(checks=0, closed=False, imports_closed=False, fault=None)
    class Bundle:
        def __enter__(self):
            if state.fault == "bootstrap": raise broker.BootstrapUnavailable("secret-path")
            if state.fault == "arguments": sys.argv[-1] = "resume"
            return self
        def __exit__(self, *args):
            state.closed = True
            if state.fault == "cleanup": raise broker.BootstrapUnavailable("secret-close")
        def check(self):
            state.checks += 1
            if state.fault == "before" or state.fault == "after" and transport.sent:
                raise broker.BootstrapUnavailable("secret-source")
        @contextmanager
        def imports(self):
            try:
                yield {"swan_fleet_operator": client}
            finally:
                state.imports_closed = True
    monkeypatch.setattr(broker, "Bundle", Bundle)
    state.argv = lambda *args: monkeypatch.setattr(sys, "argv",
        [broker.BROKER_ROOT + "/swan_fleet_broker.py", *args])
    return state


@pytest.mark.parametrize("action", ["status", "drain", "resume", "work"])
def test_entry_calls_actual_transport_once_and_never_constructs_daemon(entry, transport, capsys, action):
    args = ["/usr/bin/printf", "%s", "$HOME; literal", "é"] if action == "work" else None
    entry.argv("operator", action, *(["--", *args] if args else []))
    if action == "status": transport.chunks = [json.dumps(STATUS).encode() + b"\n", b""]
    assert broker.main() == 0
    captured = capsys.readouterr()
    assert json.loads(captured.out) == (STATUS if action == "status" else {"ok": True, "accepted": True})
    assert captured.out.count("\n") == 1 and captured.err == ""
    assert entry.closed and entry.imports_closed and entry.checks >= 4
    assert transport.connections == 1 and len(transport.sent) == 1
    expected = {"action": action}
    if args: expected["argv"] = args
    assert json.loads(transport.sent[0]) == expected


@pytest.mark.parametrize("args", [[], ["status"], ["operator"], ["operator", "unknown"],
    ["operator", "status", "extra"], ["operator", "drain", "--"],
    ["operator", "work"], ["operator", "work", "/usr/bin/true"],
    ["operator", "work", "--"], ["operator", "work", "--", "true"],
    ["operator", "work", "--", "/usr/bin/../true"],
    ["operator", "work", "--", "/usr/bin/true", ""],
    ["operator", "work", "--", "/usr/bin/true", "\0"],
    ["operator", "work", "--", "/usr/bin/true", "\ud800"],
    ["operator", "work", "--", *(["/usr/bin/true"] * 129)],
    ["operator", "work", "--", "/usr/bin/true", "é" * 1024]])
def test_invalid_operator_grammar_never_loads_or_connects(entry, transport, monkeypatch, capsys, args):
    if not args:
        # No arguments is the separately tested daemon mode, not invalid usage.
        assert broker._arguments([]) == (None, None)
        return
    entry.argv(*args)
    monkeypatch.setattr(broker, "Bundle", lambda: pytest.fail("invalid argv loaded source"))
    assert broker.main() == 64
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err) == {
        "ok": False, "error": "UsageError", "request_may_have_run": False}
    assert not transport.connections


@pytest.mark.parametrize("fault,uncertain", [("bootstrap", False), ("before", False),
    ("after", True), ("cleanup", True)])
def test_entry_source_or_cleanup_failure_never_publishes_success(entry, transport, capsys, fault, uncertain):
    entry.fault = fault
    entry.argv("operator", "work", "--", "/usr/bin/true", "secret-argument")
    assert broker.main() == 78
    captured = capsys.readouterr()
    assert not captured.out and "secret" not in captured.err
    assert json.loads(captured.err) == {"ok": False, "error": "OperatorUnavailable",
        "request_may_have_run": uncertain}
    assert len(transport.sent) == int(uncertain)


@pytest.mark.parametrize("fault,uncertain", [("connect", False), ("send", True), ("recv", True)])
def test_entry_preserves_actual_client_uncertainty(entry, transport, capsys, fault, uncertain):
    entry.argv("operator", "resume")
    transport.fault = fault
    assert broker.main() == 78
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err)["request_may_have_run"] is uncertain
    assert transport.connections == 1 and len(transport.sent) <= 1


def test_entry_rejection_retains_uncertainty(entry, transport, capsys):
    entry.argv("operator", "drain")
    transport.chunks = [b'{"ok":false,"error":"FleetBusy"}\n', b""]
    assert broker.main() == 77
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err) == {"ok": False,
        "error": "OperatorRejected", "code": "FleetBusy", "request_may_have_run": True}


def test_argument_change_after_parsing_does_not_send_old_or_new_action(entry, transport, capsys):
    entry.argv("operator", "drain")
    entry.fault = "arguments"
    assert broker.main() == 78
    assert not transport.connections and not transport.sent
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err)["request_may_have_run"] is False


def test_cleanup_failure_after_rejection_is_unavailable_not_only_rejected(entry, transport, capsys):
    entry.argv("operator", "resume")
    entry.fault = "cleanup"
    transport.chunks = [b'{"ok":false,"error":"FleetBusy"}\n', b""]
    assert broker.main() == 78
    captured = capsys.readouterr()
    assert not captured.out and json.loads(captured.err) == {"ok": False,
        "error": "OperatorUnavailable", "request_may_have_run": True}


@pytest.mark.parametrize("count", [128, 129])
def test_work_argument_count_uses_the_client_bound(count):
    args = ["/usr/bin/true", *(["x"] * (count - 1))]
    if count == 128:
        assert broker._arguments(["operator", "work", "--", *args]) == ("work", tuple(args))
        client._request("work", args)
    else:
        with pytest.raises(broker.BootstrapUnavailable): broker._arguments(["operator", "work", "--", *args])


@pytest.mark.parametrize("size", [2048, 2049])
def test_work_utf8_budget_is_inclusive(size):
    args = ["/usr/bin/true", "x" * (size - len("/usr/bin/true"))]
    if size == 2048:
        assert broker._arguments(["operator", "work", "--", *args]) == ("work", tuple(args))
        client._request("work", args)
    else:
        with pytest.raises(broker.BootstrapUnavailable): broker._arguments(["operator", "work", "--", *args])


@pytest.mark.parametrize("path", ["/", "//bin/true", "/bin/./true", "/bin/true/", "/bin/\\true", "/bin/\ntrue"])
def test_noncanonical_executable_is_rejected_before_imports(path):
    with pytest.raises(broker.BootstrapUnavailable): broker._arguments(["operator", "work", "--", path])


def test_work_frame_budget_matches_actual_request_escaping():
    # Under the argv-byte bound, but JSON control escaping exceeds the wire limit.
    args = ["/usr/bin/true", "\x01" * 1000]
    with pytest.raises(broker.BootstrapUnavailable): broker._arguments(["operator", "work", "--", *args])
    with pytest.raises(client.FleetUnavailable): client._request("work", args)


@pytest.mark.parametrize("depth", [32, 33])
def test_executable_depth_matches_the_protected_path_contract(depth):
    path = "/" + "/".join(["x"] * (depth - 1))
    if depth == 32:
        assert broker._arguments(["operator", "work", "--", path]) == ("work", (path,))
        client._request("work", [path])
    else:
        with pytest.raises(broker.BootstrapUnavailable): broker._arguments(["operator", "work", "--", path])


@pytest.mark.parametrize("args", [["operator", "status"], ["operator", "resume"],
    ["operator", "work", "--", "/usr/bin/true"]])
def test_source_checkout_operator_entry_refuses_before_native_request(args, tmp_path):
    source = Path(__file__).resolve().parents[1] / "swan_fleet_broker.py"
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(source), *args],
        cwd=tmp_path, capture_output=True, timeout=5)
    assert result.returncode == 78 and not result.stdout
    assert json.loads(result.stderr) == {"ok": False, "error": "OperatorUnavailable",
        "request_may_have_run": False}
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("exception", [BrokenPipeError, KeyboardInterrupt])
def test_output_failure_or_interrupt_after_send_is_uncertain(entry, transport, monkeypatch, exception):
    entry.argv("operator", "drain")
    errors = []
    class Stdout:
        def write(self, text):
            assert entry.closed and entry.imports_closed and transport.sent
            raise exception("secret-output")
        def flush(self): pass
    monkeypatch.setattr(sys, "stdout", Stdout())
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(write=errors.append, flush=lambda: None))
    assert broker.main() == 78
    assert json.loads("".join(errors)) == {"ok": False, "error": "OperatorUnavailable",
        "request_may_have_run": True}
