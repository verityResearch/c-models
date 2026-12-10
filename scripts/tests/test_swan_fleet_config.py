"""Complete policy decoding; root/file protection positives are explicit seams."""

from dataclasses import asdict, fields, replace
import hashlib
import json
import os
import sys

import pytest

import swan_fleet_config as config
import swan_fleet_assembly as assembly
from swan_fleet_gate import FleetUnavailable
from test_swan_fleet_assembly import configured  # noqa: F401
from test_swan_fleet_work import controller, fleet_resources, scope  # noqa: F401

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux policy fixture and protected loader")
NATIVE_ROOT = assembly._root


def document(policy):
    value = asdict(policy)
    mode = "direct" if isinstance(policy.default, assembly.default_daemon.DirectDefaultPolicy) else "activated"
    value["default"] = {"kind": mode, "policy": value["default"]}
    return {"schema_version": 1, "assembly": value}


def raw(value):
    return json.dumps(value, separators=(",", ":")).encode()


@pytest.mark.parametrize("mode", ["direct", "activated"])
def test_complete_policy_decodes_without_constructing_any_guard(configured, monkeypatch, mode):
    policy = configured.policy
    if mode == "activated":
        base = policy.default
        policy = replace(policy, default=assembly.default_daemon.activated.ActivatedPolicy(
            base.docker, "docker.socket", base.host_context, base.cgroup_namespace,
            "/usr/lib/systemd/systemd", "e" * 64, "/init.scope"))
    monkeypatch.setattr(assembly, "FleetAssembly", lambda *a: pytest.fail("decoder constructed fleet owner"))
    decoded = config.decode_policy(raw(document(policy)))
    assert type(decoded) is assembly.AssemblyPolicy and decoded == policy
    assert type(decoded.roles) is tuple and type(decoded.resources.siblings[0]) is tuple
    assert type(decoded.private_daemons[0]) is tuple
    assert decoded.roles[0] is not policy.roles[0]


@pytest.mark.parametrize("payload", [b"", b"[]", b"null", b'{"schema_version":1,"schema_version":1}',
    b'{"schema_version":1.0}', b'{"schema_version":true}', b'{"schema_version":NaN}',
    b'{"schema_version":Infinity}', b'{"schema_version":1} {}', b"\xff", b"\xef\xbb\xbf{}"])
def test_noncanonical_or_incomplete_json_has_no_policy(payload):
    with pytest.raises(FleetUnavailable): config.decode_policy(payload)


@pytest.mark.parametrize("field", ["schema_version", "assembly"])
def test_envelope_fields_are_required(configured, field):
    value = document(configured.policy)
    del value[field]
    with pytest.raises(FleetUnavailable): config.decode_policy(raw(value))


@pytest.mark.parametrize("change", ["extra", "missing", "mode", "mode_missing", "private_empty", "context",
    "uid_bool", "uid_float", "uid_string", "unknown_class", "resource_role", "busctl", "labels"])
def test_ambiguous_shape_or_cross_policy_drift_denies(configured, change):
    value = json.loads(raw(document(configured.policy)))
    p = value["assembly"]
    if change == "extra": p["unexpected"] = "secret"
    elif change == "missing": del p["work"]["scope"]
    elif change == "mode": p["default"]["kind"] = "auto"
    elif change == "mode_missing": del p["default"]["kind"]
    elif change == "private_empty": p["private_daemons"] = []
    elif change == "context": p["work"]["host_context"][1].append(7)
    elif change == "uid_bool": p["work"]["uid"] = True
    elif change == "uid_float": p["work"]["uid"] = 3.0
    elif change == "uid_string": p["work"]["uid"] = "1001"
    elif change == "unknown_class": p["work"]["__class__"] = "os.system"
    elif change == "resource_role": p["resources"]["roles"][0]["name"] = "other"
    elif change == "busctl": p["foreign"]["busctl_sha256"] = "f" * 64
    else: p["labels"]["runners"][0]["base_labels"].append("on")
    with pytest.raises(FleetUnavailable) as caught: config.decode_policy(raw(value))
    assert "secret" not in str(caught.value) and "os.system" not in str(caught.value)


@pytest.fixture
def file_policy(configured, tmp_path, monkeypatch):
    path = tmp_path / "broker.json"
    content = raw(document(configured.policy))
    path.write_bytes(content)
    path.chmod(0o600)
    monkeypatch.setattr(config, "POLICY_PATH", str(path))
    # Preserve native no-follow opens, metadata/name binding and ACL checks;
    # normalize root ownership and shared /tmp timestamp churn only.
    stat_fd = config.protected._stat_fd
    ambient = os.stat("/tmp")
    class RootInfo:
        st_uid = 0
        def __init__(self, info):
            shared = (info.st_dev, info.st_ino) == (ambient.st_dev, ambient.st_ino)
            self.info = ambient if shared else info
            self.st_mode = (info.st_mode & ~0o7777) | 0o755 if shared else info.st_mode
        def __getattr__(self, name): return getattr(self.info, name)
    monkeypatch.setattr(config.protected, "_stat_fd", lambda fd: RootInfo(stat_fd(fd)))
    return path, content, hashlib.sha256(content).hexdigest()


def test_fixed_file_requires_independent_pin_and_returns_same_complete_policy(configured, file_policy):
    _path, _content, digest = file_policy
    assert config.load_policy(digest) == configured.policy
    with pytest.raises(FleetUnavailable): config.load_policy("0" * 64)


def test_late_file_change_cannot_return_policy(configured, file_policy, monkeypatch):
    path, content, digest = file_policy
    original = config.decode_policy
    def changed(value):
        result = original(value)
        path.write_bytes(content + b" ")
        return result
    monkeypatch.setattr(config, "decode_policy", changed)
    with pytest.raises(FleetUnavailable): config.load_policy(digest)


def test_closed_schema_covers_every_concrete_dataclass_field():
    assert len(config._SCHEMAS) == 16
    for cls, schema in config._SCHEMAS.items():
        assert set(schema) == {field.name for field in fields(cls)}


def _records(value, path=()):
    if isinstance(value, dict):
        yield path, value
        for key, child in value.items(): yield from _records(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value): yield from _records(child, (*path, index))


def _at(value, path):
    for key in path: value = value[key]
    return value


def test_every_present_record_requires_all_fields_and_refuses_extra_fields(configured):
    original = json.loads(raw(document(configured.policy)))
    removed = 0
    for path, record in _records(original):
        for key in record:
            candidate = json.loads(raw(original))
            del _at(candidate, path)[key]
            with pytest.raises(FleetUnavailable): config.decode_policy(raw(candidate))
            removed += 1
        candidate = json.loads(raw(original))
        _at(candidate, path)["unreviewed"] = "do not enroll"
        with pytest.raises(FleetUnavailable): config.decode_policy(raw(candidate))
    assert removed > 100


@pytest.mark.parametrize("limit", ["MAX_POLICY_BYTES", "MAX_POLICY_DEPTH", "MAX_POLICY_NODES",
    "MAX_SEQUENCE", "MAX_STRING_BYTES"])
def test_every_declared_parser_budget_is_enforced(configured, monkeypatch, limit):
    value = raw(document(configured.policy))
    monkeypatch.setattr(config, limit, 1)
    with pytest.raises(FleetUnavailable): config.decode_policy(value)


@pytest.mark.parametrize("limit", ["MAX_POLICY_BYTES", "MAX_POLICY_DEPTH", "MAX_POLICY_NODES",
    "MAX_SEQUENCE", "MAX_STRING_BYTES"])
def test_exact_budget_boundary_accepts_and_one_less_denies(configured, monkeypatch, limit):
    payload = raw(document(configured.policy))
    observed = {"MAX_POLICY_BYTES": len(payload), "MAX_POLICY_DEPTH": 0,
        "MAX_POLICY_NODES": 0, "MAX_SEQUENCE": 0, "MAX_STRING_BYTES": 0}
    def visit(value, depth):
        observed["MAX_POLICY_NODES"] += 1
        observed["MAX_POLICY_DEPTH"] = max(depth, observed["MAX_POLICY_DEPTH"])
        if isinstance(value, str):
            observed["MAX_STRING_BYTES"] = max(len(value.encode()), observed["MAX_STRING_BYTES"])
        elif isinstance(value, (dict, list)):
            observed["MAX_SEQUENCE"] = max(len(value), observed["MAX_SEQUENCE"])
            if isinstance(value, dict):
                for key, child in value.items():
                    visit(key, depth + 1)
                    visit(child, depth + 1)
            else:
                for child in value: visit(child, depth + 1)
    visit(json.loads(payload), 0)
    monkeypatch.setattr(config, limit, observed[limit])
    assert config.decode_policy(payload) == configured.policy
    monkeypatch.setattr(config, limit, observed[limit] - 1)
    with pytest.raises(FleetUnavailable): config.decode_policy(payload)


@pytest.mark.parametrize("payload", [b"[" * 2000 + b"0" + b"]" * 2000,
    b"[0," * 200 + b"0" + b"]" * 200,
    b'{"x":"\\ud800"}', b'{"x":"\\u0000"}', b'{"x":"\\u007f"}',
    b'{"x":9223372036854775808}', b'{"x":-9223372036854775809}',
    b'{"x":null}', b'{"x":false}', b"x" * (512 * 1024 + 1)])
def test_adversarial_parser_inputs_are_bounded_generic_rejections(payload):
    with pytest.raises(FleetUnavailable) as caught: config.decode_policy(payload)
    assert str(caught.value) == "broker policy unavailable; review pinned configuration"


def test_nested_duplicate_key_denies(configured):
    value = raw(document(configured.policy))
    value = value.replace(b'"gh_sha256":', b'"gh_sha256":"secret","gh_sha256":', 1)
    with pytest.raises(FleetUnavailable): config.decode_policy(value)


def test_ordinary_user_loader_denies_before_open(configured, file_policy, monkeypatch):
    if os.getuid() == 0: pytest.skip("requires ordinary-user root refusal")
    monkeypatch.setattr(assembly, "_root", NATIVE_ROOT)
    monkeypatch.setattr(config.protected, "_anchored", lambda *a: pytest.fail("nonroot opened policy"))
    with pytest.raises(FleetUnavailable): config.load_policy(file_policy[2])


@pytest.mark.parametrize("digest", [None, True, 1, "", "a" * 63, "A" * 64, "g" * 64])
def test_invalid_pin_denies_before_any_file_read(configured, monkeypatch, digest):
    monkeypatch.setattr(config.protected, "_anchored", lambda *a: pytest.fail("invalid pin opened file"))
    with pytest.raises(FleetUnavailable): config.load_policy(digest)


def test_wrong_pin_never_decodes_bytes(configured, file_policy, monkeypatch):
    monkeypatch.setattr(config, "decode_policy", lambda *a: pytest.fail("unpinned bytes decoded"))
    with pytest.raises(FleetUnavailable): config.load_policy("f" * 64)


@pytest.mark.parametrize("change", ["symlink", "ancestor_symlink", "hardlink", "mode", "directory", "empty", "oversize"])
def test_unsafe_policy_file_never_loads_or_leaks_descriptors(configured, file_policy, change):
    path, content, digest = file_policy
    before = len(os.listdir("/proc/thread-self/fd"))
    if change == "symlink":
        target = path.with_name("target")
        path.rename(target)
        path.symlink_to(target)
    elif change == "ancestor_symlink":
        moved = path.parent.with_name(path.parent.name + "-moved")
        path.parent.rename(moved)
        path.parent.symlink_to(moved)
    elif change == "hardlink": os.link(path, path.with_name("alias"))
    elif change == "mode": path.chmod(0o666)
    elif change == "directory":
        path.unlink()
        path.mkdir()
    elif change == "empty": path.write_bytes(b"")
    else: path.write_bytes(b" " * (config.MAX_POLICY_BYTES + 1))
    with pytest.raises(FleetUnavailable): config.load_policy(digest)
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("change", ["same_bytes_replace", "same_bytes_write", "mode", "ancestor", "late_context"])
def test_post_decode_rebinding_and_root_context_gate_return(configured, file_policy, monkeypatch, change):
    path, content, digest = file_policy
    original = config.decode_policy
    before = len(os.listdir("/proc/thread-self/fd"))
    def changed(raw_value):
        result = original(raw_value)
        if change == "same_bytes_replace":
            replacement = path.with_name("replacement")
            replacement.write_bytes(content)
            replacement.chmod(0o600)
            os.replace(replacement, path)
        elif change == "same_bytes_write": path.write_bytes(content)
        elif change == "mode": path.chmod(0o640)
        elif change == "ancestor": path.parent.rename(path.parent.with_name(path.parent.name + "-moved"))
        else:
            def changed_context(): raise FleetUnavailable("lost root host context")
            monkeypatch.setattr(assembly, "_root", changed_context)
        return result
    monkeypatch.setattr(config, "decode_policy", changed)
    with pytest.raises(FleetUnavailable): config.load_policy(digest)
    assert len(os.listdir("/proc/thread-self/fd")) == before

def test_complete_policy_preserves_explicit_internal_listener_pin(configured):
    value = document(configured.policy)
    for _role, private_policy in value["assembly"]["private_daemons"]:
        private_policy["libnetwork_socket"] = private_policy["exec_root"] + "/libnetwork/40022b2e533f.sock"
    decoded = config.decode_policy(raw(value))
    assert all(p.libnetwork_socket.endswith("/40022b2e533f.sock") for _, p in decoded.private_daemons)


@pytest.mark.parametrize("change", ["missing", "foreign", "wildcard", "wrong_type"])
def test_complete_policy_refuses_bad_internal_listener_pin(configured, change):
    value = document(configured.policy)
    p = value["assembly"]["private_daemons"][0][1]
    if change == "missing":
        p.pop("libnetwork_socket", None)
    else:
        p["libnetwork_socket"] = {"foreign": "/run/foreign.sock", "wildcard": "*.sock",
                                  "wrong_type": False}[change]
    with pytest.raises(FleetUnavailable):
        config.decode_policy(raw(value))
