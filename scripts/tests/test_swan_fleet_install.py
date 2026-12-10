"""Real temporary delivery; root, host and interpreter positives are explicit seams."""

import ast
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import swan_fleet_broker as broker
import swan_fleet_release as release
import swan_fleet_install as install


@pytest.mark.parametrize("point", ["source", "policy", "manifest", "journal", "complete"])
def test_commissioning_preserves_interrupted_staging(candidate, native, monkeypatch, point):
    import swan_fleet_commissioning as commissioning
    deliver(candidate)
    pair = commissioning_deliveries(candidate)
    targets = {
        "source": commissioning.SOURCE_STAGE + "/source/" + sorted(install.FILES)[0],
        "policy": commissioning.CONFIG_STAGE + "/broker.json",
        "manifest": commissioning.CONFIG_STAGE + "/bootstrap.json",
        "journal": commissioning.SOURCE_STAGE + "/journal.json",
        "complete": commissioning.SOURCE_STAGE + "/complete.json",
    }
    publish = install._Tree.publish
    def interrupt(tree, path, raw, mode):
        publish(tree, path, raw, mode)
        if path == targets[point]:
            raise RuntimeError("publication interrupted after durable write")
    before_fds = len(os.listdir("/proc/self/fd"))
    with monkeypatch.context() as patch:
        patch.setattr(install._Tree, "publish", interrupt)
        with pytest.raises(RuntimeError):
            run_commissioning(pair)
    if point in {"journal", "complete"}:
        run_commissioning(pair, recover=True)
        assert_commissioned(native, pair)
    else:
        before = {str(p.relative_to(native.root)): p.read_bytes()
            for p in native.root.rglob("*") if p.is_file()}
        assert native.manifest.read_bytes() == pair[0].manifest
        with pytest.raises((ValueError, FileNotFoundError)):
            run_commissioning(pair, recover=True)
        assert {str(p.relative_to(native.root)): p.read_bytes()
            for p in native.root.rglob("*") if p.is_file()} == before
    assert len(os.listdir("/proc/self/fd")) == before_fds


# The commissioning writer is a filesystem primitive, not a native admission API.
def commissioning_deliveries(candidate):
    old = install.inspect_release(candidate.artifact.archive,
        expected_sha256=candidate.expected, source_commit=candidate.sha)
    new_policy = b'{"schema_version":1,"assembly":{"fixture":"new"}}\n'
    rows = dict(candidate.members)
    name = sorted(install.FILES)[0]
    rows[install.ARCHIVE_ROOT + "/" + name] += b"\n# commissioning fixture\n"
    manifest = json.loads(old.manifest)
    manifest["source_commit"] = "b" * 40
    manifest["policy_sha256"] = digest(new_policy)
    manifest["files"][name] = digest(rows[install.ARCHIVE_ROOT + "/" + name])
    rows[install.MANIFEST_MEMBER] = (json.dumps(manifest, sort_keys=True,
        separators=(",", ":")) + "\n").encode()
    archive = pack(rows)
    new = install.inspect_release(archive, expected_sha256=digest(archive),
        source_commit="b" * 40)
    return old, new, candidate.policy.read_bytes(), new_policy


def run_commissioning(pair, *, recover=False, require=lambda: None, scope="f" * 64):
    import swan_fleet_commissioning as commissioning
    tree = install._Tree(require)
    try:
        commissioning._transaction(tree, *pair, scope_sha256=scope,
            require=require, recover=recover)
    finally:
        tree.close()


def assert_commissioned(native, pair):
    import swan_fleet_commissioning as commissioning
    old, new, old_policy, new_policy = pair
    assert native.manifest.read_bytes() == new.manifest
    assert (native.config / "broker.json").read_bytes() == new_policy
    for name, raw in new.sources:
        assert (native.bundle / name).read_bytes() == raw
    for name, raw in old.sources:
        assert (native.root / commissioning.SOURCE_STAGE.lstrip("/") / "source" / name).read_bytes() == raw
    assert (native.root / commissioning.CONFIG_STAGE.lstrip("/") / "broker.json").read_bytes() == old_policy
    assert (native.root / commissioning.CONFIG_STAGE.lstrip("/") / "bootstrap.json").read_bytes() == old.manifest


@pytest.mark.parametrize("interruption", range(7))
def test_commissioning_recovers_each_exchange_boundary(candidate, native, monkeypatch, interruption):
    import swan_fleet_commissioning as commissioning
    deliver(candidate)
    pair = commissioning_deliveries(candidate)
    before_fds = len(os.listdir("/proc/self/fd"))
    exchange = commissioning._exchange_nodes
    calls = []
    def interrupt(tree, left, right):
        step = len(calls) * 2 + 1
        if interruption == step:
            raise RuntimeError("before exchange")
        exchange(tree, left, right)
        calls.append(left)
        if interruption == step + 1:
            raise RuntimeError("after exchange")
    with monkeypatch.context() as patch:
        patch.setattr(commissioning, "_exchange_nodes", interrupt)
        if interruption:
            with pytest.raises(RuntimeError):
                run_commissioning(pair)
        else:
            run_commissioning(pair)
    run_commissioning(pair, recover=True)
    assert_commissioned(native, pair)
    assert len(os.listdir("/proc/self/fd")) == before_fds
    with pytest.raises(ValueError):
        run_commissioning(pair)  # Never treat retained transaction as a fresh install.


@pytest.mark.parametrize("fault", ["scope", "journal", "retained_bytes", "installed_bytes", "missing", "guard", "inode", "extra", "complete"])
def test_commissioning_recovery_rejects_drift_without_repair(candidate, native, fault):
    import swan_fleet_commissioning as commissioning
    deliver(candidate)
    pair = commissioning_deliveries(candidate)
    run_commissioning(pair)
    journal = native.root / commissioning.SOURCE_STAGE.lstrip("/") / "journal.json"
    if fault == "journal":
        journal.write_bytes(journal.read_bytes() + b" ")
    elif fault == "retained_bytes":
        path = native.root / commissioning.CONFIG_STAGE.lstrip("/") / "broker.json"
        path.write_bytes(b"changed")
    elif fault == "installed_bytes":
        native.manifest.write_bytes(b"changed")
    elif fault == "missing":
        native.manifest.rename(native.manifest.with_suffix(".preserved"))
    elif fault == "inode":
        raw = native.manifest.read_bytes()
        native.manifest.rename(native.manifest.with_suffix(".preserved"))
        native.manifest.write_bytes(raw)
        native.manifest.chmod(0o600)
    elif fault in {"extra", "complete"}:
        leaf = "extra" if fault == "extra" else "complete.json"
        (journal.parent / leaf).write_bytes(b"unexpected")
    before = {str(p.relative_to(native.root)): p.read_bytes()
        for p in native.root.rglob("*") if p.is_file()}
    def denied():
        raise ValueError("custody lost")
    expected = FileNotFoundError if fault == "missing" else ValueError
    with pytest.raises(expected):
        run_commissioning(pair, recover=True,
            scope="e" * 64 if fault == "scope" else "f" * 64,
            require=denied if fault == "guard" else lambda: None)
    after = {str(p.relative_to(native.root)): p.read_bytes()
        for p in native.root.rglob("*") if p.is_file()}
    assert after == before


@pytest.mark.parametrize('bits', [(a,b,c) for a in (0,1) for b in (0,1) for c in (0,1)])
def test_commissioning_prefix_accepts_only_manifest_last(bits):
    old = ((1,10),(1,20),(1,30))
    new = ((1,11),(1,21),(1,31))
    current = tuple((new[i],old[i]) if bit else (old[i],new[i]) for i,bit in enumerate(bits))
    if bits in ((0,0,0),(1,0,0),(1,1,0),(1,1,1)):
        assert install.commissioning_prefix(old,new,current) == sum(bits)
    else:
        with pytest.raises(install.InstallUnavailable):
            install.commissioning_prefix(old,new,current)

@pytest.mark.parametrize('fault', ['alias','unknown','boolean','missing','extra'])
def test_commissioning_prefix_refuses_ambiguous_identities(fault):
    old = ((1,10),(1,20),(1,30))
    new = ((1,11),(1,21),(1,31))
    current = tuple(zip(old,new))
    if fault == 'alias': new = (old[0],*new[1:])
    elif fault == 'unknown': current = (((1,999),new[0]),*current[1:])
    elif fault == 'boolean': old = ((True,10),*old[1:])
    elif fault == 'missing': current = current[:-1]
    else: current = (*current,current[0])
    with pytest.raises(install.InstallUnavailable):
        install.commissioning_prefix(old,new,current)


def test_commissioning_delta_only_allows_declared_fields():
    old = {'schema_version': 1, 'assembly': {
        'labels': {'host': 'maple', 'runners': [{'kind': 'staged', 'name': 'maple-family',
                    'role': 'family', 'runner_id': 36, 'base_labels': ['c-models-staged']}]},
        'default': {'kind': 'activated', 'policy': {'retained': 'sentinel'}},
        'work': {'selection': {'source_commit': 'a' * 40, 'mainline_commit': 'a' * 40}},
        'resource_limit': 1}}
    old_raw = json.dumps(old).encode()
    new = json.loads(old_raw)
    endpoint = '/var/run/docker/libnetwork/b24b723daf6f.sock'
    new['assembly']['default']['policy']['libnetwork_socket'] = endpoint
    for key in ('source_commit', 'mainline_commit'):
        new['assembly']['work']['selection'][key] = 'b' * 40
    def check(value, **changes):
        raw = json.dumps(value).encode()
        pins = dict(old_sha256=digest(old_raw), new_sha256=digest(raw),
                    source_commit='b' * 40, libnetwork_socket=endpoint)
        pins.update(changes)
        return install.validate_commissioning_delta(old_raw, raw, **pins)
    check(new)  # Delta-only fixture; deliberately not a complete broker policy.
    for key, value in [('resource_limit', 2), ('resource_limit', True), ('extra', 'x')]:
        changed = json.loads(json.dumps(new))
        changed['assembly'][key] = value
        with pytest.raises(install.InstallUnavailable): check(changed)
    changed = json.loads(json.dumps(new))
    changed['assembly']['labels']['runners'][0]['base_labels'].append('on')
    with pytest.raises(install.InstallUnavailable): check(changed)
    for changes in ({'old_sha256': '0' * 64}, {'new_sha256': '0' * 64},
                    {'source_commit': 'c' * 40}, {'libnetwork_socket': '/tmp/other.sock'}):
        with pytest.raises(install.InstallUnavailable): check(new, **changes)



@pytest.fixture
def maintenance_delta():
    boot = "00000000-30f6-4e9c-88a0-70b0cb2976f8"
    pins = {
        "old_boot_id": boot,
        "new_boot_id": "00000000-9607-4abd-842e-ee44dfd48353",
        "private_libnetwork_socket": "/run/cmf-family/exec/libnetwork/0123456789ab.sock",
        "nvidia_smi_sha256": "c" * 64,
        "driver_version": "595.91.07",
        "memory_bytes": 399797800960,
        "listener_policy_sha256": "d" * 64,
    }
    context = [boot, [5, 123], [5, 124]]
    old = {"schema_version": 1, "assembly": {
        "labels": {"host": "maple", "runners": [{"kind": "staged", "name": "maple-family",
            "role": "family", "runner_id": 36, "base_labels": ["c-models-staged"]}]},
        "resources": {"context": context, "memory_bytes": 399797772288, "reserve_bytes": 1024},
        "private_daemons": [["family", {"docker": {"boot_id": boot},
            "host_context": context, "libnetwork_socket":
                "/run/cmf-family/exec/libnetwork/abcdefabcdef.sock"}]],
        "default": {"kind": "activated", "policy": {
            "docker": {"boot_id": boot}, "host_context": context}},
        "work": {"host_context": context, "selection": {
            "source_commit": "a" * 40, "mainline_commit": "a" * 40}},
        "foreign": {"host_context": context, "nvidia_smi_sha256": "a" * 64,
            "driver_version": "595.71.05", "gpu_uuids": ["unchanged-gpu"]},
        "listener_pins": [["family", {"path": "/etc/c-models-fleet/maple-launch-v2.json",
            "sha256": "b" * 64}]],
    }}
    old_raw = json.dumps(old).encode()
    new = json.loads(old_raw)
    a = new["assembly"]
    boot_paths = [
        ("resources", "context", 0), ("private_daemons", 0, 1, "docker", "boot_id"),
        ("private_daemons", 0, 1, "host_context", 0), ("work", "host_context", 0),
        ("foreign", "host_context", 0), ("default", "policy", "docker", "boot_id"),
        ("default", "policy", "host_context", 0),
    ]
    for path in boot_paths:
        parent = a
        for key in path[:-1]:
            parent = parent[key]
        parent[path[-1]] = pins["new_boot_id"]
    a["private_daemons"][0][1]["libnetwork_socket"] = pins["private_libnetwork_socket"]
    for key in ("driver_version", "nvidia_smi_sha256"):
        a["foreign"][key] = pins[key]
    a["resources"]["memory_bytes"] = pins["memory_bytes"]
    a["listener_pins"][0][1]["sha256"] = pins["listener_policy_sha256"]
    endpoint = "/var/run/docker/libnetwork/111111111111.sock"
    a["default"]["policy"]["libnetwork_socket"] = endpoint
    a["work"]["selection"].update(source_commit="b" * 40, mainline_commit="b" * 40)
    def check(value=new, scope=pins):
        raw = json.dumps(value).encode()
        install.validate_commissioning_delta(old_raw, raw, old_sha256=digest(old_raw),
            new_sha256=digest(raw), source_commit="b" * 40, libnetwork_socket=endpoint,
            maintenance_pins=scope)
    return SimpleNamespace(old=old, new=new, pins=pins, paths=boot_paths, check=check)


def test_maintenance_delta_accepts_only_explicit_complete_pin_renewal(maintenance_delta):
    maintenance_delta.check()


@pytest.mark.parametrize("index", range(7))
def test_maintenance_delta_rejects_each_unrenewed_boot_pin(maintenance_delta, index):
    f = maintenance_delta
    parent = f.new["assembly"]
    path = f.paths[index]
    for key in path[:-1]:
        parent = parent[key]
    parent[path[-1]] = f.pins["old_boot_id"]
    with pytest.raises(install.InstallUnavailable):
        f.check()


@pytest.mark.parametrize("field", ["old_boot_id", "new_boot_id", "private_libnetwork_socket",
    "nvidia_smi_sha256", "driver_version", "memory_bytes", "listener_policy_sha256"])
@pytest.mark.parametrize("fault", ["missing", "wrong_type", "wrong_value"])
def test_maintenance_delta_rejects_unbound_pins(maintenance_delta, field, fault):
    f = maintenance_delta
    pins = dict(f.pins)
    if fault == "missing":
        del pins[field]
    elif fault == "wrong_type":
        pins[field] = True
    else:
        pins[field] = 1024 if field == "memory_bytes" else "different"
    with pytest.raises(install.InstallUnavailable):
        f.check(scope=pins)


@pytest.mark.parametrize("fault", ["namespace", "reserve", "gpu", "label", "extra_scope", "no_scope"])
def test_maintenance_delta_preserves_other_guards(maintenance_delta, fault):
    f = maintenance_delta
    a = f.new["assembly"]
    if fault == "namespace": a["resources"]["context"][1][1] += 1
    elif fault == "reserve": a["resources"]["reserve_bytes"] += 1
    elif fault == "gpu": a["foreign"]["gpu_uuids"] = ["other-gpu"]
    elif fault == "label": a["labels"]["runners"][0]["base_labels"].append("on")
    elif fault == "extra_scope": f.pins["automatic_refresh"] = True
    with pytest.raises(install.InstallUnavailable):
        f.check(scope=None if fault == "no_scope" else f.pins)
pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux fleet delivery")
REPO = Path(__file__).resolve().parents[2]


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def pack(members, fault=""):
    stream = io.BytesIO()
    key = install.ARCHIVE_ROOT + "/swan_fleet_gate.py"
    with tarfile.open(fileobj=stream, mode="w",
            format=tarfile.PAX_FORMAT if fault == "pax" else tarfile.USTAR_FORMAT) as archive:
        for name, raw in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            info.mode = 0o600 if name == install.MANIFEST_MEMBER else 0o644
            if name == key:
                if fault in {"symlink", "hardlink"}:
                    info.type = tarfile.SYMTYPE if fault == "symlink" else tarfile.LNKTYPE
                    info.linkname, info.size = "/etc/shadow", 0
                elif fault == "mode": info.mode = 0o777
                elif fault == "pax": info.pax_headers = {"comment": "unexpected"}
            archive.addfile(info, io.BytesIO(raw))
            if name == key and fault == "duplicate": archive.addfile(info, io.BytesIO(raw))
    return stream.getvalue()


@pytest.fixture(scope="module")
def git_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("delivery-git")
    (root / "scripts").mkdir()
    for name in broker.FILES:
        shutil.copyfile(REPO / "scripts" / name, root / "scripts" / name)
    def git(*args):
        return subprocess.check_output(["git", "-c", "core.hooksPath=/dev/null", "-C", str(root), *args],
            stderr=subprocess.PIPE).decode().strip()
    git("init", "-q", "-b", "main")
    git("config", "user.name", "Delivery Fixture")
    git("config", "user.email", "fixture@example.invalid")
    git("add", "scripts")
    git("commit", "-qm", "reviewed source")
    return root, git("rev-parse", "HEAD")


@pytest.fixture
def candidate(tmp_path, monkeypatch, git_source, request):
    root, sha = git_source
    monkeypatch.setattr(release, "_published_mainline", lambda: sha)
    policy = b'{"schema_version":1,"assembly":{}}\n'  # Deliberately not a production policy.
    binary = b"\x7fELF" + b"diagnostic interpreter fixture" * 30
    profile = getattr(request, "param", "system-usr-3.12")
    artifact = release.build_release(root, source_commit=sha, mainline_commit=sha,
        policy_sha256=digest(policy), python_sha256=digest(binary), python_profile=profile)
    with tarfile.open(fileobj=io.BytesIO(artifact.archive), mode="r:") as archive:
        members = {}
        for member in archive.getmembers():
            stream = archive.extractfile(member)
            assert stream is not None
            with stream:
                members[member.name] = stream.read()
    archive_path, policy_path = tmp_path / "release.tar", tmp_path / "policy.json"
    archive_path.write_bytes(artifact.archive)
    policy_path.write_bytes(policy)
    return SimpleNamespace(artifact=artifact, archive=archive_path, policy=policy_path,
        binary=binary, sha=sha, profile=profile, members=members, expected=digest(artifact.archive))


@pytest.fixture
def native(tmp_path, monkeypatch, candidate):
    root = tmp_path / "native"
    root.mkdir(mode=0o700)
    (root / "usr/local/libexec").mkdir(parents=True)
    (root / "usr/bin").mkdir()
    (root / "etc").mkdir()
    for relative in ("usr", "usr/local", "usr/local/libexec", "usr/bin", "etc"):
        (root / relative).chmod(0o755)
    binary = root / install._layout(candidate.profile)[0].lstrip("/")
    binary.parent.mkdir(parents=True, exist_ok=True)
    for directory in root.rglob("*"):
        if directory.is_dir(): directory.chmod(0o755)
    binary.write_bytes(candidate.binary)
    binary.chmod(0o755)
    monkeypatch.setattr(install, "_root_handle", lambda: (os.open(root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC | os.O_NOFOLLOW), str(root)))
    monkeypatch.setattr(install, "_root_owned", lambda s: s.st_uid == os.getuid() and s.st_gid == os.getgid())
    monkeypatch.setattr(install, "_runtime", lambda profile: None)
    monkeypatch.setattr(install, "_current_interpreter", lambda fd: None)
    return SimpleNamespace(root=root, binary=binary,
        bundle=root / broker.BROKER_ROOT.lstrip("/"),
        config=root / "etc/c-models-fleet", manifest=root / broker.MANIFEST_PATH.lstrip("/"))


def deliver(candidate):
    return install.install_release(candidate.archive, candidate.policy,
        expected_archive_sha256=candidate.expected, source_commit=candidate.sha)


def test_standalone_inventory_matches_actual_broker_and_release(candidate):
    assert install.FILES == broker.FILES
    assert install.PYTHON_PREFIXES == broker.PYTHON_PREFIXES
    observed = install.inspect_release(candidate.artifact.archive,
        expected_sha256=candidate.expected, source_commit=candidate.sha)
    assert observed.source_commit == candidate.sha and observed.python_profile == "system-usr-3.12"
    assert len(observed.sources) == 29


def test_real_git_built_bundle_installs_exact_bytes_and_manifest_last(candidate, native, monkeypatch):
    observed = []
    publish = install._Tree.publish
    def record(tree, path, raw, mode):
        observed.append(path)
        if path == "/" + install.MANIFEST_MEMBER:
            assert {p.name for p in native.bundle.iterdir()} == set(broker.FILES)
            assert (native.config / "broker.json").read_bytes() == candidate.policy.read_bytes()
        return publish(tree, path, raw, mode)
    monkeypatch.setattr(install._Tree, "publish", record)
    result = deliver(candidate)
    assert result["files_installed"] is True and result["services_started"] is False
    assert result["production_authority"] is False
    assert observed[-1] == "/" + install.MANIFEST_MEMBER and len(observed) == 31
    for name in broker.FILES:
        target = native.bundle / name
        assert target.read_bytes() == candidate.members[install.ARCHIVE_ROOT + "/" + name]
        assert stat.S_IMODE(target.stat().st_mode) == 0o644 and target.stat().st_nlink == 1
    assert native.manifest.read_bytes() == candidate.artifact.manifest
    assert stat.S_IMODE(native.manifest.stat().st_mode) == 0o600
    assert not (native.root / "usr/local/libexec/c-models-fleet").exists()
    with pytest.raises(install.InstallUnavailable): deliver(candidate)


@pytest.mark.parametrize("fault", ["pin", "source", "extra", "missing", "trailing", "duplicate",
    "symlink", "hardlink", "mode", "pax", "digest", "legacy", "profile", "duplicate_key"])
def test_unreviewed_archive_denies_before_writes(candidate, native, fault):
    rows = dict(candidate.members)
    key = install.ARCHIVE_ROOT + "/swan_fleet_gate.py"
    if fault == "pin": candidate.expected = "0" * 64
    elif fault == "source": candidate.sha = "f" * 40
    elif fault == "extra": rows["etc/unreviewed"] = b"bad"
    elif fault == "missing": del rows[key]
    elif fault == "digest": rows[key] += b"# changed\n"
    elif fault in {"legacy", "profile", "duplicate_key"}:
        value = json.loads(rows[install.MANIFEST_MEMBER])
        if fault == "legacy": value["schema_version"] = 1
        elif fault == "profile": value["python_profile"] = "automatic"
        raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"
        if fault == "duplicate_key": raw = raw.replace(b'{', b'{"schema_version":2,', 1)
        rows[install.MANIFEST_MEMBER] = raw
    if fault not in {"pin", "source"}:
        raw = pack(rows, fault)
        if fault == "trailing": raw += b"unreviewed payload"
        candidate.archive.write_bytes(raw)
        candidate.expected = digest(raw)
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert not native.bundle.exists() and not native.config.exists()


@pytest.mark.parametrize("target", ["bundle", "manifest", "policy", "dangling"])
def test_existing_targets_are_never_adopted_or_overwritten(candidate, native, target):
    if target == "bundle":
        native.bundle.mkdir()
        (native.bundle / "keep").write_bytes(b"existing")
    else:
        native.config.mkdir()
        leaf = native.manifest if target in {"manifest", "dangling"} else native.config / "broker.json"
        if target == "dangling": leaf.symlink_to(native.root / "missing")
        else: leaf.write_bytes(b"existing")
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    if target == "bundle": assert (native.bundle / "keep").read_bytes() == b"existing"
    elif target == "dangling": assert native.manifest.is_symlink()
    else: assert leaf.read_bytes() == b"existing"


@pytest.mark.parametrize("fault", ["policy", "interpreter", "binary_mode", "binary_link", "parent_mode", "parent_link", "acl", "context"])
def test_native_prerequisites_deny_before_creating_targets(candidate, native, monkeypatch, fault):
    if fault == "policy": candidate.policy.write_bytes(b"not reviewed")
    elif fault == "interpreter": native.binary.write_bytes(b"\x7fELFchanged")
    elif fault == "binary_mode": native.binary.chmod(0o777)
    elif fault == "binary_link": os.link(native.binary, native.binary.with_suffix(".retained"))
    elif fault == "parent_mode": (native.root / "usr/local/libexec").chmod(0o777)
    elif fault == "parent_link":
        path = native.root / "usr/local/libexec"
        path.rename(path.with_name("retained"))
        path.symlink_to("retained", target_is_directory=True)
    elif fault == "acl": monkeypatch.setattr(install.os, "listxattr", lambda fd: ["system.posix_acl_access"])
    else: monkeypatch.setattr(install, "_runtime", lambda p: (_ for _ in ()).throw(ValueError("context")))
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert not native.bundle.exists() and not native.config.exists()


@pytest.mark.parametrize("fault", ["short_write", "zero_write", "fsync", "source_drift",
    "parent_swap", "binary_drift", "deadline", "manifest_race"])
def test_failures_preserve_outputs_close_fds_and_never_claim_success(candidate, native, monkeypatch, fault):
    before = len(os.listdir("/proc/thread-self/fd"))
    publish, write = install._Tree.publish, os.write
    changed = False
    def injected(tree, path, raw, mode):
        nonlocal changed
        if fault == "manifest_race" and path == "/" + install.MANIFEST_MEMBER:
            native.manifest.write_bytes(b"foreign manifest")
        result = publish(tree, path, raw, mode)
        if not changed and path.startswith("/" + install.ARCHIVE_ROOT + "/"):
            changed = True
            if fault == "source_drift": (native.bundle / Path(path).name).write_bytes(b"changed")
            elif fault == "parent_swap":
                native.bundle.rename(native.bundle.with_name("retained"))
                native.bundle.mkdir()
            elif fault == "binary_drift": native.binary.write_bytes(b"\x7fELFchanged")
            elif fault == "deadline": monkeypatch.setattr(install.time, "monotonic", lambda: 10**20)
        return result
    monkeypatch.setattr(install._Tree, "publish", injected)
    if fault == "short_write": monkeypatch.setattr(install.os, "write", lambda fd, raw: write(fd, raw[:73]))
    elif fault == "zero_write": monkeypatch.setattr(install.os, "write", lambda fd, raw: 0)
    elif fault == "fsync": monkeypatch.setattr(install.os, "fsync", lambda fd: (_ for _ in ()).throw(OSError("private detail")))
    if fault == "short_write":
        assert deliver(candidate)["files_installed"] is True
    else:
        with pytest.raises(install.InstallUnavailable, match="preserve and inspect") as error: deliver(candidate)
        assert "private detail" not in str(error.value)
        assert native.bundle.exists() or native.bundle.with_name("retained").exists()
        if fault == "manifest_race": assert native.manifest.read_bytes() == b"foreign manifest"
        else: assert not native.manifest.exists()
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("profile", list(broker.PYTHON_PREFIXES))
@pytest.mark.parametrize("fault", ["none", "uid", "gid", "isolation", "minor", "base_prefix", "alias", "path", "namespace"])
def test_actual_runtime_matcher_requires_closed_context(monkeypatch, profile, fault):
    executable, prefix, paths = broker._python_layout(profile)
    real_stat = os.stat
    with monkeypatch.context() as patch:
        patch.setattr(install.sys, "platform", "linux")
        patch.setattr(install.sys, "version_info", (3, 12, 14))
        patch.setattr(install.sys, "flags", SimpleNamespace(isolated=1, no_site=1, dont_write_bytecode=1))
        patch.setattr(install.sys, "dont_write_bytecode", True)
        patch.setattr(install.sys, "executable", executable)
        patch.setattr(install.sys, "prefix", prefix)
        patch.setattr(install.sys, "base_prefix", prefix)
        patch.setattr(install.sys, "path", list(paths))
        patch.setattr(install.os, "getresuid", lambda: (0, 0, 0))
        patch.setattr(install.os, "getresgid", lambda: (0, 0, 0))
        def observed(path, *args, **kwargs):
            if str(path).startswith(("/proc/1/ns/", "/proc/thread-self/ns/")):
                return SimpleNamespace(st_dev=1, st_ino=2 if fault == "namespace" and str(path).startswith("/proc/1/") else 1)
            return real_stat(path, *args, **kwargs)
        patch.setattr(install.os, "stat", observed)
        if fault == "uid": patch.setattr(install.os, "getresuid", lambda: (1000, 0, 0))
        elif fault == "gid": patch.setattr(install.os, "getresgid", lambda: (0, 1000, 0))
        elif fault == "isolation": patch.setattr(install.sys, "flags", SimpleNamespace(isolated=0, no_site=1, dont_write_bytecode=1))
        elif fault == "minor": patch.setattr(install.sys, "version_info", (3, 13, 0))
        elif fault == "base_prefix": patch.setattr(install.sys, "base_prefix", "/wrong")
        elif fault == "alias": patch.setattr(install.sys, "executable", prefix + "/bin/python3")
        elif fault == "path": patch.setattr(install.sys, "path", [*paths, "/checkout"])
        if fault == "none":
            install._runtime(None)
            install._runtime(profile)
            assert install._layout(profile) == (executable, prefix, paths)
        else:
            with pytest.raises(ValueError): install._runtime(profile)


def test_concurrent_first_installers_have_one_exclusive_claim(candidate, native, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    barrier = threading.Barrier(2)
    mkdir = install._Tree.mkdir
    def synchronized(tree, path, mode):
        if path == "/" + install.ARCHIVE_ROOT: barrier.wait(timeout=5)
        return mkdir(tree, path, mode)
    monkeypatch.setattr(install._Tree, "mkdir", synchronized)
    def attempt():
        try: return deliver(candidate)["files_installed"]
        except install.InstallUnavailable: return False
    before = len(os.listdir("/proc/thread-self/fd"))
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(lambda _: attempt(), range(2)))
    assert sorted(outcomes) == [False, True]
    assert native.manifest.read_bytes() == candidate.artifact.manifest
    assert {p.name for p in native.bundle.iterdir()} == broker.FILES
    assert len(os.listdir("/proc/thread-self/fd")) == before



def test_entry_refuses_unprivileged_checkout_without_mutation(tmp_path):
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(REPO / "scripts/swan_fleet_install.py"),
        "--archive", str(tmp_path / "missing.tar"), "--policy", str(tmp_path / "missing.json"),
        "--archive-sha256", "a" * 64, "--source-commit", "b" * 40], capture_output=True, text=True)
    assert result.returncode == 78 and not result.stdout
    assert "preserve and inspect" in result.stderr
    assert not list(tmp_path.iterdir())


def test_changed_temporary_bytes_before_metadata_capture_cannot_be_published(candidate, native, monkeypatch):
    original = os.fsync
    altered = False
    def fsync(fd):
        nonlocal altered
        original(fd)
        info = os.fstat(fd)
        if not altered and stat.S_ISREG(info.st_mode):
            os.pwrite(fd, b"!", 0)
            altered = True
    monkeypatch.setattr(install.os, "fsync", fsync)
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert altered and not native.manifest.exists()


@pytest.mark.parametrize("candidate", list(broker.PYTHON_PREFIXES), indirect=True)
def test_each_closed_profile_uses_its_exact_binary(candidate, native):
    assert deliver(candidate)["python_profile"] == candidate.profile
    value = json.loads(native.manifest.read_bytes())
    assert value["python_profile"] == candidate.profile


def test_existing_protected_config_directory_preserves_unrelated_files(candidate, native):
    native.config.mkdir(mode=0o700)
    retained = native.config / "retained-policy.json"
    retained.write_bytes(b"preserve this")
    retained.chmod(0o600)
    assert deliver(candidate)["files_installed"] is True
    assert retained.read_bytes() == b"preserve this"


@pytest.mark.parametrize("fault", ["symlink", "hardlink", "fifo", "relative", "empty", "oversize"])
def test_candidate_file_refusals_do_not_create_targets(candidate, native, fault):
    path = candidate.archive
    if fault == "symlink":
        retained = path.with_suffix(".retained")
        path.rename(retained)
        path.symlink_to(retained)
    elif fault == "hardlink": os.link(path, path.with_suffix(".retained"))
    elif fault == "fifo":
        path.unlink()
        os.mkfifo(path)
    elif fault == "relative": candidate.archive = Path("relative.tar")
    elif fault == "empty": path.write_bytes(b"")
    elif fault == "oversize": path.write_bytes(b"x" * (install.MAX_ARCHIVE_BYTES + 1))
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert not native.bundle.exists() and not native.config.exists()
    assert len(os.listdir("/proc/thread-self/fd")) == before


def test_trusted_archive_pin_does_not_execute_its_python_payload(candidate, native):
    # This synthetic archive is explicitly not a Git publication proof.
    rows = dict(candidate.members)
    name = "swan_fleet_gate.py"
    raw = b'raise RuntimeError("installation must never import candidate code")\n'
    rows[install.ARCHIVE_ROOT + "/" + name] = raw
    value = json.loads(rows[install.MANIFEST_MEMBER])
    value["files"][name] = digest(raw)
    rows[install.MANIFEST_MEMBER] = (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()
    archive = pack(rows)
    candidate.archive.write_bytes(archive)
    candidate.expected = digest(archive)
    assert deliver(candidate)["files_installed"] is True
    assert (native.bundle / name).read_bytes() == raw
    assert verify(candidate)["installed_files_match"] is True


def test_installer_imports_only_standard_library():
    tree = ast.parse((REPO / "scripts/swan_fleet_install.py").read_bytes())
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import): names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.module is not None
            names.add(node.module.split(".")[0])
    assert names <= sys.stdlib_module_names | {"__future__"}


def test_current_interpreter_observation_binds_actual_kernel_inode(tmp_path):
    current = os.open(sys.executable, os.O_RDONLY | os.O_CLOEXEC)
    path = tmp_path / "not-python"
    path.write_bytes(b"\x7fELFfixture")
    other = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        install._current_interpreter(current)
        with pytest.raises(ValueError): install._current_interpreter(other)
    finally:
        os.close(other)
        os.close(current)


@pytest.mark.parametrize("point", ["after_manifest", "close"])
def test_late_failure_preserves_complete_delivery_without_success(candidate, native, monkeypatch, point):
    if point == "after_manifest":
        original = install._Tree.publish
        def publish(tree, path, raw, mode):
            original(tree, path, raw, mode)
            if path == "/" + install.MANIFEST_MEMBER:
                raise ValueError("late observation unavailable")
        monkeypatch.setattr(install._Tree, "publish", publish)
    else:
        original = install._Tree.close
        def close(tree):
            original(tree)
            raise ValueError("late close unavailable")
        monkeypatch.setattr(install._Tree, "close", close)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert native.manifest.read_bytes() == candidate.artifact.manifest
    assert {p.name for p in native.bundle.iterdir()} == broker.FILES
    assert len(os.listdir("/proc/thread-self/fd")) == before


def verify(candidate):
    return install.verify_installation(candidate.archive, candidate.policy,
        expected_archive_sha256=candidate.expected, source_commit=candidate.sha)


@pytest.mark.parametrize("candidate", list(broker.PYTHON_PREFIXES), indirect=True)
def test_verify_existing_delivery_reads_exact_pins_without_writes(candidate, native, monkeypatch):
    deliver(candidate)
    sibling = native.config / "retained-policy.json"
    sibling.write_bytes(b"not part of the installed broker bundle")
    before = {p: (p.read_bytes(), p.stat()) for p in native.root.rglob("*") if p.is_file()}
    fd_count = len(os.listdir("/proc/thread-self/fd"))
    original_open = os.open
    def readonly_open(path, flags, *args, **kwargs):
        assert not flags & (os.O_CREAT | os.O_TRUNC | os.O_WRONLY | os.O_RDWR)
        return original_open(path, flags, *args, **kwargs)
    def forbidden(*args, **kwargs):
        pytest.fail("verification attempted a filesystem mutation")
    with monkeypatch.context() as patch:
        patch.setattr(install.os, "open", readonly_open)
        for name in ("write", "pwrite", "mkdir", "chmod", "fchmod", "chown", "fchown",
                "link", "unlink", "rename", "replace", "rmdir", "fsync"):
            patch.setattr(install.os, name, forbidden)
        result = verify(candidate)
    assert result == {"source_commit": candidate.sha, "archive_sha256": candidate.expected,
        "python_profile": candidate.profile, "python_sha256": digest(candidate.binary),
        "policy_sha256": digest(candidate.policy.read_bytes()), "source_files": 29,
        "installed_files_match": True, "files_installed": False,
        "services_started": False, "production_authority": False}
    assert {p for p in native.root.rglob("*") if p.is_file()} == set(before)
    for path, (raw, stamp) in before.items():
        observed = path.stat()
        assert path.read_bytes() == raw
        for field in ("st_dev", "st_ino", "st_uid", "st_gid", "st_mode", "st_nlink",
                "st_size", "st_mtime_ns", "st_ctime_ns"):
            assert getattr(observed, field) == getattr(stamp, field)
    assert len(os.listdir("/proc/thread-self/fd")) == fd_count


@pytest.mark.parametrize("fault", ["absent", "missing_source", "missing_policy", "missing_manifest",
    "extra", "source", "source_tail", "policy", "manifest", "interpreter", "archive_pin",
    "source_pin", "input_policy", "source_mode", "policy_mode", "manifest_mode", "parent_mode",
    "symlink", "parent_symlink", "hardlink", "fifo", "directory", "acl", "context"])
def test_verify_refuses_drift_without_repair(candidate, native, monkeypatch, fault):
    if fault != "absent": deliver(candidate)
    target = native.bundle / "swan_fleet_gate.py"
    if fault.startswith("missing_"):
        {"missing_source": target, "missing_policy": native.config / "broker.json",
            "missing_manifest": native.manifest}[fault].unlink()
    elif fault == "extra": (native.bundle / "unreviewed.py").write_bytes(b"raise RuntimeError()\n")
    elif fault == "source": target.write_bytes(b"raise RuntimeError()\n")
    elif fault == "source_tail": target.write_bytes(target.read_bytes() + b"# extra\n")
    elif fault == "policy": (native.config / "broker.json").write_bytes(b"changed")
    elif fault == "manifest": native.manifest.write_bytes(b"changed")
    elif fault == "interpreter": native.binary.write_bytes(b"\x7fELFchanged")
    elif fault == "archive_pin": candidate.expected = "0" * 64
    elif fault == "source_pin": candidate.sha = "0" * 40
    elif fault == "input_policy": candidate.policy.write_bytes(b"changed")
    elif fault == "source_mode": target.chmod(0o600)
    elif fault == "policy_mode": (native.config / "broker.json").chmod(0o644)
    elif fault == "manifest_mode": native.manifest.chmod(0o640)
    elif fault == "parent_mode": native.bundle.chmod(0o777)
    elif fault == "symlink":
        retained = native.root / "retained-source"
        target.rename(retained)
        target.symlink_to(retained)
    elif fault == "parent_symlink":
        retained = native.root / "retained-bundle"
        native.bundle.rename(retained)
        native.bundle.symlink_to(retained, target_is_directory=True)
    elif fault == "hardlink": os.link(target, native.root / "retained-source")
    elif fault in {"fifo", "directory"}:
        target.unlink()
        if fault == "fifo": os.mkfifo(target)
        else: target.mkdir()
    elif fault == "acl": monkeypatch.setattr(install.os, "listxattr", lambda fd: ["system.posix_acl_access"])
    elif fault == "context":
        monkeypatch.setattr(install, "_runtime", lambda p: (_ for _ in ()).throw(ValueError("context")))
    before = {str(p): p.lstat() for p in native.root.rglob("*")}
    fd_count = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(install.InstallUnavailable, match="preserve and inspect"):
        verify(candidate)
    after = {str(p): p.lstat() for p in native.root.rglob("*")}
    assert after.keys() == before.keys()
    for path, stamp in before.items():
        for field in ("st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns"):
            assert getattr(after[path], field) == getattr(stamp, field)
    assert len(os.listdir("/proc/thread-self/fd")) == fd_count


@pytest.mark.parametrize("fault", ["source", "policy", "manifest", "interpreter", "parent", "extra",
    "deadline", "current_interpreter", "close"])
def test_verify_retains_custody_and_refuses_late_failure(candidate, native, monkeypatch, fault):
    deliver(candidate)
    original = install._Tree.compare
    calls = 0
    def compare(tree, target, raw, mode):
        nonlocal calls
        original(tree, target, raw, mode)
        calls += 1
        if target == "/" + install.MANIFEST_MEMBER:
            if fault in {"source", "policy", "manifest", "interpreter"}:
                path = {"source": native.bundle / "swan_fleet_gate.py",
                    "policy": native.config / "broker.json", "manifest": native.manifest,
                    "interpreter": native.binary}[fault]
                path.write_bytes(path.read_bytes() + b" ")
            elif fault == "parent":
                native.bundle.rename(native.bundle.with_name("retained-bundle"))
                native.bundle.mkdir()
            elif fault == "extra": (native.bundle / "late.py").write_bytes(b"# late\n")
            elif fault == "deadline": monkeypatch.setattr(install.time, "monotonic", lambda: 10**20)
            elif fault == "current_interpreter":
                monkeypatch.setattr(install, "_current_interpreter",
                    lambda fd: (_ for _ in ()).throw(ValueError("interpreter displaced")))
    monkeypatch.setattr(install._Tree, "compare", compare)
    if fault == "close":
        close = install._Tree.close
        def failed_close(tree):
            close(tree)
            raise ValueError("late close unavailable")
        monkeypatch.setattr(install._Tree, "close", failed_close)
    before = len(os.listdir("/proc/thread-self/fd"))
    with pytest.raises(install.InstallUnavailable): verify(candidate)
    assert calls == 31
    assert len(os.listdir("/proc/thread-self/fd")) == before


@pytest.mark.parametrize("complete", [True, False])
def test_verify_cli_routes_to_read_only_check(candidate, native, monkeypatch, capsys, complete):
    if complete: deliver(candidate)
    monkeypatch.setattr(install.sys, "argv", ["swan_fleet_install.py", "--verify-only",
        "--archive", str(candidate.archive), "--policy", str(candidate.policy),
        "--archive-sha256", candidate.expected, "--source-commit", candidate.sha])
    assert install.main() == (0 if complete else 78)
    output = capsys.readouterr()
    if complete:
        value = json.loads(output.out)
        assert value["installed_files_match"] is True and value["files_installed"] is False
        assert not output.err
    else:
        assert not output.out and "preserve and inspect" in output.err
        assert not native.bundle.exists() and not native.config.exists()


@pytest.mark.parametrize("target_name", ["source", "policy", "manifest"])
@pytest.mark.parametrize("fault", ["short_read", "read_error", "early_eof", "same_size", "replacement"])
def test_verify_checks_read_bytes_and_retained_identity(candidate, native, monkeypatch, target_name, fault):
    deliver(candidate)
    target = {"source": native.bundle / "swan_fleet_gate.py",
        "policy": native.config / "broker.json", "manifest": native.manifest}[target_name]
    stamp, raw = target.stat(), target.read_bytes()
    original = os.read
    changed = False
    def read(fd, size):
        nonlocal changed
        info = os.fstat(fd)
        if (info.st_dev, info.st_ino) != (stamp.st_dev, stamp.st_ino): return original(fd, size)
        if fault == "short_read": return original(fd, min(size, 43))
        if fault == "read_error": raise OSError("private read detail")
        if fault == "early_eof": return b""
        block = original(fd, size)
        if not changed:
            changed = True
            if fault == "same_size": target.write_bytes(b"!" + raw[1:])
            else:
                target.rename(native.root / "retained-checked-file")
                target.write_bytes(raw)
                target.chmod(stat.S_IMODE(stamp.st_mode))
        return block
    monkeypatch.setattr(install.os, "read", read)
    before = len(os.listdir("/proc/thread-self/fd"))
    if fault == "short_read": assert verify(candidate)["installed_files_match"] is True
    else:
        with pytest.raises(install.InstallUnavailable) as error: verify(candidate)
        assert "private read detail" not in str(error.value)
        if fault in {"same_size", "replacement"}: assert changed
    assert len(os.listdir("/proc/thread-self/fd")) == before


def test_verify_does_not_report_an_install_after_manifest_last_failure(candidate, native, monkeypatch):
    publish = install._Tree.publish
    def uncertain_publish(tree, path, raw, mode):
        publish(tree, path, raw, mode)
        if path == "/" + install.MANIFEST_MEMBER: raise ValueError("late installation observation failed")
    with monkeypatch.context() as patch:
        patch.setattr(install._Tree, "publish", uncertain_publish)
        with pytest.raises(install.InstallUnavailable): deliver(candidate)
    assert native.manifest.exists()
    result = verify(candidate)
    assert result["installed_files_match"] is True and result["files_installed"] is False
    assert result["services_started"] is False and result["production_authority"] is False
    with pytest.raises(install.InstallUnavailable): deliver(candidate)
