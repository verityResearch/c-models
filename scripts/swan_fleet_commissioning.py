"""Protected commissioning composition and private three-slot transaction.

Only the separate authenticated cold recovery entry may invoke composition.
No runner activation lives here. Fixed stopped-launcher preparation permits
only a pinned daemon-reload and cannot replace complete broker maintenance.
The caller retains source/input custody throughout both separate operations.
All old bytes remain in fixed protected staging slots. Unknown prefixes stop.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import re
from pathlib import Path, PurePosixPath
import stat
import threading
from contextlib import contextmanager
from typing import Any, Callable, Iterator

import swan_fleet_assembly as assembly
import swan_fleet_config as config
import swan_fleet_install as install
import swan_fleet_labels as labels
from swan_fleet_operator import BROKER_PATH

SOURCE_STAGE = "/usr/local/libexec/.c-models-commissioning"
CONFIG_STAGE = "/etc/c-models-fleet/.commissioning"
_SLOTS = (
    ("source", "/" + install.ARCHIVE_ROOT, SOURCE_STAGE + "/source", "directory"),
    ("policy", install.POLICY_PATH, CONFIG_STAGE + "/broker.json", "file"),
    ("manifest", "/" + install.MANIFEST_MEMBER, CONFIG_STAGE + "/bootstrap.json", "file"),
)
_JOURNAL = SOURCE_STAGE + "/journal.json"
_COMPLETE = SOURCE_STAGE + "/complete.json"


def _json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def _names(tree: install._Tree, path: str, names: set[str], mode: int) -> None:
    fd = tree.directory(path)
    if stat.S_IMODE(os.fstat(fd).st_mode) != mode:
        raise ValueError("commissioning directory mode differs")
    with os.scandir(fd) as entries:
        observed = {entry.name for entry in entries}
    if observed != names:
        raise ValueError("commissioning inventory differs")
    tree.check()


def _sources(tree: install._Tree, path: str, delivery: install.Delivery) -> None:
    _names(tree, path, set(install.FILES), 0o755)
    for name, raw in delivery.sources:
        tree.compare(path + "/" + name, raw, 0o644)


def _exchange_nodes(tree: install._Tree, left: str, right: str) -> None:
    """Exchange held inodes atomically; never emulate with two renames."""
    tree.check()
    a, b = tree.nodes[left], tree.nodes[right]
    if (a.parent is None or b.parent is None or a.kind != b.kind
            or a.stamp[:2] == b.stamp[:2]):
        raise ValueError("invalid commissioning exchange")
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    if rename(a.parent, os.fsencode(a.name), b.parent, os.fsencode(b.name), 2):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code))
    changed = {}
    for old, new, source, target in ((left, right, a, b), (right, left, b, a)):
        named = os.stat(target.name, dir_fd=target.parent, follow_symlinks=False)
        stamp = install._metadata(source.fd, source.kind)
        same = stamp == source.stamp if source.kind == "directory" else stamp[:-1] == source.stamp[:-1]
        if not same or (named.st_dev, named.st_ino) != source.stamp[:2]:
            raise ValueError("commissioning exchange lost inode custody")
        for path, node in tree.nodes.items():
            if path == old:
                changed[new] = install._Node(node.fd, target.parent, target.name, node.kind, stamp)
            elif path.startswith(old + "/"):
                changed[new + path[len(old):]] = node
    for path in tuple(tree.nodes):
        if path in (left, right) or path.startswith(left + "/") or path.startswith(right + "/"):
            del tree.nodes[path]
    tree.nodes.update(changed)
    tree.check()
    os.fsync(a.parent)
    os.fsync(b.parent)
    tree.check()


def _pins(delivery: install.Delivery, policy: bytes) -> dict[str, str]:
    if type(delivery) is not install.Delivery or type(policy) is not bytes:
        raise ValueError("exact commissioning delivery required")
    if not 0 < len(policy) <= install.MAX_POLICY_BYTES or hashlib.sha256(policy).hexdigest() != delivery.policy_sha256:
        raise ValueError("commissioning policy pin differs")
    payload = {install.ARCHIVE_ROOT + "/" + name: raw for name, raw in delivery.sources}
    payload[install.MANIFEST_MEMBER] = delivery.manifest
    checked = install.inspect_release(install._archive(payload),
        expected_sha256=delivery.archive_sha256, source_commit=delivery.source_commit)
    if checked != delivery:
        raise ValueError("commissioning delivery differs from canonical archive")
    return {name: getattr(delivery, name) for name in (
        "source_commit", "archive_sha256", "policy_sha256", "python_profile", "python_sha256")}


def _read_journal(tree: install._Tree, path: str = _JOURNAL) -> bytes:
    parent = tree.directory(str(PurePosixPath(path).parent))
    if path not in tree.nodes:
        tree._open(path, parent, "file")
    node = tree.nodes[path]
    if node.kind != "file":
        raise ValueError("commissioning journal must be a file")
    fd = node.fd
    os.lseek(fd, 0, os.SEEK_SET)
    size = os.fstat(fd).st_size
    if not 0 < size <= 16384 or stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
        raise ValueError("commissioning journal bounds or mode")
    chunks = []
    remaining = size
    while remaining:
        tree.check()
        block = os.read(fd, remaining)
        if not block:
            raise ValueError("short commissioning journal")
        chunks.append(block)
        remaining -= len(block)
    if os.read(fd, 1):
        raise ValueError("commissioning journal grew")
    tree.check()
    return b"".join(chunks)


def _states(tree: install._Tree, slots: dict[str, Any],
        old: install.Delivery, new: install.Delivery, old_policy: bytes, new_policy: bytes) -> int:
    if type(slots) is not dict or set(slots) != {"source", "policy", "manifest"}:
        raise ValueError("invalid commissioning slot journal")
    old_ids, new_ids, current = [], [], []
    for name, target, staged, kind in _SLOTS:
        row = slots[name]
        if type(row) is not dict or set(row) != {"old", "new"}:
            raise ValueError("invalid commissioning slot row")
        for generation, identities in (("old", old_ids), ("new", new_ids)):
            pair = row[generation]
            if type(pair) is not list:
                raise ValueError("invalid commissioning journal identity")
            identities.append(tuple(pair))
        for path in (target, staged):
            if path not in tree.nodes:
                tree._open(path, tree.directory(str(PurePosixPath(path).parent)), kind)
        current.append(tuple(tree.nodes[path].stamp[:2] for path in (target, staged)))
    prefix = install.commissioning_prefix(tuple(old_ids), tuple(new_ids), tuple(current))
    for index, (name, target, staged, kind) in enumerate(_SLOTS):
        versions = ((new, new_policy), (old, old_policy)) if index < prefix else ((old, old_policy), (new, new_policy))
        for path, (delivery, policy) in zip((target, staged), versions, strict=True):
            if kind == "directory":
                _sources(tree, path, delivery)
            else:
                tree.compare(path, policy if name == "policy" else delivery.manifest, 0o600)
    tree.check()
    return prefix


def _require_staged_offline(controller: labels.LabelController) -> None:
    """Observe only the declared staged Maple registration; not provider exclusion.

    The protected caller must already hold actual maintenance custody and
    serialize out-of-band administration. GET observations are not a remote lock.
    """
    if type(controller) is not labels.LabelController:
        raise labels.FleetUnavailable("concrete commissioning label controller required")
    controller._check()
    policy = controller.policy
    labels.validate_policy(policy)
    if policy.host != "maple" or len(policy.runners) != 1:
        raise labels.FleetUnavailable("commissioning requires the declared staged Maple role")
    binding = policy.runners[0]
    staged_labels = {
        "self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family"}
    trusted_labels = {
        "self-hosted", "Linux", "X64", "c-models-staged", "maple", "maple-family",
        "trusted-push", "c-models-ci", "c-models-linux-complete", "on"}
    if ((binding.runner_id, binding.name, binding.role, binding.kind)
            != (36, "maple-family", "family", "staged")
            or frozenset(binding.base_labels) not in {
                frozenset(staged_labels), frozenset(trusted_labels)}):
        raise labels.FleetUnavailable("commissioning staging identity differs")
    if not controller.gate._drained():
        raise labels.FleetUnavailable("commissioning requires persistent drain")
    budget = labels.account._Budget()
    for _ in range(2):
        inventory = controller._inventory(budget)
        host_rows = {number: runner for number, runner in inventory.items()
            if runner.name.casefold().startswith(policy.host + "-")
            or policy.host in {label.casefold() for label in runner.labels}
            or number == binding.runner_id}
        if set(host_rows) != {binding.runner_id}:
            raise labels.FleetUnavailable("host runner coverage differs from reviewed policy")
        actual = inventory.get(binding.runner_id)
        if (actual is None or actual.name != binding.name or actual.os != "linux"
                or not actual.labels <= frozenset(trusted_labels)):
            raise labels.FleetUnavailable("commissioning staging labels differ")
        view = {binding.runner_id: actual}
        if any(row.status != "offline" or row.busy for row in view.values()):
            raise labels.FleetBusy("commissioning requires an offline idle registration")
        controller._check()
        if not controller.gate._drained():
            raise labels.FleetUnavailable("commissioning drain disappeared")
        budget.check()


def _require_admission_absent(tree: install._Tree) -> None:
    """Hold protected parents and reject every entry, including dangling symlinks."""
    tree.check()
    tree.absent(BROKER_PATH)
    tree.check()


def _transaction(tree: install._Tree, old: install.Delivery, new: install.Delivery,
        old_policy: bytes, new_policy: bytes, *, scope_sha256: str,
        require: Callable[[], None], recover: bool) -> None:
    """Caller-owned custody; private primitive, not an admission or installation API."""
    require()
    if type(recover) is not bool or not install._sha(scope_sha256):
        raise ValueError("invalid commissioning transaction scope")
    binding = {"schema": 1, "scope_sha256": scope_sha256,
        "old": _pins(old, old_policy), "new": _pins(new, new_policy)}
    if (old.archive_sha256 == new.archive_sha256
            or (old.python_profile, old.python_sha256) != (new.python_profile, new.python_sha256)):
        raise ValueError("commissioning must retain the interpreter and replace delivery")
    if not recover:
        tree.absent(SOURCE_STAGE)
        tree.absent(CONFIG_STAGE)
        _sources(tree, "/" + install.ARCHIVE_ROOT, old)
        tree.compare(install.POLICY_PATH, old_policy, 0o600)
        tree.compare("/" + install.MANIFEST_MEMBER, old.manifest, 0o600)
        require()
        tree.mkdir(SOURCE_STAGE, 0o700)
        tree.mkdir(CONFIG_STAGE, 0o700)
        tree.mkdir(SOURCE_STAGE + "/source", 0o755)
        for name, raw in new.sources:
            tree.publish(SOURCE_STAGE + "/source/" + name, raw, 0o644)
        tree.publish(CONFIG_STAGE + "/broker.json", new_policy, 0o600)
        tree.publish(CONFIG_STAGE + "/bootstrap.json", new.manifest, 0o600)
        slots = {name: {"old": list(tree.nodes[target].stamp[:2]),
            "new": list(tree.nodes[staged].stamp[:2])} for name, target, staged, _ in _SLOTS}
        _states(tree, slots, old, new, old_policy, new_policy)
        tree.publish(_JOURNAL, _json({**binding, "slots": slots}), 0o600)
    complete = tree.exists(_COMPLETE)
    _names(tree, SOURCE_STAGE, {"source", "journal.json"} | ({"complete.json"} if complete else set()), 0o700)
    _names(tree, CONFIG_STAGE, {"broker.json", "bootstrap.json"}, 0o700)
    raw = _read_journal(tree)
    journal = json.loads(raw, object_pairs_hook=install._unique)
    if (type(journal) is not dict or set(journal) != set(binding) | {"slots"}
            or _json(journal) != raw or _json({k: v for k, v in journal.items() if k != "slots"}) != _json(binding)):
        raise ValueError("commissioning journal binding differs")
    slots = journal["slots"]
    prefix = _states(tree, slots, old, new, old_policy, new_policy)
    receipt = _json({"schema": 1, "journal_sha256": hashlib.sha256(raw).hexdigest(),
        "files_replaced": True, "production_authority": False})
    if complete:
        if prefix != 3:
            raise ValueError("completed commissioning has incomplete slots")
        tree.compare(_COMPLETE, receipt, 0o600)
    for index, (_, target, staged, _) in enumerate(_SLOTS):
        require()
        prefix = _states(tree, slots, old, new, old_policy, new_policy)
        if prefix <= index:
            _exchange_nodes(tree, target, staged)
        _states(tree, slots, old, new, old_policy, new_policy)
    require()
    if not complete:
        tree.publish(_COMPLETE, receipt, 0o600)
    tree.compare(_COMPLETE, receipt, 0o600)
    tree.check()


# This entry is for the authenticated recovery bootstrap only. These fixed
# inputs are retained by that caller; no discovery, enrollment or rollback.
INPUT_ROOT = "/opt/c-models-fleet-recovery/inputs"
GATE_ROOT = "/var/lib/c-models-fleet/gate"
STAGED_UNIT = "c-models-maple-staged.service"
STAGED_UNIT_PATH = "/etc/systemd/system/" + STAGED_UNIT
DENIAL_PRE = ("{ path=/bin/false ; argv[]=/bin/false ; ignore_errors=no ; "
    "start_time=[n/a] ; stop_time=[n/a] ; pid=0 ; code=(null) ; status=0/0 }")
_PIN_FIELDS = {"source_commit", "archive_sha256", "policy_sha256", "python_profile", "python_sha256"}
_RECOVERY_EXTRA = {"swan_fleet_install.py", "swan_fleet_commissioning.py", "swan_fleet_recovery.py"}



LAUNCH_PATH = "/etc/c-models-fleet/maple-launch-v2.json"
LAUNCH_UNIT = "actions.runner.TonyRHouston-c-models.maple-family.service"
LAUNCH_UNIT_PATH = "/etc/systemd/system/" + LAUNCH_UNIT
LAUNCH_STAGE = "/etc/c-models-fleet/.launch-renewal"
LAUNCH_UNIT_STAGE = "/etc/systemd/system/.c-models-launch-renewal"
_LAUNCH_SLOTS = (
    ("policy", LAUNCH_PATH, LAUNCH_STAGE + "/launch.json", 0o600),
    ("unit", LAUNCH_UNIT_PATH, LAUNCH_UNIT_STAGE + "/launch.service", 0o644),
)
_LAUNCH_INPUTS = (
    ("old_policy_sha256", "old-launch.json", 65536),
    ("new_policy_sha256", "new-launch.json", 65536),
    ("old_unit_sha256", "old-launch.service", 16384),
    ("new_unit_sha256", "new-launch.service", 16384),
)
_LAUNCH_HASHES = tuple(key for key, _name, _limit in _LAUNCH_INPUTS)


def _launch_commands(cfg: assembly.launch.LaunchPolicy, pin: str) -> dict[str, str]:
    command = (cfg.python.path + " -I -B -S " + assembly.launch.HELPER_ROOT
        + "/swan_fleet_launch.py --policy " + LAUNCH_PATH + " --sha256 " + pin)
    return {"ExecStartPre": command + " --prepare-start", "ExecStart": command}


def _validate_launch_delta(scope: dict[str, Any], old_policy: bytes, new_policy: bytes,
        old_unit: bytes, new_unit: bytes) -> assembly.launch.LaunchPolicy:
    """Validate only reviewed boot and command hash renewal, without host actions."""
    hashes, pins = scope["launcher"], scope["maintenance_pins"]
    if (type(hashes) is not dict or set(hashes) != set(_LAUNCH_HASHES)
            or any(not install._sha(value) for value in hashes.values())
            or hashes["new_policy_sha256"] != pins["listener_policy_sha256"]):
        raise ValueError("closed launcher hashes and broker join required")
    for (key, _name, limit), raw in zip(
            _LAUNCH_INPUTS, (old_policy, new_policy, old_unit, new_unit), strict=True):
        if (type(raw) is not bytes or not 0 < len(raw) <= limit
                or hashlib.sha256(raw).hexdigest() != hashes[key]):
            raise ValueError("launcher input pin differs")
    old = assembly.launch.parse_launch_policy(old_policy)
    new = assembly.launch.parse_launch_policy(new_policy)
    if ((old.role, new.role, old.agent_name, new.agent_name) !=
            ("family", "family", "maple-family", "maple-family")
            or (old.host_boot_id, new.host_boot_id) != (pins["old_boot_id"], pins["new_boot_id"])
            or old.host_boot_id == new.host_boot_id):
        raise ValueError("fixed Maple launcher boot renewal required")
    before = json.loads(old_policy, object_pairs_hook=install._unique)
    after = json.loads(new_policy, object_pairs_hook=install._unique)
    before["host_context"]["boot_id"] = new.host_boot_id
    if _json(before) != _json(after):
        raise ValueError("launcher delta changes more than boot identity")
    old_pin, new_pin = hashes["old_policy_sha256"], hashes["new_policy_sha256"]
    lines = old_unit.decode("ascii", "strict").splitlines()
    for key, command in _launch_commands(old, old_pin).items():
        required = key + "=" + ("+" if key == "ExecStartPre" else "") + command
        if [line for line in lines if line.startswith(key + "=")] != [required]:
            raise ValueError("launcher unit command differs from fixed arguments")
    if (old_unit.count(old_pin.encode()) != 2
            or new_unit != old_unit.replace(old_pin.encode(), new_pin.encode())):
        raise ValueError("launcher unit delta is not exactly two command hashes")
    return new

def _scope(raw: bytes) -> tuple[dict[str, Any], dict[str, Any]]:
    """Decode the closed commissioning scope without constructing host guards."""
    if type(raw) is not bytes or not 0 < len(raw) <= 65536:
        raise ValueError("bounded commissioning scope required")
    def reject(_value: str) -> None:
        raise ValueError("noninteger commissioning number")
    envelope = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=install._unique,
        parse_float=reject, parse_constant=reject)
    if (type(envelope) is not dict or set(envelope) != {"schema_version", "recovery_source_commit",
            "python_profile", "python_sha256", "expires_at", "files", "commissioning"}
            or type(envelope["schema_version"]) is not int or envelope["schema_version"] != 1
            or type(envelope["expires_at"]) is not int
            or not 0 < envelope["expires_at"] <= 9999999999
            or envelope["python_profile"] != "cmodels-opt-3.12"
            or not install._sha(envelope["python_sha256"])
            or type(envelope["recovery_source_commit"]) is not str
            or install._OID.fullmatch(envelope["recovery_source_commit"]) is None
            or type(envelope["files"]) is not dict
            or set(envelope["files"]) != install.FILES | _RECOVERY_EXTRA
            or any(not install._sha(pin) for pin in envelope["files"].values())):
        raise ValueError("incomplete commissioning scope envelope")
    scope = envelope["commissioning"]
    if (type(scope) is not dict or type(scope.get("schema_version")) is not int
            or scope["schema_version"] not in (1, 2)):
        raise ValueError("exact staged Maple commissioning scope required")
    fields = {"schema_version", "host", "runner_id", "gate",
        "old", "new", "staged_unit_sha256", "libnetwork_socket"}
    if scope["schema_version"] == 2:
        fields.update({"maintenance_pins", "launcher"})
    if (set(scope) != fields
            or scope["host"] != "maple" or type(scope["runner_id"]) is not int or scope["runner_id"] != 36
            or not install._sha(scope["staged_unit_sha256"])
            or type(scope["libnetwork_socket"]) is not str
            or re.fullmatch(r"/var/run/docker/libnetwork/[0-9a-f]{12}\.sock",
                scope["libnetwork_socket"]) is None):
        raise ValueError("exact staged Maple commissioning scope required")
    if scope["schema_version"] == 2:
        install.validate_maintenance_pins(scope["maintenance_pins"])
        launcher = scope["launcher"]
        if (type(launcher) is not dict or set(launcher) != set(_LAUNCH_HASHES)
                or any(not install._sha(value) for value in launcher.values())
                or launcher["new_policy_sha256"] != scope["maintenance_pins"]["listener_policy_sha256"]):
            raise ValueError("closed launcher hashes and broker join required")
    for name in ("old", "new"):
        pins = scope[name]
        if (type(pins) is not dict or set(pins) != _PIN_FIELDS
                or type(pins["source_commit"]) is not str
                or install._OID.fullmatch(pins["source_commit"]) is None
                or any(not install._sha(pins[key]) for key in
                    ("archive_sha256", "policy_sha256", "python_sha256"))
                or (pins["python_profile"], pins["python_sha256"])
                    != (envelope["python_profile"], envelope["python_sha256"])):
            raise ValueError("complete unchanged-interpreter delivery pins required")
    if scope["new"]["source_commit"] != envelope["recovery_source_commit"]:
        raise ValueError("recovery and new delivery source commits differ")
    gate = scope["gate"]
    if (type(gate) is not dict or set(gate) != {"root", "directory", "identities"}
            or gate["root"] != GATE_ROOT or type(gate["identities"]) is not dict
            or set(gate["identities"]) != {*assembly.FleetGate.LOCKS, "identity.json"}):
        raise ValueError("original fixed gate binding required")
    for pair in (gate["directory"], *gate["identities"].values()):
        if (type(pair) is not list or len(pair) != 2
                or any(type(value) is not int or not 0 <= value < 2**64 for value in pair)
                or pair[1] == 0):
            raise ValueError("original gate device/inode identities required")
    return envelope, scope


def _require_gate(gate: assembly.FleetGate, expected: dict[str, Any]) -> None:
    gate._check_directory()
    gate._check_seal()
    if gate._directory is None:
        raise ValueError("original gate is closed")
    info = os.fstat(gate._directory)
    actual = {"root": str(gate.root), "directory": [info.st_dev, info.st_ino],
        "identities": {name: list(pair) for name, pair in gate._identities.items()}}
    if _json(actual) != _json(expected) or not gate._drained():
        raise ValueError("commissioning gate identity or drain differs")


def _require_denial_unit(tree: install._Tree, pin: str,
        tool: Callable[[tuple[str, ...]], bytes]) -> None:
    """Require the independently pinned historical denial unit to remain stopped."""
    def held_file() -> None:
        parent = tree.directory(str(PurePosixPath(STAGED_UNIT_PATH).parent))
        if STAGED_UNIT_PATH not in tree.nodes:
            tree._open(STAGED_UNIT_PATH, parent, "file")
        fd = tree.nodes[STAGED_UNIT_PATH].fd
        raw = os.pread(fd, 16385, 0)
        if not 0 < len(raw) <= 16384 or hashlib.sha256(raw).hexdigest() != pin:
            raise ValueError("historical staged unit pin differs")
        tree.compare(STAGED_UNIT_PATH, raw, 0o644)
    held_file()
    fields = assembly._STOP_FIELDS | {"FragmentPath", "DropInPaths", "ExecStartPre"}
    raw = tool((assembly.work_module._TOOLS["ctl"], "--system",
        "--no-ask-password", "show", STAGED_UNIT, "--all", "--no-pager",
        "--property=" + ",".join(sorted(fields))))
    if type(raw) is not bytes or len(raw) > 16384 or not raw.endswith(b"\n"):
        raise ValueError("bounded staged service observation required")
    rows = {}
    for line in raw.decode("ascii", "strict").splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in fields or key in rows:
            raise ValueError("staged service observation fields differ")
        rows[key] = value
    if (set(rows) != fields or rows["FragmentPath"] != STAGED_UNIT_PATH
            or rows["DropInPaths"] != "" or rows["ExecStartPre"] != DENIAL_PRE):
        raise ValueError("original staged denial service configuration differs")
    assembly._stopped_unit("".join(f"{key}={rows[key]}\n"
        for key in sorted(assembly._STOP_FIELDS)).encode(), STAGED_UNIT)
    held_file()


def _require_staged_unit(tree: install._Tree, owner: assembly.FleetAssembly, pin: str) -> None:
    _require_denial_unit(tree, pin, lambda argv: owner.work._tool("ctl", argv))


def _commission_inputs(raw_scope: bytes, source_check: Callable[[], None], recover: bool
        ) -> tuple[dict[str, Any], dict[str, Any], install.Delivery, install.Delivery,
            bytes, bytes, assembly.AssemblyPolicy, str]:
    """Share complete delivery/policy joins, not runtime guard construction."""
    source_check()
    if type(recover) is not bool:
        raise ValueError("explicit apply or recovery mode required")
    envelope, scope = _scope(raw_scope)
    deliveries, policies = [], []
    for generation in ("old", "new"):
        pins = scope[generation]
        archive = install._candidate(Path(INPUT_ROOT) / (generation + ".tar"), install.MAX_ARCHIVE_BYTES)
        policy = install._candidate(Path(INPUT_ROOT) / (generation + "-policy.json"), install.MAX_POLICY_BYTES)
        delivery = install.inspect_release(archive, expected_sha256=pins["archive_sha256"],
            source_commit=pins["source_commit"])
        if _pins(delivery, policy) != pins:
            raise ValueError("commissioning delivery differs from independent scope")
        deliveries.append(delivery)
        policies.append(policy)
        source_check()
    old, new = deliveries
    old_policy, new_policy = policies
    # A renewed, independently pinned invocation may change its deadline only.
    # All source, interpreter, delivery, policy, unit and gate identities persist.
    migration_sha256 = hashlib.sha256(_json({key: value for key, value in envelope.items()
        if key != "expires_at"})).hexdigest()
    if any(envelope["files"][name] != hashlib.sha256(raw).hexdigest() for name, raw in new.sources):
        raise ValueError("recovery broker bytes differ from pinned new delivery")
    install.validate_commissioning_delta(old_policy, new_policy,
        old_sha256=old.policy_sha256, new_sha256=new.policy_sha256,
        source_commit=new.source_commit, libnetwork_socket=scope["libnetwork_socket"],
        maintenance_pins=scope.get("maintenance_pins"))
    policy = config.decode_policy(new_policy)
    if policy.state_root != scope["gate"]["root"]:
        raise ValueError("decoded policy and original gate differ")
    if scope["schema_version"] == 2:
        old_document = json.loads(old_policy, object_pairs_hook=install._unique)
        if old_document["assembly"]["listener_pins"] != [["family", {
                "path": LAUNCH_PATH, "sha256": scope["launcher"]["old_policy_sha256"]}]]:
            raise ValueError("old launcher hash differs from old broker policy")
    source_check()
    return envelope, scope, old, new, old_policy, new_policy, policy, migration_sha256


def commission(raw_scope: bytes, *, source_check: Callable[[], None],
        recover: bool) -> dict[str, Any]:
    """Compose full maintenance and three-slot recovery; never activate CI.

    Launcher preparation is not a substitute for any of these guards.
    Scope approval and serialized root/provider administration remain external.
    """
    envelope, scope, old, new, old_policy, new_policy, policy, migration_sha256 = (
        _commission_inputs(raw_scope, source_check, recover))
    # Observe and retain the original gate before constructing the actual owner;
    # a fresh same-path gate must not adopt a previous journal or be enrolled.
    with assembly.FleetGate(Path(policy.state_root), owner_uid=assembly.ROOT_UID) as observed:
        _require_gate(observed, scope["gate"])
        with assembly.FleetAssembly(policy) as owner:
            _require_gate(owner.gate, scope["gate"])
            with owner.maintenance(not_after_utc=envelope["expires_at"]) as window:
                def custody() -> None:
                    source_check()
                    window._custody()
                    _require_gate(observed, scope["gate"])
                    _require_gate(owner.gate, scope["gate"])
                tree = install._Tree(custody)
                try:
                    def require() -> None:
                        custody()
                        _require_staged_offline(owner.labels)
                        _require_staged_unit(tree, owner, scope["staged_unit_sha256"])
                        _require_admission_absent(tree)
                        custody()
                    require()
                    _transaction(tree, old, new, old_policy, new_policy,
                        scope_sha256=migration_sha256,
                        require=require, recover=recover)
                    require()
                    # Independent fresh descriptor tree and original archive/pins;
                    # successful completion-file publication is not sufficient.
                    compared = install.verify_installation(Path(INPUT_ROOT) / "new.tar",
                        Path(INPUT_ROOT) / "new-policy.json",
                        expected_archive_sha256=new.archive_sha256, source_commit=new.source_commit)
                    if compared.get("installed_files_match") is not True:
                        raise ValueError("independent installed comparison unavailable")
                    require()
                finally:
                    tree.close()
                custody()
            source_check()
            _require_gate(observed, scope["gate"])
        source_check()
        _require_gate(observed, scope["gate"])
    source_check()
    return {"files_replaced": True, "source_commit": new.source_commit,
        "archive_sha256": new.archive_sha256, "scope_sha256": hashlib.sha256(raw_scope).hexdigest(),
        "migration_sha256": migration_sha256,
        "services_started": False, "labels_changed": False, "production_authority": False}


@contextmanager
def _launch_custody(gate: assembly.FleetGate, expected: dict[str, Any], expires: int,
        source_check: Callable[[], None]) -> Iterator[tuple[Callable[[], None], float]]:
    """Narrow stopped preparation exclusion, never a maintenance/readiness token."""
    assembly._root()
    wall, mono = assembly._clock()
    if type(expires) is not int or not wall < expires <= wall + 3600:
        raise assembly.FleetUnavailable("explicit launcher expiry within one hour required")
    deadline = min(mono + 60, mono + expires - wall)
    pid, thread = os.getpid(), threading.get_ident()
    _require_gate(gate, expected)
    drain = os.stat("drain", dir_fd=gate._directory, follow_symlinks=False)
    drain_identity = drain.st_dev, drain.st_ino
    with assembly.lifecycle.CoordinatorOwnership(gate) as ownership:
        with gate._transition():
            with gate._lease(exclusive=True) as lease:
                fd = lease._descriptor
                if fd is None:
                    raise assembly.FleetUnavailable("launcher work lease is closed")
                stamp = os.fstat(fd)
                inode = stamp.st_dev, stamp.st_ino
                def check() -> None:
                    nonlocal wall, mono
                    source_check()
                    now_wall, now_mono = assembly._clock()
                    if (os.getpid() != pid or threading.get_ident() != thread
                            or now_wall < wall or now_wall >= expires or now_mono < mono
                            or now_mono >= deadline or lease._descriptor != fd):
                        raise assembly.FleetUnavailable("launcher custody expired or changed")
                    wall, mono = now_wall, now_mono
                    ownership.require(gate)
                    _require_gate(gate, expected)
                    drain = os.stat("drain", dir_fd=gate._directory, follow_symlinks=False)
                    if (drain.st_dev, drain.st_ino) != drain_identity:
                        raise assembly.FleetUnavailable("original launcher drain inode changed")
                    info = os.fstat(fd)
                    if (info.st_dev, info.st_ino) != inode or os.get_inheritable(fd):
                        raise assembly.FleetUnavailable("launcher lease descriptor changed")
                    with open(f"/proc/thread-self/fdinfo/{fd}", encoding="ascii") as stream:
                        raw = stream.read(4097)
                    locks = [line for line in raw.splitlines() if line.startswith("lock:")]
                    match = None if len(locks) != 1 else re.fullmatch(
                        r"lock:\s+[1-9][0-9]*:\s+FLOCK\s+ADVISORY\s+WRITE\s+([1-9][0-9]*)\s+"
                        r"([0-9a-f]+):([0-9a-f]+):([0-9]+)\s+0\s+EOF", locks[0])
                    if (len(raw) > 4096 or match is None or tuple(int(match[n], 16 if n in (2, 3) else 10)
                            for n in (1, 2, 3, 4)) !=
                            (pid, os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)):
                        raise assembly.FleetUnavailable("original launcher exclusive kernel lease unavailable")
                check()
                yield check, deadline
                check()
            source_check()
            ownership.require(gate)
            _require_gate(gate, expected)
        source_check()
        ownership.require(gate)
        _require_gate(gate, expected)
    source_check()
    _require_gate(gate, expected)


def _launch_tool(policy: assembly.AssemblyPolicy, argv: tuple[str, ...],
        check: Callable[[], None], deadline: float) -> bytes:
    """Use the reviewed held systemctl ELF with bounded, custody-bracketed I/O."""
    check()
    tool = assembly.work_module
    budget = tool.account._Budget()
    budget.deadline = min(budget.deadline, deadline)
    path = tool._TOOLS["ctl"]
    if (argv[:3] != (path, "--system", "--no-ask-password")
            or not (argv[3:] == ("daemon-reload",)
                or (len(argv) == 8 and argv[3] == "show" and argv[4] in (STAGED_UNIT, LAUNCH_UNIT)
                    and argv[5:7] == ("--all", "--no-pager") and argv[7].startswith("--property=")))):
        raise ValueError("launcher manager operation outside fixed scope")
    with tool.protected._anchored(path, "file") as fd:
        tool.queries._binary(fd, policy.work.systemctl_sha256, budget)
        check()
        raw = tool.queries._query(fd, argv, budget, 16384)
        tool.queries._binary(fd, policy.work.systemctl_sha256, budget)
    check()
    budget.check()
    return raw


def _require_launch_unit(cfg: assembly.launch.LaunchPolicy, hashes: dict[str, str],
        tool: Callable[[tuple[str, ...]], bytes], *, prefix: int, final: bool) -> None:
    fields = assembly._STOP_FIELDS | {"UnitFileState", "FragmentPath", "DropInPaths", "ExecStartPre", "ExecStart"}
    raw = tool((assembly.work_module._TOOLS["ctl"], "--system", "--no-ask-password",
        "show", LAUNCH_UNIT, "--all", "--no-pager", "--property=" + ",".join(sorted(fields))))
    if type(raw) is not bytes or len(raw) > 16384 or not raw.endswith(b"\n"):
        raise ValueError("bounded launcher service observation required")
    rows = {}
    for line in raw.decode("ascii", "strict").splitlines():
        key, separator, value = line.partition("=")
        if not separator or key not in fields or key in rows:
            raise ValueError("launcher service fields differ")
        rows[key] = value
    if (set(rows) != fields or rows["UnitFileState"] != "disabled"
            or rows["FragmentPath"] != LAUNCH_UNIT_PATH or rows["DropInPaths"] != ""):
        raise ValueError("launcher must remain fixed, disabled and without drop-ins")
    allowed = (hashes["new_policy_sha256"],) if final else (
        (hashes["old_policy_sha256"],) if prefix < 2 else
        (hashes["old_policy_sha256"], hashes["new_policy_sha256"]))
    def commands_match(pin: str) -> bool:
        return all(rows[key] == ("{ path=" + cfg.python.path + " ; argv[]=" + command
            + " ; ignore_errors=no ; start_time=[n/a] ; stop_time=[n/a] ; "
            "pid=0 ; code=(null) ; status=0/0 }")
            for key, command in _launch_commands(cfg, pin).items())
    if not any(commands_match(pin) for pin in allowed):
        raise ValueError("launcher effective command hashes differ")
    if prefix == 2 and not final and rows["NeedDaemonReload"] in ("yes", "no"):
        rows["NeedDaemonReload"] = "no"  # Only the known final on-disk prefix may await reload.
    assembly._stopped_unit("".join(f"{key}={rows[key]}\n"
        for key in sorted(assembly._STOP_FIELDS)).encode(), LAUNCH_UNIT)


def _launch_states(tree: install._Tree, slots: dict[str, Any],
        values: tuple[bytes, bytes, bytes, bytes]) -> int:
    if type(slots) is not dict or set(slots) != {"policy", "unit"}:
        raise ValueError("invalid launcher slot journal")
    identities, states = [], []
    for index, (name, target, staged, mode) in enumerate(_LAUNCH_SLOTS):
        row = slots[name]
        if type(row) is not dict or set(row) != {"old", "new"}:
            raise ValueError("invalid launcher journal row")
        pairs = []
        for generation in ("old", "new"):
            pair = row[generation]
            if (type(pair) is not list or len(pair) != 2
                    or any(type(value) is not int or not 0 <= value < 2**64 for value in pair)
                    or pair[1] == 0):
                raise ValueError("invalid launcher journal identity")
            pairs.append(tuple(pair))
        identities.extend(pairs)
        for path in (target, staged):
            if path not in tree.nodes:
                tree._open(path, tree.directory(str(PurePosixPath(path).parent)), "file")
        current = tuple(tree.nodes[path].stamp[:2] for path in (target, staged))
        if current == tuple(pairs): state = 0
        elif current == tuple(reversed(pairs)): state = 1
        else: raise ValueError("launcher inode outside journal")
        states.append(state)
        before, after = values[index * 2:index * 2 + 2]
        for path, raw in zip((target, staged), (after, before) if state else (before, after), strict=True):
            tree.compare(path, raw, mode)
    if len(set(identities)) != 4 or states not in ([0, 0], [1, 0], [1, 1]):
        raise ValueError("launcher journal is not an ordered two-file prefix")
    tree.check()
    return sum(states)


def _launch_transaction(tree: install._Tree, values: tuple[bytes, bytes, bytes, bytes],
        scope: dict[str, Any], migration_sha256: str, *,
        require: Callable[[int, bool], None], reload: Callable[[], None], recover: bool) -> None:
    journal_path = LAUNCH_STAGE + "/journal.json"
    binding = {"schema": 1, "migration_sha256": migration_sha256, "launcher": scope["launcher"]}
    if not recover:
        require(0, False)
        tree.absent(LAUNCH_STAGE)
        tree.absent(LAUNCH_UNIT_STAGE)
        for index, (_, target, _, mode) in enumerate(_LAUNCH_SLOTS):
            tree.compare(target, values[index * 2], mode)
        require(0, False)
        tree.mkdir(LAUNCH_STAGE, 0o700)
        tree.mkdir(LAUNCH_UNIT_STAGE, 0o700)
        for index, (_, _, staged, mode) in enumerate(_LAUNCH_SLOTS):
            tree.publish(staged, values[index * 2 + 1], mode)
        slots = {name: {"old": list(tree.nodes[target].stamp[:2]),
            "new": list(tree.nodes[staged].stamp[:2])} for name, target, staged, _ in _LAUNCH_SLOTS}
        _launch_states(tree, slots, values)
        tree.publish(journal_path, _json({**binding, "slots": slots}), 0o600)
    _names(tree, LAUNCH_STAGE, {"launch.json", "journal.json"}, 0o700)
    _names(tree, LAUNCH_UNIT_STAGE, {"launch.service"}, 0o700)
    raw = _read_journal(tree, journal_path)
    journal = json.loads(raw, object_pairs_hook=install._unique)
    if (type(journal) is not dict or set(journal) != set(binding) | {"slots"}
            or _json(journal) != raw
            or _json({key: value for key, value in journal.items() if key != "slots"}) != _json(binding)):
        raise ValueError("launcher journal binding differs")
    slots = journal["slots"]
    for index, (_, target, staged, _) in enumerate(_LAUNCH_SLOTS):
        prefix = _launch_states(tree, slots, values)
        require(prefix, False)
        if prefix <= index:
            _exchange_nodes(tree, target, staged)
        require(_launch_states(tree, slots, values), False)
    if _launch_states(tree, slots, values) != 2:
        raise ValueError("launcher files are not completely exchanged")
    require(2, False)
    reload()
    require(2, True)
    _launch_states(tree, slots, values)
    require(2, True)


def prepare_launch(raw_scope: bytes, *, source_check: Callable[[], None],
        recover: bool) -> dict[str, Any]:
    """Renew only the stopped launch boot/hash pair through the cold entry.

    This prerequisite does not construct FleetAssembly or grant maintenance,
    startup, admission, sandbox, lifecycle or native CI acceptance authority.
    """
    envelope, scope, old, _new, old_policy, _new_policy, policy, migration_sha256 = (
        _commission_inputs(raw_scope, source_check, recover))
    if scope["schema_version"] != 2:
        raise ValueError("launcher preparation requires explicit schema2 scope")
    values = tuple(install._candidate(Path(INPUT_ROOT) / name, limit)
        for _key, name, limit in _LAUNCH_INPUTS)
    old_launch, new_launch, old_unit, new_unit = values
    cfg = _validate_launch_delta(scope, old_launch, new_launch, old_unit, new_unit)
    if (len(policy.roles) != 1 or policy.roles[0].name != "family" or policy.roles[0].unit != LAUNCH_UNIT
            or policy.listener_pins != (("family", assembly.launch.FilePin(LAUNCH_PATH,
                scope["launcher"]["new_policy_sha256"])),)):
        raise ValueError("launcher preparation differs from fixed broker role")
    with assembly.FleetGate(Path(policy.state_root), owner_uid=assembly.ROOT_UID) as gate:
        _require_gate(gate, scope["gate"])
        with _launch_custody(gate, scope["gate"], envelope["expires_at"], source_check) as (custody, deadline):
            tree = install._Tree(custody)
            try:
                controller = labels.LabelController(policy.labels, gate,
                    assembly.GhLabelAPI(policy.operator_config, policy.gh_sha256))
                def tool(argv: tuple[str, ...]) -> bytes:
                    return _launch_tool(policy, argv, custody, deadline)
                def require(prefix: int, final: bool) -> None:
                    custody()
                    namespace = next((dev, ino) for name, dev, ino in cfg.host_namespaces if name == "cgroup")
                    if (assembly.service._host_context(cfg) != policy.work.host_context
                            or namespace != policy.work.cgroup_namespace):
                        raise ValueError("launcher new host context differs from broker")
                    if labels.account.require_account_baseline(policy.roles[0].uid, (),
                            expected_context=policy.work.host_context) is not None:
                        raise ValueError("launcher account baseline returned a value")
                    _require_staged_offline(controller)
                    _require_denial_unit(tree, scope["staged_unit_sha256"], tool)
                    _require_launch_unit(cfg, scope["launcher"], tool, prefix=prefix, final=final)
                    _require_admission_absent(tree)
                    _sources(tree, "/" + install.ARCHIVE_ROOT, old)
                    tree.compare(install.POLICY_PATH, old_policy, 0o600)
                    tree.compare("/" + install.MANIFEST_MEMBER, old.manifest, 0o600)
                    custody()
                def reload() -> None:
                    if tool((assembly.work_module._TOOLS["ctl"], "--system", "--no-ask-password",
                            "daemon-reload")) != b"":
                        raise ValueError("unexpected daemon-reload output")
                _launch_transaction(tree, (old_launch, new_launch, old_unit, new_unit),
                    scope, migration_sha256, require=require, reload=reload, recover=recover)
                require(2, True)
            finally:
                tree.close()
            custody()
        source_check()
        _require_gate(gate, scope["gate"])
    source_check()
    return {"launcher_prepared": True, "scope_sha256": hashlib.sha256(raw_scope).hexdigest(),
        "migration_sha256": migration_sha256, "services_started": False,
        "labels_changed": False, "production_authority": False}
