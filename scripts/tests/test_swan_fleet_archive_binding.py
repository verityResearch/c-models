"""Archive binding unit fixtures are not full archive or root-deployment proof."""

from dataclasses import FrozenInstanceError, replace
import sys

import pytest

import swan_fleet_policy as policy
from test_swan_fleet_policy import change_file, digest, entry, raw_policy, tree  # noqa: F401


pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="Linux protected-tree diagnostic")
UNIT = "actions.runner.TonyRHouston-c-models.swan-oracle-a.service"
TEMPLATE = b'SVC="{{SvcNameVar}}"\nDESC="{{SvcDescription}}"\nOTHER="{{User}}"\n'


def add_file(tree, name, data, mode="0644"):
    path = tree.root / name
    path.write_bytes(data)
    path.chmod(int(mode, 8))
    tree.role["entries"].append({"path": name, "kind": "file", "mode": mode,
                                 "size": len(data), "sha256": digest(data)})


@pytest.fixture
def bound(tree, monkeypatch):
    import swan_runner_archive as archive

    tree.role["unit"] = UNIT
    add_file(tree, "bin/systemd.svc.sh.template", TEMPLATE)
    entries = tuple(archive.ArchiveEntry(**item) for item in sorted(
        tree.role["entries"], key=lambda item: item["path"]) if item["path"] not in {".env", ".path"})
    tree.inventory = archive.ApprovedArchiveInventory(
        archive.APPROVED_VERSION, archive.APPROVED_SHA256, "0755", entries,
        sum(item.size for item in entries), TEMPLATE)
    # Fabricated release metadata only. The real fixed archive is tested separately.
    monkeypatch.setattr(archive, "read_approved_archive", lambda path: tree.inventory)
    return tree


def inspect(tree):
    data = raw_policy(tree.doc)
    tree.path.write_bytes(data)
    return policy.diagnose_bound_policy(tree.path, expected_sha256=digest(data),
                                        archive_path=tree.root.parent / "archive.tar.gz")


def test_bound_api_is_separate_and_requires_archive():
    assert callable(policy.diagnose_bound_policy)
    with pytest.raises(TypeError):
        policy.diagnose_bound_policy(None, expected_sha256="0" * 64)


def test_complete_bound_tree_is_only_frozen_classified_observation(bound):
    result = inspect(bound)
    assert result.authority == "observations_not_readiness"
    assert result.archive_sha256 == bound.inventory.sha256
    assert result.archive_version == bound.inventory.version
    role = result.roles[0]
    assert role.generated_configuration == (".env", ".path")
    assert role.derived_scripts == ()
    assert role.archive_members == len(bound.inventory.entries)
    assert role.members == len(bound.role["entries"])
    assert not hasattr(result, "ready")
    assert not hasattr(role, "identity")
    with pytest.raises(FrozenInstanceError):
        result.authority = "ready"
    with pytest.raises(FrozenInstanceError):
        role.archive_members = 0


@pytest.mark.parametrize("fault", ["dll", "mode", "size", "missing", "directory", "extra", "extra_dir"])
def test_matching_operator_pin_cannot_override_archive(bound, fault):
    if fault == "dll":
        change_file(bound, "bin/Runner.Worker.dll", b"changed code\n")
    elif fault == "mode":
        entry(bound, "bin/Runner.Worker.dll")["mode"] = "0600"
        (bound.root / "bin/Runner.Worker.dll").chmod(0o600)
    elif fault == "size":
        entry(bound, "bin/Runner.Worker.dll")["size"] += 1
    elif fault == "missing":
        bound.role["entries"] = [item for item in bound.role["entries"]
                                  if item["path"] != "bin/systemd.svc.sh.template"]
        (bound.root / "bin/systemd.svc.sh.template").unlink()
    elif fault == "directory":
        entry(bound, "bin")["mode"] = "0700"
        (bound.root / "bin").chmod(0o700)
    elif fault == "extra":
        add_file(bound, "extra.dll", b"operator pinned, not shipped")
    else:
        (bound.root / "extra").mkdir(mode=0o750)
        bound.role["entries"].append({"path": "extra", "kind": "directory", "mode": "0750"})
    with pytest.raises(policy.PolicyUnavailable, match="archive|generated"):
        inspect(bound)


@pytest.mark.parametrize("name", [".runner", ".runner_migrated", ".credentials",
                                  ".credentials_migrated", ".credentials_rsaparams"])
def test_only_named_nonexecutable_configuration_is_separately_classified(bound, name):
    add_file(bound, name, b"operator private content", "0600")
    assert name in inspect(bound).roles[0].generated_configuration


@pytest.mark.parametrize("name,mode", [(".env", "0750"), (".path", "0744"),
                                       (".runner", "0755"), (".credentials", "0644"),
                                       (".credentials_migrated", "0744"),
                                       (".credentials_rsaparams", "0750")])
def test_executable_config_and_public_credentials_reject(bound, name, mode):
    if name in {".env", ".path"}:
        entry(bound, name)["mode"] = mode
        (bound.root / name).chmod(int(mode, 8))
    else:
        add_file(bound, name, b"private", mode)
    with pytest.raises(policy.PolicyUnavailable, match="configuration"):
        inspect(bound)


def scripts(tree):
    shipped = (tree.root / "bin/runsvc.sh").read_bytes()
    add_file(tree, "runsvc.sh", shipped, "0755")
    svc = TEMPLATE.replace(b"{{SvcNameVar}}", UNIT.encode()).replace(
        b"{{SvcDescription}}", b"GitHub Actions Runner (TonyRHouston-c-models.swan-oracle-a)")
    add_file(tree, "svc.sh", svc, "0755")
    add_file(tree, ".service", UNIT.encode() + b"\n")


def test_exact_service_derivations_keep_unrelated_template_tokens(bound):
    scripts(bound)
    result = inspect(bound).roles[0]
    assert result.derived_scripts == ("runsvc.sh", "svc.sh")
    assert result.generated_configuration == (".env", ".path", ".service")


@pytest.mark.parametrize("name", ["runsvc.sh", "svc.sh", ".service"])
@pytest.mark.parametrize("fault", ["bytes", "mode"])
def test_generated_code_requires_recipe_not_matching_policy_hash(bound, name, fault):
    scripts(bound)
    if fault == "bytes":
        change_file(bound, name, (bound.root / name).read_bytes() + b"\n")
    else:
        mode = "0750" if name != ".service" else "0744"
        entry(bound, name)["mode"] = mode
        (bound.root / name).chmod(int(mode, 8))
    with pytest.raises(policy.PolicyUnavailable):
        inspect(bound)


@pytest.mark.parametrize("unit", ["runner-a.service", "actions.runner.other-repo.a.service",
                                  "actions.runner.TonyRHouston-c-models.a@b.service",
                                  "actions.runner.TonyRHouston-c-models." + "a" * 120 + ".service"])
def test_service_recipe_requires_safe_untruncated_repository_unit(bound, unit):
    scripts(bound)
    bound.role["unit"] = unit
    with pytest.raises(policy.PolicyUnavailable, match="service"):
        inspect(bound)


def test_retained_template_body_must_match_its_archive_digest(bound):
    scripts(bound)
    bound.inventory = replace(bound.inventory, service_template=TEMPLATE + b"echo changed\n")
    with pytest.raises(policy.PolicyUnavailable, match="template"):
        inspect(bound)


def test_archive_binding_does_not_skip_real_payload_read(bound):
    (bound.root / "bin/Runner.Worker.dll").write_bytes(b"different")
    with pytest.raises(policy.PolicyUnavailable, match="payload"):
        inspect(bound)


def test_actual_archive_failure_cannot_return_a_policy_observation(bound, monkeypatch):
    import swan_runner_archive as archive

    def failed(path):
        raise archive.ArchiveUnavailable("archive rejected")

    monkeypatch.setattr(archive, "read_approved_archive", failed)
    with pytest.raises(policy.PolicyUnavailable, match="archive"):
        inspect(bound)


def test_old_api_stays_explicitly_unbound(bound):
    change_file(bound, "bin/Runner.Worker.dll", b"different but operator pinned")
    data = raw_policy(bound.doc)
    bound.path.write_bytes(data)
    unbound = policy.diagnose_policy(bound.path, expected_sha256=digest(data))
    assert not hasattr(unbound, "archive_sha256")
    with pytest.raises(policy.PolicyUnavailable, match="archive"):
        inspect(bound)


def test_bound_api_accepts_legitimate_json_above_old_eight_mib_cap(bound):
    # Small fabricated release metadata is explicitly supplied by bound. JSON
    # whitespace exercises the real protected read/pin/API without a live tree.
    data = raw_policy(bound.doc) + b" " * (8 * 1024 * 1024)
    assert 8 * 1024 * 1024 < len(data) < 32 * 1024 * 1024
    bound.path.write_bytes(data)
    result = policy.diagnose_bound_policy(
        bound.path, expected_sha256=digest(data),
        archive_path=bound.root.parent / "archive.tar.gz")
    assert result.policy_sha256 == digest(data)
    assert result.authority == "observations_not_readiness"
    assert result.roles[0].archive_members == len(bound.inventory.entries)
    assert result.roles[0].generated_configuration == (".env", ".path")


def test_bound_api_retains_fixed_thirty_two_mib_refusal(bound):
    assert policy.MAX_POLICY_BYTES == 32 * 1024 * 1024
    # A sparse temporary fixture checks the early size refusal without needing
    # another full-sized allocation or asking the parser to accept invalid JSON.
    with bound.path.open("wb") as stream:
        stream.truncate(policy.MAX_POLICY_BYTES + 1)
    with pytest.raises(policy.PolicyUnavailable, match="policy byte bound exceeded"):
        policy.diagnose_bound_policy(
            bound.path, expected_sha256="0" * 64,
            archive_path=bound.root.parent / "archive.tar.gz")
