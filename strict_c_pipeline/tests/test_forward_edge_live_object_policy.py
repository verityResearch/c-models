"""Hostile tests for the independently pinned Phase-1D4 policy registry."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, fields, replace
import hashlib
import json

import pytest

from src.verification.forward_edge_live_object_policy import (
    BACKEND,
    PHASE1D3_EMPTY_ENV_CLOSURE_SHA256,
    PHASE1D3_EMPTY_ENV_LOADER_POLICY_SHA256,
    PHASE1D3_EMPTY_ENVIRONMENT_SHA256,
    PHASE1D4_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SIZE,
    PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME,
    PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256,
    LiveObjectPolicy,
    LiveObjectPolicyError,
    available_live_object_policies,
    make_live_object_policy,
    make_phase1d4_safe_fixture_live_object_policy,
    make_phase1d5_confined_eager_safe_fixture_live_object_policy,
    make_phase1d5_eager_safe_fixture_live_object_policy,
)
from src.verification.forward_edge_object_closure import (
    LoaderResolutionPolicy,
    ObjectClosureManifest,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeKernelExecPolicy,
)


IMAGE = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b"
    "3547f7a230d5a3ad5e68a7f53c6ed79db"
)
ENVIRONMENT = (
    ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
    ("LSAN_OPTIONS", "detect_leaks=0"),
)
ENVIRONMENT_SHA256 = (
    "067f007cdb31f0ca5093855c166a782ee3335f10c195b7bf735e71978cc367c9"
)
LOADER_POLICY_SHA256 = (
    "99aae4a42bf070388f84f7b110f85c130b1af4b07eeba4520ed246d08c219c97"
)
CLOSURE_SHA256 = (
    "eb418931437c8a80c78408a12f66addf46265797429acfc3e9ce23b6c065a83b"
)
KERNEL_POLICY_SHA256 = (
    "0d5bc24401189492a2429e0bff5c8da0f3bf12b4eae112e19c59173f66b7c8b5"
)
POLICY_SHA256 = (
    "42bbe146fd9ac00f091a7aedd6661987a1cbd13eac0ab740571d0b92addd3a51"
)


def _constructor_values(policy: LiveObjectPolicy) -> dict[str, object]:
    return {
        "name": policy.name,
        "image_sha256": policy.image_sha256,
        "root_path": policy.root_path,
        "loader_policy": policy.loader_policy,
        "manifest": policy.manifest,
        "expected_closure_sha256": policy.expected_closure_sha256,
        "kernel_release": policy.kernel_release,
        "machine": policy.machine,
        "kernel_policy": policy.kernel_policy,
        "expected_kernel_policy_sha256": (
            policy.expected_kernel_policy_sha256
        ),
    }


def test_registry_mints_exact_fresh_policy() -> None:
    assert available_live_object_policies() == (
        "phase1d4-safe-fixture-ubuntu24-x86_64-v1",
        "phase1d5-eager-safe-fixture-ubuntu24-x86_64-v1",
        "phase1d5-confined-eager-safe-fixture-ubuntu24-x86_64-v1",
    )
    first = make_phase1d4_safe_fixture_live_object_policy()
    second = make_live_object_policy(PHASE1D4_SAFE_FIXTURE_POLICY_NAME)

    assert first is not second
    assert first == second
    assert type(first) is LiveObjectPolicy
    assert type(first.loader_policy) is LoaderResolutionPolicy
    assert type(first.manifest) is ObjectClosureManifest
    assert type(first.kernel_policy) is RuntimeKernelExecPolicy
    assert first.image_sha256 == IMAGE
    assert first.root_path == "/sbx/app"
    assert first.kernel_release == "6.17.0-35-generic"
    assert first.machine == "x86_64"
    assert first.backend == BACKEND
    assert first.digest() == POLICY_SHA256


def test_eager_profile_is_distinct_exact_and_preserves_held_closure() -> None:
    historical = make_phase1d4_safe_fixture_live_object_policy()
    eager = make_phase1d5_eager_safe_fixture_live_object_policy()
    from_registry = make_live_object_policy(
        PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME
    )

    assert eager == from_registry
    assert eager is not from_registry
    assert eager.name == "phase1d5-eager-safe-fixture-ubuntu24-x86_64-v1"
    assert eager.loader_policy.environment == (
        ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
        ("LD_BIND_NOW", "1"),
        ("LSAN_OPTIONS", "detect_leaks=0"),
    )
    assert eager.loader_policy.environment == PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT
    assert eager.loader_policy.environment == tuple(
        sorted(eager.loader_policy.environment)
    )
    assert eager.loader_policy.cache_sha256 == historical.loader_policy.cache_sha256
    assert eager.loader_policy.cache_disabled is True
    assert eager.loader_policy.preload_absent is True
    assert eager.loader_policy.hwcaps_variants_absent is True
    assert eager.manifest.objects == historical.manifest.objects
    assert eager.manifest.edges == historical.manifest.edges
    assert eager.image_sha256 == historical.image_sha256
    assert eager.kernel_policy == historical.kernel_policy
    assert eager.loader_policy.digest() != historical.loader_policy.digest()
    assert eager.manifest.digest() != historical.manifest.digest()
    assert eager.digest() != historical.digest()
    assert eager.loader_policy.environment_sha256 == (
        PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
    )
    assert eager.loader_policy.digest() == (
        PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
    )
    assert eager.manifest.digest() == PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    assert eager.digest() == PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    assert json.loads(eager.canonical_bytes())["loader_policy"]["bind_now"] is True
    assert historical.loader_policy.environment == ENVIRONMENT
    assert historical.digest() == POLICY_SHA256


def test_eager_profile_rejects_extra_changed_or_cross_spliced_environment() -> None:
    historical = make_phase1d4_safe_fixture_live_object_policy()
    eager = make_phase1d5_eager_safe_fixture_live_object_policy()

    for environment in (
        (*PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT, ("LD_PRELOAD", "/tmp/x")),
        (
            ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
            ("LD_BIND_NOW", "0"),
            ("LSAN_OPTIONS", "detect_leaks=0"),
        ),
        tuple(reversed(PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT)),
    ):
        object.__setattr__(eager.loader_policy, "environment", environment)
        with pytest.raises(LiveObjectPolicyError, match="loader policy"):
            eager.canonical_bytes()
        eager = make_phase1d5_eager_safe_fixture_live_object_policy()

    object.__setattr__(eager, "manifest", historical.manifest)
    object.__setattr__(
        eager,
        "expected_closure_sha256",
        historical.expected_closure_sha256,
    )
    with pytest.raises(LiveObjectPolicyError, match="closure"):
        eager.canonical_bytes()


def test_confined_eager_profile_binds_distinct_root_and_preserves_old_bytes(
) -> None:
    historical = make_phase1d4_safe_fixture_live_object_policy()
    eager = make_phase1d5_eager_safe_fixture_live_object_policy()
    confined = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    from_registry = make_live_object_policy(
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME
    )

    assert confined == from_registry
    assert confined is not from_registry
    assert confined.loader_policy == eager.loader_policy
    assert confined.kernel_policy == eager.kernel_policy
    assert confined.manifest.edges == eager.manifest.edges
    assert confined.manifest.objects[1:] == eager.manifest.objects[1:]
    assert confined.manifest.objects[0].sha256 == (
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256
    )
    assert confined.manifest.objects[0].size == (
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SIZE
    )
    assert confined.manifest.objects[0].executable_segments == (
        eager.manifest.objects[0].executable_segments
    )
    assert confined.manifest.digest() == (
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    )
    assert confined.digest() == (
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )

    # Published historical/eager canonical domains remain byte-exact.
    assert len(historical.canonical_bytes()) == 3_946
    assert len(eager.canonical_bytes()) == 3_988
    assert hashlib.sha256(historical.canonical_bytes()).hexdigest() == (
        POLICY_SHA256
    )
    assert hashlib.sha256(eager.canonical_bytes()).hexdigest() == (
        PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )


def test_confined_eager_rejects_root_and_profile_cross_splices() -> None:
    eager = make_phase1d5_eager_safe_fixture_live_object_policy()
    confined = make_phase1d5_confined_eager_safe_fixture_live_object_policy()

    object.__setattr__(confined, "manifest", eager.manifest)
    with pytest.raises(LiveObjectPolicyError, match="closure"):
        confined.canonical_bytes()

    confined = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    for field_name in (
        "name",
        "loader_policy",
        "manifest",
        "expected_closure_sha256",
        "policy_sha256",
    ):
        object.__setattr__(confined, field_name, getattr(eager, field_name))
    with pytest.raises(LiveObjectPolicyError, match="provenance|schema"):
        confined.canonical_bytes()


def test_full_field_copy_cannot_morph_confined_mint_into_eager() -> None:
    confined = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    eager = make_phase1d5_eager_safe_fixture_live_object_policy()

    for definition in fields(LiveObjectPolicy):
        object.__setattr__(
            confined,
            definition.name,
            getattr(eager, definition.name),
        )
    assert confined.policy_sha256 == eager.policy_sha256
    with pytest.raises(LiveObjectPolicyError, match="provenance|schema"):
        confined.canonical_bytes()

    confined = make_phase1d5_confined_eager_safe_fixture_live_object_policy()
    root = replace(
        confined.manifest.objects[0],
        sha256=eager.manifest.objects[0].sha256,
        size=eager.manifest.objects[0].size,
    )
    forged = replace(
        confined.manifest,
        objects=(root, *confined.manifest.objects[1:]),
    )
    object.__setattr__(confined, "manifest", forged)
    object.__setattr__(confined, "expected_closure_sha256", forged.digest())
    object.__setattr__(confined, "policy_sha256", "0" * 64)
    with pytest.raises(LiveObjectPolicyError, match="closure"):
        confined.canonical_bytes()


def test_canonical_policy_binds_full_nested_inputs() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    payload = json.loads(policy.canonical_bytes())

    assert payload["image_sha256"] == IMAGE
    assert payload["root_path"] == "/sbx/app"
    assert payload["expected_closure_sha256"] == CLOSURE_SHA256
    assert payload["expected_kernel_policy_sha256"] == KERNEL_POLICY_SHA256
    assert payload["loader_policy"]["environment"] == [
        ["GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"],
        ["LSAN_OPTIONS", "detect_leaks=0"],
    ]
    assert payload["loader_policy"]["glibc_tunables"] == (
        "glibc.cpu.hwcaps=SHSTK"
    )
    assert payload["loader_policy"]["cache_sha256"] == (
        "e3b0c44298fc1c149afbf4c8996fb924"
        "27ae41e4649b934ca495991b7852b855"
    )
    assert payload["kernel"] == {
        "machine": "x86_64",
        "policy": {
            "backend": "linux-x86_64-kernel-exec-policy-v1",
            "page_size": 4096,
            "schema_version": 1,
            "vdso_permissions": "r-xp",
            "vdso_sha256": (
                "43412a84b663c8da8656e6dc6f8fef9"
                "a719474004f2ec9d314ca80872f56123e"
            ),
            "vdso_size": 8192,
            "vsyscall_permissions": "--xp",
        },
        "release": "6.17.0-35-generic",
    }
    assert len(payload["manifest"]["objects"]) == 5
    assert len(payload["manifest"]["edges"]) == 8
    assert [item["canonical_path"] for item in payload["manifest"]["objects"]] == [
        "/sbx/app",
        "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2",
        "/usr/lib/x86_64-linux-gnu/libm.so.6",
        "/usr/lib/x86_64-linux-gnu/libc.so.6",
        "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1",
    ]


def test_recalibrated_environment_loader_and_closure_pins() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()

    assert policy.loader_policy.environment == ENVIRONMENT
    assert policy.loader_policy.glibc_tunables == "glibc.cpu.hwcaps=SHSTK"
    assert policy.loader_policy.environment_sha256 == ENVIRONMENT_SHA256
    assert policy.loader_policy.digest() == LOADER_POLICY_SHA256
    assert policy.manifest.environment_sha256 == ENVIRONMENT_SHA256
    assert policy.manifest.loader_policy_sha256 == LOADER_POLICY_SHA256
    assert policy.manifest.digest() == CLOSURE_SHA256
    assert policy.expected_closure_sha256 == CLOSURE_SHA256
    assert policy.kernel_policy.digest() == KERNEL_POLICY_SHA256
    assert policy.expected_kernel_policy_sha256 == KERNEL_POLICY_SHA256


def test_empty_environment_calibration_remains_separate() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    old_loader = replace(
        policy.loader_policy,
        environment=(),
        glibc_tunables=None,
    )
    old_manifest = replace(
        policy.manifest,
        environment_sha256=old_loader.environment_sha256,
        loader_policy_sha256=old_loader.digest(),
    )

    assert old_loader.environment_sha256 == (
        "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    )
    assert old_loader.digest() == (
        "6af7247f54545b1fc75ac18b32cbc955543604e6214daec11127966a0f881cc4"
    )
    assert old_manifest.digest() == (
        "854ea86e50fe7a0c2fc5b5ac2331b8754282a3fa30bf45766a5be1d2e36bf6ad"
    )
    assert old_loader.environment_sha256 == PHASE1D3_EMPTY_ENVIRONMENT_SHA256
    assert old_loader.digest() == PHASE1D3_EMPTY_ENV_LOADER_POLICY_SHA256
    assert old_manifest.digest() == PHASE1D3_EMPTY_ENV_CLOSURE_SHA256
    assert old_manifest.digest() != policy.expected_closure_sha256


def test_constructor_requires_registry_provenance() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    with pytest.raises(TypeError, match="minted by the pinned registry"):
        LiveObjectPolicy(object(), **_constructor_values(policy))


class _Name(str):
    pass


@pytest.mark.parametrize(
    "name",
    [
        "",
        "phase1d4-safe-fixture-ubuntu24-x86_64-v2",
        _Name(PHASE1D4_SAFE_FIXTURE_POLICY_NAME),
        None,
        1,
    ],
)
def test_registry_rejects_unknown_or_inexact_names(name: object) -> None:
    with pytest.raises(LiveObjectPolicyError, match="unknown"):
        make_live_object_policy(name)  # type: ignore[arg-type]


def test_normal_mutation_and_dataclass_replace_cannot_remint() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    with pytest.raises(FrozenInstanceError):
        policy.root_path = "/tmp/app"  # type: ignore[misc]
    with pytest.raises(TypeError):
        replace(policy, root_path="/tmp/app")


@pytest.mark.parametrize(
    ("field_name", "replacement"),
    [
        ("name", "phase1d4-safe-fixture-ubuntu24-x86_64-v2"),
        ("image_sha256", "sha256:" + "0" * 64),
        ("root_path", "/tmp/app"),
        ("expected_closure_sha256", "0" * 64),
        ("kernel_release", "6.17.0-36-generic"),
        ("machine", "amd64"),
        ("expected_kernel_policy_sha256", "0" * 64),
        ("policy_sha256", "0" * 64),
        ("schema_version", 2),
        ("backend", "phase1d4-pinned-live-object-policy-x86_64-v2"),
        ("_provenance", object()),
        ("_minted_profile_name", PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME),
        ("_mint_witness", object()),
    ],
)
def test_hostile_scalar_replacement_fails_closed(
    field_name: str, replacement: object
) -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    object.__setattr__(policy, field_name, replacement)
    with pytest.raises(LiveObjectPolicyError):
        policy.canonical_bytes()


def test_hostile_loader_replacement_fails_closed() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    replacement = replace(
        policy.loader_policy,
        environment=(
            ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
        ),
    )
    object.__setattr__(policy, "loader_policy", replacement)
    with pytest.raises(LiveObjectPolicyError, match="loader policy"):
        policy.canonical_bytes()


def test_hostile_manifest_replacement_fails_closed() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    root = replace(policy.manifest.objects[0], sha256="0" * 64)
    replacement = replace(
        policy.manifest,
        objects=(root, *policy.manifest.objects[1:]),
    )
    object.__setattr__(policy, "manifest", replacement)
    with pytest.raises(LiveObjectPolicyError, match="closure"):
        policy.canonical_bytes()


def test_hostile_kernel_policy_replacement_fails_closed() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    replacement = replace(policy.kernel_policy, vdso_sha256="0" * 64)
    object.__setattr__(policy, "kernel_policy", replacement)
    with pytest.raises(LiveObjectPolicyError, match="kernel policy"):
        policy.canonical_bytes()


def test_coordinated_manifest_and_pin_replacement_fails_closed() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    replacement = replace(
        policy.manifest,
        environment_sha256="0" * 64,
    )
    object.__setattr__(policy, "manifest", replacement)
    object.__setattr__(policy, "expected_closure_sha256", replacement.digest())
    with pytest.raises(LiveObjectPolicyError, match="closure pin"):
        policy.canonical_bytes()


def test_coordinated_kernel_policy_and_pin_replacement_fails_closed() -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    replacement = replace(policy.kernel_policy, vdso_sha256="0" * 64)
    object.__setattr__(policy, "kernel_policy", replacement)
    object.__setattr__(
        policy,
        "expected_kernel_policy_sha256",
        replacement.digest(),
    )
    with pytest.raises(LiveObjectPolicyError, match="kernel-policy pin"):
        policy.canonical_bytes()


@pytest.mark.parametrize("field_name", ["loader_policy", "manifest", "kernel_policy"])
def test_exact_nested_types_are_required(field_name: str) -> None:
    policy = make_phase1d4_safe_fixture_live_object_policy()
    object.__setattr__(policy, field_name, object())
    with pytest.raises(LiveObjectPolicyError, match="wrong exact type"):
        policy.canonical_bytes()
