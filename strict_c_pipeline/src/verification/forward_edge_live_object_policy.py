"""Independently pinned live-object policy registry for the safe fixture.

This registry contains approved calibration literals.  It does not inspect the
host, open an object, read a tracee, or derive a trust pin from caller input.
The live collector may consume the returned manifest and kernel policy, but it
must still collect and validate the corresponding runtime evidence before any
candidate resume.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import threading
import weakref

from .forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ClosureEdge,
    ClosureObject,
    ExecutableLoadSegment,
    LoaderResolutionPolicy,
    ObjectClosureManifest,
)
from .forward_edge_runtime_object_bijection import RuntimeKernelExecPolicy


SCHEMA_VERSION = 1
BACKEND = "phase1d4-pinned-live-object-policy-x86_64-v1"
PHASE1D4_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d4-safe-fixture-ubuntu24-x86_64-v1"
)

PHASE1D4_SAFE_FIXTURE_IMAGE_SHA256 = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b"
    "3547f7a230d5a3ad5e68a7f53c6ed79db"
)
PHASE1D4_SAFE_FIXTURE_ROOT_PATH = "/sbx/app"
PHASE1D4_SAFE_FIXTURE_ENVIRONMENT = (
    ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
    ("LSAN_OPTIONS", "detect_leaks=0"),
)
PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d5-eager-safe-fixture-ubuntu24-x86_64-v1"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d5-confined-eager-safe-fixture-ubuntu24-x86_64-v1"
)
PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT = (
    ("GLIBC_TUNABLES", "glibc.cpu.hwcaps=SHSTK"),
    ("LD_BIND_NOW", "1"),
    ("LSAN_OPTIONS", "detect_leaks=0"),
)
PHASE1D4_SAFE_FIXTURE_GLIBC_TUNABLES = "glibc.cpu.hwcaps=SHSTK"
PHASE1D4_SAFE_FIXTURE_RESOLVER_POLICY_SHA256 = (
    "2771f605c0f321d683dca3d020ef819a81fe868fb4b6f8c3f5adeb635e77007f"
)
PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256 = (
    "067f007cdb31f0ca5093855c166a782ee3335f10c195b7bf735e71978cc367c9"
)
PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256 = (
    "99aae4a42bf070388f84f7b110f85c130b1af4b07eeba4520ed246d08c219c97"
)
PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256 = (
    "eb418931437c8a80c78408a12f66addf46265797429acfc3e9ce23b6c065a83b"
)

# Historical Phase-1D3 no-environment calibration.  These literals are kept
# distinct so the live policy cannot silently reuse a manifest that omitted
# the two environment entries present in the executed safe fixture.
PHASE1D3_EMPTY_ENVIRONMENT_SHA256 = (
    "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
)
PHASE1D3_EMPTY_ENV_LOADER_POLICY_SHA256 = (
    "6af7247f54545b1fc75ac18b32cbc955543604e6214daec11127966a0f881cc4"
)
PHASE1D3_EMPTY_ENV_CLOSURE_SHA256 = (
    "854ea86e50fe7a0c2fc5b5ac2331b8754282a3fa30bf45766a5be1d2e36bf6ad"
)

PHASE1D4_SAFE_FIXTURE_KERNEL_RELEASE = "6.17.0-35-generic"
PHASE1D4_SAFE_FIXTURE_MACHINE = "x86_64"
PHASE1D4_SAFE_FIXTURE_VDSO_SIZE = 8_192
PHASE1D4_SAFE_FIXTURE_VDSO_SHA256 = (
    "43412a84b663c8da8656e6dc6f8fef9a719474004f2ec9d314ca80872f56123e"
)
PHASE1D4_SAFE_FIXTURE_VDSO_PERMISSIONS = "r-xp"
PHASE1D4_SAFE_FIXTURE_VSYSCALL_PERMISSIONS = "--xp"
PHASE1D4_SAFE_FIXTURE_KERNEL_POLICY_SHA256 = (
    "0d5bc24401189492a2429e0bff5c8da0f3bf12b4eae112e19c59173f66b7c8b5"
)
PHASE1D4_SAFE_FIXTURE_POLICY_SHA256 = (
    "42bbe146fd9ac00f091a7aedd6661987a1cbd13eac0ab740571d0b92addd3a51"
)
PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256 = (
    "1cb2fd23e1bc3263959343c80755517072b92bb3b0b7dedc2484264599186d22"
)
PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256 = (
    "7d2e18bdf72d455d256330217d221f35fcc02e7af225973201bbe7f80c1fae7c"
)
PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256 = (
    "f3ed18eb47293ccc6090fdbc47ab49ca10f4b68e19a86ffa12d50c1e68c4231d"
)
PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256 = (
    "386d7cba7bc181d6545b5d402964f375a1b14d8ffd34401c4aedf59bbbbcaf9a"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256 = (
    "358b1b4142438a65a8ec09d00c7d1a6a0d1d006f7710ac7ad69434abfee64265"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SIZE = 1_646_648
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256 = (
    "633ab38e1a49d0ed368e758a12468186c28d8642f99645dd1e57d9d32a20eefd"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256 = (
    "fd9a23f5ccda3c67d43eb21911528a814045921fc520c517372350d8163df93a"
)

_EMPTY_SHA256 = hashlib.sha256(b"").hexdigest()
_MAX_POLICY_BYTES = 4 * 1024 * 1024
_PROVENANCE_TOKEN = object()
_MINT_REGISTRY_LOCK = threading.Lock()
_MINT_REGISTRY: dict[
    int,
    tuple[weakref.ReferenceType[object], str, object],
] = {}


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(key)
        if retained is not None and retained[0] is observed:
            del _MINT_REGISTRY[key]


def _retain_mint(instance: object, profile_name: str) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key,
            reference,
        ),
    )
    with _MINT_REGISTRY_LOCK:
        if key in _MINT_REGISTRY:
            raise LiveObjectPolicyError("live-object mint identity collided")
        _MINT_REGISTRY[key] = (observed, profile_name, witness)
    return witness


def _mint_is_current(
    instance: object,
    profile_name: object,
    witness: object,
) -> bool:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and type(profile_name) is str
            and retained[1] == profile_name
            and retained[2] is witness
        )


class LiveObjectPolicyError(ValueError):
    """A pinned policy was requested or altered outside its exact registry."""


@dataclass(frozen=True, slots=True)
class _PinnedProfile:
    name: str
    environment: tuple[tuple[str, str], ...]
    bind_now: bool
    environment_sha256: str
    loader_policy_sha256: str
    closure_sha256: str
    policy_sha256: str
    root_sha256: str
    root_size: int


_HISTORICAL_ROOT_SHA256 = (
    "895db7a0f742be6fb5d474e89084e566"
    "1dc0e2e99a1048c4e71e2799e8879cb6"
)
_HISTORICAL_ROOT_SIZE = 1_646_480


_PINNED_PROFILES = (
    _PinnedProfile(
        name=PHASE1D4_SAFE_FIXTURE_POLICY_NAME,
        environment=PHASE1D4_SAFE_FIXTURE_ENVIRONMENT,
        bind_now=False,
        environment_sha256=PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256,
        loader_policy_sha256=PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256,
        closure_sha256=PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256,
        policy_sha256=PHASE1D4_SAFE_FIXTURE_POLICY_SHA256,
        root_sha256=_HISTORICAL_ROOT_SHA256,
        root_size=_HISTORICAL_ROOT_SIZE,
    ),
    _PinnedProfile(
        name=PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME,
        environment=PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT,
        bind_now=True,
        environment_sha256=PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
        loader_policy_sha256=(
            PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        ),
        closure_sha256=PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
        policy_sha256=PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256,
        root_sha256=_HISTORICAL_ROOT_SHA256,
        root_size=_HISTORICAL_ROOT_SIZE,
    ),
    _PinnedProfile(
        name=PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME,
        environment=PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT,
        bind_now=True,
        environment_sha256=PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
        loader_policy_sha256=(
            PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        ),
        closure_sha256=(
            PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
        ),
        policy_sha256=PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256,
        root_sha256=PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256,
        root_size=PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SIZE,
    ),
)


def _profile(name: object) -> _PinnedProfile:
    if type(name) is not str:
        raise LiveObjectPolicyError("unknown live-object policy")
    for profile in _PINNED_PROFILES:
        if name == profile.name:
            return profile
    raise LiveObjectPolicyError("unknown live-object policy")


def _segment(
    virtual_address: int,
    memory_size: int,
    file_offset: int,
    file_size: int,
) -> tuple[ExecutableLoadSegment, ...]:
    return (
        ExecutableLoadSegment(
            virtual_address=virtual_address,
            memory_size=memory_size,
            file_offset=file_offset,
            file_size=file_size,
            alignment=4_096,
        ),
    )


def _expected_objects(profile: _PinnedProfile) -> tuple[ClosureObject, ...]:
    return (
        ClosureObject(
            canonical_path=PHASE1D4_SAFE_FIXTURE_ROOT_PATH,
            elf_type=ET_EXEC,
            sha256=profile.root_sha256,
            size=profile.root_size,
            soname=None,
            needed=("libm.so.6", "libgcc_s.so.1", "libc.so.6"),
            executable_segments=_segment(
                4_218_880, 1_111_937, 24_576, 1_111_937
            ),
            role="root",
        ),
        ClosureObject(
            canonical_path=(
                "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
            ),
            elf_type=ET_DYN,
            sha256=(
                "1cd555ac46b7887edeaf3c42aac5408c"
                "8135e52f6b37870da2cf82d5fe14e829"
            ),
            size=236_616,
            soname="ld-linux-x86-64.so.2",
            needed=(),
            executable_segments=_segment(4_096, 172_437, 4_096, 172_437),
            role="interpreter",
        ),
        ClosureObject(
            canonical_path="/usr/lib/x86_64-linux-gnu/libm.so.6",
            elf_type=ET_DYN,
            sha256=(
                "1b87a1a50b496cfead2b0ad134c2ff5"
                "36705c82608db240c7e8aa48d6c0e4217"
            ),
            size=952_616,
            soname="libm.so.6",
            needed=("libc.so.6", "ld-linux-x86-64.so.2"),
            executable_segments=_segment(65_536, 517_045, 65_536, 517_045),
            role="dependency",
        ),
        ClosureObject(
            canonical_path="/usr/lib/x86_64-linux-gnu/libc.so.6",
            elf_type=ET_DYN,
            sha256=(
                "d8db8739a1633c972cec6a4fe0566bdc"
                "ec6fd088f98723492ab0361f66238f75"
            ),
            size=2_125_328,
            soname="libc.so.6",
            needed=("ld-linux-x86-64.so.2",),
            executable_segments=_segment(
                163_840, 1_604_921, 163_840, 1_604_921
            ),
            role="dependency",
        ),
        ClosureObject(
            canonical_path="/usr/lib/x86_64-linux-gnu/libgcc_s.so.1",
            elf_type=ET_DYN,
            sha256=(
                "d93224d2b0dab4247598be683adca02f"
                "5cf00586f99c187579cd7e92058fb7cb"
            ),
            size=183_024,
            soname="libgcc_s.so.1",
            needed=("libc.so.6", "ld-linux-x86-64.so.2"),
            executable_segments=_segment(16_384, 145_237, 16_384, 145_237),
            role="dependency",
        ),
    )


def _expected_edges() -> tuple[ClosureEdge, ...]:
    return tuple(
        ClosureEdge(*values)
        for values in (
            (0, 0, "libm.so.6", 2),
            (0, 1, "libgcc_s.so.1", 4),
            (0, 2, "libc.so.6", 3),
            (2, 0, "libc.so.6", 3),
            (2, 1, "ld-linux-x86-64.so.2", 1),
            (3, 0, "ld-linux-x86-64.so.2", 1),
            (4, 0, "libc.so.6", 3),
            (4, 1, "ld-linux-x86-64.so.2", 1),
        )
    )


def _make_loader_policy(profile: _PinnedProfile) -> LoaderResolutionPolicy:
    policy = LoaderResolutionPolicy(
        image_sha256=PHASE1D4_SAFE_FIXTURE_IMAGE_SHA256,
        resolver_policy_sha256=PHASE1D4_SAFE_FIXTURE_RESOLVER_POLICY_SHA256,
        system_directories=("/usr/lib/x86_64-linux-gnu",),
        interpreter_request="/lib64/ld-linux-x86-64.so.2",
        interpreter_canonical_path=(
            "/usr/lib/x86_64-linux-gnu/ld-linux-x86-64.so.2"
        ),
        environment=profile.environment,
        cache_sha256=_EMPTY_SHA256,
        cache_disabled=True,
        preload_absent=True,
        hwcaps_variants_absent=True,
        glibc_tunables=PHASE1D4_SAFE_FIXTURE_GLIBC_TUNABLES,
        bind_now=profile.bind_now,
    )
    if (
        policy.environment_sha256 != profile.environment_sha256
        or policy.digest() != profile.loader_policy_sha256
    ):
        raise LiveObjectPolicyError("safe-fixture loader-policy pin is stale")
    return policy


def _make_manifest(
    loader_policy: LoaderResolutionPolicy,
    profile: _PinnedProfile,
) -> ObjectClosureManifest:
    manifest = ObjectClosureManifest(
        image_sha256=PHASE1D4_SAFE_FIXTURE_IMAGE_SHA256,
        resolver_policy_sha256=PHASE1D4_SAFE_FIXTURE_RESOLVER_POLICY_SHA256,
        loader_policy_sha256=profile.loader_policy_sha256,
        environment_sha256=profile.environment_sha256,
        cache_sha256=_EMPTY_SHA256,
        cache_disabled=True,
        preload_absent=True,
        hwcaps_variants_absent=True,
        system_directories=loader_policy.system_directories,
        interpreter_request=loader_policy.interpreter_request,
        interpreter_index=1,
        objects=_expected_objects(profile),
        edges=_expected_edges(),
    )
    if manifest.digest() != profile.closure_sha256:
        raise LiveObjectPolicyError("safe-fixture closure pin is stale")
    return manifest


def _make_kernel_policy() -> RuntimeKernelExecPolicy:
    policy = RuntimeKernelExecPolicy(
        vdso_size=PHASE1D4_SAFE_FIXTURE_VDSO_SIZE,
        vdso_sha256=PHASE1D4_SAFE_FIXTURE_VDSO_SHA256,
        vdso_permissions=PHASE1D4_SAFE_FIXTURE_VDSO_PERMISSIONS,
        vsyscall_permissions=PHASE1D4_SAFE_FIXTURE_VSYSCALL_PERMISSIONS,
    )
    if policy.digest() != PHASE1D4_SAFE_FIXTURE_KERNEL_POLICY_SHA256:
        raise LiveObjectPolicyError("safe-fixture kernel-policy pin is stale")
    return policy


def _decoded(canonical: bytes) -> object:
    return json.loads(canonical.decode("ascii"))


def _policy_bytes(
    *,
    name: str,
    image_sha256: str,
    root_path: str,
    loader_policy: LoaderResolutionPolicy,
    manifest: ObjectClosureManifest,
    expected_closure_sha256: str,
    kernel_release: str,
    machine: str,
    kernel_policy: RuntimeKernelExecPolicy,
    expected_kernel_policy_sha256: str,
) -> bytes:
    payload = {
        "backend": BACKEND,
        "expected_closure_sha256": expected_closure_sha256,
        "expected_kernel_policy_sha256": expected_kernel_policy_sha256,
        "image_sha256": image_sha256,
        "kernel": {
            "machine": machine,
            "policy": _decoded(kernel_policy.canonical_bytes()),
            "release": kernel_release,
        },
        "loader_policy": _decoded(loader_policy.canonical_bytes()),
        "manifest": _decoded(manifest.canonical_bytes()),
        "name": name,
        "root_path": root_path,
        "schema_version": SCHEMA_VERSION,
    }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_POLICY_BYTES:
        raise LiveObjectPolicyError("live-object policy exceeds hard capacity")
    return encoded


def _require_exact_bundle(
    *,
    name: object,
    image_sha256: object,
    root_path: object,
    loader_policy: object,
    manifest: object,
    expected_closure_sha256: object,
    kernel_release: object,
    machine: object,
    kernel_policy: object,
    expected_kernel_policy_sha256: object,
) -> None:
    profile = _profile(name)
    scalars = (
        (name, profile.name, "policy name"),
        (image_sha256, PHASE1D4_SAFE_FIXTURE_IMAGE_SHA256, "image"),
        (root_path, PHASE1D4_SAFE_FIXTURE_ROOT_PATH, "root path"),
        (
            expected_closure_sha256,
            profile.closure_sha256,
            "closure pin",
        ),
        (
            kernel_release,
            PHASE1D4_SAFE_FIXTURE_KERNEL_RELEASE,
            "kernel release",
        ),
        (machine, PHASE1D4_SAFE_FIXTURE_MACHINE, "machine"),
        (
            expected_kernel_policy_sha256,
            PHASE1D4_SAFE_FIXTURE_KERNEL_POLICY_SHA256,
            "kernel-policy pin",
        ),
    )
    for observed, expected, label in scalars:
        if type(observed) is not str or observed != expected:
            raise LiveObjectPolicyError(f"safe-fixture {label} differs from pin")
    if type(loader_policy) is not LoaderResolutionPolicy:
        raise LiveObjectPolicyError("loader policy has the wrong exact type")
    if type(manifest) is not ObjectClosureManifest:
        raise LiveObjectPolicyError("closure manifest has the wrong exact type")
    if type(kernel_policy) is not RuntimeKernelExecPolicy:
        raise LiveObjectPolicyError("kernel policy has the wrong exact type")

    if (
        loader_policy.image_sha256 != image_sha256
        or loader_policy.environment != profile.environment
        or loader_policy.glibc_tunables
        != PHASE1D4_SAFE_FIXTURE_GLIBC_TUNABLES
        or loader_policy.bind_now is not profile.bind_now
        or loader_policy.environment_sha256 != profile.environment_sha256
        or loader_policy.digest() != profile.loader_policy_sha256
        or loader_policy.cache_sha256 != _EMPTY_SHA256
        or loader_policy.cache_disabled is not True
        or loader_policy.preload_absent is not True
        or loader_policy.hwcaps_variants_absent is not True
    ):
        raise LiveObjectPolicyError("safe-fixture loader policy differs from pin")
    if (
        manifest.image_sha256 != image_sha256
        or manifest.objects != _expected_objects(profile)
        or manifest.edges != _expected_edges()
        or manifest.objects[0].canonical_path != root_path
        or manifest.loader_policy_sha256 != profile.loader_policy_sha256
        or manifest.environment_sha256 != profile.environment_sha256
        or manifest.digest() != expected_closure_sha256
    ):
        raise LiveObjectPolicyError("safe-fixture closure differs from pin")
    if kernel_policy.digest() != expected_kernel_policy_sha256:
        raise LiveObjectPolicyError("safe-fixture kernel policy differs from pin")


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class LiveObjectPolicy:
    """One provenance-minted exact live-collector input bundle."""

    name: str
    image_sha256: str
    root_path: str
    loader_policy: LoaderResolutionPolicy
    manifest: ObjectClosureManifest
    expected_closure_sha256: str
    kernel_release: str
    machine: str
    kernel_policy: RuntimeKernelExecPolicy
    expected_kernel_policy_sha256: str
    policy_sha256: str
    schema_version: int = field(default=SCHEMA_VERSION)
    backend: str = field(default=BACKEND)
    _provenance: object = field(repr=False, compare=False)
    _minted_profile_name: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        name: str,
        image_sha256: str,
        root_path: str,
        loader_policy: LoaderResolutionPolicy,
        manifest: ObjectClosureManifest,
        expected_closure_sha256: str,
        kernel_release: str,
        machine: str,
        kernel_policy: RuntimeKernelExecPolicy,
        expected_kernel_policy_sha256: str,
    ) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError("LiveObjectPolicy is minted by the pinned registry")
        _require_exact_bundle(
            name=name,
            image_sha256=image_sha256,
            root_path=root_path,
            loader_policy=loader_policy,
            manifest=manifest,
            expected_closure_sha256=expected_closure_sha256,
            kernel_release=kernel_release,
            machine=machine,
            kernel_policy=kernel_policy,
            expected_kernel_policy_sha256=expected_kernel_policy_sha256,
        )
        encoded = _policy_bytes(
            name=name,
            image_sha256=image_sha256,
            root_path=root_path,
            loader_policy=loader_policy,
            manifest=manifest,
            expected_closure_sha256=expected_closure_sha256,
            kernel_release=kernel_release,
            machine=machine,
            kernel_policy=kernel_policy,
            expected_kernel_policy_sha256=expected_kernel_policy_sha256,
        )
        policy_sha256 = hashlib.sha256(encoded).hexdigest()
        if policy_sha256 != _profile(name).policy_sha256:
            raise LiveObjectPolicyError("safe-fixture live-object pin is stale")
        mint_witness = _retain_mint(self, name)
        values = {
            "name": name,
            "image_sha256": image_sha256,
            "root_path": root_path,
            "loader_policy": loader_policy,
            "manifest": manifest,
            "expected_closure_sha256": expected_closure_sha256,
            "kernel_release": kernel_release,
            "machine": machine,
            "kernel_policy": kernel_policy,
            "expected_kernel_policy_sha256": expected_kernel_policy_sha256,
            "policy_sha256": policy_sha256,
            "schema_version": SCHEMA_VERSION,
            "backend": BACKEND,
            "_provenance": token,
            "_minted_profile_name": name,
            "_mint_witness": mint_witness,
        }
        for field_name, value in values.items():
            object.__setattr__(self, field_name, value)

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _PROVENANCE_TOKEN
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or type(self._minted_profile_name) is not str
            or self._minted_profile_name != self.name
            or not _mint_is_current(
                self,
                self._minted_profile_name,
                self._mint_witness,
            )
        ):
            raise LiveObjectPolicyError(
                "live-object policy provenance or schema is stale"
            )
        _require_exact_bundle(
            name=self.name,
            image_sha256=self.image_sha256,
            root_path=self.root_path,
            loader_policy=self.loader_policy,
            manifest=self.manifest,
            expected_closure_sha256=self.expected_closure_sha256,
            kernel_release=self.kernel_release,
            machine=self.machine,
            kernel_policy=self.kernel_policy,
            expected_kernel_policy_sha256=(
                self.expected_kernel_policy_sha256
            ),
        )
        encoded = _policy_bytes(
            name=self.name,
            image_sha256=self.image_sha256,
            root_path=self.root_path,
            loader_policy=self.loader_policy,
            manifest=self.manifest,
            expected_closure_sha256=self.expected_closure_sha256,
            kernel_release=self.kernel_release,
            machine=self.machine,
            kernel_policy=self.kernel_policy,
            expected_kernel_policy_sha256=(
                self.expected_kernel_policy_sha256
            ),
        )
        if (
            type(self.policy_sha256) is not str
            or self.policy_sha256 != _profile(self.name).policy_sha256
            or hashlib.sha256(encoded).hexdigest() != self.policy_sha256
        ):
            raise LiveObjectPolicyError("live-object policy digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.policy_sha256


def available_live_object_policies() -> tuple[str, ...]:
    """Return immutable registry keys in canonical order."""
    return tuple(profile.name for profile in _PINNED_PROFILES)


def make_live_object_policy(name: str) -> LiveObjectPolicy:
    """Mint one fresh exact policy by registry name."""
    profile = _profile(name)
    loader_policy = _make_loader_policy(profile)
    return LiveObjectPolicy(
        _PROVENANCE_TOKEN,
        name=profile.name,
        image_sha256=PHASE1D4_SAFE_FIXTURE_IMAGE_SHA256,
        root_path=PHASE1D4_SAFE_FIXTURE_ROOT_PATH,
        loader_policy=loader_policy,
        manifest=_make_manifest(loader_policy, profile),
        expected_closure_sha256=profile.closure_sha256,
        kernel_release=PHASE1D4_SAFE_FIXTURE_KERNEL_RELEASE,
        machine=PHASE1D4_SAFE_FIXTURE_MACHINE,
        kernel_policy=_make_kernel_policy(),
        expected_kernel_policy_sha256=(
            PHASE1D4_SAFE_FIXTURE_KERNEL_POLICY_SHA256
        ),
    )


def make_phase1d4_safe_fixture_live_object_policy() -> LiveObjectPolicy:
    """Mint the historical non-authoritative safe-fixture policy."""
    return make_live_object_policy(PHASE1D4_SAFE_FIXTURE_POLICY_NAME)


def make_phase1d5_eager_safe_fixture_live_object_policy() -> LiveObjectPolicy:
    """Mint the exact eager-binding prerequisite policy."""
    return make_live_object_policy(PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME)


def make_phase1d5_confined_eager_safe_fixture_live_object_policy(
) -> LiveObjectPolicy:
    """Mint the distinct confined-app eager prerequisite policy."""
    return make_live_object_policy(
        PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME
    )
