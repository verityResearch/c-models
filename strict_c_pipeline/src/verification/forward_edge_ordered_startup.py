"""Pure, non-authoritative Phase-1D5 ordered-startup contracts.

This module pins one exact safe-fixture ``_start``/libc/``main`` stack shape.
It rejects naive constructor-to-``main`` shortcuts, but it does not observe the
interval between its two anchors.  It is therefore bypassable without
gap-free control-flow and executable-map history and never grants verifier
authority.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
import threading
import weakref

from .forward_edge_live_object_policy import (
    PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256,
    PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256,
    PHASE1D4_SAFE_FIXTURE_POLICY_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256 as LIVE_CONFINED_EAGER_POLICY_SHA256,
    PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256,
    PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256 as LIVE_EAGER_POLICY_SHA256,
)


SCHEMA_VERSION = 1
BACKEND = "cmodels-ordered-startup-capability-v1-non-authoritative"
PHASE1D5_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d5-safe-fixture-ordered-startup-capability-non-authoritative"
)
PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d5-eager-safe-fixture-ordered-startup-capability-non-authoritative"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME = (
    "phase1d5-confined-eager-safe-fixture-ordered-startup-capability-"
    "non-authoritative"
)
PHASE1D5_SAFE_FIXTURE_PROFILE_NAME = "historical"
PHASE1D5_EAGER_SAFE_FIXTURE_PROFILE_NAME = "eager"
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME = "confined-eager"
PHASE1D5_SAFE_FIXTURE_IMAGE_SHA256 = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b"
    "3547f7a230d5a3ad5e68a7f53c6ed79db"
)
PHASE1D5_SAFE_FIXTURE_ROOT_PATH = "/sbx/app"
PHASE1D5_SAFE_FIXTURE_ROOT_SHA256 = (
    "895db7a0f742be6fb5d474e89084e566"
    "1dc0e2e99a1048c4e71e2799e8879cb6"
)
PHASE1D5_SAFE_FIXTURE_ROOT_ENTRY_RIP = 0x406570
PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES = bytes.fromhex(
    "f30f1efa31ed4989d15e4889e24883e4f050544531c031c948c7c71f575100"
    "ff15233a1400"
)
PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256 = hashlib.sha256(
    PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES
).hexdigest()
PHASE1D5_SAFE_FIXTURE_ROOT_CALL_RIP = 0x40658F
PHASE1D5_SAFE_FIXTURE_ROOT_RETURN_RIP = 0x406595
PHASE1D5_SAFE_FIXTURE_CALLER_RIP = 0x51571F
PHASE1D5_SAFE_FIXTURE_LIBC_PATH = "/usr/lib/x86_64-linux-gnu/libc.so.6"
PHASE1D5_SAFE_FIXTURE_LIBC_SHA256 = (
    "d8db8739a1633c972cec6a4fe0566bdc"
    "ec6fd088f98723492ab0361f66238f75"
)
PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_VIRTUAL_ADDRESS = 0x28000
PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_FILE_OFFSET = 0x28000
PHASE1D5_SAFE_FIXTURE_LIBC_START_MAIN_OFFSET = 0x2A200
PHASE1D5_SAFE_FIXTURE_HELPER_CALL_OFFSET = 0x2A286
PHASE1D5_SAFE_FIXTURE_HELPER_RETURN_OFFSET = 0x2A28B
PHASE1D5_SAFE_FIXTURE_MAIN_CALL_OFFSET = 0x2A1C8
PHASE1D5_SAFE_FIXTURE_MAIN_RETURN_OFFSET = 0x2A1CA

_MAX_POLICY_BYTES = 16 * 1024
_UINT64_MAX = (1 << 64) - 1
_UINT32_MAX = (1 << 32) - 1
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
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
            raise OrderedStartupError("ordered-startup mint identity collided")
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


class OrderedStartupError(ValueError):
    """Ordered-startup evidence or its pinned capability is invalid."""


def _policy_bytes(
    *,
    name: str,
    image_sha256: str,
    root_path: str,
    root_sha256: str,
    root_entry_rip: int,
    root_block_bytes: bytes,
    root_block_sha256: str,
    root_call_rip: int,
    root_return_rip: int,
    caller_rip: int,
    libc_path: str,
    libc_sha256: str,
    libc_exec_segment_virtual_address: int,
    libc_exec_segment_file_offset: int,
    libc_start_main_offset: int,
    helper_call_offset: int,
    helper_return_offset: int,
    main_call_offset: int,
    main_return_offset: int,
    profile_name: str,
    live_object_policy_sha256: str,
    environment_sha256: str,
    loader_policy_sha256: str,
    closure_sha256: str,
) -> bytes:
    payload = {
        "backend": BACKEND,
        "caller_rip": caller_rip,
        "image_sha256": image_sha256,
        "libc": {
            "exec_segment_file_offset": libc_exec_segment_file_offset,
            "exec_segment_virtual_address": (
                libc_exec_segment_virtual_address
            ),
            "helper_call_offset": helper_call_offset,
            "helper_return_offset": helper_return_offset,
            "libc_start_main_offset": libc_start_main_offset,
            "main_call_offset": main_call_offset,
            "main_return_offset": main_return_offset,
            "path": libc_path,
            "sha256": libc_sha256,
        },
        "name": name,
        "non_authoritative": True,
        "root": {
            "block_bytes": root_block_bytes.hex(),
            "block_sha256": root_block_sha256,
            "call_rip": root_call_rip,
            "entry_rip": root_entry_rip,
            "path": root_path,
            "return_rip": root_return_rip,
            "sha256": root_sha256,
        },
        "schema_version": SCHEMA_VERSION,
    }
    if profile_name != PHASE1D5_SAFE_FIXTURE_PROFILE_NAME:
        payload["loader_profile"] = {
            "closure_sha256": closure_sha256,
            "environment_sha256": environment_sha256,
            "live_object_policy_sha256": live_object_policy_sha256,
            "loader_policy_sha256": loader_policy_sha256,
            "name": profile_name,
        }
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    if len(encoded) > _MAX_POLICY_BYTES:
        raise OrderedStartupError("ordered-startup policy exceeds hard capacity")
    return encoded


def _require_exact_bundle(**values: object) -> None:
    profile_name = values.get("profile_name")
    if profile_name == PHASE1D5_SAFE_FIXTURE_PROFILE_NAME:
        name = PHASE1D5_SAFE_FIXTURE_POLICY_NAME
        live_object_policy_sha256 = PHASE1D4_SAFE_FIXTURE_POLICY_SHA256
        environment_sha256 = PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256
        loader_policy_sha256 = PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256
        closure_sha256 = PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256
    elif profile_name == PHASE1D5_EAGER_SAFE_FIXTURE_PROFILE_NAME:
        name = PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME
        live_object_policy_sha256 = LIVE_EAGER_POLICY_SHA256
        environment_sha256 = PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
        loader_policy_sha256 = PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        closure_sha256 = PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    elif profile_name == PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME:
        name = PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME
        live_object_policy_sha256 = LIVE_CONFINED_EAGER_POLICY_SHA256
        environment_sha256 = PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
        loader_policy_sha256 = PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
        closure_sha256 = PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    else:
        raise OrderedStartupError("ordered-startup loader profile is unknown")
    expected = {
        "name": name,
        "image_sha256": PHASE1D5_SAFE_FIXTURE_IMAGE_SHA256,
        "root_path": PHASE1D5_SAFE_FIXTURE_ROOT_PATH,
        "root_sha256": (
            PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256
            if profile_name
            == PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME
            else PHASE1D5_SAFE_FIXTURE_ROOT_SHA256
        ),
        "root_entry_rip": PHASE1D5_SAFE_FIXTURE_ROOT_ENTRY_RIP,
        "root_block_bytes": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES,
        "root_block_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
        "root_call_rip": PHASE1D5_SAFE_FIXTURE_ROOT_CALL_RIP,
        "root_return_rip": PHASE1D5_SAFE_FIXTURE_ROOT_RETURN_RIP,
        "caller_rip": PHASE1D5_SAFE_FIXTURE_CALLER_RIP,
        "libc_path": PHASE1D5_SAFE_FIXTURE_LIBC_PATH,
        "libc_sha256": PHASE1D5_SAFE_FIXTURE_LIBC_SHA256,
        "libc_exec_segment_virtual_address": (
            PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_VIRTUAL_ADDRESS
        ),
        "libc_exec_segment_file_offset": (
            PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_FILE_OFFSET
        ),
        "libc_start_main_offset": PHASE1D5_SAFE_FIXTURE_LIBC_START_MAIN_OFFSET,
        "helper_call_offset": PHASE1D5_SAFE_FIXTURE_HELPER_CALL_OFFSET,
        "helper_return_offset": PHASE1D5_SAFE_FIXTURE_HELPER_RETURN_OFFSET,
        "main_call_offset": PHASE1D5_SAFE_FIXTURE_MAIN_CALL_OFFSET,
        "main_return_offset": PHASE1D5_SAFE_FIXTURE_MAIN_RETURN_OFFSET,
        "profile_name": profile_name,
        "live_object_policy_sha256": live_object_policy_sha256,
        "environment_sha256": environment_sha256,
        "loader_policy_sha256": loader_policy_sha256,
        "closure_sha256": closure_sha256,
    }
    if set(values) != set(expected):
        raise OrderedStartupError("ordered-startup policy fields differ from pin")
    for field_name, expected_value in expected.items():
        observed = values[field_name]
        if type(observed) is not type(expected_value) or observed != expected_value:
            raise OrderedStartupError(
                f"safe-fixture ordered-startup {field_name} differs from pin"
            )
    if hashlib.sha256(values["root_block_bytes"]).hexdigest() != values[
        "root_block_sha256"
    ]:
        raise OrderedStartupError("ordered-startup root block digest is stale")


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class OrderedStartupPolicy:
    """One provenance-minted, non-authoritative startup capability."""

    name: str
    image_sha256: str
    root_path: str
    root_sha256: str
    root_entry_rip: int
    root_block_bytes: bytes
    root_block_sha256: str
    root_call_rip: int
    root_return_rip: int
    caller_rip: int
    libc_path: str
    libc_sha256: str
    libc_exec_segment_virtual_address: int
    libc_exec_segment_file_offset: int
    libc_start_main_offset: int
    helper_call_offset: int
    helper_return_offset: int
    main_call_offset: int
    main_return_offset: int
    profile_name: str
    live_object_policy_sha256: str
    environment_sha256: str
    loader_policy_sha256: str
    closure_sha256: str
    policy_sha256: str
    schema_version: int = field(default=SCHEMA_VERSION)
    backend: str = field(default=BACKEND)
    non_authoritative: bool = field(default=True)
    _provenance: object = field(repr=False, compare=False)
    _minted_profile_name: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)

    def __init__(self, token: object, **values: object) -> None:
        if token is not _PROVENANCE_TOKEN:
            raise TypeError(
                "OrderedStartupPolicy is minted by the pinned registry"
            )
        _require_exact_bundle(**values)
        encoded = _policy_bytes(**values)
        policy_sha256 = hashlib.sha256(encoded).hexdigest()
        profile_name = values["profile_name"]
        expected_policy_sha256 = _profile_policy_sha256(profile_name)
        if policy_sha256 != expected_policy_sha256:
            raise OrderedStartupError("safe-fixture ordered-startup pin is stale")
        mint_witness = _retain_mint(self, profile_name)
        for field_name, value in values.items():
            object.__setattr__(self, field_name, value)
        object.__setattr__(self, "policy_sha256", policy_sha256)
        object.__setattr__(self, "schema_version", SCHEMA_VERSION)
        object.__setattr__(self, "backend", BACKEND)
        object.__setattr__(self, "non_authoritative", True)
        object.__setattr__(self, "_provenance", token)
        object.__setattr__(self, "_minted_profile_name", profile_name)
        object.__setattr__(self, "_mint_witness", mint_witness)

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _PROVENANCE_TOKEN
            or type(self.schema_version) is not int
            or self.schema_version != SCHEMA_VERSION
            or type(self.backend) is not str
            or self.backend != BACKEND
            or self.non_authoritative is not True
            or type(self._minted_profile_name) is not str
            or self._minted_profile_name != self.profile_name
            or not _mint_is_current(
                self,
                self._minted_profile_name,
                self._mint_witness,
            )
        ):
            raise OrderedStartupError(
                "ordered-startup provenance or schema is stale"
            )
        values = {
            field_name: getattr(self, field_name)
            for field_name in _PINNED_FIELD_NAMES
        }
        _require_exact_bundle(**values)
        encoded = _policy_bytes(**values)
        if (
            type(self.policy_sha256) is not str
            or self.policy_sha256 != _profile_policy_sha256(self.profile_name)
            or hashlib.sha256(encoded).hexdigest() != self.policy_sha256
        ):
            raise OrderedStartupError("ordered-startup policy digest mismatch")
        return encoded

    def digest(self) -> str:
        self.canonical_bytes()
        return self.policy_sha256


_PINNED_FIELD_NAMES = (
    "name",
    "image_sha256",
    "root_path",
    "root_sha256",
    "root_entry_rip",
    "root_block_bytes",
    "root_block_sha256",
    "root_call_rip",
    "root_return_rip",
    "caller_rip",
    "libc_path",
    "libc_sha256",
    "libc_exec_segment_virtual_address",
    "libc_exec_segment_file_offset",
    "libc_start_main_offset",
    "helper_call_offset",
    "helper_return_offset",
    "main_call_offset",
    "main_return_offset",
    "profile_name",
    "live_object_policy_sha256",
    "environment_sha256",
    "loader_policy_sha256",
    "closure_sha256",
)


PHASE1D5_SAFE_FIXTURE_POLICY_SHA256 = (
    "960a0b5dc4fae2ae42d15fe67fb620bc12d3d8c13ca597a870e15c7f67dda2f4"
)
PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256 = (
    "31d50354d64317a7d6d1f02d5fd8968286ac97c20bd50c134e5df9467effc987"
)
PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256 = (
    "f025aec6d79c6f6949c5cb040d4c03af7661118c680474c5f2c0d36dbc6ac128"
)


def _profile_policy_sha256(profile_name: object) -> str:
    if profile_name == PHASE1D5_SAFE_FIXTURE_PROFILE_NAME:
        return PHASE1D5_SAFE_FIXTURE_POLICY_SHA256
    if profile_name == PHASE1D5_EAGER_SAFE_FIXTURE_PROFILE_NAME:
        return PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    if profile_name == PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME:
        return PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
    raise OrderedStartupError("ordered-startup loader profile is unknown")


def _profile_values(
    *, eager: bool, confined: bool = False
) -> dict[str, object]:
    if (
        type(eager) is not bool
        or type(confined) is not bool
        or confined and not eager
    ):
        raise OrderedStartupError("ordered-startup profile selector is invalid")
    if confined:
        return {
            "name": PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_NAME,
            "profile_name": PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_PROFILE_NAME,
            "live_object_policy_sha256": LIVE_CONFINED_EAGER_POLICY_SHA256,
            "environment_sha256": PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
            "loader_policy_sha256": (
                PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
            ),
            "closure_sha256": (
                PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
            ),
        }
    if eager:
        return {
            "name": PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_NAME,
            "profile_name": PHASE1D5_EAGER_SAFE_FIXTURE_PROFILE_NAME,
            "live_object_policy_sha256": LIVE_EAGER_POLICY_SHA256,
            "environment_sha256": PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256,
            "loader_policy_sha256": (
                PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
            ),
            "closure_sha256": PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256,
        }
    return {
        "name": PHASE1D5_SAFE_FIXTURE_POLICY_NAME,
        "profile_name": PHASE1D5_SAFE_FIXTURE_PROFILE_NAME,
        "live_object_policy_sha256": PHASE1D4_SAFE_FIXTURE_POLICY_SHA256,
        "environment_sha256": PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256,
        "loader_policy_sha256": PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256,
        "closure_sha256": PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256,
    }


def make_phase1d5_safe_fixture_ordered_startup_policy() -> OrderedStartupPolicy:
    """Mint the sole pinned non-authoritative ordered-startup capability."""
    return OrderedStartupPolicy(
        _PROVENANCE_TOKEN,
        **{
            **_profile_values(eager=False),
            "image_sha256": PHASE1D5_SAFE_FIXTURE_IMAGE_SHA256,
            "root_path": PHASE1D5_SAFE_FIXTURE_ROOT_PATH,
            "root_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_SHA256,
            "root_entry_rip": PHASE1D5_SAFE_FIXTURE_ROOT_ENTRY_RIP,
            "root_block_bytes": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES,
            "root_block_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
            "root_call_rip": PHASE1D5_SAFE_FIXTURE_ROOT_CALL_RIP,
            "root_return_rip": PHASE1D5_SAFE_FIXTURE_ROOT_RETURN_RIP,
            "caller_rip": PHASE1D5_SAFE_FIXTURE_CALLER_RIP,
            "libc_path": PHASE1D5_SAFE_FIXTURE_LIBC_PATH,
            "libc_sha256": PHASE1D5_SAFE_FIXTURE_LIBC_SHA256,
            "libc_exec_segment_virtual_address": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_VIRTUAL_ADDRESS
            ),
            "libc_exec_segment_file_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_FILE_OFFSET
            ),
            "libc_start_main_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_START_MAIN_OFFSET
            ),
            "helper_call_offset": PHASE1D5_SAFE_FIXTURE_HELPER_CALL_OFFSET,
            "helper_return_offset": PHASE1D5_SAFE_FIXTURE_HELPER_RETURN_OFFSET,
            "main_call_offset": PHASE1D5_SAFE_FIXTURE_MAIN_CALL_OFFSET,
            "main_return_offset": PHASE1D5_SAFE_FIXTURE_MAIN_RETURN_OFFSET,
        },
    )


def make_phase1d5_eager_safe_fixture_ordered_startup_policy(
) -> OrderedStartupPolicy:
    """Mint the exact eager, non-authoritative startup capability."""
    return OrderedStartupPolicy(
        _PROVENANCE_TOKEN,
        **{
            **_profile_values(eager=True),
            "image_sha256": PHASE1D5_SAFE_FIXTURE_IMAGE_SHA256,
            "root_path": PHASE1D5_SAFE_FIXTURE_ROOT_PATH,
            "root_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_SHA256,
            "root_entry_rip": PHASE1D5_SAFE_FIXTURE_ROOT_ENTRY_RIP,
            "root_block_bytes": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES,
            "root_block_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
            "root_call_rip": PHASE1D5_SAFE_FIXTURE_ROOT_CALL_RIP,
            "root_return_rip": PHASE1D5_SAFE_FIXTURE_ROOT_RETURN_RIP,
            "caller_rip": PHASE1D5_SAFE_FIXTURE_CALLER_RIP,
            "libc_path": PHASE1D5_SAFE_FIXTURE_LIBC_PATH,
            "libc_sha256": PHASE1D5_SAFE_FIXTURE_LIBC_SHA256,
            "libc_exec_segment_virtual_address": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_VIRTUAL_ADDRESS
            ),
            "libc_exec_segment_file_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_FILE_OFFSET
            ),
            "libc_start_main_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_START_MAIN_OFFSET
            ),
            "helper_call_offset": PHASE1D5_SAFE_FIXTURE_HELPER_CALL_OFFSET,
            "helper_return_offset": PHASE1D5_SAFE_FIXTURE_HELPER_RETURN_OFFSET,
            "main_call_offset": PHASE1D5_SAFE_FIXTURE_MAIN_CALL_OFFSET,
            "main_return_offset": PHASE1D5_SAFE_FIXTURE_MAIN_RETURN_OFFSET,
        },
    )


def make_phase1d5_confined_eager_safe_fixture_ordered_startup_policy(
) -> OrderedStartupPolicy:
    """Mint the distinct confined-app eager startup capability."""
    return OrderedStartupPolicy(
        _PROVENANCE_TOKEN,
        **{
            **_profile_values(eager=True, confined=True),
            "image_sha256": PHASE1D5_SAFE_FIXTURE_IMAGE_SHA256,
            "root_path": PHASE1D5_SAFE_FIXTURE_ROOT_PATH,
            "root_sha256": PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_ROOT_SHA256,
            "root_entry_rip": PHASE1D5_SAFE_FIXTURE_ROOT_ENTRY_RIP,
            "root_block_bytes": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_BYTES,
            "root_block_sha256": PHASE1D5_SAFE_FIXTURE_ROOT_BLOCK_SHA256,
            "root_call_rip": PHASE1D5_SAFE_FIXTURE_ROOT_CALL_RIP,
            "root_return_rip": PHASE1D5_SAFE_FIXTURE_ROOT_RETURN_RIP,
            "caller_rip": PHASE1D5_SAFE_FIXTURE_CALLER_RIP,
            "libc_path": PHASE1D5_SAFE_FIXTURE_LIBC_PATH,
            "libc_sha256": PHASE1D5_SAFE_FIXTURE_LIBC_SHA256,
            "libc_exec_segment_virtual_address": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_VIRTUAL_ADDRESS
            ),
            "libc_exec_segment_file_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_EXEC_SEGMENT_FILE_OFFSET
            ),
            "libc_start_main_offset": (
                PHASE1D5_SAFE_FIXTURE_LIBC_START_MAIN_OFFSET
            ),
            "helper_call_offset": PHASE1D5_SAFE_FIXTURE_HELPER_CALL_OFFSET,
            "helper_return_offset": PHASE1D5_SAFE_FIXTURE_HELPER_RETURN_OFFSET,
            "main_call_offset": PHASE1D5_SAFE_FIXTURE_MAIN_CALL_OFFSET,
            "main_return_offset": PHASE1D5_SAFE_FIXTURE_MAIN_RETURN_OFFSET,
        },
    )


def _positive_uint64(value: object) -> bool:
    return type(value) is int and 0 < value <= _UINT64_MAX


def _nonnegative_uint64(value: object) -> bool:
    return type(value) is int and 0 <= value <= _UINT64_MAX


def _valid_tid(value: object) -> bool:
    return type(value) is int and 0 < value <= _UINT32_MAX


@dataclass(frozen=True, slots=True)
class OrderedStartupTransition:
    """One observed root startup CALL transition."""

    tid: int
    rip_before: int
    rip_after: int
    rsp_before: int
    rsp_after: int
    ssp_before: int
    ssp_after: int
    rbp_after: int
    stack_return_rip: int
    shadow_return_rip: int
    libc_load_bias: int
    root_block_sha256: str

    def __post_init__(self) -> None:
        if not _startup_transition_is_well_formed(self):
            raise ValueError("ordered-startup transition is malformed")


@dataclass(frozen=True, slots=True)
class MainEntryAnchor:
    """One observed ``main`` entry with regular and shadow return chains."""

    tid: int
    rip: int
    rsp: int
    ssp: int
    rbp: int
    stack_return_rip: int
    shadow_main_return_rip: int
    shadow_helper_return_rip: int
    shadow_root_return_rip: int
    libc_rbp: int
    helper_return_rip: int
    libc_saved_rbp: int
    libc_return_rip: int
    libc_load_bias: int

    def __post_init__(self) -> None:
        if not _main_entry_is_well_formed(self):
            raise ValueError("main-entry anchor is malformed")


def _startup_transition_is_well_formed(value: object) -> bool:
    try:
        return bool(
            type(value) is OrderedStartupTransition
            and _valid_tid(value.tid)
            and all(
                _positive_uint64(item)
                for item in (
                    value.rip_before,
                    value.rip_after,
                    value.rsp_before,
                    value.rsp_after,
                    value.ssp_before,
                    value.ssp_after,
                    value.stack_return_rip,
                    value.shadow_return_rip,
                    value.libc_load_bias,
                )
            )
            and _nonnegative_uint64(value.rbp_after)
            and type(value.root_block_sha256) is str
            and _SHA256_RE.fullmatch(value.root_block_sha256) is not None
        )
    except AttributeError:
        return False


def _main_entry_is_well_formed(value: object) -> bool:
    try:
        return bool(
            type(value) is MainEntryAnchor
            and _valid_tid(value.tid)
            and all(
                _positive_uint64(item)
                for item in (
                    value.rip,
                    value.rsp,
                    value.ssp,
                    value.rbp,
                    value.stack_return_rip,
                    value.shadow_main_return_rip,
                    value.shadow_helper_return_rip,
                    value.shadow_root_return_rip,
                    value.libc_rbp,
                    value.helper_return_rip,
                    value.libc_return_rip,
                    value.libc_load_bias,
                )
            )
            and _nonnegative_uint64(value.libc_saved_rbp)
        )
    except AttributeError:
        return False


def _biased_address(load_bias: int, offset: int, label: str) -> int:
    if load_bias > _UINT64_MAX - offset:
        raise OrderedStartupError(f"{label} exceeds uint64")
    return load_bias + offset


def validate_ordered_startup_evidence(
    policy: OrderedStartupPolicy,
    caller_rip: int,
    startup: OrderedStartupTransition,
    main: MainEntryAnchor,
) -> None:
    """Validate a bound policy's anchors without claiming missing history."""
    if type(policy) is not OrderedStartupPolicy:
        raise OrderedStartupError("ordered-startup capability is absent or forged")
    policy.canonical_bytes()
    if type(caller_rip) is not int or caller_rip != policy.caller_rip:
        raise OrderedStartupError("ordered-startup caller differs from policy")
    if not _startup_transition_is_well_formed(startup):
        raise OrderedStartupError("startup transition is malformed or forged")
    if not _main_entry_is_well_formed(main):
        raise OrderedStartupError("main-entry anchor is malformed or forged")
    if (
        startup.tid != main.tid
        or startup.libc_load_bias != main.libc_load_bias
        or startup.libc_load_bias & 0xFFF
    ):
        raise OrderedStartupError("ordered-startup thread or libc bias changed")

    libc_start = _biased_address(
        startup.libc_load_bias,
        policy.libc_start_main_offset,
        "libc startup entry",
    )
    if (
        startup.rip_before != policy.root_call_rip
        or startup.rip_after != libc_start
        or startup.root_block_sha256 != policy.root_block_sha256
        or startup.rbp_after != 0
    ):
        raise OrderedStartupError("root startup transition differs from pin")
    if (
        startup.rsp_before < 8
        or startup.ssp_before < 8
        or startup.rsp_after != startup.rsp_before - 8
        or startup.ssp_after != startup.ssp_before - 8
    ):
        raise OrderedStartupError("root startup CALL did not push return slots")
    if (
        startup.stack_return_rip != policy.root_return_rip
        or startup.shadow_return_rip != policy.root_return_rip
    ):
        raise OrderedStartupError("root startup return slots differ from pin")

    main_return = _biased_address(
        main.libc_load_bias,
        policy.main_return_offset,
        "main return",
    )
    helper_return = _biased_address(
        main.libc_load_bias,
        policy.helper_return_offset,
        "helper return",
    )
    if main.rip != caller_rip:
        raise OrderedStartupError("main entry differs from pinned caller")
    if (
        main.stack_return_rip != main_return
        or main.shadow_main_return_rip != main_return
        or main.shadow_helper_return_rip != helper_return
        or main.shadow_root_return_rip != policy.root_return_rip
        or main.helper_return_rip != helper_return
        or main.libc_saved_rbp != 0
        or main.libc_return_rip != policy.root_return_rip
    ):
        raise OrderedStartupError("main entry return chain differs from pin")
    if main.ssp > _UINT64_MAX - 16 or main.ssp + 16 != startup.ssp_after:
        raise OrderedStartupError("main shadow return chain is not contiguous")
    if not main.rsp < main.rbp < main.libc_rbp < startup.rsp_before:
        raise OrderedStartupError("main regular frame chain is not ordered")
    if main.libc_rbp > _UINT64_MAX - 8 or main.libc_rbp + 8 != startup.rsp_after:
        raise OrderedStartupError("libc root frame does not bind the startup return")
