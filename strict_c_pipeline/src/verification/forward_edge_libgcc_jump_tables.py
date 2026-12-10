"""Independent held-byte policy for the pinned libgcc startup jump tables.

Phase 1D5D8I2 consumes the relocation-complete D8I1 startup inventory and a
separately committed policy artifact.  It proves that three exact libgcc
``__cpu_indicator_init`` dispatches still contain their pinned signed-dword
jump tables and mints the existing decoder's site-owned
``IndirectSiteRule`` values.  It opens no object path and executes no code.

Global relocation/IFUNC/GOT state, loader RSP history, a complete graph, live
collector provenance, and verifier or rollout authority remain outside this
contract.  The D8I1 relocation parser is queried only to reject a writer that
could overlap a dispatch or table span.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import threading
from types import MappingProxyType
from typing import Mapping, NoReturn
import weakref

from .forward_edge_live_decoder import (
    IndirectSiteRule,
    ObjectRelativeLocation,
    derive_indirect_site_authority_pin,
)
from .forward_edge_disassembly import ExactSpan
from .forward_edge_startup_relocations import (
    StartupRelocationManifest,
    held_relocation_overlaps,
)
from .forward_edge_tool_runner import (
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeResult,
)


SCHEMA_VERSION = 1
BACKEND = "independent-libgcc-indirect-site-policy-x86_64-v1"
BINDING_BACKEND = "held-libgcc-jump-table-binding-x86_64-v1"
CONSTRUCTOR_BACKEND = "held-libgcc-constructor-indirect-decode-x86_64-v1"
POLICY_NAME = "phase1d5-libgcc-cpu-indicator-indirect-sites-v1"
POLICY_SHA256 = "a608e4cf236a6be929d04d31ed6df23785b779da73869f422591807e4600ab00"
EAGER_POLICY_NAME = "phase1d5-eager-libgcc-cpu-indicator-indirect-sites-v1"
EAGER_POLICY_SHA256 = (
    "edc43021e245f2e469953d2f0cc3f986e11495466b1f4710b8081a616ad801ec"
)
CONFINED_EAGER_POLICY_NAME = (
    "phase1d5-confined-eager-libgcc-cpu-indicator-indirect-sites-v1"
)
CONFINED_EAGER_POLICY_SHA256 = (
    "100afe0bd7773d23291753338da743dcd8f416e0ca0dae292407b56ee7f68456"
)
EXPECTED_D8I1_SHA256 = (
    "ef3e0a2af73dd208a47386cd2ca003577bfc68b6f740271d4e1e9a8f926a2765"
)
EXPECTED_EAGER_D8I1_SHA256 = (
    "d20beab5a74ebc870b958f77b7551910981a16dc023b642d648bc52a28a6a2f8"
)
EXPECTED_CONFINED_EAGER_D8I1_SHA256 = (
    "25b047022a56dd8645633950c1f4b31b4eb66727f44b1601159f664ec7accf02"
)
EXPECTED_OBJECT_CLOSURE_SHA256 = (
    "eb418931437c8a80c78408a12f66addf46265797429acfc3e9ce23b6c065a83b"
)
EXPECTED_EAGER_OBJECT_CLOSURE_SHA256 = (
    "f3ed18eb47293ccc6090fdbc47ab49ca10f4b68e19a86ffa12d50c1e68c4231d"
)
EXPECTED_CONFINED_EAGER_OBJECT_CLOSURE_SHA256 = (
    "633ab38e1a49d0ed368e758a12468186c28d8642f99645dd1e57d9d32a20eefd"
)
EXPECTED_IMAGE_SHA256 = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
)
LIBGCC_OBJECT_INDEX = 4
LIBGCC_OBJECT_PATH = "/usr/lib/x86_64-linux-gnu/libgcc_s.so.1"
LIBGCC_OBJECT_SHA256 = (
    "d93224d2b0dab4247598be683adca02f5cf00586f99c187579cd7e92058fb7cb"
)
LIBGCC_OBJECT_SIZE = 183_024
ROOT_START = 0x4970
ROOT_SIZE = 0x10E5
ROOT_RAW_SHA256 = (
    "b45bccdb9decdb9bff782b028730b3685a0d187c376d357eca0cfe5f22d3366e"
)
EXPECTED_CONSTRUCTOR_DECODE_MANIFEST_SHA256 = (
    "7b59b223c742d0aca64125c07017a9afbbbd7e56eb994412674ed268bb656e53"
)
EXPECTED_CONSTRUCTOR_DECODE_RESULT_SHA256 = (
    "772af43a03ca51e880de2025b7cd622af213d81cc6cd013f8d966ec43abda91a"
)
SITE_RULE_COUNT = 3
PER_SITE_ARC_COUNT = 35
UNIQUE_TARGET_COUNT = 33

_ARTIFACT = Path(__file__).with_name("forward_edge_libgcc_jump_table_policy.json")
_EAGER_ARTIFACT = Path(__file__).with_name(
    "forward_edge_libgcc_jump_table_eager_policy.json"
)
_CONFINED_EAGER_ARTIFACT = Path(__file__).with_name(
    "forward_edge_libgcc_jump_table_confined_eager_policy.json"
)
_DOMAIN = b"c-models-independent-libgcc-indirect-site-policy-v1\0"
_TOKEN = object()
_SHA256_RE = re.compile(r"[0-9a-f]{64}\Z")
_IMAGE_RE = re.compile(r"sha256:[0-9a-f]{64}\Z")
_UINT64_MAX = (1 << 64) - 1
_MAX_ARTIFACT_BYTES = 64 * 1024
_MAX_SITES = 16
_MAX_TABLE_ENTRIES = 4_096
_MAX_MANIFEST_BYTES = 1024 * 1024
_PT_LOAD = 1
_MINT_REGISTRY_LOCK = threading.Lock()
_MINT_REGISTRY: dict[
    int,
    tuple[weakref.ReferenceType[object], str, object],
] = {}


class LibgccJumpTableError(RuntimeError):
    """The pinned policy or held libgcc evidence failed closed."""


def _fail(message: str) -> NoReturn:
    raise LibgccJumpTableError(message)


def _release_mint(key: int, observed: weakref.ReferenceType[object]) -> None:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(key)
        if retained is not None and retained[0] is observed:
            del _MINT_REGISTRY[key]


def _retain_mint(instance: object, policy_sha256: str) -> object:
    witness = object()
    key = id(instance)
    observed = weakref.ref(
        instance,
        lambda reference, retained_key=key: _release_mint(
            retained_key, reference
        ),
    )
    with _MINT_REGISTRY_LOCK:
        if key in _MINT_REGISTRY:
            _fail("jump-table policy mint identity collided")
        _MINT_REGISTRY[key] = (observed, policy_sha256, witness)
    return witness


def _mint_is_current(
    instance: object,
    policy_sha256: object,
    witness: object,
) -> bool:
    with _MINT_REGISTRY_LOCK:
        retained = _MINT_REGISTRY.get(id(instance))
        return bool(
            retained is not None
            and retained[0]() is instance
            and type(policy_sha256) is str
            and retained[1] == policy_sha256
            and retained[2] is witness
        )


def _digest(value: object, label: str) -> str:
    if type(value) is not str or _SHA256_RE.fullmatch(value) is None:
        _fail(f"{label} is not lowercase SHA-256")
    return value


def _uint64(value: object, label: str, *, positive: bool = False) -> int:
    if (
        type(value) is not int
        or value < (1 if positive else 0)
        or value > _UINT64_MAX
    ):
        _fail(f"{label} is not {'positive ' if positive else ''}uint64")
    return value


def _checked_end(start: int, size: int, label: str) -> int:
    _uint64(start, f"{label} start")
    _uint64(size, f"{label} size", positive=True)
    if size > _UINT64_MAX - start:
        _fail(f"{label} overflows uint64")
    return start + size


def _canonical_bytes(value: object) -> bytes:
    encoder = json.JSONEncoder(
        sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    raw = bytearray()
    for chunk in encoder.iterencode(value):
        encoded = chunk.encode("ascii")
        if len(encoded) > _MAX_MANIFEST_BYTES - len(raw):
            _fail("libgcc jump-table manifest exceeds hard byte capacity")
        raw.extend(encoded)
    return bytes(raw)


def _reject_duplicate_pairs(
    pairs: list[tuple[str, object]],
) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            _fail(f"jump-table policy artifact has duplicate JSON key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> NoReturn:
    _fail(f"jump-table policy artifact has non-finite JSON value {value}")


def _read_artifact_bytes(path: Path) -> bytes:
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if type(nofollow) is not int or nofollow == 0:
        _fail("jump-table policy artifact no-follow support is unavailable")
    descriptor = -1
    try:
        descriptor = os.open(
            path,
            os.O_RDONLY
            | getattr(os, "O_CLOEXEC", 0)
            | nofollow
            | getattr(os, "O_NONBLOCK", 0),
        )
        before = os.fstat(descriptor)
        if (
            not stat.S_ISREG(before.st_mode)
            or not 1 <= before.st_size <= _MAX_ARTIFACT_BYTES
        ):
            _fail("jump-table policy artifact is not one bounded regular file")
        chunks: list[bytes] = []
        remaining = before.st_size + 1
        while remaining:
            chunk = os.read(descriptor, min(16 * 1024, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        raw = b"".join(chunks)
        after = os.fstat(descriptor)
        identity = lambda row: (
            row.st_dev,
            row.st_ino,
            row.st_mode,
            row.st_size,
            row.st_mtime_ns,
            row.st_ctime_ns,
        )
        if (
            identity(before) != identity(after)
            or len(raw) != before.st_size
            or len(raw) > _MAX_ARTIFACT_BYTES
        ):
            _fail("jump-table policy artifact changed during descriptor read")
        return raw
    except LibgccJumpTableError:
        raise
    except OSError as exc:
        raise LibgccJumpTableError(
            "jump-table policy artifact is unavailable"
        ) from exc
    finally:
        if descriptor >= 0:
            os.close(descriptor)


@dataclass(frozen=True, order=True, slots=True)
class JumpTablePolicySite:
    """One independently prescribed libgcc site-local target set."""

    site_virtual_address: int
    terminator: str
    allowed_target_virtual_addresses: tuple[int, ...]

    def __post_init__(self) -> None:
        _uint64(self.site_virtual_address, "jump-table site", positive=True)
        if self.terminator != "jump_indirect":
            _fail("jump-table site terminator is unsupported")
        if (
            type(self.allowed_target_virtual_addresses) is not tuple
            or not self.allowed_target_virtual_addresses
            or len(self.allowed_target_virtual_addresses) > _MAX_TABLE_ENTRIES
            or any(type(item) is not int or not 0 < item <= _UINT64_MAX
                   for item in self.allowed_target_virtual_addresses)
            or self.allowed_target_virtual_addresses
            != tuple(sorted(set(self.allowed_target_virtual_addresses)))
        ):
            _fail("jump-table allowed targets are not canonical and bounded")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "allowed_target_virtual_addresses": list(
                self.allowed_target_virtual_addresses
            ),
            "site_virtual_address": self.site_virtual_address,
            "terminator": self.terminator,
        }


@dataclass(frozen=True, order=True, slots=True)
class _HeldJumpTableSpec:
    site_virtual_address: int
    dispatch_start_virtual_address: int
    dispatch_size: int
    dispatch_sha256: str
    table_base_virtual_address: int
    table_entry_count: int
    table_raw_sha256: str

    def __post_init__(self) -> None:
        if _checked_end(
            self.dispatch_start_virtual_address,
            self.dispatch_size,
            "held dispatch",
        ) != _checked_end(self.site_virtual_address, 3, "held terminator"):
            _fail("held dispatch does not end after its exact terminator")
        _digest(self.dispatch_sha256, "held dispatch digest")
        _checked_end(
            self.table_base_virtual_address,
            self.table_entry_count * 4,
            "held jump table",
        )
        _digest(self.table_raw_sha256, "held jump-table digest")


_HELD_TABLE_SPECS = (
    _HeldJumpTableSpec(
        0x50E3,
        0x50CD,
        0x19,
        "ab121edf42300cbb37c5b1a2858e3948c59a50d62a54b5e565ddb565b7963739",
        0x284C0,
        112,
        "4c04c808e4a702f9d7249dc4c2f33d3af4c83297b6a502a82a4bdc5e15fa39ad",
    ),
    _HeldJumpTableSpec(
        0x5393,
        0x5379,
        0x1D,
        "01f508b28e204e0f0adb257242fe559eb32a4405b333d18ee0ff2e945ce08273",
        0x28680,
        11,
        "7672be66311d07960b46ae3fae6ca3ff4f44ce808ee4ff639eb98f550cc1b160",
    ),
    _HeldJumpTableSpec(
        0x53F0,
        0x53D6,
        0x1D,
        "1ee5f16b27c74d99c86ee429b8de0a5d9128726e3a6d8ce5d4f54c23b771747f",
        0x286AC,
        19,
        "b743d19fd437ba8e0531ee27c0579b181fefb2d1701dd755ac98b1565a4a40b8",
    ),
)


@dataclass(frozen=True, slots=True)
class _GuardedDispatchSemantics:
    selector_register: int
    selector_adjustment: int
    maximum_index: int
    guard_target_virtual_address: int
    table_base_virtual_address: int

    @property
    def table_entry_count(self) -> int:
        return self.maximum_index + 1


def _derive_guarded_dispatch_semantics(
    raw: bytes,
    start_virtual_address: int,
) -> _GuardedDispatchSemantics:
    """Derive the narrow sub/cmp/JA/RIP-table/MOVSXD/add/jump idiom."""

    if type(raw) is not bytes or not raw:
        _fail("guarded dispatch bytes are malformed")
    _checked_end(start_virtual_address, len(raw), "guarded dispatch")
    cursor = 0
    if (
        len(raw) < 3
        or raw[cursor] != 0x83
        or raw[cursor + 1] not in {0xE8, 0xE9}
    ):
        _fail("guarded dispatch lacks exact selector subtraction")
    selector = raw[cursor + 1] & 7
    adjustment = raw[cursor + 2]
    cursor += 3
    if (
        len(raw) < cursor + 3
        or raw[cursor] != 0x83
        or raw[cursor + 1] != 0xF8 + selector
    ):
        _fail("guarded dispatch lacks matching selector comparison")
    maximum_index = raw[cursor + 2]
    cursor += 3
    if raw[cursor : cursor + 1] == b"\x77":
        if len(raw) < cursor + 2:
            _fail("guarded dispatch has truncated unsigned JA")
        guard_displacement = int.from_bytes(raw[cursor + 1 : cursor + 2], "little", signed=True)
        cursor += 2
    elif raw[cursor : cursor + 2] == b"\x0f\x87":
        if len(raw) < cursor + 6:
            _fail("guarded dispatch has truncated unsigned JA")
        guard_displacement = int.from_bytes(raw[cursor + 2 : cursor + 6], "little", signed=True)
        cursor += 6
    else:
        _fail("guarded dispatch lacks exact unsigned JA")
    guard_target = start_virtual_address + cursor + guard_displacement
    if not ROOT_START <= guard_target < ROOT_START + ROOT_SIZE:
        _fail("guarded dispatch JA target leaves the constructor root")

    if (
        len(raw) < cursor + 7
        or raw[cursor] not in {0x48, 0x4C}
        or raw[cursor + 1] != 0x8D
        or raw[cursor + 2] & 0xC7 != 0x05
    ):
        _fail("guarded dispatch lacks exact RIP-relative LEA")
    lea_rex = raw[cursor]
    lea_modrm = raw[cursor + 2]
    base_register = ((lea_modrm >> 3) & 7) + (8 if lea_rex & 4 else 0)
    displacement = int.from_bytes(raw[cursor + 3 : cursor + 7], "little", signed=True)
    cursor += 7
    table_base = start_virtual_address + cursor + displacement
    _uint64(table_base, "derived jump-table base", positive=True)

    if (
        len(raw) < cursor + 4
        or raw[cursor] not in {0x48, 0x49}
        or raw[cursor + 1] != 0x63
    ):
        _fail("guarded dispatch lacks exact MOVSXD table load")
    mov_rex = raw[cursor]
    mov_modrm = raw[cursor + 2]
    mov_sib = raw[cursor + 3]
    mov_destination = ((mov_modrm >> 3) & 7) + (8 if mov_rex & 4 else 0)
    mov_base = (mov_sib & 7) + (8 if mov_rex & 1 else 0)
    mov_index = ((mov_sib >> 3) & 7) + (8 if mov_rex & 2 else 0)
    mov_scale = 1 << (mov_sib >> 6)
    if (
        mov_modrm >> 6 != 0
        or mov_modrm & 7 != 4
        or mov_destination != 0
        or mov_base != base_register
        or mov_index != selector
        or mov_scale != 4
    ):
        _fail("guarded dispatch MOVSXD base, index, or scale differs")
    cursor += 4

    if len(raw) < cursor + 3 or raw[cursor + 1] != 0x01:
        _fail("guarded dispatch lacks exact table-base addition")
    add_rex = raw[cursor]
    add_modrm = raw[cursor + 2]
    add_source = ((add_modrm >> 3) & 7) + (8 if add_rex & 4 else 0)
    add_destination = (add_modrm & 7) + (8 if add_rex & 1 else 0)
    if (
        add_rex not in {0x48, 0x4C}
        or add_modrm >> 6 != 3
        or add_source != base_register
        or add_destination != 0
    ):
        _fail("guarded dispatch table-base addition registers differ")
    cursor += 3
    if raw[cursor:] != b"\x3e\xff\xe0":
        _fail("guarded dispatch lacks exact NOTRACK jump through RAX")
    if not 1 <= maximum_index + 1 <= _MAX_TABLE_ENTRIES:
        _fail("guarded dispatch table count is outside hard capacity")
    return _GuardedDispatchSemantics(
        selector,
        adjustment,
        maximum_index,
        guard_target,
        table_base,
    )


@dataclass(frozen=True, slots=True, weakref_slot=True, init=False)
class LibgccJumpTablePolicy:
    """Descriptor-loaded external authority for the three pinned sites."""

    policy_sha256: str
    sites: tuple[JumpTablePolicySite, ...]
    metadata: Mapping[str, object]
    _minted_policy_sha256: str = field(repr=False, compare=False)
    _mint_witness: object = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        policy_sha256: str,
        sites: tuple[JumpTablePolicySite, ...],
        metadata: dict[str, object],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LibgccJumpTablePolicy is artifact-loader minted")
        object.__setattr__(self, "policy_sha256", policy_sha256)
        object.__setattr__(self, "sites", sites)
        object.__setattr__(self, "metadata", MappingProxyType(dict(metadata)))
        object.__setattr__(self, "_minted_policy_sha256", policy_sha256)
        object.__setattr__(self, "_provenance", token)
        object.__setattr__(self, "_mint_witness", _retain_mint(self, policy_sha256))
        self.canonical_bytes()

    def canonical_payload(self) -> dict[str, object]:
        if (
            self._provenance is not _TOKEN
            or not _mint_is_current(
                self, self.policy_sha256, self._mint_witness
            )
            or self.policy_sha256 != self._minted_policy_sha256
            or type(self.sites) is not tuple
            or len(self.sites) != SITE_RULE_COUNT
            or any(type(item) is not JumpTablePolicySite for item in self.sites)
            or self.sites != tuple(sorted(self.sites))
            or len({item.site_virtual_address for item in self.sites})
            != len(self.sites)
            or type(self.metadata) is not type(MappingProxyType({}))
        ):
            _fail("jump-table policy provenance or sites are stale")
        if self.policy_sha256 == POLICY_SHA256:
            expected_name = POLICY_NAME
            expected_d8i1 = EXPECTED_D8I1_SHA256
            expected_closure = EXPECTED_OBJECT_CLOSURE_SHA256
        elif self.policy_sha256 == EAGER_POLICY_SHA256:
            expected_name = EAGER_POLICY_NAME
            expected_d8i1 = EXPECTED_EAGER_D8I1_SHA256
            expected_closure = EXPECTED_EAGER_OBJECT_CLOSURE_SHA256
        elif self.policy_sha256 == CONFINED_EAGER_POLICY_SHA256:
            expected_name = CONFINED_EAGER_POLICY_NAME
            expected_d8i1 = EXPECTED_CONFINED_EAGER_D8I1_SHA256
            expected_closure = EXPECTED_CONFINED_EAGER_OBJECT_CLOSURE_SHA256
        else:
            _fail("jump-table policy digest is not one exact profile")
        expected_metadata = {
            "backend": BACKEND,
            "complete_decoder_graph": False,
            "d8i1_manifest_sha256": expected_d8i1,
            "global_relocations_complete": False,
            "got_runtime_state_bound": False,
            "ifunc_results_bound": False,
            "image_sha256": EXPECTED_IMAGE_SHA256,
            "libgcc_object_index": LIBGCC_OBJECT_INDEX,
            "libgcc_object_path": LIBGCC_OBJECT_PATH,
            "libgcc_object_sha256": LIBGCC_OBJECT_SHA256,
            "libgcc_object_size": LIBGCC_OBJECT_SIZE,
            "name": expected_name,
            "non_authoritative": True,
            "object_closure_sha256": expected_closure,
            "per_site_arc_count": PER_SITE_ARC_COUNT,
            "rollout_authority": False,
            "root_size": ROOT_SIZE,
            "root_start_virtual_address": ROOT_START,
            "schema_version": SCHEMA_VERSION,
            "site_rule_count": SITE_RULE_COUNT,
            "unique_target_count": UNIQUE_TARGET_COUNT,
            "verifier_authority": False,
        }
        if dict(self.metadata) != expected_metadata:
            _fail("jump-table policy metadata differs from the pinned contract")
        root_end = _checked_end(ROOT_START, ROOT_SIZE, "libgcc constructor root")
        if (
            sum(len(item.allowed_target_virtual_addresses) for item in self.sites)
            != PER_SITE_ARC_COUNT
            or len(
                {
                    target
                    for item in self.sites
                    for target in item.allowed_target_virtual_addresses
                }
            )
            != UNIQUE_TARGET_COUNT
            or any(
                not ROOT_START <= item.site_virtual_address < root_end
                or any(
                    not ROOT_START <= target < root_end
                    for target in item.allowed_target_virtual_addresses
                )
                for item in self.sites
            )
        ):
            _fail("jump-table policy counts or constructor bounds differ")
        return {**self.metadata, "sites": [item.canonical_payload() for item in self.sites]}

    def canonical_bytes(self) -> bytes:
        payload = _canonical_bytes(self.canonical_payload())
        _digest(self.policy_sha256, "jump-table policy digest")
        if hashlib.sha256(_DOMAIN + payload).hexdigest() != self.policy_sha256:
            _fail("jump-table policy artifact digest differs")
        return payload

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LibgccJumpTablePolicy cannot be serialized as authority")


def _load_jump_table_policy_artifact(
    artifact: Path,
    expected_policy_sha256: str,
) -> LibgccJumpTablePolicy:
    """Load one exact committed independent site-policy profile."""

    try:
        document = json.loads(
            _read_artifact_bytes(artifact).decode("ascii", "strict"),
            object_pairs_hook=_reject_duplicate_pairs,
            parse_constant=_reject_json_constant,
        )
    except LibgccJumpTableError:
        raise
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise LibgccJumpTableError(
            "jump-table policy artifact is malformed"
        ) from exc
    if (
        type(document) is not dict
        or set(document) != {"policy", "policy_sha256"}
        or type(document.get("policy")) is not dict
    ):
        _fail("jump-table policy artifact shape differs")
    payload = document["policy"]
    raw_sites = payload.get("sites")
    if (
        type(raw_sites) is not list
        or len(raw_sites) != SITE_RULE_COUNT
        or any(
            type(row) is not dict
            or set(row)
            != {
                "allowed_target_virtual_addresses",
                "site_virtual_address",
                "terminator",
            }
            for row in raw_sites
        )
    ):
        _fail("jump-table policy site table is incomplete")
    try:
        sites = tuple(
            JumpTablePolicySite(
                site_virtual_address=row["site_virtual_address"],
                terminator=row["terminator"],
                allowed_target_virtual_addresses=tuple(
                    row["allowed_target_virtual_addresses"]
                ),
            )
            for row in raw_sites
        )
    except (KeyError, TypeError, LibgccJumpTableError) as exc:
        raise LibgccJumpTableError(
            "jump-table policy site table is malformed"
        ) from exc
    metadata = {key: value for key, value in payload.items() if key != "sites"}
    policy = LibgccJumpTablePolicy(
        _TOKEN,
        policy_sha256=_digest(document["policy_sha256"], "jump-table policy digest"),
        sites=sites,
        metadata=metadata,
    )
    if policy.policy_sha256 != expected_policy_sha256:
        _fail("jump-table policy artifact profile differs")
    return policy


def load_phase1d5_libgcc_jump_table_policy() -> LibgccJumpTablePolicy:
    """Load the historical two-entry-loader site-policy artifact."""

    return _load_jump_table_policy_artifact(_ARTIFACT, POLICY_SHA256)


def load_phase1d5_eager_libgcc_jump_table_policy() -> LibgccJumpTablePolicy:
    """Load the separate exact eager-loader site-policy artifact."""

    return _load_jump_table_policy_artifact(_EAGER_ARTIFACT, EAGER_POLICY_SHA256)


def load_phase1d5_confined_eager_libgcc_jump_table_policy(
) -> LibgccJumpTablePolicy:
    """Load the separate exact confined eager-loader site-policy artifact."""

    return _load_jump_table_policy_artifact(
        _CONFINED_EAGER_ARTIFACT, CONFINED_EAGER_POLICY_SHA256
    )


def _virtual_slice(raw: bytes, address: int, size: int, label: str) -> bytes:
    """Read one exact file-backed PT_LOAD virtual span from held ELF64 bytes."""

    end = _checked_end(address, size, label)
    if (
        type(raw) is not bytes
        or len(raw) < 64
        or raw[:7] != b"\x7fELF\x02\x01\x01"
    ):
        _fail("jump-table object is not held ELF64 little-endian bytes")
    phoff = struct.unpack_from("<Q", raw, 32)[0]
    ehsize, phentsize, phnum = struct.unpack_from("<HHH", raw, 52)
    if ehsize != 64 or phentsize != 56 or not 1 <= phnum <= 256:
        _fail("jump-table ELF program-header shape is unsupported")
    if phoff > len(raw) or phentsize * phnum > len(raw) - phoff:
        _fail("jump-table ELF program headers exceed held bytes")
    matches: list[int] = []
    for ordinal in range(phnum):
        kind, _flags, offset, virtual, _physical, filesz, memsz, _align = (
            struct.unpack_from("<IIQQQQQQ", raw, phoff + ordinal * phentsize)
        )
        if (
            offset > len(raw)
            or filesz > len(raw) - offset
            or filesz > memsz
            or virtual > _UINT64_MAX
            or filesz > _UINT64_MAX - virtual
        ):
            _fail("jump-table ELF program header exceeds held bytes")
        if (
            kind == _PT_LOAD
            and virtual <= address
            and end <= virtual + filesz
        ):
            file_offset = offset + address - virtual
            if file_offset > len(raw) or size > len(raw) - file_offset:
                _fail(f"{label} exceeds held bytes")
            matches.append(file_offset)
    if len(matches) != 1:
        _fail(f"{label} is not in one exact file-backed PT_LOAD")
    return raw[matches[0] : matches[0] + size]


def _in_executable(expected: object, address: int, size: int = 1) -> bool:
    end = _checked_end(address, size, "executable span")
    segments = getattr(expected, "executable_segments", None)
    return type(segments) is tuple and sum(
        segment.virtual_address <= address
        and end <= segment.virtual_address + segment.file_size
        for segment in segments
    ) == 1


@dataclass(frozen=True, order=True, slots=True)
class JumpTableBindingSiteEvidence:
    site: ObjectRelativeLocation
    allowed_target_count: int
    authority_pin_sha256: str
    dispatch_sha256: str
    table_entry_count: int
    table_raw_sha256: str

    def __post_init__(self) -> None:
        if type(self.site) is not ObjectRelativeLocation:
            _fail("jump-table evidence site has the wrong exact type")
        if (
            type(self.allowed_target_count) is not int
            or not 1 <= self.allowed_target_count <= _MAX_TABLE_ENTRIES
            or type(self.table_entry_count) is not int
            or not 1 <= self.table_entry_count <= _MAX_TABLE_ENTRIES
        ):
            _fail("jump-table evidence counts are malformed")
        _digest(self.authority_pin_sha256, "jump-table authority pin")
        _digest(self.dispatch_sha256, "jump-table dispatch digest")
        _digest(self.table_raw_sha256, "jump-table raw digest")

    def canonical_payload(self) -> dict[str, object]:
        return {
            "allowed_target_count": self.allowed_target_count,
            "authority_pin_sha256": self.authority_pin_sha256,
            "dispatch_sha256": self.dispatch_sha256,
            "site": self.site.canonical_payload(),
            "table_entry_count": self.table_entry_count,
            "table_raw_sha256": self.table_raw_sha256,
        }


def _derive_held_jump_table_rows(
    raw: bytes,
    expected: object,
    policy: LibgccJumpTablePolicy,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[JumpTableBindingSiteEvidence, ...],
    tuple[tuple[int, int], ...],
]:
    """Derive rules from exact guarded-dispatch and signed-table bytes."""

    protected_spans: list[tuple[int, int]] = []
    rules: list[IndirectSiteRule] = []
    evidence: list[JumpTableBindingSiteEvidence] = []
    if tuple(item.site_virtual_address for item in policy.sites) != tuple(
        item.site_virtual_address for item in _HELD_TABLE_SPECS
    ):
        _fail("independent sites differ from held dispatch specifications")
    for item, held_spec in zip(policy.sites, _HELD_TABLE_SPECS, strict=True):
        dispatch_end = (
            held_spec.dispatch_start_virtual_address + held_spec.dispatch_size
        )
        dispatch = _virtual_slice(
            raw,
            held_spec.dispatch_start_virtual_address,
            held_spec.dispatch_size,
            "libgcc jump-table dispatch",
        )
        semantics = _derive_guarded_dispatch_semantics(
            dispatch, held_spec.dispatch_start_virtual_address
        )
        if (
            semantics.table_base_virtual_address
            != held_spec.table_base_virtual_address
            or semantics.table_entry_count != held_spec.table_entry_count
        ):
            _fail(
                "derived guarded dispatch differs from its held table specification"
            )
        table_size = semantics.table_entry_count * 4
        table_end = semantics.table_base_virtual_address + table_size
        table = _virtual_slice(
            raw,
            semantics.table_base_virtual_address,
            table_size,
            "libgcc jump table",
        )
        offsets = struct.unpack(f"<{semantics.table_entry_count}i", table)
        targets = tuple(
            semantics.table_base_virtual_address + value for value in offsets
        )
        if (
            hashlib.sha256(dispatch).hexdigest() != held_spec.dispatch_sha256
            or hashlib.sha256(table).hexdigest() != held_spec.table_raw_sha256
            or tuple(sorted(set(targets)))
            != item.allowed_target_virtual_addresses
            or not _in_executable(
                expected,
                held_spec.dispatch_start_virtual_address,
                held_spec.dispatch_size,
            )
            or any(not _in_executable(expected, target) for target in targets)
        ):
            _fail("held libgcc dispatch or signed jump table differs from policy")
        protected_spans.extend(
            (
                (held_spec.dispatch_start_virtual_address, dispatch_end),
                (semantics.table_base_virtual_address, table_end),
            )
        )
        site = ObjectRelativeLocation(
            LIBGCC_OBJECT_INDEX, item.site_virtual_address
        )
        allowed = tuple(
            ObjectRelativeLocation(LIBGCC_OBJECT_INDEX, target)
            for target in item.allowed_target_virtual_addresses
        )
        pin = derive_indirect_site_authority_pin(
            authority_source_sha256=policy.policy_sha256,
            site=site,
            terminator=item.terminator,
            allowed_targets=allowed,
            authority_kind="independent_trusted",
        )
        rules.append(
            IndirectSiteRule(
                site=site,
                terminator=item.terminator,
                allowed_targets=allowed,
                authority_kind="independent_trusted",
                authority_source_sha256=policy.policy_sha256,
                authority_pin_sha256=pin,
            )
        )
        evidence.append(
            JumpTableBindingSiteEvidence(
                site=site,
                allowed_target_count=len(allowed),
                authority_pin_sha256=pin,
                dispatch_sha256=held_spec.dispatch_sha256,
                table_entry_count=semantics.table_entry_count,
                table_raw_sha256=held_spec.table_raw_sha256,
            )
        )
    canonical_spans = tuple(sorted(set(protected_spans)))
    if (
        len(canonical_spans) != SITE_RULE_COUNT * 2
        or any(
            current[0] < previous[1]
            for previous, current in zip(canonical_spans, canonical_spans[1:])
        )
    ):
        _fail("libgcc dispatch or table spans overlap or duplicate")
    return tuple(sorted(rules)), tuple(evidence), canonical_spans


def _binding_components(
    manifest: StartupRelocationManifest,
    policy: LibgccJumpTablePolicy,
) -> tuple[
    tuple[IndirectSiteRule, ...],
    tuple[JumpTableBindingSiteEvidence, ...],
]:
    if type(manifest) is not StartupRelocationManifest:
        raise TypeError("manifest must be one exact StartupRelocationManifest")
    if type(policy) is not LibgccJumpTablePolicy:
        raise TypeError("policy must be one exact LibgccJumpTablePolicy")
    manifest.canonical_bytes()
    policy.canonical_bytes()
    expected_d8i1 = policy.metadata["d8i1_manifest_sha256"]
    expected_closure = policy.metadata["object_closure_sha256"]
    if (
        manifest.digest() != expected_d8i1
        or manifest.object_closure_sha256 != expected_closure
        or manifest.global_relocations_complete is not False
        or manifest.ifunc_results_bound is not False
        or manifest.got_runtime_state_bound is not False
    ):
        _fail("D8I1 input differs from the pinned non-authoritative boundary")
    startup = manifest._startup
    closure = startup._object_manifest
    held = startup._held_elf_bytes
    if (
        startup.image_sha256 != EXPECTED_IMAGE_SHA256
        or len(closure.objects) <= LIBGCC_OBJECT_INDEX
        or len(held) != len(closure.objects)
    ):
        _fail("D8I1 held-object state differs from the pinned image")
    expected = closure.objects[LIBGCC_OBJECT_INDEX]
    raw = held[LIBGCC_OBJECT_INDEX]
    if (
        expected.canonical_path != LIBGCC_OBJECT_PATH
        or expected.sha256 != LIBGCC_OBJECT_SHA256
        or expected.size != LIBGCC_OBJECT_SIZE
        or len(raw) != LIBGCC_OBJECT_SIZE
        or hashlib.sha256(raw).hexdigest() != LIBGCC_OBJECT_SHA256
    ):
        _fail("held libgcc object differs from the independent policy")
    root = _virtual_slice(raw, ROOT_START, ROOT_SIZE, "libgcc constructor root")
    if (
        hashlib.sha256(root).hexdigest() != ROOT_RAW_SHA256
        or not _in_executable(expected, ROOT_START, ROOT_SIZE)
        or sum(
            item.target_object_index == LIBGCC_OBJECT_INDEX
            and item.target_virtual_address == ROOT_START
            for item in manifest.roots
        )
        != 1
    ):
        _fail("held libgcc constructor differs from the D8I1 root")

    rules, evidence, canonical_spans = _derive_held_jump_table_rows(
        raw, expected, policy
    )
    overlaps = held_relocation_overlaps(
        manifest, LIBGCC_OBJECT_INDEX, canonical_spans
    )
    if overlaps:
        _fail("a held relocation may write into a libgcc dispatch or jump table")
    return rules, evidence


@dataclass(frozen=True, slots=True, init=False)
class LibgccJumpTableBinding:
    """Minted D8I2 binding; still not graph, runtime, or verifier authority."""

    d8i1_manifest_sha256: str
    policy_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    site_evidence: tuple[JumpTableBindingSiteEvidence, ...]
    held_jump_tables_bound: bool
    exact_site_rules_bound: bool
    independent_site_authority_bound: bool
    table_relocations_absent: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    got_runtime_state_bound: bool
    loader_rsp_history_bound: bool
    complete_decoder_graph: bool
    live_collector_provenance_bound: bool
    runtime_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    schema_version: int
    backend: str
    _manifest: StartupRelocationManifest = field(repr=False, compare=False)
    _policy: LibgccJumpTablePolicy = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        manifest: StartupRelocationManifest,
        policy: LibgccJumpTablePolicy,
        rules: tuple[IndirectSiteRule, ...],
        evidence: tuple[JumpTableBindingSiteEvidence, ...],
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LibgccJumpTableBinding is binder minted")
        values = {
            "d8i1_manifest_sha256": manifest.digest(),
            "policy_sha256": policy.policy_sha256,
            "indirect_site_rules": rules,
            "site_evidence": evidence,
            "held_jump_tables_bound": True,
            "exact_site_rules_bound": True,
            "independent_site_authority_bound": True,
            "table_relocations_absent": True,
            "global_relocations_complete": False,
            "ifunc_results_bound": False,
            "got_runtime_state_bound": False,
            "loader_rsp_history_bound": False,
            "complete_decoder_graph": False,
            "live_collector_provenance_bound": False,
            "runtime_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": BINDING_BACKEND,
            "_manifest": manifest,
            "_policy": policy,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.canonical_bytes()

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self._manifest) is not StartupRelocationManifest
            or type(self._policy) is not LibgccJumpTablePolicy
            or self.schema_version != SCHEMA_VERSION
            or self.backend != BINDING_BACKEND
            or (
                self.held_jump_tables_bound,
                self.exact_site_rules_bound,
                self.independent_site_authority_bound,
                self.table_relocations_absent,
                self.global_relocations_complete,
                self.ifunc_results_bound,
                self.got_runtime_state_bound,
                self.loader_rsp_history_bound,
                self.complete_decoder_graph,
                self.live_collector_provenance_bound,
                self.runtime_history_bound,
                self.verifier_authority,
                self.rollout_authority,
                self.non_authoritative,
            )
            != (
                True,
                True,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
            )
        ):
            _fail("jump-table binding provenance or authority flags are stale")
        rules, evidence = _binding_components(self._manifest, self._policy)
        if (
            self.d8i1_manifest_sha256 != self._manifest.digest()
            or self.policy_sha256 != self._policy.policy_sha256
            or self.indirect_site_rules != rules
            or self.site_evidence != evidence
        ):
            _fail("jump-table binding differs from exact held-byte rebuild")
        return _canonical_bytes(
            {
                "backend": self.backend,
                "complete_decoder_graph": self.complete_decoder_graph,
                "d8i1_manifest_sha256": self.d8i1_manifest_sha256,
                "exact_site_rules_bound": self.exact_site_rules_bound,
                "global_relocations_complete": self.global_relocations_complete,
                "got_runtime_state_bound": self.got_runtime_state_bound,
                "held_jump_tables_bound": self.held_jump_tables_bound,
                "ifunc_results_bound": self.ifunc_results_bound,
                "independent_site_authority_bound": (
                    self.independent_site_authority_bound
                ),
                "indirect_site_rules": [
                    item.canonical_payload() for item in self.indirect_site_rules
                ],
                "live_collector_provenance_bound": (
                    self.live_collector_provenance_bound
                ),
                "loader_rsp_history_bound": self.loader_rsp_history_bound,
                "non_authoritative": self.non_authoritative,
                "policy_sha256": self.policy_sha256,
                "rollout_authority": self.rollout_authority,
                "runtime_history_bound": self.runtime_history_bound,
                "schema_version": self.schema_version,
                "site_evidence": [
                    item.canonical_payload() for item in self.site_evidence
                ],
                "table_relocations_absent": self.table_relocations_absent,
                "verifier_authority": self.verifier_authority,
            }
        )

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError("LibgccJumpTableBinding cannot be serialized as authority")


def bind_phase1d5_libgcc_jump_tables(
    manifest: StartupRelocationManifest,
    policy: LibgccJumpTablePolicy | None = None,
) -> LibgccJumpTableBinding:
    """Bind D8I1 to the committed libgcc table policy without executing code."""

    active_policy = (
        load_phase1d5_libgcc_jump_table_policy() if policy is None else policy
    )
    rules, evidence = _binding_components(manifest, active_policy)
    return LibgccJumpTableBinding(
        _TOKEN,
        manifest=manifest,
        policy=active_policy,
        rules=rules,
        evidence=evidence,
    )


def _constructor_decode_spans(
    rules: tuple[IndirectSiteRule, ...],
) -> tuple[ExactSpan, ...]:
    starts = tuple(sorted({
        ROOT_START,
        *(
            target.virtual_address
            for rule in rules
            for target in rule.allowed_targets
        ),
    }))
    if len(starts) != UNIQUE_TARGET_COUNT + 1 or starts[0] != ROOT_START:
        _fail("constructor decode entries differ from the per-site policy")
    root_end = ROOT_START + ROOT_SIZE
    spans = tuple(
        ExactSpan(start, end)
        for start, end in zip(starts, (*starts[1:], root_end), strict=True)
    )
    if len(spans) != UNIQUE_TARGET_COUNT + 1 or spans[-1].end_virtual_address != root_end:
        _fail("constructor decode spans do not exactly partition the root")
    return spans


def _constructor_decode_request(
    binding: LibgccJumpTableBinding,
) -> ImmutableObjectDecodeRequest:
    binding.canonical_bytes()
    spans = _constructor_decode_spans(binding.indirect_site_rules)
    return ImmutableObjectDecodeRequest(
        object_index=LIBGCC_OBJECT_INDEX,
        canonical_path=LIBGCC_OBJECT_PATH,
        elf_sha256=LIBGCC_OBJECT_SHA256,
        elf_type="ET_DYN",
        spans=spans,
    )


def prepare_phase1d5_libgcc_constructor_decode(
    manifest: StartupRelocationManifest,
    policy: LibgccJumpTablePolicy | None = None,
) -> tuple[bytes, ImmutableObjectDecodeRequest]:
    """Return exact held bytes and the 34-entry constructor decode request."""

    active_policy = (
        load_phase1d5_libgcc_jump_table_policy() if policy is None else policy
    )
    binding = bind_phase1d5_libgcc_jump_tables(manifest, active_policy)
    request = _constructor_decode_request(binding)
    raw = manifest._startup._held_elf_bytes[LIBGCC_OBJECT_INDEX]
    if (
        type(raw) is not bytes
        or len(raw) != LIBGCC_OBJECT_SIZE
        or hashlib.sha256(raw).hexdigest() != LIBGCC_OBJECT_SHA256
    ):
        _fail("constructor decode bytes differ from the held D8I1 object")
    return raw, request


def _constructor_components(
    manifest: StartupRelocationManifest,
    policy: LibgccJumpTablePolicy,
    decoded: ImmutableObjectDecodeResult,
) -> tuple[
    LibgccJumpTableBinding,
    ImmutableObjectDecodeRequest,
    int,
]:
    jump_binding = bind_phase1d5_libgcc_jump_tables(manifest, policy)
    request = _constructor_decode_request(jump_binding)
    if type(decoded) is not ImmutableObjectDecodeResult:
        raise TypeError("decoded must be one exact ImmutableObjectDecodeResult")
    decoded.canonical_bytes()
    if (
        decoded.request != request
        or decoded.manifest_sha256
        != EXPECTED_CONSTRUCTOR_DECODE_MANIFEST_SHA256
        or decoded.digest() != EXPECTED_CONSTRUCTOR_DECODE_RESULT_SHA256
        or decoded.immutable_tool_provenance_bound is not True
        or decoded.selected_spans_complete is not True
        or decoded.whole_object_complete is not False
        or decoded.non_authoritative is not True
        or decoded.manifest.image_sha256 != EXPECTED_IMAGE_SHA256
        or decoded.manifest.elf_sha256 != LIBGCC_OBJECT_SHA256
        or decoded.manifest.elf_type != "ET_DYN"
        or tuple(item.span for item in decoded.manifest.decoded_spans)
        != request.spans
    ):
        _fail("constructor decode result differs from the exact held request")
    instructions = tuple(
        instruction
        for span in decoded.manifest.decoded_spans
        for instruction in span.instructions
    )
    addresses = tuple(item.address for item in instructions)
    entries = tuple(item.span.start_virtual_address for item in decoded.manifest.decoded_spans)
    indirect = tuple(
        (item.address, item.terminator)
        for item in instructions
        if item.terminator in {"call_indirect", "jump_indirect"}
    )
    policy_sites = tuple(
        (item.site.virtual_address, item.terminator)
        for item in jump_binding.indirect_site_rules
    )
    target_entries = {
        target.virtual_address
        for rule in jump_binding.indirect_site_rules
        for target in rule.allowed_targets
    }
    decoded_raw = b"".join(item.raw_bytes for item in instructions)
    held_root = _virtual_slice(
        manifest._startup._held_elf_bytes[LIBGCC_OBJECT_INDEX],
        ROOT_START,
        ROOT_SIZE,
        "libgcc constructor root",
    )
    if (
        len(instructions) != 926
        or decoded_raw != held_root
        or len(addresses) != len(set(addresses))
        or addresses != tuple(sorted(addresses))
        or indirect != policy_sites
        or not target_entries <= set(entries)
        or not target_entries <= set(addresses)
        or len(target_entries) != UNIQUE_TARGET_COUNT
        or sum(item.mnemonic == "cpuid" for item in instructions) != 13
        or sum(item.mnemonic == "xgetbv" for item in instructions) != 1
        or sum(
            item.raw_bytes == b"\x3e\xff\xe0"
            and item.terminator == "jump_indirect"
            for item in instructions
        )
        != SITE_RULE_COUNT
    ):
        _fail("constructor decode lacks exact instructions, sites, or target entries")
    return jump_binding, request, len(instructions)


@dataclass(frozen=True, slots=True, init=False)
class LibgccConstructorDecodeBinding:
    """Selected-constructor decode binding; never a complete object or graph."""

    jump_table_binding_sha256: str
    d8i1_manifest_sha256: str
    policy_sha256: str
    decode_request_sha256: str
    decode_result_sha256: str
    decode_manifest_sha256: str
    indirect_site_rules: tuple[IndirectSiteRule, ...]
    selected_span_count: int
    decoded_instruction_count: int
    target_entry_count: int
    held_jump_tables_bound: bool
    exact_site_rules_bound: bool
    independent_site_authority_bound: bool
    table_relocations_absent: bool
    immutable_tool_provenance_bound: bool
    selected_constructor_decode_complete: bool
    target_instruction_entries_bound: bool
    whole_object_complete: bool
    global_relocations_complete: bool
    ifunc_results_bound: bool
    got_runtime_state_bound: bool
    loader_rsp_history_bound: bool
    complete_decoder_graph: bool
    live_collector_provenance_bound: bool
    runtime_history_bound: bool
    verifier_authority: bool
    rollout_authority: bool
    non_authoritative: bool
    schema_version: int
    backend: str
    _manifest: StartupRelocationManifest = field(repr=False, compare=False)
    _policy: LibgccJumpTablePolicy = field(repr=False, compare=False)
    _decoded: ImmutableObjectDecodeResult = field(repr=False, compare=False)
    _provenance: object = field(repr=False, compare=False)

    def __init__(
        self,
        token: object,
        *,
        manifest: StartupRelocationManifest,
        policy: LibgccJumpTablePolicy,
        decoded: ImmutableObjectDecodeResult,
    ) -> None:
        if token is not _TOKEN:
            raise TypeError("LibgccConstructorDecodeBinding is binder minted")
        jump_binding, request, instruction_count = _constructor_components(
            manifest, policy, decoded
        )
        values = {
            "jump_table_binding_sha256": jump_binding.digest(),
            "d8i1_manifest_sha256": jump_binding.d8i1_manifest_sha256,
            "policy_sha256": jump_binding.policy_sha256,
            "decode_request_sha256": request.digest(),
            "decode_result_sha256": decoded.digest(),
            "decode_manifest_sha256": decoded.manifest_sha256,
            "indirect_site_rules": jump_binding.indirect_site_rules,
            "selected_span_count": len(request.spans),
            "decoded_instruction_count": instruction_count,
            "target_entry_count": UNIQUE_TARGET_COUNT,
            "held_jump_tables_bound": True,
            "exact_site_rules_bound": True,
            "independent_site_authority_bound": True,
            "table_relocations_absent": True,
            "immutable_tool_provenance_bound": True,
            "selected_constructor_decode_complete": True,
            "target_instruction_entries_bound": True,
            "whole_object_complete": False,
            "global_relocations_complete": False,
            "ifunc_results_bound": False,
            "got_runtime_state_bound": False,
            "loader_rsp_history_bound": False,
            "complete_decoder_graph": False,
            "live_collector_provenance_bound": False,
            "runtime_history_bound": False,
            "verifier_authority": False,
            "rollout_authority": False,
            "non_authoritative": True,
            "schema_version": SCHEMA_VERSION,
            "backend": CONSTRUCTOR_BACKEND,
            "_manifest": manifest,
            "_policy": policy,
            "_decoded": decoded,
            "_provenance": token,
        }
        for name, value in values.items():
            object.__setattr__(self, name, value)
        self.canonical_bytes()

    def canonical_bytes(self) -> bytes:
        if (
            self._provenance is not _TOKEN
            or type(self._manifest) is not StartupRelocationManifest
            or type(self._policy) is not LibgccJumpTablePolicy
            or type(self._decoded) is not ImmutableObjectDecodeResult
            or self.schema_version != SCHEMA_VERSION
            or self.backend != CONSTRUCTOR_BACKEND
            or (
                self.held_jump_tables_bound,
                self.exact_site_rules_bound,
                self.independent_site_authority_bound,
                self.table_relocations_absent,
                self.immutable_tool_provenance_bound,
                self.selected_constructor_decode_complete,
                self.target_instruction_entries_bound,
                self.whole_object_complete,
                self.global_relocations_complete,
                self.ifunc_results_bound,
                self.got_runtime_state_bound,
                self.loader_rsp_history_bound,
                self.complete_decoder_graph,
                self.live_collector_provenance_bound,
                self.runtime_history_bound,
                self.verifier_authority,
                self.rollout_authority,
                self.non_authoritative,
            )
            != (
                True,
                True,
                True,
                True,
                True,
                True,
                True,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
            )
        ):
            _fail("constructor decode provenance or authority flags are stale")
        jump_binding, request, instruction_count = _constructor_components(
            self._manifest, self._policy, self._decoded
        )
        if (
            self.jump_table_binding_sha256 != jump_binding.digest()
            or self.d8i1_manifest_sha256 != jump_binding.d8i1_manifest_sha256
            or self.policy_sha256 != jump_binding.policy_sha256
            or self.decode_request_sha256 != request.digest()
            or self.decode_result_sha256 != self._decoded.digest()
            or self.decode_manifest_sha256 != self._decoded.manifest_sha256
            or self.indirect_site_rules != jump_binding.indirect_site_rules
            or self.selected_span_count != len(request.spans)
            or self.decoded_instruction_count != instruction_count
            or self.target_entry_count != UNIQUE_TARGET_COUNT
        ):
            _fail("constructor decode binding differs from its exact rebuild")
        return _canonical_bytes({
            "backend": self.backend,
            "complete_decoder_graph": self.complete_decoder_graph,
            "decode_manifest_sha256": self.decode_manifest_sha256,
            "decode_request_sha256": self.decode_request_sha256,
            "decode_result_sha256": self.decode_result_sha256,
            "decoded_instruction_count": self.decoded_instruction_count,
            "d8i1_manifest_sha256": self.d8i1_manifest_sha256,
            "global_relocations_complete": self.global_relocations_complete,
            "got_runtime_state_bound": self.got_runtime_state_bound,
            "held_jump_tables_bound": self.held_jump_tables_bound,
            "exact_site_rules_bound": self.exact_site_rules_bound,
            "ifunc_results_bound": self.ifunc_results_bound,
            "immutable_tool_provenance_bound": self.immutable_tool_provenance_bound,
            "independent_site_authority_bound": self.independent_site_authority_bound,
            "indirect_site_rules": [
                item.canonical_payload() for item in self.indirect_site_rules
            ],
            "jump_table_binding_sha256": self.jump_table_binding_sha256,
            "live_collector_provenance_bound": self.live_collector_provenance_bound,
            "loader_rsp_history_bound": self.loader_rsp_history_bound,
            "non_authoritative": self.non_authoritative,
            "policy_sha256": self.policy_sha256,
            "rollout_authority": self.rollout_authority,
            "runtime_history_bound": self.runtime_history_bound,
            "schema_version": self.schema_version,
            "selected_constructor_decode_complete": self.selected_constructor_decode_complete,
            "selected_span_count": self.selected_span_count,
            "target_entry_count": self.target_entry_count,
            "target_instruction_entries_bound": self.target_instruction_entries_bound,
            "table_relocations_absent": self.table_relocations_absent,
            "verifier_authority": self.verifier_authority,
            "whole_object_complete": self.whole_object_complete,
        })

    def digest(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def __reduce_ex__(self, _protocol: int) -> NoReturn:
        raise TypeError(
            "LibgccConstructorDecodeBinding cannot be serialized as authority"
        )


def bind_phase1d5_libgcc_constructor_decode(
    manifest: StartupRelocationManifest,
    decoded: ImmutableObjectDecodeResult,
    policy: LibgccJumpTablePolicy | None = None,
) -> LibgccConstructorDecodeBinding:
    """Bind one immutable 34-span constructor decode to D8I1 and site policy."""

    active_policy = (
        load_phase1d5_libgcc_jump_table_policy() if policy is None else policy
    )
    return LibgccConstructorDecodeBinding(
        _TOKEN,
        manifest=manifest,
        policy=active_policy,
        decoded=decoded,
    )
