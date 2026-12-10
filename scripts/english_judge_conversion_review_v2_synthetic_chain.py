"""Synthetic-only V2 cryptographic/structural chain replay.

Context is modeled input, NOT authenticated enrollment/history/runtime. No
production signing, I/O, enrollment, publication, or authority path exists.
"""

from __future__ import annotations

from datetime import datetime
import hashlib
import re
from typing import Any, NoReturn

from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from english_judge_conversion_review_v2_policy import validate_policy_contract_bytes
from validate_english_judge_conversion_review import (
    ConversionReviewValidationError,
    canonical_json_bytes,
    parse_canonical_json,
)


MAX_DOCUMENT_BYTES = 1024 * 1024
MAX_CHAIN_ENTRIES = 1024
_COMMON = {
    "schema_version", "kind", "profile", "mode", "policy_sha256",
    "protected_input_flags", "authority_flags",
}
_BINDINGS = {
    "manifest_sha256", "pair_sha256", "validator_source_sha256",
    "runtime_enrollment_sha256", "runtime_designation_sha256", "root_set_sha256",
    "semantic_deployment_sha256", "thought_deployment_sha256",
    "semantic_conversion_runtime_sha256", "thought_conversion_runtime_sha256",
}
_ENTRY_KEYS = {
    "generation", "previous_entry_sha256", "nonce", "request_sha256",
    "result_file_sha256", "acceptance_sha256", "published_at", "entry_sha256",
}


def _fail(message: str) -> NoReturn:
    raise ConversionReviewValidationError(message)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _raw(value: Any) -> bytes:
    return canonical_json_bytes(value)


def _parse(data: bytes, label: str) -> dict[str, Any]:
    if type(data) is not bytes or not 0 < len(data) <= MAX_DOCUMENT_BYTES:
        _fail(label + " must be bounded exact bytes")
    try:
        value = parse_canonical_json(data, label=label, pretty=False)
    except (ValueError, TypeError, RecursionError, OverflowError):
        _fail(label + " must be canonical compact JSON")
    if type(value) is not dict:
        _fail(label + " must be an object")
    return value


def _keys(value: Any, keys: set[str], label: str) -> None:
    if type(value) is not dict or set(value) != keys:
        _fail(label + " schema keys differ")


def _hex(value: Any, length: int = 64) -> str:
    if type(value) is not str or re.fullmatch("[0-9a-f]{" + str(length) + "}", value) is None:
        _fail("noncanonical hexadecimal field")
    return value


def _head(value: Any) -> None:
    if value is not None:
        _hex(value)


def _time(value: Any) -> datetime:
    if type(value) is not str or re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", value
    ) is None:
        _fail("timestamp must be whole-second UTC Z")
    try:
        return datetime.fromisoformat(value[:-1] + "+00:00")
    except ValueError:
        return _fail("timestamp is not a calendar time")


def _base(policy: dict[str, Any], kind: str, policy_sha: str) -> dict[str, Any]:
    return {
        "schema_version": 2, "kind": "synthetic_" + kind + "_v2",
        "profile": policy["profile"], "mode": "synthetic", "policy_sha256": policy_sha,
        "protected_input_flags": {key: False for key in policy["protected_false_fields"]},
        "authority_flags": {key: False for key in policy["downstream_false_fields"]},
    }


def _common(
    value: Any, kind: str, extra: set[str], policy: dict[str, Any], policy_sha: str
) -> None:
    _keys(value, _COMMON | extra, kind)
    expected = _base(policy, kind, policy_sha)
    for key, wanted in expected.items():
        actual = value[key]
        if type(actual) is not type(wanted):
            _fail(kind + " header type differs")
        if type(wanted) is dict:
            _keys(actual, set(wanted), kind + " flags")
            if any(member is not False for member in actual.values()):
                _fail(kind + " flags must be literal false")
        elif actual != wanted:
            _fail(kind + " identity differs")


def _policy(data: bytes) -> tuple[dict[str, Any], str]:
    receipt = validate_policy_contract_bytes(data)
    return parse_canonical_json(data, label="pinned policy", pretty=True), receipt["policy_file_sha256"]


def _catalog(catalog: Any, policy: dict[str, Any], policy_sha: str, now: datetime) -> None:
    _common(catalog, "catalog", {"generation", "head_entry_sha256", "entries"}, policy, policy_sha)
    entries = catalog["entries"]
    if type(entries) is not list or len(entries) > MAX_CHAIN_ENTRIES:
        _fail("catalog entries are not bounded")
    if type(catalog["generation"]) is not int or catalog["generation"] != len(entries):
        _fail("catalog generation differs")
    previous = None
    last_time = None
    nonces: set[str] = set()
    requests: set[str] = set()
    for index, entry in enumerate(entries, 1):
        _keys(entry, _ENTRY_KEYS, "catalog entry")
        if type(entry["generation"]) is not int or entry["generation"] != index:
            _fail("catalog entry generation differs")
        if entry["previous_entry_sha256"] != previous:
            _fail("catalog predecessor differs")
        for field in ("nonce", "request_sha256", "result_file_sha256", "acceptance_sha256", "entry_sha256"):
            _hex(entry[field])
        if entry["nonce"] in nonces or entry["request_sha256"] in requests:
            _fail("duplicate catalog request or nonce")
        nonces.add(entry["nonce"])
        requests.add(entry["request_sha256"])
        published = _time(entry["published_at"])
        if published > now or (last_time is not None and published < last_time):
            _fail("catalog chronology differs")
        last_time = published
        computed = _sha(_raw({key: val for key, val in entry.items() if key != "entry_sha256"}))
        if entry["entry_sha256"] != computed:
            _fail("catalog self-digest differs")
        previous = computed
    _head(catalog["head_entry_sha256"])
    if catalog["head_entry_sha256"] != previous:
        _fail("catalog head differs")


def _context(
    data: bytes, policy: dict[str, Any], policy_sha: str
) -> tuple[dict[str, Any], dict[str, str]]:
    context = _parse(data, "context")
    _common(context, "context", {
        "roots", "request_publication_sha256", "validation_snapshot_sha256",
        "validation_time", "now", "current_runtime_designation_sha256",
        "catalog", "revocations", "validation_catalog_head", "published_requests",
        "current_published_requests",
    }, policy, policy_sha)
    _keys(context["roots"], {"owner", "reviewer"}, "root set")
    key_ids = {}
    identities = set()
    for role, root in context["roots"].items():
        _keys(root, {"role", "public_key_hex", "identity_sha256", "valid_from", "valid_until"}, "root")
        if root["role"] != role:
            _fail("root role differs")
        public = bytes.fromhex(_hex(root["public_key_hex"]))
        if public == bytes(32):
            _fail("zero public key")
        identity = _hex(root["identity_sha256"])
        if identity in identities:
            _fail("owner and reviewer identities must differ")
        identities.add(identity)
        key_ids[role] = _sha(public)
        if _time(root["valid_from"]) > _time(root["valid_until"]):
            _fail("root validity interval is reversed")
    if key_ids["owner"] == key_ids["reviewer"]:
        _fail("owner and reviewer keys must differ")
    for field in ("request_publication_sha256", "validation_snapshot_sha256", "current_runtime_designation_sha256"):
        _hex(context[field])
    _head(context["validation_catalog_head"])
    published = context["published_requests"]
    if type(published) is not list or not 1 <= len(published) <= MAX_CHAIN_ENTRIES:
        _fail("published request index is not bounded")
    nonces: set[str] = set()
    request_hashes: set[str] = set()
    for item in published:
        _keys(item, {"nonce", "request_sha256"}, "published request")
        nonce, request_hash = _hex(item["nonce"]), _hex(item["request_sha256"])
        if nonce in nonces or request_hash in request_hashes:
            _fail("published request nonce or digest reused")
        nonces.add(nonce)
        request_hashes.add(request_hash)
    if context["request_publication_sha256"] != _sha(_raw(published)):
        _fail("published request index digest differs")
    current = context["current_published_requests"]
    if type(current) is not list or not len(published) <= len(current) <= MAX_CHAIN_ENTRIES:
        _fail("current request history is not a bounded extension")
    if current[:len(published)] != published:
        _fail("current request history rewrites publication snapshot")
    current_nonces: set[str] = set()
    current_hashes: set[str] = set()
    for item in current:
        _keys(item, {"nonce", "request_sha256"}, "current published request")
        nonce, request_hash = _hex(item["nonce"]), _hex(item["request_sha256"])
        if nonce in current_nonces or request_hash in current_hashes:
            _fail("current request history reuses nonce or digest")
        current_nonces.add(nonce)
        current_hashes.add(request_hash)
    now = _time(context["now"])
    if _time(context["validation_time"]) > now:
        _fail("validation time is in the future")
    _catalog(context["catalog"], policy, policy_sha, now)
    published_pairs = {(item["nonce"], item["request_sha256"]) for item in current}
    for entry in context["catalog"]["entries"]:
        if (entry["nonce"], entry["request_sha256"]) not in published_pairs:
            _fail("catalog request absent from current publication history")
    revocations = context["revocations"]
    if type(revocations) is not list or len(revocations) > MAX_CHAIN_ENTRIES:
        _fail("revocations are not bounded")
    seen = set()
    for item in revocations:
        _keys(item, {"target_kind", "target_sha256"}, "revocation")
        kind = item["target_kind"]
        if type(kind) is not str or kind not in {
            "key", "attestation", "result", "pair", "deployment",
            "conversion_runtime", "runtime_enrollment", "runtime_designation",
        }:
            _fail("revocation target kind differs")
        target = (kind, _hex(item["target_sha256"]))
        if target in seen:
            _fail("duplicate revocation")
        seen.add(target)
    return context, key_ids


def _envelope(
    data: bytes, role: str, operation: str, context: dict[str, Any],
    key_ids: dict[str, str], policy: dict[str, Any], policy_sha: str,
) -> dict[str, Any]:
    envelope = _parse(data, operation + " envelope")
    _common(envelope, "envelope", {"algorithm", "key_id", "payload", "signature_hex"}, policy, policy_sha)
    if envelope["algorithm"] != "Ed25519" or envelope["key_id"] != key_ids[role]:
        _fail("signature algorithm or signer differs")
    signature = bytes.fromhex(_hex(envelope["signature_hex"], 128))
    unsigned = {key: value for key, value in envelope.items() if key != "signature_hex"}
    preimage = (
        policy["reserved_signature_domains"][operation].encode("ascii")
        + b"\0synthetic_chain_v1\0" + _raw(unsigned)
    )
    public = bytes.fromhex(context["roots"][role]["public_key_hex"])
    try:
        Ed25519PublicKey.from_public_bytes(public).verify(signature, preimage)
    except (InvalidSignature, ValueError, UnsupportedAlgorithm):
        _fail("synthetic signature verification failed")
    return envelope["payload"]


def _within_root(context: dict[str, Any], role: str, timestamp: datetime) -> None:
    root = context["roots"][role]
    if not _time(root["valid_from"]) <= timestamp <= _time(root["valid_until"]):
        _fail("signature outside root validity")


def _pair(
    policy_bytes: bytes, context_bytes: bytes, request_bytes: bytes,
    findings_bytes: tuple[bytes, bytes], attestation_bytes: bytes,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, str], dict[str, Any], bytes]:
    policy, policy_sha = _policy(policy_bytes)
    context, keys = _context(context_bytes, policy, policy_sha)
    request = _envelope(request_bytes, "owner", "request", context, keys, policy, policy_sha)
    _common(request, "request", {
        "bindings", "roles", "owner_key_id", "reviewer_key_id", "nonce", "issued_at", "expires_at",
        "prior_catalog_head",
    }, policy, policy_sha)
    if request["roles"] != policy["roles"] or type(request["roles"]) is not list:
        _fail("request role order differs")
    if request["owner_key_id"] != keys["owner"] or request["reviewer_key_id"] != keys["reviewer"]:
        _fail("request signer identities differ")
    _hex(request["nonce"])
    _head(request["prior_catalog_head"])
    if request["prior_catalog_head"] != context["validation_catalog_head"]:
        _fail("catalog head changed since the signed request")
    if {"nonce": request["nonce"], "request_sha256": _sha(request_bytes)} not in context["published_requests"]:
        _fail("exact request is absent from the published request index")
    bindings = request["bindings"]
    _keys(bindings, _BINDINGS, "request bindings")
    for value in bindings.values():
        _hex(value)
    if bindings["root_set_sha256"] != _sha(_raw(context["roots"])):
        _fail("request root set differs")
    for suffix in ("deployment_sha256", "conversion_runtime_sha256"):
        if bindings["semantic_" + suffix] == bindings["thought_" + suffix]:
            _fail("cross-role artifact identities must differ")
    issued, expires = _time(request["issued_at"]), _time(request["expires_at"])
    if not 0 <= (expires - issued).total_seconds() <= policy["publication_requirements"]["signing_window_max_seconds"]:
        _fail("request signing window differs")
    _within_root(context, "owner", issued)
    if type(findings_bytes) is not tuple or len(findings_bytes) != 2:
        _fail("findings must be an exact ordered pair of bytes")
    hashes = []
    for role, raw in zip(policy["roles"], findings_bytes):
        finding = _parse(raw, "findings")
        _common(finding, "findings", {"role", "blocker_count", "checks"}, policy, policy_sha)
        if finding["role"] != role:
            _fail("findings role order differs")
        if type(finding["blocker_count"]) is not int or finding["blocker_count"] != 0:
            _fail("findings blocker count must be integer zero")
        _keys(finding["checks"], set(policy["review_checks"]), "findings checks")
        if any(value is not True for value in finding["checks"].values()):
            _fail("findings checks must all be literal true")
        hashes.append(_sha(raw))
    attestation = _envelope(attestation_bytes, "reviewer", "reviewer_attestation", context, keys, policy, policy_sha)
    _common(attestation, "attestation", {
        "request_sha256", "request_publication_sha256", "nonce", "bindings", "roles",
        "findings_sha256", "signed_at",
    }, policy, policy_sha)
    expected = {
        "request_sha256": _sha(request_bytes), "request_publication_sha256": context["request_publication_sha256"],
        "nonce": request["nonce"], "bindings": bindings, "roles": policy["roles"], "findings_sha256": hashes,
    }
    for field, value in expected.items():
        if _raw(attestation[field]) != _raw(value):
            _fail("attestation join differs")
    reviewed = _time(attestation["signed_at"])
    validated = _time(context["validation_time"])
    if not issued <= reviewed <= validated <= expires:
        _fail("request/review/validation chronology differs")
    _within_root(context, "reviewer", reviewed)
    result = {
        **_base(policy, "result", policy_sha), **expected,
        "attestation_sha256": _sha(attestation_bytes),
        "validation_snapshot_sha256": context["validation_snapshot_sha256"],
        "validated_at": context["validation_time"],
        "prior_catalog_head": request["prior_catalog_head"],
    }
    return policy, context, keys, request, _raw(result)


def build_synthetic_result(
    *, policy_bytes: bytes, context_bytes: bytes, request_bytes: bytes,
    findings_bytes: tuple[bytes, bytes], attestation_bytes: bytes,
) -> bytes:
    """Replay synthetic signatures/joins into deterministic non-authority bytes."""
    return _pair(policy_bytes, context_bytes, request_bytes, findings_bytes, attestation_bytes)[4]


def replay_synthetic_acceptance(
    *, policy_bytes: bytes, context_bytes: bytes, request_bytes: bytes,
    findings_bytes: tuple[bytes, bytes], attestation_bytes: bytes,
    result_bytes: bytes, acceptance_bytes: bytes,
) -> dict[str, Any]:
    """Model one append or exact retry; never authenticate context or publish.

    A passing transition proves only the supplied synthetic cryptographic and
    structural relations. It is not fresh-history, custody, runtime, semantic
    evidence, production enrollment, or conversion-review authority.
    """
    policy, context, keys, request, expected_result = _pair(
        policy_bytes, context_bytes, request_bytes, findings_bytes, attestation_bytes
    )
    _parse(result_bytes, "result")
    if result_bytes != expected_result:
        _fail("result differs from deterministic replay")
    acceptance = _envelope(acceptance_bytes, "owner", "owner_acceptance", context, keys, policy, _sha(policy_bytes))
    _common(acceptance, "acceptance", {
        "request_sha256", "result_file_sha256", "nonce", "bindings", "prior_catalog_head", "signed_at",
    }, policy, _sha(policy_bytes))
    expected = {
        "request_sha256": _sha(request_bytes), "result_file_sha256": _sha(result_bytes),
        "nonce": request["nonce"], "bindings": request["bindings"],
        "prior_catalog_head": request["prior_catalog_head"],
    }
    for field, value in expected.items():
        if _raw(acceptance[field]) != _raw(value):
            _fail("acceptance join differs")
    signed = _time(acceptance["signed_at"])
    if not _time(context["validation_time"]) <= signed <= _time(request["expires_at"]):
        _fail("acceptance signing chronology differs")
    if signed > _time(context["now"]):
        _fail("acceptance signature is in the future")
    _within_root(context, "owner", signed)
    _head(acceptance["prior_catalog_head"])
    bindings = request["bindings"]
    targets = {
        ("key", keys["owner"]), ("key", keys["reviewer"]),
        ("attestation", _sha(attestation_bytes)), ("result", _sha(result_bytes)),
        ("pair", bindings["pair_sha256"]),
        ("runtime_enrollment", bindings["runtime_enrollment_sha256"]),
        ("runtime_designation", bindings["runtime_designation_sha256"]),
    }
    for prefix in ("semantic_", "thought_"):
        targets.add(("deployment", bindings[prefix + "deployment_sha256"]))
        targets.add(("conversion_runtime", bindings[prefix + "conversion_runtime_sha256"]))
    if any((item["target_kind"], item["target_sha256"]) in targets for item in context["revocations"]):
        _fail("matching retroactive revocation")
    catalog = context["catalog"]
    request_sha = _sha(request_bytes)
    matching = [entry for entry in catalog["entries"] if entry["request_sha256"] == request_sha or entry["nonce"] == request["nonce"]]
    if matching:
        entry = matching[0]
        for field, value in {
            "nonce": request["nonce"], "request_sha256": request_sha,
            "result_file_sha256": _sha(result_bytes), "acceptance_sha256": _sha(acceptance_bytes),
            "previous_entry_sha256": acceptance["prior_catalog_head"],
        }.items():
            if entry[field] != value:
                _fail("existing mapping is not identical")
        if _time(entry["published_at"]) < signed:
            _fail("catalog publication precedes owner signature")
        transition = "identical_retry"
    else:
        if acceptance["prior_catalog_head"] != catalog["head_entry_sha256"]:
            _fail("signed prior catalog head is stale")
        if bindings["runtime_designation_sha256"] != context["current_runtime_designation_sha256"]:
            _fail("runtime designation changed before first publication")
        if len(catalog["entries"]) >= MAX_CHAIN_ENTRIES:
            _fail("synthetic catalog capacity reached")
        entry = {
            "generation": catalog["generation"] + 1,
            "previous_entry_sha256": catalog["head_entry_sha256"],
            "nonce": request["nonce"], "request_sha256": request_sha,
            "result_file_sha256": _sha(result_bytes), "acceptance_sha256": _sha(acceptance_bytes),
            "published_at": context["now"],
        }
        entry["entry_sha256"] = _sha(_raw(entry))
        catalog["entries"].append(entry)
        catalog["generation"] += 1
        catalog["head_entry_sha256"] = entry["entry_sha256"]
        transition = "append"
    _catalog(catalog, policy, _sha(policy_bytes), _time(context["now"]))
    return {
        "kind": "synthetic_chain_transition_v2", "profile": policy["profile"],
        "proof_scope": "supplied_synthetic_signatures_joins_and_transition_only",
        "synthetic_only": True, "context_authenticated": False, "transition": transition,
        "catalog_bytes": _raw(catalog), "production_activation_authorized": False,
        "conversion_review_authority": False, "downstream_authority": False,
    }
