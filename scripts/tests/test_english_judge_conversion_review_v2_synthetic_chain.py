"""Real signatures over synthetic-only, non-authoritative chain fixtures."""

from __future__ import annotations

import copy
import hashlib
import importlib
import json
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import pytest

from validate_english_judge_conversion_review import (
    ConversionReviewValidationError,
    canonical_json_bytes,
)


ROOT = Path(__file__).resolve().parents[2]
POLICY_BYTES = (ROOT / "docs/reference/english_judge_conversion_review_policy.v2.json").read_bytes()
POLICY = json.loads(POLICY_BYTES)
POLICY_SHA = hashlib.sha256(POLICY_BYTES).hexdigest()
OWNER = Ed25519PrivateKey.from_private_bytes(bytes([1]) * 32)
REVIEWER = Ed25519PrivateKey.from_private_bytes(bytes([2]) * 32)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _label(value: str) -> str:
    return _sha(value.encode())


def _raw(value: Any) -> bytes:
    return canonical_json_bytes(value)


def _common(kind: str) -> dict[str, Any]:
    return {
        "schema_version": 2, "kind": f"synthetic_{kind}_v2",
        "profile": POLICY["profile"], "mode": "synthetic",
        "policy_sha256": POLICY_SHA,
        "protected_input_flags": {key: False for key in POLICY["protected_false_fields"]},
        "authority_flags": {key: False for key in POLICY["downstream_false_fields"]},
    }


def _sign(payload: dict[str, Any], key: Ed25519PrivateKey, domain: str) -> bytes:
    envelope = {
        **_common("envelope"), "algorithm": "Ed25519",
        "key_id": _sha(key.public_key().public_bytes_raw()), "payload": payload,
    }
    preimage = (
        POLICY["reserved_signature_domains"][domain].encode()
        + b"\0synthetic_chain_v1\0" + _raw(envelope)
    )
    return _raw({**envelope, "signature_hex": key.sign(preimage).hex()})


def _module() -> Any:
    return importlib.import_module("english_judge_conversion_review_v2_synthetic_chain")


def _fixture(bindings_override: dict[str, str] | None = None) -> dict[str, Any]:
    roots = {}
    for role, key in (("owner", OWNER), ("reviewer", REVIEWER)):
        roots[role] = {
            "role": role, "public_key_hex": key.public_key().public_bytes_raw().hex(),
            "identity_sha256": _label(role),
            "valid_from": "2026-09-01T00:00:00Z", "valid_until": "2026-09-07T00:00:00Z",
        }
    bindings = {name: _label(name) for name in (
        "manifest_sha256", "pair_sha256", "validator_source_sha256",
        "runtime_enrollment_sha256", "runtime_designation_sha256",
        "semantic_deployment_sha256", "thought_deployment_sha256",
        "semantic_conversion_runtime_sha256", "thought_conversion_runtime_sha256",
    )}
    bindings["root_set_sha256"] = _sha(_raw(roots))
    if bindings_override is not None:
        bindings.update(bindings_override)
    context = {
        **_common("context"), "roots": roots,
        "request_publication_sha256": _label("published-request"),
        "validation_snapshot_sha256": _label("validation-snapshot"),
        "validation_time": "2026-09-05T02:00:00Z", "now": "2026-09-05T04:00:00Z",
        "validation_catalog_head": None,
        "current_runtime_designation_sha256": bindings["runtime_designation_sha256"],
        "catalog": {**_common("catalog"), "generation": 0, "head_entry_sha256": None, "entries": []},
        "revocations": [],
    }
    request = {
        **_common("request"), "bindings": bindings, "roles": POLICY["roles"],
        "owner_key_id": _sha(OWNER.public_key().public_bytes_raw()),
        "reviewer_key_id": _sha(REVIEWER.public_key().public_bytes_raw()),
        "nonce": _label("nonce"), "issued_at": "2026-09-05T00:00:00Z",
        "expires_at": "2026-09-06T00:00:00Z", "prior_catalog_head": None,
    }
    request_bytes = _sign(request, OWNER, "request")
    context["published_requests"] = [{"nonce": request["nonce"], "request_sha256": _sha(request_bytes)}]
    context["request_publication_sha256"] = _sha(_raw(context["published_requests"]))
    context["current_published_requests"] = copy.deepcopy(context["published_requests"])
    findings = tuple(_raw({
        **_common("findings"), "role": role, "blocker_count": 0,
        "checks": {name: True for name in POLICY["review_checks"]},
    }) for role in POLICY["roles"])
    attestation = {
        **_common("attestation"), "request_sha256": _sha(request_bytes),
        "request_publication_sha256": context["request_publication_sha256"],
        "nonce": request["nonce"], "bindings": bindings, "roles": POLICY["roles"],
        "findings_sha256": [_sha(raw) for raw in findings],
        "signed_at": "2026-09-05T01:00:00Z",
    }
    packet = {
        "policy_bytes": POLICY_BYTES, "context_bytes": _raw(context),
        "request_bytes": request_bytes, "findings_bytes": findings,
        "attestation_bytes": _sign(attestation, REVIEWER, "reviewer_attestation"),
    }
    packet["result_bytes"] = _module().build_synthetic_result(**packet)
    acceptance = {
        **_common("acceptance"), "request_sha256": _sha(request_bytes),
        "result_file_sha256": _sha(packet["result_bytes"]), "nonce": request["nonce"],
        "bindings": bindings, "prior_catalog_head": None, "signed_at": "2026-09-05T03:00:00Z",
    }
    packet["acceptance_bytes"] = _sign(acceptance, OWNER, "owner_acceptance")
    return packet


def _replay(packet: dict[str, Any]) -> dict[str, Any]:
    return _module().replay_synthetic_acceptance(**packet)


def test_current_request_history_can_extend_frozen_publication() -> None:
    packet = _fixture()
    catalog = json.loads(_replay(packet)["catalog_bytes"])
    history = json.loads(packet["context_bytes"])["current_published_requests"]
    history.append({"nonce": _label("later nonce"), "request_sha256": _label("later request")})
    _context(packet, catalog=catalog, current_published_requests=history)
    assert _replay(packet)["transition"] == "identical_retry"


@pytest.mark.parametrize("change", ["rollback", "nonce_reuse", "request_reuse", "replace"])
def test_current_request_history_must_extend_without_reuse(change: str) -> None:
    packet = _fixture()
    history = json.loads(packet["context_bytes"])["current_published_requests"]
    if change == "rollback":
        history.clear()
    elif change == "replace":
        history[0]["nonce"] = _label("replacement")
    else:
        added = copy.deepcopy(history[0])
        added["request_sha256" if change == "nonce_reuse" else "nonce"] = _label("new")
        history.append(added)
    _context(packet, current_published_requests=history)
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


def _context(packet: dict[str, Any], **changes: Any) -> None:
    context = json.loads(packet["context_bytes"])
    context.update(changes)
    packet["context_bytes"] = _raw(context)


def _resign(packet: dict[str, Any], name: str, update: Any) -> None:
    envelope = json.loads(packet[name + "_bytes"])
    update(envelope["payload"])
    key, domain = {
        "request": (OWNER, "request"), "attestation": (REVIEWER, "reviewer_attestation"),
        "acceptance": (OWNER, "owner_acceptance"),
    }[name]
    packet[name + "_bytes"] = _sign(envelope["payload"], key, domain)


def test_signed_chain_appends_once_and_returns_no_authority() -> None:
    packet = _fixture()
    result = _replay(packet)
    assert result["transition"] == "append"
    assert result["synthetic_only"] is True
    assert result["production_activation_authorized"] is False
    assert result["conversion_review_authority"] is False
    assert result["downstream_authority"] is False
    catalog = json.loads(result["catalog_bytes"])
    assert catalog["generation"] == 1
    assert catalog["entries"][0]["result_file_sha256"] == _sha(packet["result_bytes"])
    _context(packet, catalog=catalog)
    replay = _replay(packet)
    assert replay["transition"] == "identical_retry"
    assert replay["catalog_bytes"] == result["catalog_bytes"]


@pytest.mark.parametrize("name", ["request", "attestation", "acceptance"])
def test_signature_corruption_and_wrong_signer_reject(name: str) -> None:
    packet = _fixture()
    envelope = json.loads(packet[name + "_bytes"])
    envelope["signature_hex"] = "00" * 64
    packet[name + "_bytes"] = _raw(envelope)
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("name", ["request", "attestation", "acceptance"])
def test_wrong_domain_signature_rejects(name: str) -> None:
    packet = _fixture()
    payload = json.loads(packet[name + "_bytes"])["payload"]
    packet[name + "_bytes"] = _sign(payload, OWNER if name != "attestation" else REVIEWER, "revocation")
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("name", ["request", "attestation", "acceptance"])
def test_every_signed_payload_field_remains_bound(name: str) -> None:
    original = _fixture()
    payload = json.loads(original[name + "_bytes"])["payload"]
    for field in payload:
        packet = copy.deepcopy(original)
        replacement = _label("changed") if payload[field] is None else None
        _resign(packet, name, lambda obj, field=field: obj.__setitem__(field, replacement))
        with pytest.raises(ConversionReviewValidationError):
            _replay(packet)


@pytest.mark.parametrize("field", ["current_runtime_designation_sha256", "request_publication_sha256", "validation_snapshot_sha256"])
def test_changed_context_binding_rejects(field: str) -> None:
    packet = _fixture()
    _context(packet, **{field: _label("changed")})
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("change", ["false_check", "missing_check", "extra_check", "bool_count", "protected", "authority", "wrong_role"])
def test_resigned_bad_findings_reject(change: str) -> None:
    packet = _fixture()
    finding = json.loads(packet["findings_bytes"][0])
    if change == "false_check":
        finding["checks"][POLICY["review_checks"][0]] = False
    elif change == "missing_check":
        finding["checks"].pop(POLICY["review_checks"][0])
    elif change == "extra_check":
        finding["checks"]["extra"] = True
    elif change == "bool_count":
        finding["blocker_count"] = False
    elif change == "protected":
        finding["protected_input_flags"][POLICY["protected_false_fields"][0]] = True
    elif change == "authority":
        finding["authority_flags"][POLICY["downstream_false_fields"][0]] = True
    else:
        finding["role"] = "thought"
    packet["findings_bytes"] = (_raw(finding), packet["findings_bytes"][1])
    _resign(packet, "attestation", lambda obj: obj.__setitem__(
        "findings_sha256", [_sha(raw) for raw in packet["findings_bytes"]]
    ))
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


def test_signed_late_publication_but_not_late_signing() -> None:
    packet = _fixture()
    _context(packet, now="2026-09-10T00:00:00Z")
    assert _replay(packet)["transition"] == "append"
    _resign(packet, "acceptance", lambda obj: obj.__setitem__("signed_at", "2026-09-06T00:00:01Z"))
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


def test_existing_mapping_survives_designation_and_root_expiry_but_not_revocation() -> None:
    packet = _fixture()
    catalog = json.loads(_replay(packet)["catalog_bytes"])
    _context(packet, catalog=catalog, now="2026-09-10T00:00:00Z",
             current_runtime_designation_sha256=_label("new-designation"))
    assert _replay(packet)["transition"] == "identical_retry"
    _context(packet, revocations=[{
        "target_kind": "key", "target_sha256": _sha(REVIEWER.public_key().public_bytes_raw())
    }])
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("name", ["context_bytes", "request_bytes", "attestation_bytes", "result_bytes", "acceptance_bytes"])
def test_noncanonical_and_unknown_document_fields_reject(name: str) -> None:
    original = _fixture()
    for value in (original[name] + b"\n", b"\xef\xbb\xbf" + original[name], b"{" * 1048577):
        packet = copy.deepcopy(original)
        packet[name] = value
        with pytest.raises(ConversionReviewValidationError):
            _replay(packet)
    packet = copy.deepcopy(original)
    value = json.loads(packet[name])
    value["approved"] = True
    packet[name] = _raw(value)
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


def _unrelated_catalog(packet: dict[str, Any]) -> dict[str, Any]:
    catalog = json.loads(packet["context_bytes"])["catalog"]
    entry = {
        "generation": 1, "previous_entry_sha256": None,
        "nonce": _label("unrelated-nonce"), "request_sha256": _label("unrelated-request"),
        "result_file_sha256": _label("unrelated-result"),
        "acceptance_sha256": _label("unrelated-acceptance"),
        "published_at": "2026-09-05T02:00:00Z",
    }
    entry["entry_sha256"] = _sha(_raw(entry))
    catalog.update(generation=1, head_entry_sha256=entry["entry_sha256"], entries=[entry])
    return catalog


def test_cannot_rebase_acceptance_by_resigning_same_request() -> None:
    packet = _fixture()
    catalog = _unrelated_catalog(packet)
    history = json.loads(packet["context_bytes"])["current_published_requests"]
    history.append({key: catalog["entries"][0][key] for key in ("nonce", "request_sha256")})
    _context(packet, catalog=catalog, current_published_requests=history)
    _resign(packet, "acceptance", lambda obj: obj.__setitem__(
        "prior_catalog_head", catalog["head_entry_sha256"]
    ))
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("target", [
    "owner_key", "reviewer_key", "attestation", "result", "pair",
    "semantic_deployment", "thought_deployment", "semantic_conversion_runtime",
    "thought_conversion_runtime", "runtime_enrollment", "runtime_designation",
])
@pytest.mark.parametrize("already_accepted", [False, True])
def test_every_matching_revocation_blocks_append_and_retry(target: str, already_accepted: bool) -> None:
    packet = _fixture()
    if already_accepted:
        _context(packet, catalog=json.loads(_replay(packet)["catalog_bytes"]))
    bindings = json.loads(packet["request_bytes"])["payload"]["bindings"]
    targets = {
        "owner_key": ("key", _sha(OWNER.public_key().public_bytes_raw())),
        "reviewer_key": ("key", _sha(REVIEWER.public_key().public_bytes_raw())),
        "attestation": ("attestation", _sha(packet["attestation_bytes"])),
        "result": ("result", _sha(packet["result_bytes"])),
        "pair": ("pair", bindings["pair_sha256"]),
        "runtime_enrollment": ("runtime_enrollment", bindings["runtime_enrollment_sha256"]),
        "runtime_designation": ("runtime_designation", bindings["runtime_designation_sha256"]),
    }
    for role in ("semantic", "thought"):
        for kind in ("deployment", "conversion_runtime"):
            targets[role + "_" + kind] = (kind, bindings[role + "_" + kind + "_sha256"])
    kind, digest = targets[target]
    _context(packet, revocations=[{"target_kind": kind, "target_sha256": digest}])
    with pytest.raises(ConversionReviewValidationError, match="revocation"):
        _replay(packet)


@pytest.mark.parametrize("include_request", [True, False])
def test_unrelated_revocation_and_append_preserve_exact_retry(include_request: bool) -> None:
    packet = _fixture()
    catalog = json.loads(_replay(packet)["catalog_bytes"])
    unrelated = _unrelated_catalog(_fixture())["entries"][0]
    unrelated.update(generation=2, previous_entry_sha256=catalog["head_entry_sha256"],
                     published_at="2026-09-05T05:00:00Z")
    unrelated["entry_sha256"] = _sha(_raw({
        key: value for key, value in unrelated.items() if key != "entry_sha256"
    }))
    catalog["entries"].append(unrelated)
    catalog.update(generation=2, head_entry_sha256=unrelated["entry_sha256"])
    _context(packet, catalog=catalog, now="2026-09-05T06:00:00Z",
             revocations=[{"target_kind": "key", "target_sha256": _label("other-key")}])
    if not include_request:
        with pytest.raises(ConversionReviewValidationError, match="catalog request absent"):
            _replay(packet)
        return
    history = json.loads(packet["context_bytes"])["current_published_requests"]
    history.append({key: unrelated[key] for key in ("nonce", "request_sha256")})
    _context(packet, current_published_requests=history)
    assert _replay(packet)["transition"] == "identical_retry"


@pytest.mark.parametrize("change", ["generation_bool", "head", "self_digest", "nonce", "request", "previous", "future_time", "duplicate"])
def test_catalog_corruption_or_nonidentical_mapping_rejects(change: str) -> None:
    packet = _fixture()
    catalog = json.loads(_replay(packet)["catalog_bytes"])
    if change == "generation_bool":
        catalog["generation"] = True
    elif change == "head":
        catalog["head_entry_sha256"] = _label("changed")
    elif change == "duplicate":
        catalog["entries"].append(copy.deepcopy(catalog["entries"][0]))
        catalog["generation"] = 2
    else:
        field = {"self_digest": "entry_sha256", "nonce": "nonce", "request": "request_sha256",
                 "previous": "previous_entry_sha256", "future_time": "published_at"}[change]
        catalog["entries"][0][field] = "2027-01-01T00:00:00Z" if change == "future_time" else _label("changed")
    _context(packet, catalog=catalog)
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("change", ["same_key", "same_identity", "wrong_role", "root_window", "unknown_root"])
def test_root_role_key_identity_and_validity_constraints(change: str) -> None:
    packet = _fixture()
    context = json.loads(packet["context_bytes"])
    roots = context["roots"]
    if change == "same_key":
        roots["reviewer"]["public_key_hex"] = roots["owner"]["public_key_hex"]
    elif change == "same_identity":
        roots["reviewer"]["identity_sha256"] = roots["owner"]["identity_sha256"]
    elif change == "wrong_role":
        roots["reviewer"]["role"] = "owner"
    elif change == "root_window":
        roots["owner"]["valid_from"] = "2027-01-01T00:00:00Z"
    else:
        roots["extra"] = copy.deepcopy(roots["owner"])
    packet["context_bytes"] = _raw(context)
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


@pytest.mark.parametrize("name", ["request", "attestation", "acceptance"])
def test_wrong_key_cannot_forge_claimed_signer(name: str) -> None:
    packet = _fixture()
    original = json.loads(packet[name + "_bytes"])
    key = OWNER if name == "attestation" else REVIEWER
    domain = {"request": "request", "attestation": "reviewer_attestation", "acceptance": "owner_acceptance"}[name]
    forged = json.loads(_sign(original["payload"], key, domain))
    forged["key_id"] = original["key_id"]
    packet[name + "_bytes"] = _raw(forged)
    with pytest.raises(ConversionReviewValidationError, match="signature verification"):
        _replay(packet)


def test_published_nonce_reuse_or_request_substitution_rejects() -> None:
    for change in ("duplicate_nonce", "duplicate_request", "absent", "hash_mismatch"):
        packet = _fixture()
        context = json.loads(packet["context_bytes"])
        index = context["published_requests"]
        if change == "duplicate_nonce":
            index.append({"nonce": index[0]["nonce"], "request_sha256": _label("other-request")})
        elif change == "duplicate_request":
            index.append({"nonce": _label("other-nonce"), "request_sha256": index[0]["request_sha256"]})
        elif change == "absent":
            index[0]["nonce"] = _label("other-nonce")
        else:
            context["request_publication_sha256"] = _label("other-index")
        if change != "hash_mismatch":
            context["request_publication_sha256"] = _sha(_raw(index))
            context["current_published_requests"] = copy.deepcopy(index)
        packet["context_bytes"] = _raw(context)
        with pytest.raises(ConversionReviewValidationError, match="published request|absent"):
            _replay(packet)


@pytest.mark.parametrize("timestamp", [
    "2026-09-05T03:00:00+00:00", "2026-09-05T03:00:00.0Z", "2026-02-30T00:00:00Z",
    "2026-09-05T02:59:60Z", "2026-09-05T01:59:59Z", "2026-09-06T00:00:01Z",
])
def test_owner_signature_clock_format_and_order(timestamp: str) -> None:
    packet = _fixture()
    _resign(packet, "acceptance", lambda obj: obj.__setitem__("signed_at", timestamp))
    with pytest.raises(ConversionReviewValidationError):
        _replay(packet)


def test_inclusive_deadline_and_new_result_bytes_are_bound() -> None:
    packet = _fixture()
    _resign(packet, "acceptance", lambda obj: obj.__setitem__("signed_at", "2026-09-06T00:00:00Z"))
    _context(packet, now="2026-09-06T00:00:00Z")
    assert _replay(packet)["transition"] == "append"
    result = json.loads(packet["result_bytes"])
    result["validation_snapshot_sha256"] = _label("changed")
    packet["result_bytes"] = _raw(result)
    _resign(packet, "acceptance", lambda obj: obj.__setitem__("result_file_sha256", _sha(packet["result_bytes"])))
    with pytest.raises(ConversionReviewValidationError, match="deterministic replay"):
        _replay(packet)


def test_no_ambient_io_and_no_caller_state_mutation(monkeypatch: pytest.MonkeyPatch) -> None:
    packet = _fixture()
    original = copy.deepcopy(packet)

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("synthetic replay attempted ambient I/O")

    with monkeypatch.context() as guard:
        for name in ("builtins.open", "io.open", "os.open", "socket.socket", "subprocess.Popen"):
            guard.setattr(name, forbidden)
        assert _replay(packet)["transition"] == "append"
    assert packet == original
