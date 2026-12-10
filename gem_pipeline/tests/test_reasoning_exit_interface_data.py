"""Hostile tests for certificate-bound paired reasoning/interface data."""

from __future__ import annotations

import copy
import hashlib
from pathlib import Path

import pytest

import reasoning_exit_interface_data as paired


REPO_ROOT = Path(__file__).resolve().parents[2]


class _WhitespaceTokenizer:
    eos_id = 2

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(range(len(text.split())))


class _ContainerVerifier:
    container_mode = True


def _semantic_source() -> dict[str, object]:
    source = paired.synthetic_pilot_semantic_source(
        source_id="reasoning-exit-interface-fixture-v1"
    )
    canonical, diverse = paired.materialized_rows(source)
    canonical_tokens = paired.experiment.shifted_supervised_token_count(
        canonical,
        tokenizer=_WhitespaceTokenizer(),
        seq_len=512,
        label="fixture canonical",
    )
    diverse_tokens = paired.experiment.shifted_supervised_token_count(
        diverse,
        tokenizer=_WhitespaceTokenizer(),
        seq_len=512,
        label="fixture diverse",
    )
    rendering = "canonical" if canonical_tokens < diverse_tokens else "diverse_interface"
    difference = abs(canonical_tokens - diverse_tokens)
    source["rows"][-1][rendering]["reasoning"] += " balance" * difference
    return paired.validate_semantic_source_document(source)


def _packet(prefix: str, count: int, *, sealed: bool = False) -> dict[str, object]:
    entries = []
    for index in range(count):
        symbol = f"{prefix}_external_{index}"
        if sealed:
            code = f"int {symbol}(int value) {{ return value - {index + 11}; }}"
            expected = -(index + 11)
        else:
            code = f"int {symbol}(int value) {{ return value + {index + 11}; }}"
            expected = index + 11
        entries.append({
            "case_id": f"{prefix}-case-{index}",
            "upstream_task_id": f"{prefix}/task/{index}",
            "function": symbol,
            "source_vectors_sha256": hashlib.sha256(
                f"{prefix}-vectors-{index}".encode()
            ).hexdigest(),
            "quadruplet": {
                "instruction": f"Implement int {symbol}(int value) for packet {prefix}.",
                "reasoning": "Return a packet-specific value.",
                "code": code,
                "testbench": (
                    "#include <assert.h>\n"
                    f"int {symbol}(int value);\n"
                    f"int main(void) {{ assert({symbol}(0) == {expected}); return 0; }}\n"
                ),
            },
        })
    result: dict[str, object] = {"case_count": count, "entries": entries}
    if sealed:
        result.update({
            "sealed_before_treatment": True,
            "disjoint_from_external_v1": True,
            "disjoint_from_training": True,
            "selection_revision": "b" * 40,
        })
    return result


def _admission(*_args, **_kwargs) -> dict[str, object]:
    return {
        "admitted": True,
        "verification": {"success": True, "errors": []},
        "adequacy": {"passed": True, "errors": []},
        "discrimination": {
            "conclusive": True,
            "discriminates": True,
            "errors": [],
        },
        "reasoning": {"passed": True, "errors": [], "citations": []},
    }


def _build(
    *,
    source: dict[str, object] | None = None,
    legacy_rows: list[dict[str, object]] | None = None,
    base_training_rows: list[dict[str, object]] | None = None,
    external_v1: dict[str, object] | None = None,
    fresh_external: dict[str, object] | None = None,
    admission_fn=_admission,
    source_closure: dict[str, object] | None = None,
) -> dict[str, object]:
    source = _semantic_source() if source is None else source
    legacy_rows = (
        [{"instruction": "legacy unrelated", "response": "legacy unrelated"}]
        if legacy_rows is None
        else legacy_rows
    )
    base_training_rows = (
        [{"instruction": "base unrelated", "response": "base unrelated"}]
        if base_training_rows is None
        else base_training_rows
    )
    external_v1 = _packet("v1", 2) if external_v1 is None else external_v1
    fresh_external = (
        _packet("fresh", 2, sealed=True)
        if fresh_external is None
        else fresh_external
    )
    source_closure = (
        paired.paired_source_closure(REPO_ROOT)
        if source_closure is None
        else source_closure
    )
    return paired.build_paired_data_artifacts(
        source,
        semantic_source_sha256=hashlib.sha256(
            paired.canonical_document_bytes(source)
        ).hexdigest(),
        source_revision="a" * 40,
        source_closure=source_closure,
        tokenizer=_WhitespaceTokenizer(),
        tokenizer_sha256="1" * 64,
        seq_len=512,
        verifier=_ContainerVerifier(),
        verifier_descriptor={
            "container_mode": True,
            "unsafe_host_verifier": False,
            "admission_contract": "admit_c_quad_current",
            "image_id": f"sha256:{'2' * 64}",
            "gcc_version": "gcc (GCC) 13.3.0",
        },
        legacy_rows=legacy_rows,
        legacy_sha256="3" * 64,
        base_training_rows=base_training_rows,
        base_training_sha256="6" * 64,
        external_v1_certificate=external_v1,
        external_v1_sha256="4" * 64,
        fresh_external_certificate=fresh_external,
        fresh_external_sha256="5" * 64,
        admission_fn=admission_fn,
        repo_root=REPO_ROOT,
    )


def test_semantic_source_covers_every_required_prototype_profile() -> None:
    source = _semantic_source()
    assert paired.validate_semantic_source_document(source) == source
    canonical, diverse = paired.materialized_rows(source)
    assert len(canonical) == len(diverse) == len(paired.PROTOTYPE_PROFILES)
    assert [row["pair_id"] for row in canonical] == [
        row["pair_id"] for row in diverse
    ]
    assert all(row["response"].count("<think>") == 1 for row in canonical + diverse)


def test_prototype_profile_label_is_structurally_load_bearing() -> None:
    source = _semantic_source()
    row = source["rows"][0]
    row["prototype_profile"] = "boolean"
    row["semantic_ir"]["prototype_profile"] = "boolean"
    row["semantic_ir_sha256"] = paired.canonical_sha256(row["semantic_ir"])
    with pytest.raises(ValueError, match="does not implement boolean"):
        paired.validate_semantic_source_document(source)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda source: source["rows"].pop(),
            "row_count",
        ),
        (
            lambda source: source["rows"][0].update(
                {"semantic_ir_sha256": "0" * 64}
            ),
            "semantic_ir_sha256",
        ),
        (
            lambda source: source["rows"][0].update(
                {"hidden_vectors": source["rows"][0]["hidden_vectors"][:1]}
            ),
            "at least two objects",
        ),
        (
            lambda source: source["rows"][0]["canonical"].update(
                {"reasoning": "<think>nested</think>"}
            ),
            "without envelope tags",
        ),
        (
            lambda source: source["rows"][0]["canonical"].update(
                {"testbench": "int main(void) { return 0; }"}
            ),
            "function_symbol",
        ),
        (
            lambda source: source["rows"][0].update(
                {"diverse_interface": copy.deepcopy(source["rows"][0]["canonical"])}
            ),
            "does not bind vector 0 assertion",
        ),
    ],
)
def test_semantic_source_fails_closed(mutate, message: str) -> None:
    source = _semantic_source()
    mutate(source)
    with pytest.raises(ValueError, match=message):
        paired.validate_semantic_source_document(source)


def test_materializer_builds_and_replays_one_complete_certificate() -> None:
    source = _semantic_source()
    external_v1 = _packet("v1", 2)
    fresh = _packet("fresh", 2, sealed=True)
    artifacts = _build(
        source=source,
        external_v1=external_v1,
        fresh_external=fresh,
    )
    canonical = artifacts["canonical_rows"]
    diverse = artifacts["diverse_interface_rows"]
    manifest = artifacts["pair_manifest"]
    certificate = artifacts["certificate"]
    byte_artifacts = artifacts["bytes"]
    assert certificate["outputs"]["row_count"] == len(paired.PROTOTYPE_PROFILES)
    assert certificate["authority"]["promotion_authority"] is False
    assert certificate["exclusions"]["external_packets_disjoint"] is True
    assert certificate["exclusions"]["base_training"]["row_count"] == 1
    assert paired.validate_paired_data_certificate_document(
        certificate,
        semantic_source=source,
        semantic_source_sha256=hashlib.sha256(
            paired.canonical_document_bytes(source)
        ).hexdigest(),
        source_revision="a" * 40,
        source_closure=paired.paired_source_closure(REPO_ROOT),
        canonical_rows=canonical,
        diverse_rows=diverse,
        canonical_jsonl_sha256=hashlib.sha256(
            byte_artifacts["canonical_jsonl"]
        ).hexdigest(),
        diverse_jsonl_sha256=hashlib.sha256(
            byte_artifacts["diverse_interface_jsonl"]
        ).hexdigest(),
        pair_manifest=manifest,
        pair_manifest_sha256=hashlib.sha256(
            byte_artifacts["pair_manifest"]
        ).hexdigest(),
        shifted_supervised_tokens=manifest["shifted_supervised_tokens"],
        tokenizer=_WhitespaceTokenizer(),
        tokenizer_sha256="1" * 64,
        seq_len=512,
        legacy_rows=[{"instruction": "legacy unrelated", "response": "legacy unrelated"}],
        legacy_sha256="3" * 64,
        base_training_rows=[
            {"instruction": "base unrelated", "response": "base unrelated"}
        ],
        base_training_sha256="6" * 64,
        external_v1_certificate=external_v1,
        external_v1_sha256="4" * 64,
        fresh_external_certificate=fresh,
        fresh_external_sha256="5" * 64,
    ) == certificate


def test_materializer_refuses_unequal_supervised_token_totals() -> None:
    source = _semantic_source()
    source["rows"][0]["diverse_interface"]["reasoning"] += " extra"
    with pytest.raises(ValueError, match="unequal shifted supervised-token totals"):
        _build(source=source)


def test_materializer_requires_strong_admission_evidence() -> None:
    def weak(*_args, **_kwargs):
        evidence = _admission()
        evidence["discrimination"]["conclusive"] = False
        return evidence

    with pytest.raises(ValueError, match="conclusive discrimination"):
        _build(admission_fn=weak)


def test_materializer_rejects_stale_source_closure() -> None:
    closure = paired.paired_source_closure(REPO_ROOT)
    closure["aggregate_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="aggregate is stale"):
        _build(source_closure=closure)


@pytest.mark.parametrize(
    ("legacy_row", "message"),
    [
        (
            lambda source, rows: {
                "instruction": rows[0]["instruction"],
                "response": rows[0]["response"],
                "restamped_metadata": True,
            },
            "exact_row_hits",
        ),
        (
            lambda source, _rows: {
                "response": "int f_999(int value) { return value; }"
            },
            "normalized_code_skeleton_hits",
        ),
        (
            lambda source, _rows: {
                "task_id": source["rows"][0]["semantic_ir"]["task_id"]
            },
            "task_id_hits",
        ),
        (
            lambda source, _rows: {
                "instruction": source["rows"][0]["canonical"]["instruction"]
            },
            "instruction_hits",
        ),
        (
            lambda source, _rows: {
                "note": source["rows"][0]["canonical"]["function_symbol"]
            },
            "function_symbol_hits",
        ),
        (
            lambda source, _rows: {
                "response": source["rows"][0]["canonical"]["code"]
            },
            "reference_code_hits",
        ),
        (
            lambda source, _rows: {
                "note": (
                    "semantic-vector 000 "
                    + paired.canonical_sha256(source["rows"][0]["hidden_vectors"][0])
                )
            },
            "hidden_vector_hits",
        ),
    ],
)
def test_legacy_exclusion_replays_every_overlap_class(legacy_row, message: str) -> None:
    source = _semantic_source()
    rows, _ = paired.materialized_rows(source)
    with pytest.raises(ValueError, match=message):
        _build(source=source, legacy_rows=[legacy_row(source, rows)])


def test_exact_base_training_corpus_is_an_independent_exclusion() -> None:
    source = _semantic_source()
    rows, _ = paired.materialized_rows(source)
    with pytest.raises(ValueError, match="base training.*exact_row_hits"):
        _build(source=source, base_training_rows=[rows[0]])


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (
            lambda packet, source: packet["entries"][0].update({
                "upstream_task_id": source["rows"][0]["semantic_ir"]["task_id"]
            }),
            "task_id_hits",
        ),
        (
            lambda packet, source: packet["entries"][0].update({
                "function": source["rows"][0]["canonical"]["function_symbol"]
            }),
            "function_symbol_hits",
        ),
        (
            lambda packet, source: packet["entries"][0]["quadruplet"].update({
                "instruction": source["rows"][0]["canonical"]["instruction"]
            }),
            "instruction_hits",
        ),
        (
            lambda packet, source: packet["entries"][0]["quadruplet"].update({
                "code": source["rows"][0]["canonical"]["code"]
            }),
            "reference_code_hits",
        ),
        (
            lambda packet, source: packet["entries"][0].update({
                "source_vectors_sha256": source["rows"][0]["hidden_vectors_sha256"]
            }),
            "hidden_vector_hits",
        ),
    ],
)
def test_external_exclusion_replays_every_packet_identity(mutate, message: str) -> None:
    source = _semantic_source()
    packet = _packet("v1", 2)
    mutate(packet, source)
    with pytest.raises(ValueError, match=message):
        _build(source=source, external_v1=packet)


def test_fresh_packet_must_be_sealed_before_treatment() -> None:
    fresh = _packet("fresh", 2)
    with pytest.raises(ValueError, match="sealed_before_treatment"):
        _build(fresh_external=fresh)


def test_external_packets_must_be_mutually_disjoint() -> None:
    external_v1 = _packet("shared", 2)
    fresh = _packet("shared", 2, sealed=True)
    with pytest.raises(ValueError, match="external packets overlap"):
        _build(external_v1=external_v1, fresh_external=fresh)


def test_certificate_mutation_fails_replay() -> None:
    source = _semantic_source()
    external_v1 = _packet("v1", 2)
    fresh = _packet("fresh", 2, sealed=True)
    artifacts = _build(
        source=source,
        external_v1=external_v1,
        fresh_external=fresh,
    )
    certificate = copy.deepcopy(artifacts["certificate"])
    certificate["pairs"][0]["canonical"]["row_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pair join is stale"):
        paired.validate_paired_data_certificate_document(
            certificate,
            semantic_source=source,
            semantic_source_sha256=hashlib.sha256(
                paired.canonical_document_bytes(source)
            ).hexdigest(),
            source_revision="a" * 40,
            source_closure=paired.paired_source_closure(REPO_ROOT),
            canonical_rows=artifacts["canonical_rows"],
            diverse_rows=artifacts["diverse_interface_rows"],
            canonical_jsonl_sha256=hashlib.sha256(
                artifacts["bytes"]["canonical_jsonl"]
            ).hexdigest(),
            diverse_jsonl_sha256=hashlib.sha256(
                artifacts["bytes"]["diverse_interface_jsonl"]
            ).hexdigest(),
            pair_manifest=artifacts["pair_manifest"],
            pair_manifest_sha256=hashlib.sha256(
                artifacts["bytes"]["pair_manifest"]
            ).hexdigest(),
            shifted_supervised_tokens=artifacts["pair_manifest"][
                "shifted_supervised_tokens"
            ],
            tokenizer=_WhitespaceTokenizer(),
            tokenizer_sha256="1" * 64,
            seq_len=512,
            legacy_rows=[{"instruction": "legacy unrelated", "response": "legacy unrelated"}],
            legacy_sha256="3" * 64,
            base_training_rows=[
                {"instruction": "base unrelated", "response": "base unrelated"}
            ],
            base_training_sha256="6" * 64,
            external_v1_certificate=external_v1,
            external_v1_sha256="4" * 64,
            fresh_external_certificate=fresh,
            fresh_external_sha256="5" * 64,
        )


def test_publication_is_exclusive_and_byte_exact(tmp_path: Path) -> None:
    artifacts = _build()
    destinations = {
        "canonical_jsonl": tmp_path / "canonical.jsonl",
        "diverse_interface_jsonl": tmp_path / "diverse.jsonl",
        "pair_manifest": tmp_path / "pairs.json",
        "certificate": tmp_path / "paired.cert.json",
    }
    published = paired.publish_paired_data_artifacts(
        artifacts,
        **destinations,
    )
    assert published == {
        label: str(path) for label, path in destinations.items()
    }
    for label, path in destinations.items():
        assert path.read_bytes() == artifacts["bytes"][label]
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        paired.publish_paired_data_artifacts(artifacts, **destinations)


def test_publication_rejects_alias_and_stale_bytes(tmp_path: Path) -> None:
    artifacts = _build()
    shared = tmp_path / "shared.json"
    with pytest.raises(ValueError, match="output paths contain an alias"):
        paired.publish_paired_data_artifacts(
            artifacts,
            canonical_jsonl=shared,
            diverse_interface_jsonl=shared,
            pair_manifest=tmp_path / "pairs.json",
            certificate=tmp_path / "certificate.json",
        )
    assert not shared.exists()

    stale = copy.deepcopy(artifacts)
    stale["bytes"]["pair_manifest"] += b" "
    with pytest.raises(ValueError, match="pair-manifest bytes are stale"):
        paired.publish_paired_data_artifacts(
            stale,
            canonical_jsonl=tmp_path / "canonical.jsonl",
            diverse_interface_jsonl=tmp_path / "diverse.jsonl",
            pair_manifest=tmp_path / "pairs.json",
            certificate=tmp_path / "certificate.json",
        )
    assert not (tmp_path / "canonical.jsonl").exists()
