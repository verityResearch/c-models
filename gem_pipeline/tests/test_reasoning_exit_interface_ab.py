"""Fail-closed contract tests for the exit/interface repair precommit."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess

import pytest
import torch

import reasoning_exit_interface_ab as repair
import reasoning_exit_interface_data as paired_data
from checkpoint_metadata import save_metadata_sidecar, sha256_file, training_state_path
from main import TinyLanguageModel
from tokenizer import ReasoningTokenizer
from train_tokenizer import train_canonical_bundle


def _binding(path: str, digest: str) -> dict[str, object]:
    return {"path": path, "byte_length": 1, "sha256": digest}


def _definition() -> dict[str, object]:
    canonical_sha = "1" * 64
    diverse_sha = "2" * 64
    pair_sha = "3" * 64
    return {
        "schema_version": 1,
        "kind": "reasoning_exit_interface_ab_definition",
        "status": "precommit",
        "authority": {
            "diagnostic_only": True,
            "promotion_authority": False,
            "causal_process_credit": False,
            "legacy_scale7000_role": "exclusion_only",
            "external_v1_role": "development_only",
        },
        "source": {"revision": "a" * 40, "clean": True},
        "base": {
            "checkpoint": _binding("base.pt", "4" * 64),
            "sidecar": _binding("base.train_state.pt", "5" * 64),
            "tokenizer": _binding("tok.json", "6" * 64),
            "training_jsonl": _binding("base.jsonl", "7" * 64),
            "tokenizer_manifest": _binding("tok.json.manifest.json", "8" * 64),
            "metadata_mode": "exact_byte_bound",
            "reasoning_format": "think-v1",
            "architecture": {
                "d_model": 256,
                "num_heads": 8,
                "n_layers": 2,
                "n_kv_heads": 8,
                "seq_len": 3072,
                "rope_theta": 10000.0,
                "d_ff": 1024,
                "use_mla": False,
                "use_moe": False,
                "num_experts": 0,
                "moe_top_k": 2,
                "moe_aux_coef": 0.01,
            },
        },
        "datasets": {
            "canonical": {
                "jsonl": _binding("canonical.jsonl", canonical_sha),
                "row_count": 8,
                "shifted_supervised_tokens": 256,
                "reasoning_format": "think-v1",
                "interface_profile": "canonical-seed-v1",
            },
            "diverse_interface": {
                "jsonl": _binding("diverse.jsonl", diverse_sha),
                "row_count": 8,
                "shifted_supervised_tokens": 256,
                "reasoning_format": "think-v1",
                "interface_profile": "strict-c-prototype-diversity-v1",
            },
            "semantic_source": _binding("semantic-source.json", "d" * 64),
            "pair_manifest": _binding("pairs.json", pair_sha),
            "paired_data_certificate": _binding(
                "paired-data.cert.json", "e" * 64
            ),
            "legacy_exclusion": {
                **_binding(
                    "legacy.jsonl", repair.LEGACY_SCALE7000_CORPUS_SHA256
                ),
                "row_count": 7000,
                "role": "exclusion_only",
            },
        },
        "experiment": {
            "seeds": [7, 11],
            "arm_orders": {
                "7": ["control", "exit", "interface", "joint"],
                "11": ["joint", "interface", "exit", "control"],
            },
            "arms": {
                "control": {
                    "dataset": "canonical",
                    "loss_profile": "ordinary-sft-v1",
                },
                "exit": {
                    "dataset": "canonical",
                    "loss_profile": "boundary-v1",
                },
                "interface": {
                    "dataset": "diverse_interface",
                    "loss_profile": "ordinary-sft-v1",
                },
                "joint": {
                    "dataset": "diverse_interface",
                    "loss_profile": "boundary-v1",
                },
            },
            "training": {
                "optimizer": "adamw-v1",
                "epochs": 1,
                "batch_size": 2,
                "updates": 4,
                "learning_rate": 0.0001,
                "shifted_supervised_tokens_per_arm": 256,
                "deterministic_algorithms": True,
                "all_arms_init_from_base": True,
            },
            "boundary_loss": {
                "profile": "boundary-v1",
                "multiplier": 4.0,
                "normalization": "sum_weighted_ce_over_sum_weights",
                "weighted_targets": [
                    "generated_close_delimiter",
                    "first_non_whitespace_answer_token",
                    "eos",
                ],
                "default_off": True,
            },
        },
        "evaluation": {
            "external_v1": {
                "certificate": _binding(
                    "external-v1.json",
                    repair.EXTERNAL_V1_CERTIFICATE_SHA256,
                ),
                "benchmark_id": "humaneval-strict-c-v1",
                "case_count": 16,
                "role": "development_only",
            },
            "fresh_external": {
                "certificate": _binding("external-v2.json", "b" * 64),
                "role": "sealed_outcome",
                "selected_before_treatment": True,
                "disjoint_from_external_v1": True,
                "disjoint_from_training": True,
            },
            "protected_holdout": {
                "manifest": _binding(
                    "holdout.json",
                    repair.PROTECTED_HOLDOUT_CERTIFICATE_SHA256,
                ),
                "role": "hard_nonregression",
            },
            "decoding": {
                "greedy": True,
                "temperature": None,
                "top_k": None,
                "max_new_tokens": 1024,
                "remaining_context_only": True,
            },
            "evaluator": {
                "reasoning_envelope": "fail_closed_single_envelope",
                "inject_close_delimiter": False,
                "compile_reasoning_body": False,
                "rewrite_prototype": False,
                "extract_later_code": False,
                "post_generation_repair": False,
                "sandbox_required": True,
                "unsafe_host_verifier": False,
            },
        },
    }


def test_valid_definition_shape_is_canonical() -> None:
    definition = _definition()
    validated = repair.validate_definition_document(definition)
    assert validated == definition
    expected = hashlib.sha256(
        json.dumps(
            definition,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()
    assert repair.definition_sha256(validated) == expected


def test_strict_loader_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = tmp_path / "definition.json"
    path.write_text('{"schema_version":1,"schema_version":1}\n')
    with pytest.raises(ValueError, match="duplicate key"):
        repair.load_definition(path, verify_artifacts=False, verify_source=False)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda d: d.update({"extra": True}), "definition keys"),
        (
            lambda d: d["authority"].update({"promotion_authority": True}),
            "promotion_authority",
        ),
        (
            lambda d: d["authority"].update({"causal_process_credit": True}),
            "causal_process_credit",
        ),
        (
            lambda d: d["authority"].update({"external_v1_role": "outcome"}),
            "external_v1_role",
        ),
        (
            lambda d: d["base"].update({"reasoning_format": "thought-legacy"}),
            "think-v1",
        ),
        (
            lambda d: d["base"]["checkpoint"].update(
                {"sha256": repair.LEGACY_SCALE7000_CHECKPOINT_SHA256}
            ),
            "legacy scale7000 checkpoint",
        ),
        (
            lambda d: d["datasets"]["legacy_exclusion"].update(
                {"sha256": "d" * 64}
            ),
            "legacy_exclusion",
        ),
        (
            lambda d: d["datasets"].pop("paired_data_certificate"),
            "datasets keys",
        ),
        (
            lambda d: d["datasets"]["diverse_interface"].update(
                {"shifted_supervised_tokens": 257}
            ),
            "supervised-token totals",
        ),
        (
            lambda d: d["experiment"].update({"seeds": [7, 12]}),
            "seeds",
        ),
        (
            lambda d: d["experiment"]["arm_orders"].update(
                {"11": ["control", "exit", "interface", "joint"]}
            ),
            "arm_orders",
        ),
        (
            lambda d: d["experiment"]["arms"]["joint"].update(
                {"loss_profile": "ordinary-sft-v1"}
            ),
            "arm topology",
        ),
        (
            lambda d: d["experiment"]["training"].update(
                {"all_arms_init_from_base": False}
            ),
            "all_arms_init_from_base",
        ),
        (
            lambda d: d["experiment"]["boundary_loss"].update(
                {"multiplier": 8.1}
            ),
            "multiplier",
        ),
        (
            lambda d: d["evaluation"]["fresh_external"].update(
                {"selected_before_treatment": False}
            ),
            "selected_before_treatment",
        ),
        (
            lambda d: d["evaluation"]["external_v1"]["certificate"].update(
                {"sha256": "0" * 64}
            ),
            "pinned development certificate",
        ),
        (
            lambda d: d["evaluation"]["protected_holdout"]["manifest"].update(
                {"sha256": "0" * 64}
            ),
            "pinned Strict-C certificate",
        ),
        (
            lambda d: d["evaluation"]["decoding"].update({"greedy": False}),
            "greedy",
        ),
        (
            lambda d: d["evaluation"]["evaluator"].update(
                {"inject_close_delimiter": True}
            ),
            "inject_close_delimiter",
        ),
        (
            lambda d: d["evaluation"]["evaluator"].update(
                {"unsafe_host_verifier": True}
            ),
            "unsafe_host_verifier",
        ),
    ],
)
def test_definition_shape_fails_closed(mutate, message: str) -> None:
    definition = _definition()
    mutate(definition)
    with pytest.raises(ValueError, match=message):
        repair.validate_definition_document(definition)


def test_loader_runs_source_and_artifact_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "definition.json"
    path.write_text(json.dumps(_definition()) + "\n")
    calls: list[str] = []
    monkeypatch.setattr(
        repair, "_verify_source_state", lambda *_a, **_k: calls.append("source")
    )
    monkeypatch.setattr(
        repair, "_verify_artifacts", lambda *_a, **_k: calls.append("artifacts")
    )
    repair.load_definition(path, verify_artifacts=True, verify_source=True)
    assert calls == ["source", "artifacts"]


def test_file_binding_rejects_alias_and_digest_drift(tmp_path: Path) -> None:
    first = tmp_path / "first.bin"
    second = tmp_path / "second.bin"
    first.write_bytes(b"first")
    second.hardlink_to(first)
    binding = {
        "path": str(first),
        "byte_length": 5,
        "sha256": hashlib.sha256(b"first").hexdigest(),
    }
    with pytest.raises(ValueError, match="singly linked"):
        repair.verify_file_binding(binding, label="first")
    second.unlink()
    first.write_bytes(b"changed")
    with pytest.raises(ValueError, match="byte_length"):
        repair.verify_file_binding(binding, label="first")


def test_definition_loader_rejects_nonfinite_number(tmp_path: Path) -> None:
    definition = _definition()
    path = tmp_path / "definition.json"
    text = json.dumps(definition).replace('"multiplier": 4.0', '"multiplier": NaN')
    path.write_text(text)
    with pytest.raises(ValueError, match="non-finite"):
        repair.load_definition(path, verify_artifacts=False, verify_source=False)


def test_definition_document_is_detached_from_caller() -> None:
    definition = _definition()
    validated = repair.validate_definition_document(definition)
    definition["source"]["revision"] = "f" * 40
    assert validated["source"]["revision"] == "a" * 40
    assert validated == copy.deepcopy(validated)


def _paired_row(
    pair_id: str,
    semantic_sha256: str,
    *,
    instruction: str,
    answer: str,
) -> dict[str, str]:
    return {
        "pair_id": pair_id,
        "semantic_ir_sha256": semantic_sha256,
        "instruction": instruction,
        "response": f"<think>derive {pair_id}</think>{answer}",
    }


def _row_sha256(row: dict[str, str]) -> str:
    payload = json.dumps(
        row,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _pair_manifest(
    canonical_rows: list[dict[str, str]],
    diverse_rows: list[dict[str, str]],
    *,
    canonical_sha256: str = "1" * 64,
    diverse_sha256: str = "2" * 64,
    shifted_supervised_tokens: int = 32,
) -> dict[str, object]:
    return {
        "schema_version": 1,
        "kind": "reasoning_exit_interface_pair_manifest",
        "canonical_jsonl_sha256": canonical_sha256,
        "diverse_interface_jsonl_sha256": diverse_sha256,
        "row_count": len(canonical_rows),
        "shifted_supervised_tokens": shifted_supervised_tokens,
        "pairs": [
            {
                "pair_id": canonical["pair_id"],
                "semantic_ir_sha256": canonical["semantic_ir_sha256"],
                "canonical_row_sha256": _row_sha256(canonical),
                "diverse_interface_row_sha256": _row_sha256(diverse),
            }
            for canonical, diverse in zip(canonical_rows, diverse_rows)
        ],
    }


def test_pair_manifest_binds_ordered_semantic_pairs() -> None:
    semantic = "d" * 64
    canonical = [
        _paired_row(
            "pair-001",
            semantic,
            instruction="int f(int x)",
            answer="int f(int x){return x;}",
        )
    ]
    diverse = [
        _paired_row(
            "pair-001",
            semantic,
            instruction="bool g(size_t n)",
            answer="bool g(size_t n){return n!=0;}",
        )
    ]
    manifest = _pair_manifest(canonical, diverse)
    assert repair.validate_pair_manifest_document(
        manifest,
        canonical_rows=canonical,
        diverse_rows=diverse,
        canonical_jsonl_sha256="1" * 64,
        diverse_jsonl_sha256="2" * 64,
        shifted_supervised_tokens=32,
    ) == manifest


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (
            lambda manifest, _canonical, _diverse: manifest.update(
                {"row_count": 2}
            ),
            "row_count",
        ),
        (
            lambda _manifest, _canonical, diverse: diverse[0].update(
                {"semantic_ir_sha256": "e" * 64}
            ),
            "semantic_ir_sha256",
        ),
        (
            lambda manifest, _canonical, _diverse: manifest["pairs"][0].update(
                {"canonical_row_sha256": "f" * 64}
            ),
            "canonical_row_sha256",
        ),
        (
            lambda manifest, _canonical, _diverse: manifest.update(
                {"extra": True}
            ),
            "pair manifest keys",
        ),
    ],
)
def test_pair_manifest_fails_closed(mutation, message: str) -> None:
    semantic = "d" * 64
    canonical = [
        _paired_row("pair-001", semantic, instruction="canonical", answer="int f(void){return 1;}")
    ]
    diverse = [
        _paired_row("pair-001", semantic, instruction="diverse", answer="int g(void){return 1;}")
    ]
    manifest = _pair_manifest(canonical, diverse)
    mutation(manifest, canonical, diverse)
    with pytest.raises(ValueError, match=message):
        repair.validate_pair_manifest_document(
            manifest,
            canonical_rows=canonical,
            diverse_rows=diverse,
            canonical_jsonl_sha256="1" * 64,
            diverse_jsonl_sha256="2" * 64,
            shifted_supervised_tokens=32,
        )


class _WhitespaceTokenizer:
    eos_id = 2

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(range(len(text.split())))


def test_shifted_supervised_tokens_matches_trainer_label_shift() -> None:
    rows = [
        _paired_row(
            "pair-001",
            "d" * 64,
            instruction="implement now",
            answer="int f(void) { return 1; }",
        )
    ]
    full_tokens = len(
        _WhitespaceTokenizer.encode(
            f"{rows[0]['instruction']}\n{rows[0]['response']}"
        )
    )
    prompt_tokens = len(_WhitespaceTokenizer.encode("implement now\n"))
    expected = full_tokens + 1 - max(prompt_tokens, 1)
    assert repair.shifted_supervised_token_count(
        rows,
        tokenizer=_WhitespaceTokenizer(),
        seq_len=64,
        label="paired corpus",
    ) == expected


def test_shifted_supervised_tokens_rejects_truncation_and_empty_answer() -> None:
    row = _paired_row(
        "pair-001",
        "d" * 64,
        instruction="implement now",
        answer="int f(void) { return 1; }",
    )
    with pytest.raises(ValueError, match="would truncate"):
        repair.shifted_supervised_token_count(
            [row], tokenizer=_WhitespaceTokenizer(), seq_len=2, label="corpus"
        )
    row["response"] = "<think>derive</think>   "
    with pytest.raises(ValueError, match="nonempty answer"):
        repair.shifted_supervised_token_count(
            [row], tokenizer=_WhitespaceTokenizer(), seq_len=64, label="corpus"
        )


def _real_binding(path: Path) -> dict[str, object]:
    payload = path.read_bytes()
    return {
        "path": path.name,
        "byte_length": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }


def _semantic_source_fixture(
    tokenizer: ReasoningTokenizer, seq_len: int
) -> dict[str, object]:
    source = paired_data.synthetic_pilot_semantic_source(
        source_id="ab-deep-artifact-fixture-v1"
    )
    canonical, diverse = paired_data.materialized_rows(source)

    def totals(rows: list[dict[str, object]]) -> dict[int, tuple[str, int]]:
        base_total = repair.shifted_supervised_token_count(
            rows,
            tokenizer=tokenizer,
            seq_len=seq_len,
            label="balanced fixture base",
        )
        instruction = str(rows[-1]["instruction"])
        response = str(rows[-1]["response"])
        prompt_tokens = len(tokenizer.encode(f"{instruction}\n"))
        base_full_tokens = len(tokenizer.encode(f"{instruction}\n{response}"))
        base_shifted = base_full_tokens + 1 - max(prompt_tokens, 1)
        fixed_total = base_total - base_shifted
        result = {}
        for filler in (
            " q",
            " value",
            " input",
            " directly",
            " bounded",
            " result",
            " x",
            " 0",
        ):
            for units in range(1025):
                candidate_response = response.replace(
                    "</think>", f"{filler * units}</think>", 1
                )
                full_tokens = len(
                    tokenizer.encode(f"{instruction}\n{candidate_response}")
                )
                if full_tokens > seq_len - 1:
                    break
                total = fixed_total + full_tokens + 1 - max(prompt_tokens, 1)
                result.setdefault(total, (filler, units))
        return result

    canonical_totals = totals(canonical)
    diverse_totals = totals(diverse)
    common = sorted(set(canonical_totals) & set(diverse_totals))
    if not common:
        raise AssertionError("fixture tokenizer has no bounded exact token balance")
    target = common[0]
    canonical_filler, canonical_units = canonical_totals[target]
    diverse_filler, diverse_units = diverse_totals[target]
    source["rows"][-1]["canonical"]["reasoning"] += (
        canonical_filler * canonical_units
    )
    source["rows"][-1]["diverse_interface"]["reasoning"] += (
        diverse_filler * diverse_units
    )
    return paired_data.validate_semantic_source_document(source)


def _external_packet_fixture(
    prefix: str, count: int, *, sealed: bool = False
) -> dict[str, object]:
    entries = []
    for index in range(count):
        symbol = f"{prefix}_external_{index}"
        if sealed:
            code = f"int {symbol}(int value) {{ return value - {index + 17}; }}"
            expected = -(index + 17)
        else:
            code = f"int {symbol}(int value) {{ return value + {index + 17}; }}"
            expected = index + 17
        entries.append({
            "case_id": f"{prefix}-case-{index}",
            "upstream_task_id": f"{prefix}/task/{index}",
            "function": symbol,
            "source_vectors_sha256": hashlib.sha256(
                f"{prefix}-vectors-{index}".encode()
            ).hexdigest(),
            "quadruplet": {
                "instruction": f"Implement int {symbol}(int value) for {prefix}.",
                "reasoning": "Return the packet fixture value.",
                "code": code,
                "testbench": (
                    "#include <assert.h>\n"
                    f"int {symbol}(int value);\n"
                    f"int main(void) {{ assert({symbol}(0) == {expected}); return 0; }}\n"
                ),
            },
        })
    packet: dict[str, object] = {"case_count": count, "entries": entries}
    if sealed:
        packet.update({
            "sealed_before_treatment": True,
            "disjoint_from_external_v1": True,
            "disjoint_from_training": True,
            "selection_revision": "b" * 40,
        })
    return packet


def _strong_admission(*_args, **_kwargs) -> dict[str, object]:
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


class _ContainerVerifier:
    container_mode = True


def test_deep_artifact_verification_uses_certificate_revision_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_jsonl = tmp_path / "base.jsonl"
    base_row = {
        "instruction": "Implement int base_seed(int value).",
        "response": (
            "<think>Preserve zero explicitly, then return every other input.</think>"
            "int base_seed(int value) { if (value == 0) { return 0; } "
            "return value; }"
        ),
    }
    base_jsonl.write_text(json.dumps(base_row) + "\n", encoding="utf-8")
    tokenizer_path = tmp_path / "tokenizer.json"
    train_canonical_bundle(
        [str(base_jsonl)], str(tokenizer_path), vocab_size=300
    )
    tokenizer_manifest = Path(f"{tokenizer_path}.manifest.json")
    tokenizer = ReasoningTokenizer.load(tokenizer_path)

    architecture = {
        "d_model": 32,
        "num_heads": 4,
        "n_layers": 1,
        "n_kv_heads": 4,
        "seq_len": 2048,
        "rope_theta": 10000.0,
        "d_ff": 64,
        "use_mla": False,
        "use_moe": False,
        "num_experts": 0,
        "moe_top_k": 2,
        "moe_aux_coef": 0.01,
    }
    checkpoint = tmp_path / "base.pt"
    model = TinyLanguageModel(vocab_size=tokenizer.vocab_size, **architecture)
    torch.save(model.state_dict(), checkpoint)
    save_metadata_sidecar(
        checkpoint,
        {
            **architecture,
            "jsonl_sha256": sha256_file(base_jsonl),
            "tokenizer_sha256": sha256_file(tokenizer_path),
            "tokenizer_manifest_sha256": sha256_file(tokenizer_manifest),
            "reasoning_format": "think-v1",
        },
    )
    sidecar = Path(training_state_path(checkpoint))

    legacy_path = tmp_path / "legacy.jsonl"
    legacy_rows = [
        {
            "instruction": f"legacy instruction {index}",
            "response": f"legacy response {index}",
        }
        for index in range(7000)
    ]
    legacy_path.write_bytes(paired_data.canonical_jsonl_bytes(legacy_rows))
    legacy_sha = sha256_file(legacy_path)
    monkeypatch.setattr(repair, "LEGACY_SCALE7000_CORPUS_SHA256", legacy_sha)

    external_v1 = tmp_path / "external-v1.json"
    fresh_external = tmp_path / "external-v2.json"
    external_v1_document = _external_packet_fixture("v1", 16)
    fresh_external_document = _external_packet_fixture("fresh", 2, sealed=True)
    external_v1.write_bytes(
        paired_data.canonical_document_bytes(external_v1_document)
    )
    fresh_external.write_bytes(
        paired_data.canonical_document_bytes(fresh_external_document)
    )
    monkeypatch.setattr(
        repair,
        "EXTERNAL_V1_CERTIFICATE_SHA256",
        sha256_file(external_v1),
    )

    semantic_source_document = _semantic_source_fixture(
        tokenizer, architecture["seq_len"]
    )
    semantic_source_path = tmp_path / "semantic-source.json"
    semantic_source_path.write_bytes(
        paired_data.canonical_document_bytes(semantic_source_document)
    )
    repo_root = Path(__file__).resolve().parents[2]
    artifacts = paired_data.build_paired_data_artifacts(
        semantic_source_document,
        semantic_source_sha256=sha256_file(semantic_source_path),
        source_revision="a" * 40,
        source_closure=paired_data.paired_source_closure(repo_root),
        tokenizer=tokenizer,
        tokenizer_sha256=sha256_file(tokenizer_path),
        seq_len=architecture["seq_len"],
        verifier=_ContainerVerifier(),
        verifier_descriptor={
            "container_mode": True,
            "unsafe_host_verifier": False,
            "admission_contract": "admit_c_quad_current",
            "image_id": f"sha256:{'f' * 64}",
            "gcc_version": "gcc (GCC) 13.3.0",
        },
        legacy_rows=legacy_rows,
        legacy_sha256=legacy_sha,
        base_training_rows=[base_row],
        base_training_sha256=sha256_file(base_jsonl),
        external_v1_certificate=external_v1_document,
        external_v1_sha256=sha256_file(external_v1),
        fresh_external_certificate=fresh_external_document,
        fresh_external_sha256=sha256_file(fresh_external),
        admission_fn=_strong_admission,
        repo_root=repo_root,
    )
    canonical_path = tmp_path / "canonical.jsonl"
    diverse_path = tmp_path / "diverse.jsonl"
    pair_manifest_path = tmp_path / "pairs.json"
    paired_certificate_path = tmp_path / "paired-data.cert.json"
    canonical_path.write_bytes(artifacts["bytes"]["canonical_jsonl"])
    diverse_path.write_bytes(artifacts["bytes"]["diverse_interface_jsonl"])
    pair_manifest_path.write_bytes(artifacts["bytes"]["pair_manifest"])
    paired_certificate_path.write_bytes(artifacts["bytes"]["certificate"])
    token_total = artifacts["pair_manifest"]["shifted_supervised_tokens"]

    holdout = tmp_path / "holdout.json"
    holdout.write_bytes(
        (
            repo_root
            / "docs/reports/capability_holdout_v2_20260808/strict_c.cert.json"
        ).read_bytes()
    )

    definition = _definition()
    definition["base"].update(
        {
            "checkpoint": _real_binding(checkpoint),
            "sidecar": _real_binding(sidecar),
            "tokenizer": _real_binding(tokenizer_path),
            "training_jsonl": _real_binding(base_jsonl),
            "tokenizer_manifest": _real_binding(tokenizer_manifest),
            "architecture": architecture,
        }
    )
    definition["datasets"]["canonical"].update(
        {
            "jsonl": _real_binding(canonical_path),
            "row_count": len(paired_data.PROTOTYPE_PROFILES),
            "shifted_supervised_tokens": token_total,
        }
    )
    definition["datasets"]["diverse_interface"].update(
        {
            "jsonl": _real_binding(diverse_path),
            "row_count": len(paired_data.PROTOTYPE_PROFILES),
            "shifted_supervised_tokens": token_total,
        }
    )
    definition["datasets"]["semantic_source"] = _real_binding(
        semantic_source_path
    )
    definition["datasets"]["pair_manifest"] = _real_binding(pair_manifest_path)
    definition["datasets"]["paired_data_certificate"] = _real_binding(
        paired_certificate_path
    )
    definition["datasets"]["legacy_exclusion"].update(
        _real_binding(legacy_path)
    )
    definition["experiment"]["training"][
        "shifted_supervised_tokens_per_arm"
    ] = token_total
    definition["evaluation"]["external_v1"]["certificate"] = _real_binding(
        external_v1
    )
    definition["evaluation"]["fresh_external"]["certificate"] = _real_binding(
        fresh_external
    )
    definition["evaluation"]["protected_holdout"]["manifest"] = _real_binding(
        holdout
    )
    definition["source"]["revision"] = "c" * 40

    validated = repair.validate_definition_document(definition)
    monkeypatch.setattr(
        repair,
        "_verify_certificate_source_lineage",
        lambda *_args, **_kwargs: None,
    )
    drifted_files = {"current-only.py": "f" * 64}
    monkeypatch.setattr(
        paired_data,
        "paired_source_closure",
        lambda _root: {
            "profile": paired_data.SOURCE_CLOSURE_PROFILE,
            "files": drifted_files,
            "aggregate_sha256": paired_data.canonical_sha256(drifted_files),
        },
    )
    repair._verify_artifacts(validated, root=tmp_path)


def test_cli_reports_only_a_verified_definition_summary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    definition = _definition()
    calls: list[tuple[object, object]] = []

    def fake_load(path, *, repo_root=None):
        calls.append((path, repo_root))
        return copy.deepcopy(definition)

    monkeypatch.setattr(repair, "load_definition", fake_load)
    assert repair.main(["definition.json", "--repo-root", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report == {
        "authority": "diagnostic_only",
        "definition_sha256": repair.definition_sha256(definition),
        "kind": "reasoning_exit_interface_ab_definition",
        "source_revision": "a" * 40,
        "verified": True,
    }
    assert calls == [("definition.json", str(tmp_path))]


def test_artifact_set_rejects_cross_label_path_alias(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def fake_verify(_binding, *, label, root=None):
        nonlocal call_count
        call_count += 1
        path_number = 1 if call_count <= 2 else call_count
        return {
            "path": f"/tmp/artifact-{path_number}",
            "byte_length": 1,
            "sha256": f"{call_count:064x}",
            "device": 1,
            "inode": call_count,
        }

    monkeypatch.setattr(repair, "verify_file_binding", fake_verify)
    with pytest.raises(ValueError, match="artifact path alias"):
        repair._verify_all_artifact_bindings(_definition(), root=Path("/tmp"))


def test_source_state_requires_stable_exact_clean_git_revision(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    tracked = tmp_path / "tracked.txt"
    tracked.write_text("clean\n", encoding="utf-8")
    subprocess.run(["git", "add", "tracked.txt"], cwd=tmp_path, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            "fixture",
        ],
        cwd=tmp_path,
        check=True,
    )
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True
    ).strip()
    repair._verify_source_state(
        {"revision": revision, "clean": True}, repo_root=tmp_path
    )
    with pytest.raises(ValueError, match="current HEAD"):
        repair._verify_source_state(
            {"revision": "f" * 40, "clean": True}, repo_root=tmp_path
        )
    tracked.write_text("dirty\n", encoding="utf-8")
    with pytest.raises(ValueError, match="worktree is dirty"):
        repair._verify_source_state(
            {"revision": revision, "clean": True}, repo_root=tmp_path
        )


def _commit_fixture(repo: Path, message: str) -> str:
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            message,
        ],
        cwd=repo,
        check=True,
    )
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()


def test_certificate_source_lineage_accepts_ancestor_blob_parity(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    generator = tmp_path / "generator.py"
    generator.write_text("SOURCE = 'sealed'\n", encoding="utf-8")
    materialization_revision = _commit_fixture(tmp_path, "materialization")
    (tmp_path / "artifact.json").write_text("{}\n", encoding="utf-8")
    definition_revision = _commit_fixture(tmp_path, "publication")
    repair._verify_certificate_source_lineage(
        {
            "source_revision": materialization_revision,
            "generator_closure": {
                "files": {
                    "generator.py": hashlib.sha256(generator.read_bytes()).hexdigest()
                }
            },
        },
        definition_revision=definition_revision,
        repo_root=tmp_path,
    )


def test_certificate_source_lineage_rejects_nonancestor_or_blob_drift(
    tmp_path: Path,
) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    generator = tmp_path / "generator.py"
    generator.write_text("SOURCE = 'sealed'\n", encoding="utf-8")
    root_revision = _commit_fixture(tmp_path, "root")
    subprocess.run(
        ["git", "checkout", "-q", "-b", "materialization"],
        cwd=tmp_path,
        check=True,
    )
    generator.write_text("SOURCE = 'materialized'\n", encoding="utf-8")
    materialization_revision = _commit_fixture(tmp_path, "materialization")
    materialization_sha = hashlib.sha256(generator.read_bytes()).hexdigest()
    subprocess.run(
        ["git", "checkout", "-q", "-b", "publication", root_revision],
        cwd=tmp_path,
        check=True,
    )
    (tmp_path / "artifact.json").write_text("{}\n", encoding="utf-8")
    definition_revision = _commit_fixture(tmp_path, "publication")
    source = {
        "source_revision": materialization_revision,
        "generator_closure": {"files": {"generator.py": materialization_sha}},
    }
    with pytest.raises(ValueError, match="not an ancestor"):
        repair._verify_certificate_source_lineage(
            source,
            definition_revision=definition_revision,
            repo_root=tmp_path,
        )

    subprocess.run(
        ["git", "checkout", "-q", "materialization"],
        cwd=tmp_path,
        check=True,
    )
    drifted = copy.deepcopy(source)
    drifted["generator_closure"]["files"]["generator.py"] = "0" * 64
    with pytest.raises(ValueError, match="differs from Git"):
        repair._verify_certificate_source_lineage(
            drifted,
            definition_revision=materialization_revision,
            repo_root=tmp_path,
        )
