"""Tests for the reproducible non-authoritative decoder-gap census."""

from __future__ import annotations

import gc
import gzip
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest

from strict_c_pipeline.src.verification import forward_edge_disassembly as decoder


SCRIPT = (
    Path(__file__).parents[1]
    / "audits"
    / "forward_edge_decoder_gap_census.py"
)
SPEC = importlib.util.spec_from_file_location(
    "forward_edge_decoder_gap_census", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
CENSUS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CENSUS)


def test_strict_json_rejects_duplicate_nonfinite_and_nonobject_inputs() -> None:
    assert CENSUS._strict_json_object(
        b'{"profile":"confined-eager"}', label="capture"
    ) == {"profile": "confined-eager"}
    for encoded in (
        b'{"profile":"eager","profile":"confined-eager"}',
        b'{"value":NaN}',
        b'[]',
    ):
        with pytest.raises(CENSUS.DecoderGapCensusError):
            CENSUS._strict_json_object(encoded, label="capture")


def _confined_policy_outer(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    del monkeypatch
    policy = CENSUS.fixture_probe._load_profile_pre_root_syscall_policy(
        "confined-eager"
    )
    expected = CENSUS._expected_confined_static_lineage(policy)
    root = {
        "tid": 7,
        "rip": policy.metadata["root_entry_rip"],
        "rsp": 0x5000,
        "ssp": 0x6000,
    }
    protected = {
        "tid": 7,
        "rip": policy.metadata["protected_start_rip"],
        "rsp": 0x5000 - 312,
        "ssp": 0x6000 - 40,
    }
    clear = {
        "tid": 7,
        "rip": protected["rip"] + 25,
        "rsp": protected["rsp"] + 8,
        "ssp": protected["ssp"] + 8,
    }
    outer: dict[str, object] = {
        key: expected[key] for key in CENSUS._CONFINED_STATIC_LINEAGE_FIELDS
    }
    outer.update({
        "container_image": expected["container_image"],
        "loader_profile": "confined-eager",
        "plan_sha256": "e" * 64,
        "pre_root_syscall_policy_sha256": policy.policy_sha256,
        "pre_root_syscall_policy_loaded_before_trace": True,
        "pre_root_syscall_policy_matches_observation": True,
        "pre_root_syscall_policy_match_sha256": "0" * 64,
        "committed_runtime_policy_lineage": (
            CENSUS.fixture_probe._confined_runtime_policy_lineage()
        ),
        "pre_root_history_capture": {
            "raw_transcript_sha256": "c" * 64,
        },
    })
    calibration: dict[str, object] = {
        "schema": "forward-edge-startup-syscall-calibration-v2",
        "backend": "linux-ptrace-pre-root-and-zero-phase-syscalls-x86_64-v2",
        "audit_arch": policy.metadata["audit_arch"],
        "outer_seccomp_profile": policy.metadata["outer_seccomp_profile"],
        "ptrace_options": policy.metadata["ptrace_options"],
        "trace_tag": policy.metadata["trace_tag"],
        "complete_decoder_graph": False,
        "live_collector_provenance_bound": False,
        "gap_free_history": False,
        "confinement_complete": False,
        "current_run_pre_root_policy_match_bound": False,
        "root_to_protected_zero_syscall_phase_bound": False,
        "verifier_authority": False,
        "rollout_authority": False,
        "endpoint_object_seals_match": True,
        "pre_root_normalized_syscall_sites_bound": True,
        "protected_no_syscall_window_live_observed": True,
        "root_to_protected_zero_syscall_observed": True,
        "trace_visibility_complete": True,
        "non_authoritative": True,
        "pre_root_returning_syscall_count": policy.metadata[
            "pre_root_returning_syscall_count"
        ],
        "root_to_protected_returning_syscall_count": 0,
        "root_to_protected_normalized_rows": [],
        "pre_root_normalized_rows": [
            rule.observation_payload() for rule in policy.rules
        ],
        "pre_root_normalized_sequence_sha256": policy.metadata[
            "normalized_sequence_sha256"
        ],
        "root_to_protected_normalized_sequence_sha256": (
            CENSUS._EMPTY_CANONICAL_ROWS_SHA256
        ),
        "raw_transcript_sha256": "c" * 64,
        "root_marker": root,
        "protected_start_marker": protected,
        "protected_clear_marker": clear,
    }
    phase_contract = {
        "audit_arch": policy.metadata["audit_arch"],
        "candidate_seccomp_filters": policy.metadata[
            "seccomp_filter_transition"
        ][2],
        "elf_sha256": outer["elf_sha256"],
        "launcher_sha256": outer["launcher_sha256"],
        "object_policy_sha256": outer["live_object_policy_sha256"],
        "ordered_startup_policy_sha256": outer[
            "ordered_startup_policy_sha256"
        ],
        "outer_seccomp_profile": (
            "docker-unconfined+self-installed-allow-all-v1"
        ),
        "phase_fsm": "pre-before-root-post-before-protected-v1",
        "plan_sha256": outer["plan_sha256"],
        "pre_root_normalized_sequence_sha256": calibration[
            "pre_root_normalized_sequence_sha256"
        ],
        "pre_root_returning_syscall_count": policy.metadata[
            "pre_root_returning_syscall_count"
        ],
        "protected_clear_marker": clear,
        "protected_start_marker": protected,
        "ptrace_options": policy.metadata["ptrace_options"],
        "root_marker": root,
        "root_to_protected_normalized_sequence_sha256": calibration[
            "root_to_protected_normalized_sequence_sha256"
        ],
        "root_to_protected_returning_syscall_count": 0,
        "supervisor_seccomp_filters": policy.metadata[
            "seccomp_filter_transition"
        ][1],
        "trace_tag": policy.metadata["trace_tag"],
        "trace_visibility_complete": True,
    }
    phase_sha256 = CENSUS.hashlib.sha256(
        b"c-models-startup-syscall-phase-observation-v2\0"
        + CENSUS._canonical_json_bytes(phase_contract)
    ).hexdigest()
    calibration["phase_contract_sha256"] = phase_sha256
    calibration["root_to_protected_zero_syscall_observation_sha256"] = (
        CENSUS.hashlib.sha256(
            b"c-models-root-to-protected-zero-syscall-observation-v1\0"
            + phase_sha256.encode("ascii")
        ).hexdigest()
    )
    outer["pre_root_syscall_policy_match_sha256"] = policy.compare_observation(
        calibration["pre_root_normalized_rows"],
        calibration["pre_root_normalized_sequence_sha256"],
        raw_transcript_sha256=calibration["raw_transcript_sha256"],
        phase_contract_sha256=phase_sha256,
    )
    outer["startup_syscall_calibration"] = calibration
    return outer


def test_confined_policy_match_replays_phase_and_static_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = _confined_policy_outer(monkeypatch)
    baseline = CENSUS._require_confined_policy_match(outer, label="source")
    assert baseline["container_image"] == outer["container_image"]

    for field in CENSUS._CONFINED_STATIC_LINEAGE_FIELDS:
        mutated = json.loads(json.dumps(outer))
        mutated[field] = "0" * 64
        with pytest.raises(CENSUS.DecoderGapCensusError):
            CENSUS._require_confined_policy_match(mutated, label="source")

    for field, value in (
        ("pre_root_syscall_policy_loaded_before_trace", False),
        ("pre_root_syscall_policy_matches_observation", False),
        ("pre_root_syscall_policy_match_sha256", "0" * 64),
    ):
        mutated = json.loads(json.dumps(outer))
        mutated[field] = value
        with pytest.raises(CENSUS.DecoderGapCensusError, match="policy"):
            CENSUS._require_confined_policy_match(mutated, label="source")

    mutated = json.loads(json.dumps(outer))
    mutated["startup_syscall_calibration"]["root_marker"]["rsp"] += 8
    with pytest.raises(CENSUS.DecoderGapCensusError, match="markers"):
        CENSUS._require_confined_policy_match(mutated, label="source")


def test_confined_policy_match_accepts_validated_compact_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = _confined_policy_outer(monkeypatch)
    history_metadata = outer.pop("pre_root_history_capture")
    compact = {
        "schema": "fixture",
        "capture_metadata": history_metadata,
    }
    outer["pre_root_history_site_graph"] = compact
    observed: list[object] = []
    monkeypatch.setattr(
        CENSUS,
        "validate_pre_root_history_site_graph",
        lambda value: observed.append(value),
    )

    baseline = CENSUS._require_confined_policy_match(outer, label="source")

    assert baseline["container_image"] == outer["container_image"]
    assert observed == [compact]


@pytest.mark.parametrize(
    "carrier_label",
    ("history capture", "coverage capture", "replay carrier", "evidence carrier"),
)
def test_every_confined_carrier_rejects_every_phase_or_lineage_mutation(
    carrier_label: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = _confined_policy_outer(monkeypatch)
    calibration_mutations = {
        "audit_arch": 0,
        "outer_seccomp_profile": "different",
        "ptrace_options": 0,
        "trace_tag": 0,
        "trace_visibility_complete": False,
        "pre_root_normalized_sequence_sha256": "0" * 64,
        "root_to_protected_normalized_sequence_sha256": "0" * 64,
        "root_to_protected_returning_syscall_count": 1,
        "root_to_protected_normalized_rows": [{}],
    }
    for field, value in calibration_mutations.items():
        mutated = json.loads(json.dumps(outer))
        mutated["startup_syscall_calibration"][field] = value
        with pytest.raises(CENSUS.DecoderGapCensusError):
            CENSUS._require_confined_policy_match(
                mutated, label=carrier_label
            )
    for field in (*CENSUS._CONFINED_STATIC_LINEAGE_FIELDS, "container_image"):
        mutated = json.loads(json.dumps(outer))
        mutated[field] = (
            "sha256:" + "0" * 64 if field == "container_image" else "0" * 64
        )
        with pytest.raises(CENSUS.DecoderGapCensusError):
            CENSUS._require_confined_policy_match(
                mutated, label=carrier_label
            )


@pytest.mark.parametrize(
    "metadata_field,mutated_value",
    (
        ("audit_arch", 0),
        ("outer_seccomp_profile", "different"),
        ("ptrace_options", 0),
        ("trace_tag", 0),
        ("seccomp_filter_transition", (0, 1, 3)),
    ),
)
def test_confined_policy_rejects_mutated_phase_metadata(
    metadata_field: str,
    mutated_value: object,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    outer = _confined_policy_outer(monkeypatch)
    real_policy = CENSUS.fixture_probe._load_profile_pre_root_syscall_policy(
        "confined-eager"
    )
    proxy = SimpleNamespace(
        metadata={**real_policy.metadata, metadata_field: mutated_value},
        policy_sha256=real_policy.policy_sha256,
        compare_observation=real_policy.compare_observation,
    )
    monkeypatch.setattr(
        CENSUS.fixture_probe,
        "_load_profile_pre_root_syscall_policy",
        lambda profile: proxy if profile == "confined-eager" else None,
    )
    with pytest.raises(CENSUS.DecoderGapCensusError):
        CENSUS._require_confined_policy_match(outer, label="source")


def test_indirect_capture_plan_digests_stay_out_of_r13_summary() -> None:
    common = {
        "digest": lambda: "a" * 64,
        "evidence_carrier_sha256": "b" * 64,
        "history_normalized_sequence_sha256": "c" * 64,
        "history_raw_transcript_sha256": "d" * 64,
        "history_row_count": 3,
        "registry_sha256": "e" * 64,
        "route_occurrence_count": 1,
    }
    r13 = SimpleNamespace(
        **common,
        r13_chain_sha256="f" * 64,
        r13_history_bound=True,
        r13_occurrence_count=1,
        r13_path_ids=(0,),
        route_observations_sha256="1" * 64,
        runtime_r13_values_observed=True,
    )
    indirect = SimpleNamespace(
        **common,
        capture_path_binding_sha256="2" * 64,
        capture_registry_sha256="3" * 64,
        capture_site_graph_sha256="4" * 64,
        exact_operand_values_bound=True,
        indirect_path_ids=(0,),
        indirect_site_ids=(0,),
        indirect_target_history_bound=True,
        memory_operand_occurrence_count=0,
        normalized_observations_sha256="5" * 64,
        register_operand_occurrence_count=1,
        runtime_operand_values_observed=True,
    )

    r13_summary = CENSUS._r13_binding_summary(r13)
    indirect_summary = CENSUS._indirect_binding_summary(indirect)

    assert "capture_registry_sha256" not in r13_summary
    assert "registry_coverage_complete" not in r13_summary
    assert "registry_coverage_complete" not in indirect_summary
    assert indirect_summary["capture_path_binding_sha256"] == "2" * 64
    assert indirect_summary["capture_registry_sha256"] == "3" * 64
    assert indirect_summary["capture_site_graph_sha256"] == "4" * 64


def _site(site_id: int, address: int) -> list[object]:
    return [site_id, 0, address, address, "90", "0" * 64]


def _transition(
    source: int,
    target: int,
    stop_class: str = "branch",
    *,
    rsp: list[object] | None = None,
) -> list[object]:
    return [
        source,
        target,
        1,
        stop_class,
        2,
        False,
        rsp or ["f", 0],
        ["f", 0],
    ]


def _raw(address: int, raw_bytes: bytes, mnemonic: str, operands: str = ""):
    return decoder._RawInstruction(
        address,
        raw_bytes,
        mnemonic,
        operands,
    )


def test_structural_census_deduplicates_observation_variants_and_counts_gaps() -> None:
    graph = {
        "sites": [
            _site(0, 0x1000),
            _site(1, 0x1010),
            _site(2, 0x2000),
            _site(3, 0x2010),
            _site(4, 0x3000),
        ],
        "transitions": [
            _transition(0, 1),
            _transition(0, 1, rsp=["u"]),
            _transition(2, 3),
            _transition(4, 4, "counted_loop"),
        ],
    }
    instructions = {
        0: {
            0x1000: _raw(0x1000, b"\x90", "nop"),
            0x1001: _raw(0x1001, b"\xeb\x0d", "jmp", "1010"),
            0x2000: _raw(0x2000, b"\xd9\xee", "fldz"),
            0x3000: _raw(0x3000, b"\x90", "nop"),
        },
    }

    coverage: dict[int, set[tuple[int, int]]] = {}
    result = CENSUS.classify_structural_paths(
        graph,
        instructions,
        coverage=coverage,
    )

    assert result["structural_transition_shape_count"] == 3
    assert result["decoder_gap_count"] == 1
    assert result["decoder_gap_signature_count"] == 1
    assert result["decoder_gaps"][0]["mnemonic"] == "fldz"
    assert result["outcomes"] == {
        "counted_unresolved": 1,
        "jump_direct": 1,
    }
    assert result["maximum_successful_path_instructions"] == 2
    assert result["maximum_successful_path_bytes"] == 3
    assert coverage == {
        0: {
            (0x1000, 0x1001),
            (0x1001, 0x1003),
            (0x2000, 0x2002),
        }
    }


def test_coverage_spans_merge_only_adjacent_instructions() -> None:
    spans = CENSUS._coverage_spans(
        {
            0: {(0x1000, 0x1001), (0x1001, 0x1003), (0x1010, 0x1011)},
            1: {(0x2000, 0x2002)},
        },
        2,
    )

    assert spans == (
        (decoder.ExactSpan(0x1000, 0x1003), decoder.ExactSpan(0x1010, 0x1011)),
        (decoder.ExactSpan(0x2000, 0x2002),),
    )


def test_structural_census_reports_direct_target_and_stop_class_mismatches() -> None:
    graph = {
        "sites": [_site(0, 0x1000), _site(1, 0x1010)],
        "transitions": [
            _transition(0, 1),
            _transition(1, 1, "syscall"),
        ],
    }
    instructions = {
        0: {
            0x1000: _raw(0x1000, b"\xeb\x00", "jmp", "1002"),
            0x1010: _raw(0x1010, b"\xc3", "ret"),
        },
    }

    result = CENSUS.classify_structural_paths(graph, instructions)

    assert result["outcomes"] == {
        "stop_class_mismatch_unresolved": 1,
        "target_mismatch_unresolved": 1,
    }
    assert result["unresolved_examples"]["target_mismatch_unresolved"][0] == {
        "cursor": 0x1000,
        "decoded_kind": "jump_direct",
        "direct_target": 0x1002,
        "fallthrough": None,
        "source": [0, 0x1000],
        "source_site_id": 0,
        "step": 1,
        "stop_class": "branch",
        "target": [0, 0x1010],
        "target_site_id": 1,
    }


def test_structural_census_rejects_malformed_tables() -> None:
    with pytest.raises(CENSUS.DecoderGapCensusError, match="site table"):
        CENSUS.classify_structural_paths({"transitions": []}, {})
    with pytest.raises(CENSUS.DecoderGapCensusError, match="transition"):
        CENSUS.classify_structural_paths(
            {"sites": [_site(0, 0x1000)], "transitions": [[0]]},
            {0: {}},
        )


def test_cli_defaults_and_timeout_contract() -> None:
    args = CENSUS.parse_args([])
    assert args.capture == CENSUS.DEFAULT_CAPTURE
    assert args.capture_sha256 is None
    assert args.coverage_capture == []
    assert args.coverage_capture_sha256 == []
    assert args.timeout == 120.0
    assert args.bind_runner_paths is False
    assert args.capture_transform_inputs is False
    assert args.capture_return_words is False
    assert args.capture_r13_evolution is False
    assert args.capture_counted_evolution is False
    assert args.capture_indirect_targets is False
    assert args.live_timeout == 180.0
    assert args.transform_capture_output is None
    assert args.transform_capture_input is None
    assert args.transform_capture_sha256 is None
    with pytest.raises(ValueError, match=r"\[15, 600\]"):
        CENSUS.run_census(CENSUS.DEFAULT_CAPTURE, timeout=True)
    with pytest.raises(ValueError, match=r"\[15, 600\]"):
        CENSUS.run_census(CENSUS.DEFAULT_CAPTURE, timeout=601.0)
    with pytest.raises(ValueError, match="requires runner path binding"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            capture_transform_inputs=True,
        )
    with pytest.raises(ValueError, match="coverage captures require"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            coverage_captures=(Path("other.json.gz"),),
        )
    with pytest.raises(ValueError, match="distinct exact paths"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            bind_runner_paths=True,
            coverage_captures=(CENSUS.DEFAULT_CAPTURE,),
        )
    with pytest.raises(ValueError, match="out-of-band lowercase SHA-256s"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            bind_runner_paths=True,
            coverage_captures=(Path("other.json.gz"),),
        )
    with pytest.raises(ValueError, match="requires an output path"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            capture_sha256="a" * 64,
            coverage_captures=(Path("other.json.gz"),),
            coverage_capture_sha256s=("b" * 64,),
            bind_runner_paths=True,
            capture_transform_inputs=True,
        )
    with pytest.raises(ValueError, match="requires live capture"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            transform_capture_output=Path("capture.json.gz"),
        )
    with pytest.raises(ValueError, match="replay requires runner path binding"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            transform_capture_input=Path("capture.json.gz"),
        )
    with pytest.raises(ValueError, match="mutually exclusive"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            bind_runner_paths=True,
            capture_transform_inputs=True,
            transform_capture_input=Path("capture.json.gz"),
        )
    with pytest.raises(ValueError, match="requires live transform capture"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            bind_runner_paths=True,
            capture_return_words=True,
            transform_capture_input=Path("capture.json.gz"),
        )
    with pytest.raises(ValueError, match="R13 evolution capture requires"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            capture_r13_evolution=True,
        )
    with pytest.raises(ValueError, match="requires counted evolution"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            capture_indirect_targets=True,
        )
    with pytest.raises(ValueError, match="requires replay"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            transform_capture_sha256="0" * 64,
        )
    with pytest.raises(ValueError, match="requires paired lowercase SHA-256"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            bind_runner_paths=True,
            transform_capture_input=Path("capture.json.gz"),
        )
    with pytest.raises(ValueError, match="consumer must be callable"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            observed_operand_provenance_consumer=object(),
        )
    with pytest.raises(ValueError, match="consumer requires saved replay"):
        CENSUS.run_census(
            CENSUS.DEFAULT_CAPTURE,
            timeout=15.0,
            observed_operand_provenance_consumer=lambda *_args: None,
        )


def test_capture_profiles_and_confined_lineage_are_exact() -> None:
    confined_lineage = CENSUS.fixture_probe._confined_runtime_policy_lineage()
    eager = {"loader_profile": "eager"}
    confined = {
        "loader_profile": "confined-eager",
        "committed_runtime_policy_lineage": confined_lineage,
    }

    assert CENSUS._require_loader_profile(eager, label="source") == "eager"
    assert CENSUS._require_runtime_policy_lineage(
        eager, profile="eager", label="source"
    ) is None
    assert CENSUS._require_loader_profile(
        confined, label="source"
    ) == "confined-eager"
    assert CENSUS._require_runtime_policy_lineage(
        confined, profile="confined-eager", label="source"
    ) == confined_lineage
    assert CENSUS._profile_result_fields("eager", None) == {}
    assert CENSUS._profile_result_fields(
        "confined-eager", confined_lineage
    ) == {
        "loader_profile": "confined-eager",
        "committed_runtime_policy_lineage": confined_lineage,
    }

    with pytest.raises(CENSUS.DecoderGapCensusError, match="profile differs"):
        CENSUS._require_loader_profile(
            confined, label="replay", expected="eager"
        )
    with pytest.raises(CENSUS.DecoderGapCensusError, match="injects confined"):
        CENSUS._require_runtime_policy_lineage(
            confined, profile="eager", label="source"
        )
    forged = dict(confined)
    forged_lineage = dict(confined_lineage)
    forged_lineage["d8i3a_sha256"] = "0" * 64
    forged["committed_runtime_policy_lineage"] = forged_lineage
    with pytest.raises(CENSUS.DecoderGapCensusError, match="lineage differs"):
        CENSUS._require_runtime_policy_lineage(
            forged, profile="confined-eager", label="replay"
        )


def test_every_capture_replay_requires_out_of_band_digest() -> None:
    return_capture = {"pre_root_return_word_capture": {"rows": []}}
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="external capture SHA-256"
    ):
        CENSUS._require_replay_capture_digest(
            return_capture,
            loaded_sha256="a" * 64,
            expected_sha256=None,
        )
    with pytest.raises(CENSUS.DecoderGapCensusError, match="digest differs"):
        CENSUS._require_replay_capture_digest(
            return_capture,
            loaded_sha256="a" * 64,
            expected_sha256="b" * 64,
        )
    CENSUS._require_replay_capture_digest(
        return_capture,
        loaded_sha256="a" * 64,
        expected_sha256="a" * 64,
    )
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="external capture SHA-256"
    ):
        CENSUS._require_replay_capture_digest(
            {"pre_root_transform_input_capture": {}},
            loaded_sha256="a" * 64,
            expected_sha256=None,
        )
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="external capture SHA-256"
    ):
        CENSUS._require_replay_capture_digest(
            {"pre_root_r13_evolution_capture": {}},
            loaded_sha256="a" * 64,
            expected_sha256=None,
        )
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="external capture SHA-256"
    ):
        CENSUS._require_replay_capture_digest(
            {"pre_root_indirect_target_capture": {}},
            loaded_sha256="a" * 64,
            expected_sha256=None,
        )


def test_capture_writer_is_exclusive_and_digest_binds_json(tmp_path: Path) -> None:
    output = tmp_path / "capture.json.gz"
    payload = {"rows": [1, 2], "schema": "fixture"}

    digest = CENSUS._write_capture_exclusive(output, payload)

    with gzip.open(output, "rb") as handle:
        encoded = handle.read()
    assert digest == CENSUS.hashlib.sha256(encoded).hexdigest()
    assert encoded == b'{"rows":[1,2],"schema":"fixture"}'
    reused_output = tmp_path / "capture-reused.json.gz"
    reused_digest = CENSUS._write_capture_exclusive(
        reused_output,
        payload,
        canonical_bytes=encoded,
    )
    with gzip.open(reused_output, "rb") as handle:
        assert handle.read() == encoded
    assert reused_digest == digest
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="already exists"
    ):
        CENSUS._write_capture_exclusive(output, payload)


def test_capture_writer_rolls_back_if_directory_sync_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "capture.json.gz"
    real_fsync = CENSUS.os.fsync
    calls = 0

    def fail_publication_sync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise OSError("injected directory sync failure")
        real_fsync(descriptor)

    monkeypatch.setattr(CENSUS.os, "fsync", fail_publication_sync)

    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="publication was not durable"
    ):
        CENSUS._write_capture_exclusive(output, {"schema": "fixture"})

    assert calls == 3
    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


def test_capture_output_preflight_rejects_existing_and_dangling_paths(
    tmp_path: Path,
) -> None:
    output = tmp_path / "capture.json.gz"
    CENSUS._preflight_capture_output(output)

    output.write_bytes(b"occupied")
    with pytest.raises(CENSUS.DecoderGapCensusError, match="already exists"):
        CENSUS._preflight_capture_output(output)
    output.unlink()
    output.symlink_to(tmp_path / "missing")
    with pytest.raises(CENSUS.DecoderGapCensusError, match="already exists"):
        CENSUS._preflight_capture_output(output)


def test_live_carrier_is_published_before_coverage_membership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "carrier.json.gz"
    live = {"pre_root_history_capture": {"normalized_rows": [[1]]}}

    class MembershipRejected(RuntimeError):
        pass

    def reject_after_publish(*_args: object, **_kwargs: object) -> object:
        assert output.is_file()
        with gzip.open(output, "rt", encoding="ascii") as handle:
            assert json.load(handle) == live
        raise MembershipRejected

    monkeypatch.setattr(
        CENSUS,
        "validate_pre_root_history_coverage",
        reject_after_publish,
    )

    with pytest.raises(MembershipRejected):
        CENSUS._publish_then_validate_coverage(
            live,
            replay_capture_sha256=None,
            source_capture_sha256s={"0" * 64},
            transform_capture_output=output,
            coverage_graph={"schema": "fixture"},
            timeout=15.0,
        )

    assert output.is_file()


def test_source_equal_carrier_rejects_before_publication(tmp_path: Path) -> None:
    output = tmp_path / "carrier.json.gz"
    with pytest.raises(
        CENSUS.DecoderGapCensusError, match="distinct from every history"
    ):
        CENSUS._publish_then_validate_coverage(
            {"schema": "fixture"},
            replay_capture_sha256="a" * 64,
            source_capture_sha256s={"a" * 64},
            transform_capture_output=output,
            coverage_graph=None,
            timeout=15.0,
        )
    assert not output.exists()


def test_confined_live_without_coverage_records_replay_requirement() -> None:
    result: dict[str, object] = {}
    CENSUS._mark_live_binding_deferred(
        result,
        source_profile="confined-eager",
        capture_sha256="a" * 64,
    )
    assert result == {
        "confined_saved_carrier_publication": {
            "capture_json_sha256": "a" * 64,
            "exact_carrier_replay_required": True,
            "live_binding_deferred": True,
            "non_authoritative": True,
            "rollout_authority": False,
            "verifier_authority": False,
        }
    }


def test_capture_writer_rejects_parent_path_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parent = tmp_path / "safe"
    moved = tmp_path / "moved"
    hostile = tmp_path / "hostile"
    parent.mkdir()
    hostile.mkdir()
    output = parent / "capture.json.gz"
    real_link = CENSUS.os.link

    def replace_parent_then_link(*args: object, **kwargs: object) -> None:
        parent.rename(moved)
        parent.symlink_to(hostile, target_is_directory=True)
        real_link(*args, **kwargs)

    monkeypatch.setattr(CENSUS.os, "link", replace_parent_then_link)

    with pytest.raises(CENSUS.DecoderGapCensusError, match="identity changed"):
        CENSUS._write_capture_exclusive(output, {"schema": "fixture"})

    assert not (moved / output.name).exists()
    assert not (hostile / output.name).exists()


def test_capture_loaders_accept_historical_spacing_but_reject_confined(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CENSUS,
        "compact_pre_root_history_capture",
        lambda history, **_kwargs: {"history": history},
    )
    for index, profile_field in enumerate(
        ('"loader_profile": "eager", ', "")
    ):
        historical = tmp_path / f"historical-{index}.json.gz"
        with gzip.open(historical, "wb") as handle:
            handle.write(
                (
                    "{" + profile_field
                    + '"pre_root_history_capture": {"rows": []}}'
                ).encode("ascii")
            )
        outer, graph, _digest = CENSUS._load_capture(historical)
        assert outer["pre_root_history_capture"] == {"rows": []}
        assert graph == {"history": {"rows": []}}

    transform_payload = (
        b'{"loader_profile": "eager", '
        b'"pre_root_history_capture": {"normalized_rows": [{"ordinal": 0}], '
        b'"normalized_sequence_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        b'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "row_count": 1}, '
        b'"pre_root_transform_input_capture": {'
        b'"history_normalized_sequence_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa'
        b'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "history_row_count": 1}}'
    )
    historical_transform = tmp_path / "historical-transform.json.gz"
    with gzip.open(historical_transform, "wb") as handle:
        handle.write(transform_payload)
    loaded, transform_digest, transform_identity = CENSUS._load_transform_capture(
        historical_transform
    )
    assert loaded["loader_profile"] == "eager"
    assert CENSUS._reload_transform_capture_bytes(
        historical_transform,
        expected_sha256=transform_digest,
        expected_identity=transform_identity,
        deadline_monotonic=None,
    ) == transform_payload

    confined = tmp_path / "confined-noncanonical.json.gz"
    with gzip.open(confined, "wb") as handle:
        handle.write(
            b'{"loader_profile": "confined-eager", '
            b'"pre_root_history_capture": {}}'
        )
    with pytest.raises(CENSUS.DecoderGapCensusError, match="canonical JSON"):
        CENSUS._load_capture(confined)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="canonical JSON"):
        CENSUS._load_transform_capture(confined)


@pytest.mark.skipif(
    not CENSUS.DEFAULT_CAPTURE.is_file()
    or CENSUS.os.environ.get("STRICT_C_TEST_LOCAL_ARTIFACTS") != "1",
    reason=(
        "historical default capture is a disposable local artifact; set "
        "STRICT_C_TEST_LOCAL_ARTIFACTS=1 to replay it"
    ),
)
def test_real_historical_eager_default_capture_keeps_spaced_json_compatibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        CENSUS,
        "compact_pre_root_history_capture",
        lambda history, **_kwargs: {
            "row_count": history.get("row_count")
        },
    )
    outer, graph, loaded_sha256 = CENSUS._load_capture(
        CENSUS.DEFAULT_CAPTURE
    )

    assert outer["loader_profile"] == "eager"
    assert graph["row_count"] == outer["pre_root_history_capture"]["row_count"]
    assert len(loaded_sha256) == 64
    with gzip.open(CENSUS.DEFAULT_CAPTURE, "rb") as handle:
        encoded = handle.read()
    assert b'": "' in encoded
    assert CENSUS._is_exact_canonical_json(encoded, outer) is False


def test_confined_canonical_comparison_never_materializes_full_encoding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {
        "loader_profile": "confined-eager",
        "pre_root_history_capture": {
            "normalized_rows": [
                {"ordinal": index, "value": "x" * 64}
                for index in range(20_000)
            ]
        },
    }
    encoded = CENSUS._canonical_json_bytes(payload)
    real_encoder = CENSUS.json.JSONEncoder

    class StreamingOnlyEncoder(real_encoder):
        def encode(self, _value: object) -> str:
            raise AssertionError("full JSON materialization is forbidden")

    monkeypatch.setattr(CENSUS.json, "JSONEncoder", StreamingOnlyEncoder)
    monkeypatch.setattr(
        CENSUS,
        "_canonical_json_bytes",
        lambda _value: (_ for _ in ()).throw(
            AssertionError("full canonical bytes helper is forbidden")
        ),
    )

    assert CENSUS._is_exact_canonical_json(encoded, payload) is True
    assert CENSUS._is_exact_canonical_json(encoded + b" ", payload) is False


def test_saved_transform_capture_loader_releases_then_reloads_exact_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"ordinal": 0}]
    history_sha256 = CENSUS.hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    payload = {
        "pre_root_history_capture": {
            "normalized_rows": rows,
            "normalized_sequence_sha256": history_sha256,
            "row_count": 1,
        },
        "pre_root_transform_input_capture": {
            "history_normalized_sequence_sha256": history_sha256,
            "history_row_count": 1,
        },
    }
    capture = tmp_path / "capture.json.gz"
    CENSUS._write_capture_exclusive(capture, payload)

    with gzip.open(capture, "rb") as handle:
        expected_digest = CENSUS.hashlib.sha256(handle.read()).hexdigest()
    loaded, digest, identity = CENSUS._load_transform_capture(
        capture,
        expected_sha256=expected_digest,
    )
    assert loaded == payload
    assert digest == expected_digest
    with gzip.open(capture, "rb") as handle:
        expected_bytes = handle.read()
    assert CENSUS._reload_transform_capture_bytes(
        capture,
        expected_sha256=digest,
        expected_identity=identity,
        deadline_monotonic=None,
    ) == expected_bytes
    payload["pre_root_transform_input_capture"]["history_row_count"] = 2
    stale = tmp_path / "stale.json.gz"
    CENSUS._write_capture_exclusive(stale, payload)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="history binding"):
        CENSUS._load_transform_capture(stale)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._load_transform_capture(capture, deadline_monotonic=0.0)

    def unexpected_json_loads(_value: object) -> object:
        raise AssertionError("mismatched carrier reached JSON parsing")

    monkeypatch.setattr(CENSUS.json, "loads", unexpected_json_loads)
    with pytest.raises(
        CENSUS.DecoderGapCensusError,
        match="external transform capture digest differs",
    ):
        CENSUS._load_transform_capture(
            capture,
            expected_sha256="0" * 64,
        )


def test_transform_capture_loader_deduplicates_equal_trace_evidence(
    tmp_path: Path,
) -> None:
    rows = [{"ordinal": 0, "payload": "x" * 1024}]
    history = {
        "normalized_rows": rows,
        "normalized_sequence_sha256": "a" * 64,
        "row_count": 1,
    }
    transform = {
        "history_normalized_sequence_sha256": "a" * 64,
        "history_row_count": 1,
    }
    payload = {
        "pre_root_history_capture": history,
        "pre_root_transform_input_capture": transform,
        "trace": {
            "pre_root_history_capture": history,
            "pre_root_transform_input_capture": transform,
        },
    }
    capture = tmp_path / "capture.json.gz"
    expected_digest = CENSUS._write_capture_exclusive(capture, payload)
    with gzip.open(capture, "rb") as handle:
        expected_bytes = handle.read()

    loaded, digest, _identity = CENSUS._load_transform_capture(
        capture,
        expected_sha256=expected_digest,
    )

    assert digest == expected_digest
    assert loaded["trace"]["pre_root_history_capture"] is loaded[
        "pre_root_history_capture"
    ]
    assert loaded["trace"]["pre_root_transform_input_capture"] is loaded[
        "pre_root_transform_input_capture"
    ]
    assert CENSUS._canonical_json_bytes(loaded) == expected_bytes


def test_transform_capture_loader_keeps_mismatched_trace_evidence_distinct(
    tmp_path: Path,
) -> None:
    history = {
        "normalized_rows": [{"ordinal": 0}],
        "normalized_sequence_sha256": "a" * 64,
        "row_count": 1,
    }
    payload = {
        "pre_root_history_capture": history,
        "pre_root_transform_input_capture": {
            "history_normalized_sequence_sha256": "a" * 64,
            "history_row_count": 1,
        },
        "trace": {
            "pre_root_history_capture": {
                **history,
                "normalized_rows": [{"ordinal": 1}],
            },
        },
    }
    capture = tmp_path / "capture.json.gz"
    CENSUS._write_capture_exclusive(capture, payload)

    loaded, _digest, _identity = CENSUS._load_transform_capture(capture)

    assert loaded["trace"]["pre_root_history_capture"] is not loaded[
        "pre_root_history_capture"
    ]
    assert loaded["trace"]["pre_root_history_capture"] != loaded[
        "pre_root_history_capture"
    ]


def test_transform_capture_reload_rejects_path_content_change(
    tmp_path: Path,
) -> None:
    capture = tmp_path / "capture.json.gz"
    first_digest = CENSUS._write_capture_exclusive(
        capture,
        {
            "pre_root_history_capture": {
                "normalized_rows": [{"ordinal": 0}],
                "normalized_sequence_sha256": "a" * 64,
                "row_count": 1,
            },
            "pre_root_transform_input_capture": {
                "history_normalized_sequence_sha256": "a" * 64,
                "history_row_count": 1,
            },
        },
    )
    _loaded, _digest, first_identity = CENSUS._load_transform_capture(capture)
    capture.unlink()
    CENSUS._write_capture_exclusive(
        capture,
        {
            "pre_root_history_capture": {
                "normalized_rows": [{"ordinal": 1}],
                "normalized_sequence_sha256": "b" * 64,
                "row_count": 1,
            },
            "pre_root_transform_input_capture": {
                "history_normalized_sequence_sha256": "b" * 64,
                "history_row_count": 1,
            },
        },
    )
    with pytest.raises(
        CENSUS.DecoderGapCensusError,
        match="changed before runtime join",
    ):
        CENSUS._reload_transform_capture_bytes(
            capture,
            expected_sha256=first_digest,
            expected_identity=first_identity,
            deadline_monotonic=None,
        )


def test_transform_capture_reload_rejects_symlink_replacement(
    tmp_path: Path,
) -> None:
    capture = tmp_path / "capture.json.gz"
    digest = CENSUS._write_capture_exclusive(capture, {"payload": "bound"})
    info = capture.stat()
    identity = (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    replacement = tmp_path / "replacement.json.gz"
    capture.rename(replacement)
    capture.symlink_to(replacement)

    with pytest.raises(
        CENSUS.DecoderGapCensusError,
        match="unreadable",
    ):
        CENSUS._reload_transform_capture_bytes(
            capture,
            expected_sha256=digest,
            expected_identity=identity,
            deadline_monotonic=None,
        )


def test_transform_capture_reload_rejects_same_content_new_inode(
    tmp_path: Path,
) -> None:
    capture = tmp_path / "capture.json.gz"
    payload = {
        "pre_root_history_capture": {
            "normalized_rows": [{"ordinal": 0}],
            "normalized_sequence_sha256": "a" * 64,
            "row_count": 1,
        },
        "pre_root_transform_input_capture": {
            "history_normalized_sequence_sha256": "a" * 64,
            "history_row_count": 1,
        },
    }
    first_digest = CENSUS._write_capture_exclusive(capture, payload)
    _loaded, _digest, first_identity = CENSUS._load_transform_capture(capture)
    replaced = tmp_path / "replaced.json.gz"
    capture.rename(replaced)
    second_digest = CENSUS._write_capture_exclusive(capture, payload)
    assert second_digest == first_digest

    with pytest.raises(
        CENSUS.DecoderGapCensusError,
        match="changed before runtime join",
    ):
        CENSUS._reload_transform_capture_bytes(
            capture,
            expected_sha256=first_digest,
            expected_identity=first_identity,
            deadline_monotonic=None,
        )


def test_transform_capture_load_rejects_symlink_swap_at_open(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = tmp_path / "capture.json.gz"
    payload = {
        "pre_root_history_capture": {
            "normalized_rows": [{"ordinal": 0}],
            "normalized_sequence_sha256": "a" * 64,
            "row_count": 1,
        },
        "pre_root_transform_input_capture": {
            "history_normalized_sequence_sha256": "a" * 64,
            "history_row_count": 1,
        },
    }
    CENSUS._write_capture_exclusive(capture, payload)
    replacement = tmp_path / "replacement.json.gz"
    real_read = CENSUS._read_bounded_gzip

    def swap_then_read(*args: object, **kwargs: object) -> object:
        capture.rename(replacement)
        capture.symlink_to(replacement)
        return real_read(*args, **kwargs)

    monkeypatch.setattr(CENSUS, "_read_bounded_gzip", swap_then_read)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="unreadable"):
        CENSUS._load_transform_capture(capture)


def test_transform_capture_load_rejects_fifo_without_blocking(
    tmp_path: Path,
) -> None:
    capture = tmp_path / "capture.json.gz"
    CENSUS.os.mkfifo(capture)

    with pytest.raises(
        CENSUS.DecoderGapCensusError,
        match="not one regular file",
    ):
        CENSUS._load_transform_capture(capture)


def test_bounded_gzip_rejection_closes_buffer_and_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    capture = tmp_path / "capture.json.gz"
    with gzip.open(capture, "wb") as handle:
        handle.write(b"x" * 32)

    real_bytes_io = CENSUS.io.BytesIO
    real_fdopen = CENSUS.os.fdopen
    buffers: list[object] = []
    raw_handles: list[object] = []

    class TrackingBytesIO(real_bytes_io):
        def __init__(self) -> None:
            super().__init__()
            buffers.append(self)

    def tracking_fdopen(*args: object, **kwargs: object) -> object:
        raw = real_fdopen(*args, **kwargs)
        raw_handles.append(raw)
        return raw

    monkeypatch.setattr(CENSUS.io, "BytesIO", TrackingBytesIO)
    monkeypatch.setattr(CENSUS.os, "fdopen", tracking_fdopen)
    monkeypatch.setattr(CENSUS, "MAX_CAPTURE_JSON_BYTES", 8)

    with pytest.raises(CENSUS.DecoderGapCensusError, match="decompressed cap"):
        CENSUS._read_bounded_gzip(
            capture,
            compressed_capacity_message="compressed cap",
            capacity_message="decompressed cap",
            deadline_monotonic=None,
        )

    assert buffers and all(item.closed for item in buffers)
    assert raw_handles and all(item.closed for item in raw_handles)


def test_coverage_source_loader_requires_external_exact_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = {"pre_root_history_capture": {"fixture": True}}
    capture = tmp_path / "source.json.gz"
    digest = CENSUS._write_capture_exclusive(capture, payload)
    compact = {"schema": "fixture"}
    compact_deadlines: list[float | None] = []

    def compact_capture(
        _value: object,
        *,
        deadline_monotonic: float | None = None,
    ) -> dict[str, str]:
        compact_deadlines.append(deadline_monotonic)
        return compact

    monkeypatch.setattr(CENSUS, "compact_pre_root_history_capture", compact_capture)
    deadline = CENSUS.time.monotonic() + 10.0

    loaded, graph, loaded_digest = CENSUS._load_capture(
        capture,
        expected_sha256=digest,
        deadline_monotonic=deadline,
    )

    assert loaded == payload
    assert graph is compact
    assert loaded_digest == digest
    assert compact_deadlines == [deadline]
    with pytest.raises(CENSUS.DecoderGapCensusError, match="external.*digest differs"):
        CENSUS._load_capture(capture, expected_sha256="0" * 64)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._load_capture(capture, deadline_monotonic=0.0)


def test_coverage_source_loader_accepts_exact_compact_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    compact = {"schema": "fixture", "site_graph_sha256": "a" * 64}
    payload = {
        "loader_profile": "confined-eager",
        "pre_root_history_site_graph": compact,
    }
    capture = tmp_path / "compact.json.gz"
    digest = CENSUS._write_capture_exclusive(capture, payload)
    validations: list[tuple[object, float | None]] = []

    def validate(
        value: object,
        *,
        deadline_monotonic: float | None = None,
    ) -> None:
        validations.append((value, deadline_monotonic))

    monkeypatch.setattr(CENSUS, "validate_pre_root_history_site_graph", validate)
    monkeypatch.setattr(
        CENSUS,
        "compact_pre_root_history_capture",
        lambda *_args, **_kwargs: pytest.fail("compact graph was re-expanded"),
    )
    deadline = CENSUS.time.monotonic() + 10.0

    loaded, graph, loaded_digest = CENSUS._load_capture(
        capture,
        expected_sha256=digest,
        deadline_monotonic=deadline,
    )

    assert loaded == payload
    assert graph is loaded["pre_root_history_site_graph"]
    assert loaded_digest == digest
    assert validations == [(graph, deadline)]


@pytest.mark.parametrize(
    "payload",
    (
        {},
        {
            "pre_root_history_capture": {},
            "pre_root_history_site_graph": {},
        },
    ),
)
def test_coverage_source_loader_rejects_ambiguous_history_forms(
    tmp_path: Path,
    payload: dict[str, object],
) -> None:
    capture = tmp_path / "ambiguous.json.gz"
    CENSUS._write_capture_exclusive(capture, payload)

    with pytest.raises(CENSUS.DecoderGapCensusError, match="exactly one"):
        CENSUS._load_capture(capture)


def test_coverage_loader_releases_each_expanded_capture_before_next(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class TrackedDict(dict):
        pass

    class StopAfterCoverageLoads(Exception):
        pass

    outer_refs: list[weakref.ReferenceType[TrackedDict]] = []
    graph_refs: list[weakref.ReferenceType[TrackedDict]] = []

    def load_capture(
        _path: Path,
        *,
        expected_sha256: str | None = None,
        deadline_monotonic: float | None = None,
    ) -> tuple[TrackedDict, TrackedDict, str]:
        del deadline_monotonic
        gc.collect()
        if graph_refs:
            assert outer_refs[-1]() is None
            assert graph_refs[-1]() is None
        outer = TrackedDict(
            container_image="sha256:fixture",
            loader_profile="eager",
        )
        graph = TrackedDict(schema="fixture")
        outer_refs.append(weakref.ref(outer))
        graph_refs.append(weakref.ref(graph))
        assert expected_sha256 is not None
        return outer, graph, expected_sha256

    def build_coverage(sources: object, **_kwargs: object) -> dict[str, object]:
        iterator = iter(sources)
        first = next(iterator)
        assert outer_refs[0]() is None
        del first
        second = next(iterator)
        assert outer_refs[1]() is None
        del second
        third = next(iterator)
        assert outer_refs[2]() is None
        del third
        raise StopAfterCoverageLoads

    monkeypatch.setattr(CENSUS, "_load_capture", load_capture)
    monkeypatch.setattr(
        CENSUS,
        "build_pre_root_history_coverage_graph",
        build_coverage,
    )

    with pytest.raises(StopAfterCoverageLoads):
        CENSUS.run_census(
            Path("base.json.gz"),
            timeout=15.0,
            capture_sha256="1" * 64,
            coverage_captures=(Path("second.json.gz"), Path("third.json.gz")),
            coverage_capture_sha256s=("2" * 64, "3" * 64),
            bind_runner_paths=True,
        )


def test_capture_and_object_byte_caps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_object = tmp_path / "object.so"
    raw_object.write_bytes(b"12345")
    monkeypatch.setattr(CENSUS, "MAX_OBJECT_BYTES", 4)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="object exceeds"):
        CENSUS._bounded_sha256(raw_object)

    capture = tmp_path / "capture.json.gz"
    with gzip.open(capture, "wb") as handle:
        handle.write(b'{"pre_root_history_capture": {}}')
    monkeypatch.setattr(CENSUS, "MAX_CAPTURE_COMPRESSED_BYTES", 4)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="compressed"):
        CENSUS._load_capture(capture)

    monkeypatch.setattr(CENSUS, "MAX_CAPTURE_COMPRESSED_BYTES", 1024)
    monkeypatch.setattr(CENSUS, "MAX_CAPTURE_JSON_BYTES", 4)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="decompressed"):
        CENSUS._load_capture(capture)


def test_cpu_bound_census_helpers_honor_expired_deadlines(tmp_path: Path) -> None:
    raw_object = tmp_path / "object.so"
    raw_object.write_bytes(b"fixture")
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._bounded_sha256(raw_object, deadline_monotonic=0.0)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._bounded_object_bytes(raw_object, deadline_monotonic=0.0)
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._decode_object(raw_object, objdump="objdump", deadline=0.0)

    graph = {"sites": [], "transitions": []}
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS.classify_structural_paths(
            graph,
            {},
            deadline_monotonic=0.0,
        )
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._cover_site_entries(
            graph,
            {},
            {},
            deadline_monotonic=0.0,
        )
    with pytest.raises(CENSUS.DecoderGapCensusError, match="deadline expired"):
        CENSUS._coverage_spans(
            {},
            0,
            deadline_monotonic=0.0,
        )


def test_coverage_runtime_join_reuses_retained_inputs_without_io(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = object()
    path_binding = object()
    registry = object()
    decoded = (object(),)
    held = (b"held-object",)
    snapshot = {"canonical": "carrier"}
    carrier = b'{"canonical":"carrier"}'
    bindings = tuple(object() for _ in range(5))
    runtime_index = SimpleNamespace(
        backend="observed-coverage-runtime-typed-block-program-x86_64-v1",
        block_count=7,
        coverage_site_graph_sha256="a" * 64,
        counted_aggregate_body_decoded=False,
        counted_aggregate_rips=(0x3000,),
        counted_aggregate_roles_bound=True,
        counted_aggregate_successor_closure_complete=False,
        counted_path_ids=(4,),
        counted_repeat_counts_bound=False,
        complete_runtime_graph_bound=False,
        coverage_executed_rips=(0x1000, 0x2000, 0x3000),
        index_sha256="b" * 64,
        instruction_count=11,
        non_authoritative=True,
        observed_coverage_graph_bound=True,
        observed_route_transitions_bound=True,
        ordered_stack_effect_program_bound=True,
        registry_coverage_complete=False,
        rollout_authority=False,
        root_rips=(0x1000,),
        route_entry_rips=(0x1000, 0x2000),
        runtime_graph_sha256="c" * 64,
        schema_version=1,
        blocks=(
            SimpleNamespace(coverage_structural_partition=True),
            SimpleNamespace(coverage_structural_partition=False),
        ),
        stack_effects=(object(), object()),
        terminator_successor_closure_complete=False,
        terminator_transitions_bound=False,
        verifier_authority=False,
    )
    program = SimpleNamespace(
        carrier_observed_transform_route_count=3,
        complete_ssp_occurrences_evaluated=False,
        counted_aggregate_body_effects_evaluated=False,
        counted_aggregate_evolution_bound=True,
        counted_iteration_count=47,
        counted_occurrence_count=1,
        counted_repeat_counts_bound=True,
        counted_source_instruction_execution_bound=True,
        coverage_only_unevaluated_transform_route_count=2,
        non_authoritative=True,
        occurrence_count=5,
        ordered_transform_occurrences_evaluated=True,
        program_sha256="d" * 64,
        registry_coverage_complete=False,
        rollout_authority=False,
        route_occurrence_count=4,
        rsp_evaluated_occurrence_count=4,
        runtime_effect_addresses_bound=True,
        runtime_index_sha256="b" * 64,
        same_carrier_i3m_i3p_bound=True,
        ssp_evaluated_occurrence_count=1,
        transform_registry_route_count=5,
        unavailable_ssp_effect_occurrence_count=1,
        verifier_authority=False,
    )
    calls: list[str] = []

    def build_index(
        observed_graph: object,
        observed_path_binding: object,
        observed_registry: object,
        decoded_objects: object,
        **kwargs: object,
    ) -> object:
        calls.append("index")
        assert observed_graph is graph
        assert observed_path_binding is path_binding
        assert observed_registry is registry
        assert decoded_objects is decoded
        assert kwargs["held_object_bytes"] is held
        assert kwargs["evidence_carrier_snapshot"] is snapshot
        assert kwargs["evidence_carrier"] is carrier
        assert kwargs["return_binding"] is bindings[1]
        assert kwargs["indirect_binding"] is bindings[4]
        return runtime_index

    def build_program(index: object, *sources: object) -> object:
        calls.append("program")
        assert index is runtime_index
        assert sources == (registry, *bindings)
        return program

    monkeypatch.setattr(
        CENSUS,
        "build_coverage_runtime_decoder_block_index",
        build_index,
    )
    monkeypatch.setattr(
        CENSUS,
        "build_same_carrier_runtime_effect_program",
        build_program,
    )
    monkeypatch.setattr(
        CENSUS,
        "_bounded_object_bytes",
        lambda *_args, **_kwargs: pytest.fail("runtime join reread an object"),
    )
    monkeypatch.setattr(
        CENSUS,
        "decode_immutable_object_spans",
        lambda *_args, **_kwargs: pytest.fail("runtime join decoded again"),
    )

    index_summary, program_summary = CENSUS._build_coverage_runtime_join(
        graph,
        path_binding,
        registry,
        decoded,
        held,
        snapshot,
        carrier,
        "e" * 64,
        *bindings,
        deadline_monotonic=123.0,
    )

    assert calls == ["index", "program"]
    assert index_summary["index_sha256"] == "b" * 64
    assert index_summary["stack_effect_count"] == 2
    assert index_summary["counted_aggregate_rip_count"] == 1
    assert index_summary["counted_path_count"] == 1
    assert index_summary["counted_aggregate_body_decoded"] is False
    assert index_summary["counted_repeat_counts_bound"] is False
    assert index_summary["complete_runtime_graph_bound"] is False
    assert index_summary["coverage_executed_rip_count"] == 3
    assert index_summary["structural_partition_block_count"] == 1
    assert index_summary["root_rip_count"] == 1
    assert index_summary["route_entry_rip_count"] == 2
    assert index_summary["observed_route_transitions_bound"] is True
    assert index_summary["terminator_successor_closure_complete"] is False
    assert index_summary["terminator_transitions_bound"] is False
    assert program_summary["program_sha256"] == "d" * 64
    assert program_summary["occurrence_count"] == 5
    assert program_summary["counted_occurrence_count"] == 1
    assert program_summary["counted_iteration_count"] == 47
    assert program_summary["counted_repeat_counts_bound"] is True
    assert program_summary["counted_aggregate_body_effects_evaluated"] is False
    assert program_summary["transform_registry_route_count"] == 5
    assert program_summary["carrier_observed_transform_route_count"] == 3
    assert (
        program_summary["coverage_only_unevaluated_transform_route_count"]
        == 2
    )
