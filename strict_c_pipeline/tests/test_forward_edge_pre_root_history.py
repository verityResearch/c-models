from __future__ import annotations

import copy
import hashlib
import json
import time

import pytest

from src.verification.forward_edge_pre_root_history import (
    PreRootHistoryError,
    build_pre_root_history_coverage_graph,
    compact_pre_root_history_capture,
    expand_pre_root_history_site_graph,
    validate_pre_root_history_coverage,
    validate_pre_root_history_site_graph,
)


SHA_A = "a" * 64
SHA_B = "b" * 64


def _row(
    ordinal: int,
    source: tuple[int, int, int, str, str],
    target: tuple[int, int, str, str],
    *,
    stop_class: str = "branch",
    trap_code: int = 2,
    repeat_count: int = 1,
    rsp: dict[str, object] | None = None,
    ssp: dict[str, object] | None = None,
) -> dict[str, object]:
    object_index, address, offset, path, digest = source
    target_index, target_address, target_path, target_digest = target
    window = bytes([0x90, object_index + 1])
    return {
        "after": {
            "object_index": target_index,
            "object_path": target_path,
            "object_sha256": target_digest,
            "virtual_address": target_address,
        },
        "before": {
            "file_offset": offset,
            "object_index": object_index,
            "object_path": path,
            "object_sha256": digest,
            "virtual_address": address,
        },
        "held_window_hex": window.hex(),
        "held_window_sha256": hashlib.sha256(window).hexdigest(),
        "ordinal": ordinal,
        "r13_changed": False,
        "repeat_count": repeat_count,
        "rsp_relation": rsp or {"delta": 0, "kind": "observed_fixed"},
        "ssp_relation": ssp or {"kind": "unavailable"},
        "stop_class": stop_class,
        "trap_code": trap_code,
    }


def _capture() -> dict[str, object]:
    first = (0, 0x1000, 0x100, "/sbx/app", SHA_A)
    second = (1, 0x2000, 0x200, "/lib/loader.so", SHA_B)
    rows = [
        _row(0, first, (1, 0x2000, "/lib/loader.so", SHA_B)),
        _row(
            1,
            second,
            (0, 0x1000, "/sbx/app", SHA_A),
            rsp={
                "alignment": 16,
                "kind": "observed_register_align_down",
                "post_add": -8,
                "source_register": "r13",
            },
            ssp={"kind": "activated"},
        ),
        _row(
            2,
            first,
            (0, 0x1000, "/sbx/app", SHA_A),
            stop_class="root",
            trap_code=4,
            ssp={"delta": 0, "kind": "observed_fixed"},
        ),
    ]
    return {
        "backend": "linux-ptrace-pre-root-singleblock-x86_64-v1",
        "block_start_sites_bound": True,
        "branch_transitions_decoded": False,
        "branch_transitions_observed": True,
        "confinement_complete": False,
        "counted_cycle_count": 0,
        "counted_cycle_site_count": 0,
        "counted_cycle_transition_count": 0,
        "counted_iteration_count": 0,
        "counted_loop_count": 0,
        "counted_loop_site_count": 0,
        "gap_free_history": False,
        "live_collector_provenance_bound": False,
        "non_authoritative": True,
        "normalized_rows": rows,
        "normalized_sequence_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
        ).hexdigest(),
        "raw_transcript_sha256": "c" * 64,
        "register_restore_candidate_count": 1,
        "rollout_authority": False,
        "row_count": len(rows),
        "schema": "forward-edge-pre-root-history-capture-v1",
        "ssp_activation_count": 1,
        "ssp_history_observed": True,
        "syscall_stop_count": 0,
        "transform_aware_rsp_history_bound": False,
        "verifier_authority": False,
    }


def _resequence(capture: dict[str, object], raw_digest: str) -> None:
    rows = capture["normalized_rows"]
    assert isinstance(rows, list)
    capture["normalized_sequence_sha256"] = hashlib.sha256(
        json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("ascii")
    ).hexdigest()
    capture["raw_transcript_sha256"] = raw_digest


def _coverage_source(
    capture: dict[str, object], carrier_digest: str
) -> tuple[object, str]:
    return compact_pre_root_history_capture(capture), carrier_digest


def test_compact_site_graph_round_trips_exact_capture() -> None:
    capture = _capture()
    compact = compact_pre_root_history_capture(capture)

    assert compact["schema"] == "forward-edge-pre-root-history-site-graph-v1"
    assert len(compact["objects"]) == 2
    assert len(compact["sites"]) == 2
    assert len(compact["transitions"]) == 3
    assert validate_pre_root_history_site_graph(compact) is None
    assert expand_pre_root_history_site_graph(compact) == capture


def test_coverage_graph_unions_only_observed_routes_without_fake_history() -> None:
    first = _capture()
    second = copy.deepcopy(first)
    second["normalized_rows"][0]["rsp_relation"]["delta"] = 8
    _resequence(second, "d" * 64)

    coverage = build_pre_root_history_coverage_graph((
        _coverage_source(first, "1" * 64),
        _coverage_source(second, "2" * 64),
    ))

    assert coverage["schema"] == "forward-edge-pre-root-history-coverage-graph-v2"
    assert len(coverage["source_captures"]) == 2
    assert len(coverage["sites"]) == 2
    assert len(coverage["transitions"]) == 4
    assert validate_pre_root_history_site_graph(coverage) is None
    assert validate_pre_root_history_coverage(coverage, first) == {
        "covered_route_count": 3,
        "covered_unique_shape_count": 3,
        "coverage_unique_shape_count": 4,
    }
    with pytest.raises(PreRootHistoryError, match="not one expandable"):
        expand_pre_root_history_site_graph(coverage)

    second["normalized_rows"][0]["rsp_relation"]["delta"] = 16
    assert validate_pre_root_history_site_graph(coverage) is None
    _resequence(second, "e" * 64)
    with pytest.raises(PreRootHistoryError, match="was not previously observed"):
        validate_pre_root_history_coverage(coverage, second)


def test_coverage_graph_rejects_duplicate_identity_and_held_byte_drift() -> None:
    first = _capture()
    with pytest.raises(PreRootHistoryError, match="not distinct"):
        build_pre_root_history_coverage_graph((
            _coverage_source(first, "1" * 64),
            _coverage_source(copy.deepcopy(first), "2" * 64),
        ))

    identity_drift = copy.deepcopy(first)
    for row in identity_drift["normalized_rows"]:
        for location in (row["before"], row["after"]):
            if location["object_index"] == 0:
                location["object_path"] = "/sbx/other"
    _resequence(identity_drift, "d" * 64)
    with pytest.raises(PreRootHistoryError, match="object identities differ"):
        build_pre_root_history_coverage_graph((
            _coverage_source(first, "1" * 64),
            _coverage_source(identity_drift, "2" * 64),
        ))

    held_drift = copy.deepcopy(first)
    replacement = b"\x90\xff"
    for row in held_drift["normalized_rows"]:
        if row["before"]["object_index"] == 0:
            row["held_window_hex"] = replacement.hex()
            row["held_window_sha256"] = hashlib.sha256(replacement).hexdigest()
    _resequence(held_drift, "e" * 64)
    with pytest.raises(PreRootHistoryError, match="held site bytes differ"):
        build_pre_root_history_coverage_graph((
            _coverage_source(first, "1" * 64),
            _coverage_source(held_drift, "2" * 64),
        ))


def test_coverage_graph_binds_external_carrier_digests_and_deadline() -> None:
    first = _capture()
    second = copy.deepcopy(first)
    second["normalized_rows"][0]["rsp_relation"]["delta"] = 8
    _resequence(second, "d" * 64)
    coverage = build_pre_root_history_coverage_graph((
        _coverage_source(first, "1" * 64),
        _coverage_source(second, "2" * 64),
    ))

    assert {row[0] for row in coverage["source_captures"]} == {
        "1" * 64,
        "2" * 64,
    }
    with pytest.raises(PreRootHistoryError, match="not distinct"):
        build_pre_root_history_coverage_graph((
            _coverage_source(first, "1" * 64),
            _coverage_source(second, "1" * 64),
        ))
    with pytest.raises(PreRootHistoryError, match="deadline expired"):
        build_pre_root_history_coverage_graph(
            (
                _coverage_source(first, "1" * 64),
                _coverage_source(second, "2" * 64),
            ),
            deadline_monotonic=0.0,
        )


def test_compaction_and_membership_validation_honor_deadline() -> None:
    first = _capture()
    assert compact_pre_root_history_capture(
        first,
        deadline_monotonic=time.monotonic() + 10.0,
    ) == compact_pre_root_history_capture(first)
    with pytest.raises(PreRootHistoryError, match="deadline expired"):
        compact_pre_root_history_capture(first, deadline_monotonic=0.0)

    second = copy.deepcopy(first)
    second["normalized_rows"][0]["rsp_relation"]["delta"] = 8
    _resequence(second, "d" * 64)
    coverage = build_pre_root_history_coverage_graph((
        _coverage_source(first, "1" * 64),
        _coverage_source(second, "2" * 64),
    ))
    with pytest.raises(PreRootHistoryError, match="deadline expired"):
        validate_pre_root_history_site_graph(
            coverage,
            deadline_monotonic=0.0,
        )
    with pytest.raises(PreRootHistoryError, match="deadline expired"):
        validate_pre_root_history_coverage(
            coverage,
            first,
            deadline_monotonic=0.0,
        )


@pytest.mark.parametrize(
    "mutate",
    (
        lambda value: value["normalized_rows"][1]["after"].__setitem__(
            "virtual_address", 0x3000
        ),
        lambda value: value["normalized_rows"][1].__setitem__("ordinal", 7),
        lambda value: value["normalized_rows"][0].__setitem__(
            "held_window_hex", "00"
        ),
        lambda value: value.__setitem__("ssp_activation_count", 2),
        lambda value: value.__setitem__("verifier_authority", True),
    ),
)
def test_compactor_rejects_discontinuous_stale_or_authoritative_input(mutate) -> None:
    capture = _capture()
    mutate(capture)
    with pytest.raises(PreRootHistoryError):
        compact_pre_root_history_capture(capture)


@pytest.mark.parametrize(
    "mutate",
    (
        lambda value: value.__setitem__("site_graph_sha256", "0" * 64),
        lambda value: value["transition_columns"].reverse(),
        lambda value: value["sites"][0].__setitem__(1, 63),
        lambda value: value["transitions"][1].__setitem__(0, 0),
    ),
)
def test_expander_rejects_digest_table_and_chain_forgery(mutate) -> None:
    compact = compact_pre_root_history_capture(_capture())
    forged = copy.deepcopy(compact)
    mutate(forged)
    with pytest.raises(PreRootHistoryError):
        validate_pre_root_history_site_graph(forged)
    with pytest.raises(PreRootHistoryError):
        expand_pre_root_history_site_graph(forged)
