import json
import os
import sys
from collections import deque
from dataclasses import replace
from pathlib import Path

import pytest

from _fork_inheritance_fixture import isolated_fork_inheritance_test


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import generate_candidates as generator  # noqa: E402
import strict_c_generation_admission as admission  # noqa: E402


def _family(local_index: int) -> dict:
    variants = (
        "return 0;",
        "int value = 0; return value;",
        "int values[1] = {0}; return values[0];",
    )
    body = variants[(local_index - 1) % len(variants)]
    return {
        "instruction": f"Implement composite_{local_index}.",
        "reasoning": "Returning an integer constant is valid ISO C11.",
        "code": f"int composite_{local_index}(void) {{ {body} }}",
        "testbench": (
            "#include <assert.h>\n"
            f"int composite_{local_index}(void);\n"
            "int main(void) { "
            f"assert(composite_{local_index}() == 0); return 0; }}\n"
        ),
        "topic": "composite admission fixture",
    }


@pytest.fixture
def families(monkeypatch):
    registry = (_family, _family, _family)
    monkeypatch.setattr(generator, "FAMILIES", list(registry))
    return registry


def _write_family_root(
    root: Path,
    *,
    family_index: int,
    families: tuple,
    shard_count: int = 1,
    per_file: int = 1,
    auto_complexity: bool = False,
    max_complexity: int = 0,
    complexity_window: int = 8,
    complexity_threshold: float = 0.0,
    max_candidate_attempts: int = 1,
) -> Path:
    fallback = generator.capture_testpoint_fallback_policy()
    with generator.generation_output_lock(str(root)):
        pass
    request = generator.build_generation_request(
        family_index=family_index,
        per_file=per_file,
        max_candidate_attempts=max_candidate_attempts,
        allow_structural_saturation=False,
        auto_complexity=auto_complexity,
        starting_complexity=0,
        max_complexity=max_complexity,
        complexity_window=complexity_window,
        complexity_threshold=complexity_threshold,
        target_unique_skeletons=1,
        max_topic_fraction=0.0,
        external_dupe_roots=(),
        external_skeletons=(),
        family_registry=families,
        fallback_policy=fallback,
    )
    generator.ensure_generation_manifest(str(root), request)
    generator.enforce_per_file_consistency(
        str(root),
        request["per_file"],
        request["configured_max_candidate_attempts"],
    )
    chain = generator._EMPTY_CANDIDATE_CHAIN_SHA256
    skeletons: set[str] = set()
    auto = (
        {
            "complexity": request["starting_complexity"],
            "configured_starting_complexity": request["starting_complexity"],
            "max_complexity": request["max_complexity"],
            "window_size": request["complexity_window"],
            "threshold": request["complexity_threshold"],
            "seen": skeletons,
            "window": deque(maxlen=request["complexity_window"]),
            "silent": True,
        }
        if request["auto_complexity"]
        else None
    )
    for shard_index in range(1, shard_count + 1):
        candidates = [
            generator.build_candidate(
                shard_index * request["effective_attempt_stride"] + offset,
                family_index=family_index,
                complexity=0,
                family_registry=families,
                fallback_policy=fallback,
            )
            for offset in range(per_file)
        ]
        (root / f"candidates_{shard_index:04d}.jsonl").write_text(
            "".join(json.dumps(candidate) + "\n" for candidate in candidates),
            encoding="utf-8",
        )
        for candidate in candidates:
            skeleton = generator.code_skeleton(candidate["code"])
            is_new = skeleton not in skeletons
            if auto is None:
                skeletons.add(skeleton)
            else:
                generator._auto_record_skeleton(auto, skeleton, is_new)
        semantic_sha = generator._candidate_shard_semantic_sha256(candidates)
        chain = generator._extend_candidate_chain(chain, semantic_sha)
    generator.write_generation_state(
        str(root), request, auto, skeletons, shard_count, chain
    )
    return root


def _roots(tmp_path: Path, families: tuple, counts=(1, 1, 1)) -> list[Path]:
    return [
        _write_family_root(
            tmp_path / f"family-{index}",
            family_index=index,
            families=families,
            shard_count=counts[index],
        )
        for index in range(len(families))
    ]


def test_composite_is_order_independent_and_origin_bound(tmp_path, families):
    roots = _roots(tmp_path, families)

    with admission.composite_generation_admission_snapshot(
        reversed(roots), expected_rows_by_family=1
    ) as snapshot:
        handles = tuple(admission.iter_composite_candidate_rows(snapshot))
        assert [handle.family_index for handle in handles] == [0, 1, 2]
        origins = [
            admission.materialize_composite_candidate_row(snapshot, handle)[0]
            for handle in handles
        ]
        provenance = admission.composite_snapshot_provenance(snapshot)
        admission.assert_composite_snapshot_current(
            snapshot, boundary="before test publication"
        )
        assert [origin["ordinal"] for origin in origins] == [0, 1, 2]
        assert [origin["family_index"] for origin in origins] == [0, 1, 2]
        assert all(origin["shard_name"] == "candidates_0001.jsonl" for origin in origins)
        assert provenance["schema"] == admission.COMPOSITE_PROVENANCE_SCHEMA
        assert provenance["scheduler"] == admission.COMPOSITE_SCHEDULER
        assert provenance["family_count"] == 3
        assert provenance["root_count"] == 3
        assert provenance["row_count"] == 3
        assert provenance["expected_rows"]["rows_by_family"] == [
            {"family_index": 0, "rows": 1},
            {"family_index": 1, "rows": 1},
            {"family_index": 2, "rows": 1},
        ]
        assert len(provenance["expected_rows_sha256"]) == 64
        assert provenance["canonical_candidate_bytes"] > 0
        assert provenance["metadata_bytes"] > 0
        digest = provenance["composite_provenance_sha256"]

    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="live authenticated"
    ):
        admission.composite_snapshot_provenance(snapshot)

    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as second:
        assert (
            admission.composite_snapshot_provenance(second)[
                "composite_provenance_sha256"
            ]
            == digest
        )


def test_composite_rows_round_robin_uneven_roots(tmp_path, families):
    roots = _roots(tmp_path, families, counts=(2, 1, 3))

    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family={0: 2, 1: 1, 2: 3}
    ) as snapshot:
        handles = tuple(admission.iter_composite_candidate_rows(snapshot))
        assert [handle.family_index for handle in handles] == [0, 1, 2, 0, 2, 2]
        assert [handle.ordinal for handle in handles] == list(range(6))


def _mapped_roots(
    tmp_path: Path,
    families: tuple,
    *,
    windows: tuple[int, int, int] | None = None,
    thresholds: tuple[float, float, float] = (0.02, 0.02, 0.02),
) -> list[Path]:
    rows = (1, 2, 3)
    if windows is None:
        windows = (25, 50, 75)
    return [
        _write_family_root(
            tmp_path / f"mapped-family-{family_index}",
            family_index=family_index,
            families=families,
            per_file=count,
            auto_complexity=True,
            max_complexity=3,
            complexity_window=windows[family_index],
            complexity_threshold=thresholds[family_index],
            max_candidate_attempts=0,
        )
        for family_index, count in enumerate(rows)
    ]


@pytest.mark.parametrize(
    ("per_file", "expected_window"),
    ((4, 100), (1000, 2000)),
)
def test_mapped_auto_complexity_window_pins_production_cardinalities(
    per_file, expected_window
):
    assert admission._mapped_auto_complexity_window(per_file, 3) == expected_window


def test_composite_accepts_exact_one_shard_mapped_cardinality(
    tmp_path, families
):
    roots = _mapped_roots(tmp_path, families)

    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family={0: 1, 1: 2, 2: 3}
    ) as snapshot:
        handles = tuple(admission.iter_composite_candidate_rows(snapshot))
        provenance = admission.composite_snapshot_provenance(snapshot)
        assert [handle.family_index for handle in handles] == [0, 1, 2, 1, 2, 2]
        assert [handle.ordinal for handle in handles] == list(range(6))
        assert len(
            {
                family["generation_contract_sha256"]
                for family in provenance["families"]
            }
        ) == 3
        assert len(
            {
                family["root_provenance_sha256"]
                for family in provenance["families"]
            }
        ) == 3


def test_composite_accepts_mapped_cardinality_without_auto_complexity(
    tmp_path, families
):
    roots = [
        _write_family_root(
            tmp_path / f"fixed-family-{family_index}",
            family_index=family_index,
            families=families,
            per_file=count,
            max_candidate_attempts=0,
        )
        for family_index, count in enumerate((1, 2, 3))
    ]

    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family={0: 1, 1: 2, 2: 3}
    ) as snapshot:
        assert admission.composite_snapshot_provenance(snapshot)["row_count"] == 6


def test_mapped_cardinality_rejects_non_derived_window_before_shard_read(
    tmp_path, families, monkeypatch
):
    roots = _mapped_roots(
        tmp_path,
        families,
        windows=(25, 51, 75),
    )

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("mapped contract compatibility must bind before shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="incompatible run contracts",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family={0: 1, 1: 2, 2: 3}
        ):
            pytest.fail("non-derived mapped window must not authenticate")


def test_mapped_cardinality_does_not_normalize_multi_shard_roots(
    tmp_path, families, monkeypatch
):
    roots = [
        _write_family_root(
            tmp_path / "multi-family-0",
            family_index=0,
            families=families,
            shard_count=2,
            auto_complexity=True,
            max_complexity=3,
            complexity_window=25,
            complexity_threshold=0.02,
            max_candidate_attempts=0,
        ),
        *_mapped_roots(tmp_path / "single", families)[1:],
    ]

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("multi-shard mapped fallback must reject before shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="incompatible run contracts",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family={0: 2, 1: 2, 2: 3}
        ):
            pytest.fail("multi-shard root must not use mapped normalization")


def test_mapped_cardinality_keeps_other_contract_knobs_equality_bound(
    tmp_path, families
):
    roots = _mapped_roots(
        tmp_path,
        families,
        thresholds=(0.02, 0.03, 0.02),
    )

    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="incompatible run contracts",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family={0: 1, 1: 2, 2: 3}
        ):
            pytest.fail("non-cardinality contract drift must not authenticate")


@pytest.mark.parametrize(
    "expected",
    [None, 0, True, {0: 1, 1: 1}, {0: 1, 1: 1, 2: 0}, {0: 1, 1: 1, 3: 1}],
)
def test_composite_requires_exact_positive_expected_row_plan(
    tmp_path, families, expected
):
    roots = _roots(tmp_path, families)
    with pytest.raises(admission.StrictCGenerationAdmissionError):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=expected
        ):
            pytest.fail("malformed completeness plan must not authenticate")


def test_completeness_shortfall_rejects_before_any_shard_read(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families, counts=(1, 2, 2))

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("completeness must bind before candidate shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="differs from expected completeness plan",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=2
        ):
            pytest.fail("truncated complete-root set must not authenticate")


def test_composite_metadata_budget_rejects_before_any_shard_read(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families)
    monkeypatch.setattr(admission, "MAX_COMPOSITE_METADATA_BYTES", 1)

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("metadata cap must reject before candidate shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="manifest/state metadata total exceeds the global limit",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("oversized metadata must not authenticate")


def test_composite_canonical_byte_budget_is_incremental(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families)
    monkeypatch.setattr(admission, "MAX_COMPOSITE_CANONICAL_BYTES", 1)
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="canonical candidate-byte total exceeds the global limit",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("oversized canonical snapshot must not authenticate")


def test_composite_rejects_missing_and_duplicate_families(tmp_path, families):
    roots = _roots(tmp_path, families)
    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="exactly one root"
    ):
        with admission.composite_generation_admission_snapshot(
            roots[:-1], expected_rows_by_family=1
        ):
            pytest.fail("incomplete composite must not authenticate")

    duplicate = _write_family_root(
        tmp_path / "duplicate-family-zero",
        family_index=0,
        families=families,
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="duplicate family index 0"
    ):
        with admission.composite_generation_admission_snapshot(
            [roots[0], duplicate, roots[2]], expected_rows_by_family=1
        ):
            pytest.fail("duplicate family composite must not authenticate")


def test_composite_global_budget_rejects_before_any_shard_read(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families)
    monkeypatch.setattr(admission, "MAX_COMPOSITE_CANDIDATE_ROWS", 2)

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("aggregate preflight must finish before candidate shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="candidate-row total exceeds the global limit",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("oversized composite must not authenticate")


def test_composite_rejects_path_alias_and_nested_roots(tmp_path, families):
    roots = _roots(tmp_path, families)
    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="path alias or duplicate"
    ):
        with admission.composite_generation_admission_snapshot(
            [roots[0], roots[0] / ".." / roots[0].name, roots[2]],
            expected_rows_by_family=1,
        ):
            pytest.fail("path aliases must reject")

    nested = roots[0] / "nested"
    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="may not contain"
    ):
        with admission.composite_generation_admission_snapshot(
            [roots[0], nested, roots[2]], expected_rows_by_family=1
        ):
            pytest.fail("nested roots must reject before acquisition")


def test_composite_rejects_unicode_nfc_casefold_path_aliases(
    tmp_path, families
):
    roots = _roots(tmp_path, families)
    composed = tmp_path / "CAF\N{LATIN CAPITAL LETTER E WITH ACUTE}"
    decomposed = tmp_path / "cafe\N{COMBINING ACUTE ACCENT}"
    roots[0].rename(composed)
    roots[1].rename(decomposed)

    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="path alias or duplicate",
    ):
        with admission.composite_generation_admission_snapshot(
            [composed, decomposed, roots[2]], expected_rows_by_family=1
        ):
            pytest.fail("Unicode/case path aliases must reject")


@pytest.mark.parametrize(
    "marker_template",
    [
        ".{root}.publication.json",
        ".{root}.previous",
        ".{root}.stage-fixture",
        ".{root}.retired-fixture",
        ".{root}.rejected-fixture",
    ],
)
def test_outer_wrapper_state_rejects_before_candidate_shard_reads(
    tmp_path, families, monkeypatch, marker_template
):
    roots = _roots(tmp_path, families)
    marker = tmp_path / marker_template.format(root=roots[0].name)
    if marker.name.endswith(".publication.json"):
        marker.write_text("{}", encoding="utf-8")
    else:
        marker.mkdir()

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("outer wrapper state must reject before shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="unresolved outer publication state",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("unresolved wrapper state must not authenticate")


def test_outer_wrapper_state_is_reasserted_at_publication_boundary(
    tmp_path, families
):
    roots = _roots(tmp_path, families)
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as snapshot:
        (tmp_path / f".{roots[1].name}.previous").mkdir()
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="unresolved outer publication state",
        ):
            admission.assert_composite_snapshot_current(
                snapshot, boundary="before publication"
            )


def test_shared_generation_parent_is_scanned_once_per_assertion(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families)
    real_scan = admission._bounded_stable_parent_names
    calls = 0

    def counted_scan(*args, **kwargs):
        nonlocal calls
        calls += 1
        return real_scan(*args, **kwargs)

    monkeypatch.setattr(admission, "_bounded_stable_parent_names", counted_scan)
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as snapshot:
        # One preflight wrapper check plus one initial currentness assertion.
        assert calls == 2
        admission.assert_composite_snapshot_current(snapshot)
        assert calls == 3


def test_composite_parent_enumeration_has_one_global_cap(
    tmp_path, families, monkeypatch
):
    roots = _roots(tmp_path, families)
    monkeypatch.setattr(admission, "MAX_COMPOSITE_PARENT_ENTRIES", 2)

    def shard_read_must_not_begin(*args, **kwargs):
        pytest.fail("parent entry cap must reject before shard reads")

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", shard_read_must_not_begin
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="parent directories exceed the global entry limit",
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("oversized parent inventory must not authenticate")


def test_late_lock_failure_releases_earlier_composite_leases(tmp_path, families):
    roots = _roots(tmp_path, families)
    canonical_last = sorted(roots, key=lambda path: os.fsencode(path))[-1]
    with generator.generation_output_lock(str(canonical_last)):
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="another strict-C generator owns",
        ):
            with admission.composite_generation_admission_snapshot(
                roots, expected_rows_by_family=1
            ):
                pytest.fail("active producer must reject composite")

    canonical_first = sorted(roots, key=lambda path: os.fsencode(path))[0]
    with admission.generation_root_admission_lock(canonical_first):
        pass


def test_composite_dispatch_drift_fails_closed(tmp_path, families, monkeypatch):
    roots = _roots(tmp_path, families)
    real_snapshot = admission._snapshot_preflighted_generation_root
    calls = 0

    def drifting_snapshot(*args, **kwargs):
        nonlocal calls
        result = real_snapshot(*args, **kwargs)
        calls += 1
        if calls == 1:
            monkeypatch.setattr(generator, "FAMILIES", list(families) + [_family])
        return result

    monkeypatch.setattr(
        admission, "_snapshot_preflighted_generation_root", drifting_snapshot
    )
    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="family registry"
    ):
        with admission.composite_generation_admission_snapshot(
            roots, expected_rows_by_family=1
        ):
            pytest.fail("dispatch drift must reject")


def test_composite_capabilities_are_exact_and_transaction_bound(
    tmp_path, families
):
    roots = _roots(tmp_path, families)
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as first:
        first_row = next(admission.iter_composite_candidate_rows(first))
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="live authenticated",
        ):
            admission.composite_snapshot_provenance(replace(first))
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="another snapshot or was mutated",
        ):
            admission.materialize_composite_candidate_row(
                first, replace(first_row)
            )
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as second:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="another snapshot or was mutated",
        ):
            admission.materialize_composite_candidate_row(second, first_row)


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_child_loses_capabilities_without_unlocking_parent(
    tmp_path, families, request
):
    if isolated_fork_inheritance_test(request.node.nodeid):
        return
    roots = _roots(tmp_path, families)
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as snapshot:
        row = next(admission.iter_composite_candidate_rows(snapshot))
        read_fd, write_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(read_fd)
            results = []
            try:
                admission.materialize_composite_candidate_row(snapshot, row)
            except admission.StrictCGenerationAdmissionError:
                results.append("capability-rejected")
            else:
                results.append("capability-escaped")
            try:
                with admission.generation_root_admission_lock(roots[0]):
                    results.append("parent-lock-lost")
            except admission.StrictCGenerationAdmissionError:
                results.append("parent-lock-held")
            os.write(write_fd, ",".join(results).encode("ascii"))
            os.close(write_fd)
            os._exit(0)
        os.close(write_fd)
        result = os.read(read_fd, 256).decode("ascii")
        os.close(read_fd)
        _, status = os.waitpid(pid, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        assert result == "capability-rejected,parent-lock-held"
        admission.materialize_composite_candidate_row(snapshot, row)


def test_currentness_detects_same_process_source_mutation(tmp_path, families):
    roots = _roots(tmp_path, families)
    with admission.composite_generation_admission_snapshot(
        roots, expected_rows_by_family=1
    ) as snapshot:
        shard = roots[0] / "candidates_0001.jsonl"
        shard.write_bytes(shard.read_bytes() + b" ")
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="changed after composite snapshot",
        ):
            admission.assert_composite_snapshot_current(snapshot)
