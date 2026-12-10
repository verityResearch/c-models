import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPTS = os.path.join(REPO, "scripts")
sys.path.insert(0, SCRIPTS)

import generate_candidates  # noqa: E402


def _single_skeleton_candidate(index, family_index=None, complexity=0):
    return {
        "instruction": f"i{index}",
        "topic": "finite family",
        "code": f"int f_{index}(void){{return {index};}}",
    }


def _saturation_cli_args(
        tmp_path, *, family_index=0, window=2, saturation=True,
        target_unique_skeletons=0, dupe_root=None):
    args = [
        "--out", str(tmp_path),
        "--family-index", str(family_index),
        "--per-file", "3",
        "--max-candidate-attempts", "10",
        "--complexity-window", str(window),
        "--sleep", "0",
    ]
    if saturation:
        args.append("--allow-structural-saturation")
    if target_unique_skeletons:
        args.extend([
            "--target-unique-skeletons", str(target_unique_skeletons)
        ])
    if dupe_root is not None:
        args.extend(["--dupe-root", str(dupe_root)])
    return args


def _target_cli_args(
        tmp_path, *, target=3, family_index=None, dupe_root=None):
    args = [
        "--out", str(tmp_path),
        "--per-file", "5",
        "--target-unique-skeletons", str(target),
        "--max-files", "1",
        "--max-candidate-attempts", "100",
        "--sleep", "0",
    ]
    if family_index is not None:
        args.extend(["--family-index", str(family_index)])
    if dupe_root is not None:
        args.extend(["--dupe-root", str(dupe_root)])
    return args


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("complexity_threshold", -0.01),
        ("complexity_threshold", 1.01),
        ("complexity_threshold", 10**10_000),
        ("max_topic_fraction", -0.01),
        ("max_topic_fraction", 1.01),
        ("max_topic_fraction", 10**10_000),
    ],
    ids=[
        "threshold-negative",
        "threshold-above-one",
        "threshold-overflow-int",
        "topic-negative",
        "topic-above-one",
        "topic-overflow-int",
    ],
)
def test_generation_request_validator_rejects_out_of_range_fractions(
    field, value
):
    request = generate_candidates.build_generation_request(
        family_index=0,
        per_file=1,
        max_candidate_attempts=1,
        allow_structural_saturation=False,
        auto_complexity=False,
        starting_complexity=0,
        max_complexity=3,
        complexity_window=2_000,
        complexity_threshold=1.0,
        target_unique_skeletons=0,
        max_topic_fraction=1.0,
        external_dupe_roots=(),
        external_skeletons=(),
    )
    assert generate_candidates._valid_generation_request(request)
    request[field] = value
    assert not generate_candidates._valid_generation_request(request)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("complexity_threshold", -0.01),
        ("complexity_threshold", 1.01),
        ("complexity_threshold", float("nan")),
        ("complexity_threshold", 10**10_000),
        ("max_topic_fraction", -0.01),
        ("max_topic_fraction", 1.01),
        ("max_topic_fraction", float("nan")),
        ("max_topic_fraction", 10**10_000),
    ],
    ids=[
        "threshold-negative",
        "threshold-above-one",
        "threshold-nan",
        "threshold-overflow-int",
        "topic-negative",
        "topic-above-one",
        "topic-nan",
        "topic-overflow-int",
    ],
)
def test_generation_request_builder_rejects_invalid_fractions(field, value):
    arguments = {
        "family_index": 0,
        "per_file": 1,
        "max_candidate_attempts": 1,
        "allow_structural_saturation": False,
        "auto_complexity": False,
        "starting_complexity": 0,
        "max_complexity": 3,
        "complexity_window": 2_000,
        "complexity_threshold": 0.5,
        "target_unique_skeletons": 0,
        "max_topic_fraction": 0.5,
        "external_dupe_roots": (),
        "external_skeletons": (),
    }
    arguments[field] = value
    with pytest.raises(ValueError, match="fractions must be finite"):
        generate_candidates.build_generation_request(**arguments)


def test_generation_request_rejects_retired_fallback_membership(
        monkeypatch):
    registry = tuple(generate_candidates.FAMILIES)
    selected_name = registry[0].__name__
    extra_name = "z_archived_fallback_family"
    supplied = (extra_name, selected_name, extra_name)
    with pytest.raises(ValueError, match="fallback routing has been removed"):
        generate_candidates.build_generation_request(
            family_index=0,
            per_file=1,
            max_candidate_attempts=1,
            allow_structural_saturation=False,
            auto_complexity=False,
            starting_complexity=0,
            max_complexity=0,
            complexity_window=8,
            complexity_threshold=0.0,
            target_unique_skeletons=0,
            max_topic_fraction=0.0,
            external_dupe_roots=(),
            external_skeletons=(),
            family_registry=registry,
            fallback_policy=supplied,
        )


def test_write_candidates_uses_manual_complexity_without_auto(monkeypatch, tmp_path):
    calls = []

    def fake_build_candidate(index, family_index=None, complexity=0):
        calls.append((index, family_index, complexity))
        name = ["alpha", "beta"][index]
        return {
            "instruction": f"i{index}",
            "code": f"int {name}(void){{return {index};}}",
        }

    monkeypatch.setattr(generate_candidates, "build_candidate", fake_build_candidate)

    generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=2,
        family_index=7,
        complexity=2,
        max_candidate_attempts=10,
    )

    assert calls == [(0, 7, 2), (1, 7, 2)]


def test_write_candidates_attempt_stride_prevents_cross_file_replays(monkeypatch, tmp_path):
    calls = []

    def fake_build_candidate(index, family_index=None, complexity=0):
        calls.append(index)
        body = " ".join("x = x + 1;" for _ in range(index + 1))
        return {
            "instruction": f"i{index}",
            "topic": "T",
            "code": f"int f_{index}(int x){{{body} return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "build_candidate", fake_build_candidate)
    seen = {
        generate_candidates.code_skeleton(
            "int f_0(int x){x = x + 1; return x;}"
        )
    }

    generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=2,
        seen_skeletons=seen,
        max_candidate_attempts=4,
    )
    generate_candidates.write_candidates_file(
        str(tmp_path),
        index=1,
        num_candidates=2,
        seen_skeletons=seen,
        max_candidate_attempts=4,
    )

    assert calls == [0, 1, 2, 4, 5]


def test_fixed_row_writer_still_fails_when_skeleton_space_exhausts(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )

    with pytest.raises(RuntimeError, match="skeleton space appears exhausted"):
        generate_candidates.write_candidates_file(
            str(tmp_path),
            index=0,
            num_candidates=3,
            family_index=0,
            max_candidate_attempts=3,
        )

    assert not (tmp_path / "candidates_0000.jsonl").exists()
    assert not list(tmp_path.glob("*.structural_saturation.json"))


def test_controlled_saturation_publishes_bound_partial_and_resumes_terminally(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = generate_candidates.write_candidates_file(
        str(tmp_path),
        index=1,
        num_candidates=3,
        family_index=0,
        max_candidate_attempts=3,
        allow_structural_saturation=True,
    )
    rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
    marker = Path(generate_candidates._structural_saturation_marker(path))
    payload = json.loads(marker.read_text(encoding="utf-8"))

    assert len(rows) == 1
    assert payload["kind"] == "structural_saturation"
    assert payload["reason"] == "max_candidate_attempts"
    assert payload["line_count"] == 1
    assert payload["requested_line_count"] == 3
    assert payload["attempts"] == 3
    assert payload["file_sha256"] == generate_candidates._file_sha256(path)

    # A short, marked terminal shard is complete and remains the terminal result
    # on resume instead of being deleted or followed by another shard.
    generate_candidates.clean_incomplete_files(str(tmp_path), per_file=3)
    terminal_path, terminal = generate_candidates.latest_structural_saturation(
        str(tmp_path)
    )
    assert terminal_path == path
    assert terminal == payload


def test_fixed_tier_saturation_stops_after_zero_novelty_window(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=5,
        family_index=0,
        max_candidate_attempts=1000,
        allow_structural_saturation=True,
        structural_saturation_window=4,
    )
    payload = generate_candidates._read_structural_saturation_marker(path)

    # First proposal is new; four subsequent duplicate proposals prove a full
    # zero-novelty fixed-tier window. Do not burn the remaining 995 attempts.
    assert payload["reason"] == "novelty_window_exhausted"
    assert payload["attempts"] == 5
    assert payload["line_count"] == 1
    assert payload["complexity"] == 0


def test_fixed_tier_saturation_does_not_short_stop_fillable_family(
        monkeypatch, tmp_path):
    def varied_candidate(index, family_index=None, complexity=0):
        branches = " ".join("if (x) x--;" for _ in range(index + 1))
        return {
            "instruction": f"i{index}",
            "topic": "fillable family",
            "code": f"int f_{index}(int x){{{branches} return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "build_candidate", varied_candidate)
    path = generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=4,
        family_index=0,
        max_candidate_attempts=100,
        allow_structural_saturation=True,
        structural_saturation_window=2,
    )

    assert len(Path(path).read_text(encoding="utf-8").splitlines()) == 4
    assert not Path(generate_candidates._structural_saturation_marker(path)).exists()


def test_auto_max_tier_requires_full_zero_novelty_window():
    auto = {
        "complexity": 1,
        "max_complexity": 1,
        "window_size": 3,
        "threshold": 0.75,
        "seen": set(),
        "window": generate_candidates.deque(maxlen=3),
    }

    assert not generate_candidates._auto_record_skeleton(auto, "new", True)
    assert not generate_candidates._auto_record_skeleton(auto, "dup-1", False)
    # Rate 1/3 is below threshold, but the family is still productive.
    assert not generate_candidates._auto_record_skeleton(auto, "dup-2", False)
    # Only a complete zero-novelty window is terminal.
    assert generate_candidates._auto_record_skeleton(auto, "dup-3", False)


def test_saturation_marker_fails_closed_after_partial_shard_changes(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = generate_candidates.write_candidates_file(
        str(tmp_path),
        index=1,
        num_candidates=3,
        family_index=0,
        max_candidate_attempts=3,
        allow_structural_saturation=True,
    )
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("\n")

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.clean_incomplete_files(str(tmp_path), per_file=3)


def test_saturation_marker_rejects_request_telemetry_contradiction(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=3,
        family_index=0,
        max_candidate_attempts=3,
        allow_structural_saturation=True,
    )
    marker = Path(generate_candidates._structural_saturation_marker(path))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["requested_line_count"] = 4
    marker.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.latest_structural_saturation(str(tmp_path))


def test_saturation_marker_rejects_renamed_candidate_shard(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = Path(generate_candidates.write_candidates_file(
        str(tmp_path),
        index=0,
        num_candidates=3,
        family_index=0,
        max_candidate_attempts=3,
        allow_structural_saturation=True,
    ))
    marker = Path(generate_candidates._structural_saturation_marker(str(path)))
    renamed = tmp_path / "candidates_0001.jsonl"
    renamed_marker = Path(
        generate_candidates._structural_saturation_marker(str(renamed))
    )
    path.rename(renamed)
    marker.rename(renamed_marker)

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.latest_structural_saturation(str(tmp_path))


def test_cli_saturation_resume_requires_same_family_request(tmp_path):
    assert generate_candidates.main(_saturation_cli_args(tmp_path)) == 0

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(
            _saturation_cli_args(tmp_path, family_index=1)
        )


def test_cli_saturation_resume_rejects_disabling_saturation(tmp_path):
    assert generate_candidates.main(_saturation_cli_args(tmp_path)) == 0

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(
            _saturation_cli_args(tmp_path, saturation=False)
        )


def test_cli_saturation_resume_requires_same_generation_config(tmp_path):
    assert generate_candidates.main(_saturation_cli_args(tmp_path)) == 0

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(_saturation_cli_args(tmp_path, window=3))


def test_cli_saturation_resume_binds_external_duplicate_state(tmp_path):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()
    args = _saturation_cli_args(output, dupe_root=external)
    assert generate_candidates.main(args) == 0

    (external / "candidates_0001.jsonl").write_text(
        json.dumps({"code": "int distinct_shape(int x){if(x) return 1; return 2;}"})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(args)


def test_cli_corrupt_saturation_marker_fails_before_met_target(tmp_path):
    assert generate_candidates.main(_saturation_cli_args(tmp_path)) == 0
    marker = next(tmp_path.glob("*.structural_saturation.json"))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["file_sha256"] = "0" * 64
    marker.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(
            _saturation_cli_args(tmp_path, target_unique_skeletons=1)
        )


def test_cli_valid_saturation_resume_is_byte_identical(tmp_path):
    args = _saturation_cli_args(tmp_path)
    assert generate_candidates.main(args) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    marker = next(tmp_path.glob("*.structural_saturation.json"))
    before = (shard.read_bytes(), marker.read_bytes())

    assert generate_candidates.main(args) == 0
    assert (shard.read_bytes(), marker.read_bytes()) == before

def test_cli_target_marker_rejects_family_drift(tmp_path):
    assert generate_candidates.main(_target_cli_args(tmp_path)) == 0

    with pytest.raises(RuntimeError, match="target-stop marker"):
        generate_candidates.main(
            _target_cli_args(tmp_path, family_index=1)
        )


def test_cli_target_marker_rejects_forged_target_payload(tmp_path):
    assert generate_candidates.main(_target_cli_args(tmp_path)) == 0
    marker = next(tmp_path.glob("*.target_stop.json"))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["target_unique_skeletons"] = 999
    marker.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RuntimeError, match="target-stop marker"):
        generate_candidates.main(_target_cli_args(tmp_path))


def test_cli_target_marker_rejects_resigned_rewritten_target_count(tmp_path):
    args = _target_cli_args(tmp_path, target=3)
    assert generate_candidates.main(args) == 0
    marker = next(tmp_path.glob("*.target_stop.json"))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["target_unique_skeletons"] = 1
    payload["generation_request"]["target_unique_skeletons"] = 1
    payload["generation_request_sha256"] = (
        generate_candidates._canonical_json_sha256(
            payload["generation_request"]
        )
    )
    payload.pop("marker_sha256")
    payload["marker_sha256"] = generate_candidates._canonical_json_sha256(
        payload
    )
    marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="deterministic replay mismatch"):
        generate_candidates.main(args)


def test_cli_target_marker_rejects_resigned_removed_middle_proposal(tmp_path):
    assert generate_candidates.main(
        _target_cli_args(tmp_path, target=3)
    ) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    marker_path = next(tmp_path.glob("*.target_stop.json"))
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    rows = [
        json.loads(line)
        for line in shard.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 3
    removed_local_index = rows[1]["generation_provenance"]["local_index"]
    retained_rows = [rows[0], rows[2]]
    assert (
        retained_rows[0]["generation_provenance"]["local_index"]
        < removed_local_index
        < retained_rows[1]["generation_provenance"]["local_index"]
    )
    shard.write_text(
        "".join(json.dumps(row) + "\n" for row in retained_rows),
        encoding="utf-8",
    )
    seen = {
        generate_candidates.code_skeleton(row["code"])
        for row in retained_rows
    }

    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    marker.update({
        "line_count": len(retained_rows),
        "target_unique_skeletons": len(seen),
        "unique_skeletons": len(seen),
        "file_size_bytes": shard.stat().st_size,
        "file_sha256": generate_candidates._file_sha256(shard),
        "structural_state_sha256": (
            generate_candidates._structural_state_sha256(seen)
        ),
    })
    marker["generation_request"]["target_unique_skeletons"] = len(seen)
    marker["generation_request_sha256"] = (
        generate_candidates._canonical_json_sha256(
            marker["generation_request"]
        )
    )
    marker.pop("marker_sha256")
    marker["marker_sha256"] = generate_candidates._canonical_json_sha256(
        marker
    )
    marker_path.write_text(json.dumps(marker) + "\n", encoding="utf-8")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state.update({
        "last_file_sha256": generate_candidates._file_sha256(shard),
        "unique_skeletons": len(seen),
        "structural_state_sha256": (
            generate_candidates._structural_state_sha256(seen)
        ),
        "candidate_chain_sha256": generate_candidates._extend_candidate_chain(
            generate_candidates._EMPTY_CANDIDATE_CHAIN_SHA256,
            generate_candidates._candidate_shard_semantic_sha256(
                retained_rows
            ),
        ),
    })
    state.pop("state_sha256")
    state["state_sha256"] = generate_candidates._canonical_json_sha256(state)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="deterministic replay mismatch"):
        generate_candidates.main(
            _target_cli_args(tmp_path, target=len(seen))
        )


def test_cli_target_marker_rejects_bound_shard_mutation(tmp_path):
    assert generate_candidates.main(_target_cli_args(tmp_path)) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    rows = shard.read_text(encoding="utf-8").splitlines()
    row = json.loads(rows[0])
    row["code"] += " /* post-publication mutation */"
    rows[0] = json.dumps(row)
    shard.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="target-stop marker"):
        generate_candidates.main(_target_cli_args(tmp_path))


def test_cli_multiple_target_increases_remain_terminal_and_byte_stable(tmp_path):
    assert generate_candidates.main(_target_cli_args(tmp_path, target=3)) == 0
    assert generate_candidates.main(_target_cli_args(tmp_path, target=4)) == 0
    before = {
        path.name: path.read_bytes()
        for path in tmp_path.glob("candidates_*")
    }

    assert generate_candidates.main(_target_cli_args(tmp_path, target=4)) == 0
    assert {
        path.name: path.read_bytes()
        for path in tmp_path.glob("candidates_*")
    } == before


def test_cli_auto_complexity_target_marker_replays_scheduler_state(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = "if(x)x++;" * (complexity + 1)
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path),
        "--family-index", "0",
        "--per-file", "5",
        "--max-candidate-attempts", "20",
        "--auto-complexity",
        "--complexity", "0",
        "--max-complexity", "3",
        "--complexity-window", "2",
        "--complexity-threshold", "0.6",
        "--target-unique-skeletons", "2",
        "--sleep", "0",
    ]

    assert generate_candidates.main(args) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    marker = next(tmp_path.glob("*.target_stop.json"))
    before = (shard.read_bytes(), marker.read_bytes())
    rows = [json.loads(line) for line in shard.read_text().splitlines()]
    assert [
        row["generation_provenance"]["complexity"] for row in rows
    ] == [0, 1]

    assert generate_candidates.main(args) == 0
    assert (shard.read_bytes(), marker.read_bytes()) == before

    higher_target_args = list(args)
    target_position = higher_target_args.index("--target-unique-skeletons") + 1
    higher_target_args[target_position] = "3"
    assert generate_candidates.main(higher_target_args) == 0
    marker_paths = sorted(tmp_path.glob("*.target_stop.json"))
    assert len(marker_paths) == 2
    before_higher_resume = {
        path.name: path.read_bytes()
        for path in tmp_path.glob("candidates_*")
    }

    assert generate_candidates.main(higher_target_args) == 0
    assert {
        path.name: path.read_bytes()
        for path in tmp_path.glob("candidates_*")
    } == before_higher_resume


def test_cli_target_growth_rejects_resigned_forged_auto_scheduler(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = "if(x)x++;" * (complexity + 1)
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path),
        "--family-index", "0",
        "--per-file", "5",
        "--max-candidate-attempts", "20",
        "--auto-complexity",
        "--complexity", "0",
        "--max-complexity", "3",
        "--complexity-window", "2",
        "--complexity-threshold", "0.6",
        "--target-unique-skeletons", "2",
        "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert (state["complexity"], state["window"]) == (1, [1])
    state["complexity"] = 3
    state["window"] = []
    state.pop("state_sha256")
    state["state_sha256"] = generate_candidates._canonical_json_sha256(state)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")

    higher_target_args = list(args)
    target_position = higher_target_args.index("--target-unique-skeletons") + 1
    higher_target_args[target_position] = "3"
    with pytest.raises(
            RuntimeError,
            match=r"scheduler does not bind deterministic generation replay",
    ):
        generate_candidates.main(higher_target_args)

    assert len(list(tmp_path.glob("candidates_*.jsonl"))) == 1


def test_cli_ordinary_auto_resume_rejects_resigned_forged_scheduler(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = "if(x)x++;" * (complexity + 1)
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path),
        "--family-index", "0",
        "--per-file", "2",
        "--max-files", "1",
        "--max-candidate-attempts", "20",
        "--auto-complexity",
        "--complexity", "0",
        "--max-complexity", "3",
        "--complexity-window", "2",
        "--complexity-threshold", "0.6",
        "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    assert not list(tmp_path.glob("*.target_stop.json"))
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    assert (state["complexity"], state["window"]) == (1, [1])
    state["complexity"] = 3
    state["window"] = []
    state.pop("state_sha256")
    state["state_sha256"] = generate_candidates._canonical_json_sha256(state)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")

    with pytest.raises(
            RuntimeError,
            match=r"scheduler does not bind deterministic generation replay",
    ):
        generate_candidates.main(args)

    assert len(list(tmp_path.glob("candidates_*.jsonl"))) == 1


def test_cli_ordinary_auto_interrupted_resume_is_byte_exact(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = "if(x)x++;" * (complexity + 1)
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"

    def args(output, max_files):
        return [
            "--out", str(output),
            "--family-index", "0",
            "--per-file", "2",
            "--max-files", str(max_files),
            "--max-candidate-attempts", "20",
            "--auto-complexity",
            "--complexity", "0",
            "--max-complexity", "3",
            "--complexity-window", "2",
            "--complexity-threshold", "0.6",
            "--sleep", "0",
        ]

    assert generate_candidates.main(args(uninterrupted, 2)) == 0
    assert generate_candidates.main(args(resumed, 1)) == 0
    assert generate_candidates.main(args(resumed, 1)) == 0

    for name in (
            "candidates_0001.jsonl", "candidates_0002.jsonl",
            generate_candidates.GENERATION_STATE_NAME):
        assert (resumed / name).read_bytes() == (uninterrupted / name).read_bytes()


def test_cli_target_marker_replay_preserves_topic_cap_skip(
        monkeypatch, tmp_path):
    def hot_a(index):
        return {
            "instruction": f"hot a {index}",
            "topic": "hot",
            "code": f"int f_{index}(int x){{if(x)x++;return x;}}",
        }

    def hot_b(index):
        return {
            "instruction": f"hot b {index}",
            "topic": "hot",
            "code": (
                f"int f_{index}(int x){{if(x)x++;if(x>1)x--;return x;}}"
            ),
        }

    def cold(index):
        return {
            "instruction": f"cold {index}",
            "topic": "cold",
            "code": f"int f_{index}(int x){{while(x>2)x--;return x;}}",
        }

    monkeypatch.setattr(
        generate_candidates, "FAMILIES", [hot_a, hot_b, cold]
    )
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path),
        "--per-file", "3",
        "--max-candidate-attempts", "12",
        "--max-topic-fraction", "0.25",
        "--target-unique-skeletons", "2",
        "--sleep", "0",
    ]

    assert generate_candidates.main(args) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    rows = [json.loads(line) for line in shard.read_text().splitlines()]
    # The second proposal is structurally novel but rejected by the hot-topic
    # cap. Exact replay must retain the legitimate local-index gap.
    assert [
        row["generation_provenance"]["local_index"] for row in rows
    ] == [12, 14]

    assert generate_candidates.main(args) == 0


def test_cli_rejects_corrupt_nonterminal_candidate_row_before_append(tmp_path):
    assert generate_candidates.main(_target_cli_args(tmp_path)) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    rows = shard.read_text(encoding="utf-8").splitlines()
    rows[0] = "{corrupt"
    shard.write_text("\n".join(rows) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"candidate.*:1"):
        generate_candidates.main(_target_cli_args(tmp_path, target=4))
    assert len(list(tmp_path.glob("candidates_*.jsonl"))) == 1


def test_cli_missing_committed_target_marker_preserves_shard(tmp_path):
    args = _target_cli_args(tmp_path)
    assert generate_candidates.main(args) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    marker = next(tmp_path.glob("*.target_stop.json"))
    shard_before = shard.read_bytes()
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    state_before = state_path.read_bytes()
    marker.unlink()

    with pytest.raises(
            RuntimeError,
            match=r"committed by durable generation state.*refusing to delete",
    ):
        generate_candidates.main(args)

    assert shard.read_bytes() == shard_before
    assert state_path.read_bytes() == state_before


def test_cli_valid_line_truncation_preserves_committed_shard(tmp_path):
    args = [
        "--out", str(tmp_path),
        "--per-file", "3",
        "--max-files", "1",
        "--max-candidate-attempts", "100",
        "--max-topic-fraction", "0",
        "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    shard = next(tmp_path.glob("candidates_*.jsonl"))
    rows = shard.read_text(encoding="utf-8").splitlines()
    assert len(rows) == 3
    shard.write_text("\n".join(rows[:-1]) + "\n", encoding="utf-8")
    truncated_bytes = shard.read_bytes()
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    state_before = state_path.read_bytes()

    with pytest.raises(
            RuntimeError,
            match=r"committed by durable generation state.*refusing to delete",
    ):
        generate_candidates.main(args)

    assert shard.read_bytes() == truncated_bytes
    assert state_path.read_bytes() == state_before


def test_cli_rejects_malformed_explicit_duplicate_root(tmp_path):
    output = tmp_path / "output"
    duplicate_root = tmp_path / "duplicates.jsonl"
    duplicate_root.write_text("{corrupt\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"duplicates\.jsonl:1"):
        generate_candidates.main(
            _target_cli_args(output, dupe_root=duplicate_root)
        )


def test_cli_rejects_missing_explicit_duplicate_root_before_output(tmp_path):
    output = tmp_path / "output"
    missing = tmp_path / "missing"

    with pytest.raises(RuntimeError, match="duplicate root does not exist"):
        generate_candidates.main(
            _target_cli_args(output, dupe_root=missing)
        )

    assert not output.exists()


def test_saturation_resume_rejects_same_name_family_implementation_drift(
        monkeypatch, tmp_path):
    def old_family(index):
        return {
            "instruction": f"old {index}",
            "topic": "finite",
            "code": f"int f_{index}(void){{return {index};}}",
        }

    def new_family(index):
        branches = " ".join("if(x) x++;" for _ in range(index % 7 + 1))
        return {
            "instruction": f"new {index}",
            "topic": "finite",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    for family in (old_family, new_family):
        family.__module__ = "stable_family_module"
        family.__name__ = "stable_family"
        family.__qualname__ = "stable_family"

    monkeypatch.setattr(generate_candidates, "FAMILIES", [old_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = _saturation_cli_args(tmp_path)
    assert generate_candidates.main(args) == 0

    monkeypatch.setattr(generate_candidates, "FAMILIES", [new_family])
    generate_candidates._ACCEPTS_CX.clear()
    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.main(args)


def test_semantic_code_identity_ignores_recursive_code_filenames(tmp_path):
    source = (
        "def stable_family(index):\n"
        "    def inner(value):\n"
        "        try:\n"
        "            return value + 1\n"
        "        except TypeError:\n"
        "            return 0\n"
        "    return inner(index)\n"
    )

    def compile_copy(root):
        path = root / "scripts" / "topic_families" / "family.py"
        path.parent.mkdir(parents=True)
        path.write_text(source, encoding="utf-8")
        namespace = {"__name__": "copied_family"}
        exec(compile(source, str(path), "exec"), namespace)
        return namespace["stable_family"]

    first = compile_copy(tmp_path / "checkout-a")
    second = compile_copy(tmp_path / "checkout-b")
    assert first.__code__.co_filename != second.__code__.co_filename
    assert generate_candidates._semantic_code_sha256(first.__code__) == (
        generate_candidates._semantic_code_sha256(second.__code__)
    )
    assert generate_candidates._callable_source_record(first) == (
        generate_candidates._callable_source_record(second)
    )


def test_saturation_marker_rejects_unbound_unique_count_mutation(
        monkeypatch, tmp_path):
    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    path = generate_candidates.write_candidates_file(
        str(tmp_path), 0, 3, family_index=0,
        max_candidate_attempts=3, allow_structural_saturation=True,
    )
    marker = Path(generate_candidates._structural_saturation_marker(path))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["unique_skeletons"] += 1
    marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="does not bind"):
        generate_candidates.latest_structural_saturation(str(tmp_path))


def test_saturation_resume_replays_attempt_boundary_even_with_rehashed_marker(
        tmp_path):
    args = _saturation_cli_args(tmp_path)
    assert generate_candidates.main(args) == 0
    marker = next(tmp_path.glob("*.structural_saturation.json"))
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["attempts"] += 1
    payload.pop("marker_sha256")
    payload["marker_sha256"] = generate_candidates._canonical_json_sha256(
        payload
    )
    marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="deterministic replay mismatch"):
        generate_candidates.main(args)


def test_markerless_resume_rejects_nontrailing_short_shard(tmp_path):
    _write_candidate_file(tmp_path, index=1, rows=2)
    _write_candidate_file(tmp_path, index=2, rows=4)
    (tmp_path / ".attempt_stride").write_text("400", encoding="utf-8")

    with pytest.raises(SystemExit, match="inconsistent line counts"):
        generate_candidates.enforce_per_file_consistency(str(tmp_path), 4)
    assert not (tmp_path / ".per_file").exists()


def test_resume_rejects_candidate_index_gap(tmp_path):
    _write_candidate_file(tmp_path, index=1, rows=2)
    _write_candidate_file(tmp_path, index=3, rows=2)
    (tmp_path / ".per_file").write_text("2", encoding="utf-8")
    (tmp_path / ".attempt_stride").write_text("200", encoding="utf-8")

    with pytest.raises(RuntimeError, match="non-contiguous"):
        generate_candidates.enforce_per_file_consistency(str(tmp_path), 2)


def test_cli_rejects_shard_topology_that_starts_after_one(tmp_path):
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "1",
        "--max-candidate-attempts", "10", "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    (tmp_path / "candidates_0001.jsonl").rename(
        tmp_path / "candidates_0002.jsonl"
    )

    with pytest.raises(RuntimeError, match="start at index 1"):
        generate_candidates.main(args)


def test_cleaner_rejects_shard_topology_that_starts_after_one(tmp_path):
    _write_candidate_file(tmp_path, index=2, rows=1)

    with pytest.raises(RuntimeError, match="start at index 1"):
        generate_candidates.clean_incomplete_files(str(tmp_path), per_file=1)


def test_cli_replays_row_provenance_before_resume(tmp_path):
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "1",
        "--max-candidate-attempts", "10", "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    shard = tmp_path / "candidates_0001.jsonl"
    row = json.loads(shard.read_text(encoding="utf-8"))
    row["generation_provenance"]["local_index"] += 1
    shard.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="provenance replay mismatch"):
        generate_candidates.main(args)


def test_cli_rejects_exact_fixed_tier_row_from_unrequested_complexity(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = " ".join("if(x) x++;" for _ in range(complexity + 1))
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "1",
        "--max-candidate-attempts", "10", "--complexity", "0",
        "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    shard = tmp_path / "candidates_0001.jsonl"
    original = json.loads(shard.read_text(encoding="utf-8"))
    local_index = original["generation_provenance"]["local_index"]
    replacement = generate_candidates.build_candidate(
        local_index, family_index=0, complexity=3
    )
    shard.write_text(json.dumps(replacement) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="complexity provenance"):
        generate_candidates.main(args)


def test_auto_complexity_crosses_full_shard_boundary_without_config_drift(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = " ".join("if(x) x++;" for _ in range(complexity + 1))
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "2", "--max-files", "2",
        "--max-candidate-attempts", "10", "--auto-complexity",
        "--complexity", "0", "--max-complexity", "3",
        "--complexity-window", "2", "--complexity-threshold", "0.6",
        "--allow-structural-saturation", "--sleep", "0",
    ]

    assert generate_candidates.main(args) == 0
    shards = sorted(tmp_path.glob("candidates_*.jsonl"))
    assert len(shards) == 2
    state = generate_candidates.read_generation_state(
        str(tmp_path),
        generate_candidates.build_generation_request(
            family_index=0, per_file=2, max_candidate_attempts=10,
            allow_structural_saturation=True, auto_complexity=True,
            starting_complexity=0, max_complexity=3,
            complexity_window=2, complexity_threshold=0.6,
            target_unique_skeletons=0,
        ),
    )
    assert state["last_file_index"] == 2
    assert state["complexity"] == 3


def test_auto_state_chain_binds_older_completed_shards(monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        branches = "if(x)x++;" * max(1, index // 10)
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            # Complexity deliberately changes prose only, so structural-state
            # hashing cannot detect the replacement; the row chain must.
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "2",
        "--max-candidate-attempts", "10", "--auto-complexity",
        "--complexity", "0", "--max-complexity", "3",
        "--complexity-window", "2", "--complexity-threshold", "0.5",
        "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    first = tmp_path / "candidates_0001.jsonl"
    original = json.loads(first.read_text(encoding="utf-8"))
    local_index = original["generation_provenance"]["local_index"]
    replacement = generate_candidates.build_candidate(local_index, 0, 1)
    first.write_text(json.dumps(replacement) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="generation state does not bind"):
        generate_candidates.main(args)


def test_auto_generation_state_rejects_resigned_below_start_complexity(
        monkeypatch, tmp_path):
    def tiered_family(index, complexity=0):
        return {
            "instruction": f"i{index} c{complexity}",
            "topic": "tiered",
            "code": f"int f_{index}(int x){{if(x)x+={complexity + 1};return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [tiered_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "1",
        "--max-candidate-attempts", "10", "--auto-complexity",
        "--complexity", "2", "--max-complexity", "3",
        "--complexity-window", "2", "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    state_path = tmp_path / generate_candidates.GENERATION_STATE_NAME
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["complexity"] = 1
    state.pop("state_sha256")
    state["state_sha256"] = generate_candidates._canonical_json_sha256(state)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="generation state does not bind"):
        generate_candidates.main(args)


def test_generation_state_chain_binds_older_fixed_shard_substitution(
        monkeypatch, tmp_path):
    def fixed_family(index):
        branches = "if(x)x++;" * max(1, index // 10)
        return {
            "instruction": f"i{index}",
            "topic": "fixed",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [fixed_family])
    generate_candidates._ACCEPTS_CX.clear()
    args = [
        "--out", str(tmp_path), "--family-index", "0",
        "--per-file", "1", "--max-files", "2",
        "--max-candidate-attempts", "10", "--sleep", "0",
    ]
    assert generate_candidates.main(args) == 0
    first = tmp_path / "candidates_0001.jsonl"
    original = json.loads(first.read_text(encoding="utf-8"))
    original_index = original["generation_provenance"]["local_index"]
    replacement = generate_candidates.build_candidate(
        original_index + 1, family_index=0, complexity=0
    )
    assert generate_candidates.code_skeleton(replacement["code"]) == (
        generate_candidates.code_skeleton(original["code"])
    )
    first.write_text(json.dumps(replacement) + "\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="generation state does not bind"):
        generate_candidates.main(args)


def test_generation_recovery_removes_markers_then_fsyncs_before_shard(
        monkeypatch, tmp_path):
    shard = _write_candidate_file(tmp_path, index=1, rows=1)
    target = Path(generate_candidates._target_stop_marker(str(shard)))
    saturation = Path(
        generate_candidates._structural_saturation_marker(str(shard))
    )
    target.write_text("marker", encoding="utf-8")
    saturation.write_text("marker", encoding="utf-8")
    state = _write_recovery_journal(tmp_path, shard)
    events = []
    real_remove = generate_candidates.os.remove

    def recording_remove(path):
        events.append(("remove", Path(path).name))
        return real_remove(path)

    monkeypatch.setattr(generate_candidates.os, "remove", recording_remove)
    monkeypatch.setattr(
        generate_candidates,
        "_fsync_directory",
        lambda path: events.append(("fsync", Path(path).name)),
    )
    generate_candidates.recover_generation_transaction(
        str(tmp_path), state
    )

    assert events == [
        ("remove", target.name),
        ("remove", saturation.name),
        ("fsync", tmp_path.name),
        ("remove", shard.name),
        ("fsync", tmp_path.name),
        ("remove", generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME),
        ("fsync", tmp_path.name),
    ]
    assert not shard.exists() and not target.exists() and not saturation.exists()


def test_generation_recovery_is_idempotent_after_marker_first_interruption(
        monkeypatch, tmp_path):
    shard = _write_candidate_file(tmp_path, index=1, rows=1)
    target = Path(generate_candidates._target_stop_marker(str(shard)))
    saturation = Path(
        generate_candidates._structural_saturation_marker(str(shard))
    )
    target.write_text("marker", encoding="utf-8")
    saturation.write_text("marker", encoding="utf-8")
    state = _write_recovery_journal(tmp_path, shard)
    real_remove = generate_candidates.os.remove
    interrupted = {"done": False}

    def interrupt_once(path):
        if Path(path) == shard and not interrupted["done"]:
            interrupted["done"] = True
            raise OSError("simulated interruption after marker fsync")
        return real_remove(path)

    monkeypatch.setattr(generate_candidates.os, "remove", interrupt_once)
    with pytest.raises(OSError, match="simulated interruption"):
        generate_candidates.recover_generation_transaction(
            str(tmp_path), state
        )
    assert shard.exists() and not target.exists() and not saturation.exists()

    generate_candidates.recover_generation_transaction(
        str(tmp_path), state
    )
    assert not shard.exists()


@pytest.mark.parametrize("bad_name", [
    "candidates_bad.jsonl", "candidates_01.jsonl", "candidates_00001.jsonl",
])
def test_candidate_discovery_rejects_noncanonical_names(tmp_path, bad_name):
    (tmp_path / bad_name).write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="candidate shard filename"):
        generate_candidates._candidate_indexed_paths(str(tmp_path))


def test_cli_rejects_obsolete_auto_state_without_silent_migration(tmp_path):
    legacy = tmp_path / generate_candidates.LEGACY_AUTO_COMPLEXITY_STATE_NAME
    legacy.write_text("{}\n", encoding="utf-8")

    with pytest.raises(RuntimeError, match="obsolete auto-complexity state"):
        generate_candidates.main([
            "--out", str(tmp_path), "--per-file", "1",
            "--max-files", "1", "--sleep", "0",
        ])
    assert not (tmp_path / generate_candidates.GENERATION_STATE_NAME).exists()


def test_resume_marker_persistence_failure_blocks_candidate_publication(tmp_path):
    (tmp_path / ".per_file").mkdir()

    with pytest.raises(OSError):
        generate_candidates.main([
            "--out", str(tmp_path), "--per-file", "1",
            "--max-files", "1", "--sleep", "0",
        ])

    assert not list(tmp_path.glob("candidates_*.jsonl"))
    assert not (tmp_path / ".attempt_stride").exists()


@pytest.mark.parametrize("per_file", ["0", "-1"])
def test_cli_rejects_nonpositive_per_file_without_artifacts(tmp_path, per_file):
    with pytest.raises(SystemExit):
        generate_candidates.main([
            "--out", str(tmp_path), "--per-file", per_file,
            "--max-files", "1", "--sleep", "0",
        ])

    assert not tmp_path.exists() or not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "option,value",
    [(option, value)
     for option in ("--sleep", "--max-mib")
     for value in ("-1", "-0.1", "nan", "NaN", "inf", "-inf", "Infinity", "1e309")]
    + [(option, value)
       for option in ("--max-files", "--max-candidate-attempts")
       for value in ("-1", "-10")],
)
def test_cli_rejects_invalid_resource_values_before_ownership(
    tmp_path, monkeypatch, capsys, option, value,
):
    output = tmp_path / "not-created"

    def forbidden_lock(path):
        raise AssertionError("invalid CLI value reached output ownership")

    monkeypatch.setattr(generate_candidates, "generation_output_lock", forbidden_lock)
    with pytest.raises(SystemExit) as exc:
        generate_candidates.main(["--out", str(output), f"{option}={value}"])

    assert exc.value.code == 2
    assert option in capsys.readouterr().err
    assert not output.exists()
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "resource_args",
    [[]]
    + [[f"{option}={value}"]
       for option in ("--sleep", "--max-mib")
       for value in ("0", "0.2", "16")]
    + [[f"{option}={value}"]
       for option in ("--max-files", "--max-candidate-attempts")
       for value in ("0", "1", "1600")],
)
def test_cli_accepts_valid_resource_values_before_ownership(
    tmp_path, monkeypatch, resource_args,
):
    output = tmp_path / "not-created"

    def stop_at_lock(path):
        assert path == str(output)
        raise RuntimeError("output-lock boundary reached")

    monkeypatch.setattr(generate_candidates, "generation_output_lock", stop_at_lock)
    with pytest.raises(RuntimeError, match="output-lock boundary reached"):
        generate_candidates.main(["--out", str(output), *resource_args])

    assert not output.exists()
    assert not list(tmp_path.iterdir())


def test_size_estimator_uses_writer_attempt_stride(monkeypatch):
    seen = []

    def fake_build_candidate(idx, family_index=None, complexity=0):
        seen.append(idx)
        return {"candidate": idx}

    monkeypatch.setattr(generate_candidates, "build_candidate", fake_build_candidate)

    generate_candidates.estimate_candidates_file_mib(
        index=2,
        num_candidates=5,
        max_candidate_attempts=17,
    )

    assert seen == [34, 36, 38]


def _write_candidate_file(tmp_path, index=1, rows=2):
    path = tmp_path / f"candidates_{index:04d}.jsonl"
    with path.open("w", encoding="utf-8") as fh:
        for i in range(rows):
            fh.write(
                '{"instruction":"i%d","topic":"T","code":"int f_%d(void){return %d;}"}\n'
                % (i, index * 100 + i, i)
            )
    return path


def _write_recovery_journal(tmp_path, shard, last_file_index=0):
    state = {
        "last_file_index": last_file_index,
        "generation_contract_sha256": "1" * 64,
    }
    state_text = json.dumps(state, sort_keys=True) + "\n"
    (tmp_path / generate_candidates.GENERATION_STATE_NAME).write_text(
        state_text, encoding="utf-8"
    )
    context = {
        "output_dir": str(tmp_path),
        "generation_contract_sha256": state["generation_contract_sha256"],
        "initial_state_sha256": generate_candidates._text_sha256(state_text),
        "initial_last_file_index": last_file_index,
    }
    temp_path = tmp_path / f".{shard.name}.owned.tmp"
    generate_candidates._append_generation_publication_intent(
        context,
        str(shard),
        str(temp_path),
        generate_candidates._candidate_publication_identity(str(shard)),
    )
    return state


def _write_minimal_generation_state(tmp_path, last_file_index=0):
    state = {
        "last_file_index": last_file_index,
        "generation_contract_sha256": "1" * 64,
    }
    state_text = json.dumps(state, sort_keys=True) + "\n"
    (tmp_path / generate_candidates.GENERATION_STATE_NAME).write_text(
        state_text, encoding="utf-8"
    )
    return state, state_text


def _publication_context(tmp_path, state, initial_state_text):
    return {
        "output_dir": str(tmp_path),
        "generation_contract_sha256": state["generation_contract_sha256"],
        "initial_state_sha256": generate_candidates._text_sha256(
            initial_state_text
        ),
        "initial_last_file_index": state["last_file_index"],
    }


def test_resume_marker_records_effective_attempt_stride(tmp_path):
    generate_candidates.enforce_per_file_consistency(
        str(tmp_path),
        per_file=2,
        max_candidate_attempts=10,
    )

    assert (tmp_path / ".per_file").read_text(encoding="utf-8") == "2"
    assert (tmp_path / ".attempt_stride").read_text(encoding="utf-8") == "10"


def test_resume_marker_is_written_for_new_output_dir(tmp_path):
    out = tmp_path / "new-output"

    generate_candidates.enforce_per_file_consistency(
        str(out),
        per_file=2,
        max_candidate_attempts=0,
    )

    assert (out / ".per_file").read_text(encoding="utf-8") == "2"
    assert (out / ".attempt_stride").read_text(encoding="utf-8") == "200"


def test_resume_rejects_attempt_stride_mismatch(tmp_path):
    _write_candidate_file(tmp_path, rows=2)
    (tmp_path / ".per_file").write_text("2", encoding="utf-8")
    (tmp_path / ".attempt_stride").write_text("10", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        generate_candidates.enforce_per_file_consistency(
            str(tmp_path),
            per_file=2,
            max_candidate_attempts=4,
        )

    assert "attempt stride 10" in str(exc_info.value)
    assert "--max-candidate-attempts" in str(exc_info.value)


def test_resume_rejects_nonempty_missing_attempt_stride_marker(tmp_path):
    _write_candidate_file(tmp_path, rows=2)
    (tmp_path / ".per_file").write_text("2", encoding="utf-8")

    with pytest.raises(SystemExit) as exc_info:
        generate_candidates.enforce_per_file_consistency(
            str(tmp_path),
            per_file=2,
            max_candidate_attempts=4,
        )

    assert "no .attempt_stride marker" in str(exc_info.value)


def test_cli_rejects_dupe_root_drift_before_candidate_publication(
        monkeypatch, tmp_path):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()

    def racing_family(index):
        code = f"int f_{index}(int x){{if(x) return 1; return 2;}}"
        (external / "candidates_0001.jsonl").write_text(
            json.dumps({"code": code}) + "\n", encoding="utf-8"
        )
        return {"instruction": f"i{index}", "topic": "race", "code": code}

    monkeypatch.setattr(generate_candidates, "FAMILIES", [racing_family])
    generate_candidates._ACCEPTS_CX.clear()

    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift,
            match="before candidate publication",
    ):
        generate_candidates.main([
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ])

    assert not list(output.glob("candidates_*.jsonl"))
    assert not list(output.glob(".candidates_*.jsonl.*.tmp"))
    state = json.loads(
        (output / generate_candidates.GENERATION_STATE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert state["last_file_index"] == 0


def test_external_dupe_snapshot_rejects_root_disappearance(tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    _, snapshot = generate_candidates.capture_external_dupe_snapshot(
        [str(external)], require_roots=True
    )
    external.rmdir()

    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift,
            match="disappeared",
    ):
        generate_candidates.assert_external_dupe_snapshot(
            snapshot, "test boundary"
        )


def test_post_state_dupe_drift_restores_state_before_owned_shard_removal(
        monkeypatch, tmp_path):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "post-state race",
            "code": f"int f_{index}(int x){{if(x) return 1; return 2;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    generate_candidates._ACCEPTS_CX.clear()
    real_assert = generate_candidates.assert_external_dupe_snapshot
    real_atomic_write = generate_candidates._atomic_write_text
    real_remove = generate_candidates.os.remove
    events = []
    drift_started = {"value": False}

    def mutate_after_commit(snapshot, boundary):
        if boundary == "after generation state commit":
            shard = next(output.glob("candidates_*.jsonl"))
            row = json.loads(shard.read_text(encoding="utf-8"))
            (external / "candidates_0001.jsonl").write_text(
                json.dumps({"code": row["code"]}) + "\n", encoding="utf-8"
            )
            drift_started["value"] = True
        return real_assert(snapshot, boundary)

    def record_atomic_write(path, value):
        if (drift_started["value"]
                and Path(path).name == generate_candidates.GENERATION_STATE_NAME):
            events.append("state")
        return real_atomic_write(path, value)

    def record_remove(path):
        if drift_started["value"]:
            name = Path(path).name
            if name.startswith("candidates_"):
                events.append(name)
        return real_remove(path)

    monkeypatch.setattr(
        generate_candidates, "assert_external_dupe_snapshot",
        mutate_after_commit,
    )
    monkeypatch.setattr(generate_candidates, "_atomic_write_text", record_atomic_write)
    monkeypatch.setattr(generate_candidates.os, "remove", record_remove)

    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift,
            match="after generation state commit",
    ):
        generate_candidates.main([
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "5",
            "--target-unique-skeletons", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ])

    state = json.loads(
        (output / generate_candidates.GENERATION_STATE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert state["last_file_index"] == 0
    assert not list(output.glob("candidates_*.jsonl"))
    assert not list(output.glob("*.target_stop.json"))
    assert events[0] == "state"
    assert events[-1] == "candidates_0001.jsonl"


@pytest.mark.parametrize("drift_kind", ["fallback", "registry"])
def test_mid_run_dispatch_drift_rolls_back_prior_owned_shard(
        monkeypatch, tmp_path, drift_kind):
    output = tmp_path / "output"
    state = {
        "calls": 0,
        "fallback": False,
        "gen_test_calls": 0,
        "saw_prior_shard": False,
    }

    def replacement_family(index):
        return {
            "instruction": f"replacement {index}",
            "topic": "replacement",
            "code": f"int f_{index}(int x){{return x - 1;}}",
        }

    def family(index):
        state["calls"] += 1
        if state["calls"] == 2:
            state["saw_prior_shard"] = (
                output / "candidates_0001.jsonl"
            ).is_file()
            if drift_kind == "fallback":
                state["fallback"] = True
            else:
                generate_candidates.FAMILIES = [replacement_family]
        branches = " ".join(
            "if (x) x++;" for _ in range(state["calls"])
        )
        return {
            "instruction": f"snapshot {index}",
            "topic": "snapshot",
            "code": f"int f_{index}(int x){{{branches}return x;}}",
        }

    def gen_tests(_index):
        state["gen_test_calls"] += 1
        return [{"input": 0, "expected": 0}]

    family.__name__ = "snapshot_family"
    family.gen_tests = gen_tests

    def fallback_entries():
        return (
            ("snapshot_family",)
            if state["fallback"] else ()
        )

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    monkeypatch.setattr(
        generate_candidates, "capture_testpoint_fallback_policy", fallback_entries
    )
    generate_candidates._ACCEPTS_CX.clear()
    generate_candidates._HAS_GEN_TESTS.clear()
    generate_candidates._GEN_TESTS_ACCEPTS_CX.clear()

    with pytest.raises(
            generate_candidates.GenerationDispatchDrift,
            match="immediately before candidate publication",
    ):
        generate_candidates.main([
            "--out", str(output), "--family-index", "0",
            "--per-file", "1", "--max-files", "2",
            "--max-candidate-attempts", "4", "--sleep", "0",
        ])

    assert state["saw_prior_shard"]
    assert state["gen_test_calls"] == 2
    assert not list(output.glob("candidates_*.jsonl"))
    durable = json.loads(
        (output / generate_candidates.GENERATION_STATE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert durable["last_file_index"] == 0
    assert not (
        output / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


@pytest.mark.parametrize("terminal_kind", ["target", "saturation"])
def test_existing_terminal_return_rechecks_external_dupe_snapshot(
        monkeypatch, tmp_path, terminal_kind):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "terminal",
            "code": f"int f_{index}(int x){{if(x) return 1; return 2;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    generate_candidates._ACCEPTS_CX.clear()
    if terminal_kind == "target":
        args = [
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "5",
            "--target-unique-skeletons", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ]
        boundary = "before existing target return"
    else:
        args = [
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "3",
            "--allow-structural-saturation", "--complexity-window", "2",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ]
        boundary = "before existing saturation return"
    assert generate_candidates.main(args) == 0
    before = {
        path.relative_to(output): path.read_bytes()
        for path in output.iterdir() if path.is_file()
    }
    real_assert = generate_candidates.assert_external_dupe_snapshot

    def mutate_at_terminal(snapshot, observed_boundary):
        if observed_boundary == boundary:
            (external / "candidates_0001.jsonl").write_text(
                json.dumps({"code": "int new_shape(int x){return x + 1;}"})
                + "\n",
                encoding="utf-8",
            )
        return real_assert(snapshot, observed_boundary)

    monkeypatch.setattr(
        generate_candidates, "assert_external_dupe_snapshot", mutate_at_terminal
    )
    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift, match=boundary
    ):
        generate_candidates.main(args)

    assert {
        path.relative_to(output): path.read_bytes()
        for path in output.iterdir() if path.is_file()
    } == before


def test_candidate_publication_never_clobbers_competing_destination(
        monkeypatch, tmp_path):
    destination = tmp_path / "candidates_0001.jsonl"
    competitor = b"competitor data\n"
    seen = set()
    topics = generate_candidates.Counter({"existing": 1})

    def publish_competitor():
        destination.write_bytes(competitor)

    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    with pytest.raises(RuntimeError, match="refusing to overwrite preexisting"):
        generate_candidates.write_candidates_file(
            str(tmp_path), index=1, num_candidates=1,
            max_candidate_attempts=2, before_publish=publish_competitor,
            seen_skeletons=seen, topic_counts=topics,
        )

    assert destination.read_bytes() == competitor
    assert not list(tmp_path.glob(".candidates_0001.jsonl.*.tmp"))
    assert seen == set()
    assert topics == {"existing": 1}


def test_dispatch_guard_runs_after_before_publish_callback(
        monkeypatch, tmp_path):
    policy = {"fallback": False}

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "dispatch callback",
            "code": f"int f_{index}(int x){{return x + 1;}}",
        }

    family.__name__ = "callback_family"
    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    monkeypatch.setattr(
        generate_candidates,
        "capture_testpoint_fallback_policy",
        lambda: (
            ("callback_family",)
            if policy["fallback"] else ()
        ),
    )
    registry, fallback = generate_candidates.capture_generation_dispatch()

    def mutate_dispatch():
        policy["fallback"] = True

    with pytest.raises(
            generate_candidates.GenerationDispatchDrift,
            match="immediately before candidate publication",
    ):
        generate_candidates.write_candidates_file(
            str(tmp_path),
            index=1,
            num_candidates=1,
            max_candidate_attempts=2,
            before_publish=mutate_dispatch,
            family_registry=registry,
            fallback_policy=fallback,
        )

    assert not list(tmp_path.glob("candidates_*.jsonl"))
    assert not list(tmp_path.glob(".candidates_*.jsonl.*.tmp"))


def test_post_guard_dispatch_drift_removes_exact_owned_publication(
        monkeypatch, tmp_path):
    policy = {"fallback": False}

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "post-guard dispatch race",
            "code": f"int f_{index}(int x){{return x + 1;}}",
        }

    family.__name__ = "post_guard_family"
    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    monkeypatch.setattr(
        generate_candidates,
        "capture_testpoint_fallback_policy",
        lambda: (
            ("post_guard_family",)
            if policy["fallback"] else ()
        ),
    )
    registry, fallback = generate_candidates.capture_generation_dispatch()
    real_identity = generate_candidates._candidate_publication_identity
    identity_calls = 0

    def mutate_after_pre_link_guard(path):
        nonlocal identity_calls
        identity = real_identity(path)
        identity_calls += 1
        if identity_calls == 1:
            policy["fallback"] = True
        return identity

    monkeypatch.setattr(
        generate_candidates,
        "_candidate_publication_identity",
        mutate_after_pre_link_guard,
    )
    seen = set()
    topics = generate_candidates.Counter({"prior": 1})
    publication_journal = {
        "output_dir": str(tmp_path),
        "generation_contract_sha256": "a" * 64,
        "initial_state_sha256": "b" * 64,
        "initial_last_file_index": 0,
    }

    with pytest.raises(
            generate_candidates.GenerationDispatchDrift,
            match="immediately after candidate publication",
    ):
        generate_candidates.write_candidates_file(
            str(tmp_path),
            index=1,
            num_candidates=1,
            family_index=0,
            max_candidate_attempts=2,
            seen_skeletons=seen,
            topic_counts=topics,
            publication_journal=publication_journal,
            family_registry=registry,
            fallback_policy=fallback,
        )

    assert identity_calls >= 1
    assert not list(tmp_path.glob("candidates_*.jsonl"))
    assert not list(tmp_path.glob(".candidates_*.jsonl.*.tmp"))
    assert not (
        tmp_path / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()
    assert seen == set()
    assert topics == {"prior": 1}


def test_concurrent_writers_use_isolated_temps_and_one_no_clobber_winner(
        monkeypatch, tmp_path):
    real_publish = generate_candidates._publish_candidate_no_clobber
    barrier = threading.Barrier(2)
    observed_temps = []
    observed_lock = threading.Lock()

    def synchronized_publish(tmp, destination, expected_identity=None):
        with observed_lock:
            observed_temps.append(tmp)
        barrier.wait(timeout=5)
        return real_publish(
            tmp, destination, expected_identity=expected_identity
        )

    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    monkeypatch.setattr(
        generate_candidates, "_publish_candidate_no_clobber",
        synchronized_publish,
    )

    def write_once():
        try:
            return generate_candidates.write_candidates_file(
                str(tmp_path), index=1, num_candidates=1,
                max_candidate_attempts=2,
            )
        except RuntimeError as exc:
            return exc

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(lambda _: write_once(), range(2)))

    assert len(set(observed_temps)) == 2
    assert sum(isinstance(result, RuntimeError) for result in results) == 1
    assert sum(isinstance(result, str) for result in results) == 1
    rows = (tmp_path / "candidates_0001.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    assert len(rows) == 1
    assert json.loads(rows[0])["code"].startswith("int f_")
    assert not list(tmp_path.glob(".candidates_0001.jsonl.*.tmp"))


def test_no_clobber_publish_rechecks_destination_after_temp_unlink(
        monkeypatch, tmp_path):
    staged = tmp_path / ".candidate.unique.tmp"
    destination = tmp_path / "candidates_0001.jsonl"
    staged.write_bytes(b"owned candidate\n")
    real_remove = generate_candidates.os.remove

    def mutate_after_temp_unlink(path):
        result = real_remove(path)
        if Path(path) == staged:
            destination.write_bytes(b"mutated output!\n")
        return result

    monkeypatch.setattr(generate_candidates.os, "remove", mutate_after_temp_unlink)
    with pytest.raises(RuntimeError, match="before publication completed"):
        generate_candidates._publish_candidate_no_clobber(
            str(staged), str(destination)
        )

    assert not destination.exists()


def test_ordinary_publication_hashes_staged_content_only_twice(
        monkeypatch, tmp_path):
    real_hash = generate_candidates._file_sha256
    hash_calls = []

    def count_hash(path):
        hash_calls.append(path)
        return real_hash(path)

    monkeypatch.setattr(
        generate_candidates, "build_candidate", _single_skeleton_candidate
    )
    monkeypatch.setattr(generate_candidates, "_file_sha256", count_hash)
    generate_candidates.write_candidates_file(
        str(tmp_path), index=1, num_candidates=1, max_candidate_attempts=2
    )

    assert len(hash_calls) == 2


def test_owned_publication_rollback_preserves_replaced_inode(tmp_path):
    path = _write_candidate_file(tmp_path, index=1, rows=1)
    identity = generate_candidates._candidate_publication_identity(str(path))
    competitor = tmp_path / "competitor.tmp"
    competitor.write_bytes(b"competitor data\n")
    os.replace(competitor, path)

    with pytest.raises(RuntimeError, match="refusing to delete"):
        generate_candidates._remove_owned_candidate_publication(
            str(path), identity
        )

    assert path.read_bytes() == b"competitor data\n"


def test_recovery_preserves_unjournaled_competing_shard(tmp_path):
    state, _ = _write_minimal_generation_state(tmp_path)
    competitor = _write_candidate_file(tmp_path, index=1, rows=1)
    before = competitor.read_bytes()

    with pytest.raises(RuntimeError, match="refusing to delete preexisting"):
        generate_candidates.recover_generation_transaction(str(tmp_path), state)

    assert competitor.read_bytes() == before


def test_recovery_cleans_journaled_temp_before_link(tmp_path):
    state, state_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, state, state_text)
    candidate = tmp_path / "candidates_0001.jsonl"
    staged = tmp_path / ".candidates_0001.jsonl.before-link.tmp"
    staged.write_bytes(b"staged candidate\n")
    generate_candidates._append_generation_publication_intent(
        context,
        str(candidate),
        str(staged),
        generate_candidates._candidate_publication_identity(str(staged)),
    )

    generate_candidates.recover_generation_transaction(str(tmp_path), state)

    assert not staged.exists()
    assert not candidate.exists()
    assert not (
        tmp_path / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_clean_removes_only_unjournaled_canonical_hidden_staging_temp(tmp_path):
    orphan = tmp_path / ".candidates_0001.jsonl.crash123.tmp"
    noncanonical = tmp_path / ".candidates_0001.jsonl.bad.token.tmp"
    orphan.write_bytes(b"orphan staging\n")
    noncanonical.write_bytes(b"preserve unrelated temp\n")

    generate_candidates.clean_incomplete_files(str(tmp_path), per_file=1)

    assert not orphan.exists()
    assert noncanonical.read_bytes() == b"preserve unrelated temp\n"


def test_clean_preserves_hidden_staging_temp_referenced_by_live_journal(tmp_path):
    state, state_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, state, state_text)
    candidate = tmp_path / "candidates_0001.jsonl"
    staged = tmp_path / ".candidates_0001.jsonl.live123.tmp"
    staged.write_bytes(b"live staging\n")
    generate_candidates._append_generation_publication_intent(
        context,
        str(candidate),
        str(staged),
        generate_candidates._candidate_publication_identity(str(staged)),
    )

    generate_candidates.clean_incomplete_files(str(tmp_path), per_file=1)

    assert staged.read_bytes() == b"live staging\n"


def test_recovery_preserves_committed_journal_shard_and_cleans_temp(tmp_path):
    initial_state, initial_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, initial_state, initial_text)
    candidate = _write_candidate_file(tmp_path, index=1, rows=1)
    staged = tmp_path / ".candidates_0001.jsonl.committed.tmp"
    os.link(candidate, staged)
    generate_candidates._append_generation_publication_intent(
        context,
        str(candidate),
        str(staged),
        generate_candidates._candidate_publication_identity(str(candidate)),
    )
    committed_state, _ = _write_minimal_generation_state(
        tmp_path, last_file_index=1
    )
    before = candidate.read_bytes()

    generate_candidates.recover_generation_transaction(
        str(tmp_path), committed_state
    )

    assert candidate.read_bytes() == before
    assert not staged.exists()
    assert not (
        tmp_path / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_recovery_removes_all_journal_owned_shards_after_state_restore(tmp_path):
    state, state_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, state, state_text)
    shards = [
        _write_candidate_file(tmp_path, index=index, rows=1)
        for index in (1, 2)
    ]
    for shard in shards:
        staged = tmp_path / f".{shard.name}.rollback.tmp"
        generate_candidates._append_generation_publication_intent(
            context,
            str(shard),
            str(staged),
            generate_candidates._candidate_publication_identity(str(shard)),
        )

    generate_candidates.recover_generation_transaction(str(tmp_path), state)

    assert not any(shard.exists() for shard in shards)
    assert not (
        tmp_path / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_output_lock_blocks_second_writer_then_allows_crash_recovery(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def hold_first_writer():
        with generate_candidates.generation_output_lock(str(tmp_path)):
            entered.set()
            assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        holder = executor.submit(hold_first_writer)
        assert entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="another strict-C generator"):
            with generate_candidates.generation_output_lock(str(tmp_path)):
                pass
        release.set()
        holder.result(timeout=5)

    # Simulate first writer crashing after publication but before state commit.
    with generate_candidates.generation_output_lock(str(tmp_path)):
        state, _ = _write_minimal_generation_state(tmp_path)
        shard = _write_candidate_file(tmp_path, index=1, rows=1)
        _write_recovery_journal(tmp_path, shard)

    with generate_candidates.generation_output_lock(str(tmp_path)):
        generate_candidates.recover_generation_transaction(
            str(tmp_path), state
        )

    assert not shard.exists()


def test_keyboard_interrupt_pre_state_recovers_journal_owned_shard(
        monkeypatch, tmp_path):
    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "interrupt",
            "code": f"int f_{index}(int x){{return x + 1;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    generate_candidates._ACCEPTS_CX.clear()
    real_write_state = generate_candidates.write_generation_state

    def interrupt_before_commit(
            output_dir, generation_request, auto, seen_skeletons,
            last_file_index, candidate_chain_sha256):
        if last_file_index > 0:
            raise KeyboardInterrupt
        return real_write_state(
            output_dir, generation_request, auto, seen_skeletons,
            last_file_index, candidate_chain_sha256,
        )

    monkeypatch.setattr(
        generate_candidates, "write_generation_state", interrupt_before_commit
    )
    with pytest.raises(SystemExit) as exc_info:
        generate_candidates.main([
            "--out", str(tmp_path), "--family-index", "0",
            "--per-file", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ])

    assert exc_info.value.code == 0
    state = json.loads(
        (tmp_path / generate_candidates.GENERATION_STATE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert state["last_file_index"] == 0
    assert not list(tmp_path.glob("candidates_*.jsonl"))
    assert not (
        tmp_path / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_output_lock_is_independent_of_process_tmpdir(tmp_path):
    output = tmp_path / "missing" / "sub" / "output"
    tmp_a = tmp_path / "tmp-a"
    tmp_b = tmp_path / "tmp-b"
    tmp_a.mkdir()
    tmp_b.mkdir()
    holder_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import generate_candidates as g; "
        "lock=g.generation_output_lock(sys.argv[2]); lock.__enter__(); "
        "print('locked', flush=True); sys.stdin.readline(); lock.__exit__(None,None,None)"
    )
    contender_code = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "import generate_candidates as g; "
        "\ntry:\n"
        " with g.generation_output_lock(sys.argv[2]): print('acquired'); sys.exit(2)\n"
        "except RuntimeError:\n print('blocked')\n"
    )
    holder_env = os.environ.copy()
    holder_env["TMPDIR"] = str(tmp_a)
    contender_env = os.environ.copy()
    contender_env["TMPDIR"] = str(tmp_b)
    holder = subprocess.Popen(
        [sys.executable, "-c", holder_code, SCRIPTS, str(output)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=holder_env,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        contender = subprocess.run(
            [sys.executable, "-c", contender_code, SCRIPTS, str(output)],
            capture_output=True,
            text=True,
            env=contender_env,
            timeout=10,
        )
        assert contender.returncode == 0, contender.stderr
        assert contender.stdout.strip() == "blocked"
    finally:
        if holder.stdin:
            holder.stdin.write("release\n")
            holder.stdin.flush()
        holder.wait(timeout=10)

    assert output.is_dir()
    assert {path.name for path in output.iterdir()} == {
        generate_candidates.GENERATION_PUBLICATION_LOCK_NAME
    }


def test_repo_root_lock_name_is_gitignored():
    lock_path = Path(REPO) / generate_candidates.GENERATION_PUBLICATION_LOCK_NAME
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", str(lock_path)],
        cwd=REPO,
        check=False,
    )
    assert result.returncode == 0


@pytest.mark.parametrize(
    "failure_boundary",
    ["after candidate publication", "after generation state commit"],
)
def test_dupe_root_walk_failure_rolls_back_published_state(
        monkeypatch, tmp_path, failure_boundary):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "walk failure",
            "code": f"int f_{index}(int x){{return x + 1;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    generate_candidates._ACCEPTS_CX.clear()
    fail_walk = {"value": False}
    real_iter = generate_candidates.iter_candidate_files_recursive

    def failing_iter(root):
        if fail_walk["value"]:
            raise RuntimeError("simulated duplicate-root walk denial")
        yield from real_iter(root)

    monkeypatch.setattr(
        generate_candidates, "iter_candidate_files_recursive", failing_iter
    )
    if failure_boundary == "after candidate publication":
        real_publish = generate_candidates._publish_candidate_no_clobber

        def publish_then_fail_walk(*args, **kwargs):
            identity = real_publish(*args, **kwargs)
            fail_walk["value"] = True
            return identity

        monkeypatch.setattr(
            generate_candidates, "_publish_candidate_no_clobber",
            publish_then_fail_walk,
        )
    else:
        real_write_state = generate_candidates.write_generation_state

        def commit_then_fail_walk(*args, **kwargs):
            state = real_write_state(*args, **kwargs)
            if state["last_file_index"] > 0:
                fail_walk["value"] = True
            return state

        monkeypatch.setattr(
            generate_candidates, "write_generation_state",
            commit_then_fail_walk,
        )

    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift,
            match=failure_boundary,
    ):
        generate_candidates.main([
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ])

    state = json.loads(
        (output / generate_candidates.GENERATION_STATE_NAME).read_text(
            encoding="utf-8"
        )
    )
    assert state["last_file_index"] == 0
    assert not list(output.glob("candidates_*.jsonl"))
    assert not (
        output / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_interrupt_after_link_plus_dupe_drift_recovers_before_revalidation(
        monkeypatch, tmp_path):
    output = tmp_path / "output"
    external = tmp_path / "external"
    external.mkdir()

    def family(index):
        return {
            "instruction": f"i{index}",
            "topic": "interrupt drift",
            "code": f"int f_{index}(int x){{return x + 1;}}",
        }

    monkeypatch.setattr(generate_candidates, "FAMILIES", [family])
    generate_candidates._ACCEPTS_CX.clear()
    real_publish = generate_candidates._publish_candidate_no_clobber

    def publish_mutate_and_interrupt(tmp, destination, expected_identity=None):
        identity = real_publish(
            tmp, destination, expected_identity=expected_identity
        )
        row = json.loads(Path(destination).read_text(encoding="utf-8"))
        (external / "candidates_0001.jsonl").write_text(
            json.dumps({"code": row["code"]}) + "\n", encoding="utf-8"
        )
        raise KeyboardInterrupt

    monkeypatch.setattr(
        generate_candidates, "_publish_candidate_no_clobber",
        publish_mutate_and_interrupt,
    )
    with pytest.raises(
            generate_candidates.ExternalDupeRootDrift,
            match="interrupted successful return",
    ):
        generate_candidates.main([
            "--out", str(output), "--dupe-root", str(external),
            "--family-index", "0", "--per-file", "1", "--max-files", "1",
            "--max-candidate-attempts", "10", "--sleep", "0",
        ])

    assert not list(output.glob("candidates_*.jsonl"))
    assert not (
        output / generate_candidates.GENERATION_PUBLICATION_JOURNAL_NAME
    ).exists()


def test_discard_intent_requires_exact_temp_and_identity(tmp_path):
    state, state_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, state, state_text)
    candidate = tmp_path / "candidates_0001.jsonl"
    staged = tmp_path / ".candidates_0001.jsonl.owner.tmp"
    staged.write_bytes(b"owned staging\n")
    identity = generate_candidates._candidate_publication_identity(str(staged))
    generate_candidates._append_generation_publication_intent(
        context, str(candidate), str(staged), identity
    )
    other = tmp_path / ".candidates_0001.jsonl.other.tmp"
    other.write_bytes(b"other staging\n")

    with pytest.raises(RuntimeError, match="different temp"):
        generate_candidates._discard_generation_publication_intent(
            context,
            str(candidate),
            str(other),
            generate_candidates._candidate_publication_identity(str(other)),
        )

    assert generate_candidates._read_generation_publication_journal(
        str(tmp_path)
    )["entries"][0]["temp_file"] == staged.name
    generate_candidates._discard_generation_publication_intent(
        context, str(candidate), str(staged), identity
    )
    assert generate_candidates._read_generation_publication_journal(
        str(tmp_path)
    ) is None


def test_directory_fsync_propagates_eio_but_allows_unsupported(
        monkeypatch, tmp_path):
    def fail_eio(_fd):
        raise OSError(generate_candidates.errno.EIO, "simulated fsync failure")

    monkeypatch.setattr(generate_candidates.os, "fsync", fail_eio)
    with pytest.raises(OSError) as exc_info:
        generate_candidates._fsync_directory(str(tmp_path))
    assert exc_info.value.errno == generate_candidates.errno.EIO

    def fail_unsupported(_fd):
        raise OSError(generate_candidates.errno.EINVAL, "unsupported")

    monkeypatch.setattr(generate_candidates.os, "fsync", fail_unsupported)
    generate_candidates._fsync_directory(str(tmp_path))


def test_journal_state_and_journal_removal_propagate_directory_eio(
        monkeypatch, tmp_path):
    state, state_text = _write_minimal_generation_state(tmp_path)
    context = _publication_context(tmp_path, state, state_text)
    candidate = tmp_path / "candidates_0001.jsonl"
    staged = tmp_path / ".candidates_0001.jsonl.fsync.tmp"
    staged.write_bytes(b"staged\n")
    identity = generate_candidates._candidate_publication_identity(str(staged))

    def fail_directory_fsync(_path):
        raise OSError(generate_candidates.errno.EIO, "simulated directory EIO")

    monkeypatch.setattr(
        generate_candidates, "_fsync_directory", fail_directory_fsync
    )
    with pytest.raises(OSError) as journal_write_error:
        generate_candidates._append_generation_publication_intent(
            context, str(candidate), str(staged), identity
        )
    assert journal_write_error.value.errno == generate_candidates.errno.EIO

    with pytest.raises(OSError) as state_write_error:
        generate_candidates._atomic_write_text(
            str(tmp_path / generate_candidates.GENERATION_STATE_NAME),
            state_text,
        )
    assert state_write_error.value.errno == generate_candidates.errno.EIO

    with pytest.raises(OSError) as journal_remove_error:
        generate_candidates._remove_generation_publication_journal(
            str(tmp_path)
        )
    assert journal_remove_error.value.errno == generate_candidates.errno.EIO
