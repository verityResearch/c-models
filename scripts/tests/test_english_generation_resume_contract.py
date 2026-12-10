import copy
import hashlib
import json
import re
import subprocess
import sys
import types
from collections import Counter
from pathlib import Path
from unittest.mock import MagicMock

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import english_generation_manifest as egm  # noqa: E402
from scripts import generate_english_candidates as gen  # noqa: E402


@pytest.mark.parametrize("stage", ["check_sample_binding", "check_record"])
@pytest.mark.parametrize("value", [1, "false", "true", {"error": "failed"}])
def test_resume_rejects_non_boolean_oracle_results(tmp_path, monkeypatch, stage, value):
    path = tmp_path / "english_candidates_0001.jsonl"
    path.write_text(json.dumps({"instruction": "Given P, derive P.",
                               "thought": "P is the premise.", "response": "P.",
                               "_check": {}, "generation": {"format": gen.FORMAT_VERSION}}) + "\n")
    oracle = MagicMock()
    oracle.check_sample_binding.return_value = True
    oracle.check_record.return_value = True
    getattr(oracle, stage).return_value = value
    monkeypatch.setattr(gen, "_load_logic_oracle", lambda: oracle)
    monkeypatch.setattr(gen, "novelty_key", lambda row, dedup_mode: "fixture-key")
    counts = Counter()
    with pytest.raises(ValueError, match="oracle result contract"):
        gen._accumulate_skeleton_file(path, counts, 0)
    assert not counts
    if stage == "check_sample_binding":
        oracle.check_record.assert_not_called()


def _cli(output_dir: Path, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "scripts/generate_english_candidates.py",
            "--out",
            str(output_dir),
            "--per-file",
            "2",
            "--max-files",
            "1",
            "--sleep",
            "0",
            *extra,
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cli_writes_bound_manifest_before_candidate_shard(tmp_path):
    output_dir = tmp_path / "active"

    result = _cli(output_dir, "--source", "template")

    assert result.returncode == 0, result.stderr
    manifest = egm.read_generation_manifest(output_dir)
    assert manifest["schema"] == "english-generation-run-v2"
    assert manifest["dedup_mode"] == "structural"
    assert manifest["source"] == "template"
    assert manifest["candidate_format"] == gen.FORMAT_VERSION
    assert manifest["structural_key_version"] == gen.STRUCTURAL_KEY_VERSION
    assert len(manifest["selected_template_topics"]) == len(gen.get_all_topics())
    assert (output_dir / "english_candidates_0001.jsonl").is_file()


def test_unchanged_static_cli_resume_appends_next_bound_shard(tmp_path):
    output_dir = tmp_path / "active"
    first = _cli(output_dir, "--source", "template")
    assert first.returncode == 0, first.stderr
    manifest_before = egm.generation_manifest_path(output_dir).read_bytes()

    second = _cli(output_dir, "--source", "template")

    assert second.returncode == 0, second.stderr
    assert egm.generation_manifest_path(output_dir).read_bytes() == manifest_before
    assert [index for index, _ in gen.iter_candidate_files(output_dir)] == [1, 2]
    assert not egm.auto_complexity_state_path(output_dir).exists()


def test_semantic_cli_resume_keeps_novelty_and_structure_domains_distinct(
    tmp_path,
):
    output_dir = tmp_path / "semantic"
    command = [
        sys.executable,
        "scripts/generate_english_candidates.py",
        "--out",
        str(output_dir),
        "--source",
        "families",
        "--family-balance",
        "registry",
        "--dedup",
        "semantic",
        "--per-file",
        "100",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    first = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert first.returncode == 0, first.stderr
    first_rows = [
        json.loads(line)
        for line in (
            output_dir / "english_candidates_0001.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    structures = Counter(gen.sample_skeleton(row) for row in first_rows)
    assert len(structures) < 100
    assert "new_semantic_keys=100" in first.stdout
    assert f"active_structures={len(structures)}" in first.stdout
    matches = re.findall(r"structural_n_eff=([0-9.]+)", first.stdout)
    assert matches
    assert float(matches[-1]) == pytest.approx(
        gen.inverse_simpson(structures), abs=0.0001
    )

    second = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert second.returncode == 0, second.stderr
    assert "seen_semantic_keys=100" in second.stdout
    assert [index for index, _ in gen.iter_candidate_files(output_dir)] == [
        1,
        2,
    ]


def test_semantic_tracker_does_not_depend_on_process_global_mode():
    by_structure = {}
    pair = None
    for index in range(500):
        row = gen.build_family_candidate(index, family_balance="registry")
        structure = gen.sample_skeleton(row)
        prior = by_structure.get(structure)
        if (
            prior is not None
            and gen.novelty_key(prior, dedup_mode="semantic")
            != gen.novelty_key(row, dedup_mode="semantic")
        ):
            pair = (prior, row)
            break
        by_structure[structure] = row
    assert pair is not None
    tracker = gen.make_skeleton_tracker(dedup_mode="semantic")
    stats = {"new_skeletons": 0}

    gen.set_dedup_mode("structural")
    try:
        for row in pair:
            gen.record_skeleton(copy.deepcopy(row), tracker, stats)
    finally:
        gen.set_dedup_mode("structural")

    assert len(tracker["counts"]) == 2
    assert len(tracker["structural_counts"]) == 1
    assert stats["new_skeletons"] == 2


def test_semantic_external_prefix_does_not_false_saturate(tmp_path):
    prior = tmp_path / "prior"
    active = tmp_path / "active"
    common = (
        "--source",
        "families",
        "--family-balance",
        "registry",
        "--dedup",
        "semantic",
        "--per-file",
        "20",
        "--complexity-window",
        "20",
        "--max-candidate-attempts",
        "100",
    )
    first = _cli(prior, *common, "--target-unique-skeletons", "20")
    assert first.returncode == 0, first.stderr

    second = _cli(
        active,
        *common,
        "--dupe-root",
        str(prior),
        "--target-unique-skeletons",
        "40",
    )

    assert second.returncode == 0, second.stderr
    rows = [
        json.loads(line)
        for line in (
            active / "english_candidates_0001.jsonl"
        ).read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 20
    assert "duplicate_existing=20" in second.stdout
    assert "target unique semantic keys reached (40/40)" in second.stdout
    assert not gen.structural_saturation_marker(
        active / "english_candidates_0001.jsonl"
    ).exists()


def test_runtime_family_registry_mutation_is_reset_before_resume(tmp_path):
    output_dir = tmp_path / "active"
    arguments = [
        "--out",
        str(output_dir),
        "--per-file",
        "1",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    assert gen.main(arguments) == 0
    first_path = output_dir / "english_candidates_0001.jsonl"
    original_bytes = first_path.read_bytes()
    manifest_before = egm.generation_manifest_path(output_dir).read_bytes()
    original_families = gen._load_families()
    try:
        gen._FAMILIES = list(reversed(original_families))
        gen._FAMILY_TOPIC_GROUPS = None
        assert gen.main(arguments) == 0
    finally:
        gen._FAMILIES = None
        gen._FAMILY_TOPIC_GROUPS = None
        gen._load_families()

    assert first_path.read_bytes() == original_bytes
    assert egm.generation_manifest_path(output_dir).read_bytes() == manifest_before
    assert (output_dir / "english_candidates_0002.jsonl").exists()


def test_family_registry_trust_uses_a_sealed_identity_cache(monkeypatch):
    gen._reset_generation_runtime_for_run()
    oracle = gen._load_logic_oracle()
    trusted_registered_families = oracle.trusted_registered_families
    calls = 0

    def counted_trusted_registry():
        nonlocal calls
        calls += 1
        return trusted_registered_families()

    monkeypatch.setattr(
        oracle,
        "trusted_registered_families",
        counted_trusted_registry,
    )
    try:
        canonical = tuple(gen._load_families())
        for _ in range(25):
            assert tuple(gen._load_families()) == canonical
        assert calls == 1

        gen._FAMILIES = list(reversed(canonical))
        gen._FAMILY_TOPIC_GROUPS = None
        assert tuple(gen._load_families()) == canonical
        assert calls == 2
    finally:
        gen._reset_generation_runtime_for_run()


def test_independent_run_reloads_mutated_family_module_state(tmp_path):
    first_dir = tmp_path / "first"
    second_dir = tmp_path / "second"
    arguments = [
        "--per-file",
        "1",
        "--max-files",
        "1",
        "--family-balance",
        "registry",
        "--sleep",
        "0",
    ]
    assert gen.main(["--out", str(first_dir), *arguments]) == 0
    first_row = (first_dir / "english_candidates_0001.jsonl").read_bytes()
    first_manifest = egm.read_generation_manifest(first_dir)

    first_family = gen._load_families()[0]
    family_module = sys.modules[first_family.__module__]
    baseline = first_family(0, 0)
    family_module._TOPIC = (  # type: ignore[attr-defined]
        "runtime mutation that must not enter a new run"
    )
    assert first_family(0, 0)["topic"] != baseline["topic"]

    assert gen.main(["--out", str(second_dir), *arguments]) == 0
    second_row = (second_dir / "english_candidates_0001.jsonl").read_bytes()
    second_manifest = egm.read_generation_manifest(second_dir)

    assert second_row == first_row
    assert second_manifest["manifest_sha256"] == first_manifest["manifest_sha256"]


def test_direct_writer_creates_manifest_and_requires_it_for_resume(tmp_path):
    output_dir = tmp_path / "direct"
    gen.write_candidates_file(output_dir, 1, 1)
    manifest = egm.read_generation_manifest(output_dir)

    with pytest.raises(egm.GenerationManifestError, match="requires.*explicit"):
        gen.write_candidates_file(output_dir, 2, 1)

    second, _ = gen.write_candidates_file(
        output_dir,
        2,
        1,
        generation_manifest=manifest,
    )
    assert second.is_file()
    assert [index for index, _ in gen.iter_candidate_files(output_dir)] == [1, 2]


def test_direct_explicit_manifest_rejects_mutable_tracker_state(tmp_path):
    policy = egm.build_complexity_policy(
        source="template",
        requested_starting_tier=0,
        auto_complexity=False,
        max_tier=0,
        novelty_window=1,
        novelty_threshold=0.0,
    )
    manifest = gen.build_generation_run_manifest(
        source="template",
        family_balance="topic",
        dedup_mode="structural",
        topics=None,
        require_citation=True,
        per_file=1,
        max_candidate_attempts=0,
        complexity_policy=policy,
        target_unique_skeletons=0,
        external_dupe_state=egm.build_external_dupe_state([]),
    )
    tracker = gen.make_skeleton_tracker(complexity=1, max_complexity=1)

    with pytest.raises(egm.GenerationManifestError, match="mutable skeleton_tracker"):
        gen.write_candidates_file(
            tmp_path / "direct",
            1,
            1,
            skeleton_tracker=tracker,
            generation_manifest=manifest,
        )


def test_direct_writer_rejects_unbound_tracker_window_state(tmp_path):
    tracker = gen.make_skeleton_tracker(
        complexity=0,
        max_complexity=1,
        window_size=2,
        threshold=1.0,
        enabled=False,
    )
    tracker["window"].append(0)

    with pytest.raises(egm.GenerationManifestError, match="empty window"):
        gen.write_candidates_file(
            tmp_path / "direct",
            1,
            2,
            skeleton_tracker=tracker,
        )


def test_direct_auto_tracker_fails_before_artifacts_and_static_root_replays(
    tmp_path,
):
    auto_root = tmp_path / "direct-auto"
    tracker = gen.make_skeleton_tracker(
        complexity=0,
        max_complexity=2,
        window_size=2,
        threshold=1.0,
        enabled=True,
    )

    with pytest.raises(
        egm.GenerationManifestError,
        match="transactional continuous-run state",
    ):
        gen.write_candidates_file(
            auto_root,
            1,
            2,
            skeleton_tracker=tracker,
        )
    assert not auto_root.exists()

    static_root = tmp_path / "direct-static"
    shard, _stats = gen.write_candidates_file(static_root, 1, 2)
    with egm.generation_run_lock(static_root, blocking=False) as lease:
        manifest, paths = gen.validate_generation_root_for_admission(
            static_root,
            external_dupe_roots=(),
            _run_lease=lease,
        )
    assert manifest["complexity_policy"]["auto_complexity"] is False
    assert paths == [(1, shard)]


@pytest.mark.parametrize("file_index", [0, 2, 3])
def test_direct_writer_rejects_non_next_file_index(tmp_path, file_index):
    with pytest.raises(egm.GenerationManifestError, match="next contiguous"):
        gen.write_candidates_file(tmp_path / "direct", file_index, 1)


def test_explicit_attempt_cap_below_per_file_is_rejected_before_manifest(tmp_path):
    output_dir = tmp_path / "active"

    result = _cli(
        output_dir,
        "--source",
        "template",
        "--max-candidate-attempts",
        "1",
    )

    assert result.returncode != 0
    assert "must be at least --per-file" in result.stderr
    assert not egm.generation_manifest_path(output_dir).exists()
    assert not list(output_dir.glob("english_candidates_*.jsonl"))


def test_resume_marker_write_failure_is_loud_before_candidate_write(tmp_path):
    output_dir = tmp_path / "active"
    output_dir.mkdir()
    (output_dir / ".attempt_stride").mkdir()

    result = _cli(output_dir, "--source", "template")

    assert result.returncode != 0
    assert "resume marker" in result.stderr
    assert not list(output_dir.glob("english_candidates_*.jsonl"))


@pytest.mark.parametrize("alias_kind", ["symlink", "hardlink"])
def test_predictable_legacy_temp_alias_cannot_overwrite_external_victim(
    tmp_path, alias_kind
):
    output_dir = tmp_path / "active"
    output_dir.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_bytes(b"do-not-touch")
    predictable = output_dir / "english_candidates_0001.jsonl.tmp"
    if alias_kind == "symlink":
        predictable.symlink_to(victim)
    else:
        predictable.hardlink_to(victim)

    shard, _ = gen.write_candidates_file(output_dir, 1, 1)

    assert victim.read_bytes() == b"do-not-touch"
    assert shard.is_file()
    assert shard.read_bytes()


def test_stale_lease_cannot_recreate_replaced_output_path(tmp_path):
    output_dir = tmp_path / "active"
    moved = tmp_path / "moved-active"

    with egm.generation_run_lock(output_dir) as lease:
        output_dir.rename(moved)
        assert not output_dir.exists()

        with pytest.raises(egm.GenerationManifestError, match="changed|replaced"):
            gen.write_resume_markers(
                output_dir,
                2,
                _run_lease=lease,
            )

        assert not output_dir.exists()


def test_auto_complexity_resume_is_byte_exact_to_uninterrupted_run(tmp_path):
    uninterrupted = tmp_path / "uninterrupted"
    resumed = tmp_path / "resumed"
    arguments = (
        "--source",
        "template",
        "--auto-complexity",
        "--complexity-window",
        "3",
        "--complexity-threshold",
        "0.9",
    )

    whole = _cli(uninterrupted, *arguments, "--max-files", "2")
    assert whole.returncode == 0, whole.stderr
    first = _cli(resumed, *arguments)
    second = _cli(resumed, *arguments)
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr

    for index in (1, 2):
        name = f"english_candidates_{index:04d}.jsonl"
        assert (resumed / name).read_bytes() == (uninterrupted / name).read_bytes()
    assert egm.auto_complexity_state_path(resumed).read_bytes() == (
        egm.auto_complexity_state_path(uninterrupted).read_bytes()
    )
    state = egm.read_auto_complexity_state(
        resumed, egm.read_generation_manifest(resumed)
    )
    assert state["committed"]["shard_count"] == 2
    assert state["committed"]["scheduler"]["attempts_committed"] > 4
    assert state["committed"]["scheduler"]["proposal_counts"]


def test_auto_complexity_active_resume_requires_state_before_mutation(tmp_path):
    output_dir = tmp_path / "active"
    arguments = ("--source", "template", "--auto-complexity")
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    original = shard.read_bytes()
    egm.auto_complexity_state_path(output_dir).unlink()

    second = _cli(output_dir, *arguments)

    assert second.returncode != 0
    assert "missing its transactional state" in second.stderr
    assert shard.read_bytes() == original
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_auto_complexity_state_tamper_and_rollback_are_rejected(tmp_path):
    output_dir = tmp_path / "active"
    arguments = ("--source", "template", "--auto-complexity")
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    state_path = egm.auto_complexity_state_path(output_dir)
    first_state = state_path.read_bytes()
    second = _cli(output_dir, *arguments)
    assert second.returncode == 0, second.stderr
    shard_one = (output_dir / "english_candidates_0001.jsonl").read_bytes()
    shard_two = (output_dir / "english_candidates_0002.jsonl").read_bytes()

    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["committed"]["scheduler"]["novelty_window"].append(0)
    state_path.write_text(json.dumps(state) + "\n", encoding="utf-8")
    tampered = _cli(output_dir, *arguments)
    assert tampered.returncode != 0
    assert "state_sha256 does not match" in tampered.stderr
    assert (output_dir / "english_candidates_0001.jsonl").read_bytes() == shard_one
    assert (output_dir / "english_candidates_0002.jsonl").read_bytes() == shard_two
    assert not (output_dir / "english_candidates_0003.jsonl").exists()

    state_path.write_bytes(first_state)
    rolled_back = _cli(output_dir, *arguments)
    assert rolled_back.returncode != 0
    assert "rollback or shard-count mismatch" in rolled_back.stderr
    assert (output_dir / "english_candidates_0001.jsonl").read_bytes() == shard_one
    assert (output_dir / "english_candidates_0002.jsonl").read_bytes() == shard_two
    assert not (output_dir / "english_candidates_0003.jsonl").exists()


@pytest.mark.parametrize(
    "forgery",
    ["complexity", "novelty_window", "proposal_counts", "attempt_cursor"],
)
def test_recomputed_self_hash_cannot_forge_auto_scheduler_state(tmp_path, forgery):
    output_dir = tmp_path / forgery
    arguments = (
        "--source",
        "template",
        "--auto-complexity",
        "--complexity-window",
        "64",
    )
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    original = shard.read_bytes()
    state_path = egm.auto_complexity_state_path(output_dir)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    scheduler = state["committed"]["scheduler"]

    if forgery == "complexity":
        scheduler["complexity"] += 1
    elif forgery == "novelty_window":
        assert scheduler["novelty_window"]
        scheduler["novelty_window"][0] = 1 - scheduler["novelty_window"][0]
    elif forgery == "proposal_counts":
        records = scheduler["proposal_counts"]
        donor = next(record for record in records if record["count"] > 1)
        recipient = next(record for record in records if record is not donor)
        donor["count"] -= 1
        recipient["count"] += 1
    else:
        scheduler["proposal_counts"][0]["count"] += 1
        scheduler["attempts_committed"] += 1

    state["state_sha256"] = egm.canonical_auto_complexity_state_sha256(state)
    state_path.write_text(
        json.dumps(state, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    forged = _cli(output_dir, *arguments)

    assert forged.returncode != 0
    assert (
        "deterministic proposal replay" in forged.stderr
        or "reconstructed attempts" in forged.stderr
    )
    assert shard.read_bytes() == original
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_auto_complexity_recovers_pre_publish_pending_transaction_exactly(
    tmp_path, monkeypatch
):
    interrupted = tmp_path / "interrupted"
    baseline = tmp_path / "baseline"
    common = [
        "--source",
        "template",
        "--auto-complexity",
        "--complexity-window",
        "3",
        "--complexity-threshold",
        "0.9",
        "--per-file",
        "2",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    real_publish = gen._publish_auto_candidate_shard

    def crash_before_publish(_staging, _destination, **_kwargs):
        raise egm.GenerationManifestError("injected crash before shard publish")

    monkeypatch.setattr(
        gen, "_publish_auto_candidate_shard", crash_before_publish
    )
    with pytest.raises(SystemExit, match="injected crash before shard publish"):
        gen.main(["--out", str(interrupted), *common])
    pending = egm.read_auto_complexity_state(
        interrupted, egm.read_generation_manifest(interrupted)
    )
    assert pending["pending"] is not None
    assert not (interrupted / "english_candidates_0001.jsonl").exists()

    monkeypatch.setattr(gen, "_publish_auto_candidate_shard", real_publish)
    assert gen.main(["--out", str(interrupted), *common]) == 0
    assert gen.main(["--out", str(baseline), *common]) == 0
    assert (interrupted / "english_candidates_0001.jsonl").read_bytes() == (
        baseline / "english_candidates_0001.jsonl"
    ).read_bytes()
    assert egm.auto_complexity_state_path(interrupted).read_bytes() == (
        egm.auto_complexity_state_path(baseline).read_bytes()
    )


def test_auto_complexity_repairs_dual_link_publish_crash_exactly(
    tmp_path, monkeypatch
):
    interrupted = tmp_path / "dual-link-interrupted"
    baseline = tmp_path / "dual-link-baseline"
    common = [
        "--source",
        "template",
        "--auto-complexity",
        "--per-file",
        "2",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    real_publish = gen._publish_auto_candidate_shard

    def crash_before_publish(_staging, _destination, **_kwargs):
        raise egm.GenerationManifestError("injected pre-link crash")

    monkeypatch.setattr(
        gen, "_publish_auto_candidate_shard", crash_before_publish
    )
    with pytest.raises(SystemExit, match="injected pre-link crash"):
        gen.main(["--out", str(interrupted), *common])
    manifest = egm.read_generation_manifest(interrupted)
    pending = egm.read_auto_complexity_state(interrupted, manifest)["pending"]
    assert pending is not None
    stage = interrupted / pending["staging_name"]
    destination = interrupted / pending["shard"]["name"]
    destination.hardlink_to(stage)
    assert stage.stat().st_nlink == 2

    monkeypatch.setattr(gen, "_publish_auto_candidate_shard", real_publish)
    assert gen.main(["--out", str(interrupted), *common]) == 0
    assert gen.main(["--out", str(baseline), *common]) == 0

    assert not stage.exists()
    assert destination.stat().st_nlink == 1
    assert destination.read_bytes() == (
        baseline / destination.name
    ).read_bytes()
    assert egm.auto_complexity_state_path(interrupted).read_bytes() == (
        egm.auto_complexity_state_path(baseline).read_bytes()
    )


def test_auto_complexity_recovers_post_publish_pending_transaction_exactly(
    tmp_path, monkeypatch
):
    interrupted = tmp_path / "interrupted"
    baseline = tmp_path / "baseline"
    common = [
        "--source",
        "template",
        "--auto-complexity",
        "--complexity-window",
        "3",
        "--complexity-threshold",
        "0.9",
        "--per-file",
        "2",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    real_state_write = egm.write_auto_complexity_state_atomic
    writes = 0

    def fail_commit(*args, **kwargs):
        nonlocal writes
        writes += 1
        if writes == 3:
            raise egm.GenerationManifestError("injected crash before state promotion")
        return real_state_write(*args, **kwargs)

    monkeypatch.setattr(egm, "write_auto_complexity_state_atomic", fail_commit)
    with pytest.raises(SystemExit, match="injected crash before state promotion"):
        gen.main(["--out", str(interrupted), *common])
    pending = egm.read_auto_complexity_state(
        interrupted, egm.read_generation_manifest(interrupted)
    )
    assert pending["pending"] is not None
    assert (interrupted / "english_candidates_0001.jsonl").is_file()

    monkeypatch.setattr(egm, "write_auto_complexity_state_atomic", real_state_write)
    assert gen.main(["--out", str(interrupted), *common]) == 0
    assert gen.main(["--out", str(baseline), *common]) == 0
    name = "english_candidates_0001.jsonl"
    assert (interrupted / name).read_bytes() == (baseline / name).read_bytes()
    assert not (interrupted / "english_candidates_0002.jsonl").exists()
    assert egm.auto_complexity_state_path(interrupted).read_bytes() == (
        egm.auto_complexity_state_path(baseline).read_bytes()
    )


def test_auto_complexity_recovers_missing_terminal_marker_before_promotion(
    tmp_path, monkeypatch
):
    interrupted = tmp_path / "interrupted"
    baseline = tmp_path / "baseline"
    common = [
        "--source",
        "template",
        "--auto-complexity",
        "--per-file",
        "2",
        "--target-unique-skeletons",
        "1",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    real_artifact_write = gen._write_durable_bytes_atomic

    def crash_before_marker(_path, _payload, **_kwargs):
        raise egm.GenerationManifestError("injected crash before terminal marker")

    monkeypatch.setattr(gen, "_write_durable_bytes_atomic", crash_before_marker)
    with pytest.raises(SystemExit, match="injected crash before terminal marker"):
        gen.main(["--out", str(interrupted), *common])
    shard = interrupted / "english_candidates_0001.jsonl"
    assert shard.is_file()
    assert not gen.target_stop_marker(shard).exists()
    pending = egm.read_auto_complexity_state(
        interrupted, egm.read_generation_manifest(interrupted)
    )
    assert pending["pending"]["terminal_marker"] is not None

    monkeypatch.setattr(gen, "_write_durable_bytes_atomic", real_artifact_write)
    assert gen.main(["--out", str(interrupted), *common]) == 0
    assert gen.main(["--out", str(baseline), *common]) == 0
    assert shard.read_bytes() == (
        baseline / "english_candidates_0001.jsonl"
    ).read_bytes()
    assert gen.target_stop_marker(shard).read_bytes() == gen.target_stop_marker(
        baseline / "english_candidates_0001.jsonl"
    ).read_bytes()
    assert egm.auto_complexity_state_path(interrupted).read_bytes() == (
        egm.auto_complexity_state_path(baseline).read_bytes()
    )


def test_forged_pending_scheduler_is_rejected_before_marker_or_state_mutation(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "pending-forgery"
    arguments = [
        "--source",
        "template",
        "--auto-complexity",
        "--per-file",
        "2",
        "--target-unique-skeletons",
        "1",
        "--max-files",
        "1",
        "--sleep",
        "0",
    ]
    real_artifact_write = gen._write_durable_bytes_atomic

    def crash_before_marker(_path, _payload, **_kwargs):
        raise egm.GenerationManifestError("injected pending transaction")

    monkeypatch.setattr(gen, "_write_durable_bytes_atomic", crash_before_marker)
    with pytest.raises(SystemExit, match="injected pending transaction"):
        gen.main(["--out", str(output_dir), *arguments])
    monkeypatch.setattr(gen, "_write_durable_bytes_atomic", real_artifact_write)

    shard = output_dir / "english_candidates_0001.jsonl"
    original_shard = shard.read_bytes()
    marker = gen.target_stop_marker(shard)
    state_path = egm.auto_complexity_state_path(output_dir)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["pending"]["scheduler"]["complexity"] += 1
    state["state_sha256"] = egm.canonical_auto_complexity_state_sha256(state)
    forged_bytes = (
        json.dumps(state, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n"
    ).encode("utf-8")
    state_path.write_bytes(forged_bytes)

    with pytest.raises(SystemExit, match="pending scheduler differs"):
        gen.main(["--out", str(output_dir), *arguments])
    assert shard.read_bytes() == original_shard
    assert not marker.exists()
    assert state_path.read_bytes() == forged_bytes


def test_rehashed_saturation_telemetry_forgery_is_rejected_by_replay(tmp_path):
    output_dir = tmp_path / "telemetry-forgery"
    arguments = (
        "--source",
        "template",
        "--auto-complexity",
        "--max-complexity",
        "0",
        "--complexity-window",
        "1",
        "--complexity-threshold",
        "1",
        "--max-candidate-attempts",
        "2",
    )
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    manifest = egm.read_generation_manifest(output_dir)
    shard = output_dir / "english_candidates_0001.jsonl"
    marker = gen.structural_saturation_marker(shard)
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["unique_structures"] += 1
    marker_bytes = gen._canonical_json_line(payload)
    marker.write_bytes(marker_bytes)

    state_path = egm.auto_complexity_state_path(output_dir)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    shard_record = gen._auto_shard_record(shard, 2)
    marker_record = {
        "name": marker.name,
        "sha256": hashlib.sha256(marker_bytes).hexdigest(),
        "payload": payload,
    }
    state["committed"]["candidate_chain_sha256"] = (
        egm.advance_candidate_chain_sha256(
            egm.initial_candidate_chain_sha256(manifest["manifest_sha256"]),
            file_index=1,
            shard=shard_record,
            terminal_marker=marker_record,
        )
    )
    state["state_sha256"] = egm.canonical_auto_complexity_state_sha256(state)
    state_path.write_text(
        json.dumps(state, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    before = shard.read_bytes()

    resumed = _cli(output_dir, *arguments)

    assert resumed.returncode != 0
    assert "telemetry differs from deterministic replay" in resumed.stderr
    assert shard.read_bytes() == before
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_static_target_marker_requires_exact_deterministic_attainment(tmp_path):
    output_dir = tmp_path / "static-target-forgery"
    arguments = (
        "--source",
        "template",
        "--per-file",
        "10",
        "--target-unique-skeletons",
        "2",
    )
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    marker = gen.target_stop_marker(shard)
    rows = shard.read_bytes().splitlines(keepends=True)
    assert 1 < len(rows) < 10
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["line_count"] = 1
    forged_shard = rows[0]
    forged_marker = gen._canonical_json_line(payload)
    shard.write_bytes(forged_shard)
    marker.write_bytes(forged_marker)

    resumed = _cli(output_dir, *arguments)

    assert resumed.returncode != 0
    assert "target-stop marker disagrees with scheduler replay" in resumed.stderr
    assert shard.read_bytes() == forged_shard
    assert marker.read_bytes() == forged_marker
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_static_saturation_marker_requires_exact_replayed_telemetry(tmp_path):
    output_dir = tmp_path / "static-saturation-forgery"
    arguments = (
        "--source",
        "template",
        "--max-complexity",
        "0",
        "--complexity-window",
        "1",
        "--complexity-threshold",
        "1",
        "--max-candidate-attempts",
        "2",
    )
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    marker = gen.structural_saturation_marker(shard)
    payload = json.loads(marker.read_text(encoding="utf-8"))
    payload["unique_structures"] += 1
    forged_marker = gen._canonical_json_line(payload)
    marker.write_bytes(forged_marker)
    original_shard = shard.read_bytes()

    resumed = _cli(output_dir, *arguments)

    assert resumed.returncode != 0
    assert "telemetry differs from deterministic replay" in resumed.stderr
    assert shard.read_bytes() == original_shard
    assert marker.read_bytes() == forged_marker
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_obsolete_low_rate_saturation_marker_is_rejected_before_mutation(
    tmp_path,
):
    output_dir = tmp_path / "obsolete-low-rate-marker"
    arguments = (
        "--source",
        "template",
        "--max-complexity",
        "0",
        "--complexity-window",
        "1",
        "--complexity-threshold",
        "1",
        "--max-candidate-attempts",
        "2",
    )
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    marker = gen.structural_saturation_marker(shard)
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload["reason"] == "zero_novelty_window_exhausted"
    payload["reason"] = "novelty_window_exhausted"
    forged_marker = gen._canonical_json_line(payload)
    marker.write_bytes(forged_marker)
    original_shard = shard.read_bytes()

    resumed = _cli(output_dir, *arguments)

    assert resumed.returncode != 0
    assert "structural-saturation marker is malformed" in resumed.stderr
    assert shard.read_bytes() == original_shard
    assert marker.read_bytes() == forged_marker
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_static_resume_restores_window_and_proposal_state_byte_exactly(tmp_path):
    uninterrupted = tmp_path / "static-uninterrupted"
    resumed = tmp_path / "static-resumed"
    arguments = (
        "--source",
        "template",
        "--complexity-window",
        "50",
        "--complexity-threshold",
        "0.1",
        "--max-candidate-attempts",
        "200",
    )

    whole = _cli(uninterrupted, *arguments, "--max-files", "2")
    first = _cli(resumed, *arguments)
    second = _cli(resumed, *arguments)

    assert whole.returncode == 0, whole.stderr
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    expected = {
        path.name: path.read_bytes()
        for path in uninterrupted.iterdir()
        if path.name != egm.RUN_LOCK_FILENAME
    }
    actual = {
        path.name: path.read_bytes()
        for path in resumed.iterdir()
        if path.name != egm.RUN_LOCK_FILENAME
    }
    assert actual == expected
    assert sum(
        name.startswith(gen.FILE_PREFIX) and name.endswith(gen.FILE_SUFFIX)
        for name in actual
    ) == 2


def test_oversized_state_and_candidate_row_fail_before_replay_or_mutation(tmp_path):
    state_root = tmp_path / "oversized-state"
    arguments = ("--source", "template", "--auto-complexity")
    first = _cli(state_root, *arguments)
    assert first.returncode == 0, first.stderr
    state_shard = state_root / "english_candidates_0001.jsonl"
    state_before = state_shard.read_bytes()
    egm.auto_complexity_state_path(state_root).write_bytes(
        b"{" + b" " * egm.MAX_AUTO_COMPLEXITY_STATE_BYTES + b"}"
    )

    oversized_state = _cli(state_root, *arguments)
    assert oversized_state.returncode != 0
    assert "exceeds the" in oversized_state.stderr
    assert state_shard.read_bytes() == state_before
    assert not (state_root / "english_candidates_0002.jsonl").exists()

    row_root = tmp_path / "oversized-row"
    row_first = _cli(row_root, *arguments)
    assert row_first.returncode == 0, row_first.stderr
    row_shard = row_root / "english_candidates_0001.jsonl"
    row_shard.write_bytes(
        b'{' + b'x' * egm.MAX_CANDIDATE_ROW_BYTES + b'}\n'
    )
    oversized_row = _cli(row_root, *arguments)
    assert oversized_row.returncode != 0
    assert "row exceeds the byte limit" in oversized_row.stderr
    assert not (row_root / "english_candidates_0002.jsonl").exists()


def test_replay_work_forgery_and_oversized_cli_bound_fail_closed(tmp_path):
    output_dir = tmp_path / "work-forgery"
    arguments = ("--source", "template", "--auto-complexity")
    first = _cli(output_dir, *arguments)
    assert first.returncode == 0, first.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    original = shard.read_bytes()
    state_path = egm.auto_complexity_state_path(output_dir)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    scheduler = state["committed"]["scheduler"]
    delta = egm.MAX_AUTO_REPLAY_ATTEMPTS + 1 - scheduler["attempts_committed"]
    scheduler["proposal_counts"][0]["count"] += delta
    scheduler["attempts_committed"] += delta
    state["state_sha256"] = egm.canonical_auto_complexity_state_sha256(state)
    state_path.write_text(
        json.dumps(state, ensure_ascii=True, separators=(",", ":"), sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    forged = _cli(output_dir, *arguments)
    assert forged.returncode != 0
    assert "replay ceiling" in forged.stderr
    assert shard.read_bytes() == original
    assert not (output_dir / "english_candidates_0002.jsonl").exists()

    excessive = tmp_path / "excessive-cli"
    rejected = _cli(
        excessive,
        "--source",
        "template",
        "--max-candidate-attempts",
        str(egm.MAX_ATTEMPTS_PER_SHARD + 1),
    )
    assert rejected.returncode != 0
    assert "hard per-shard work ceiling" in rejected.stderr
    assert not egm.generation_manifest_path(excessive).exists()
    assert not list(excessive.glob("english_candidates_*.jsonl"))


def test_external_v2_root_needs_no_manifest_but_structural_state_is_bound(tmp_path):
    external = tmp_path / "external"
    gen.write_candidates_file(external, 1, 1)
    egm.generation_manifest_path(external).unlink()
    active = tmp_path / "active"

    result = _cli(
        active,
        "--source",
        "template",
        "--dupe-root",
        str(external),
        "--max-candidate-attempts",
        "2",
    )

    assert result.returncode == 0, result.stderr
    manifest = egm.read_generation_manifest(active)
    assert manifest["external_dupe_state"]["unique_structures"] == 1
    assert not egm.generation_manifest_path(external).exists()


def test_overlapping_active_dupe_root_is_rejected(tmp_path):
    output_dir = tmp_path / "active"
    first = _cli(output_dir, "--source", "template")
    assert first.returncode == 0, first.stderr

    second = _cli(
        output_dir,
        "--source",
        "template",
        "--dupe-root",
        str(output_dir),
    )

    assert second.returncode != 0
    assert "overlaps active output" in second.stderr


def test_run_lock_rejects_concurrent_cli_entry(tmp_path):
    output_dir = tmp_path / "active"

    with egm.generation_run_lock(output_dir):
        with pytest.raises(SystemExit, match="another generator"):
            gen.main(
                [
                    "--out",
                    str(output_dir),
                    "--source",
                    "template",
                    "--per-file",
                    "1",
                    "--max-files",
                    "1",
                ]
            )


def test_topology_rejects_gap_noncanonical_name_and_blank_padding(tmp_path):
    gap = tmp_path / "gap"
    gen.write_candidates_file(gap, 1, 1)
    manifest = egm.read_generation_manifest(gap)
    (gap / "english_candidates_0001.jsonl").rename(
        gap / "english_candidates_0003.jsonl"
    )
    with pytest.raises(egm.GenerationManifestError, match="contiguous"):
        gen.validate_candidate_shard_topology(gap, 1, manifest)

    malformed_name = tmp_path / "name"
    egm.write_generation_manifest_atomic(malformed_name, manifest)
    (malformed_name / "english_candidates_foo.jsonl").write_text(
        "{}\n", encoding="utf-8"
    )
    with pytest.raises(egm.GenerationManifestError, match="non-canonical"):
        gen.validate_candidate_shard_topology(malformed_name, 1, manifest)

    blank = tmp_path / "blank"
    gen.write_candidates_file(blank, 1, 2)
    blank_manifest = egm.read_generation_manifest(blank)
    path = blank / "english_candidates_0001.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    path.write_text(rows[0] + "\n\n", encoding="utf-8")
    with pytest.raises(egm.GenerationManifestError, match="blank line"):
        gen.validate_candidate_shard_topology(blank, 2, blank_manifest)


def test_resume_replays_every_row_and_rejects_recomputed_surface_tampering(tmp_path):
    output_dir = tmp_path / "active"
    first = _cli(output_dir, "--source", "template")
    assert first.returncode == 0, first.stderr
    path = output_dir / "english_candidates_0001.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    rows[0]["response"] += " corrupted"
    rows[0]["fingerprint"] = gen.candidate_fingerprint(rows[0])
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )

    second = _cli(output_dir, "--source", "template")

    assert second.returncode != 0
    assert "differs from deterministic replay" in second.stderr
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_missing_final_newline_is_rejected_or_cleanly_regenerated(tmp_path):
    output_dir = tmp_path / "active"
    first = _cli(output_dir, "--source", "template")
    assert first.returncode == 0, first.stderr
    manifest = egm.read_generation_manifest(output_dir)
    path = output_dir / "english_candidates_0001.jsonl"
    original = path.read_text(encoding="utf-8")
    path.write_text(original.rstrip("\n"), encoding="utf-8")

    with pytest.raises(egm.GenerationManifestError, match="final newline"):
        gen.validate_candidate_shard_topology(output_dir, 2, manifest)

    rerun = _cli(output_dir, "--source", "template")
    assert rerun.returncode == 0, rerun.stderr
    assert "removed incomplete" in rerun.stdout
    assert path.read_text(encoding="utf-8") == original
    assert not (output_dir / "english_candidates_0002.jsonl").exists()


def test_disappearing_requested_external_root_fails_closed(tmp_path):
    active = tmp_path / "active"
    external = tmp_path / "external"
    gen.write_candidates_file(external, 1, 1)
    roots = gen.validate_explicit_dupe_roots(
        [external], active_output_dir=active
    )
    for path in external.iterdir():
        path.unlink()
    external.rmdir()

    with pytest.raises(egm.GenerationManifestError, match="disappeared"):
        gen.load_external_skeleton_snapshot(roots, active)


def test_external_structural_snapshot_rejects_duplicate_json_keys(tmp_path):
    external = tmp_path / "external"
    external.mkdir()
    path = external / "english_candidates_0001.jsonl"
    row = gen.build_candidate(0)
    encoded = json.dumps(row, sort_keys=True)
    duplicate = encoded.replace(
        '"generation":',
        '"generation":{"format":"legacy"},"generation":',
        1,
    )
    path.write_text(duplicate + "\n", encoding="utf-8")

    with pytest.raises(egm.GenerationManifestError, match="duplicate JSON key"):
        gen.load_external_skeleton_snapshot([external], tmp_path / "active")


def test_external_snapshot_binds_before_oracle_or_skeleton(
    tmp_path, monkeypatch
):
    external = tmp_path / "external"
    external.mkdir()
    row = gen.build_candidate(0)
    row["_check"] = {
        "kind": "tautology",
        "expr": "P or not P",
        "variables": ["P"],
        "claim": True,
    }
    path = external / "english_candidates_0001.jsonl"
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")

    fake_oracle = types.SimpleNamespace(
        check_sample_binding=MagicMock(return_value=False),
        check_record=MagicMock(side_effect=AssertionError(
            "oracle verdict ran before sample binding"
        )),
    )
    monkeypatch.setattr(gen, "_load_logic_oracle", lambda: fake_oracle)

    with pytest.raises(
        egm.GenerationManifestError,
        match=(
            r"english_candidates_0001\.jsonl:1: semantic triplet does not "
            r"match the sample bound to _check"
        ),
    ):
        gen.load_external_skeleton_snapshot(
            [external], tmp_path / "active"
        )
    fake_oracle.check_sample_binding.assert_called_once()
    fake_oracle.check_record.assert_not_called()


def test_marker_with_right_manifest_sha_but_wrong_semantics_is_rejected(tmp_path):
    output_dir = tmp_path / "target"
    result = _cli(
        output_dir,
        "--source",
        "template",
        "--target-unique-skeletons",
        "1",
    )
    assert result.returncode == 0, result.stderr
    manifest = egm.read_generation_manifest(output_dir)
    shard = output_dir / "english_candidates_0001.jsonl"
    marker = gen.target_stop_marker(shard)
    payload = json.loads(marker.read_text(encoding="utf-8"))
    assert payload[egm.ARTIFACT_MANIFEST_SHA_FIELD] == manifest["manifest_sha256"]
    payload["target_unique_skeletons"] = 2
    marker.write_text(json.dumps(payload) + "\n", encoding="utf-8")

    with pytest.raises(egm.GenerationManifestError, match="malformed"):
        gen.validate_candidate_shard_topology(output_dir, 2, manifest)


def test_cached_foreign_registry_module_is_evicted(tmp_path):
    fake_path = tmp_path / "english_families.py"
    fake_path.write_text("ENGLISH_FAMILIES = []\n", encoding="utf-8")
    foreign = types.ModuleType("english_families")
    foreign.__file__ = str(fake_path)
    foreign.ENGLISH_FAMILIES = []
    try:
        gen._FAMILIES = None
        gen._FAMILY_TOPIC_GROUPS = None
        sys.modules["english_families"] = foreign

        families = gen._load_families()

        assert families
        loaded = sys.modules["english_families"]
        assert Path(loaded.__file__).resolve() == (
            REPO_ROOT / "english_meaning_pipeline/scripts/english_families.py"
        ).resolve()
    finally:
        gen._FAMILIES = None
        gen._FAMILY_TOPIC_GROUPS = None
        sys.modules.pop("english_families", None)
        canonical = gen._load_families()
        gen._FAMILIES = canonical
        gen._FAMILY_TOPIC_GROUPS = None
        assert canonical


def test_manifest_or_marker_tampering_never_rewrites_existing_shard(tmp_path):
    output_dir = tmp_path / "active"
    result = _cli(output_dir, "--source", "template")
    assert result.returncode == 0, result.stderr
    shard = output_dir / "english_candidates_0001.jsonl"
    original = shard.read_bytes()
    manifest_path = egm.generation_manifest_path(output_dir)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["require_citation"] = not manifest["require_citation"]
    manifest_path.write_text(json.dumps(manifest) + "\n", encoding="utf-8")

    rerun = _cli(output_dir, "--source", "template")

    assert rerun.returncode != 0
    assert shard.read_bytes() == original
    assert not (output_dir / "english_candidates_0002.jsonl").exists()
