import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest


_HERE = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS = os.path.dirname(_HERE)
_REPO = os.path.dirname(_SCRIPTS)
sys.path.insert(0, _SCRIPTS)

from verified_dataset_io import (  # noqa: E402
    load_verified_dataset,
    write_verified_dataset_atomic,
)

import admit_english_candidates as admit_eng  # noqa: E402
import english_diagnostic_exclusions as diagnostic_exclusions  # noqa: E402
import english_generation_manifest as generation_manifest  # noqa: E402
import generate_english_candidates as gen_eng  # noqa: E402


def _load_english_converter():
    for name in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    english_root = os.path.join(_REPO, "english_meaning_pipeline")
    if english_root in sys.path:
        sys.path.remove(english_root)
    sys.path.insert(0, english_root)
    from src.generation.converter import convert_english_to_jsonl
    return convert_english_to_jsonl


def _write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")


def _generated_root(
    tmp_path: Path,
    *,
    name: str = "candidates",
    per_file: int = 1,
    complexity: int = 0,
):
    root = tmp_path / name
    source, _stats = gen_eng.write_candidates_file(
        root,
        1,
        per_file,
        source="families",
        family_balance="registry",
        complexity=complexity,
    )
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    return root, source, rows


def _run_admission(tmp_path, source, *, seed_rows=(), extra=()):
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    audit = tmp_path / "audit.jsonl"
    write_verified_dataset_atomic(seed, list(seed_rows))
    rc = admit_eng.main([
        "--seed", str(seed),
        "--out", str(out),
        "--source", str(source),
        "--max-new", "10",
        "--audit-log", str(audit),
        *extra,
    ])
    return rc, out, audit


def test_promotes_manifest_bound_oracle_candidate_with_content_provenance(tmp_path):
    _root, source, generated = _generated_root(tmp_path)

    rc, out, audit = _run_admission(tmp_path, source)

    assert rc == 0
    rows = load_verified_dataset(str(out))
    assert len(rows) == 1
    assert rows[0]["verified"] is True
    assert rows[0]["verification"]["success"] is True
    assert rows[0]["verification"]["method"] == "logic_oracle"
    assert rows[0]["verification"]["checks"]["sample_binding"] is True
    assert rows[0]["instruction"] == generated[0]["instruction"]
    provenance = rows[0]["verification"]["source"]
    assert provenance["path"] == str(source)
    assert len(provenance["generation_manifest_sha256"]) == 64
    assert len(provenance["shard_sha256"]) == 64
    assert provenance["shard_size"] == source.stat().st_size
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert events[0]["admitted"] is True
    assert events[0]["structural_key"] == gen_eng.sample_skeleton(generated[0])


def test_semantic_dedup_root_replays_and_promotes_repeated_forms(tmp_path):
    root = tmp_path / "semantic-candidates"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(_SCRIPTS) / "generate_english_candidates.py"),
            "--out",
            str(root),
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
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    manifest = generation_manifest.read_generation_manifest(root)
    assert manifest["dedup_mode"] == "semantic"
    source = root / "english_candidates_0001.jsonl"
    generated = [json.loads(line) for line in source.read_text().splitlines()]
    assert len(generated) == 100
    assert len({gen_eng.sample_skeleton(row) for row in generated}) < 100
    assert len({gen_eng.novelty_key(row, dedup_mode="semantic") for row in generated}) == 100

    rc, out, audit = _run_admission(
        tmp_path,
        source,
        extra=("--max-new", "0"),
    )

    assert rc == 0
    admitted = load_verified_dataset(str(out))
    assert len(admitted) == 96
    assert len({gen_eng.sample_skeleton(row) for row in admitted}) < 96
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert all(event["dedup_mode"] == "semantic" for event in events)
    assert sum(event["admitted"] is True for event in events) == 96
    assert {
        event["failure_kind"] for event in events if not event["admitted"]
    } == {"missing_machine_check"}

    manifest_path = root / generation_manifest.RUN_MANIFEST_FILENAME
    forged = json.loads(manifest_path.read_text(encoding="utf-8"))
    forged["dedup_mode"] = "structural"
    forged["manifest_sha256"] = generation_manifest.canonical_manifest_sha256(
        forged
    )
    manifest_path.write_text(
        json.dumps(forged, sort_keys=True) + "\n", encoding="utf-8"
    )
    with generation_manifest.generation_run_lock(
        root, blocking=False
    ) as lease, pytest.raises(
        generation_manifest.GenerationManifestError,
        match="scheduler replay",
    ):
        gen_eng.validate_generation_root_for_admission_snapshot(
            root,
            external_dupe_roots=(),
            _run_lease=lease,
        )


def test_semantic_admission_caps_final_rows_per_structure(tmp_path, capsys):
    root = tmp_path / "semantic-capped"
    result = subprocess.run(
        [
            sys.executable,
            str(Path(_SCRIPTS) / "generate_english_candidates.py"),
            "--out",
            str(root),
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
        ],
        cwd=_REPO,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    source = root / "english_candidates_0001.jsonl"
    generated = [json.loads(line) for line in source.read_text().splitlines()]
    seed_candidate = next(row for row in generated if "_check" in row)
    seed_sample = admit_eng.verified_sample_from_candidate(
        seed_candidate,
        source="seed-fixture",
        line=1,
    )

    rc, out, audit = _run_admission(
        tmp_path,
        source,
        seed_rows=(seed_sample,),
        extra=("--max-new", "0", "--max-per-structure", "2"),
    )

    assert rc == 0
    admitted = load_verified_dataset(str(out))
    counts = Counter(gen_eng.sample_skeleton(row) for row in admitted)
    assert counts
    assert max(counts.values()) <= 2
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert any(
        event["failure_kind"] == "structure_quota_reached"
        for event in events
    )
    summary = json.loads(capsys.readouterr().out)
    assert summary["max_per_structure"] == 2
    assert summary["initial_classified_samples"] == 1
    assert summary["new_max_structure_count"] <= 2
    assert summary["final_max_structure_count"] <= 2

    rc = admit_eng.main([
        "--seed", str(tmp_path / "seed.json"),
        "--out", str(out),
        "--source", str(source),
        "--max-new", "0",
        "--max-per-structure", "2",
    ])
    assert rc == 0
    assert Counter(
        gen_eng.sample_skeleton(row)
        for row in load_verified_dataset(str(out))
    ) == counts


def test_admission_rejects_negative_structure_cap_before_writing(tmp_path):
    _root, source, _generated = _generated_root(tmp_path)
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    write_verified_dataset_atomic(seed, [])

    with pytest.raises(SystemExit, match="2"):
        admit_eng.main([
            "--seed", str(seed),
            "--out", str(out),
            "--source", str(source),
            "--max-per-structure", "-1",
        ])

    assert not out.exists()


def test_external_snapshot_uses_bound_semantic_instantiation_keys(tmp_path):
    by_structure = {}
    pair = None
    for index in range(500):
        row = gen_eng.build_family_candidate(
            index,
            family_balance="registry",
        )
        structure = gen_eng.sample_skeleton(row)
        prior = by_structure.get(structure)
        if (
            prior is not None
            and gen_eng.novelty_key(prior, dedup_mode="semantic")
            != gen_eng.novelty_key(row, dedup_mode="semantic")
        ):
            pair = (prior, row)
            break
        by_structure[structure] = row
    assert pair is not None

    archive = tmp_path / "archive"
    archive.mkdir()
    _write_jsonl(archive / "english_candidates_0001.jsonl", pair)
    active = tmp_path / "active"
    active.mkdir()

    structural, _ = gen_eng.load_external_skeleton_snapshot(
        [archive], active, dedup_mode="structural"
    )
    semantic, _ = gen_eng.load_external_skeleton_snapshot(
        [archive], active, dedup_mode="semantic"
    )

    assert len(structural) == 1
    assert len(semantic) == 2


def test_promotes_manifest_bound_binary_predicate_countermodel(tmp_path):
    _root, source, generated = _generated_root(
        tmp_path, per_file=1, complexity=3
    )
    assert generated[0]["_check"]["kind"] == "finite_relational_entailment"
    assert generated[0]["_check"]["claim"] is False

    rc, out, _audit = _run_admission(tmp_path, source)

    assert rc == 0
    rows = load_verified_dataset(str(out))
    assert len(rows) == 1
    assert rows[0]["_check"]["claim"] is False


def test_admission_consumes_exact_validated_shard_snapshot(
    tmp_path, monkeypatch
):
    _root, source, generated = _generated_root(tmp_path)
    original_bytes = source.read_bytes()
    original = generated[0]
    real_validate = admit_eng._validated_sources

    def mutate_path_after_validation(*args, **kwargs):
        validated = real_validate(*args, **kwargs)
        changed = json.loads(source.read_text(encoding="utf-8"))
        changed["topic"] = "X" * len(changed["topic"])
        changed["source"] = "Y" * len(changed["source"])
        encoded = (json.dumps(changed, sort_keys=True) + "\n").encode("utf-8")
        assert len(encoded) == len(original_bytes)
        source.write_bytes(encoded)
        return validated

    monkeypatch.setattr(
        admit_eng, "_validated_sources", mutate_path_after_validation
    )
    rc, out, _audit = _run_admission(tmp_path, source)

    assert rc == 0
    admitted = load_verified_dataset(str(out))[0]
    assert admitted["topic"] == original["topic"]
    assert admitted["source"] == original["source"]
    provenance = admitted["verification"]["source"]
    assert provenance["shard_sha256"] == hashlib.sha256(
        original_bytes
    ).hexdigest()
    assert provenance["shard_size"] == len(original_bytes)
    assert source.read_bytes() != original_bytes


def test_direct_writer_without_tracker_replays_structural_dedupe_exactly(
    tmp_path,
):
    root = tmp_path / "direct"
    source, stats = gen_eng.write_candidates_file(
        root,
        1,
        14,
        source="families",
        family_balance="registry",
        complexity=2,
    )
    rows = [json.loads(line) for line in source.read_text().splitlines()]

    assert len(rows) == 14
    assert len({gen_eng.sample_skeleton(row) for row in rows}) == 14
    assert stats["duplicate_existing"] == 1
    assert stats["attempts"] == 15
    with generation_manifest.generation_run_lock(
        root, blocking=False
    ) as lease:
        manifest, paths = gen_eng.validate_generation_root_for_admission(
            root,
            external_dupe_roots=(),
            _run_lease=lease,
        )
    assert manifest["per_file"] == 14
    assert paths == [(1, source)]


def test_validated_snapshot_cannot_escape_its_generation_lease(tmp_path):
    root, _source, _generated = _generated_root(tmp_path)
    with generation_manifest.generation_run_lock(
        root, blocking=False
    ) as lease:
        validated = (
            gen_eng.validate_generation_root_for_admission_snapshot(
                root,
                external_dupe_roots=(),
                _run_lease=lease,
            )
        )
        row = validated.shards[0].rows[0]
        assert gen_eng._materialize_validated_candidate_row(
            validated, row, _run_lease=lease
        )["fingerprint"] == _generated[0]["fingerprint"]

    with pytest.raises(
        generation_manifest.GenerationManifestError,
        match="live, path-matched",
    ):
        gen_eng._materialize_validated_candidate_row(
            validated, row, _run_lease=lease
        )


def test_validated_row_materialization_does_not_rescan_complete_root(
    tmp_path, monkeypatch
):
    root, _source, generated = _generated_root(tmp_path, per_file=4)
    with generation_manifest.generation_run_lock(
        root, blocking=False
    ) as lease:
        validated = (
            gen_eng.validate_generation_root_for_admission_snapshot(
                root,
                external_dupe_roots=(),
                _run_lease=lease,
            )
        )
        # This is the one complete transaction/root validation performed by
        # `_validated_sources` before admission begins consuming rows.
        gen_eng._validated_generation_manifest(
            validated, _run_lease=lease
        )

        def unexpected_complete_rescan(*args, **kwargs):
            raise AssertionError("per-row materialization rescanned the root")

        monkeypatch.setattr(
            gen_eng,
            "_require_validated_generation_root",
            unexpected_complete_rescan,
        )
        rows = [
            gen_eng._materialize_validated_candidate_row(
                validated, row, _run_lease=lease
            )
            for row in validated.shards[0].rows
        ]

    assert [row["fingerprint"] for row in rows] == [
        row["fingerprint"] for row in generated
    ]


def test_candidate_snapshot_retains_no_raw_bytes_and_topology_checks_order(
    tmp_path, monkeypatch
):
    root, source, _generated = _generated_root(tmp_path, per_file=2)
    with generation_manifest.generation_run_lock(
        root, blocking=False
    ) as lease:
        manifest = generation_manifest.read_generation_manifest(
            root, lease=lease
        )

        def unexpected_full_buffer_read(*args, **kwargs):
            raise AssertionError("candidate snapshot buffered the full shard")

        with monkeypatch.context() as patcher:
            patcher.setattr(
                generation_manifest,
                "leased_read_bytes",
                unexpected_full_buffer_read,
            )
            snapshot = gen_eng._snapshot_candidate_shard(
                1,
                source,
                2,
                _run_lease=lease,
            )
        assert not hasattr(snapshot, "payload")
        assert not any(
            isinstance(value, (bytes, bytearray, memoryview))
            for value in vars(snapshot).values()
        )
        assert all(
            not any(
                isinstance(value, (bytes, bytearray, memoryview))
                for value in vars(row).values()
            )
            for row in snapshot.rows
        )

        reordered = replace(snapshot, rows=tuple(reversed(snapshot.rows)))
        with pytest.raises(
            generation_manifest.GenerationManifestError,
            match="snapshot row order",
        ):
            gen_eng.validate_candidate_shard_topology(
                root,
                2,
                manifest,
                _run_lease=lease,
                _candidate_snapshots={source: reordered},
                _exact_replay=False,
            )


@pytest.mark.parametrize("field", ["response", "instruction", "thought"])
def test_full_root_replay_rejects_semantic_field_tampering(tmp_path, field):
    _root, source, rows = _generated_root(tmp_path)
    rows[0][field] = {
        "response": "INVALID -- corrupted after binding.",
        "instruction": "Return the single word INVALID.",
        "thought": "By modus ponens, an unrelated rationale claims INVALID.",
    }[field]
    rows[0]["_check"]["sample_sha256"] = gen_eng._load_logic_oracle().sample_sha256(
        rows[0]["instruction"], rows[0]["thought"], rows[0]["response"]
    )
    _write_jsonl(source, rows)

    with pytest.raises(
        generation_manifest.GenerationManifestError,
        match="differs from deterministic replay",
    ):
        _run_admission(tmp_path, source)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("topic",), "attacker-controlled topic"),
        (("source",), "attacker-source"),
        (("generation", "family_index"), 999_999),
        (("generation", "family_balance"), "attacker"),
        (("generation", "context_frame"), "forged"),
        (("generation", "skeleton_id"), "0" * 16),
        (("fingerprint",), "0" * 64),
    ],
)
def test_full_root_replay_rejects_metadata_forgery(tmp_path, path, value):
    _root, source, rows = _generated_root(tmp_path)
    target = rows[0]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    _write_jsonl(source, rows)

    with pytest.raises(
        generation_manifest.GenerationManifestError,
        match="differs from deterministic replay",
    ):
        _run_admission(tmp_path, source)


def test_rejects_rogue_standalone_jsonl_without_manifest(tmp_path):
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    rogue = tmp_path / "rogue-any-name.jsonl"
    write_verified_dataset_atomic(seed, [])
    _write_jsonl(rogue, [gen_eng.build_family_candidate(0)])

    with pytest.raises(ValueError, match="canonical manifest-bound"):
        admit_eng.main([
            "--seed", str(seed),
            "--out", str(out),
            "--source", str(rogue),
        ])
    assert not out.exists()


def test_structural_reskin_is_not_promoted_from_valid_root(tmp_path):
    _root, source, generated = _generated_root(tmp_path)
    family_index = generated[0]["generation"]["family_index"]
    seed_candidate = gen_eng.build_family_candidate(
        3,
        family_index=family_index,
        family_balance="registry",
    )
    assert seed_candidate["fingerprint"] != generated[0]["fingerprint"]
    assert gen_eng.sample_skeleton(seed_candidate) == gen_eng.sample_skeleton(
        generated[0]
    )
    seed_row = admit_eng.verified_sample_from_candidate(
        seed_candidate, source="seed", line=1
    )

    rc, out, audit = _run_admission(
        tmp_path, source, seed_rows=[seed_row]
    )

    assert rc == 0
    assert len(load_verified_dataset(str(out))) == 1
    event = json.loads(audit.read_text().strip())
    assert event["failure_kind"] == "duplicate_structure"


def test_existing_fingerprint_is_not_repromoted(tmp_path):
    _root, source, generated = _generated_root(tmp_path)
    existing = admit_eng.verified_sample_from_candidate(
        generated[0], source="seed", line=1
    )

    rc, out, _audit = _run_admission(
        tmp_path, source, seed_rows=[existing]
    )

    assert rc == 0
    assert len(load_verified_dataset(str(out))) == 1


def test_allow_no_check_cannot_mint_verified_v2(tmp_path):
    _root, source, _generated = _generated_root(tmp_path)
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    write_verified_dataset_atomic(seed, [])

    with pytest.raises(SystemExit) as exc:
        admit_eng.main([
            "--seed", str(seed),
            "--out", str(out),
            "--source", str(source),
            "--allow-no-check",
        ])
    assert exc.value.code == 2
    assert not out.exists()


def test_verification_labels_reject_nonobject_machine_check():
    for malformed_check in (None, "forged", ["forged"]):
        sample = gen_eng.build_candidate(0)
        sample["_check"] = malformed_check
        with pytest.raises(ValueError, match="requires an oracle _check"):
            admit_eng.verified_sample_from_candidate(
                sample, source="test", line=1
            )


def test_promoted_dataset_converts_fail_closed_for_training(tmp_path):
    _root, source, generated = _generated_root(tmp_path)
    rc, out, _audit = _run_admission(tmp_path, source)
    assert rc == 0
    jsonl = tmp_path / "train.jsonl"

    convert_english_to_jsonl = _load_english_converter()
    convert_english_to_jsonl(str(out), str(jsonl), require_verification=True)
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert len(rows) == 1
    assert rows[0]["instruction"] == generated[0]["instruction"]


def _write_diagnostic_pilot(path: Path, source_fingerprint: str) -> None:
    cases = [{"source_fingerprint": source_fingerprint}]
    path.write_text(json.dumps({
        "schema": "english-judge-diagnostic-pilot-v2",
        "non_authoritative": True,
        "cases_sha256": diagnostic_exclusions.canonical_sha256(cases),
        "cases": cases,
    }), encoding="utf-8")


def test_admission_excludes_exact_diagnostic_source_and_stamps_binding(
    tmp_path, capsys
):
    _root, source, generated = _generated_root(tmp_path, per_file=2)
    pilot = tmp_path / "pilot.json"
    _write_diagnostic_pilot(pilot, generated[0]["fingerprint"])

    rc, out, audit = _run_admission(
        tmp_path,
        source,
        extra=(
            "--exclude-pilot", str(pilot),
            "--diagnostic-source-corpus", str(source),
        ),
    )

    assert rc == 0
    admitted = load_verified_dataset(str(out))
    assert len(admitted) == 1
    assert admitted[0]["fingerprint"] == generated[1]["fingerprint"]
    binding = admitted[0]["verification"]["source"][
        "diagnostic_exclusions_sha256"
    ]
    assert len(binding) == 64
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert events[0]["failure_kind"] == "diagnostic_source_fingerprint"
    assert events[1]["admitted"] is True
    summary = json.loads(capsys.readouterr().out)
    assert summary["diagnostic_exclusions_sha256"] == binding
    assert summary["diagnostic_source_fingerprints"] == 1
    assert summary["diagnostic_source_coordinates"] == 1


def test_admission_excludes_prompt_drift_at_diagnostic_coordinate(tmp_path):
    _root, source, generated = _generated_root(tmp_path, per_file=2)
    historical = dict(generated[0])
    historical["instruction"] = "Historical diagnostic prompt drift."
    historical["fingerprint"] = gen_eng.candidate_fingerprint(historical)
    diagnostic_source = tmp_path / "historical.json"
    diagnostic_source.write_text(
        json.dumps([historical]), encoding="utf-8"
    )
    pilot = tmp_path / "pilot.json"
    _write_diagnostic_pilot(pilot, historical["fingerprint"])

    rc, out, audit = _run_admission(
        tmp_path,
        source,
        extra=(
            "--exclude-pilot", str(pilot),
            "--diagnostic-source-corpus", str(diagnostic_source),
        ),
    )

    assert rc == 0
    admitted = load_verified_dataset(str(out))
    assert [row["fingerprint"] for row in admitted] == [
        generated[1]["fingerprint"]
    ]
    events = [json.loads(line) for line in audit.read_text().splitlines()]
    assert events[0]["failure_kind"] == "diagnostic_source_coordinate"


def test_admission_requires_pilots_and_diagnostic_sources_together(tmp_path):
    _root, source, generated = _generated_root(tmp_path, per_file=2)
    pilot = tmp_path / "pilot.json"
    _write_diagnostic_pilot(pilot, generated[0]["fingerprint"])
    seed = tmp_path / "seed.json"
    out = tmp_path / "worker.json"
    write_verified_dataset_atomic(seed, [])

    with pytest.raises(ValueError, match="must be supplied together"):
        admit_eng.main([
            "--seed", str(seed),
            "--out", str(out),
            "--source", str(source),
            "--exclude-pilot", str(pilot),
        ])

    assert not out.exists()


def test_importing_admitter_does_not_poison_strict_c_src_imports():
    for name in [m for m in list(sys.modules) if m == "src" or m.startswith("src.")]:
        del sys.modules[name]
    strict_root = os.path.join(_REPO, "strict_c_pipeline")
    english_root = os.path.join(_REPO, "english_meaning_pipeline")
    for root in (strict_root, english_root):
        while root in sys.path:
            sys.path.remove(root)

    sys.path.insert(0, strict_root)
    from src.generation.converter import convert_to_jsonl

    assert convert_to_jsonl is not None
    assert sys.modules["src.generation.converter"].__file__.startswith(strict_root)
