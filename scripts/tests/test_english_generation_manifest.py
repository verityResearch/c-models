import copy
import hashlib
import importlib.util
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_ROOT = REPO_ROOT / "scripts"
if str(SCRIPTS_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_ROOT))

import english_generation_manifest as egm  # noqa: E402


def _sha(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def _family_records() -> list[dict[str, str]]:
    return [
        {
            "family_name": "family_alpha",
            "module": "english_topics.family_alpha",
            "source_sha256": _sha("alpha source"),
        },
        {
            "family_name": "family_beta",
            "module": "english_topics.family_beta",
            "source_sha256": _sha("beta source"),
        },
    ]


def _generator_sources() -> list[dict[str, str]]:
    return [
        {
            "path": path,
            "sha256": _sha(f"source bytes for {path}"),
        }
        for path in egm.CORE_GENERATOR_SOURCE_PATHS
    ]


def _schedule() -> list[dict[str, object]]:
    return [
        {"topic": "Logic: Alpha", "family_names": ["family_alpha"]},
        {"topic": "Logic: Beta", "family_names": ["family_beta"]},
    ]


def _complexity_policy(**overrides):
    arguments = {
        "source": "families",
        "requested_starting_tier": 0,
        "auto_complexity": False,
        "max_tier": 3,
        "novelty_window": 2_000,
        "novelty_threshold": 0.02,
    }
    arguments.update(overrides)
    return egm.build_complexity_policy(**arguments)


def _family_manifest(**overrides):
    arguments = {
        "candidate_format": "english-candidates-v2",
        "structural_key_version": "english-structural-v1",
        "dedup_mode": "structural",
        "source": "families",
        "family_balance": "topic",
        "generator_sources": _generator_sources(),
        "families": _family_records(),
        "topic_balanced_schedule": _schedule(),
        "selected_template_topics": [],
        "require_citation": True,
        "complexity_policy": _complexity_policy(),
        "target_unique_skeletons": 0,
        "external_dupe_state": egm.build_external_dupe_state([]),
        "per_file": 100,
        "effective_attempt_stride": 10_000,
    }
    arguments.update(overrides)
    return egm.build_generation_manifest(**arguments)


def _template_manifest(**overrides):
    arguments = {
        "candidate_format": "english-candidates-v2",
        "structural_key_version": "english-structural-v1",
        "dedup_mode": "structural",
        "source": "template",
        "family_balance": "topic",
        "generator_sources": _generator_sources(),
        "families": [],
        "topic_balanced_schedule": [],
        "selected_template_topics": [
            "Formal Logic: Syllogisms",
            "Formal Logic: Truth Tables",
        ],
        "require_citation": True,
        "complexity_policy": egm.build_complexity_policy(
            source="template",
            requested_starting_tier=0,
            auto_complexity=False,
            max_tier=21,
            novelty_window=2_000,
            novelty_threshold=0.02,
        ),
        "target_unique_skeletons": 0,
        "external_dupe_state": egm.build_external_dupe_state([]),
        "per_file": 100,
        "effective_attempt_stride": 10_000,
    }
    arguments.update(overrides)
    return egm.build_generation_manifest(**arguments)


def _write_active_shard(root: Path, content: str = "{}\n") -> Path:
    root.mkdir(parents=True, exist_ok=True)
    shard = root / "english_candidates_0001.jsonl"
    shard.write_text(content, encoding="utf-8")
    return shard


def test_manifest_has_exact_schema_and_canonical_self_hash():
    manifest = _family_manifest()

    assert manifest["schema"] == "english-generation-run-v2"
    assert set(manifest) == egm._MANIFEST_KEYS
    assert manifest["manifest_sha256"] == egm.canonical_manifest_sha256(manifest)
    body = dict(manifest)
    recorded = body.pop("manifest_sha256")
    expected = hashlib.sha256(
        json.dumps(
            body,
            allow_nan=False,
            ensure_ascii=True,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    assert recorded == expected


@pytest.mark.parametrize(
    "variant",
    [
        {"candidate_format": "english-candidates-v3"},
        {"structural_key_version": "english-structural-v2"},
        {"dedup_mode": "semantic"},
        {"family_balance": "registry"},
        {"require_citation": False},
        {"target_unique_skeletons": 500},
        {"per_file": 101},
        {"effective_attempt_stride": 10_001},
    ],
)
def test_each_scalar_generation_input_changes_manifest_sha(variant):
    assert _family_manifest(**variant)["manifest_sha256"] != _family_manifest()[
        "manifest_sha256"
    ]


def test_manifest_rejects_unknown_dedup_mode():
    with pytest.raises(egm.GenerationManifestError, match="dedup_mode"):
        _family_manifest(dedup_mode="surface")


def test_ordered_registry_name_module_and_source_hash_are_all_bound():
    baseline = _family_manifest()
    variants = []

    renamed = _family_records()
    renamed[0]["family_name"] = "family_gamma"
    renamed_schedule = _schedule()
    renamed_schedule[0]["family_names"] = ["family_gamma"]
    variants.append(
        _family_manifest(
            families=renamed,
            topic_balanced_schedule=renamed_schedule,
        )
    )

    moved = _family_records()
    moved[0]["module"] = "english_topics.family_alpha_moved"
    variants.append(_family_manifest(families=moved))

    changed_source = _family_records()
    changed_source[0]["source_sha256"] = _sha("changed alpha source")
    variants.append(_family_manifest(families=changed_source))

    reordered = list(reversed(_family_records()))
    variants.append(_family_manifest(families=reordered))

    assert all(
        variant["manifest_sha256"] != baseline["manifest_sha256"]
        for variant in variants
    )
    assert "family_index" not in json.dumps(baseline)


def test_ordered_core_generator_paths_and_source_hashes_are_bound():
    baseline = _family_manifest()
    moved = _generator_sources()
    moved[0]["path"] = "scripts/generate_english_candidates_moved.py"
    changed = _generator_sources()
    changed[0]["sha256"] = _sha("generator source drift")
    reordered = list(reversed(_generator_sources()))

    assert _family_manifest(generator_sources=changed)[
        "manifest_sha256"
    ] != baseline["manifest_sha256"]
    for records in (moved, reordered):
        with pytest.raises(egm.GenerationManifestError, match="exact canonical"):
            _family_manifest(generator_sources=records)


def test_topic_bucket_and_family_order_are_bound_by_authoritative_names():
    baseline = _family_manifest()
    reversed_topics = list(reversed(_schedule()))
    reversed_families = copy.deepcopy(_schedule())
    reversed_families[0]["family_names"] = ["family_alpha", "family_beta"]
    reversed_families.pop()

    assert _family_manifest(topic_balanced_schedule=reversed_topics)[
        "manifest_sha256"
    ] != baseline["manifest_sha256"]
    assert _family_manifest(topic_balanced_schedule=reversed_families)[
        "manifest_sha256"
    ] != baseline["manifest_sha256"]


def test_selected_template_topic_order_is_bound():
    baseline = _template_manifest()
    reordered = _template_manifest(
        selected_template_topics=list(
            reversed(baseline["selected_template_topics"])
        )
    )

    assert reordered["manifest_sha256"] != baseline["manifest_sha256"]
    assert reordered["selected_template_topics"] == [
        "Formal Logic: Truth Tables",
        "Formal Logic: Syllogisms",
    ]


@pytest.mark.parametrize(
    "policy",
    [
        _complexity_policy(requested_starting_tier=1),
        _complexity_policy(auto_complexity=True),
        _complexity_policy(max_tier=2),
        _complexity_policy(novelty_window=1_000),
        _complexity_policy(novelty_threshold=0.03),
    ],
)
def test_each_normalized_complexity_policy_input_is_bound(policy):
    assert _family_manifest(complexity_policy=policy)[
        "manifest_sha256"
    ] != _family_manifest()["manifest_sha256"]


def test_family_complexity_policy_normalizes_to_finite_source_tiers():
    policy = _complexity_policy(
        requested_starting_tier=99,
        max_tier=77,
        novelty_window=0,
    )

    assert policy == {
        "requested_starting_tier": 3,
        "auto_complexity": False,
        "max_tier": 3,
        "novelty_window": 1,
        "novelty_threshold": 0.02,
    }
    template_policy = egm.build_complexity_policy(
        source="template",
        requested_starting_tier=99,
        auto_complexity=False,
        max_tier=77,
        novelty_window=0,
        novelty_threshold=0.02,
    )
    assert template_policy["requested_starting_tier"] == 99
    assert template_policy["max_tier"] == 77


@pytest.mark.parametrize("threshold", [float("nan"), float("inf")])
def test_complexity_policy_rejects_invalid_novelty_threshold(threshold):
    with pytest.raises(egm.GenerationManifestError, match="finite number"):
        _complexity_policy(novelty_threshold=threshold)


def test_external_dupe_state_is_portable_order_independent_and_explicitly_empty():
    empty = egm.build_external_dupe_state([])
    first = egm.build_external_dupe_state(
        ["structure-b", "structure-a", "structure-b"],
        max_complexity=2,
    )
    reordered = egm.build_external_dupe_state(
        ["structure-a", "structure-b"],
        max_complexity=2,
    )

    assert empty == {
        "schema": "english-external-dupe-state-v1",
        "unique_structures": 0,
        "max_complexity": 0,
        "structural_keys_sha256": hashlib.sha256(b"[]").hexdigest(),
    }
    assert first == reordered
    assert first["unique_structures"] == 2
    assert first["structural_keys_sha256"] == hashlib.sha256(
        b'["structure-a","structure-b"]'
    ).hexdigest()


def test_external_dupe_structure_or_max_complexity_drift_is_bound():
    baseline = _family_manifest()
    structure_drift = egm.build_external_dupe_state(
        ["structure-a"], max_complexity=1
    )
    complexity_drift = egm.build_external_dupe_state(
        ["structure-a"], max_complexity=2
    )

    assert _family_manifest(external_dupe_state=structure_drift)[
        "manifest_sha256"
    ] != baseline["manifest_sha256"]
    assert _family_manifest(external_dupe_state=complexity_drift)[
        "manifest_sha256"
    ] != _family_manifest(external_dupe_state=structure_drift)["manifest_sha256"]


def test_source_switch_requires_source_specific_registry_shape():
    family_manifest = _family_manifest()
    template_manifest = _template_manifest()

    assert family_manifest["manifest_sha256"] != template_manifest["manifest_sha256"]
    with pytest.raises(egm.GenerationManifestError, match="must not bind"):
        egm.build_generation_manifest(
            candidate_format="english-candidates-v2",
            structural_key_version="english-structural-v1",
            dedup_mode="structural",
            source="template",
            family_balance="topic",
            generator_sources=_generator_sources(),
            families=_family_records(),
            topic_balanced_schedule=_schedule(),
            selected_template_topics=["Formal Logic: Syllogisms"],
            require_citation=True,
            complexity_policy=egm.build_complexity_policy(
                source="template",
                requested_starting_tier=0,
                auto_complexity=False,
                max_tier=21,
                novelty_window=2_000,
                novelty_threshold=0.02,
            ),
            target_unique_skeletons=0,
            external_dupe_state=egm.build_external_dupe_state([]),
            per_file=100,
            effective_attempt_stride=10_000,
        )


def test_describe_family_sources_hashes_exact_module_bytes_in_registry_order(
    tmp_path,
):
    module_path = tmp_path / "manifest_test_families.py"
    original = (
        "def family_alpha(idx, complexity=0):\n"
        "    return idx + complexity\n\n"
        "def family_beta(idx, complexity=0):\n"
        "    return idx + complexity + 1\n"
    )
    module_path.write_text(original, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("manifest_test_families", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        records = egm.describe_family_sources(
            [module.family_beta, module.family_alpha]
        )
        exact_sha = hashlib.sha256(original.encode("utf-8")).hexdigest()

        assert [record["family_name"] for record in records] == [
            "family_beta",
            "family_alpha",
        ]
        assert {record["module"] for record in records} == {
            "manifest_test_families"
        }
        assert {record["source_sha256"] for record in records} == {exact_sha}

        module_path.write_text(original + "# source drift\n", encoding="utf-8")
        drifted = egm.describe_family_sources([module.family_beta, module.family_alpha])
        assert drifted[0]["source_sha256"] != exact_sha
    finally:
        sys.modules.pop(spec.name, None)


def test_describe_family_sources_rejects_closure_identity_alias(tmp_path):
    module_path = tmp_path / "manifest_closure_family.py"
    module_path.write_text(
        "def make(value):\n"
        "    def family_same(idx, complexity=0):\n"
        "        return value + idx + complexity\n"
        "    return family_same\n"
        "family_same = make(1)\n",
        encoding="utf-8",
    )
    spec = importlib.util.spec_from_file_location(
        "manifest_closure_family", module_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        with pytest.raises(egm.GenerationManifestError, match="top-level"):
            egm.describe_family_sources([module.family_same])
    finally:
        sys.modules.pop(spec.name, None)


def test_canonical_core_generator_source_set_is_complete_and_readable():
    assert egm.CORE_GENERATOR_SOURCE_PATHS == (
        "scripts/generate_english_candidates.py",
        "scripts/english_generation_manifest.py",
        "english_meaning_pipeline/scripts/english_families.py",
        "english_meaning_pipeline/scripts/family_contract.py",
        "english_meaning_pipeline/scripts/logic_oracle.py",
        "english_meaning_pipeline/scripts/finite_monadic_logic.py",
        "english_meaning_pipeline/scripts/finite_set_relation.py",
        "english_meaning_pipeline/scripts/finite_relational_logic.py",
        "english_meaning_pipeline/src/generation/topic_tree.py",
        "english_meaning_pipeline/src/verification/thought_gate.py",
    )
    records = egm.describe_generator_sources(REPO_ROOT)

    assert [record["path"] for record in records] == list(
        egm.CORE_GENERATOR_SOURCE_PATHS
    )
    for record in records:
        assert record["sha256"] == hashlib.sha256(
            (REPO_ROOT / record["path"]).read_bytes()
        ).hexdigest()


def test_any_core_generator_source_byte_drift_changes_manifest_sha(tmp_path):
    relative_paths = egm.CORE_GENERATOR_SOURCE_PATHS
    for index, relative in enumerate(relative_paths):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"source {index}\n", encoding="utf-8")
    baseline_sources = egm.describe_generator_sources(tmp_path, relative_paths)
    baseline_sha = _family_manifest(generator_sources=baseline_sources)[
        "manifest_sha256"
    ]

    for index, relative in enumerate(relative_paths):
        path = tmp_path / relative
        original = path.read_bytes()
        path.write_bytes(original + b"# drift\n")
        drifted_sources = egm.describe_generator_sources(tmp_path, relative_paths)
        assert _family_manifest(generator_sources=drifted_sources)[
            "manifest_sha256"
        ] != baseline_sha
        path.write_bytes(original)


def test_describe_topic_schedule_translates_run_local_positions_to_names():
    schedule = egm.describe_topic_balanced_schedule(
        ["Topic B", "Topic A"],
        {"Topic A": [0], "Topic B": [1]},
        _family_records(),
    )

    assert schedule == [
        {"topic": "Topic B", "family_names": ["family_beta"]},
        {"topic": "Topic A", "family_names": ["family_alpha"]},
    ]
    with pytest.raises(egm.GenerationManifestError, match="out of range"):
        egm.describe_topic_balanced_schedule(
            ["Topic A"], {"Topic A": [2]}, _family_records()
        )


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda value: value.update(extra=True), "wrong fields"),
        (lambda value: value.__setitem__("per_file", True), "positive integer"),
        (
            lambda value: value.__setitem__("effective_attempt_stride", 99),
            "at least per_file",
        ),
        (
            lambda value: value["families"].append(copy.deepcopy(value["families"][0])),
            "not unique",
        ),
        (
            lambda value: value["topic_balanced_schedule"][0]["family_names"].append(
                "family_beta"
            ),
            "exactly once",
        ),
    ],
)
def test_manifest_schema_rejects_ambiguous_or_inconsistent_values(mutation, message):
    manifest = _family_manifest()
    mutation(manifest)
    manifest["manifest_sha256"] = egm.canonical_manifest_sha256(manifest)

    with pytest.raises(egm.GenerationManifestError, match=message):
        egm.validate_generation_manifest(manifest)


def test_fresh_root_writes_one_atomic_canonical_manifest(tmp_path):
    output_dir = tmp_path / "fresh"
    expected = _family_manifest()

    actual = egm.ensure_generation_manifest(output_dir, expected)
    path = egm.generation_manifest_path(output_dir)

    assert actual == expected
    assert egm.read_generation_manifest(output_dir) == expected
    assert path.read_text(encoding="utf-8").endswith("\n")
    assert not list(output_dir.glob("*.tmp"))
    assert not list(output_dir.glob(".*.tmp"))


def test_empty_root_replaces_malformed_but_not_valid_initialized_manifest(tmp_path):
    expected = _family_manifest()
    output_dir = tmp_path / "empty"
    output_dir.mkdir()
    path = egm.generation_manifest_path(output_dir)
    path.write_text("not json\n", encoding="utf-8")

    assert egm.ensure_generation_manifest(output_dir, expected) == expected
    assert egm.read_generation_manifest(output_dir) == expected

    replacement = _family_manifest(per_file=200, effective_attempt_stride=20_000)
    with pytest.raises(egm.GenerationManifestError, match="initialized run"):
        egm.ensure_generation_manifest(output_dir, replacement)
    assert egm.read_generation_manifest(output_dir) == expected


def test_conflicting_concurrent_initializers_cannot_both_succeed(tmp_path):
    output_dir = tmp_path / "contended"
    manifests = [
        _family_manifest(),
        _family_manifest(per_file=200, effective_attempt_stride=20_000),
    ]

    def initialize(manifest):
        try:
            return ("ok", egm.ensure_generation_manifest(output_dir, manifest))
        except egm.GenerationManifestError as exc:
            return ("error", str(exc))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(initialize, manifests))

    assert sorted(result[0] for result in results) == ["error", "ok"]
    winner = next(result[1] for result in results if result[0] == "ok")
    assert egm.read_generation_manifest(output_dir) == winner


def test_lease_must_be_live_and_bound_to_the_same_output_root(tmp_path):
    output_dir = tmp_path / "leased"
    other = tmp_path / "other"
    manifest = _family_manifest()

    with egm.generation_run_lock(output_dir) as lease:
        assert egm.ensure_generation_manifest(
            output_dir, manifest, lease=lease
        ) == manifest
        with pytest.raises(egm.GenerationManifestError, match="path-matched"):
            egm.ensure_generation_manifest(other, manifest, lease=lease)
    with pytest.raises(egm.GenerationManifestError, match="path-matched"):
        egm.ensure_generation_manifest(output_dir, manifest, lease=lease)


@pytest.mark.parametrize("output_dir", [Path("/"), Path("/tmp/child/..")])
def test_generation_lease_rejects_root_aliases(output_dir):
    with pytest.raises(egm.GenerationManifestError, match="non-root"):
        with egm.generation_run_lock(output_dir):
            pass


def test_parent_lock_serializes_replaced_output_directory_and_old_lease_fails(tmp_path):
    output_dir = tmp_path / "active"
    moved = tmp_path / "moved-active"

    with egm.generation_run_lock(output_dir, blocking=False) as lease:
        output_dir.rename(moved)
        output_dir.mkdir()

        with pytest.raises(egm.GenerationManifestError, match="another generator"):
            with egm.generation_run_lock(output_dir, blocking=False):
                pass
        with pytest.raises(egm.GenerationManifestError, match="replaced"):
            egm.require_generation_run_lease(output_dir, lease)


def test_leased_read_rejects_symlink_and_hardlink_aliases(tmp_path):
    output_dir = tmp_path / "active"
    victim = tmp_path / "victim.json"
    victim.write_text("{}\n", encoding="utf-8")

    with egm.generation_run_lock(output_dir) as lease:
        symlink = output_dir / "symlink.json"
        symlink.symlink_to(victim)
        with pytest.raises(egm.GenerationManifestError):
            egm.leased_read_bytes(
                output_dir,
                lease,
                symlink.name,
                maximum_bytes=100,
                description="test artifact",
            )

        hardlink = output_dir / "hardlink.json"
        hardlink.hardlink_to(victim)
        with pytest.raises(egm.GenerationManifestError, match="non-hardlinked"):
            egm.leased_read_bytes(
                output_dir,
                lease,
                hardlink.name,
                maximum_bytes=100,
                description="test artifact",
            )


def test_leased_directory_listing_fails_at_a_bounded_entry_ceiling(
    tmp_path, monkeypatch
):
    output_dir = tmp_path / "active"
    monkeypatch.setattr(egm, "MAX_OUTPUT_DIRECTORY_ENTRIES", 2)

    with egm.generation_run_lock(output_dir) as lease:
        (output_dir / "one.json").write_text("{}\n", encoding="utf-8")
        assert egm.leased_list_names(output_dir, lease) == [
            ".english_generation_run.lock",
            "one.json",
        ]
        (output_dir / "two.json").write_text("{}\n", encoding="utf-8")
        with pytest.raises(egm.GenerationManifestError, match="entry ceiling"):
            egm.leased_list_names(output_dir, lease)


def test_candidate_publish_never_clobbers_a_concurrently_created_destination(
    tmp_path,
):
    output_dir = tmp_path / "active"
    destination_name = "english_candidates_0001.jsonl"

    with egm.generation_run_lock(output_dir) as lease:
        staging = egm.create_leased_staging_file(
            output_dir,
            lease,
            destination_name,
        )
        try:
            os.write(staging.descriptor, b"staged candidate\n")
            os.fsync(staging.descriptor)
            concurrent = output_dir / destination_name
            concurrent.write_bytes(b"concurrent writer\n")
            concurrent_inode = concurrent.stat().st_ino

            with pytest.raises(
                egm.GenerationManifestError,
                match="already exists|refusing to overwrite",
            ):
                egm.publish_leased_staging_file(output_dir, staging)

            assert concurrent.read_bytes() == b"concurrent writer\n"
            assert concurrent.stat().st_ino == concurrent_inode
        finally:
            egm.close_leased_staging_file(staging, remove=True)


def test_interrupted_dual_link_publication_is_repaired_before_validation(
    tmp_path,
):
    output_dir = tmp_path / "active"
    destination_name = "english_candidates_0001.jsonl"

    with egm.generation_run_lock(output_dir) as lease:
        staging = egm.create_leased_staging_file(
            output_dir,
            lease,
            destination_name,
        )
        try:
            os.write(staging.descriptor, b"durable candidate\n")
            os.fsync(staging.descriptor)
            os.link(
                staging.name,
                destination_name,
                src_dir_fd=lease.directory_descriptor,
                dst_dir_fd=lease.directory_descriptor,
                follow_symlinks=False,
            )
            assert os.fstat(staging.descriptor).st_nlink == 2

            assert (
                egm.repair_interrupted_candidate_publications(
                    output_dir, lease
                )
                == 1
            )

            assert not (output_dir / staging.name).exists()
            destination = output_dir / destination_name
            assert destination.read_bytes() == b"durable candidate\n"
            assert destination.stat().st_nlink == 1
        finally:
            egm.close_leased_staging_file(staging, remove=True)


def test_manifest_rejects_complexity_policy_from_the_wrong_source():
    manifest = _family_manifest()
    manifest["complexity_policy"] = egm.build_complexity_policy(
        source="template",
        requested_starting_tier=99,
        auto_complexity=False,
        max_tier=77,
        novelty_window=2_000,
        novelty_threshold=0.02,
    )
    manifest["manifest_sha256"] = egm.canonical_manifest_sha256(manifest)

    with pytest.raises(egm.GenerationManifestError, match="not normalized"):
        egm.validate_generation_manifest(manifest)


def test_active_resume_rejects_missing_manifest_even_for_empty_saturation_shard(
    tmp_path,
):
    output_dir = tmp_path / "active"
    _write_active_shard(output_dir, content="")

    assert egm.has_active_candidate_output(output_dir)
    with pytest.raises(egm.GenerationManifestError, match="refusing to resume.*no"):
        egm.ensure_generation_manifest(output_dir, _family_manifest())
    assert not egm.generation_manifest_path(output_dir).exists()


@pytest.mark.parametrize(
    "raw, message",
    [
        ("not json\n", "malformed"),
        ('{"schema":"first","schema":"second"}\n', "duplicate JSON key"),
        ('{"value":NaN}\n', "non-finite JSON number"),
    ],
)
def test_active_resume_rejects_malformed_manifest(tmp_path, raw, message):
    output_dir = tmp_path / "active"
    _write_active_shard(output_dir)
    egm.generation_manifest_path(output_dir).write_text(raw, encoding="utf-8")

    with pytest.raises(egm.GenerationManifestError, match=message):
        egm.ensure_generation_manifest(output_dir, _family_manifest())


def test_active_resume_rejects_self_hash_corruption(tmp_path):
    output_dir = tmp_path / "active"
    _write_active_shard(output_dir)
    manifest = _family_manifest()
    manifest["manifest_sha256"] = "0" * 64
    egm.generation_manifest_path(output_dir).write_text(
        json.dumps(manifest), encoding="utf-8"
    )

    with pytest.raises(egm.GenerationManifestError, match="does not match"):
        egm.ensure_generation_manifest(output_dir, _family_manifest())


def test_active_resume_rejects_valid_manifest_drift_without_rewriting(tmp_path):
    output_dir = tmp_path / "active"
    _write_active_shard(output_dir)
    original = _family_manifest()
    egm.write_generation_manifest_atomic(output_dir, original)
    original_bytes = egm.generation_manifest_path(output_dir).read_bytes()

    expected = _family_manifest(
        per_file=200,
        effective_attempt_stride=20_000,
    )
    with pytest.raises(egm.GenerationManifestError, match="per_file"):
        egm.ensure_generation_manifest(output_dir, expected)

    assert egm.generation_manifest_path(output_dir).read_bytes() == original_bytes


def test_external_v2_dupe_root_remains_structural_only_not_manifest_bound(tmp_path):
    external = tmp_path / "external-dupe-root"
    _write_active_shard(
        external,
        json.dumps(
            {
                "instruction": "i",
                "thought": "By modus ponens, p implies q.",
                "response": "q",
                "topic": "Logic",
                "generation": {"format": "english-candidates-v2"},
            }
        )
        + "\n",
    )
    active = tmp_path / "new-active-run"

    # The foreign root needs no manifest, while its derived portable structural
    # state is explicitly bound into the active run.
    external_state = egm.build_external_dupe_state(
        ["english-structural-v1:test-key"], max_complexity=2
    )
    expected = _family_manifest(external_dupe_state=external_state)
    egm.ensure_generation_manifest(active, expected)

    assert (external / "english_candidates_0001.jsonl").is_file()
    assert not egm.generation_manifest_path(external).exists()
    with pytest.raises(egm.GenerationManifestError, match="has no"):
        egm.read_generation_manifest(external)
    assert egm.read_generation_manifest(active) == expected
    assert egm.read_generation_manifest(active)["external_dupe_state"] == external_state


def test_target_and_saturation_artifacts_bind_to_exact_manifest_sha():
    manifest = _family_manifest()
    other = _family_manifest(per_file=200, effective_attempt_stride=20_000)

    target = egm.bind_artifact_to_generation_manifest(
        {"kind": "target_unique_skeletons_stop"}, manifest
    )
    saturation = egm.bind_artifact_to_generation_manifest(
        {"kind": "structural_saturation"}, manifest
    )

    assert target[egm.ARTIFACT_MANIFEST_SHA_FIELD] == manifest["manifest_sha256"]
    assert egm.artifact_matches_generation_manifest(target, manifest)
    assert egm.artifact_matches_generation_manifest(saturation, manifest)
    assert not egm.artifact_matches_generation_manifest(target, other)
    assert not egm.artifact_matches_generation_manifest(
        {"kind": "target_unique_skeletons_stop"}, manifest
    )
    with pytest.raises(egm.GenerationManifestError, match="different"):
        egm.bind_artifact_to_generation_manifest(target, other)


def test_atomic_write_failure_preserves_previous_manifest_and_cleans_temp(
    monkeypatch, tmp_path
):
    output_dir = tmp_path / "active"
    original = _family_manifest()
    replacement = _family_manifest(
        per_file=200,
        effective_attempt_stride=20_000,
    )
    egm.write_generation_manifest_atomic(output_dir, original)
    original_bytes = egm.generation_manifest_path(output_dir).read_bytes()

    def fail_replace(source, destination, **_kwargs):
        raise OSError("simulated rename failure")

    monkeypatch.setattr(egm.os, "replace", fail_replace)
    with pytest.raises(egm.GenerationManifestError, match="simulated rename failure"):
        egm.write_generation_manifest_atomic(output_dir, replacement)

    assert egm.generation_manifest_path(output_dir).read_bytes() == original_bytes
    assert not list(output_dir.glob("*.tmp"))
    assert not list(output_dir.glob(".*.tmp"))
