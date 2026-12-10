import fcntl
import hashlib
import json
import os
import sys
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event, Lock

import pytest

from _fork_inheritance_fixture import isolated_fork_inheritance_test


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import generate_candidates as generator  # noqa: E402
import strict_c_generation_admission as admission  # noqa: E402


def _family(local_index: int) -> dict:
    return {
        "instruction": f"Implement f_{local_index} as a constant-zero function.",
        "reasoning": "ISO C11 permits returning the integer constant zero.",
        "code": f"int f_{local_index}(void) {{ return 0; }}",
        "testbench": (
            "#include <assert.h>\n"
            f"int f_{local_index}(void);\n"
            f"int main(void) {{ assert(f_{local_index}() == 0); return 0; }}\n"
        ),
        "topic": "admission root fixture",
    }


def _family_b(local_index: int) -> dict:
    return {
        "instruction": f"Implement f_{local_index} as a constant-one function.",
        "reasoning": "A local variable can hold the integer constant one.",
        "code": f"int f_{local_index}(void) {{ int x = 1; return x; }}",
        "testbench": (
            "#include <assert.h>\n"
            f"int f_{local_index}(void);\n"
            f"int main(void) {{ assert(f_{local_index}() == 1); return 0; }}\n"
        ),
        "topic": "swapped admission root fixture",
    }


def _family_with_tests(local_index: int) -> dict:
    return _family(local_index)


def _family_with_testpoints(local_index: int) -> list[dict]:
    return [
        {
            "input": local_index,
            "expected": 0,
            "discriminates_because": "fallback-policy binding fixture",
            "polarity": "positive",
        }
    ]


_family_with_tests.gen_tests = _family_with_testpoints


def _write_root(
    root: Path,
    monkeypatch,
    *,
    auto_complexity: bool = False,
    family=_family,
) -> tuple[dict, dict]:
    monkeypatch.setattr(generator, "FAMILIES", [family])
    with generator.generation_output_lock(str(root)):
        pass
    request = generator.build_generation_request(
        family_index=0,
        per_file=1,
        max_candidate_attempts=1,
        allow_structural_saturation=False,
        auto_complexity=auto_complexity,
        starting_complexity=0,
        max_complexity=3 if auto_complexity else 0,
        complexity_window=8,
        complexity_threshold=0.0,
        target_unique_skeletons=1,
        max_topic_fraction=0.0,
        external_dupe_roots=(),
        external_skeletons=(),
    )
    generator.ensure_generation_manifest(str(root), request)
    generator.enforce_per_file_consistency(
        str(root), request["per_file"], request["configured_max_candidate_attempts"]
    )
    candidate = generator.build_candidate(
        request["effective_attempt_stride"], family_index=0, complexity=0
    )
    shard = root / "candidates_0001.jsonl"
    shard.write_text(json.dumps(candidate) + "\n", encoding="utf-8")
    auto = None
    skeletons = {generator.code_skeleton(candidate["code"])}
    if auto_complexity:
        skeletons = set()
        auto = {
            "complexity": request["starting_complexity"],
            "configured_starting_complexity": request["starting_complexity"],
            "max_complexity": request["max_complexity"],
            "window_size": request["complexity_window"],
            "threshold": request["complexity_threshold"],
            "seen": skeletons,
            "window": deque(maxlen=request["complexity_window"]),
            "silent": True,
        }
        stop_reason, _ = generator._replay_target_prefix_shard(
            str(shard),
            1,
            [candidate],
            request,
            skeletons,
            Counter(),
            auto,
            target_unique_skeletons=0,
        )
        assert stop_reason == "full_shard"
    semantic_sha = generator._candidate_shard_semantic_sha256([candidate])
    chain = generator._extend_candidate_chain(
        generator._EMPTY_CANDIDATE_CHAIN_SHA256, semantic_sha
    )
    state = generator.write_generation_state(
        str(root), request, auto, skeletons, 1, chain
    )
    return request, state


@pytest.fixture
def generation_root(tmp_path, monkeypatch):
    root = tmp_path / "generation-root"
    request, state = _write_root(root, monkeypatch)
    return root, request, state


def _resign_manifest(payload: dict) -> dict:
    payload["generation_contract_sha256"] = generator._canonical_json_sha256(
        payload["generation_contract"]
    )
    unsigned = dict(payload)
    unsigned.pop("manifest_sha256", None)
    payload["manifest_sha256"] = generator._canonical_json_sha256(unsigned)
    return payload


def _resign_state(payload: dict) -> dict:
    unsigned = dict(payload)
    unsigned.pop("state_sha256", None)
    payload["state_sha256"] = generator._canonical_json_sha256(unsigned)
    return payload


def test_valid_root_returns_exact_lease_bound_snapshots(generation_root):
    root, request, state = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        shard = validated.shards[0]
        assert admission.validated_candidate_rows(
            validated, lease=lease
        ) == shard.rows
        row = shard.rows[0]
        materialized = admission.materialize_validated_candidate_row(
            validated, row, lease=lease
        )
        provenance = admission.validated_root_provenance(
            validated, lease=lease
        )

        assert materialized["generation_provenance"]["local_index"] == (
            request["effective_attempt_stride"]
        )
        assert row.sha256 == hashlib.sha256(
            generator.canonical_candidate_bytes(materialized)
        ).hexdigest()
        assert shard.sha256 == state["last_file_sha256"]
        assert provenance["schema"] == admission.ROOT_PROVENANCE_SCHEMA
        assert provenance["candidate_chain_sha256"] == state[
            "candidate_chain_sha256"
        ]
        assert provenance["shards"] == [
            {
                "index": 1,
                "file": "candidates_0001.jsonl",
                "sha256": shard.sha256,
                "semantic_sha256": shard.semantic_sha256,
                "size": shard.size,
                "rows": 1,
            }
        ]

    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="live.*lease"
    ):
        admission.materialize_validated_candidate_row(
            validated, row, lease=lease
        )


def test_copied_lease_root_and_row_capabilities_cannot_authenticate(
    generation_root,
):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        copied_lease = replace(lease)
        with pytest.raises(
            admission.StrictCGenerationAdmissionError, match="live.*lease"
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=copied_lease
            )

        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        row = validated.shards[0].rows[0]
        root_id = id(validated)
        shard_id = id(validated.shards[0])
        row_id = id(row)

        with pytest.raises(
            admission.StrictCGenerationAdmissionError, match="lease-bound"
        ):
            admission.validated_root_provenance(
                replace(validated), lease=lease
            )
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="belongs to another root transaction",
        ):
            admission.materialize_validated_candidate_row(
                validated, replace(row), lease=lease
            )

        assert admission._ACTIVE_LEASES[id(lease)].instance is lease
        assert admission._ACTIVE_ROOTS[root_id].instance is validated
        assert admission._ACTIVE_SHARDS[shard_id].instance is validated.shards[0]
        assert admission._ACTIVE_ROWS[row_id].instance is row

    assert id(lease) not in admission._ACTIVE_LEASES
    assert root_id not in admission._ACTIVE_ROOTS
    assert shard_id not in admission._ACTIVE_SHARDS
    assert row_id not in admission._ACTIVE_ROWS


def test_object_setattr_cannot_forge_registered_row_or_root_metadata(
    generation_root,
):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        row = validated.shards[0].rows[0]
        row_authority = admission._ACTIVE_ROWS[id(row)]
        root_authority = admission._ACTIVE_ROOTS[id(validated)]

        object.__setattr__(row, "canonical_json", "{}")
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="belongs to another root transaction",
        ):
            admission.materialize_validated_candidate_row(
                validated, row, lease=lease
            )
        assert row_authority.canonical_json != "{}"

        object.__setattr__(validated, "provenance_json", '{"forged":true}')
        with pytest.raises(
            admission.StrictCGenerationAdmissionError, match="lease-bound"
        ):
            admission.validated_root_provenance(validated, lease=lease)
        assert root_authority.provenance_json != '{"forged":true}'


def test_nested_shard_mutation_invalidates_access_and_materialization(
    generation_root,
):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        shard = validated.shards[0]
        row = shard.rows[0]
        object.__setattr__(shard, "rows", (row, row))

        for operation in (
            lambda: admission.validated_candidate_rows(
                validated, lease=lease
            ),
            lambda: admission.validated_root_provenance(
                validated, lease=lease
            ),
            lambda: admission.materialize_validated_candidate_row(
                validated, row, lease=lease
            ),
        ):
            with pytest.raises(
                admission.StrictCGenerationAdmissionError,
                match="shard metadata was mutated",
            ):
                operation()


def test_generation_root_can_be_validated_only_once_per_lease(
    generation_root, monkeypatch
):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        first = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )

        def must_not_snapshot(*args, **kwargs):
            pytest.fail("repeat validation must reject before snapshot allocation")

        monkeypatch.setattr(
            admission, "_snapshot_candidate_shard", must_not_snapshot
        )
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="only once per active lease",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )
        assert admission.validated_candidate_rows(first, lease=lease)


def test_concurrent_validation_claim_rejects_before_second_inventory(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    entered = Event()
    release = Event()
    count_lock = Lock()
    inventory_calls = 0
    real_inventory = admission._leased_inventory

    def blocking_inventory(*args, **kwargs):
        nonlocal inventory_calls
        with count_lock:
            inventory_calls += 1
            call_number = inventory_calls
        if call_number == 1:
            entered.set()
            assert release.wait(timeout=5)
        return real_inventory(*args, **kwargs)

    monkeypatch.setattr(admission, "_leased_inventory", blocking_inventory)
    with admission.generation_root_admission_lock(root) as lease:
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(
                admission.validate_generation_root_for_admission_snapshot,
                root,
                lease=lease,
            )
            assert entered.wait(timeout=5)
            second = pool.submit(
                admission.validate_generation_root_for_admission_snapshot,
                root,
                lease=lease,
            )
            try:
                with pytest.raises(
                    admission.StrictCGenerationAdmissionError,
                    match="only once per active lease",
                ):
                    second.result(timeout=5)
                assert inventory_calls == 1
            finally:
                release.set()
            validated = first.result(timeout=5)
        assert admission.validated_candidate_rows(validated, lease=lease)


def test_context_exit_before_registration_cannot_leave_zombie_authority(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    entered = Event()
    release = Event()
    real_register = admission._register_validated_root

    def delayed_register(validated):
        entered.set()
        assert release.wait(timeout=5)
        return real_register(validated)

    monkeypatch.setattr(admission, "_register_validated_root", delayed_register)
    manager = admission.generation_root_admission_lock(root)
    lease = manager.__enter__()
    lease_id = id(lease)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(
                admission.validate_generation_root_for_admission_snapshot,
                root,
                lease=lease,
            )
            assert entered.wait(timeout=5)
            manager.__exit__(None, None, None)
            release.set()
            with pytest.raises(
                admission.StrictCGenerationAdmissionError,
                match="live.*lease",
            ):
                future.result(timeout=5)
    finally:
        release.set()
        if lease_id in admission._ACTIVE_LEASES:
            manager.__exit__(None, None, None)

    assert lease_id not in admission._ACTIVE_LEASES
    assert lease_id not in admission._LEASE_ROOT_IDS
    assert not admission._ACTIVE_ROOTS
    assert not admission._ACTIVE_SHARDS
    assert not admission._ACTIVE_ROWS


def test_mutated_lease_cannot_rebind_to_locked_root(
    tmp_path, monkeypatch
):
    root_a = tmp_path / "root-a"
    root_b = tmp_path / "root-b"
    _write_root(root_a, monkeypatch)
    _write_root(root_b, monkeypatch)

    with admission.generation_root_admission_lock(root_a) as lease:
        original_directory = lease.directory
        try:
            with generator.generation_output_lock(str(root_b)):
                object.__setattr__(lease, "directory", root_b)
                with pytest.raises(
                    admission.StrictCGenerationAdmissionError,
                    match="live.*lease",
                ):
                    admission.validate_generation_root_for_admission_snapshot(
                        root_b, lease=lease
                    )
        finally:
            object.__setattr__(lease, "directory", original_directory)


def test_lease_exposes_no_rebindable_filesystem_descriptors(generation_root):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        for name in (
            "parent_descriptor",
            "directory_descriptor",
            "lock_descriptor",
        ):
            assert not hasattr(lease, name)
            with pytest.raises(AttributeError):
                object.__setattr__(lease, name, 123)


def test_admission_lease_retains_exclusive_producer_lock(generation_root):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root):
        contender = os.open(
            root / generator.GENERATION_PUBLICATION_LOCK_NAME,
            admission._file_flags(),
        )
        try:
            with pytest.raises(BlockingIOError):
                fcntl.flock(contender, fcntl.LOCK_EX | fcntl.LOCK_NB)
        finally:
            os.close(contender)


def test_admission_lease_preserves_caller_oserror(generation_root):
    root, _, _ = generation_root
    expected = FileNotFoundError("caller body failure")

    with pytest.raises(FileNotFoundError) as caught:
        with admission.generation_root_admission_lock(root):
            raise expected

    assert caught.value is expected
    assert not admission._ACTIVE_LEASES
    assert not admission._LEASE_ROOT_IDS
    with generator.generation_output_lock(str(root)):
        pass


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires POSIX fork")
def test_forked_context_exit_does_not_close_reused_child_descriptors(
    generation_root, request,
):
    if isolated_fork_inheritance_test(request.node.nodeid):
        return
    root, _, _ = generation_root
    manager = admission.generation_root_admission_lock(root)
    manager.__enter__()
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        recycled = [os.open("/dev/null", os.O_RDONLY) for _ in range(3)]
        try:
            manager.__exit__(None, None, None)
            alive = all(os.fstat(descriptor) for descriptor in recycled)
            os.write(write_fd, b"alive" if alive else b"closed")
        except BaseException as exc:
            os.write(write_fd, f"error:{type(exc).__name__}".encode("ascii"))
        finally:
            for descriptor in recycled:
                try:
                    os.close(descriptor)
                except OSError:
                    pass
            os.close(write_fd)
        os._exit(0)

    os.close(write_fd)
    try:
        result = os.read(read_fd, 128)
        _, status = os.waitpid(pid, 0)
    finally:
        os.close(read_fd)
        manager.__exit__(None, None, None)
    assert os.waitstatus_to_exitcode(status) == 0
    assert result == b"alive"


def test_missing_lock_is_rejected_without_creating_it(generation_root):
    root, _, _ = generation_root
    lock = root / generator.GENERATION_PUBLICATION_LOCK_NAME
    lock.unlink()
    before = sorted(path.name for path in root.iterdir())

    with pytest.raises(
        admission.StrictCGenerationAdmissionError, match="no existing producer lock"
    ):
        with admission.generation_root_admission_lock(root):
            pass

    assert not lock.exists()
    assert sorted(path.name for path in root.iterdir()) == before


def test_live_generator_lock_is_rejected_nonblocking(generation_root):
    root, _, _ = generation_root

    with generator.generation_output_lock(str(root)):
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="another strict-C generator owns",
        ):
            with admission.generation_root_admission_lock(root):
                pass


@pytest.mark.parametrize("entry_kind", ["symlink", "fifo", "hardlink"])
def test_symlink_special_and_shared_entries_fail_closed(
    generation_root, entry_kind
):
    root, _, _ = generation_root
    entry = root / "unexpected"
    if entry_kind == "symlink":
        entry.symlink_to(root / generator.GENERATION_MANIFEST_NAME)
    elif entry_kind == "fifo":
        os.mkfifo(entry)
    else:
        os.link(root / "candidates_0001.jsonl", entry)

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="symlink or special|not privately linked",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_resigned_manifest_cannot_substitute_family_source(generation_root):
    root, _, _ = generation_root
    path = root / generator.GENERATION_MANIFEST_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["generation_contract"]["family_name"] = "substituted_family"
    path.write_text(
        json.dumps(_resign_manifest(payload), sort_keys=True), encoding="utf-8"
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="current family registry",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_transient_family_registry_swap_cannot_authorize_foreign_row(
    generation_root, monkeypatch
):
    root, request, _ = generation_root
    original_registry = generator.FAMILIES
    monkeypatch.setattr(generator, "FAMILIES", [_family_b])
    foreign = generator.build_candidate(
        request["effective_attempt_stride"], family_index=0, complexity=0
    )
    monkeypatch.setattr(generator, "FAMILIES", original_registry)

    shard = root / "candidates_0001.jsonl"
    shard.write_text(json.dumps(foreign) + "\n", encoding="utf-8")
    skeletons = {generator.code_skeleton(foreign["code"])}
    semantic_sha = generator._candidate_shard_semantic_sha256([foreign])
    chain = generator._extend_candidate_chain(
        generator._EMPTY_CANDIDATE_CHAIN_SHA256, semantic_sha
    )
    generator.write_generation_state(
        str(root), request, None, skeletons, 1, chain
    )

    real_provenance = generator._validate_candidate_provenance_row
    real_replay = generator._replay_target_prefix_shard

    def swap_during_provenance(*args, **kwargs):
        generator.FAMILIES = [_family_b]
        try:
            return real_provenance(*args, **kwargs)
        finally:
            generator.FAMILIES = original_registry

    def swap_during_replay(*args, **kwargs):
        generator.FAMILIES = [_family_b]
        try:
            return real_replay(*args, **kwargs)
        finally:
            generator.FAMILIES = original_registry

    monkeypatch.setattr(
        generator,
        "_validate_candidate_provenance_row",
        swap_during_provenance,
    )
    monkeypatch.setattr(
        generator, "_replay_target_prefix_shard", swap_during_replay
    )
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="deterministic provenance failed",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )
    assert generator.FAMILIES is original_registry


def test_removed_testpoints_cannot_authorize_foreign_row(
    tmp_path, monkeypatch
):
    root = tmp_path / "fallback-root"
    request, _ = _write_root(
        root, monkeypatch, family=_family_with_tests
    )
    original_registry = generator.FAMILIES
    persisted = json.loads(
        (root / "candidates_0001.jsonl").read_text(encoding="utf-8")
    )
    assert "tests" in persisted

    foreign = generator.build_candidate(
        request["effective_attempt_stride"], family_index=0, complexity=0
    )
    foreign.pop("tests")
    assert "tests" not in foreign
    shard = root / "candidates_0001.jsonl"
    shard.write_text(json.dumps(foreign) + "\n", encoding="utf-8")
    skeletons = {generator.code_skeleton(foreign["code"])}
    semantic_sha = generator._candidate_shard_semantic_sha256([foreign])
    chain = generator._extend_candidate_chain(
        generator._EMPTY_CANDIDATE_CHAIN_SHA256, semantic_sha
    )
    generator.write_generation_state(
        str(root), request, None, skeletons, 1, chain
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="deterministic provenance failed",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )
    assert generator.FAMILIES is original_registry


@pytest.mark.parametrize(
    ("field", "value", "pattern"),
    [
        ("complexity_window", sys.maxsize + 1, "complexity window"),
        ("starting_complexity", 4, "complexity level"),
        ("max_complexity", 4, "complexity level"),
        ("complexity_threshold", 1e308, "malformed|complexity threshold"),
        ("max_topic_fraction", 1e308, "malformed|topic fraction"),
    ],
)
def test_manifest_resource_scalars_and_fractions_are_bounded(
    generation_root, field, value, pattern
):
    root, _, _ = generation_root
    path = root / generator.GENERATION_MANIFEST_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["generation_contract"][field] = value
    path.write_text(
        json.dumps(_resign_manifest(payload), sort_keys=True), encoding="utf-8"
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError, match=pattern
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_resigned_state_cannot_substitute_candidate_chain(generation_root):
    root, _, _ = generation_root
    path = root / generator.GENERATION_STATE_NAME
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["candidate_chain_sha256"] = "0" * 64
    path.write_text(
        json.dumps(_resign_state(payload), sort_keys=True), encoding="utf-8"
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="candidate chain or structural state",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_auto_scheduler_state_is_replayed_exactly(tmp_path, monkeypatch):
    root = tmp_path / "auto-root"
    _, state = _write_root(root, monkeypatch, auto_complexity=True)

    with admission.generation_root_admission_lock(root) as lease:
        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        assert json.loads(validated.state_json)["window"] == state["window"]

    state_path = root / generator.GENERATION_STATE_NAME
    payload = json.loads(state_path.read_text(encoding="utf-8"))
    payload["window"] = [0]
    state_path.write_text(
        json.dumps(_resign_state(payload), sort_keys=True), encoding="utf-8"
    )
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="scheduler differs from deterministic snapshot replay",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_candidate_row_must_replay_deterministic_provenance(generation_root):
    root, _, _ = generation_root
    shard = root / "candidates_0001.jsonl"
    row = json.loads(shard.read_text(encoding="utf-8"))
    row["generation_provenance"]["local_index"] += 1
    shard.write_text(json.dumps(row) + "\n", encoding="utf-8")

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="deterministic provenance failed",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


@pytest.mark.parametrize("mutation", ["journal", "temp", "gap", "short"])
def test_incomplete_or_transactional_root_is_rejected(generation_root, mutation):
    root, _, _ = generation_root
    shard = root / "candidates_0001.jsonl"
    if mutation == "journal":
        (root / generator.GENERATION_PUBLICATION_JOURNAL_NAME).write_text(
            "{}", encoding="utf-8"
        )
        pattern = "publication journal"
    elif mutation == "temp":
        (root / "candidates_0002.jsonl.tmp").write_text(
            "partial", encoding="utf-8"
        )
        pattern = "temporary publication debris"
    elif mutation == "gap":
        shard.rename(root / "candidates_0002.jsonl")
        pattern = "contiguous from 1"
    else:
        shard.write_bytes(b"")
        pattern = "not full"

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(admission.StrictCGenerationAdmissionError, match=pattern):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_huge_shard_index_is_a_controlled_rejection(generation_root):
    root, _, _ = generation_root
    (root / "candidates_0001.jsonl").rename(
        root / ("candidates_" + "9" * 200 + ".jsonl")
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="shard index exceeds the admission limit",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_phase_capacity_boundaries_preserve_known_legitimate_root_shape():
    assert admission.MAX_SHARDS == 10_000
    assert admission.MAX_ROOT_CANDIDATE_ROWS == 100_000
    assert admission.MAX_ROOT_CANDIDATE_BYTES == 512 * 1024 * 1024
    assert admission.MAX_ROOT_EFFECTIVE_ATTEMPTS == 5_000_000
    assert admission.MAX_CANDIDATES_PER_SHARD >= 7_000
    assert admission.MAX_EFFECTIVE_ATTEMPTS_PER_SHARD >= 700_000
    assert admission.MAX_ROOT_CANDIDATE_BYTES >= 48 * 1024 * 1024
    assert admission._candidate_index("candidates_10000.jsonl") == 10_000
    with pytest.raises(
        admission.StrictCGenerationAdmissionError,
        match="shard index exceeds the admission limit",
    ):
        admission._candidate_index("candidates_10001.jsonl")


def test_directory_entry_limit_applies_during_incremental_scan(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    monkeypatch.setattr(admission, "MAX_DIRECTORY_ENTRIES", 2)

    def unbounded_listdir_must_not_run(*args, **kwargs):
        pytest.fail("inventory must not materialize an unbounded os.listdir")

    monkeypatch.setattr(admission.os, "listdir", unbounded_listdir_must_not_run)
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="directory-entry limit",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


@pytest.mark.parametrize("limited_total", ["rows", "bytes", "attempts"])
def test_root_totals_reject_before_candidate_snapshot(
    generation_root, monkeypatch, limited_total
):
    root, _, _ = generation_root
    if limited_total == "rows":
        monkeypatch.setattr(admission, "MAX_ROOT_CANDIDATE_ROWS", 0)
        pattern = "candidate-row total"
    elif limited_total == "bytes":
        shard_size = (root / "candidates_0001.jsonl").stat().st_size
        monkeypatch.setattr(
            admission, "MAX_ROOT_CANDIDATE_BYTES", shard_size - 1
        )
        pattern = "candidate-byte total"
    else:
        manifest = json.loads(
            (root / generator.GENERATION_MANIFEST_NAME).read_text(
                encoding="utf-8"
            )
        )
        stride = manifest["generation_contract"]["effective_attempt_stride"]
        monkeypatch.setattr(admission, "MAX_ROOT_EFFECTIVE_ATTEMPTS", stride - 1)
        pattern = "effective-attempt total"

    def must_not_snapshot(*args, **kwargs):
        pytest.fail("root-wide limits must run before candidate snapshotting")

    monkeypatch.setattr(admission, "_snapshot_candidate_shard", must_not_snapshot)
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(admission.StrictCGenerationAdmissionError, match=pattern):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


@pytest.mark.parametrize("entry", ["manifest", "state", "shard"])
def test_post_read_in_place_mutation_is_caught_by_full_inventory(
    generation_root, monkeypatch, entry
):
    root, _, _ = generation_root
    if entry == "shard":
        real_snapshot = admission._snapshot_candidate_shard

        def snapshot_then_mutate(*args, **kwargs):
            snapshot = real_snapshot(*args, **kwargs)
            with (root / "candidates_0001.jsonl").open("ab") as handle:
                handle.write(b" ")
            return snapshot

        monkeypatch.setattr(
            admission, "_snapshot_candidate_shard", snapshot_then_mutate
        )
    else:
        target_name = (
            generator.GENERATION_MANIFEST_NAME
            if entry == "manifest"
            else generator.GENERATION_STATE_NAME
        )
        real_read = admission._leased_read_bytes
        mutated = False

        def read_then_mutate(*args, **kwargs):
            nonlocal mutated
            raw = real_read(*args, **kwargs)
            if kwargs.get("name", args[2] if len(args) > 2 else None) == target_name:
                if not mutated:
                    with (root / target_name).open("ab") as handle:
                        handle.write(b" ")
                    mutated = True
            return raw

        monkeypatch.setattr(admission, "_leased_read_bytes", read_then_mutate)

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="root inventory changed",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_post_read_replacement_is_caught_by_full_inventory(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    target_name = generator.GENERATION_MANIFEST_NAME
    real_read = admission._leased_read_bytes
    replaced = False

    def read_then_replace(*args, **kwargs):
        nonlocal replaced
        raw = real_read(*args, **kwargs)
        if kwargs.get("name", args[2] if len(args) > 2 else None) == target_name:
            if not replaced:
                replacement = root / ".replacement"
                replacement.write_bytes(raw)
                os.replace(replacement, root / target_name)
                replaced = True
        return raw

    monkeypatch.setattr(admission, "_leased_read_bytes", read_then_replace)
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="root inventory changed",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_pre_read_expanded_shard_swap_is_rejected_and_restored(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    shard = root / "candidates_0001.jsonl"
    saved = root.parent / "saved-candidates-0001.jsonl"
    replacement = root.parent / "expanded-candidates-0001.jsonl"
    replacement.write_bytes(shard.read_bytes() + b" " * (64 * 1024))

    real_snapshot = admission._snapshot_candidate_shard
    real_fdopen = admission.os.fdopen
    swap_active = False

    def reject_reads_after_swap(*args, **kwargs):
        if swap_active:
            pytest.fail("rebound shard bytes must not be consumed")
        return real_fdopen(*args, **kwargs)

    def swap_expand_restore(*args, **kwargs):
        nonlocal swap_active
        os.replace(shard, saved)
        os.replace(replacement, shard)
        swap_active = True
        try:
            return real_snapshot(*args, **kwargs)
        finally:
            swap_active = False
            os.replace(shard, replacement)
            os.replace(saved, shard)

    monkeypatch.setattr(admission.os, "fdopen", reject_reads_after_swap)
    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", swap_expand_restore
    )
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="candidate shard changed before being snapshotted",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )

    assert shard.exists()
    assert replacement.exists()


def test_deep_candidate_json_wraps_recursion_error(generation_root):
    root, _, _ = generation_root
    shard = root / "candidates_0001.jsonl"
    original = shard.read_text(encoding="utf-8").strip()
    deeply_nested = "[" * 2_000 + "0" + "]" * 2_000
    shard.write_text(
        '{"deep":' + deeply_nested + "," + original[1:] + "\n",
        encoding="utf-8",
    )

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(admission.StrictCGenerationAdmissionError):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_json_decoder_recursion_error_is_wrapped(monkeypatch):
    def recursive_failure(*args, **kwargs):
        raise RecursionError("synthetic decoder recursion limit")

    monkeypatch.setattr(admission.json, "loads", recursive_failure)
    with pytest.raises(admission.StrictCGenerationAdmissionError) as caught:
        admission._strict_json(b"{}", description="deep fixture")
    assert isinstance(caught.value.__cause__, RecursionError)


def test_public_validator_wraps_overflow_error(monkeypatch):
    def overflow(*args, **kwargs):
        raise OverflowError("synthetic scalar overflow")

    monkeypatch.setattr(
        admission,
        "_validate_generation_root_for_admission_snapshot",
        overflow,
    )
    with pytest.raises(admission.StrictCGenerationAdmissionError) as caught:
        admission.validate_generation_root_for_admission_snapshot(
            Path("unused"), lease=object()
        )
    assert isinstance(caught.value.__cause__, OverflowError)


@pytest.mark.parametrize(
    "marker_name",
    [
        "candidates_0001.jsonl" + generator.TARGET_STOP_MARKER_SUFFIX,
        "candidates_0001.jsonl" + generator.STRUCTURAL_SATURATION_MARKER_SUFFIX,
        generator.LEGACY_AUTO_COMPLEXITY_STATE_NAME,
    ],
)
def test_terminal_and_legacy_markers_remain_default_off(
    generation_root, marker_name
):
    root, _, _ = generation_root
    (root / marker_name).write_text("{}", encoding="utf-8")

    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="unsupported entry",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_materialization_uses_snapshot_not_reopened_source(generation_root):
    root, _, _ = generation_root

    with admission.generation_root_admission_lock(root) as lease:
        validated = admission.validate_generation_root_for_admission_snapshot(
            root, lease=lease
        )
        row = validated.shards[0].rows[0]
        expected = admission.materialize_validated_candidate_row(
            validated, row, lease=lease
        )
        (root / "candidates_0001.jsonl").write_text("{}\n", encoding="utf-8")

        assert admission.materialize_validated_candidate_row(
            validated, row, lease=lease
        ) == expected


def test_late_root_entry_is_caught_by_final_topology_check(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    real_snapshot = admission._snapshot_candidate_shard

    def snapshot_then_add(*args, **kwargs):
        snapshot = real_snapshot(*args, **kwargs)
        (root / "late-entry").write_text("late", encoding="utf-8")
        return snapshot

    monkeypatch.setattr(
        admission, "_snapshot_candidate_shard", snapshot_then_add
    )
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="inventory changed during immutable snapshot validation",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )


def test_transient_topology_change_is_caught_by_directory_inventory(
    generation_root, monkeypatch
):
    root, _, _ = generation_root
    real_snapshot = admission._snapshot_candidate_shard

    def snapshot_then_churn(*args, **kwargs):
        snapshot = real_snapshot(*args, **kwargs)
        transient = root / "transient-entry"
        transient.write_text("transient", encoding="utf-8")
        transient.unlink()
        return snapshot

    monkeypatch.setattr(admission, "_snapshot_candidate_shard", snapshot_then_churn)
    with admission.generation_root_admission_lock(root) as lease:
        with pytest.raises(
            admission.StrictCGenerationAdmissionError,
            match="inventory changed during immutable snapshot validation",
        ):
            admission.validate_generation_root_for_admission_snapshot(
                root, lease=lease
            )
