from __future__ import annotations

import base64
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import scripts.audits.forward_edge_startup_relocation_probe as PROBE


IMAGE = "sha256:" + "1" * 64
DOCKER_PREFIX = ("/usr/bin/docker", "--host", "unix:///run/docker.sock")
AUTHORITY = {
    "endpoint": DOCKER_PREFIX[2],
    "daemon_id": "a" * 64,
}
OWNER = "2" * 32


def test_replay_profiles_are_exact_distinct_and_fail_closed() -> None:
    historical = PROBE._replay_profile("historical")
    eager = PROBE._replay_profile("eager")
    confined = PROBE._replay_profile("confined-eager")

    assert historical.name == "historical"
    assert historical.d8i0_sha256 == PROBE.EXPECTED_D8I0_SHA256
    assert historical.d8i1_sha256 == PROBE.EXPECTED_D8I1_SHA256
    assert historical.d8i2_sha256 == PROBE.EXPECTED_D8I2_SHA256
    assert historical.libgcc_policy_sha256 == PROBE.LIBGCC_POLICY_SHA256
    assert eager.name == "eager"
    assert eager.d8i0_sha256 == PROBE.EXPECTED_EAGER_D8I0_SHA256
    assert eager.d8i1_sha256 == PROBE.EXPECTED_EAGER_D8I1_SHA256
    assert eager.d8i2_sha256 == PROBE.EXPECTED_EAGER_D8I2_SHA256
    assert eager.d8i3a_sha256 == PROBE.EXPECTED_EAGER_D8I3A_SHA256
    assert eager.libgcc_policy_sha256 == PROBE.EAGER_LIBGCC_POLICY_SHA256
    assert eager.live_object_policy_sha256 == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )
    assert eager.loader_environment_sha256 == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
    )
    assert eager.loader_policy_sha256 == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
    )
    assert eager.object_closure_sha256 == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    )
    assert confined.name == "confined-eager"
    assert confined.d8i0_sha256 == PROBE.EXPECTED_CONFINED_EAGER_D8I0_SHA256
    assert confined.d8i1_sha256 == PROBE.EXPECTED_CONFINED_EAGER_D8I1_SHA256
    assert confined.d8i2_sha256 == PROBE.EXPECTED_CONFINED_EAGER_D8I2_SHA256
    assert confined.d8i2_table_sha256 == (
        PROBE.EXPECTED_CONFINED_EAGER_D8I2_TABLE_SHA256
    )
    assert confined.d8i3a_sha256 == PROBE.EXPECTED_CONFINED_EAGER_D8I3A_SHA256
    assert confined.libgcc_policy_sha256 == (
        PROBE.CONFINED_EAGER_LIBGCC_POLICY_SHA256
    )
    assert confined.live_object_policy_sha256 == (
        PROBE.PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )
    assert confined.object_closure_sha256 == (
        PROBE.PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    )
    assert confined.loader_environment_sha256 == eager.loader_environment_sha256
    assert confined.loader_policy_sha256 == eager.loader_policy_sha256
    assert len({historical, eager, confined}) == 3
    assert PROBE._schema_for_profile(historical) == PROBE.SCHEMA
    assert PROBE._schema_for_profile(eager) == PROBE.EAGER_SCHEMA
    assert PROBE._schema_for_profile(confined) == PROBE.CONFINED_EAGER_SCHEMA
    with pytest.raises(ValueError, match="profile"):
        PROBE._replay_profile("auto")
    with pytest.raises(ValueError, match="profile"):
        PROBE._replay_profile(True)  # type: ignore[arg-type]

    class StringSubclass(str):
        pass

    with pytest.raises(ValueError, match="profile"):
        PROBE._replay_profile(StringSubclass("eager"))

    class StatefulProfile:
        def __init__(self) -> None:
            self.calls = 0

        def __eq__(self, _other: object) -> bool:
            self.calls += 1
            return self.calls == 2

    with pytest.raises(ValueError, match="profile"):
        PROBE._replay_profile(StatefulProfile())  # type: ignore[arg-type]


def test_parser_exposes_three_explicit_profiles_without_implicit_eager_route(
) -> None:
    parser = PROBE._parser()
    assert parser.parse_args(["--profile", "historical"]).profile == "historical"
    assert parser.parse_args(["--profile", "eager"]).profile == "eager"
    assert (
        parser.parse_args(["--profile", "confined-eager"]).profile
        == "confined-eager"
    )
    with pytest.raises(SystemExit):
        parser.parse_args(["--profile", "other-eager"])


@pytest.mark.parametrize(
    ("profile", "expected_confined"),
    (("historical", False), ("eager", False), ("confined-eager", True)),
)
def test_replay_compile_selects_confined_source_only_for_exact_profile(
    monkeypatch: pytest.MonkeyPatch,
    profile: str,
    expected_confined: bool,
) -> None:
    active = PROBE._replay_profile(profile)
    captured: list[bool] = []
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: AUTHORITY,
    )
    monkeypatch.setattr(
        PROBE.f6_probe, "_canonical_docker_prefix", lambda _authority: DOCKER_PREFIX
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_container_image",
        lambda *_args, **_kwargs: (
            PROBE.make_phase1d4_safe_fixture_live_object_policy().image_sha256
        ),
    )

    def compile_fixture(
        directory: Path, **kwargs: object
    ) -> tuple[Path, Path, str, str]:
        captured.append(kwargs["confined"] is True)
        app = directory / "app"
        launcher = directory / "launcher"
        app.write_bytes(b"deliberately-not-the-pinned-root")
        launcher.write_bytes(b"launcher")
        return app, launcher, "13.3.0", "x86_64-linux-gnu"

    monkeypatch.setattr(PROBE.f6_probe, "_compile_fixture", compile_fixture)
    with pytest.raises(RuntimeError, match="compiled safe fixture differs"):
        PROBE.run_probe(profile=active.name, timeout=10.0)
    assert captured == [expected_confined]


def _object(index: int, raw: bytes) -> SimpleNamespace:
    return SimpleNamespace(
        canonical_path=("/sbx/app" if index == 0 else f"/image/object-{index}"),
        role=("root" if index == 0 else "dependency"),
        sha256=hashlib.sha256(raw).hexdigest(),
        size=len(raw),
    )


def _row(item: Any, raw: bytes) -> dict[str, Any]:
    return {
        "data": base64.b64encode(raw).decode("ascii"),
        "path": item.canonical_path,
        "sha256": item.sha256,
        "size": item.size,
    }


def test_system_reader_uses_exact_image_paths_and_proves_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = ("/image/ld.so", "/image/libc.so")
    commands: list[list[str]] = []
    cleanup: list[tuple[str, str]] = []

    def run(command: list[str], **kwargs: object) -> SimpleNamespace:
        commands.append(command)
        assert kwargs["output_cap"] == PROBE._SYSTEM_OUTPUT_CAP
        rows = [
            {
                "data": base64.b64encode(path.encode()).decode(),
                "path": path,
                "sha256": hashlib.sha256(path.encode()).hexdigest(),
                "size": len(path),
            }
            for path in paths
        ]
        return SimpleNamespace(
            returncode=0,
            stdout="".join(json.dumps(row) + "\n" for row in rows),
            stderr="",
        )

    monkeypatch.setattr(PROBE.duplex_probe, "_run_process_capped", run)
    monkeypatch.setattr(
        PROBE,
        "_cleanup_container",
        lambda name, **kwargs: (
            cleanup.append((name, kwargs["owner_token"])) or True,
            None,
        ),
    )
    monkeypatch.setattr(PROBE.secrets, "token_hex", lambda _n: "b" * 12)

    rows = PROBE._run_system_object_reader(
        paths,
        image_id=IMAGE,
        docker_prefix=DOCKER_PREFIX,
        owner_token=OWNER,
        work_deadline=PROBE.time.monotonic() + 2.0,
        cleanup_deadline=PROBE.time.monotonic() + 4.0,
    )

    assert tuple(row["path"] for row in rows) == paths
    assert len(commands) == 1
    command = commands[0]
    assert command[:4] == [*DOCKER_PREFIX, "run"]
    assert command.count(IMAGE) == 1
    assert command[-len(paths):] == list(paths)
    assert "--entrypoint" in command
    assert command[command.index("--entrypoint") + 1] == "/bin/sh"
    assert not any(value == "/tmp" or value.startswith("/tmp/") for value in command)
    assert cleanup == [("cmodels_startup_relocation_objects_" + "b" * 12, OWNER)]


def test_system_reader_failure_still_proves_cleanup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_run_process_capped",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("late")),
    )
    cleanup: list[str] = []
    monkeypatch.setattr(
        PROBE,
        "_cleanup_container",
        lambda name, **_kwargs: (cleanup.append(name) or True, None),
    )
    monkeypatch.setattr(PROBE.secrets, "token_hex", lambda _n: "c" * 12)

    with pytest.raises(TimeoutError, match="late"):
        PROBE._run_system_object_reader(
            ("/image/libc.so",),
            image_id=IMAGE,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER,
            work_deadline=PROBE.time.monotonic() + 2.0,
            cleanup_deadline=PROBE.time.monotonic() + 4.0,
        )
    assert cleanup == ["cmodels_startup_relocation_objects_" + "c" * 12]


@pytest.mark.parametrize("path", ("/tmp", "/tmp/libc.so", "relative/libc.so"))
def test_system_reader_rejects_nonimmutable_paths(path: str) -> None:
    with pytest.raises(ValueError, match="non-/tmp"):
        PROBE._run_system_object_reader(
            (path,),
            image_id=IMAGE,
            docker_prefix=DOCKER_PREFIX,
            owner_token=OWNER,
            work_deadline=PROBE.time.monotonic() + 2.0,
            cleanup_deadline=PROBE.time.monotonic() + 4.0,
        )


def test_system_object_validation_binds_path_size_and_sha() -> None:
    raw = b"held-object"
    item = _object(1, raw)
    assert PROBE._decode_and_validate_system_objects(
        (_row(item, raw),), (item,)
    ) == (raw,)

    stale = {**_row(item, raw), "size": len(raw) + 1}
    with pytest.raises(RuntimeError, match="pinned closure"):
        PROBE._decode_and_validate_system_objects((stale,), (item,))


def test_nested_decode_mutation_retains_required_preamble(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    @dataclass(frozen=True)
    class Instruction:
        mnemonic: str
        terminator: str = "none"

    @dataclass(frozen=True)
    class Span:
        instructions: tuple[Instruction, ...]

    @dataclass(frozen=True)
    class Manifest:
        decoded_spans: tuple[Span, ...]

        def digest(self) -> str:
            return hashlib.sha256(repr(self).encode("ascii")).hexdigest()

    preamble = object()
    decoded = SimpleNamespace(
        manifest=Manifest((Span((Instruction("mov"),)),)),
        manifest_sha256="1" * 64,
        request=object(),
        request_sha256="2" * 64,
        preamble=preamble,
        _provenance=object(),
    )

    class FakeDecodeResult:
        preamble: object

        def canonical_bytes(self) -> bytes:
            assert self.preamble is preamble
            return b"forged"

    def reject(
        _d8i1: object,
        forged: FakeDecodeResult,
        _policy: object,
    ) -> None:
        assert forged.preamble is preamble
        raise PROBE.LibgccJumpTableError("rejected")

    monkeypatch.setattr(PROBE, "ImmutableObjectDecodeResult", FakeDecodeResult)
    monkeypatch.setattr(
        PROBE, "bind_phase1d5_libgcc_constructor_decode", reject
    )

    assert PROBE._nested_decode_mutation_rejected(
        object(), decoded, object()
    ) is True


def test_manifest_validation_pins_counts_flags_and_digests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    d8i0 = object.__new__(PROBE.StartupRootManifest)
    object.__setattr__(d8i0, "objects", tuple(object() for _ in range(5)))
    object.__setattr__(d8i0, "roots", tuple(object() for _ in range(13)))
    object.__setattr__(d8i0, "relocations_applied", False)
    object.__setattr__(d8i0, "startup_roots_complete", False)
    object.__setattr__(d8i0, "runtime_history_bound", False)
    object.__setattr__(d8i0, "verifier_authority", False)
    object.__setattr__(d8i0, "rollout_authority", False)
    object.__setattr__(d8i0, "non_authoritative", True)
    object.__setattr__(d8i0, "object_closure_sha256", "9" * 64)
    monkeypatch.setattr(
        PROBE.StartupRootManifest,
        "digest",
        lambda _self: PROBE.EXPECTED_D8I0_SHA256,
    )
    roots = tuple(
        SimpleNamespace(source_object_index=index, target_object_index=index)
        for index, count in enumerate(PROBE.EXPECTED_D8I1_ROOTS_PER_OBJECT)
        for _ in range(count)
    )
    canonical = b"d8i1-canonical"
    d8i1_sha = hashlib.sha256(canonical).hexdigest()

    class FakeD8I1:
        pass

    monkeypatch.setattr(PROBE, "StartupRelocationManifest", FakeD8I1)
    d8i1 = FakeD8I1()
    values = dict(
        roots=roots,
        canonical_bytes=lambda: canonical,
        digest=lambda: d8i1_sha,
        startup_root_manifest_sha256=PROBE.EXPECTED_D8I0_SHA256,
        object_closure_sha256="9" * 64,
        lookup_scope=PROBE.EXPECTED_LOOKUP_SCOPE,
        held_relocations_bound=True,
        startup_source_relocations_complete=True,
        startup_roots_complete=True,
        symbol_versions_bound=True,
        global_relocations_complete=False,
        ifunc_results_bound=False,
        got_runtime_state_bound=False,
        runtime_history_bound=False,
        live_collector_provenance_bound=False,
        complete_decoder_graph=False,
        verifier_authority=False,
        rollout_authority=False,
        non_authoritative=True,
    )
    for name, value in values.items():
        setattr(d8i1, name, value)

    evidence = PROBE._validated_manifest_evidence(
        d8i0, d8i1, expected_d8i1_sha256=d8i1_sha
    )
    assert evidence["d8i1_root_count"] == 14
    assert evidence["d8i1_roots_per_object"] == [6, 1, 2, 2, 3]
    with pytest.raises(RuntimeError, match="digest pin"):
        PROBE._validated_manifest_evidence(
            d8i0, d8i1, expected_d8i1_sha256="0" * 64
        )

    d8i1.verifier_authority = True
    with pytest.raises(RuntimeError, match="authority flags"):
        PROBE._validated_manifest_evidence(
            d8i0, d8i1, expected_d8i1_sha256=d8i1_sha
        )


def test_run_probe_is_non_authoritative_and_binds_all_five_objects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payloads = (b"root", b"ld", b"libm", b"libc", b"libgcc")
    objects = tuple(_object(index, raw) for index, raw in enumerate(payloads))
    manifest = SimpleNamespace(objects=objects)
    loader_policy = SimpleNamespace(
        environment_sha256=(
            PROBE.PHASE1D4_SAFE_FIXTURE_ENVIRONMENT_SHA256
        ),
        digest=lambda: PROBE.PHASE1D4_SAFE_FIXTURE_LOADER_POLICY_SHA256,
    )
    policy = SimpleNamespace(
        manifest=manifest,
        image_sha256=IMAGE,
        expected_closure_sha256=PROBE.PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256,
        loader_policy=loader_policy,
        canonical_bytes=lambda: b"policy",
        digest=lambda: PROBE.PHASE1D4_SAFE_FIXTURE_POLICY_SHA256,
    )
    manifest.digest = lambda: PROBE.PHASE1D4_SAFE_FIXTURE_CLOSURE_SHA256
    monkeypatch.setattr(
        PROBE, "make_phase1d4_safe_fixture_live_object_policy", lambda: policy
    )
    monkeypatch.setattr(PROBE.platform, "system", lambda: "Linux")
    monkeypatch.setattr(PROBE.platform, "machine", lambda: "x86_64")
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_local_docker_authority",
        lambda _deadline: AUTHORITY,
    )
    monkeypatch.setattr(
        PROBE.f6_probe, "_canonical_docker_prefix", lambda _authority: DOCKER_PREFIX
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_resolve_container_image",
        lambda *_args, **_kwargs: IMAGE,
    )

    def compile_fixture(directory: Path, **_kwargs: object) -> tuple[Path, Path, str, str]:
        app = directory / "app"
        launcher = directory / "launcher"
        app.write_bytes(payloads[0])
        launcher.write_bytes(b"launcher")
        return app, launcher, "13.3.0", "x86_64-linux-gnu"

    monkeypatch.setattr(PROBE.f6_probe, "_compile_fixture", compile_fixture)
    monkeypatch.setattr(
        PROBE,
        "_run_system_object_reader",
        lambda *_args, **_kwargs: tuple(
            _row(item, raw) for item, raw in zip(objects[1:], payloads[1:])
        ),
    )
    fake_d8i0 = object()
    fake_d8i1 = object()
    fake_d8i2 = object()
    monkeypatch.setattr(PROBE, "extract_startup_roots", lambda *_args: fake_d8i0)
    monkeypatch.setattr(PROBE, "_build_d8i1_manifest", lambda value: fake_d8i1)
    monkeypatch.setattr(
        PROBE,
        "_build_d8i2_binding",
        lambda value, **_kwargs: (
            (fake_d8i2, True)
            if value is fake_d8i1
            else pytest.fail("D8I2 did not consume D8I1")
        ),
    )
    manifest_validation_calls: list[dict[str, Any]] = []

    def validate_manifests(
        first: object, second: object, **kwargs: Any
    ) -> dict[str, Any]:
        if first is not fake_d8i0 or second is not fake_d8i1:
            pytest.fail("manifest wiring changed")
        manifest_validation_calls.append(kwargs)
        return {
            "d8i0_manifest_sha256": "4" * 64,
            "d8i0_root_count": 13,
            "d8i1_manifest_sha256": "5" * 64,
            "d8i1_root_count": 14,
            "d8i1_roots_per_object": [6, 1, 2, 2, 3],
            "expected_d8i1_manifest_sha256": PROBE.EXPECTED_D8I1_SHA256,
            "global_relocations_complete": False,
            "got_runtime_state_bound": False,
            "held_relocations_bound": True,
            "ifunc_results_bound": False,
            "lookup_scope": list(PROBE.EXPECTED_LOOKUP_SCOPE),
            "runtime_history_bound": False,
            "startup_roots_complete": True,
            "startup_source_relocations_complete": True,
            "symbol_versions_bound": True,
        }

    monkeypatch.setattr(
        PROBE,
        "_validated_manifest_evidence",
        validate_manifests,
    )
    jump_validation_calls: list[tuple[object, object]] = []

    def validate_jump_tables(first: object, second: object) -> dict[str, Any]:
        jump_validation_calls.append((first, second))
        return {
            "d8i2_binding_sha256": "6" * 64,
            "expected_d8i2_binding_sha256": PROBE.EXPECTED_D8I2_SHA256,
            "exact_site_rules_bound": True,
            "held_jump_tables_bound": True,
            "immutable_tool_provenance_bound": True,
            "independent_site_authority_bound": True,
            "libgcc_constructor_decode_manifest_sha256": "7" * 64,
            "libgcc_constructor_decode_request_sha256": "8" * 64,
            "libgcc_constructor_decode_result_sha256": "9" * 64,
            "libgcc_decoded_instruction_count": 926,
            "libgcc_indirect_site_count": 3,
            "libgcc_per_site_arc_counts": [21, 8, 6],
            "libgcc_policy_sha256": PROBE.LIBGCC_POLICY_SHA256,
            "libgcc_selected_span_count": 34,
            "libgcc_target_entry_count": 33,
            "loader_rsp_history_bound": False,
            "selected_constructor_decode_complete": True,
            "table_relocations_absent": True,
            "target_instruction_entries_bound": True,
            "whole_object_complete": False,
        }

    monkeypatch.setattr(
        PROBE,
        "_validated_jump_table_evidence",
        validate_jump_tables,
    )
    monkeypatch.setattr(
        PROBE.duplex_probe,
        "_assert_local_docker_authority_current",
        lambda *_args, **_kwargs: None,
    )

    result = PROBE.run_probe(container_image="pinned", timeout=10.0)

    assert result["schema"] == PROBE.SCHEMA
    assert result["container_image"] == IMAGE
    assert result["compiler"] == "gcc 13.3.0"
    assert result["compiler_target"] == "x86_64-linux-gnu"
    assert result["object_count"] == 5
    assert [row["sha256"] for row in result["objects"]] == [
        item.sha256 for item in objects
    ]
    assert result["d8i1_roots_per_object"] == [6, 1, 2, 2, 3]
    assert manifest_validation_calls == [
        {"expected_d8i1_sha256": PROBE.EXPECTED_D8I1_SHA256}
    ]
    assert jump_validation_calls == [(fake_d8i1, fake_d8i2)]
    assert result["libgcc_per_site_arc_counts"] == [21, 8, 6]
    assert result["held_jump_tables_bound"] is True
    assert result["independent_site_authority_bound"] is True
    assert result["table_relocations_absent"] is True
    for key in (
        "complete_decoder_graph",
        "live_collector_provenance_bound",
        "global_relocations_complete",
        "ifunc_results_bound",
        "got_runtime_state_bound",
        "runtime_history_bound",
        "gap_free_history",
        "confinement_complete",
        "verifier_authority",
        "rollout_authority",
    ):
        assert result[key] is False
    assert result["non_authoritative"] is True
    assert result["nested_decode_mutation_rejected"] is True
    assert "loader_profile" not in result
    assert "d8i3a_manifest_sha256" not in result
    assert "runtime_state_bound" not in result
    assert result["container_absence_proved"] is True
    assert result["temporary_directory_removed"] is True


def test_cli_requires_explicit_live_opt_in() -> None:
    with pytest.raises(SystemExit, match="without --run-live"):
        PROBE.main([])


@pytest.mark.skipif(
    os.environ.get("C_MODELS_RUN_DOCKER_PROBES") != "1",
    reason="set C_MODELS_RUN_DOCKER_PROBES=1 for live immutable-Docker replay",
)
def test_live_immutable_docker_replays_exact_five_object_manifest() -> None:
    result = PROBE.run_probe(timeout=60.0)

    assert result["supported"] is True
    assert result["container_image"] == (
        PROBE.make_phase1d4_safe_fixture_live_object_policy().image_sha256
    )
    assert result["d8i0_manifest_sha256"] == PROBE.EXPECTED_D8I0_SHA256
    assert result["d8i1_manifest_sha256"] == PROBE.EXPECTED_D8I1_SHA256
    assert result["d8i2_binding_sha256"] == PROBE.EXPECTED_D8I2_SHA256
    assert result["libgcc_policy_sha256"] == PROBE.LIBGCC_POLICY_SHA256
    assert result["object_count"] == 5
    assert result["d8i1_root_count"] == 14
    assert result["d8i1_roots_per_object"] == [6, 1, 2, 2, 3]
    assert result["lookup_scope"] == [0, 2, 4, 3, 1]
    assert result["libgcc_per_site_arc_counts"] == [21, 8, 6]
    assert result["held_jump_tables_bound"] is True
    assert result["independent_site_authority_bound"] is True
    assert result["table_relocations_absent"] is True
    assert result["container_absence_proved"] is True
    assert result["temporary_directory_removed"] is True
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False
    assert result["non_authoritative"] is True
    assert result["nested_decode_mutation_rejected"] is True


@pytest.mark.skipif(
    os.environ.get("C_MODELS_RUN_DOCKER_PROBES") != "1",
    reason="set C_MODELS_RUN_DOCKER_PROBES=1 for live immutable-Docker replay",
)
def test_live_immutable_docker_replays_exact_eager_lineage() -> None:
    result = PROBE.run_probe(timeout=60.0, profile="eager")

    assert result["schema"] == PROBE.EAGER_SCHEMA
    assert result["loader_profile"] == "eager"
    assert result["d8i0_manifest_sha256"] == PROBE.EXPECTED_EAGER_D8I0_SHA256
    assert result["d8i1_manifest_sha256"] == PROBE.EXPECTED_EAGER_D8I1_SHA256
    assert result["d8i2_binding_sha256"] == PROBE.EXPECTED_EAGER_D8I2_SHA256
    assert result["d8i3a_manifest_sha256"] == PROBE.EXPECTED_EAGER_D8I3A_SHA256
    assert result["libgcc_policy_sha256"] == PROBE.EAGER_LIBGCC_POLICY_SHA256
    assert result["live_object_policy_sha256"] == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )
    assert result["loader_environment_sha256"] == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_ENVIRONMENT_SHA256
    )
    assert result["loader_policy_sha256"] == (
        PROBE.PHASE1D5_EAGER_SAFE_FIXTURE_LOADER_POLICY_SHA256
    )
    assert result["control_relocation_count"] == 1389
    assert result["object_lazy_capable_jump_slot_count"] == 92
    assert result["runtime_state_bound"] is False
    assert result["verifier_authority"] is False
    assert result["rollout_authority"] is False
    assert result["non_authoritative"] is True


@pytest.mark.skipif(
    os.environ.get("C_MODELS_RUN_DOCKER_PROBES") != "1",
    reason="set C_MODELS_RUN_DOCKER_PROBES=1 for live immutable-Docker replay",
)
def test_live_immutable_docker_replays_exact_confined_eager_lineage() -> None:
    result = PROBE.run_probe(timeout=60.0, profile="confined-eager")

    assert result["schema"] == PROBE.CONFINED_EAGER_SCHEMA
    assert result["loader_profile"] == "confined-eager"
    assert result["d8i0_manifest_sha256"] == (
        PROBE.EXPECTED_CONFINED_EAGER_D8I0_SHA256
    )
    assert result["d8i1_manifest_sha256"] == (
        PROBE.EXPECTED_CONFINED_EAGER_D8I1_SHA256
    )
    assert result["d8i2_binding_sha256"] == (
        PROBE.EXPECTED_CONFINED_EAGER_D8I2_SHA256
    )
    assert result["d8i3a_manifest_sha256"] == (
        PROBE.EXPECTED_CONFINED_EAGER_D8I3A_SHA256
    )
    assert result["libgcc_policy_sha256"] == (
        PROBE.CONFINED_EAGER_LIBGCC_POLICY_SHA256
    )
    assert result["live_object_policy_sha256"] == (
        PROBE.PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_POLICY_SHA256
    )
    assert result["object_closure_sha256"] == (
        PROBE.PHASE1D5_CONFINED_EAGER_SAFE_FIXTURE_CLOSURE_SHA256
    )
    assert result["control_relocation_count"] == 1389
    assert result["object_lazy_capable_jump_slot_count"] == 92
    for key in (
        "runtime_state_bound",
        "runtime_history_bound",
        "gap_free_history",
        "confinement_complete",
        "verifier_authority",
        "rollout_authority",
    ):
        assert result[key] is False
    assert result["non_authoritative"] is True


@pytest.mark.parametrize("timeout", [True, 0.0, 61.0, float("nan")])
def test_config_rejects_malformed_timeout(timeout: object) -> None:
    with pytest.raises(ValueError, match="timeout"):
        PROBE._validate_config("image", "gcc", timeout)  # type: ignore[arg-type]
