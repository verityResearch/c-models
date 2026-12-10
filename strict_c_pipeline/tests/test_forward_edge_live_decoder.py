"""Focused contracts for held-object exact-span decoder policy binding."""

from __future__ import annotations

from dataclasses import fields, replace
import hashlib
from pathlib import Path
import struct

import pytest

from src.verification import forward_edge_live_decoder as live_decoder
from src.verification import forward_edge_disassembly as disassembly
from src.verification import forward_edge_runtime_block_index as block_index
from src.verification import forward_edge_tool_runner as runner
from src.verification.forward_edge_collector_session import (
    CollectorSessionError,
    mint_collector_session_snapshot,
)
from src.verification.forward_edge_disassembly import (
    DecodedInstruction,
    DisassemblyManifest,
    ExactDecodedInstruction,
    ExactDecodedSpan,
    ExactSpan,
    ExactSpanManifest,
    ExecutableSegment,
    FunctionEntry,
    ManifestError,
    ToolVersions,
)
from src.verification.forward_edge_live_decoder import (
    CompleteDecoderGraph,
    CompleteGraphInputInventory,
    IndirectSiteRule,
    LiveDecoderError,
    ObjectRelativeLocation,
    bind_live_decoder_runtime,
    build_candidate_decoder_graph,
    build_complete_decoder_graph,
    build_live_decoder_policy,
    candidate_decoder_spans,
    derive_complete_graph_root_authority_pin,
    derive_indirect_site_authority_pin,
    inventory_complete_decoder_graph_inputs,
)
from src.verification.forward_edge_object_closure import (
    ET_DYN,
    ET_EXEC,
    ClosureObject,
    ExecutableLoadSegment,
    ObjectClosureManifest,
)
from src.verification.forward_edge_ordered_startup import (
    make_phase1d5_safe_fixture_ordered_startup_policy,
)
from src.verification.forward_edge_runtime_object_bijection import (
    RuntimeHeldObject,
    RuntimeKernelExecPolicy,
    RuntimeObjectMap,
    validate_runtime_object_bijection,
)
from src.verification.forward_edge_runtime_block_index import (
    RuntimeBlockIndexError,
    build_runtime_decoder_block_index,
)
from src.verification.forward_edge_rsp_transform import ExactSspTransform
from src.verification.forward_edge_tool_runner import (
    CommandResult,
    ImmutableObjectDecodeRequest,
    RunnerContract,
    decode_immutable_object_spans,
)


IMAGE = "sha256:" + "7" * 64
TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
ROOT_PATH = "/sbx/app"
LIBC_PATH = "/usr/lib/x86_64-linux-gnu/libc.so.6"
ROOT_STARTUP = ObjectRelativeLocation(0, 0x401000)
MAIN_TARGET = ObjectRelativeLocation(0, 0x401020)
CANDIDATE_SITE = ObjectRelativeLocation(0, 0x401040)
LIBC_START = ObjectRelativeLocation(1, 0x1000)
LIBC_MAIN_SITE = ObjectRelativeLocation(1, 0x1020)
VDSO_START = 0x7FFF_0000
LIBC_BIAS = 0x7000_0000


def digest(label: str) -> str:
    return hashlib.sha256(label.encode("ascii")).hexdigest()


def make_elf(
    elf_type: int,
    base: int,
    code: tuple[tuple[int, bytes], ...],
) -> bytes:
    data = bytearray(0x1100)
    data[:4] = b"\x7fELF"
    data[4:7] = b"\x02\x01\x01"
    struct.pack_into("<HHI", data, 16, elf_type, 62, 1)
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HHH", data, 52, 64, 56, 1)
    struct.pack_into(
        "<IIQQQQQQ",
        data,
        64,
        1,
        5,
        0x1000,
        base,
        base,
        0x100,
        0x100,
        0x1000,
    )
    for address, raw in code:
        offset = 0x1000 + address - base
        data[offset:offset + len(raw)] = raw
    return bytes(data)


ROOT_BYTES = make_elf(
    ET_EXEC,
    0x401000,
    (
        (0x401000, b"\xff\xd0"),
        (0x401020, b"\xc3"),
        (0x401040, b"\xff\xe0"),
    ),
)
LIBC_BYTES = make_elf(
    ET_DYN,
    0x1000,
    (
        (0x1000, b"\x90"),
        (0x1020, b"\xff\xd0"),
    ),
)
CLOSED_ROOT_BYTES = make_elf(
    ET_EXEC,
    0x401000,
    (
        (0x401000, b"\xff\xd0"),
        (0x401002, b"\xeb\x1c"),
        (0x401020, b"\xc3"),
        (0x401040, b"\xff\xe0"),
    ),
)
DYNAMIC_CLOSED_ROOT_BYTES = make_elf(
    ET_EXEC,
    0x401000,
    (
        (0x401000, b"\xff\xd0"),
        (0x401002, b"\xc9"),
        (0x401003, b"\xc3"),
        (0x401020, b"\xc3"),
        (0x401040, b"\xff\xe0"),
    ),
)
TRAP_CLOSED_ROOT_BYTES = make_elf(
    ET_EXEC,
    0x401000,
    (
        (0x401000, b"\xff\xd0"),
        (0x401002, b"\xf4"),
        (0x401020, b"\xc3"),
        (0x401040, b"\xff\xe0"),
    ),
)
CLOSED_LIBC_BYTES = make_elf(
    ET_DYN,
    0x1000,
    (
        (0x1000, b"\x90"),
        (0x1001, b"\xc3"),
        (0x1020, b"\xff\xd0"),
        (0x1022, b"\xc3"),
    ),
)


def readelf_text(elf_type: str, base: int) -> str:
    rendered = "EXEC (Executable file)" if elf_type == "ET_EXEC" else (
        "DYN (Shared object file)"
    )
    return f"""
ELF Header:
  Class:                             ELF64
  Data:                              2's complement, little endian
  Type:                              {rendered}
  Machine:                           Advanced Micro Devices X86-64
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  LOAD           0x001000 0x{base:016x} 0x{base:016x} 0x000100 0x000100 R E 0x1000
"""


ROOT_OBJDUMP = """
  401000: ff d0                         call   rax
  401020: c3                            ret
  401040: ff e0                         jmp    rax
"""
LIBC_OBJDUMP = """
  1000: 90                            nop
  1020: ff d0                         call   rax
"""
CLOSED_ROOT_OBJDUMP = """
  401000: ff d0                         call   rax
  401002: eb 1c                         jmp    401020
  401020: c3                            ret
  401040: ff e0                         jmp    rax
"""
DYNAMIC_CLOSED_ROOT_OBJDUMP = """
  401000: ff d0                         call   rax
  401002: c9                            leave
  401003: c3                            ret
  401020: c3                            ret
  401040: ff e0                         jmp    rax
"""
TRAP_CLOSED_ROOT_OBJDUMP = """
  401000: ff d0                         call   rax
  401002: f4                            hlt
  401020: c3                            ret
  401040: ff e0                         jmp    rax
"""
CLOSED_LIBC_OBJDUMP = """
  1000: 90                            nop
  1001: c3                            ret
  1020: ff d0                         call   rax
  1022: c3                            ret
"""


def version_batch() -> bytes:
    return (
        "__CMODELS_READELF__\n"
        f"{TOOLS.readelf}\nlicense\n"
        "__CMODELS_OBJDUMP__\n"
        f"{TOOLS.objdump}\nlicense\n"
        "__CMODELS_NM__\n"
        f"{TOOLS.nm}\nlicense\n"
        "__CMODELS_VERSIONS_END__\n"
    ).encode("ascii")


class DecodeExecutor:
    def __init__(self) -> None:
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, argv, **_kwargs) -> CommandResult:
        command = tuple(argv)
        self.commands.append(command)
        mount = next(item for item in command if item.endswith(":/sbx/final.elf:ro"))
        raw = Path(mount.removesuffix(":/sbx/final.elf:ro")).read_bytes()
        if runner._VERSION_SCRIPT in command:
            return CommandResult(0, version_batch(), b"")
        tool = next(
            item
            for item in command
            if item in {"/usr/bin/readelf", "/usr/bin/objdump"}
        )
        if raw == ROOT_BYTES:
            text = (
                readelf_text("ET_EXEC", 0x401000)
                if tool == "/usr/bin/readelf"
                else ROOT_OBJDUMP
            )
        elif raw == LIBC_BYTES:
            text = (
                readelf_text("ET_DYN", 0x1000)
                if tool == "/usr/bin/readelf"
                else LIBC_OBJDUMP
            )
        elif raw == CLOSED_ROOT_BYTES:
            text = (
                readelf_text("ET_EXEC", 0x401000)
                if tool == "/usr/bin/readelf"
                else CLOSED_ROOT_OBJDUMP
            )
        elif raw == DYNAMIC_CLOSED_ROOT_BYTES:
            text = (
                readelf_text("ET_EXEC", 0x401000)
                if tool == "/usr/bin/readelf"
                else DYNAMIC_CLOSED_ROOT_OBJDUMP
            )
        elif raw == TRAP_CLOSED_ROOT_BYTES:
            text = (
                readelf_text("ET_EXEC", 0x401000)
                if tool == "/usr/bin/readelf"
                else TRAP_CLOSED_ROOT_OBJDUMP
            )
        elif raw == CLOSED_LIBC_BYTES:
            text = (
                readelf_text("ET_DYN", 0x1000)
                if tool == "/usr/bin/readelf"
                else CLOSED_LIBC_OBJDUMP
            )
        else:  # pragma: no cover - fixture integrity assertion
            raise AssertionError("unexpected decoder bytes")
        return CommandResult(0, text.encode("ascii"), b"")


def closure_manifest(
    root_bytes: bytes = ROOT_BYTES,
    libc_bytes: bytes = LIBC_BYTES,
) -> ObjectClosureManifest:
    root = ClosureObject(
        ROOT_PATH,
        ET_EXEC,
        hashlib.sha256(root_bytes).hexdigest(),
        len(root_bytes),
        None,
        (),
        (ExecutableLoadSegment(0x401000, 0x100, 0x1000, 0x100, 0x1000),),
        "root",
    )
    libc = ClosureObject(
        LIBC_PATH,
        ET_DYN,
        hashlib.sha256(libc_bytes).hexdigest(),
        len(libc_bytes),
        "libc.so.6",
        (),
        (ExecutableLoadSegment(0x1000, 0x100, 0x1000, 0x100, 0x1000),),
        "interpreter",
    )
    return ObjectClosureManifest(
        image_sha256=IMAGE,
        resolver_policy_sha256=digest("resolver"),
        loader_policy_sha256=digest("loader"),
        environment_sha256=digest("environment"),
        cache_sha256=hashlib.sha256(b"").hexdigest(),
        cache_disabled=True,
        preload_absent=True,
        hwcaps_variants_absent=True,
        system_directories=("/usr/lib/x86_64-linux-gnu",),
        interpreter_request="/lib64/libc.so.6",
        interpreter_index=1,
        objects=(root, libc),
        edges=(),
    )


def decoded_objects():
    executor = DecodeExecutor()
    contract = RunnerContract(IMAGE, TOOLS)
    root_request = ImmutableObjectDecodeRequest(
        0,
        ROOT_PATH,
        hashlib.sha256(ROOT_BYTES).hexdigest(),
        "ET_EXEC",
        (
            ExactSpan(0x401000, 0x401002),
            ExactSpan(0x401020, 0x401021),
            ExactSpan(0x401040, 0x401042),
        ),
    )
    libc_request = ImmutableObjectDecodeRequest(
        1,
        LIBC_PATH,
        hashlib.sha256(LIBC_BYTES).hexdigest(),
        "ET_DYN",
        (
            ExactSpan(0x1000, 0x1001),
            ExactSpan(0x1020, 0x1022),
        ),
    )
    results = tuple(
        decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract,
            _executor=executor,
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )
        for raw, request in (
            (ROOT_BYTES, root_request),
            (LIBC_BYTES, libc_request),
        )
    )
    return results


def test_dynamic_stack_effect_enters_typed_graph_row() -> None:
    results = list(decoded_objects())
    raw = b"\xc9"
    instruction = disassembly._decode_exact_instruction(
        disassembly._RawInstruction(
            0x401000,
            raw,
            "leave",
            "",
        )
    )
    span = ExactDecodedSpan(
        ExactSpan(0x401000, 0x401001),
        (instruction,),
        hashlib.sha256(raw).hexdigest(),
    )
    request = ImmutableObjectDecodeRequest(
        0,
        ROOT_PATH,
        hashlib.sha256(ROOT_BYTES).hexdigest(),
        "ET_EXEC",
        (span.span,),
    )
    exact_manifest = ExactSpanManifest(
        IMAGE,
        TOOLS,
        request.elf_sha256,
        "ET_EXEC",
        results[0].manifest.executable_segments,
        (span,),
    )
    results[0] = runner.ImmutableObjectDecodeResult(
        runner._DECODE_RESULT_TOKEN,
        request,
        exact_manifest,
    )

    assert b'"rsp_transform"' in exact_manifest.canonical_bytes()
    rows = live_decoder._decoded_rows(
        closure_manifest(),
        tuple(results),
        include_graph=True,
    )[4]
    row = next(
        item
        for item in rows
        if item.location == ObjectRelativeLocation(0, 0x401000)
    )
    assert row.stack_delta is None
    assert row.rsp_transform == instruction.rsp_transform
    assert row.ssp_transform is None


def complete_decoded_objects(
    root_bytes: bytes = CLOSED_ROOT_BYTES,
    root_spans: tuple[ExactSpan, ...] = (
        ExactSpan(0x401000, 0x401002),
        ExactSpan(0x401002, 0x401004),
        ExactSpan(0x401020, 0x401021),
        ExactSpan(0x401040, 0x401042),
    ),
):
    executor = DecodeExecutor()
    contract = RunnerContract(IMAGE, TOOLS)
    root_request = ImmutableObjectDecodeRequest(
        0,
        ROOT_PATH,
        hashlib.sha256(root_bytes).hexdigest(),
        "ET_EXEC",
        root_spans,
    )
    libc_request = ImmutableObjectDecodeRequest(
        1,
        LIBC_PATH,
        hashlib.sha256(CLOSED_LIBC_BYTES).hexdigest(),
        "ET_DYN",
        (
            ExactSpan(0x1000, 0x1001),
            ExactSpan(0x1001, 0x1002),
            ExactSpan(0x1020, 0x1022),
            ExactSpan(0x1022, 0x1023),
        ),
    )
    return tuple(
        decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract,
            _executor=executor,
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )
        for raw, request in (
            (root_bytes, root_request),
            (CLOSED_LIBC_BYTES, libc_request),
        )
    )


def candidate_manifest(root_bytes: bytes = ROOT_BYTES) -> DisassemblyManifest:
    root_raw = b"\xff\xd0"
    main_raw = b"\xc3"
    candidate_raw = b"\xff\xe0"
    return DisassemblyManifest(
        image_sha256=IMAGE,
        tool_versions=TOOLS,
        elf_sha256=hashlib.sha256(root_bytes).hexdigest(),
        executable_segments=(
            ExecutableSegment(
                0x401000,
                0x100,
                0x1000,
                0x100,
                "R E",
                0x1000,
            ),
        ),
        function_entries=(
            FunctionEntry(
                ROOT_STARTUP.virtual_address,
                len(root_raw),
                "trusted_root",
                "T",
                selected_root=True,
            ),
            FunctionEntry(
                MAIN_TARGET.virtual_address,
                len(main_raw),
                "candidate_target",
                "T",
                direct_scope=True,
                indirect_allowed=True,
            ),
            FunctionEntry(
                CANDIDATE_SITE.virtual_address,
                len(candidate_raw),
                "candidate_dispatch",
                "T",
                direct_scope=True,
            ),
        ),
        root_entry_rips=(ROOT_STARTUP.virtual_address,),
        indirect_entry_rips=(MAIN_TARGET.virtual_address,),
        instructions=(
            DecodedInstruction(
                ROOT_STARTUP.virtual_address,
                root_raw,
                "call",
                "rax",
                -8,
                "call_indirect",
                ROOT_STARTUP.virtual_address + len(root_raw),
                None,
                "explicit_indirect",
                hashlib.sha256(root_raw).hexdigest(),
            ),
            DecodedInstruction(
                MAIN_TARGET.virtual_address,
                main_raw,
                "ret",
                "",
                8,
                "ret",
                None,
                None,
                "none",
                hashlib.sha256(main_raw).hexdigest(),
            ),
            DecodedInstruction(
                CANDIDATE_SITE.virtual_address,
                candidate_raw,
                "jmp",
                "rax",
                0,
                "jump_indirect",
                None,
                None,
                "explicit_indirect",
                hashlib.sha256(candidate_raw).hexdigest(),
            ),
        ),
    )


def _rule(
    site: ObjectRelativeLocation,
    terminator: str,
    targets: tuple[ObjectRelativeLocation, ...],
    authority_kind: str,
    source_label: str,
) -> IndirectSiteRule:
    source = digest(source_label)
    return IndirectSiteRule(
        site,
        terminator,
        targets,
        authority_kind,
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator=terminator,
            allowed_targets=targets,
            authority_kind=authority_kind,
        ),
    )


def _replace_rule(
    rule: IndirectSiteRule,
    **changes: object,
) -> IndirectSiteRule:
    site = changes.get("site", rule.site)
    terminator = changes.get("terminator", rule.terminator)
    targets = changes.get("allowed_targets", rule.allowed_targets)
    authority_kind = changes.get("authority_kind", rule.authority_kind)
    source = changes.get(
        "authority_source_sha256", rule.authority_source_sha256
    )
    assert type(site) is ObjectRelativeLocation
    assert type(terminator) is str
    assert type(targets) is tuple
    assert type(authority_kind) is str
    assert type(source) is str
    return IndirectSiteRule(
        site,
        terminator,
        targets,
        authority_kind,
        source,
        derive_indirect_site_authority_pin(
            authority_source_sha256=source,
            site=site,
            terminator=terminator,
            allowed_targets=targets,
            authority_kind=authority_kind,
        ),
    )


def rules() -> tuple[IndirectSiteRule, ...]:
    return (
        _rule(
            ROOT_STARTUP,
            "call_indirect",
            (LIBC_START,),
            "root_startup_singleton",
            "authority-root-startup",
        ),
        _rule(
            CANDIDATE_SITE,
            "jump_indirect",
            (MAIN_TARGET,),
            "independent_candidate",
            "authority-candidate-jump",
        ),
        _rule(
            LIBC_MAIN_SITE,
            "call_indirect",
            (MAIN_TARGET,),
            "libc_main_call_singleton",
            "authority-libc-main",
        ),
    )


def policy(**overrides):
    manifest = overrides.pop("object_manifest", closure_manifest())
    values = {
        "object_manifest": manifest,
        "decoded_objects": decoded_objects(),
        "indirect_site_rules": rules(),
        "object_policy_sha256": digest("independent-object-policy"),
        "expected_closure_sha256": manifest.digest(),
        "root_startup_site": ROOT_STARTUP,
        "libc_start_main_target": LIBC_START,
        "libc_main_call_site": LIBC_MAIN_SITE,
        "main_target": MAIN_TARGET,
        "candidate_object_indexes": (0,),
    }
    values.update(overrides)
    return build_live_decoder_policy(**values)


def complete_graph(**overrides) -> CompleteDecoderGraph:
    manifest = overrides.pop(
        "object_manifest",
        closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES),
    )
    results = overrides.pop("decoded_objects", complete_decoded_objects())
    candidate = (
        overrides.pop("candidate_graph")
        if "candidate_graph" in overrides
        else build_candidate_decoder_graph(
            candidate_manifest(CLOSED_ROOT_BYTES),
            results[0],
        )
    )
    root_entries = overrides.pop(
        "root_entries",
        tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))),
    )
    root_source = overrides.pop(
        "root_authority_source_sha256",
        digest("complete-graph-root-source"),
    )
    root_pin = (
        overrides.pop("root_authority_sha256")
        if "root_authority_sha256" in overrides
        else derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=root_entries,
        )
    )
    values = {
        "object_manifest": manifest,
        "decoded_objects": results,
        "indirect_site_rules": rules(),
        "root_entries": root_entries,
        "root_authority_source_sha256": root_source,
        "root_authority_sha256": root_pin,
        "candidate_graph": candidate,
    }
    values.update(overrides)
    return build_complete_decoder_graph(**values)


def complete_graph_inventory(**overrides) -> CompleteGraphInputInventory:
    manifest = overrides.pop(
        "object_manifest",
        closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES),
    )
    results = overrides.pop("decoded_objects", complete_decoded_objects())
    candidate = (
        overrides.pop("candidate_graph")
        if "candidate_graph" in overrides
        else build_candidate_decoder_graph(
            candidate_manifest(CLOSED_ROOT_BYTES),
            results[0],
        )
    )
    root_entries = overrides.pop(
        "root_entries",
        tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))),
    )
    root_source = overrides.pop(
        "root_authority_source_sha256",
        digest("complete-graph-inventory-root-source"),
    )
    root_pin = (
        overrides.pop("root_authority_sha256")
        if "root_authority_sha256" in overrides
        else derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=root_entries,
        )
    )
    values = {
        "object_manifest": manifest,
        "decoded_objects": results,
        "indirect_site_rules": rules(),
        "root_entries": root_entries,
        "root_authority_source_sha256": root_source,
        "root_authority_sha256": root_pin,
        "forbidden_authority_source_sha256s": tuple(
            sorted(
                (
                    digest("coverage-binding"),
                    digest("coverage-carrier"),
                    digest("coverage-graph"),
                )
            )
        ),
        "candidate_graph": candidate,
    }
    values.update(overrides)
    return inventory_complete_decoder_graph_inputs(**values)


def complete_policy(*, bind_complete_graph: bool = True):
    """Build one coherent closed-byte policy, optionally without its D3 graph."""
    manifest = closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects()
    candidate = build_candidate_decoder_graph(
        candidate_manifest(CLOSED_ROOT_BYTES),
        results[0],
    )
    graph = (
        complete_graph(
            object_manifest=manifest,
            decoded_objects=results,
            candidate_graph=candidate,
        )
        if bind_complete_graph
        else None
    )
    return policy(
        object_manifest=manifest,
        decoded_objects=results,
        candidate_graph=candidate,
        complete_graph=graph,
    )


def test_complete_graph_closes_every_exact_successor_and_object() -> None:
    graph = complete_graph()
    payload = graph.canonical_payload()

    assert graph.complete_decoder_graph is True
    assert graph.live_collector_provenance_bound is False
    assert graph.instruction_count == 8
    assert graph.indirect_site_count == 3
    assert graph.schema_version == 2
    assert graph.backend == (
        "held-cross-object-closed-decoder-graph-x86_64-v2"
    )
    assert graph.graph_sha256 == (
        "cc5065d9116395e7ccc61e93a249d4de6266e9749480f34fe355c3480433e31e"
    )
    assert payload["complete_decoder_graph"] is True
    assert "dynamic_stack_effect_count" not in payload
    assert payload["decoded_object_result_sha256s"] == [
        [0, graph._decoded_objects[0].digest()],
        [1, graph._decoded_objects[1].digest()],
    ]
    assert graph.graph_sha256 == hashlib.sha256(
        graph.canonical_bytes()
    ).hexdigest()
    by_location = {
        tuple(row["location"]): row for row in payload["instructions"]
    }
    assert by_location[(0, 0x401000)]["stack_delta"] == -8
    assert by_location[(0, 0x401002)]["stack_delta"] == 0
    assert by_location[(0, 0x401020)]["stack_delta"] == 8
    assert complete_graph().canonical_bytes() == graph.canonical_bytes()


def test_complete_graph_v3_binds_exact_runtime_transform_program(
) -> None:
    manifest = closure_manifest(DYNAMIC_CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects(
        DYNAMIC_CLOSED_ROOT_BYTES,
        (
            ExactSpan(0x401000, 0x401002),
            ExactSpan(0x401002, 0x401003),
            ExactSpan(0x401003, 0x401004),
            ExactSpan(0x401020, 0x401021),
            ExactSpan(0x401040, 0x401042),
        ),
    )
    candidate = build_candidate_decoder_graph(
        candidate_manifest(DYNAMIC_CLOSED_ROOT_BYTES),
        results[0],
    )
    root_entries = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    root_source = digest("dynamic-complete-graph-root-source")
    graph = build_complete_decoder_graph(
        manifest,
        results,
        rules(),
        root_entries,
        root_authority_source_sha256=root_source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=root_entries,
        ),
        candidate_graph=candidate,
    )
    payload = graph.canonical_payload()
    dynamic_row = next(
        row
        for row in payload["instructions"]
        if row["location"] == [0, 0x401002]
    )

    assert graph.schema_version == live_decoder.COMPLETE_GRAPH_DYNAMIC_SCHEMA_VERSION
    assert graph.backend == live_decoder.COMPLETE_GRAPH_DYNAMIC_BACKEND
    assert graph.dynamic_stack_effect_count == 1
    assert payload["dynamic_stack_effect_count"] == 1
    assert dynamic_row["stack_delta"] is None
    assert dynamic_row["rsp_transform"] == {
        "displacement": 8,
        "kind": "register_add",
        "source_register": "rbp",
    }
    rebuilt = next(
        row
        for row in graph._validated_instructions()
        if row.location == ObjectRelativeLocation(0, 0x401002)
    )
    assert rebuilt.rsp_transform is not None
    assert rebuilt.rsp_transform.canonical_payload() == dynamic_row["rsp_transform"]

    bound_policy = policy(
        object_manifest=manifest,
        decoded_objects=results,
        candidate_graph=candidate,
        complete_graph=graph,
    )
    _runtime_manifest, object_seal = runtime_evidence(
        root_bytes=DYNAMIC_CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    runtime = bind_live_decoder_runtime(bound_policy, object_seal)
    runtime_row = next(
        row
        for row in runtime.complete_runtime_graph()
        if row.location == ObjectRelativeLocation(0, 0x401002)
    )

    assert runtime.runtime_complete_graph_schema_version == (
        live_decoder.RUNTIME_GRAPH_DYNAMIC_SCHEMA_VERSION
    )
    assert runtime.runtime_complete_graph_backend == (
        live_decoder.RUNTIME_GRAPH_DYNAMIC_BACKEND
    )
    assert runtime_row.runtime_address == 0x401002
    assert runtime_row.stack_delta is None
    assert runtime_row.rsp_transform == rebuilt.rsp_transform
    assert runtime_row.canonical_payload()["rsp_transform"] == (
        dynamic_row["rsp_transform"]
    )
    index = build_runtime_decoder_block_index(runtime)
    assert index.schema_version == block_index.DYNAMIC_SCHEMA_VERSION
    assert index.backend == block_index.DYNAMIC_BACKEND
    assert index.fixed_rsp_effects_bound is False
    assert index.typed_stack_effects_bound is True
    assert index.ordered_stack_effect_program_bound is True
    assert len(index.stack_effects) == index.instruction_count
    effect = next(
        row for row in index.stack_effects if row.runtime_address == 0x401002
    )
    assert effect.stack_delta is None
    assert effect.rsp_transform == rebuilt.rsp_transform
    assert effect.canonical_payload()["rsp_transform"] == (
        dynamic_row["rsp_transform"]
    )
    dynamic_block = index.block_at(0x401002)
    assert dynamic_block is not None
    assert dynamic_block.rsp_delta is None
    assert dynamic_block.stack_effect_program_sha256 is not None
    assert index.stack_effect_program_for(dynamic_block) == tuple(
        row
        for row in index.stack_effects
        if dynamic_block.start_rip
        <= row.runtime_address
        < dynamic_block.end_rip
    )
    assert index.digest() == index.index_sha256
    with pytest.raises(
        CollectorSessionError,
        match="ordered objects differ from decoder closure",
    ):
        mint_collector_session_snapshot(
            index,
            make_phase1d5_safe_fixture_ordered_startup_policy(),
        )

    object.__setattr__(effect, "rsp_transform", None)
    with pytest.raises(RuntimeBlockIndexError, match="stack effect is stale"):
        index.canonical_bytes()
    object.__setattr__(runtime_row, "rsp_transform", None)
    with pytest.raises(
        LiveDecoderError,
        match="private runtime graph is stale",
    ):
        runtime.canonical_bytes()


def test_complete_graph_v3_rejects_malformed_transform_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    manifest = closure_manifest(DYNAMIC_CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects(
        DYNAMIC_CLOSED_ROOT_BYTES,
        (
            ExactSpan(0x401000, 0x401002),
            ExactSpan(0x401002, 0x401003),
            ExactSpan(0x401003, 0x401004),
            ExactSpan(0x401020, 0x401021),
            ExactSpan(0x401040, 0x401042),
        ),
    )
    candidate = build_candidate_decoder_graph(
        candidate_manifest(DYNAMIC_CLOSED_ROOT_BYTES),
        results[0],
    )
    roots = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    source = digest("malformed-dynamic-complete-graph-root-source")
    graph = build_complete_decoder_graph(
        manifest,
        results,
        rules(),
        roots,
        root_authority_source_sha256=source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=source,
            root_entries=roots,
        ),
        candidate_graph=candidate,
    )
    payload = graph.canonical_payload()
    dynamic_row = next(
        row
        for row in payload["instructions"]
        if row["location"] == [0, 0x401002]
    )
    dynamic_row["rsp_transform"]["unexpected"] = 0
    monkeypatch.setattr(
        CompleteDecoderGraph,
        "canonical_payload",
        lambda _self, _deadline=None: payload,
    )

    with pytest.raises(
        LiveDecoderError,
        match="instruction payload is stale",
    ):
        graph._validated_instructions()


def test_complete_graph_and_runtime_binding_preserve_terminal_hlt() -> None:
    manifest = closure_manifest(TRAP_CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects(
        TRAP_CLOSED_ROOT_BYTES,
        (
            ExactSpan(0x401000, 0x401002),
            ExactSpan(0x401002, 0x401003),
            ExactSpan(0x401020, 0x401021),
            ExactSpan(0x401040, 0x401042),
        ),
    )
    candidate = build_candidate_decoder_graph(
        candidate_manifest(TRAP_CLOSED_ROOT_BYTES),
        results[0],
    )
    root_entries = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    root_source = digest("terminal-trap-root-source")
    graph = build_complete_decoder_graph(
        manifest,
        results,
        rules(),
        root_entries,
        root_authority_source_sha256=root_source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=root_entries,
        ),
        candidate_graph=candidate,
    )
    bound_policy = policy(
        object_manifest=manifest,
        decoded_objects=results,
        candidate_graph=candidate,
        complete_graph=graph,
    )
    _runtime_manifest, object_seal = runtime_evidence(
        root_bytes=TRAP_CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    runtime = bind_live_decoder_runtime(bound_policy, object_seal)

    graph_trap = next(
        row
        for row in graph._validated_instructions()
        if row.location == ObjectRelativeLocation(0, 0x401002)
    )
    runtime_trap = next(
        row
        for row in runtime.complete_runtime_graph()
        if row.location == ObjectRelativeLocation(0, 0x401002)
    )
    assert graph_trap.terminator == "trap"
    assert graph_trap.fallthrough is None
    assert graph_trap.direct_target is None
    assert runtime_trap.terminator == "trap"
    assert runtime_trap.stack_delta == 0
    assert runtime_trap.runtime_address == 0x401002
    assert runtime_trap.fallthrough_rip is None
    assert runtime_trap.direct_target_rip is None
    assert runtime.runtime_graph_instruction_count == 8


def test_complete_graph_rejects_missing_successor_and_unreachable_authority(
) -> None:
    roots = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    root_source = digest("complete-graph-root-source")
    with pytest.raises(LiveDecoderError, match="successor leaves"):
        build_complete_decoder_graph(
            closure_manifest(),
            decoded_objects(),
            rules(),
            roots,
            root_authority_source_sha256=root_source,
            root_authority_sha256=derive_complete_graph_root_authority_pin(
                authority_source_sha256=root_source,
                root_entries=roots,
            ),
        )

    with pytest.raises(LiveDecoderError, match="unreachable decoded authority"):
        complete_graph(root_entries=(ROOT_STARTUP,))


def test_complete_graph_rejects_partial_object_and_site_rule_coverage() -> None:
    results = complete_decoded_objects()
    with pytest.raises(LiveDecoderError, match="decode every exact closure object"):
        complete_graph(decoded_objects=results[:1], candidate_graph=None)

    with pytest.raises(LiveDecoderError, match="one exact rule per indirect"):
        complete_graph(
            indirect_site_rules=tuple(
                rule for rule in rules() if rule.site != CANDIDATE_SITE
            )
        )


def test_complete_graph_rejects_nonentry_target_and_candidate_mismatch() -> None:
    invalid_target_rules = tuple(
        _replace_rule(
            rule,
            allowed_targets=(ObjectRelativeLocation(0, 0x401003),),
        )
        if rule.site == CANDIDATE_SITE
        else rule
        for rule in rules()
    )
    with pytest.raises(LiveDecoderError, match="target is not a decoded entry"):
        complete_graph(
            indirect_site_rules=invalid_target_rules,
            candidate_graph=None,
        )

    borrowed_target_rules = tuple(
        _replace_rule(rule, allowed_targets=(LIBC_START,))
        if rule.site == CANDIDATE_SITE
        else rule
        for rule in rules()
    )
    with pytest.raises(LiveDecoderError, match="candidate site authority"):
        complete_graph(indirect_site_rules=borrowed_target_rules)

    old_candidate = build_candidate_decoder_graph(
        candidate_manifest(),
        decoded_objects()[0],
    )
    with pytest.raises(LiveDecoderError, match="exact candidate graph"):
        complete_graph(candidate_graph=old_candidate)


def test_complete_graph_revalidates_held_evidence_and_external_root_pin() -> None:
    graph = complete_graph()
    object.__setattr__(graph, "instruction_count", graph.instruction_count + 1)
    with pytest.raises(LiveDecoderError, match="binding is stale"):
        graph.canonical_bytes()

    all_roots = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    source = digest("complete-graph-root-source")
    stale_pin = derive_complete_graph_root_authority_pin(
        authority_source_sha256=source,
        root_entries=all_roots,
    )
    with pytest.raises(LiveDecoderError, match="root authority binding is stale"):
        complete_graph(
            root_entries=(ROOT_STARTUP,),
            root_authority_source_sha256=source,
            root_authority_sha256=stale_pin,
        )

    manifest = closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    with pytest.raises(LiveDecoderError, match="decoder-derived or reused"):
        complete_graph(root_authority_source_sha256=manifest.digest())


def test_complete_graph_binds_into_policy_without_changing_legacy_bytes() -> None:
    legacy = policy()
    legacy_results = decoded_objects()
    legacy_candidate = build_candidate_decoder_graph(
        candidate_manifest(),
        legacy_results[0],
    )
    candidate_bound = policy(candidate_graph=legacy_candidate)
    assert hashlib.sha256(legacy.canonical_bytes()).hexdigest() == (
        "3139a9e71d94b93a2f4f5f2b991275e99293e7a3e5b61c0cda2345d49b2a2395"
    )
    assert hashlib.sha256(candidate_bound.canonical_bytes()).hexdigest() == (
        "ef903a2672f1bbdefa57a95fa574dbf8c5746cce2b73a5610ea7ddd4a2aa29f8"
    )

    manifest = closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects()
    candidate = build_candidate_decoder_graph(
        candidate_manifest(CLOSED_ROOT_BYTES),
        results[0],
    )
    graph = build_complete_decoder_graph(
        manifest,
        results,
        rules(),
        tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))),
        root_authority_source_sha256=digest("complete-graph-root-source"),
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=digest("complete-graph-root-source"),
            root_entries=tuple(
                sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))
            ),
        ),
        candidate_graph=candidate,
    )
    bound = policy(
        object_manifest=manifest,
        decoded_objects=results,
        candidate_graph=candidate,
        complete_graph=graph,
    )
    payload = bound.canonical_bytes()

    assert bound.complete_decoder_graph is True
    assert bound.complete_graph_sha256 == graph.graph_sha256
    assert bound.complete_graph_root_authority_sha256 == (
        graph.root_authority_sha256
    )
    assert b'"complete_decoder_graph":true' in payload
    assert graph.canonical_bytes() in payload
    assert bound.live_collector_provenance_bound is False
    assert bound.verifier_authority is False


def test_complete_graph_policy_binding_rejects_missing_or_different_dependencies(
) -> None:
    graph = complete_graph()
    with pytest.raises(LiveDecoderError, match="needs the exact candidate graph"):
        policy(complete_graph=graph)

    manifest = closure_manifest(CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects()
    candidate = build_candidate_decoder_graph(
        candidate_manifest(CLOSED_ROOT_BYTES),
        results[0],
    )
    changed_rules = tuple(
        _replace_rule(rule, authority_source_sha256=digest("changed-root-rule"))
        if rule.site == ROOT_STARTUP
        else rule
        for rule in rules()
    )
    with pytest.raises(LiveDecoderError, match="differs from decoder policy"):
        policy(
            object_manifest=manifest,
            decoded_objects=results,
            candidate_graph=candidate,
            complete_graph=graph,
            indirect_site_rules=changed_rules,
        )


def test_candidate_graph_binds_complete_exact_decode_and_policy_flags() -> None:
    manifest = candidate_manifest()
    results = decoded_objects()
    graph = build_candidate_decoder_graph(manifest, results[0])
    bound = policy(candidate_graph=graph)

    assert candidate_decoder_spans(manifest) == (
        ExactSpan(MAIN_TARGET.virtual_address, MAIN_TARGET.virtual_address + 1),
        ExactSpan(CANDIDATE_SITE.virtual_address, CANDIDATE_SITE.virtual_address + 2),
    )
    assert graph.instruction_count == 2
    assert graph.indirect_sites == ((CANDIDATE_SITE, "jump_indirect"),)
    assert graph.indirect_targets == (MAIN_TARGET,)
    assert bound.candidate_graph_sha256 == graph.graph_sha256
    assert bound.candidate_manifest_sha256 == manifest.digest()
    assert bound.candidate_graph_complete is True
    assert bound.candidate_indirect_targets_bound is True
    assert bound.complete_decoder_graph is False
    assert bound.non_authoritative is True
    assert bound.canonical_bytes()


def test_candidate_graph_rejects_decode_drift_and_cross_site_target_borrowing(
) -> None:
    manifest = candidate_manifest()
    results = decoded_objects()
    drifted_instruction = replace(
        manifest.instructions[-1],
        mnemonic="jmpq",
    )
    drifted = replace(
        manifest,
        instructions=(*manifest.instructions[:-1], drifted_instruction),
    )
    with pytest.raises(LiveDecoderError, match="differs from exact"):
        build_candidate_decoder_graph(drifted, results[0])

    graph = build_candidate_decoder_graph(manifest, results[0])
    borrowed = tuple(
        _replace_rule(rule, allowed_targets=(LIBC_START,))
        if rule.site == CANDIDATE_SITE
        else rule
        for rule in rules()
    )
    with pytest.raises(LiveDecoderError, match="complete independent per-site"):
        policy(candidate_graph=graph, indirect_site_rules=borrowed)


def test_candidate_graph_rejects_polymorphic_public_tuple_authority() -> None:
    class ConfusedTuple(tuple):
        yielded: tuple[object, ...]

        def __new__(cls, compared: tuple[object, ...], yielded: tuple[object, ...]):
            value = super().__new__(cls, compared)
            value.yielded = yielded
            return value

        def __iter__(self):
            return iter(self.yielded)

        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    graph = build_candidate_decoder_graph(candidate_manifest(), decoded_objects()[0])
    object.__setattr__(
        graph,
        "indirect_targets",
        ConfusedTuple((MAIN_TARGET,), (CANDIDATE_SITE,)),
    )
    borrowed = tuple(
        _replace_rule(rule, allowed_targets=(CANDIDATE_SITE,))
        if rule.site == CANDIDATE_SITE
        else rule
        for rule in rules()
    )

    with pytest.raises(LiveDecoderError, match="provenance|stale"):
        policy(candidate_graph=graph, indirect_site_rules=borrowed)

    scalar_graph = build_candidate_decoder_graph(
        candidate_manifest(), decoded_objects()[0]
    )
    object.__setattr__(scalar_graph, "schema_version", True)
    with pytest.raises(LiveDecoderError, match="provenance"):
        scalar_graph.canonical_bytes()


def test_candidate_graph_digest_cannot_authorize_its_site_rule() -> None:
    graph = build_candidate_decoder_graph(candidate_manifest(), decoded_objects()[0])
    changed = tuple(
        _replace_rule(rule, authority_source_sha256=graph.graph_sha256)
        if rule.site == CANDIDATE_SITE
        else rule
        for rule in rules()
    )

    with pytest.raises(LiveDecoderError, match="decoder-derived"):
        policy(candidate_graph=graph, indirect_site_rules=changed)


def test_candidate_manifest_bounded_path_preserves_digest_and_rejects_large_text(
) -> None:
    manifest = candidate_manifest()
    assert manifest.canonical_bytes_bounded() == manifest.canonical_bytes()

    instruction = replace(manifest.instructions[-1], operands="x" * 4_097)
    oversized = replace(
        manifest,
        instructions=(*manifest.instructions[:-1], instruction),
    )
    with pytest.raises(LiveDecoderError, match="manifest is stale"):
        candidate_decoder_spans(oversized)


@pytest.mark.parametrize(
    ("cap_name", "cap_value", "message"),
    (
        ("MAX_SPANS", 1, "spans exceed"),
        ("MAX_INDIRECT_SITES", 0, "indirect-site count"),
    ),
)
def test_candidate_graph_caps_fail_during_bounded_extraction(
    monkeypatch: pytest.MonkeyPatch,
    cap_name: str,
    cap_value: int,
    message: str,
) -> None:
    monkeypatch.setattr(live_decoder, cap_name, cap_value)

    with pytest.raises(LiveDecoderError, match=message):
        candidate_decoder_spans(candidate_manifest())


@pytest.mark.parametrize(
    ("cap_name", "cap_value", "message"),
    (
        ("MAX_SPANS", 4, "span count"),
        ("MAX_DECODED_INSTRUCTIONS", 4, "instruction count"),
        ("MAX_INDIRECT_SITES", 2, "indirect-site count"),
        (
            "MAX_TOTAL_INDIRECT_TARGETS",
            2,
            "aggregate indirect-target count",
        ),
    ),
)
def test_aggregate_decoder_caps_reject_before_result_materialization(
    monkeypatch: pytest.MonkeyPatch,
    cap_name: str,
    cap_value: int,
    message: str,
) -> None:
    manifest = closure_manifest()
    results = decoded_objects()
    monkeypatch.setattr(live_decoder, cap_name, cap_value)
    monkeypatch.setattr(
        runner.ImmutableObjectDecodeResult,
        "canonical_bytes",
        lambda _self: pytest.fail("aggregate preflight reached materialization"),
    )

    with pytest.raises(LiveDecoderError, match=message):
        build_live_decoder_policy(
            manifest,
            results,
            rules(),
            object_policy_sha256=digest("independent-object-policy"),
            expected_closure_sha256=manifest.digest(),
            root_startup_site=ROOT_STARTUP,
            libc_start_main_target=LIBC_START,
            libc_main_call_site=LIBC_MAIN_SITE,
            main_target=MAIN_TARGET,
            candidate_object_indexes=(0,),
        )


def test_large_exact_manifest_honors_one_short_mint_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_manifest = closure_manifest()
    root_object = replace(
        base_manifest.objects[0],
        executable_segments=(
            ExecutableLoadSegment(
                0x401000,
                0x1000,
                0x1000,
                0x100,
                0x1000,
            ),
        ),
    )
    object_manifest = replace(
        base_manifest,
        objects=(root_object, base_manifest.objects[1]),
    )
    decoded_spans: list[ExactDecodedSpan] = []
    address = 0x401000
    end = 0x402000
    while address < end:
        if address == ROOT_STARTUP.virtual_address:
            raw = b"\xff\xd0"
            mnemonic = "call"
            operands = "rax"
            stack_delta = -8
            terminator = "call_indirect"
            fallthrough = address + 2
            target_scope = "explicit_indirect"
        elif address == MAIN_TARGET.virtual_address:
            raw = b"\xc3"
            mnemonic = "ret"
            operands = ""
            stack_delta = 8
            terminator = "ret"
            fallthrough = None
            target_scope = "none"
        elif address == CANDIDATE_SITE.virtual_address:
            raw = b"\xff\xe0"
            mnemonic = "jmp"
            operands = "rax"
            stack_delta = 0
            terminator = "jump_indirect"
            fallthrough = None
            target_scope = "explicit_indirect"
        else:
            raw = b"\x90"
            mnemonic = "nop"
            operands = ""
            stack_delta = 0
            terminator = "none"
            fallthrough = address + 1
            target_scope = "none"
        instruction = ExactDecodedInstruction(
            address,
            raw,
            mnemonic,
            operands,
            stack_delta,
            terminator,
            fallthrough,
            None,
            target_scope,
            hashlib.sha256(raw).hexdigest(),
        )
        span = ExactSpan(address, address + len(raw))
        decoded_spans.append(
            ExactDecodedSpan(
                span,
                (instruction,),
                hashlib.sha256(raw).hexdigest(),
            )
        )
        address += len(raw)
    request = ImmutableObjectDecodeRequest(
        0,
        ROOT_PATH,
        hashlib.sha256(ROOT_BYTES).hexdigest(),
        "ET_EXEC",
        tuple(item.span for item in decoded_spans),
    )
    exact_manifest = ExactSpanManifest(
        IMAGE,
        TOOLS,
        hashlib.sha256(ROOT_BYTES).hexdigest(),
        "ET_EXEC",
        (
            ExecutableSegment(
                0x401000,
                0x1000,
                0x1000,
                0x100,
                "R E",
                0x1000,
            ),
        ),
        tuple(decoded_spans),
    )
    large_root = runner.ImmutableObjectDecodeResult(
        runner._DECODE_RESULT_TOKEN,
        request,
        exact_manifest,
    )
    libc_result = decoded_objects()[1]
    calls = 0

    def advancing_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls < 5_000 else 2.0

    monkeypatch.setattr(live_decoder.time, "monotonic", advancing_monotonic)
    with pytest.raises(
        (LiveDecoderError, ManifestError),
        match="deadline expired",
    ):
        build_live_decoder_policy(
            object_manifest,
            (large_root, libc_result),
            rules(),
            object_policy_sha256=digest("independent-object-policy"),
            expected_closure_sha256=object_manifest.digest(),
            root_startup_site=ROOT_STARTUP,
            libc_start_main_target=LIBC_START,
            libc_main_call_site=LIBC_MAIN_SITE,
            main_target=MAIN_TARGET,
            candidate_object_indexes=(0,),
            deadline_monotonic=1.0,
        )
    assert 5_000 <= calls < 5_100


def test_complete_graph_instruction_order_check_honors_deadline_before_scan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph = complete_graph()
    rows = [
        {
            "byte_digest": digest("ordered-row"),
            "direct_target": None,
            "fallthrough": [0, 0x5001 + index],
            "location": [0, 0x5000 + index],
            "size": 1,
            "stack_delta": 0,
            "terminator": "none",
        }
        for index in range(1_024)
    ]
    object.__setattr__(graph, "instruction_count", len(rows))
    monkeypatch.setattr(
        CompleteDecoderGraph,
        "canonical_payload",
        lambda _self, _deadline=None: {"instructions": rows},
    )
    calls = 0

    def advancing_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls <= 4 else 2.0

    monkeypatch.setattr(live_decoder.time, "monotonic", advancing_monotonic)
    with pytest.raises(
        LiveDecoderError,
        match="deadline expired before complete graph instruction order validation",
    ):
        graph._validated_instructions(deadline_monotonic=1.0)
    assert calls == 5


def runtime_evidence(
    *,
    libc_bias: int = LIBC_BIAS,
    snapshot: bool = True,
    root_bytes: bytes = ROOT_BYTES,
    libc_bytes: bytes = LIBC_BYTES,
):
    manifest = closure_manifest(root_bytes, libc_bytes)
    held = tuple(
        RuntimeHeldObject(
            index,
            item.canonical_path,
            item.sha256,
            item.size,
            "08:01",
            100 + index,
            10 + index,
        )
        for index, item in enumerate(manifest.objects)
    )
    maps = (
        RuntimeObjectMap(
            0x401000,
            0x402000,
            "r-xp",
            0x1000,
            held[0].device,
            held[0].inode,
            held[0].canonical_path,
            20,
            held[0].device,
            held[0].inode,
            held[0].size,
            held[0].sha256,
            digest("root-live-page"),
            digest("root-live-page"),
        ),
        RuntimeObjectMap(
            libc_bias + 0x1000,
            libc_bias + 0x2000,
            "r-xp",
            0x1000,
            held[1].device,
            held[1].inode,
            held[1].canonical_path,
            21,
            held[1].device,
            held[1].inode,
            held[1].size,
            held[1].sha256,
            digest("libc-live-page"),
            digest("libc-live-page"),
        ),
        RuntimeObjectMap(
            VDSO_START,
            VDSO_START + 0x1000,
            "r-xp",
            0,
            "00:00",
            0,
            "[vdso]",
            expected_live_sha256=digest("vdso-live-page"),
            live_sha256=digest("vdso-live-page"),
        ),
    )
    kernel = RuntimeKernelExecPolicy(
        0x1000,
        digest("vdso-live-page"),
        "r-xp",
        None,
    )
    keyword = (
        {
            "snapshot_pid": 17,
            "snapshot_start_time_ticks": 123_456,
            "snapshot_sha256": digest("runtime-snapshot"),
        }
        if snapshot
        else {}
    )
    seal = validate_runtime_object_bijection(
        manifest,
        held,
        tuple(sorted(maps)),
        (),
        expected_closure_sha256=manifest.digest(),
        expected_kernel_policy_sha256=kernel.digest(),
        kernel_policy=kernel,
        **keyword,
    )
    return manifest, seal


def test_policy_binds_exact_object_relative_spans_and_per_site_rules() -> None:
    result = policy()

    assert result.object_manifest_sha256 == closure_manifest().digest()
    assert result.expected_closure_sha256 == result.object_manifest_sha256
    assert result.digest() == result.policy_sha256
    assert len(result.decoder_spans) == 5
    assert len(result.indirect_site_rules) == 3
    assert result.allows_object_relative_target(ROOT_STARTUP, LIBC_START) is True
    assert result.allows_object_relative_target(ROOT_STARTUP, MAIN_TARGET) is False
    assert result.allows_object_relative_target(LIBC_MAIN_SITE, MAIN_TARGET) is True
    assert result.allows_object_relative_target(CANDIDATE_SITE, MAIN_TARGET) is True
    assert result.immutable_tool_provenance_bound is True
    assert result.selected_spans_only is True
    assert result.runtime_object_binding_required is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.policy_sha256 == result.policy_sha256


def test_policy_digest_is_deterministic_and_binds_each_authority_pin() -> None:
    first = policy()
    second = policy()
    changed_rules = list(rules())
    changed_rules[1] = _replace_rule(
        changed_rules[1],
        authority_source_sha256=digest("different-candidate-authority"),
    )
    changed = policy(indirect_site_rules=tuple(changed_rules))

    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.policy_sha256 == second.policy_sha256
    assert changed.policy_sha256 != first.policy_sha256


def test_external_mint_registry_rejects_full_field_policy_morph() -> None:
    source = policy()
    replacement = policy(
        object_policy_sha256=digest("replacement-object-policy"),
    )
    assert source.policy_sha256 != replacement.policy_sha256

    for definition in fields(source):
        object.__setattr__(
            source,
            definition.name,
            getattr(replacement, definition.name),
        )

    with pytest.raises(LiveDecoderError, match="provenance|stale"):
        source.canonical_bytes()


def test_candidate_indirect_site_without_independent_rule_rejects() -> None:
    with pytest.raises(LiveDecoderError, match="every decoded indirect"):
        policy(indirect_site_rules=(rules()[0], rules()[2]))

    changed = list(rules())
    changed[1] = _replace_rule(
        changed[1], authority_kind="independent_trusted"
    )
    with pytest.raises(LiveDecoderError, match="candidate indirect site"):
        policy(indirect_site_rules=tuple(changed))


def test_fixed_startup_and_libc_main_sites_are_separate_singletons() -> None:
    changed = list(rules())
    changed[0] = _replace_rule(changed[0], allowed_targets=(MAIN_TARGET,))
    with pytest.raises(LiveDecoderError, match="singleton __libc_start_main"):
        policy(indirect_site_rules=tuple(changed))

    changed = list(rules())
    changed[2] = _replace_rule(changed[2], allowed_targets=(LIBC_START,))
    with pytest.raises(LiveDecoderError, match="singleton main"):
        policy(indirect_site_rules=tuple(changed))


def test_per_site_authority_pins_cannot_be_reused_or_decoder_derived() -> None:
    original = rules()
    changed = list(rules())
    object.__setattr__(
        changed[1],
        "authority_pin_sha256",
        original[0].authority_pin_sha256,
    )
    with pytest.raises(LiveDecoderError, match="authority binding is stale"):
        policy(indirect_site_rules=tuple(changed))

    decoded = decoded_objects()
    changed = list(rules())
    changed[1] = _replace_rule(
        changed[1],
        authority_source_sha256=decoded[0].manifest_sha256,
    )
    with pytest.raises(
        LiveDecoderError, match="sources or pins are reused or decoder-derived"
    ):
        policy(decoded_objects=decoded, indirect_site_rules=tuple(changed))


def test_retarget_with_unchanged_authority_pin_rejects() -> None:
    changed = list(rules())
    object.__setattr__(changed[1], "allowed_targets", (LIBC_START,))

    with pytest.raises(LiveDecoderError, match="authority binding is stale"):
        policy(indirect_site_rules=tuple(changed))


def test_policy_rejects_wrong_object_identity_or_closure_pin() -> None:
    decoded = decoded_objects()
    bad_request = replace(decoded[0].request, canonical_path="/sbx/other")
    object.__setattr__(decoded[0], "request", bad_request)
    with pytest.raises((LiveDecoderError, runner.ToolRunnerError), match="stale|identity"):
        policy(decoded_objects=decoded)

    with pytest.raises(LiveDecoderError, match="closure"):
        policy(expected_closure_sha256=digest("wrong-closure"))


def test_runtime_binding_binds_object_seal_biases_and_absolute_rules() -> None:
    _manifest, object_seal = runtime_evidence()
    result = bind_live_decoder_runtime(policy(), object_seal)

    assert result.runtime_object_seal_sha256 == object_seal.digest()
    assert result.load_biases == ((0, 0), (1, LIBC_BIAS))
    assert result.absolute(ROOT_STARTUP) == 0x401000
    assert result.absolute(LIBC_START) == LIBC_BIAS + 0x1000
    assert result.allows_indirect_target(0x401000, LIBC_BIAS + 0x1000) is True
    assert result.allows_indirect_target(0x401000, 0x401020) is False
    assert result.runtime_object_seal_bound is True


def test_runtime_binding_exports_only_candidate_per_site_rules() -> None:
    manifest = candidate_manifest()
    graph = build_candidate_decoder_graph(manifest, decoded_objects()[0])
    _object_manifest, object_seal = runtime_evidence()
    result = bind_live_decoder_runtime(policy(candidate_graph=graph), object_seal)

    assert result.candidate_indirect_site_targets() == ((
        CANDIDATE_SITE.virtual_address,
        (MAIN_TARGET.virtual_address,),
    ),)
    assert result.load_biases_bound is True
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.seal_sha256 == hashlib.sha256(result.canonical_bytes()).hexdigest()
    assert result.digest() == result.seal_sha256


def test_runtime_binding_resolves_and_binds_every_complete_graph_node() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = bind_live_decoder_runtime(complete_policy(), object_seal)
    runtime_graph = result.complete_runtime_graph()

    assert result.complete_decoder_graph is True
    assert result.runtime_complete_graph_bound is True
    assert result.complete_graph_sha256 == result._policy.complete_graph_sha256
    assert result.runtime_graph_instruction_count == 8
    assert result.runtime_complete_graph_schema_version == 2
    assert result.runtime_complete_graph_backend == (
        "runtime-bound-complete-decoder-graph-x86_64-v2"
    )
    assert len(runtime_graph) == 8
    assert result.runtime_graph_sha256 is not None
    assert hashlib.sha256(result.canonical_bytes()).hexdigest() == (
        result.seal_sha256
    )

    by_location = {row.location: row for row in runtime_graph}
    root_jump = by_location[ObjectRelativeLocation(0, 0x401002)]
    root_call = by_location[ROOT_STARTUP]
    main_return = by_location[MAIN_TARGET]
    libc_call = by_location[LIBC_MAIN_SITE]
    assert root_call.stack_delta == -8
    assert main_return.stack_delta == 8
    assert root_jump.load_bias == 0
    assert root_jump.stack_delta == 0
    assert root_jump.runtime_address == 0x401002
    assert root_jump.direct_target_rip == 0x401020
    assert root_jump.fallthrough_rip is None
    assert libc_call.load_bias == LIBC_BIAS
    assert libc_call.runtime_address == LIBC_BIAS + 0x1020
    assert libc_call.fallthrough_rip == LIBC_BIAS + 0x1022


def test_runtime_block_index_groups_graph_without_redecoding() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    seal = bind_live_decoder_runtime(complete_policy(), object_seal)
    result = build_runtime_decoder_block_index(seal)

    assert result.schema_version == 1
    assert result.backend == "sealed-runtime-basic-block-index-x86_64-v1"
    assert result.decoder_seal_sha256 == seal.seal_sha256
    assert result.runtime_graph_sha256 == seal.runtime_graph_sha256
    assert len(result.instruction_table_sha256) == 64
    assert result.instruction_count == 8
    assert result.block_count == 7
    assert result.root_rips == (
        ROOT_STARTUP.virtual_address,
        CANDIDATE_SITE.virtual_address,
        LIBC_BIAS + LIBC_MAIN_SITE.virtual_address,
    )
    assert result.complete_runtime_graph_bound is True
    assert result.instruction_byte_checks_bound is True
    assert result.fixed_rsp_effects_bound is True
    assert result.typed_stack_effects_bound is False
    assert result.ordered_stack_effect_program_bound is False
    assert result.stack_effect_program_for(result.blocks[0]) is None
    assert result.index_sha256 == (
        "d2db6157bb43d9545587cb0a1cf04f5d43e9b847ae8e3d0d1109520cd807041a"
    )
    assert len(result.canonical_bytes()) == 4_897
    assert result.terminator_transitions_bound is True
    assert result.ordered_root_transform_bound is False
    assert result.live_collector_provenance_bound is False
    assert result.gap_free_history is False
    assert result.confinement_complete is False
    assert result.non_authoritative is True
    assert result.verifier_authority is False
    assert result.rollout_authority is False
    assert result.digest() == result.index_sha256

    root_call = result.block_at(ROOT_STARTUP.virtual_address)
    assert root_call is not None
    assert root_call.start_rip == ROOT_STARTUP.virtual_address
    assert root_call.end_rip == ROOT_STARTUP.virtual_address + 2
    assert root_call.terminator == "call_indirect"
    assert root_call.rsp_delta == -8
    assert root_call.fallthrough_rip == ROOT_STARTUP.virtual_address + 2
    assert root_call.direct_target_rip is None
    assert root_call.indirect_target_rips == (LIBC_BIAS + LIBC_START.virtual_address,)
    assert result.attests_live_bytes(root_call, b"\xff\xd0") is True
    assert result.attests_live_bytes(root_call, b"\xff\xe0") is False
    assert result.attests_live_bytes(root_call, bytearray(b"\xff\xd0")) is False

    libc_entry = result.block_at(LIBC_BIAS + LIBC_START.virtual_address)
    assert libc_entry is not None
    assert libc_entry.end_rip == LIBC_BIAS + LIBC_START.virtual_address + 2
    assert libc_entry.instruction_count == 2
    assert libc_entry.terminator == "ret"
    assert libc_entry.rsp_delta == 8
    assert result.attests_live_bytes(libc_entry, b"\x90\xc3") is True
    assert result.block_at(LIBC_BIAS + LIBC_START.virtual_address + 1) is None
    assert result.block_at(0) is None
    assert result.block_at(True) is None


def test_runtime_block_index_changes_with_aslr_and_rejects_graphless_seals(
) -> None:
    graph_policy = complete_policy()
    _manifest, first_object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    _manifest, second_object_seal = runtime_evidence(
        libc_bias=LIBC_BIAS + 0x2000,
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    _manifest, low_libc_object_seal = runtime_evidence(
        libc_bias=0x100000,
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    first = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(graph_policy, first_object_seal)
    )
    second = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(graph_policy, second_object_seal)
    )
    low_libc = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(graph_policy, low_libc_object_seal)
    )

    assert first.index_sha256 != second.index_sha256
    assert first.block_at(LIBC_BIAS + LIBC_START.virtual_address) is not None
    assert second.block_at(
        LIBC_BIAS + 0x2000 + LIBC_START.virtual_address
    ) is not None
    assert low_libc.instructions[0].runtime_address == (
        0x100000 + LIBC_START.virtual_address
    )
    assert low_libc.block_at(0x100000 + LIBC_START.virtual_address) is not None

    _manifest, legacy_object_seal = runtime_evidence()
    legacy = bind_live_decoder_runtime(policy(), legacy_object_seal)
    with pytest.raises(RuntimeBlockIndexError, match="complete decoder seal"):
        build_runtime_decoder_block_index(legacy)


def test_runtime_block_index_preserves_terminal_hlt() -> None:
    manifest = closure_manifest(TRAP_CLOSED_ROOT_BYTES, CLOSED_LIBC_BYTES)
    results = complete_decoded_objects(
        TRAP_CLOSED_ROOT_BYTES,
        (
            ExactSpan(0x401000, 0x401002),
            ExactSpan(0x401002, 0x401003),
            ExactSpan(0x401020, 0x401021),
            ExactSpan(0x401040, 0x401042),
        ),
    )
    candidate = build_candidate_decoder_graph(
        candidate_manifest(TRAP_CLOSED_ROOT_BYTES),
        results[0],
    )
    roots = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    source = digest("terminal-trap-block-index-source")
    graph = build_complete_decoder_graph(
        manifest,
        results,
        rules(),
        roots,
        root_authority_source_sha256=source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=source,
            root_entries=roots,
        ),
        candidate_graph=candidate,
    )
    graph_policy = policy(
        object_manifest=manifest,
        decoded_objects=results,
        candidate_graph=candidate,
        complete_graph=graph,
    )
    _runtime_manifest, object_seal = runtime_evidence(
        root_bytes=TRAP_CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(graph_policy, object_seal)
    )
    trap = result.block_at(0x401002)

    assert trap is not None
    assert trap.end_rip == 0x401003
    assert trap.terminator == "trap"
    assert trap.rsp_delta == 0
    assert trap.fallthrough_rip is None
    assert trap.direct_target_rip is None
    assert trap.indirect_target_rips == ()
    assert result.attests_live_bytes(trap, b"\xf4") is True


def test_runtime_block_index_rejects_drift_and_aggregate_overflow() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(complete_policy(), object_seal)
    )
    object.__setattr__(result, "index_sha256", digest("stale-index"))
    with pytest.raises(RuntimeBlockIndexError, match="binding is stale"):
        result.canonical_bytes()

    first = live_decoder.RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 1),
        1,
        (1 << 63) - 1,
        0,
        1,
        "none",
        2,
        None,
        hashlib.sha256(b"\x90").hexdigest(),
    )
    second = live_decoder.RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 2),
        1,
        1,
        0,
        2,
        "ret",
        None,
        None,
        hashlib.sha256(b"\xc3").hexdigest(),
    )
    with pytest.raises(RuntimeBlockIndexError, match="aggregate RSP delta"):
        block_index._derive_runtime_block_rows((first, second), (1,), ())


def test_runtime_block_index_rejects_polymorphic_rows_and_oversized_blocks(
) -> None:
    class ConfusedInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = build_runtime_decoder_block_index(
        bind_live_decoder_runtime(complete_policy(), object_seal)
    )
    object.__setattr__(result.blocks[0], "rsp_delta", ConfusedInt(0))
    with pytest.raises(RuntimeBlockIndexError, match="runtime block is stale"):
        result.canonical_bytes()

    instructions = []
    start = 0x1000
    count = block_index.MAX_BLOCK_BYTES // 15 + 2
    for index in range(count):
        address = start + index * 15
        terminal = index == count - 1
        instructions.append(live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, address),
            15,
            0,
            0,
            address,
            "ret" if terminal else "none",
            None if terminal else address + 15,
            None,
            digest(f"oversized-block-{index}"),
        ))
    with pytest.raises(RuntimeBlockIndexError, match="hard capacity"):
        block_index._derive_runtime_block_rows(
            tuple(instructions),
            (start,),
            (),
        )


def test_runtime_block_index_deadline_and_exact_input_shapes_fail_closed() -> None:
    with pytest.raises(RuntimeBlockIndexError, match="inputs are malformed"):
        block_index._derive_runtime_block_rows((), (1,), ())
    with pytest.raises(RuntimeBlockIndexError, match="inputs are malformed"):
        block_index._derive_runtime_block_rows(
            (object(),),  # type: ignore[arg-type]
            (1,),
            (),
        )

    instruction = live_decoder.RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 1),
        1,
        0,
        0,
        1,
        "ret",
        None,
        None,
        hashlib.sha256(b"\xc3").hexdigest(),
    )
    with pytest.raises(RuntimeBlockIndexError, match="deadline expired"):
        block_index._derive_runtime_block_rows(
            (instruction,),
            (1,),
            (),
            deadline_monotonic=0,
        )


def test_runtime_block_rows_share_suffixes_and_bind_conditional_syscall() -> None:
    rows = (
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 1),
            1,
            1,
            0,
            1,
            "none",
            2,
            None,
            digest("block-index-none"),
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 2),
            1,
            2,
            0,
            2,
            "conditional",
            3,
            4,
            digest("block-index-conditional"),
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 3),
            1,
            8,
            0,
            3,
            "ret",
            None,
            None,
            digest("block-index-ret"),
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 4),
            1,
            0,
            0,
            4,
            "syscall",
            5,
            None,
            digest("block-index-syscall"),
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 5),
            1,
            0,
            0,
            5,
            "trap",
            None,
            None,
            digest("block-index-trap"),
        ),
    )
    (
        instructions,
        effects,
        blocks,
        instruction_table_sha256,
        stack_effect_table_sha256,
    ) = (
        block_index._derive_runtime_block_rows(
            rows,
            (1, 2),
            (),
        )
    )
    by_start = {block.start_rip: block for block in blocks}

    assert len(instructions) == 5
    assert effects == ()
    assert len(instruction_table_sha256) == 64
    assert len(stack_effect_table_sha256) == 64
    assert len(blocks) == 5
    assert sum(block.instruction_count for block in blocks) == 6
    assert by_start[1].instruction_count == 2
    assert by_start[1].rsp_delta == 3
    assert by_start[1].terminator == "conditional"
    assert by_start[1].fallthrough_rip == 3
    assert by_start[1].direct_target_rip == 4
    assert by_start[2].first_instruction_index == 1
    assert by_start[4].terminator == "syscall"
    assert by_start[4].fallthrough_rip == 5
    assert by_start[5].terminator == "trap"


def test_runtime_block_program_retains_ssp_order_without_losing_rsp_delta(
) -> None:
    rows = (
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 1),
            4,
            None,
            0,
            1,
            "none",
            5,
            None,
            digest("block-index-ssp"),
            None,
            ExactSspTransform("increment_register", "rax"),
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 5),
            1,
            8,
            0,
            5,
            "ret",
            None,
            None,
            digest("block-index-ssp-ret"),
        ),
    )
    instructions, effects, blocks, _instruction_digest, effect_digest = (
        block_index._derive_runtime_block_rows(rows, (1,), ())
    )

    assert len(instructions) == len(effects) == 2
    assert effects[0].ssp_transform == ExactSspTransform(
        "increment_register", "rax"
    )
    assert effects[1].stack_delta == 8
    assert blocks[0].rsp_delta == 8
    assert blocks[0].stack_effect_program_sha256 == (
        block_index._stack_effect_check_digest(effect_digest, 0, 2)
    )


def test_runtime_complete_graph_digest_changes_with_aslr() -> None:
    graph_policy = complete_policy()
    _manifest, first_object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    _manifest, second_object_seal = runtime_evidence(
        libc_bias=LIBC_BIAS + 0x2000,
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    first = bind_live_decoder_runtime(graph_policy, first_object_seal)
    second = bind_live_decoder_runtime(graph_policy, second_object_seal)

    assert first.runtime_graph_sha256 != second.runtime_graph_sha256
    first_libc = {
        row.location: row for row in first.complete_runtime_graph()
    }[LIBC_MAIN_SITE]
    second_libc = {
        row.location: row for row in second.complete_runtime_graph()
    }[LIBC_MAIN_SITE]
    assert first_libc.runtime_address + 0x2000 == second_libc.runtime_address


def test_runtime_complete_graph_digest_retains_v2_byte_compatibility() -> None:
    shared_digest = digest("x")
    instructions = (
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(0, 1),
            2,
            -8,
            0x1000,
            0x1001,
            "call_direct",
            0x1003,
            0x2000,
            shared_digest,
        ),
        live_decoder.RuntimeDecoderInstruction(
            ObjectRelativeLocation(1, 2),
            1,
            8,
            0x2000,
            0x2002,
            "ret",
            None,
            None,
            shared_digest,
        ),
    )

    assert live_decoder._runtime_graph_digest(
        policy_sha256=shared_digest,
        runtime_object_seal_sha256=shared_digest,
        complete_graph_sha256=shared_digest,
        instructions=instructions,
    ) == "94d29a15cb1161df9a966355ad1cdc7a9b43d1c94e18d6b9685ccd3259d74d21"


def test_runtime_complete_graph_digest_streams_instruction_payloads() -> None:
    class TrackedPayload(dict[str, object]):
        live = 0
        peak = 0

        def __init__(self, values: dict[str, object]) -> None:
            super().__init__(values)
            type(self).live += 1
            type(self).peak = max(type(self).peak, type(self).live)

        def __del__(self) -> None:
            type(self).live -= 1

    class TrackedInstruction:
        rsp_transform = None
        ssp_transform = None

        def canonical_payload(self) -> dict[str, object]:
            return TrackedPayload({
                "byte_digest": digest("streamed-row"),
                "direct_target_rip": None,
                "fallthrough_rip": 2,
                "load_bias": 0,
                "location": [0, 1],
                "runtime_address": 1,
                "runtime_end": 2,
                "size": 1,
                "stack_delta": 0,
                "terminator": "none",
            })

    shared_digest = digest("streamed-graph")
    instruction = TrackedInstruction()
    live_decoder._runtime_graph_digest(
        policy_sha256=shared_digest,
        runtime_object_seal_sha256=shared_digest,
        complete_graph_sha256=shared_digest,
        instructions=(instruction,) * 4_096,  # type: ignore[arg-type]
    )

    assert TrackedPayload.peak == 1
    assert TrackedPayload.live == 0


def test_runtime_complete_graph_digest_checks_deadline_in_small_batches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class CountedInstruction:
        payload_count = 0
        rsp_transform = None
        ssp_transform = None

        def canonical_payload(self) -> dict[str, object]:
            type(self).payload_count += 1
            return {
                "byte_digest": digest("deadline-row"),
                "direct_target_rip": None,
                "fallthrough_rip": 2,
                "load_bias": 0,
                "location": [0, 1],
                "runtime_address": 1,
                "runtime_end": 2,
                "size": 1,
                "stack_delta": 0,
                "terminator": "none",
            }

    calls = 0

    def advancing_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls <= 2 else 2.0

    monkeypatch.setattr(live_decoder.time, "monotonic", advancing_monotonic)
    shared_digest = digest("deadline-graph")
    instruction = CountedInstruction()
    with pytest.raises(
        LiveDecoderError,
        match="deadline expired during runtime graph digest construction",
    ):
        live_decoder._runtime_graph_digest(
            policy_sha256=shared_digest,
            runtime_object_seal_sha256=shared_digest,
            complete_graph_sha256=shared_digest,
            instructions=(instruction,) * 100,  # type: ignore[arg-type]
            deadline_monotonic=1.0,
        )

    assert CountedInstruction.payload_count == 32
    assert calls == 3


def test_runtime_complete_graph_digest_retains_aggregate_byte_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shared_digest = digest("capacity-graph")
    instruction = live_decoder.RuntimeDecoderInstruction(
        ObjectRelativeLocation(0, 1),
        1,
        0,
        0,
        1,
        "none",
        2,
        None,
        digest("capacity-row"),
    )
    monkeypatch.setattr(live_decoder, "MAX_POLICY_BYTES", 1_024)

    with pytest.raises(
        LiveDecoderError,
        match="runtime complete decoder graph exceeds hard byte capacity",
    ):
        live_decoder._runtime_graph_digest(
            policy_sha256=shared_digest,
            runtime_object_seal_sha256=shared_digest,
            complete_graph_sha256=shared_digest,
            instructions=(instruction,) * 10,
        )


def test_runtime_graph_span_grouping_honors_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    graph_policy = complete_policy()
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    span = live_decoder.RuntimeDecoderSpan(
        0,
        0x401000,
        0x401100,
        0,
        0x401000,
        0x401100,
        digest("grouped-span"),
        digest("grouped-manifest"),
    )
    monkeypatch.setattr(
        CompleteDecoderGraph,
        "_validated_instructions",
        lambda _self, _deadline=None: (),
    )
    calls = 0

    def advancing_monotonic() -> float:
        nonlocal calls
        calls += 1
        return 0.0 if calls == 1 else 2.0

    monkeypatch.setattr(live_decoder.time, "monotonic", advancing_monotonic)
    with pytest.raises(
        LiveDecoderError,
        match="deadline expired during runtime graph span grouping",
    ):
        live_decoder._runtime_graph_instructions(
            graph_policy,
            object_seal,
            (span,) * 128,
            deadline_monotonic=1.0,
        )
    assert calls == 2


def test_runtime_graph_equality_honors_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    seal = bind_live_decoder_runtime(complete_policy(), object_seal)
    rebuilt = (seal._runtime_graph_instructions[0],) * 1_024
    object.__setattr__(seal, "_runtime_graph_instructions", rebuilt)
    object.__setattr__(seal, "runtime_graph_instruction_count", len(rebuilt))
    monkeypatch.setattr(
        live_decoder.LiveDecoderPolicy,
        "canonical_bytes",
        lambda _self, _deadline=None: b"",
    )
    monkeypatch.setattr(
        type(object_seal),
        "canonical_bytes",
        lambda _self: b"",
    )
    monkeypatch.setattr(
        live_decoder,
        "_validate_runtime_binding",
        lambda *_args, **_kwargs: seal.runtime_spans,
    )
    monkeypatch.setattr(
        live_decoder,
        "_runtime_graph_instructions",
        lambda *_args, **_kwargs: rebuilt,
    )
    monkeypatch.setattr(
        live_decoder,
        "_runtime_graph_digest",
        lambda **_kwargs: seal.runtime_graph_sha256,
    )
    observed_stages: list[str] = []

    def fail_during_equality(_deadline: float | None, stage: str) -> None:
        observed_stages.append(stage)
        if stage == "during runtime graph equality validation":
            raise LiveDecoderError("deadline expired during runtime graph equality")

    monkeypatch.setattr(live_decoder, "_check_deadline", fail_during_equality)
    with pytest.raises(
        LiveDecoderError,
        match="deadline expired during runtime graph equality",
    ):
        seal.canonical_bytes(deadline_monotonic=1.0)
    assert "before runtime graph equality validation" in observed_stages


def test_runtime_complete_graph_rejects_stale_private_or_public_binding() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    stale_public = bind_live_decoder_runtime(complete_policy(), object_seal)
    object.__setattr__(stale_public, "runtime_graph_sha256", digest("stale"))
    with pytest.raises(LiveDecoderError, match="runtime binding is stale"):
        stale_public.canonical_bytes()

    stale_private = bind_live_decoder_runtime(complete_policy(), object_seal)
    first = stale_private._runtime_graph_instructions[0]
    object.__setattr__(
        stale_private,
        "_runtime_graph_instructions",
        (replace(first, byte_digest=digest("stale-node")),)
        + stale_private._runtime_graph_instructions[1:],
    )
    with pytest.raises(LiveDecoderError, match="runtime binding is stale"):
        stale_private.canonical_bytes()


def test_runtime_complete_graph_rejects_polymorphic_private_field() -> None:
    class ConfusedInt(int):
        def __eq__(self, _other: object) -> bool:
            return True

        def __ne__(self, _other: object) -> bool:
            return False

    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = bind_live_decoder_runtime(complete_policy(), object_seal)
    object.__setattr__(
        result._runtime_graph_instructions[0],
        "runtime_address",
        ConfusedInt(0x501000),
    )

    with pytest.raises(
        LiveDecoderError,
        match="private runtime graph is stale",
    ):
        result.canonical_bytes()


def test_runtime_complete_graph_rejects_unbounded_private_stack_delta() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = bind_live_decoder_runtime(complete_policy(), object_seal)
    object.__setattr__(result._runtime_graph_instructions[0], "stack_delta", 1 << 63)

    with pytest.raises(
        LiveDecoderError,
        match="private runtime graph is stale",
    ):
        result.canonical_bytes()


def test_runtime_complete_graph_preflights_private_tuple_capacity() -> None:
    _manifest, object_seal = runtime_evidence(
        root_bytes=CLOSED_ROOT_BYTES,
        libc_bytes=CLOSED_LIBC_BYTES,
    )
    result = bind_live_decoder_runtime(complete_policy(), object_seal)
    repeated = (
        result._runtime_graph_instructions
        * (live_decoder.MAX_DECODED_INSTRUCTIONS // 8 + 1)
    )
    object.__setattr__(result, "_runtime_graph_instructions", repeated)
    object.__setattr__(result, "runtime_graph_instruction_count", len(repeated))

    with pytest.raises(LiveDecoderError, match="exceeds its exact capacity"):
        result.canonical_bytes()


def test_graphless_runtime_seal_preserves_bytes_and_refuses_complete_view() -> None:
    _manifest, object_seal = runtime_evidence()
    legacy = bind_live_decoder_runtime(policy(), object_seal)
    candidate = build_candidate_decoder_graph(
        candidate_manifest(),
        decoded_objects()[0],
    )
    candidate_bound = bind_live_decoder_runtime(
        policy(candidate_graph=candidate),
        object_seal,
    )

    assert hashlib.sha256(legacy.canonical_bytes()).hexdigest() == (
        "e63c305a1180805733f421ca29d2127e6a1130a3429fa4384d15ee26ec76d14b"
    )
    assert hashlib.sha256(candidate_bound.canonical_bytes()).hexdigest() == (
        "4bec9d899d2de2b3d90b349fa00d24ed5a6212e333f7928f1b2e138d08b5e66e"
    )
    with pytest.raises(LiveDecoderError, match="complete runtime graph is not bound"):
        legacy.complete_runtime_graph()


def test_runtime_binding_changes_with_aslr_and_rejects_legacy_snapshot_seal() -> None:
    _manifest, first_object_seal = runtime_evidence()
    _manifest, second_object_seal = runtime_evidence(libc_bias=LIBC_BIAS + 0x2000)
    first = bind_live_decoder_runtime(policy(), first_object_seal)
    second = bind_live_decoder_runtime(policy(), second_object_seal)

    assert first.seal_sha256 != second.seal_sha256
    assert first.absolute(LIBC_MAIN_SITE) + 0x2000 == second.absolute(
        LIBC_MAIN_SITE
    )

    _manifest, legacy = runtime_evidence(snapshot=False)
    with pytest.raises(LiveDecoderError, match="snapshot binding"):
        bind_live_decoder_runtime(policy(), legacy)


def test_external_mint_registry_rejects_full_field_seal_morph() -> None:
    _manifest, first_object_seal = runtime_evidence()
    _manifest, second_object_seal = runtime_evidence(
        libc_bias=LIBC_BIAS + 0x2000,
    )
    source = bind_live_decoder_runtime(policy(), first_object_seal)
    replacement = bind_live_decoder_runtime(policy(), second_object_seal)
    assert source.seal_sha256 != replacement.seal_sha256

    for definition in fields(source):
        object.__setattr__(
            source,
            definition.name,
            getattr(replacement, definition.name),
        )

    with pytest.raises(LiveDecoderError, match="provenance|stale"):
        source.canonical_bytes()


def test_runtime_binding_rejects_post_mint_object_seal_drift() -> None:
    _manifest, object_seal = runtime_evidence()
    object.__setattr__(object_seal, "load_biases", ((0, 0), (1, LIBC_BIAS + 1)))

    with pytest.raises((LiveDecoderError, ValueError), match="seal|bias"):
        bind_live_decoder_runtime(policy(), object_seal)


def test_complete_graph_inventory_ready_is_canonical_and_returns_exact_graph(
) -> None:
    first = complete_graph_inventory()
    second = complete_graph_inventory()
    graph = first.require_complete_graph()
    root_entries = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    root_source = digest("complete-graph-inventory-root-source")
    independently_built = complete_graph(
        root_authority_source_sha256=root_source,
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=root_source,
            root_entries=root_entries,
        ),
    )

    assert first.complete_decoder_graph_bound is True
    assert first.complete_graph_sha256 == graph.graph_sha256
    assert graph.graph_sha256 == independently_built.graph_sha256
    assert first.canonical_bytes() == second.canonical_bytes()
    assert first.digest() == second.digest()
    assert first.digest() == hashlib.sha256(first.canonical_bytes()).hexdigest()
    assert all(
        not value
        for value in (
            first.missing_closure_object_indexes,
            first.missing_root_entries,
            first.missing_indirect_rule_sites,
            first.extra_indirect_rule_sites,
            first.wrong_terminator_indirect_rule_sites,
            first.indirect_targets_not_decoded_entries,
            first.missing_direct_successors,
            first.missing_fallthrough_successors,
            first.unreachable_decoded_instructions,
        )
    )
    payload = first.canonical_payload()
    assert payload["complete_decoder_graph_bound"] is True
    assert payload["non_authoritative"] is True
    assert payload["execution_history_bound"] is False
    assert payload["live_collector_provenance_bound"] is False
    assert payload["confinement_complete"] is False
    assert payload["verifier_authority"] is False
    assert payload["rollout_authority"] is False
    assert payload["test_evolution_authority"] is False


def test_complete_graph_inventory_reports_object_root_and_rule_site_gaps() -> None:
    missing_object = complete_graph_inventory(
        decoded_objects=complete_decoded_objects()[:1],
        candidate_graph=None,
    )
    missing_root = complete_graph_inventory(
        root_entries=(ROOT_STARTUP,),
    )
    missing_rule = complete_graph_inventory(
        indirect_site_rules=tuple(
            rule for rule in rules() if rule.site != CANDIDATE_SITE
        ),
    )
    extra_site = ObjectRelativeLocation(0, 0x401002)
    extra_rule = complete_graph_inventory(
        indirect_site_rules=tuple(
            sorted(
                rules()
                + (
                    _rule(
                        extra_site,
                        "jump_indirect",
                        (MAIN_TARGET,),
                        "independent_candidate",
                        "inventory-extra-rule",
                    ),
                )
            )
        ),
        candidate_graph=None,
    )
    changed = list(rules())
    changed[1] = _replace_rule(changed[1], terminator="call_indirect")
    wrong_terminator = complete_graph_inventory(
        indirect_site_rules=tuple(changed),
    )

    assert missing_object.missing_closure_object_indexes == (1,)
    assert CANDIDATE_SITE in missing_root.unreachable_decoded_instructions
    assert missing_rule.missing_indirect_rule_sites == (CANDIDATE_SITE,)
    assert extra_rule.extra_indirect_rule_sites == (extra_site,)
    assert wrong_terminator.wrong_terminator_indirect_rule_sites == (
        (CANDIDATE_SITE, "call_indirect", "jump_indirect"),
    )
    for inventory in (
        missing_object,
        missing_root,
        missing_rule,
        extra_rule,
        wrong_terminator,
    ):
        assert inventory.complete_decoder_graph_bound is False
        assert inventory.complete_graph_sha256 is None
        with pytest.raises(LiveDecoderError, match="unresolved gaps"):
            inventory.require_complete_graph()


def test_complete_graph_inventory_reports_target_and_successor_gaps() -> None:
    def without_root_span(address: int):
        results = list(complete_decoded_objects())
        source = results[0]
        decoded_spans = tuple(
            span
            for span in source.manifest.decoded_spans
            if span.span.start_virtual_address != address
        )
        request = ImmutableObjectDecodeRequest(
            source.request.object_index,
            source.request.canonical_path,
            source.request.elf_sha256,
            source.request.elf_type,
            tuple(span.span for span in decoded_spans),
        )
        manifest = ExactSpanManifest(
            source.manifest.image_sha256,
            source.manifest.tool_versions,
            source.manifest.elf_sha256,
            source.manifest.elf_type,
            source.manifest.executable_segments,
            decoded_spans,
        )
        results[0] = runner.ImmutableObjectDecodeResult(
            runner._DECODE_RESULT_TOKEN,
            request,
            manifest,
        )
        return tuple(results)

    changed = list(rules())
    missing_target = ObjectRelativeLocation(0, 0x401003)
    changed[1] = _replace_rule(changed[1], allowed_targets=(missing_target,))
    bad_target = complete_graph_inventory(
        indirect_site_rules=tuple(changed),
        candidate_graph=None,
    )
    no_direct_target = complete_graph_inventory(
        decoded_objects=without_root_span(MAIN_TARGET.virtual_address),
        candidate_graph=None,
    )
    no_fallthrough = complete_graph_inventory(
        decoded_objects=without_root_span(0x401002),
        candidate_graph=None,
    )

    assert bad_target.indirect_targets_not_decoded_entries == (
        (CANDIDATE_SITE, missing_target),
    )
    assert (ObjectRelativeLocation(0, 0x401002), MAIN_TARGET) in (
        no_direct_target.missing_direct_successors
    )
    assert (ROOT_STARTUP, ObjectRelativeLocation(0, 0x401002)) in (
        no_fallthrough.missing_fallthrough_successors
    )


def test_complete_graph_inventory_rejects_candidate_and_coverage_authority(
) -> None:
    mismatched_candidate = build_candidate_decoder_graph(
        candidate_manifest(),
        decoded_objects()[0],
    )
    with pytest.raises(LiveDecoderError, match="exact candidate graph"):
        complete_graph_inventory(candidate_graph=mismatched_candidate)

    coverage_source = digest("coverage-graph")
    root_entries = tuple(sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE)))
    with pytest.raises(LiveDecoderError, match="decoder-derived or reused"):
        complete_graph_inventory(
            root_authority_source_sha256=coverage_source,
            root_authority_sha256=derive_complete_graph_root_authority_pin(
                authority_source_sha256=coverage_source,
                root_entries=root_entries,
            ),
        )
    coverage_rules = list(rules())
    coverage_rules[0] = _replace_rule(
        coverage_rules[0], authority_source_sha256=digest("coverage-carrier")
    )
    with pytest.raises(LiveDecoderError, match="decoder-derived or reused"):
        complete_graph_inventory(indirect_site_rules=tuple(coverage_rules))


def test_complete_graph_inventory_rejects_mutation_wrong_types_caps_and_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    inventory = complete_graph_inventory()
    object.__setattr__(inventory, "complete_decoder_graph_bound", False)
    with pytest.raises(LiveDecoderError, match="binding is stale"):
        inventory.canonical_bytes()
    with pytest.raises(TypeError, match="builder-minted"):
        CompleteGraphInputInventory(
            object(),
            payload={},
            inventory_sha256="",
            sources=(),
            complete_graph=None,
        )
    with pytest.raises(LiveDecoderError, match="roots are not canonical"):
        complete_graph_inventory(
            root_entries=[ROOT_STARTUP],
            root_authority_sha256=digest("malformed-root-pin"),
        )
    with pytest.raises(LiveDecoderError, match="deadline"):
        complete_graph_inventory(deadline_monotonic=0.0)

    monkeypatch.setattr(live_decoder, "MAX_DECODED_INSTRUCTIONS", 1)
    with pytest.raises(LiveDecoderError, match="capacity"):
        complete_graph_inventory(candidate_graph=None)


def test_complete_graph_inventory_accepts_empty_inputs_as_explicit_gaps() -> None:
    results = complete_decoded_objects()
    candidate = build_candidate_decoder_graph(
        candidate_manifest(CLOSED_ROOT_BYTES), results[0]
    )
    empty = complete_graph_inventory(
        decoded_objects=(),
        indirect_site_rules=(),
        candidate_graph=candidate,
    )
    missing_rules = complete_graph_inventory(
        indirect_site_rules=(),
        candidate_graph=None,
    )

    assert empty.missing_closure_object_indexes == (0, 1)
    assert empty.missing_root_entries == tuple(
        sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))
    )
    assert empty.candidate_graph_sha256 == candidate.graph_sha256
    assert empty.complete_graph_sha256 is None
    assert missing_rules.missing_indirect_rule_sites == tuple(
        sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))
    )


def test_complete_graph_inventory_binds_gapped_candidate_and_rule_inputs() -> None:
    results = complete_decoded_objects()
    closed_candidate = build_candidate_decoder_graph(
        candidate_manifest(CLOSED_ROOT_BYTES), results[0]
    )
    legacy_results = decoded_objects()
    legacy_candidate = build_candidate_decoder_graph(
        candidate_manifest(), legacy_results[0]
    )
    first = complete_graph_inventory(
        decoded_objects=(),
        candidate_graph=closed_candidate,
    )
    second = complete_graph_inventory(
        decoded_objects=(),
        candidate_graph=legacy_candidate,
    )
    changed_rules = list(rules())
    changed_rules[0] = _replace_rule(
        changed_rules[0], authority_source_sha256=digest("other-rule-source")
    )
    third = complete_graph_inventory(
        decoded_objects=(),
        indirect_site_rules=tuple(changed_rules),
        candidate_graph=closed_candidate,
    )

    assert first.candidate_graph_sha256 != second.candidate_graph_sha256
    assert first.inventory_sha256 != second.inventory_sha256
    assert first.indirect_site_rule_sha256s != third.indirect_site_rule_sha256s
    assert first.inventory_sha256 != third.inventory_sha256


def test_complete_graph_inventory_rejects_empty_or_malformed_forbidden_sources(
) -> None:
    with pytest.raises(LiveDecoderError, match="forbidden authority"):
        complete_graph_inventory(forbidden_authority_source_sha256s=())
    with pytest.raises(LiveDecoderError, match="forbidden authority"):
        complete_graph_inventory(
            forbidden_authority_source_sha256s=(digest("coverage-graph"), 1)
        )


@pytest.mark.parametrize(
    ("name", "value"),
    (
        ("schema_version", True),
        ("complete_decoder_graph_bound", 1),
        ("execution_history_bound", 0),
        ("missing_closure_object_indexes", (True,)),
        ("forbidden_authority_source_sha256s", [digest("coverage-graph")]),
    ),
)
def test_complete_graph_inventory_rejects_public_exact_type_drift(
    name: str,
    value: object,
) -> None:
    inventory = complete_graph_inventory()
    object.__setattr__(inventory, name, value)
    with pytest.raises(LiveDecoderError, match="provenance is stale"):
        inventory.canonical_payload()


def test_complete_graph_inventory_external_mint_rejects_full_field_morph() -> None:
    source = complete_graph_inventory()
    replacement = complete_graph_inventory(
        root_authority_source_sha256=digest("replacement-inventory-root"),
        root_authority_sha256=derive_complete_graph_root_authority_pin(
            authority_source_sha256=digest("replacement-inventory-root"),
            root_entries=tuple(
                sorted((ROOT_STARTUP, CANDIDATE_SITE, LIBC_MAIN_SITE))
            ),
        ),
    )
    for definition in fields(source):
        object.__setattr__(
            source,
            definition.name,
            getattr(replacement, definition.name),
        )

    with pytest.raises(LiveDecoderError, match="provenance is stale"):
        source.canonical_payload()


def test_complete_graph_inventory_rejects_retained_graph_mutation() -> None:
    inventory = complete_graph_inventory()
    graph = inventory._complete_graph
    assert type(graph) is CompleteDecoderGraph
    object.__setattr__(graph, "graph_sha256", digest("mutated-retained-graph"))

    with pytest.raises(LiveDecoderError, match="complete graph"):
        inventory.require_complete_graph()


def test_complete_graph_inventory_mints_graph_only_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = live_decoder.build_complete_decoder_graph
    calls = 0

    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(live_decoder, "build_complete_decoder_graph", counted)
    inventory = complete_graph_inventory()
    inventory.canonical_payload()
    inventory.require_complete_graph()

    assert calls == 1
