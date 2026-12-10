"""Contracts for held-final-ELF GNU metadata capture."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time

import pytest

from src.verification import forward_edge_tool_runner as runner
from src.verification.forward_edge_disassembly import ExactSpan, ToolVersions
from src.verification.forward_edge_tool_runner import (
    CommandResult,
    ConfinementSymbolRequirement,
    DirectCallRequirement,
    IncompleteExactSpanError,
    ImmutableDockerToolSession,
    ImmutableObjectDecodeRequest,
    ImmutableObjectDecodeSnapshot,
    RunnerContract,
    ToolRunnerError,
    decode_immutable_object_spans,
    hold_final_elf_manifest,
)


IMAGE = "sha256:" + "7" * 64
LIVE_IMAGE = (
    "sha256:7f3b7743ecfe5b5ccdc1c7490ddc40b3547f7a230d5a3ad5e68a7f53c6ed79db"
)
TOOLS = ToolVersions(
    readelf="GNU readelf (GNU Binutils for Ubuntu) 2.42",
    objdump="GNU objdump (GNU Binutils for Ubuntu) 2.42",
    nm="GNU nm (GNU Binutils for Ubuntu) 2.42",
)
READELF = """
ELF Header:
  Class:                             ELF64
  Data:                              2's complement, little endian
  Type:                              EXEC (Executable file)
  Machine:                           Advanced Micro Devices X86-64
Elf file type is EXEC (Executable file)
Program Headers:
  Type           Offset   VirtAddr           PhysAddr           FileSiz  MemSiz   Flg Align
  LOAD           0x001000 0x0000000000401000 0x0000000000401000 0x000100 0x000100 R E 0x1000
"""
NM = """
0000000000401000 000000000000000b T wrapper
0000000000401020 0000000000000004 T target
0000000000401040 000000000000000b T main
"""
OBJDUMP = """
0000000000401000 <wrapper>:
  401000: 55                            push   rbp
  401001: 48 89 e5                      mov    rbp,rsp
  401004: e8 17 00 00 00                call   401020 <target>
  401009: 5d                            pop    rbp
  40100a: c3                            ret
0000000000401020 <target>:
  401020: 8d 47 01                      lea    eax,[rdi+0x1]
  401023: c3                            ret
0000000000401040 <main>:
  401040: 55                            push   rbp
  401041: 48 89 e5                      mov    rbp,rsp
  401044: e8 b7 ff ff ff                call   401000 <wrapper>
  401049: 5d                            pop    rbp
  40104a: c3                            ret
"""
CONFINEMENT_READELF = READELF.replace(
    "  LOAD           0x001000 0x0000000000401000 0x0000000000401000 0x000100 0x000100 R E 0x1000\n",
    "  LOAD           0x001000 0x0000000000401000 0x0000000000401000 0x000100 0x000100 R E 0x1000\n"
    "  LOAD           0x002000 0x0000000000402000 0x0000000000402000 0x000100 0x000100 R   0x1000\n",
) + """
Section Headers:
  [Nr] Name              Type            Address          Off    Size   ES Flg Lk Inf Al
  [ 1] .text             PROGBITS        0000000000401000 001000 000100 00  AX  0   0  1
  [ 2] .rodata           PROGBITS        0000000000402000 002000 000100 00   A  0   0  8
Symbol table '.symtab' contains 4 entries:
   Num:    Value          Size Type    Bind   Vis      Ndx Name
     1: 0000000000401080     2 FUNC    GLOBAL DEFAULT    1 cmodels_phase1d5_syscall_gadget
     2: 0000000000402000     8 OBJECT  GLOBAL DEFAULT    2 cmodels_phase1d5_kill_filter
     3: 0000000000402010    16 OBJECT  GLOBAL DEFAULT    2 cmodels_phase1d5_kill_fprog
There are no relocations in this file.
"""
CONFINEMENT_NM = NM + """
0000000000401080 0000000000000002 T cmodels_phase1d5_syscall_gadget
0000000000402000 0000000000000008 R cmodels_phase1d5_kill_filter
0000000000402010 0000000000000010 R cmodels_phase1d5_kill_fprog
"""


def version_batch(*, readelf: str = TOOLS.readelf) -> bytes:
    return (
        "__CMODELS_READELF__\n"
        f"{readelf}\nlicense\n"
        "__CMODELS_OBJDUMP__\n"
        f"{TOOLS.objdump}\nlicense\n"
        "__CMODELS_NM__\n"
        f"{TOOLS.nm}\nlicense\n"
        "__CMODELS_VERSIONS_END__\n"
    ).encode()


def make_elf() -> bytes:
    data = bytearray(0x1100)
    data[:4] = b"\x7fELF"
    data[4:7] = bytes((2, 1, 1))
    data[16:20] = bytes((2, 0, 62, 0))
    struct.pack_into("<Q", data, 32, 64)
    struct.pack_into("<HHH", data, 52, 64, 56, 1)
    struct.pack_into(
        "<IIQQQQQQ",
        data,
        64,
        1,
        5,
        0x1000,
        0x401000,
        0x401000,
        0x100,
        0x100,
        0x1000,
    )
    for address, raw in (
        (0x401000, b"\x55"),
        (0x401001, b"\x48\x89\xe5"),
        (0x401004, b"\xe8\x17\x00\x00\x00"),
        (0x401009, b"\x5d"),
        (0x40100A, b"\xc3"),
        (0x401020, b"\x8d\x47\x01"),
        (0x401023, b"\xc3"),
        (0x401040, b"\x55"),
        (0x401041, b"\x48\x89\xe5"),
        (0x401044, b"\xe8\xb7\xff\xff\xff"),
        (0x401049, b"\x5d"),
        (0x40104A, b"\xc3"),
    ):
        offset = 0x1000 + address - 0x401000
        data[offset:offset + len(raw)] = raw
    return bytes(data)


@pytest.mark.parametrize(
    "overrides",
    (
        {"returncode": True},
        {"returncode": "0"},
        {"stdout": bytearray()},
        {"stderr": memoryview(b"")},
        {"timed_out": 0},
        {"oversized": 1},
        {"transport_error": None},
    ),
)
def test_command_result_rejects_nonexact_transport_types(
    overrides: dict[str, object],
) -> None:
    values: dict[str, object] = {
        "returncode": 0,
        "stdout": b"",
        "stderr": b"",
        "timed_out": False,
        "oversized": False,
        "transport_error": False,
    }
    values.update(overrides)

    with pytest.raises(TypeError):
        CommandResult(**values)  # type: ignore[arg-type]


def test_command_result_rejects_clean_missing_status() -> None:
    with pytest.raises(ValueError, match="missing returncode"):
        CommandResult(None, b"", b"")


def test_spooled_command_result_rejects_clean_missing_status() -> None:
    with pytest.raises(ValueError, match="missing returncode"):
        runner.SpooledCommandResult(
            None,
            "0" * 64,
            "0" * 64,
            0,
            0,
            1,
            2,
            1,
            3,
        )


def test_command_result_success_requires_clean_transport() -> None:
    assert CommandResult(0, b"", b"").succeeded
    assert not CommandResult(7, b"", b"").succeeded
    assert not CommandResult(0, b"", b"", oversized=True).succeeded


def test_tool_result_validation_rejects_command_result_subclass() -> None:
    class ForgedCommandResult(CommandResult):
        pass

    forged = ForgedCommandResult(0, b"", b"")

    with pytest.raises(ToolRunnerError, match="invalid result"):
        runner._validate_result(forged, stdout_cap=1, stderr_cap=1)


def make_confinement_elf() -> bytes:
    data = bytearray(0x2100)
    base = make_elf()
    data[:len(base)] = base
    data[0x1080:0x1082] = b"\x0f\x05"
    data[0x2000:0x2008] = bytes.fromhex("0600000000000080")
    data[0x2010:0x2020] = (
        b"\x01\x00" + b"\x00" * 6 + (0x402000).to_bytes(8, "little")
    )
    return bytes(data)


def contract(**overrides) -> RunnerContract:
    values = {"image_sha256": IMAGE, "tool_versions": TOOLS}
    values.update(overrides)
    return RunnerContract(**values)


class FakeExecutor:
    def __init__(
        self,
        failure: CommandResult | None = None,
        *,
        readelf_text: str = READELF,
        nm_text: str = NM,
        objdump_text: str = OBJDUMP,
        confinement_readelf_text: str | None = None,
    ) -> None:
        self.commands: list[tuple[str, ...]] = []
        self.mount_digests: list[str] = []
        self.timeouts: list[float] = []
        self.failure = failure
        self.readelf_text = readelf_text
        self.nm_text = nm_text
        self.objdump_text = objdump_text
        self.confinement_readelf_text = confinement_readelf_text

    def __call__(self, argv, **kwargs) -> CommandResult:
        command = tuple(argv)
        self.commands.append(command)
        self.timeouts.append(kwargs["timeout_seconds"])
        mount = next(
            item for item in command
            if item.endswith(":/sbx/final.elf:ro")
        )
        path = mount.removesuffix(":/sbx/final.elf:ro")
        self.mount_digests.append(hashlib.sha256(Path(path).read_bytes()).hexdigest())
        if self.failure is not None:
            failure, self.failure = self.failure, None
            return failure
        if runner._VERSION_SCRIPT in command:
            return CommandResult(0, version_batch(), b"")
        tool = next(
            item for item in command
            if item in {"/usr/bin/readelf", "/usr/bin/objdump", "/usr/bin/nm"}
        )
        output = {
            "/usr/bin/readelf": self.readelf_text,
            "/usr/bin/objdump": self.objdump_text,
            "/usr/bin/nm": self.nm_text,
        }[tool]
        if (
            tool == "/usr/bin/readelf"
            and "-SW" in command
            and self.confinement_readelf_text is not None
        ):
            output = self.confinement_readelf_text
        return CommandResult(0, output.encode(), b"")


def open_held(path: Path, executor: FakeExecutor, **kwargs):
    return hold_final_elf_manifest(
        path,
        contract=contract(),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _executor=executor,
        _cleanup=kwargs.pop("cleanup", lambda *_args: None),
        _docker_client="/usr/bin/docker",
        **kwargs,
    )


def mint_confinement(
    *,
    readelf_text: str = CONFINEMENT_READELF,
    nm_text: str = CONFINEMENT_NM,
    held_bytes: bytes | None = None,
):
    data = make_confinement_elf() if held_bytes is None else held_bytes
    return runner._mint_confinement_anchor_manifest(
        readelf_text=readelf_text,
        nm_text=nm_text,
        held_bytes=data,
        elf_sha256=hashlib.sha256(data).hexdigest(),
        disassembly_manifest_sha256="a" * 64,
        requirement=ConfinementSymbolRequirement(),
    )


def test_opt_in_confinement_manifest_uses_same_held_snapshot(tmp_path: Path) -> None:
    source = tmp_path / "confined.elf"
    source.write_bytes(make_confinement_elf())
    executor = FakeExecutor(
        nm_text=CONFINEMENT_NM,
        confinement_readelf_text=CONFINEMENT_READELF,
    )

    with open_held(
        source,
        executor,
        confinement_symbols=ConfinementSymbolRequirement(),
    ) as held:
        evidence = held.confinement_anchors
        assert evidence is not None
        assert evidence.held_elf_sha256 == held.elf_sha256
        assert evidence.held_elf_size == len(make_confinement_elf())
        assert evidence.disassembly_manifest_sha256 == held.manifest.digest()
        assert evidence.syscall_gadget.file_offset == 0x1080
        assert evidence.syscall_gadget.raw_bytes == b"\x0f\x05"
        assert evidence.kill_filter.file_offset == 0x2000
        assert evidence.filter_program.file_offset == 0x2010
        assert evidence.non_authoritative is True
        assert evidence.digest() == evidence.manifest_sha256
    assert len(executor.commands) == 5
    assert sum("-SW" in command for command in executor.commands) == 1


@pytest.mark.parametrize(
    ("readelf_text", "nm_text", "mutate_bytes", "message"),
    (
        (
            CONFINEMENT_READELF.replace(
                "     1: 0000000000401080     2 FUNC    GLOBAL DEFAULT    1 cmodels_phase1d5_syscall_gadget\n",
                "",
            ),
            CONFINEMENT_NM,
            None,
            "absent or non-unique",
        ),
        (
            CONFINEMENT_READELF.replace(
                "Symbol table '.symtab' contains 4 entries:\n",
                "Symbol table '.symtab' contains 5 entries:\n"
                "     4: 0000000000401080     2 FUNC    GLOBAL DEFAULT    1 cmodels_phase1d5_syscall_gadget\n",
            ),
            CONFINEMENT_NM,
            None,
            "absent or non-unique",
        ),
        (
            CONFINEMENT_READELF.replace("FUNC    GLOBAL", "FUNC    LOCAL", 1),
            CONFINEMENT_NM,
            None,
            "strong GLOBAL",
        ),
        (
            CONFINEMENT_READELF.replace("     2 FUNC", "     2 OBJECT", 1),
            CONFINEMENT_NM,
            None,
            "type or size",
        ),
        (
            CONFINEMENT_READELF.replace("     8 OBJECT", "     7 OBJECT", 1),
            CONFINEMENT_NM,
            None,
            "type or size",
        ),
        (
            CONFINEMENT_READELF.replace(
                "000100 00   A  0   0  8", "000100 00  WA  0   0  8"
            ),
            CONFINEMENT_NM,
            None,
            "permissions",
        ),
        (
            CONFINEMENT_READELF.replace(
                "0x0000000000402000 0x0000000000402000",
                "0x0000000000403000 0x0000000000403000",
            ),
            CONFINEMENT_NM,
            None,
            "unique file-backed",
        ),
        (
            CONFINEMENT_READELF.replace(
                "There are no relocations in this file.",
                "Relocation section '.rela.dyn' at offset 0x300 contains 1 entry:\n"
                "000000000040107f  0000000000000001 R_X86_64_64 0 + 0",
            ),
            CONFINEMENT_NM,
            None,
            "relocation covers",
        ),
        (
            CONFINEMENT_READELF.replace("ELF64", "ELF32", 1),
            CONFINEMENT_NM,
            None,
            "ELF header",
        ),
        (
            CONFINEMENT_READELF,
            CONFINEMENT_NM.replace(" R cmodels_phase1d5_kill_filter", " W cmodels_phase1d5_kill_filter"),
            None,
            "symtab and nm",
        ),
        (CONFINEMENT_READELF, CONFINEMENT_NM, (0x1080, b"\x90\x90"), "held bytes"),
        (CONFINEMENT_READELF, CONFINEMENT_NM, (0x2010, b"\x02\x00"), "fprog"),
        (CONFINEMENT_READELF, CONFINEMENT_NM, (0x2018, (0x401000).to_bytes(8, "little")), "fprog"),
    ),
)
def test_confinement_manifest_rejects_hostile_metadata(
    readelf_text, nm_text, mutate_bytes, message
) -> None:
    data = bytearray(make_confinement_elf())
    if mutate_bytes is not None:
        offset, replacement = mutate_bytes
        data[offset:offset + len(replacement)] = replacement
    with pytest.raises(ToolRunnerError, match=message):
        mint_confinement(
            readelf_text=readelf_text,
            nm_text=nm_text,
            held_bytes=bytes(data),
        )


def test_historical_nonconfined_elf_cannot_mint_confinement_evidence() -> None:
    with pytest.raises(ToolRunnerError, match="section table|symtab"):
        mint_confinement(
            readelf_text=READELF,
            nm_text=NM,
            held_bytes=make_elf(),
        )


def test_confinement_manifest_digest_recompute_cannot_rescue_inner_mutation() -> None:
    evidence = mint_confinement()
    object.__setattr__(evidence.syscall_gadget, "file_offset", 0x1081)
    object.__setattr__(
        evidence,
        "manifest_sha256",
        hashlib.sha256(evidence._payload_bytes()).hexdigest(),
    )
    with pytest.raises(ToolRunnerError, match="provenance"):
        evidence.canonical_bytes()


def test_local_exact_confined_compile_mints_when_gnu_tools_exist(tmp_path: Path) -> None:
    gcc = shutil.which("gcc")
    readelf = shutil.which("readelf")
    nm = shutil.which("nm")
    if not gcc or not readelf or not nm:
        pytest.skip("local GNU compile tools are unavailable")
    source = tmp_path / "confined.c"
    binary = tmp_path / "confined"
    source.write_text(
        r'''
__asm__(
    ".pushsection .text.cmodels_phase1d5_syscall_gadget,\"ax\",@progbits\n"
    ".globl cmodels_phase1d5_syscall_gadget\n"
    ".type cmodels_phase1d5_syscall_gadget,@function\n"
    "cmodels_phase1d5_syscall_gadget:\n.byte 0x0f,0x05\n"
    ".size cmodels_phase1d5_syscall_gadget,.-cmodels_phase1d5_syscall_gadget\n"
    ".popsection\n"
    ".pushsection .rodata.cmodels_phase1d5_kill_filter,\"a\",@progbits\n"
    ".balign 8\n.globl cmodels_phase1d5_kill_filter\n"
    ".type cmodels_phase1d5_kill_filter,@object\n"
    "cmodels_phase1d5_kill_filter:\n"
    ".byte 0x06,0,0,0,0,0,0,0x80\n"
    ".size cmodels_phase1d5_kill_filter,.-cmodels_phase1d5_kill_filter\n"
    ".popsection\n"
    ".pushsection .rodata.cmodels_phase1d5_kill_fprog,\"a\",@progbits\n"
    ".balign 8\n.globl cmodels_phase1d5_kill_fprog\n"
    ".type cmodels_phase1d5_kill_fprog,@object\n"
    "cmodels_phase1d5_kill_fprog:\n.short 1\n.zero 6\n"
    ".quad cmodels_phase1d5_kill_filter\n"
    ".size cmodels_phase1d5_kill_fprog,.-cmodels_phase1d5_kill_fprog\n"
    ".popsection\n");
int main(void) { return 0; }
''',
        encoding="ascii",
    )
    subprocess.run(
        [gcc, "-no-pie", "-Wl,-z,relro,-z,now", "-o", binary, source],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    readelf_text = subprocess.run(
        [readelf, "-hW", "-lW", "-SW", "-sW", "-rW", binary],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    nm_text = subprocess.run(
        [nm, "-n", "-S", "--defined-only", binary],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    ).stdout
    data = binary.read_bytes()
    evidence = runner._mint_confinement_anchor_manifest(
        readelf_text=readelf_text,
        nm_text=nm_text,
        held_bytes=data,
        elf_sha256=hashlib.sha256(data).hexdigest(),
        disassembly_manifest_sha256="b" * 64,
        requirement=ConfinementSymbolRequirement(),
    )
    assert evidence.syscall_gadget.raw_bytes == b"\x0f\x05"
    assert evidence.filter_program.raw_bytes[8:] == (
        evidence.kill_filter.virtual_address.to_bytes(8, "little")
    )


def test_private_snapshot_tools_and_exact_e8_share_one_identity(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    executor = FakeExecutor()

    with open_held(source, executor) as held:
        snapshot = Path(held.snapshot_path)
        identity = held.snapshot_identity

        assert snapshot != source
        assert snapshot.parent.stat().st_mode & 0o777 == 0o700
        assert stat.S_IMODE(snapshot.stat().st_mode) == 0o555
        assert identity.uid == os.geteuid()
        assert identity.gid == os.getegid()
        assert identity.link_count == 1
        assert identity.size == len(make_elf())
        monkeypatch.setattr(
            runner,
            "_read_fd",
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("whole-ELF materialization is forbidden")
            ),
        )
        assert held.attest() == hashlib.sha256(make_elf()).hexdigest()
        assert held.manifest.elf_sha256 == held.elf_sha256
        assert held.manifest.image_sha256 == IMAGE
        assert held.caller_call.wrapper_rip == 0x401040
        assert held.caller_call.call_rip == 0x401044
        assert held.caller_call.target_rip == 0x401000
        assert held.caller_call.return_rip == 0x401049
        assert held.direct_call.wrapper_rip == 0x401000
        assert held.direct_call.call_rip == 0x401004
        assert held.direct_call.target_rip == 0x401020
        assert held.direct_call.return_rip == 0x401009

        # The source pathname is no longer authoritative after capture.
        source.write_bytes(b"not the snapshot")
        assert held.attest() == hashlib.sha256(make_elf()).hexdigest()

    assert len(executor.commands) == 4
    assert all(
        later <= earlier
        for earlier, later in zip(executor.timeouts, executor.timeouts[1:])
    )
    assert len(set(executor.mount_digests)) == 1
    for command in executor.commands:
        assert command[0] == "/usr/bin/docker"
        assert "--pull=never" in command
        assert "--network=none" in command
        assert IMAGE in command
        assert "--entrypoint=/bin/sh" in command
        assert runner._HASH_AND_EXEC in command
        assert "LC_ALL=C" in command
        assert (
            "CMODELS_ELF_SHA256=" + hashlib.sha256(make_elf()).hexdigest()
            in command
        )
    assert any(("-hW" in item and "-lW" in item) for item in executor.commands)
    assert any("-S" in item for item in executor.commands)
    ranged = next(item for item in executor.commands if runner._RANGED_OBJDUMP_SCRIPT in item)
    assert ranged[-6:] == (
        "0x401000",
        "0x40100b",
        "0x401020",
        "0x401024",
        "0x401040",
        "0x40104b",
    )
    with pytest.raises(ToolRunnerError, match="unavailable"):
        held.attest()


def test_canonical_docker_prefix_binds_every_tool_and_cleanup(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    prefix = (
        "/usr/bin/docker",
        "--host",
        "unix:///run/docker.sock",
    )
    executor = FakeExecutor(CommandResult(9, b"", b""))
    cleanups: list[tuple[object, ...]] = []

    with pytest.raises(ToolRunnerError, match="invocation failed"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=executor,
            _cleanup=lambda *args: cleanups.append(args),
            docker_prefix=prefix,
        ):
            pass

    assert executor.commands[0][:4] == (*prefix, "run")
    assert len(cleanups) == 1
    assert cleanups[0][0] == prefix


@pytest.mark.parametrize(
    "prefix",
    [
        "/usr/bin/docker",
        ("docker",),
        ("/usr/bin/docker", "--context", "default"),
        ("/usr/bin/docker", "--host", "tcp://localhost:2375"),
        ("/usr/bin/docker", "--host", "unix://relative.sock"),
        ("/usr/bin/docker", "--host", "unix:///tmp/../run/docker.sock"),
        ("/usr/bin/docker", "--host", "unix:///run/docker.sock", "extra"),
        ("/usr/bin/docker\n",),
    ],
)
def test_malformed_docker_prefixes_fail_closed(
    tmp_path: Path,
    prefix: object,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    with pytest.raises(ToolRunnerError, match="docker|Docker"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            docker_prefix=prefix,
        ):
            pass


def test_docker_prefix_and_legacy_client_are_mutually_exclusive(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    with pytest.raises(ToolRunnerError, match="mutually exclusive"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
            docker_prefix=("/usr/bin/docker",),
        ):
            pass


def test_source_symlink_and_hardlink_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    alias = tmp_path / "alias.elf"
    alias.symlink_to(source)
    executor = FakeExecutor()

    with pytest.raises(ToolRunnerError, match="without following links"):
        with open_held(alias, executor):
            pass

    alias.unlink()
    os.link(source, alias)
    with pytest.raises(ToolRunnerError, match="private regular file"):
        with open_held(source, executor):
            pass


def test_source_mutation_during_copy_fails_before_tools(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    original = make_elf()
    source.write_bytes(original)
    executor = FakeExecutor()
    real_read = runner._read_fd
    calls = 0

    def mutate_after_read(fd: int, size: int) -> bytes:
        nonlocal calls
        raw = real_read(fd, size)
        calls += 1
        if calls == 1:
            source.write_bytes(original[:-1] + bytes((original[-1] ^ 1,)))
        return raw

    monkeypatch.setattr(runner, "_read_fd", mutate_after_read)
    with pytest.raises(ToolRunnerError, match="expected private regular file"):
        with open_held(source, executor):
            pass
    assert executor.commands == []


def test_snapshot_path_swap_between_tool_and_parent_is_rejected(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    class SwappingExecutor(FakeExecutor):
        def __call__(self, argv, **kwargs) -> CommandResult:
            result = super().__call__(argv, **kwargs)
            if len(self.commands) == 1:
                mount = next(
                    item for item in argv
                    if item.endswith(":/sbx/final.elf:ro")
                )
                path = Path(mount.removesuffix(":/sbx/final.elf:ro"))
                prior = path.with_suffix(".prior")
                path.rename(prior)
                path.write_bytes(prior.read_bytes())
                path.chmod(0o555)
            return result

    with pytest.raises(ToolRunnerError, match="expected private regular file"):
        with open_held(source, SwappingExecutor()):
            pass


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (CommandResult(7, b"", b""), "invocation failed"),
        (CommandResult(0, b"", b"warning"), "unexpected stderr"),
        (CommandResult(None, b"", b"", timed_out=True), "timed out"),
        (CommandResult(0, b"", b"", oversized=True), "hard capacity"),
        (CommandResult(0, b"", b"", transport_error=True), "transport failed"),
        (CommandResult(0, b"\xff", b""), "not UTF-8"),
    ],
)
def test_tool_faults_fail_closed_and_cleanup(
    tmp_path: Path,
    result: CommandResult,
    message: str,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    cleanups = []

    with pytest.raises(ToolRunnerError, match=message):
        with open_held(
            source,
            FakeExecutor(result),
            cleanup=lambda *args: cleanups.append(args),
        ):
            pass
    assert len(cleanups) == 1


def test_version_mismatch_fails_closed(tmp_path: Path) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    class WrongVersion(FakeExecutor):
        def __call__(self, argv, **kwargs) -> CommandResult:
            result = super().__call__(argv, **kwargs)
            if len(self.commands) == 1:
                return CommandResult(0, version_batch(readelf="GNU readelf 0.0"), b"")
            return result

    with pytest.raises(ToolRunnerError, match="version does not match"):
        with open_held(source, WrongVersion()):
            pass


def test_immutable_image_versions_are_cached_for_production_executor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    executor = FakeExecutor()
    monkeypatch.setattr(runner, "_run_capped", executor)

    for _ in range(2):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=executor,
            _cleanup=lambda *_args: None,
            _docker_client="/cache-test/docker",
        ):
            pass

    assert len(executor.commands) == 7
    assert sum(runner._VERSION_SCRIPT in command for command in executor.commands) == 1


def test_version_cache_is_scoped_to_bound_docker_endpoint(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    executor = FakeExecutor()
    monkeypatch.setattr(runner, "_run_capped", executor)

    for endpoint in ("unix:///run/a.sock", "unix:///run/b.sock"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=executor,
            _cleanup=lambda *_args: None,
            docker_prefix=(
                "/cache-test/docker",
                "--host",
                endpoint,
            ),
        ):
            pass

    assert sum(
        runner._VERSION_SCRIPT in command
        for command in executor.commands
    ) == 2


def test_version_cache_lock_obeys_shared_deadline() -> None:
    assert runner._VERSION_CACHE_LOCK.acquire(timeout=0.1)
    started = time.monotonic()
    try:
        with pytest.raises(ToolRunnerError, match="cache exceeded"):
            runner._ensure_tool_versions(
                ("/cache-lock-test/docker",),
                "/held/final.elf",
                "1" * 64,
                contract(),
                lambda: None,
                runner._run_capped,
                lambda *_args: None,
                started + 0.02,
            )
    finally:
        runner._VERSION_CACHE_LOCK.release()
    assert time.monotonic() - started < 0.2


def test_executor_interrupt_still_cleans_container(tmp_path: Path) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    cleanups = []

    def interrupt(*_args, **_kwargs):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=interrupt,
            _cleanup=lambda *args: cleanups.append(args),
            _docker_client="/usr/bin/docker",
        ):
            pass
    assert len(cleanups) == 1


def test_held_final_writer_rollback_preserves_write_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    write_failure = ToolRunnerError("injected snapshot write failure")
    close_failure = OSError("injected writer close failure")
    real_open = runner.os.open
    real_close = runner.os.close
    source_fd: int | None = None
    writer_fd: int | None = None
    writer_close_failed = False
    source_close_failed = False

    def tracked_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal source_fd, writer_fd
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if os.fspath(path) == str(source) and flags & os.O_ACCMODE == os.O_RDONLY:
            source_fd = fd
        if str(path).endswith("/final.elf") and flags & os.O_WRONLY:
            writer_fd = fd
        return fd

    def fail_write(*_args: object) -> None:
        raise write_failure

    def close_then_fail_writer(fd: int) -> None:
        nonlocal source_close_failed, writer_close_failed
        real_close(fd)
        if fd == writer_fd and not writer_close_failed:
            writer_close_failed = True
            raise close_failure
        if fd == source_fd and not source_close_failed:
            source_close_failed = True
            raise OSError("injected source close failure")

    monkeypatch.setattr(runner.os, "open", tracked_open)
    monkeypatch.setattr(runner, "_write_all", fail_write)
    monkeypatch.setattr(runner.os, "close", close_then_fail_writer)

    with pytest.raises(ToolRunnerError) as observed:
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ):
            pass

    assert observed.value is write_failure
    assert observed.value.__notes__ == [
        "descriptor rollback also failed: "
        "OSError('injected writer close failure')",
        "descriptor rollback also failed: "
        "OSError('injected source close failure')",
    ]


def test_held_final_writer_close_is_never_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    real_open = os.open
    real_close = os.close
    real_close_fds_after_failure = runner._close_fds_after_failure
    writer_fd: int | None = None
    writer_close_calls = 0
    writer_close_failed = False
    directory_path: str | None = None
    rollback_candidates: list[int] = []
    before = set(os.listdir("/proc/self/fd"))

    def tracked_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal writer_fd, directory_path
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if str(path).endswith("/final.elf") and flags & os.O_WRONLY:
            writer_fd = fd
            directory_path = str(Path(path).parent)
        return fd

    def close_then_fail_writer(fd: int) -> None:
        nonlocal writer_close_calls, writer_close_failed
        real_close(fd)
        if fd == writer_fd and not writer_close_failed:
            writer_close_calls += 1
            writer_close_failed = True
            raise OSError("injected held writer close failure")

    def record_rollback(primary: BaseException, *fds: int) -> None:
        rollback_candidates.extend(fds)
        real_close_fds_after_failure(primary, *fds)

    monkeypatch.setattr(runner.os, "open", tracked_open)
    monkeypatch.setattr(runner.os, "close", close_then_fail_writer)
    monkeypatch.setattr(runner, "_close_fds_after_failure", record_rollback)
    with pytest.raises(OSError, match="held writer close failure"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ):
            pass
    assert writer_fd is not None
    assert writer_close_calls == 1
    assert writer_fd not in rollback_candidates
    assert set(os.listdir("/proc/self/fd")) == before
    assert directory_path is not None
    assert not Path(directory_path).exists()


def test_held_final_source_close_is_never_retried(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    real_open = os.open
    real_close = os.close
    real_close_fds_after_failure = runner._close_fds_after_failure
    source_fd: int | None = None
    source_close_calls = 0
    source_close_failed = False
    directory_path: str | None = None
    rollback_candidates: list[int] = []
    before = set(os.listdir("/proc/self/fd"))

    def tracked_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal source_fd, directory_path
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if os.fspath(path) == str(source) and flags & os.O_ACCMODE == os.O_RDONLY:
            source_fd = fd
        if str(path).endswith("/final.elf"):
            directory_path = str(Path(path).parent)
        return fd

    def close_then_fail_source(fd: int) -> None:
        nonlocal source_close_calls, source_close_failed
        real_close(fd)
        if fd == source_fd and not source_close_failed:
            source_close_calls += 1
            source_close_failed = True
            raise OSError("injected held source close failure")

    def record_rollback(primary: BaseException, *fds: int) -> None:
        rollback_candidates.extend(fds)
        real_close_fds_after_failure(primary, *fds)

    monkeypatch.setattr(runner.os, "open", tracked_open)
    monkeypatch.setattr(runner.os, "close", close_then_fail_source)
    monkeypatch.setattr(runner, "_close_fds_after_failure", record_rollback)
    with pytest.raises(OSError, match="held source close failure"):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ):
            pass
    assert source_fd is not None
    assert source_close_calls == 1
    assert source_fd not in rollback_candidates
    assert set(os.listdir("/proc/self/fd")) == before
    assert directory_path is not None
    assert not Path(directory_path).exists()


@pytest.mark.parametrize("role", ["source", "writer", "reader"])
def test_held_final_open_interruptions_retry(
    role: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    real_open = os.open
    attempts = 0
    before = set(os.listdir("/proc/self/fd"))

    def interrupted_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal attempts
        path_text = os.fspath(path)
        if path_text == str(source):
            path_role = "source"
        elif str(path_text).endswith("/final.elf"):
            path_role = (
                "writer"
                if flags & os.O_ACCMODE == os.O_WRONLY
                else "reader"
            )
        else:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        if path_role == role:
            attempts += 1
            if attempts < 3:
                raise InterruptedError(f"injected {role} open interruption")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(runner.os, "open", interrupted_open)
    with hold_final_elf_manifest(
        source,
        contract=contract(),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _executor=FakeExecutor(),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    ):
        pass
    assert attempts == 3
    assert set(os.listdir("/proc/self/fd")) == before


@pytest.mark.parametrize(
    ("role", "message"),
    [
        ("source", "final ELF cannot be opened"),
        ("writer", "snapshot cannot be opened for writing"),
        ("reader", "snapshot cannot be opened for reading"),
    ],
)
def test_held_final_persistent_open_interruption_fails_cleanly(
    role: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    real_open = os.open
    attempts = 0
    directory_path: str | None = None
    before = set(os.listdir("/proc/self/fd"))

    def interrupted_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal attempts, directory_path
        path_text = os.fspath(path)
        if path_text == str(source):
            path_role = "source"
        elif str(path_text).endswith("/final.elf"):
            path_role = (
                "writer"
                if flags & os.O_ACCMODE == os.O_WRONLY
                else "reader"
            )
        else:
            return real_open(path, flags, mode, dir_fd=dir_fd)
        if path_role != "source":
            directory_path = str(Path(path).parent)
        if path_role == role:
            attempts += 1
            raise InterruptedError(f"injected persistent {role} interruption")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    monkeypatch.setattr(runner.os, "open", interrupted_open)
    with pytest.raises(ToolRunnerError, match=message):
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ):
            pass
    assert attempts == 3
    assert set(os.listdir("/proc/self/fd")) == before
    if directory_path is not None:
        assert not Path(directory_path).exists()


def test_held_final_capability_invalidates_before_fd_reuse(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    held: runner.HeldFinalElf | None = None
    held_fd = -1

    with hold_final_elf_manifest(
        source,
        contract=contract(),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _executor=FakeExecutor(),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    ) as current:
        held = current
        held_fd = current._fd
        assert current.attest() == current.elf_sha256

    assert held is not None
    assert held_fd >= 3
    assert held._fd == -1
    replacement_fd = os.open(source, os.O_RDONLY)
    if replacement_fd != held_fd:
        os.dup2(replacement_fd, held_fd)
        os.close(replacement_fd)
    try:
        replacement_identity = os.fstat(held_fd)
        with pytest.raises(ToolRunnerError, match="held ELF"):
            held.attest()
        assert os.fstat(held_fd) == replacement_identity
    finally:
        os.close(held_fd)


def test_held_final_capability_invalidates_after_body_error(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    body_error = RuntimeError("injected held body failure")
    held: runner.HeldFinalElf | None = None

    with pytest.raises(RuntimeError) as observed:
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ) as current:
            held = current
            raise body_error
    assert observed.value is body_error
    assert held is not None
    assert held._fd == -1
    with pytest.raises(ToolRunnerError, match="held ELF"):
        held.attest()


def test_held_final_preserves_body_error_after_attestation_fault(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    body_error = RuntimeError("injected held body failure")
    held: runner.HeldFinalElf | None = None

    with pytest.raises(RuntimeError) as observed:
        with hold_final_elf_manifest(
            source,
            contract=contract(),
            direct_call=DirectCallRequirement("main", "wrapper", "target"),
            _executor=FakeExecutor(),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        ) as current:
            held = current
            Path(current.snapshot_path).chmod(0o755)
            raise body_error
    assert observed.value is body_error
    assert observed.value.__notes__ == [
        "held snapshot attestation rollback also failed: "
        "ToolRunnerError('held ELF is not the expected private regular file')"
    ]
    assert held is not None
    assert held._fd == -1


@pytest.mark.parametrize("field", ["manifest", "caller_call", "direct_call"])
def test_held_final_attestation_rejects_evidence_replacement(
    field: str,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    with hold_final_elf_manifest(
        source,
        contract=contract(),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _executor=FakeExecutor(),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    ) as held:
        original = getattr(held, field)
        if field == "manifest":
            changed_entries = tuple(
                replace(entry, indirect_allowed=True)
                if entry.address == 0x401020
                else entry
                for entry in original.function_entries
            )
            replacement = replace(
                original,
                function_entries=changed_entries,
                indirect_entry_rips=(0x401020,),
            )
        else:
            replacement = replace(original, call_rip=original.call_rip + 1)
        setattr(held, field, replacement)
        try:
            with pytest.raises(ToolRunnerError, match="evidence is forged or stale"):
                held.attest()
        finally:
            setattr(held, field, original)
        assert held.attest() == held.elf_sha256


@pytest.mark.parametrize(
    "case",
    [
        "manifest_sha",
        "caller_edge",
        "direct_edge",
        "caller_dual_scope",
        "target_dual_scope",
        "caller_alias",
    ],
)
def test_held_final_constructor_rejects_unbound_evidence(
    case: str,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    with hold_final_elf_manifest(
        source,
        contract=contract(),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _executor=FakeExecutor(),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    ) as held:
        manifest = held.manifest
        caller_call = held.caller_call
        direct_call = held.direct_call
        if case == "manifest_sha":
            manifest = replace(manifest, elf_sha256="0" * 64)
        elif case == "caller_edge":
            caller_call = replace(caller_call, call_rip=caller_call.call_rip + 1)
        elif case == "direct_edge":
            direct_call = replace(direct_call, target_rip=direct_call.target_rip + 1)
        else:
            changed_entries = []
            for entry in manifest.function_entries:
                if (
                    entry.address == caller_call.wrapper_rip
                    and case == "caller_dual_scope"
                ):
                    entry = replace(entry, direct_scope=True)
                elif (
                    entry.address == direct_call.target_rip
                    and case == "target_dual_scope"
                ):
                    entry = replace(entry, selected_root=True)
                elif (
                    entry.address == caller_call.wrapper_rip
                    and case == "caller_alias"
                ):
                    entry = replace(
                        entry,
                        aliases=("caller_alias",),
                        alias_symbol_types=(entry.symbol_type,),
                    )
                changed_entries.append(entry)
            if case == "target_dual_scope":
                manifest = replace(
                    manifest,
                    function_entries=tuple(changed_entries),
                    root_entry_rips=tuple(sorted((
                        *manifest.root_entry_rips,
                        direct_call.target_rip,
                    ))),
                )
            else:
                manifest = replace(
                    manifest,
                    function_entries=tuple(changed_entries),
                )
        with pytest.raises(ToolRunnerError, match="does not bind its manifest"):
            runner.HeldFinalElf(
                held._fd,
                held._path,
                held._identity,
                held._sha256,
                manifest,
                caller_call,
                direct_call,
                held.confinement_anchors,
            )


def test_snapshot_mutation_while_held_is_detected(tmp_path: Path) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())

    with pytest.raises(ToolRunnerError, match="expected private regular file"):
        with open_held(source, FakeExecutor()) as held:
            snapshot = Path(held.snapshot_path)
            snapshot.chmod(0o755)


def test_unique_e8_binding_rejects_weak_alias_duplicate_and_bad_fallthrough(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    with open_held(source, FakeExecutor()) as held:
        manifest = held.manifest
        requirement = DirectCallRequirement("main", "wrapper", "target")
        target = next(item for item in manifest.function_entries if item.name == "target")
        wrapper = next(item for item in manifest.function_entries if item.name == "wrapper")
        caller = next(item for item in manifest.function_entries if item.name == "main")
        call = next(item for item in manifest.instructions if item.address == 0x401004)

        weak = replace(target, symbol_type="W")
        weak_manifest = replace(
            manifest,
            function_entries=tuple(sorted((caller, wrapper, weak))),
        )
        with pytest.raises(ToolRunnerError, match="weak or aliased"):
            runner._bind_direct_call(weak_manifest, requirement)

        alias = replace(target, aliases=("target_alias",), alias_symbol_types=("T",))
        alias_manifest = replace(
            manifest,
            function_entries=tuple(sorted((caller, wrapper, alias))),
        )
        with pytest.raises(ToolRunnerError, match="weak or aliased"):
            runner._bind_direct_call(alias_manifest, requirement)

        second_raw = b"\xe8\x10\x00\x00\x00"
        second = replace(
            call,
            address=0x40100B,
            raw_bytes=second_raw,
            fallthrough_rip=0x401010,
            byte_digest=hashlib.sha256(second_raw).hexdigest(),
        )
        wide_wrapper = replace(wrapper, size=0x15)
        duplicate_manifest = replace(
            manifest,
            function_entries=tuple(sorted((caller, wide_wrapper, target))),
        )
        object.__setattr__(
            duplicate_manifest,
            "instructions",
            tuple(sorted((*manifest.instructions, second))),
        )
        with pytest.raises(ToolRunnerError, match="not unique"):
            runner._bind_direct_call(duplicate_manifest, requirement)

        bad_fallthrough = replace(call, fallthrough_rip=call.end_rip + 1)
        bad_manifest = replace(manifest)
        object.__setattr__(
            bad_manifest,
            "instructions",
            tuple(
                bad_fallthrough if item is call else item
                for item in manifest.instructions
            ),
        )
        with pytest.raises(ToolRunnerError, match="fallthrough"):
            runner._bind_direct_call(bad_manifest, requirement)


def test_caller_edge_rejects_missing_duplicate_wrong_target_and_scope_confusion(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    with open_held(source, FakeExecutor()) as held:
        manifest = held.manifest
        requirement = DirectCallRequirement("main", "wrapper", "target")
        caller = next(
            item for item in manifest.function_entries if item.name == "main"
        )
        wrapper = next(
            item for item in manifest.function_entries if item.name == "wrapper"
        )
        target = next(
            item for item in manifest.function_entries if item.name == "target"
        )
        outer = next(
            item for item in manifest.instructions if item.address == 0x401044
        )

        missing = replace(manifest)
        object.__setattr__(
            missing,
            "instructions",
            tuple(
                item for item in manifest.instructions if item is not outer
            ),
        )
        with pytest.raises(ToolRunnerError, match="caller-to-wrapper.*not unique"):
            runner._bind_direct_calls(missing, requirement)

        second_raw = b"\xe8\xb0\xff\xff\xff"
        second = replace(
            outer,
            address=0x40104B,
            raw_bytes=second_raw,
            fallthrough_rip=0x401050,
            byte_digest=hashlib.sha256(second_raw).hexdigest(),
        )
        wide_caller = replace(caller, size=0x15)
        duplicate = replace(
            manifest,
            function_entries=tuple(sorted((wide_caller, wrapper, target))),
        )
        object.__setattr__(
            duplicate,
            "instructions",
            tuple(sorted((*manifest.instructions, second))),
        )
        with pytest.raises(ToolRunnerError, match="caller-to-wrapper.*not unique"):
            runner._bind_direct_calls(duplicate, requirement)

        wrong_raw = b"\xe8\xd7\xff\xff\xff"
        wrong_outer = replace(
            outer,
            raw_bytes=wrong_raw,
            operands="401020 <target>",
            direct_target_rip=target.address,
            byte_digest=hashlib.sha256(wrong_raw).hexdigest(),
        )
        wrong_target = replace(
            manifest,
            instructions=tuple(
                wrong_outer if item is outer else item
                for item in manifest.instructions
            ),
        )
        with pytest.raises(ToolRunnerError, match="caller-to-wrapper.*not unique"):
            runner._bind_direct_calls(wrong_target, requirement)

        confused_wrapper = replace(wrapper, direct_scope=True)
        confused_outer = replace(
            manifest,
            function_entries=tuple(sorted((caller, confused_wrapper, target))),
        )
        with pytest.raises(ToolRunnerError, match="caller-to-wrapper.*scope"):
            runner._bind_direct_calls(confused_outer, requirement)

        confused_target = replace(target, selected_root=True)
        confused_inner = replace(
            manifest,
            function_entries=tuple(sorted((caller, wrapper, confused_target))),
            root_entry_rips=tuple(
                sorted((*manifest.root_entry_rips, target.address))
            ),
        )
        with pytest.raises(ToolRunnerError, match="wrapper-to-target.*scope"):
            runner._bind_direct_calls(confused_inner, requirement)


def test_runner_contract_and_symbol_inputs_are_bounded(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="image_sha256"):
        contract(image_sha256="tag:latest")
    with pytest.raises(ValueError, match="timeout_seconds"):
        contract(timeout_seconds=float("nan"))
    with pytest.raises(ValueError, match="timeout_seconds"):
        contract(timeout_seconds=10**10_000)
    with pytest.raises(ValueError, match="stdout_cap_bytes"):
        contract(stdout_cap_bytes=runner._MAX_TOOL_STDOUT + 1)

    source = tmp_path / "source.elf"
    source.write_bytes(make_elf())
    with pytest.raises(ToolRunnerError, match="iterable of names"):
        with open_held(source, FakeExecutor(), indirect_entry_symbols="target"):
            pass
    with pytest.raises(ToolRunnerError, match="one-line names"):
        with open_held(source, FakeExecutor(), indirect_entry_symbols=([],)):
            pass
    with pytest.raises(ToolRunnerError, match="duplicates"):
        with open_held(
            source,
            FakeExecutor(),
            indirect_entry_symbols=("target", "target"),
        ):
            pass
    with pytest.raises(ToolRunnerError, match="exclude caller"):
        with open_held(
            source,
            FakeExecutor(),
            direct_entry_symbols=("target",),
        ):
            pass
    with pytest.raises(ToolRunnerError, match="trusted caller"):
        with open_held(
            source,
            FakeExecutor(),
            indirect_entry_symbols=("wrapper",),
        ):
            pass
    expired = FakeExecutor()
    with pytest.raises(ToolRunnerError, match="deadline has expired"):
        with open_held(
            source,
            expired,
            deadline_monotonic=time.monotonic() - 1,
        ):
            pass
    assert expired.commands == []


def test_extra_direct_scope_is_distinct_from_indirect_allowlist(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.elf"
    elf = bytearray(make_elf())
    elf[0x1060] = 0xC3
    source.write_bytes(elf)
    nm_text = NM + "0000000000401060 0000000000000001 t helper\n"
    objdump_text = OBJDUMP + """
0000000000401060 <helper>:
  401060: c3                            ret
"""
    executor = FakeExecutor(nm_text=nm_text, objdump_text=objdump_text)

    with open_held(
        source,
        executor,
        direct_entry_symbols=("helper",),
    ) as held:
        helper = next(
            entry
            for entry in held.manifest.function_entries
            if entry.name == "helper"
        )

        assert helper.direct_scope is True
        assert helper.indirect_allowed is False
        assert held.manifest.indirect_entry_rips == ()
    objdump_command = next(
        command for command in executor.commands
        if "cmodels-ranged-objdump" in command
    )
    assert "0x401060" in objdump_command
    assert "0x401061" in objdump_command


@pytest.mark.parametrize(
    "spans",
    [
        (),
        ((0, 1),),
        ((2, 2),),
        ((4, 8), (2, 3)),
        ((2, 5), (4, 8)),
        ((2, 5), (2, 5)),
        ((True, 5),),
    ],
)
def test_ranged_objdump_rejects_malformed_spans(spans) -> None:
    with pytest.raises(ToolRunnerError, match="span"):
        runner._ranged_objdump_argv(spans)


def test_successful_tool_result_after_shared_deadline_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ticks = iter((10.0, 12.0))
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(ticks))

    with pytest.raises(ToolRunnerError, match="shared deadline"):
        runner._invoke(
            "/docker",
            "/held/final.elf",
            "1" * 64,
            contract(),
            ("/usr/bin/nm", "--version"),
            lambda: None,
            lambda *_args, **_kwargs: CommandResult(0, b"ok", b""),
            lambda *_args: None,
            stdout_cap=16,
            deadline=11.0,
        )


def test_local_capped_executor_marks_overflow_and_timeout() -> None:
    exact = runner._run_capped(
        (sys.executable, "-c", "import os; os.write(1, b'x' * 4096)"),
        timeout_seconds=2,
        stdout_cap_bytes=4096,
        stderr_cap_bytes=1024,
    )
    assert not exact.oversized
    assert len(exact.stdout) == 4096

    flooded = runner._run_capped(
        (sys.executable, "-c", "import os; os.write(1, b'x' * 4097)"),
        timeout_seconds=2,
        stdout_cap_bytes=4096,
        stderr_cap_bytes=1024,
    )
    assert flooded.oversized
    assert len(flooded.stdout) == 4096

    timed = runner._run_capped(
        (sys.executable, "-c", "import time; time.sleep(1)"),
        timeout_seconds=0.02,
        stdout_cap_bytes=1024,
        stderr_cap_bytes=1024,
    )
    assert timed.timed_out


def test_local_capped_executor_retries_interrupted_pipe_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_read = runner.os.read
    real_popen = runner.subprocess.Popen
    pipe_fds: set[int] = set()
    interrupted = False

    def interrupt_once(fd: int, byte_count: int) -> bytes:
        nonlocal interrupted
        if fd in pipe_fds and not interrupted:
            interrupted = True
            raise InterruptedError
        return real_read(fd, byte_count)

    def popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen(*args, **kwargs)
        assert proc.stdout is not None
        assert proc.stderr is not None
        pipe_fds.update((proc.stdout.fileno(), proc.stderr.fileno()))
        return proc

    monkeypatch.setattr(runner.os, "read", interrupt_once)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    result = runner._run_capped(
        (sys.executable, "-c", "import os; os.write(1, b'ok')"),
        timeout_seconds=2,
        stdout_cap_bytes=16,
        stderr_cap_bytes=16,
    )

    assert interrupted
    assert result.returncode == 0
    assert result.stdout == b"ok"
    assert not result.transport_error


def test_local_capped_executor_retries_interrupted_normal_wait(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_wait = subprocess.Popen.wait
    interrupted = False

    def interrupt_once(
        proc: subprocess.Popen[bytes], timeout: float | None = None
    ) -> int:
        nonlocal interrupted
        if timeout is not None and proc.returncode is None and not interrupted:
            interrupted = True
            raise InterruptedError
        return real_wait(proc, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt_once)
    result = runner._run_capped(
        (sys.executable, "-c", "pass"),
        timeout_seconds=2,
        stdout_cap_bytes=16,
        stderr_cap_bytes=16,
    )

    assert interrupted
    assert result.returncode == 0
    assert not result.timed_out
    assert not result.transport_error


def test_local_capped_executor_fails_closed_on_missing_pipe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242
        stdout = None
        stderr = None
        returncode: int | None = None

        def wait(self, *, timeout: float) -> int:
            assert 0 < timeout <= 2.0
            assert self.returncode is not None
            return self.returncode

    proc = Proc()
    reaped: list[Proc] = []

    def reap(value: Proc) -> bool:
        value.returncode = -9
        reaped.append(value)
        return True

    monkeypatch.setattr(runner.subprocess, "Popen", lambda *_args, **_kwargs: proc)
    monkeypatch.setattr(runner, "_reap_after_kill", reap)

    result = runner._run_capped(
        ("/unused",),
        timeout_seconds=1,
        stdout_cap_bytes=1,
        stderr_cap_bytes=1,
    )

    assert reaped == [proc]
    assert result.returncode == -9
    assert result.transport_error
    assert not result.timed_out
    assert not result.oversized


def test_local_capped_executor_marks_unproved_reap_as_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_reap = runner._reap_after_kill

    def reap_but_withhold_proof(proc: subprocess.Popen[bytes]) -> bool:
        assert real_reap(proc)
        return False

    monkeypatch.setattr(runner, "_reap_after_kill", reap_but_withhold_proof)
    result = runner._run_capped(
        (sys.executable, "-c", "import time; time.sleep(10)"),
        timeout_seconds=0.02,
        stdout_cap_bytes=16,
        stderr_cap_bytes=16,
    )

    assert result.timed_out
    assert result.transport_error
    assert result.returncode == -9


def test_local_capped_executor_rejects_live_grandchild_after_clean_pipe_eof(
    tmp_path: Path,
) -> None:
    pid_path = tmp_path / "detached-grandchild.pid"
    child = (
        "import os,sys,time; pid=os.fork(); "
        "pid and os._exit(0); fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT,0o600); "
        "os.write(fd,str(os.getpid()).encode()); os.fsync(fd); os.close(fd); "
        "os.close(1); os.close(2); time.sleep(10)"
    )
    result = runner._run_capped(
        (sys.executable, "-c", child, str(pid_path)),
        timeout_seconds=2,
        stdout_cap_bytes=16,
        stderr_cap_bytes=16,
    )

    assert result.returncode == 0
    assert result.transport_error
    grandchild_pid = int(pid_path.read_text(encoding="ascii"))
    assert not Path(f"/proc/{grandchild_pid}").exists()


@pytest.mark.parametrize(
    "argv",
    (
        [sys.executable],
        (),
        ("",),
        (sys.executable, "bad\0arg"),
        (sys.executable, "bad\narg"),
    ),
)
def test_local_capped_executor_rejects_malformed_argv_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
    argv: object,
) -> None:
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid capped argv reached spawn")
        ),
    )
    with pytest.raises(TypeError, match="capped argv"):
        runner._run_capped(
            argv,  # type: ignore[arg-type]
            timeout_seconds=1,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("timeout_seconds", True),
        ("timeout_seconds", float("nan")),
        ("timeout_seconds", float("inf")),
        ("timeout_seconds", 0),
        ("timeout_seconds", runner._MAX_TIMEOUT_SECONDS + 0.1),
        ("stdout_cap_bytes", True),
        ("stdout_cap_bytes", 0),
        ("stdout_cap_bytes", runner._MAX_TOOL_STDOUT + 1),
        ("stderr_cap_bytes", True),
        ("stderr_cap_bytes", 0),
        ("stderr_cap_bytes", runner._MAX_TOOL_STDERR + 1),
    ),
)
def test_local_capped_executor_rejects_invalid_bounds_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
    field: str,
    value: object,
) -> None:
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("invalid capped bounds reached spawn")
        ),
    )
    kwargs = {
        "timeout_seconds": 1,
        "stdout_cap_bytes": 1,
        "stderr_cap_bytes": 1,
    }
    kwargs[field] = value
    with pytest.raises(ValueError, match=field):
        runner._run_capped((sys.executable,), **kwargs)  # type: ignore[arg-type]


def test_local_capped_executor_rejects_huge_timeout_before_spawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner.subprocess,
        "Popen",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("huge capped timeout reached spawn")
        ),
    )

    with pytest.raises(ValueError, match="timeout_seconds"):
        runner._run_capped(
            (sys.executable,),
            timeout_seconds=10**10_000,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )


@pytest.mark.parametrize(
    ("deadline", "error_type", "message"),
    (
        (100.0, ToolRunnerError, "expired"),
        (400.000_001, ValueError, "within 300 seconds"),
        (10**10_000, ValueError, "finite"),
    ),
    ids=("expired", "over-horizon", "huge-int"),
)
def test_spooled_executor_rejects_unbounded_deadline_before_binding(
    monkeypatch: pytest.MonkeyPatch,
    deadline: int | float,
    error_type: type[BaseException],
    message: str,
) -> None:
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100.0)
    monkeypatch.setattr(
        runner,
        "_prepare_private_spool",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("invalid spooled deadline reached descriptor binding")
        ),
    )

    with pytest.raises(error_type, match=message):
        runner._run_spooled_capped(
            (sys.executable,),
            stdout_fd=3,
            stderr_fd=4,
            deadline_monotonic=deadline,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )


def _private_spool_pair(tmp_path: Path) -> tuple[int, int]:
    descriptors = []
    for name in ("stdout.spool", "stderr.spool"):
        path = tmp_path / name
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        os.chmod(path, 0o600)
        os.unlink(path)
        assert os.fstat(descriptor).st_nlink == 0
        descriptors.append(descriptor)
    return descriptors[0], descriptors[1]


def test_spooled_executor_streams_both_pipes_and_preserves_offsets(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        os.lseek(stdout_fd, 3, os.SEEK_SET)
        os.lseek(stderr_fd, 4, os.SEEK_SET)
        result = runner._run_spooled_capped(
            (
                sys.executable,
                "-c",
                "import os; os.write(1,b'alpha'); os.write(2,b'beta')",
            ),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.returncode == 0
        assert not any(
            (
                result.timed_out,
                result.cancelled,
                result.oversized,
                result.transport_error,
                result.write_error,
            )
        )
        assert result.succeeded
        assert os.pread(stdout_fd, 5, 0) == b"alpha"
        assert os.pread(stderr_fd, 4, 0) == b"beta"
        assert os.lseek(stdout_fd, 0, os.SEEK_CUR) == 3
        assert os.lseek(stderr_fd, 0, os.SEEK_CUR) == 4
        assert result.stdout_sha256 == hashlib.sha256(b"alpha").hexdigest()
        assert result.stderr_sha256 == hashlib.sha256(b"beta").hexdigest()
        assert result.stdout_byte_count == 5
        assert result.stderr_byte_count == 4
        assert (result.stdout_device, result.stdout_inode) == (
            os.fstat(stdout_fd).st_dev,
            os.fstat(stdout_fd).st_ino,
        )
        with pytest.raises(FrozenInstanceError):
            result.stdout_byte_count = 0  # type: ignore[misc]
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_retries_interrupted_normal_wait(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    real_wait = subprocess.Popen.wait
    interrupted = False

    def interrupt_once(
        proc: subprocess.Popen[bytes], timeout: float | None = None
    ) -> int:
        nonlocal interrupted
        if timeout is not None and proc.returncode is None and not interrupted:
            interrupted = True
            raise InterruptedError
        return real_wait(proc, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "wait", interrupt_once)
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "pass"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=16,
            stderr_cap_bytes=16,
        )
        assert interrupted
        assert result.returncode == 0
        assert result.succeeded
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_caps_without_materializing(tmp_path: Path) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "import os; os.write(1,b'x'*8193)"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=4096,
            stderr_cap_bytes=1024,
        )
        assert result.oversized
        assert result.stdout_byte_count == 4097
        assert os.fstat(stdout_fd).st_size == 4097
        assert result.stdout_sha256 == hashlib.sha256(b"x" * 4097).hexdigest()
        assert result.returncode is not None and result.returncode != 0
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_retries_interrupted_pipe_read(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    real_read = runner.os.read
    real_popen = runner.subprocess.Popen
    pipe_fds: set[int] = set()
    interrupted = False

    def interrupt_once(fd: int, byte_count: int) -> bytes:
        nonlocal interrupted
        if fd in pipe_fds and not interrupted:
            interrupted = True
            raise InterruptedError
        return real_read(fd, byte_count)

    def popen(*args: object, **kwargs: object) -> subprocess.Popen[bytes]:
        proc = real_popen(*args, **kwargs)
        assert proc.stdout is not None
        assert proc.stderr is not None
        pipe_fds.update((proc.stdout.fileno(), proc.stderr.fileno()))
        return proc

    monkeypatch.setattr(runner.os, "read", interrupt_once)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "import os; os.write(1, b'ok')"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=16,
            stderr_cap_bytes=16,
        )

        assert interrupted
        assert result.returncode == 0
        assert result.stdout_byte_count == 2
        assert os.pread(stdout_fd, 2, 0) == b"ok"
        assert not result.transport_error
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize(("length", "oversized"), ((4096, False), (4097, True)))
def test_spooled_executor_distinguishes_exact_cap_from_first_excess_byte(
    tmp_path: Path,
    length: int,
    oversized: bool,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        result = runner._run_spooled_capped(
            (
                sys.executable,
                "-c",
                f"import os; os.write(1, b'x' * {length})",
            ),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=4096,
            stderr_cap_bytes=1024,
        )
        assert result.oversized is oversized
        assert result.stdout_byte_count == length
        assert os.fstat(stdout_fd).st_size == length
        assert result.succeeded is (not oversized)
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize("bad_kind", ("linked", "nonempty", "append"))
def test_spooled_executor_rejects_unsafe_regular_file_before_spawn(
    tmp_path: Path,
    bad_kind: str,
) -> None:
    _unused, stderr_fd = _private_spool_pair(tmp_path)
    os.close(_unused)
    path = tmp_path / "bad.spool"
    stdout_fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        if bad_kind != "linked":
            os.unlink(path)
        if bad_kind == "nonempty":
            os.write(stdout_fd, b"x")
        elif bad_kind == "append":
            flags = fcntl.fcntl(stdout_fd, fcntl.F_GETFL)
            fcntl.fcntl(stdout_fd, fcntl.F_SETFL, flags | os.O_APPEND)
        with pytest.raises(ToolRunnerError, match="empty unlinked writable"):
            runner._run_spooled_capped(
                (sys.executable, "-c", "raise SystemExit(99)"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 1,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_does_not_inherit_caller_descriptors(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        os.set_inheritable(stdout_fd, True)
        os.set_inheritable(stderr_fd, True)
        identities = (
            f"{os.fstat(stdout_fd).st_dev}:{os.fstat(stdout_fd).st_ino}",
            f"{os.fstat(stderr_fd).st_dev}:{os.fstat(stderr_fd).st_ino}",
        )
        child = (
            "import os,sys; wanted=set(sys.argv[1:]); seen=set(); "
            "[(lambda s: seen.add(f'{s.st_dev}:{s.st_ino}'))(os.fstat(fd)) "
            "for fd in range(3,256) if (lambda fd: os.path.exists(f'/proc/self/fd/{fd}'))(fd)]; "
            "raise SystemExit(9 if wanted & seen else 0)"
        )
        result = runner._run_spooled_capped(
            (sys.executable, "-c", child, *identities),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.succeeded
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize("fault", ("fsync", "zero_pwrite"))
def test_spooled_executor_fails_closed_on_spool_integrity_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        if fault == "fsync":
            monkeypatch.setattr(
                runner.os,
                "fsync",
                lambda _fd: (_ for _ in ()).throw(OSError("fsync fault")),
            )
        else:
            monkeypatch.setattr(runner.os, "pwrite", lambda *_args: 0)
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "import os; os.write(1,b'x')"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.write_error
        assert not result.succeeded
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize("syscall", ("fsync", "growth_pread"))
def test_spooled_executor_retries_interrupted_attestation_syscall(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    calls = 0
    if syscall == "fsync":
        real_call = runner.os.fsync

        def interrupt_once(fd: int) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError
            real_call(fd)

        monkeypatch.setattr(runner.os, "fsync", interrupt_once)
    else:
        real_call = runner.os.pread

        def interrupt_once(fd: int, byte_count: int, offset: int) -> bytes:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError
            return real_call(fd, byte_count, offset)

        monkeypatch.setattr(runner.os, "pread", interrupt_once)
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "pass"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )

        assert calls >= 2
        assert result.succeeded
        assert not result.write_error
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize("syscall", ("fstat", "lseek"))
def test_spool_binding_recheck_retries_interrupted_snapshot(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    binding = runner._prepare_private_spool(stdout_fd, "stdout")
    calls = 0
    if syscall == "fstat":
        real_fstat = runner.os.fstat

        def interrupt_fstat_once(fd: int) -> os.stat_result:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError
            return real_fstat(fd)

        monkeypatch.setattr(runner.os, "fstat", interrupt_fstat_once)
    else:
        real_lseek = runner.os.lseek

        def interrupt_lseek_once(fd: int, offset: int, whence: int) -> int:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise InterruptedError
            return real_lseek(fd, offset, whence)

        monkeypatch.setattr(runner.os, "lseek", interrupt_lseek_once)
    try:
        assert runner._spool_binding_is_current(binding, 0)
        assert calls >= 2
    finally:
        os.close(binding.held_fd)
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spool_binding_recheck_bounds_repeated_interruptions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    binding = runner._prepare_private_spool(stdout_fd, "stdout")
    calls = 0

    def always_interrupt(_fd: int) -> os.stat_result:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(runner.os, "fstat", always_interrupt)
    try:
        assert not runner._spool_binding_is_current(binding, 0)
        assert calls == 3
    finally:
        os.close(binding.held_fd)
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_partial_pwrite_hashing_uses_zero_copy_suffix_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = bytes(range(256)) * 256
    retained = bytearray()
    offsets: list[int] = []

    def short_write(_fd: int, data: memoryview, offset: int) -> int:
        assert isinstance(data, memoryview)
        written = min(7, len(data))
        retained.extend(data[:written])
        offsets.append(offset)
        return written

    monkeypatch.setattr(runner.os, "pwrite", short_write)
    digest = hashlib.sha256()
    written, complete = runner._pwrite_hashed(
        9,
        raw,
        17,
        digest,
        time.monotonic() + 2,
    )
    assert complete
    assert written == len(raw)
    assert retained == raw
    assert offsets == list(range(17, 17 + len(raw), 7))
    assert digest.digest() == hashlib.sha256(raw).digest()


def test_partial_snapshot_write_uses_zero_copy_suffix_views(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = bytes(range(256)) * 256
    retained = bytearray()

    def short_write(_fd: int, data: memoryview) -> int:
        assert isinstance(data, memoryview)
        written = min(7, len(data))
        retained.extend(data[:written])
        return written

    monkeypatch.setattr(runner.os, "write", short_write)
    runner._write_all(9, raw)
    assert retained == raw


def test_snapshot_write_retries_transient_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = b"snapshot-write"
    retained = bytearray()
    calls = 0

    def interrupt_once(_fd: int, data: memoryview) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        retained.extend(data)
        return len(data)

    monkeypatch.setattr(runner.os, "write", interrupt_once)
    runner._write_all(9, raw)
    assert calls == 2
    assert retained == raw


def test_snapshot_write_bounds_persistent_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def always_interrupt(_fd: int, _data: memoryview) -> int:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(runner.os, "write", always_interrupt)
    with pytest.raises(ToolRunnerError, match="cannot be written"):
        runner._write_all(9, b"snapshot-write")
    assert calls == 3


def test_reusable_snapshot_setup_retries_directory_and_finalization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    real_chmod = os.chmod
    real_fsync = os.fsync
    real_fchmod = os.fchmod
    chmod_calls = 0
    fsync_calls = 0
    fchmod_calls = 0

    def interrupt_chmod_once(path, mode: int) -> None:
        nonlocal chmod_calls
        chmod_calls += 1
        if chmod_calls == 1:
            raise InterruptedError
        real_chmod(path, mode)

    def interrupt_each_fsync_once(fd: int) -> None:
        nonlocal fsync_calls
        fsync_calls += 1
        if fsync_calls in (1, 3):
            raise InterruptedError
        real_fsync(fd)

    def interrupt_fchmod_once(fd: int, mode: int) -> None:
        nonlocal fchmod_calls
        fchmod_calls += 1
        if fchmod_calls == 1:
            raise InterruptedError
        real_fchmod(fd, mode)

    monkeypatch.setattr(runner.os, "chmod", interrupt_chmod_once)
    monkeypatch.setattr(runner.os, "fsync", interrupt_each_fsync_once)
    monkeypatch.setattr(runner.os, "fchmod", interrupt_fchmod_once)
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        assert snapshot._identity.size == len(raw)
    assert chmod_calls == 2
    assert fsync_calls == 4
    assert fchmod_calls == 2


def test_reusable_snapshot_persistent_directory_interruption_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    calls = 0
    directory_path: str | None = None

    def always_interrupt(path, _mode: int) -> None:
        nonlocal calls, directory_path
        calls += 1
        directory_path = os.fspath(path)
        raise InterruptedError

    monkeypatch.setattr(runner.os, "chmod", always_interrupt)
    with pytest.raises(ToolRunnerError, match="cannot be secured"):
        ImmutableObjectDecodeSnapshot(raw, digest)
    assert calls == 3
    assert directory_path is not None
    assert not Path(directory_path).exists()


def test_reusable_snapshot_writer_close_is_never_retried(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    real_open = os.open
    real_close = os.close
    real_close_fds_after_failure = runner._close_fds_after_failure
    writer_fd: int | None = None
    writer_close_calls = 0
    writer_close_failed = False
    directory_path: str | None = None
    rollback_candidates: list[int] = []
    before = set(os.listdir("/proc/self/fd"))

    def tracked_open(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal writer_fd, directory_path
        fd = real_open(path, flags, mode, dir_fd=dir_fd)
        if str(path).endswith("/final.elf") and flags & os.O_WRONLY:
            writer_fd = fd
            directory_path = str(Path(path).parent)
        return fd

    def close_then_fail_writer(fd: int) -> None:
        nonlocal writer_close_calls, writer_close_failed
        real_close(fd)
        if fd == writer_fd and not writer_close_failed:
            writer_close_calls += 1
            writer_close_failed = True
            raise OSError("injected writer close failure")

    def record_rollback(
        primary: BaseException, *fds: int
    ) -> None:
        rollback_candidates.extend(fds)
        real_close_fds_after_failure(primary, *fds)

    monkeypatch.setattr(runner.os, "open", tracked_open)
    monkeypatch.setattr(runner.os, "close", close_then_fail_writer)
    monkeypatch.setattr(runner, "_close_fds_after_failure", record_rollback)
    with pytest.raises(OSError, match="writer close failure"):
        ImmutableObjectDecodeSnapshot(raw, digest)
    assert writer_fd is not None
    assert writer_close_calls == 1
    assert writer_fd not in rollback_candidates
    assert set(os.listdir("/proc/self/fd")) == before
    assert directory_path is not None
    assert not Path(directory_path).exists()


@pytest.mark.parametrize("malformed", (True, 8))
def test_snapshot_write_rejects_malformed_progress(
    monkeypatch: pytest.MonkeyPatch,
    malformed: object,
) -> None:
    monkeypatch.setattr(runner.os, "write", lambda *_args: malformed)
    with pytest.raises(
        ToolRunnerError,
        match="private ELF snapshot write returned invalid progress",
    ):
        runner._write_all(9, b"1234567")


@pytest.mark.parametrize("race", ("deadline", "cancel", "caller_close"))
def test_spooled_executor_rechecks_both_bindings_after_final_fsync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    race: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    event = threading.Event()
    real_fsync = runner.os.fsync
    fake_now = [time.monotonic()]
    calls = 0

    def racing_fsync(fd: int) -> None:
        nonlocal calls
        real_fsync(fd)
        calls += 1
        if calls != 2:
            return
        if race == "deadline":
            fake_now[0] += 2.0
        elif race == "cancel":
            event.set()
        else:
            os.close(stdout_fd)

    monkeypatch.setattr(runner.os, "fsync", racing_fsync)
    if race == "deadline":
        monkeypatch.setattr(runner.time, "monotonic", lambda: fake_now[0])
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", "pass"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=fake_now[0] + 1.0,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
            cancel_event=event,
        )
        assert not result.succeeded
        assert result.write_error
        assert result.timed_out is (race == "deadline")
        assert result.cancelled is (race == "cancel")
    finally:
        for fd in (stdout_fd, stderr_fd):
            try:
                os.close(fd)
            except OSError:
                pass


@pytest.mark.parametrize(
    "setup_fault",
    ("popen", "selector", "interrupt", "selector_close", "stream_close"),
)
def test_spooled_executor_closes_held_fds_on_setup_or_runtime_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    setup_fault: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    before = set(os.listdir("/proc/self/fd"))
    try:
        if setup_fault == "popen":
            monkeypatch.setattr(
                runner.subprocess,
                "Popen",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("boom")),
            )
            expected = OSError
        elif setup_fault == "selector":
            monkeypatch.setattr(
                runner.selectors,
                "DefaultSelector",
                lambda: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            expected = RuntimeError
        elif setup_fault == "interrupt":
            monkeypatch.setattr(
                runner.os,
                "pwrite",
                lambda *_args: (_ for _ in ()).throw(KeyboardInterrupt()),
            )
            expected = KeyboardInterrupt
        elif setup_fault == "selector_close":
            real_factory = runner.selectors.DefaultSelector

            class CloseBombSelector:
                def __init__(self) -> None:
                    self._inner = real_factory()

                def __getattr__(self, name: str) -> object:
                    return getattr(self._inner, name)

                def close(self) -> None:
                    self._inner.close()
                    raise RuntimeError("selector close boom")

            monkeypatch.setattr(
                runner.selectors, "DefaultSelector", CloseBombSelector
            )
            expected = RuntimeError
        else:
            real_popen = runner.subprocess.Popen

            class CloseBombStream:
                def __init__(self, inner: object) -> None:
                    self._inner = inner

                def fileno(self) -> int:
                    return self._inner.fileno()  # type: ignore[attr-defined,no-any-return]

                def close(self) -> None:
                    self._inner.close()  # type: ignore[attr-defined]
                    raise RuntimeError("stream close boom")

            def close_bomb_popen(*args: object, **kwargs: object) -> object:
                proc = real_popen(*args, **kwargs)
                proc.stdout = CloseBombStream(proc.stdout)
                return proc

            monkeypatch.setattr(runner.subprocess, "Popen", close_bomb_popen)
            expected = RuntimeError
        with pytest.raises(expected):
            runner._run_spooled_capped(
                (sys.executable, "-c", "import os; os.write(1,b'x')"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_attempts_both_held_fd_closes_after_close_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    bindings: list[runner._SpoolBinding] = []
    real_prepare = runner._prepare_private_spool
    real_close = runner.os.close
    cleanup_failure = OSError("held fd close boom")
    attempted: list[int] = []

    def record_prepare(fd: int, label: str) -> runner._SpoolBinding:
        binding = real_prepare(fd, label)
        bindings.append(binding)
        return binding

    def fail_first_held_close(fd: int) -> None:
        if len(bindings) == 2 and fd == bindings[0].held_fd:
            attempted.append(fd)
            raise cleanup_failure
        if len(bindings) == 2 and fd == bindings[1].held_fd:
            attempted.append(fd)
        real_close(fd)

    monkeypatch.setattr(runner, "_prepare_private_spool", record_prepare)
    monkeypatch.setattr(runner.os, "close", fail_first_held_close)
    try:
        with pytest.raises(OSError) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is cleanup_failure
        assert attempted == [binding.held_fd for binding in bindings]
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        if bindings:
            real_close(bindings[0].held_fd)
        real_close(stdout_fd)
        real_close(stderr_fd)


def test_spooled_executor_preserves_attestation_error_after_close_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    bindings: list[runner._SpoolBinding] = []
    attempted: list[int] = []
    real_prepare = runner._prepare_private_spool
    real_close = runner.os.close
    attestation_failure = RuntimeError("attestation boom")
    cleanup_failure = OSError("held close boom")

    def record_prepare(fd: int, label: str) -> runner._SpoolBinding:
        binding = real_prepare(fd, label)
        bindings.append(binding)
        return binding

    def fail_attestation(*_args: object, **_kwargs: object) -> bool:
        raise attestation_failure

    def close_then_fail_first(fd: int) -> None:
        if len(bindings) == 2 and fd in {binding.held_fd for binding in bindings}:
            attempted.append(fd)
        real_close(fd)
        if len(bindings) == 2 and fd == bindings[0].held_fd:
            raise cleanup_failure

    monkeypatch.setattr(runner, "_prepare_private_spool", record_prepare)
    monkeypatch.setattr(runner, "_attest_spool", fail_attestation)
    monkeypatch.setattr(runner.os, "close", close_then_fail_first)
    try:
        with pytest.raises(RuntimeError) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is attestation_failure
        assert raised.value.__notes__ == [
            "descriptor rollback also failed: OSError('held close boom')"
        ]
        assert attempted == [binding.held_fd for binding in bindings]
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        for binding in bindings:
            try:
                real_close(binding.held_fd)
            except OSError:
                pass
        real_close(stdout_fd)
        real_close(stderr_fd)


def test_spooled_executor_preserves_first_cleanup_error_across_held_closes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    bindings: list[runner._SpoolBinding] = []
    attempted: list[int] = []
    real_prepare = runner._prepare_private_spool
    real_close = runner.os.close
    real_factory = runner.selectors.DefaultSelector
    selector_failure = RuntimeError("selector close boom")
    held_failure = OSError("held close boom")

    class CloseBombSelector:
        def __init__(self) -> None:
            self._inner = real_factory()

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def close(self) -> None:
            self._inner.close()
            raise selector_failure

    def record_prepare(fd: int, label: str) -> runner._SpoolBinding:
        binding = real_prepare(fd, label)
        bindings.append(binding)
        return binding

    def close_then_fail_first(fd: int) -> None:
        if len(bindings) == 2 and fd in {binding.held_fd for binding in bindings}:
            attempted.append(fd)
        real_close(fd)
        if len(bindings) == 2 and fd == bindings[0].held_fd:
            raise held_failure

    monkeypatch.setattr(runner.selectors, "DefaultSelector", CloseBombSelector)
    monkeypatch.setattr(runner, "_prepare_private_spool", record_prepare)
    monkeypatch.setattr(runner.os, "close", close_then_fail_first)
    try:
        with pytest.raises(RuntimeError) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is selector_failure
        assert raised.value.__notes__ == [
            "descriptor rollback also failed: OSError('held close boom')"
        ]
        assert attempted == [binding.held_fd for binding in bindings]
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        for binding in bindings:
            try:
                real_close(binding.held_fd)
            except OSError:
                pass
        real_close(stdout_fd)
        real_close(stderr_fd)


def test_private_spool_rollback_preserves_setup_error_after_close_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    real_dup = runner.os.dup
    real_close = runner.os.close
    duplicated: list[int] = []
    setup_failure = RuntimeError("set-inheritable boom")
    cleanup_failure = OSError("duplicate close boom")

    def record_dup(fd: int) -> int:
        duplicated_fd = real_dup(fd)
        duplicated.append(duplicated_fd)
        return duplicated_fd

    def fail_setup(_fd: int, _inheritable: bool) -> None:
        raise setup_failure

    def close_then_fail(fd: int) -> None:
        real_close(fd)
        if duplicated and fd == duplicated[-1]:
            raise cleanup_failure

    monkeypatch.setattr(runner.os, "dup", record_dup)
    monkeypatch.setattr(runner.os, "set_inheritable", fail_setup)
    monkeypatch.setattr(runner.os, "close", close_then_fail)
    try:
        with pytest.raises(RuntimeError) as raised:
            runner._prepare_private_spool(stdout_fd, "stdout")
        assert raised.value is setup_failure
        assert raised.value.__notes__ == [
            "descriptor rollback also failed: OSError('duplicate close boom')"
        ]
        assert len(duplicated) == 1
        with pytest.raises(OSError):
            runner.os.fstat(duplicated[0])
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        real_close(stdout_fd)
        real_close(stderr_fd)


@pytest.mark.parametrize(
    "syscall",
    ("fstat", "fcntl", "lseek", "dup", "set_inheritable"),
)
def test_private_spool_setup_retries_transient_interruption(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    syscall: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    calls = 0
    if syscall == "fstat":
        real_call = runner.os.fstat
        target = runner.os
    elif syscall == "fcntl":
        real_call = runner.fcntl.fcntl
        target = runner.fcntl
    elif syscall == "lseek":
        real_call = runner.os.lseek
        target = runner.os
    elif syscall == "dup":
        real_call = runner.os.dup
        target = runner.os
    else:
        real_call = runner.os.set_inheritable
        target = runner.os

    def interrupt_once(*args: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        return real_call(*args)  # type: ignore[call-arg]

    monkeypatch.setattr(target, syscall, interrupt_once)
    binding: runner._SpoolBinding | None = None
    try:
        binding = runner._prepare_private_spool(stdout_fd, "stdout")
        assert calls >= 2
        assert runner._spool_binding_is_current(binding, 0)
    finally:
        if binding is not None:
            os.close(binding.held_fd)
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_private_spool_setup_bounds_interruption_and_closes_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    before = set(os.listdir("/proc/self/fd"))
    calls = 0

    def always_interrupt(_fd: int, _inheritable: bool) -> None:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(runner.os, "set_inheritable", always_interrupt)
    try:
        with pytest.raises(InterruptedError):
            runner._prepare_private_spool(stdout_fd, "stdout")
        assert calls == 3
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_preserves_stderr_setup_error_after_cleanup_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    real_prepare = runner._prepare_private_spool
    real_close = runner.os.close
    binding: runner._SpoolBinding | None = None
    setup_failure = RuntimeError("stderr bind boom")
    cleanup_failure = OSError("stdout held close boom")

    def fail_second_prepare(fd: int, label: str) -> runner._SpoolBinding:
        nonlocal binding
        if label == "stderr":
            raise setup_failure
        binding = real_prepare(fd, label)
        return binding

    def close_then_fail(fd: int) -> None:
        real_close(fd)
        if binding is not None and fd == binding.held_fd:
            raise cleanup_failure

    monkeypatch.setattr(runner, "_prepare_private_spool", fail_second_prepare)
    monkeypatch.setattr(runner.os, "close", close_then_fail)
    try:
        with pytest.raises(RuntimeError) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is setup_failure
        assert raised.value.__notes__ == [
            "descriptor rollback also failed: OSError('stdout held close boom')"
        ]
        assert binding is not None
        with pytest.raises(OSError):
            runner.os.fstat(binding.held_fd)
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        real_close(stdout_fd)
        real_close(stderr_fd)


def test_spooled_executor_preserves_runtime_error_after_reap_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    before = set(os.listdir("/proc/self/fd"))
    real_reap = runner._spool_reap
    runtime_failure = KeyboardInterrupt()
    cleanup_failure = RuntimeError("reap boom")

    def fail_write(*_args: object) -> int:
        raise runtime_failure

    def reap_then_fail(proc: subprocess.Popen[bytes]) -> bool:
        real_reap(proc)
        raise cleanup_failure

    monkeypatch.setattr(runner.os, "pwrite", fail_write)
    monkeypatch.setattr(runner, "_spool_reap", reap_then_fail)
    try:
        with pytest.raises(KeyboardInterrupt) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "import os; os.write(1, b'x')"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is runtime_failure
        assert raised.value.__notes__ == [
            "process reap rollback also failed: RuntimeError('reap boom')"
        ]
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_records_unproved_reap_on_runtime_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    before = set(os.listdir("/proc/self/fd"))
    real_reap = runner._spool_reap
    runtime_failure = KeyboardInterrupt()

    def fail_write(*_args: object) -> int:
        raise runtime_failure

    def reap_but_withhold_proof(proc: subprocess.Popen[bytes]) -> bool:
        assert real_reap(proc)
        return False

    monkeypatch.setattr(runner.os, "pwrite", fail_write)
    monkeypatch.setattr(runner, "_spool_reap", reap_but_withhold_proof)
    try:
        with pytest.raises(KeyboardInterrupt) as raised:
            runner._run_spooled_capped(
                (sys.executable, "-c", "import os; os.write(1, b'x')"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
            )
        assert raised.value is runtime_failure
        assert raised.value.__notes__ == [
            "process reap rollback also failed: "
            "ToolRunnerError('process group cleanup could not be proven')"
        ]
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_group_control_retries_transient_interruptions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242

        def __init__(self) -> None:
            self.direct_kills = 0

        def kill(self) -> None:
            self.direct_kills += 1

    proc = Proc()
    kill_calls = 0

    def interrupt_group_once(_process_group: int, _signal: int) -> None:
        nonlocal kill_calls
        kill_calls += 1
        if kill_calls == 1:
            raise InterruptedError

    monkeypatch.setattr(runner.os, "killpg", interrupt_group_once)
    runner._kill_group(proc)  # type: ignore[arg-type]

    assert kill_calls == 2
    assert proc.direct_kills == 0


def test_local_reap_reports_persistent_wait_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242
        returncode = None

        def __init__(self) -> None:
            self.waits = 0

        def wait(self, *, timeout: float) -> int:
            assert timeout == 2.0
            self.waits += 1
            raise subprocess.TimeoutExpired(("tool",), timeout)

    proc = Proc()
    kills: list[Proc] = []
    monkeypatch.setattr(runner, "_kill_group", lambda value: kills.append(value))

    assert not runner._reap_after_kill(proc)  # type: ignore[arg-type]
    assert kills == [proc, proc]
    assert proc.waits == 2


def test_normal_wait_interruption_does_not_extend_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        def __init__(self) -> None:
            self.waits = 0

        def wait(self, *, timeout: float) -> int:
            assert timeout == 0.5
            self.waits += 1
            raise InterruptedError

    ticks = iter((10.0, 10.5))
    proc = Proc()
    monkeypatch.setattr(runner.time, "monotonic", lambda: next(ticks))

    assert not runner._wait_until_deadline(  # type: ignore[arg-type]
        proc, 10.5
    )
    assert proc.waits == 1


@pytest.mark.parametrize("returncode", (None, True, "0"))
def test_normal_wait_rejects_nonexact_exit_status(
    monkeypatch: pytest.MonkeyPatch,
    returncode: object,
) -> None:
    class Proc:
        def __init__(self) -> None:
            self.returncode = returncode

        def wait(self, *, timeout: float) -> None:
            assert timeout == 0.5

    monkeypatch.setattr(runner.time, "monotonic", lambda: 10.0)

    with pytest.raises(
        ToolRunnerError, match="wait returned without an exact exit status"
    ):
        runner._wait_until_deadline(Proc(), 10.5)  # type: ignore[arg-type]


def test_zero_time_exit_poll_retries_transient_interruption() -> None:
    class Proc:
        returncode: int | None = None

        def __init__(self) -> None:
            self.waits = 0

        def wait(self, *, timeout: float) -> int:
            assert timeout == 0
            self.waits += 1
            if self.waits == 1:
                raise InterruptedError
            self.returncode = 0
            return self.returncode

    proc = Proc()

    assert runner._poll_exit(proc)  # type: ignore[arg-type]
    assert proc.waits == 2


def test_zero_time_exit_poll_rejects_missing_status() -> None:
    class Proc:
        returncode = None

        def wait(self, *, timeout: float) -> None:
            assert timeout == 0

    with pytest.raises(
        ToolRunnerError, match="wait returned without an exact exit status"
    ):
        runner._poll_exit(Proc())  # type: ignore[arg-type]


def test_local_reap_retries_transient_wait_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242
        returncode = None

        def __init__(self) -> None:
            self.waits = 0

        def wait(self, *, timeout: float) -> int:
            assert timeout == 2.0
            self.waits += 1
            if self.waits == 1:
                raise InterruptedError
            self.returncode = -9
            return self.returncode

    proc = Proc()
    kills: list[Proc] = []
    monkeypatch.setattr(runner, "_kill_group", lambda value: kills.append(value))
    monkeypatch.setattr(runner, "_group_is_absent", lambda _group: True)

    assert runner._reap_after_kill(proc)  # type: ignore[arg-type]
    assert kills == [proc]
    assert proc.waits == 2


def test_group_control_retries_interrupted_direct_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242

        def __init__(self) -> None:
            self.direct_kills = 0

        def kill(self) -> None:
            self.direct_kills += 1
            if self.direct_kills == 1:
                raise InterruptedError

    proc = Proc()
    monkeypatch.setattr(
        runner.os,
        "killpg",
        lambda *_args: (_ for _ in ()).throw(PermissionError),
    )

    runner._kill_group(proc)  # type: ignore[arg-type]

    assert proc.direct_kills == 2


def test_group_absence_probe_retries_transient_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def interrupt_then_absent(_process_group: int, _signal: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        raise ProcessLookupError

    monkeypatch.setattr(runner.os, "killpg", interrupt_then_absent)

    assert runner._group_is_absent(4242)
    assert calls == 2


def test_spool_reap_probe_retries_transient_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 4242
        returncode = -9

        def wait(self, *, timeout: float) -> int:
            assert timeout == 2.0
            return self.returncode

    calls = 0

    def interrupt_then_absent(_process_group: int, _signal: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        raise ProcessLookupError

    monkeypatch.setattr(runner, "_kill_group", lambda _proc: None)
    monkeypatch.setattr(runner.os, "killpg", interrupt_then_absent)

    assert runner._spool_reap(Proc())  # type: ignore[arg-type]
    assert calls == 2


def test_spooled_executor_proves_pipe_holding_grandchild_is_gone(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    pid_path = tmp_path / "grandchild.pid"
    child = (
        "import os,sys,time; pid=os.fork(); "
        "pid and os._exit(0); "
        "open(sys.argv[1],'w').write(str(os.getpid())); time.sleep(10)"
    )
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", child, str(pid_path)),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 0.2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.timed_out
        grandchild_pid = int(pid_path.read_text(encoding="ascii"))
        assert not Path(f"/proc/{grandchild_pid}").exists()
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_rejects_live_grandchild_after_clean_pipe_eof(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    pid_path = tmp_path / "detached-grandchild.pid"
    child = (
        "import os,sys,time; pid=os.fork(); "
        "pid and os._exit(0); fd=os.open(sys.argv[1],os.O_WRONLY|os.O_CREAT,0o600); "
        "os.write(fd,str(os.getpid()).encode()); os.fsync(fd); os.close(fd); "
        "os.close(1); os.close(2); time.sleep(10)"
    )
    try:
        result = runner._run_spooled_capped(
            (sys.executable, "-c", child, str(pid_path)),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.returncode == 0
        assert result.transport_error
        assert not result.succeeded
        grandchild_pid = int(pid_path.read_text(encoding="ascii"))
        assert not Path(f"/proc/{grandchild_pid}").exists()
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_timeout_and_cancel_kill_process_group(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        timed = runner._run_spooled_capped(
            (sys.executable, "-c", "import time; time.sleep(10)"),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 0.05,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert timed.timed_out
        assert timed.returncode is not None and timed.returncode != 0

        event = threading.Event()
        timer = threading.Timer(0.05, event.set)
        timer.start()
        try:
            cancelled = runner._run_spooled_capped(
                (sys.executable, "-c", "import time; time.sleep(10)"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 2,
                stdout_cap_bytes=1024,
                stderr_cap_bytes=1024,
                cancel_event=event,
            )
        finally:
            timer.cancel()
        assert cancelled.cancelled
        assert cancelled.returncode is not None and cancelled.returncode != 0
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


@pytest.mark.parametrize("fault", ("read", "write"))
def test_spooled_executor_fails_closed_on_transport_or_write_fault(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        if fault == "read":
            real_read = runner.os.read

            def fail_stream_read(fd: int, size: int) -> bytes:
                if size == 65_536:
                    raise OSError("read fault")
                return real_read(fd, size)

            monkeypatch.setattr(
                runner.os,
                "read",
                fail_stream_read,
            )
        else:
            monkeypatch.setattr(
                runner.os,
                "pwrite",
                lambda *_args: (_ for _ in ()).throw(OSError("write fault")),
            )
        result = runner._run_spooled_capped(
            (
                sys.executable,
                "-c",
                "import os,time; os.write(1,b'x'); time.sleep(10)",
            ),
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
        assert result.transport_error is (fault == "read")
        assert result.write_error is (fault == "write")
        assert result.returncode is not None and result.returncode != 0
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_spooled_executor_rejects_alias_and_nonprivate_descriptors(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    try:
        with pytest.raises(ToolRunnerError, match="must differ"):
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stdout_fd,
                deadline_monotonic=time.monotonic() + 1,
                stdout_cap_bytes=1,
                stderr_cap_bytes=1,
            )
        os.fchmod(stderr_fd, 0o644)
        with pytest.raises(ToolRunnerError, match="empty unlinked writable"):
            runner._run_spooled_capped(
                (sys.executable, "-c", "pass"),
                stdout_fd=stdout_fd,
                stderr_fd=stderr_fd,
                deadline_monotonic=time.monotonic() + 1,
                stdout_cap_bytes=1,
                stderr_cap_bytes=1,
            )
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)


def test_capped_executor_reaps_when_selector_setup_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Proc:
        pid = 999_999_999
        stdout = None
        stderr = None
        returncode = None

    proc = Proc()
    reaped = []
    monkeypatch.setattr(runner.subprocess, "Popen", lambda *_args, **_kwargs: proc)
    monkeypatch.setattr(
        runner.selectors,
        "DefaultSelector",
        lambda: (_ for _ in ()).throw(RuntimeError("selector setup failed")),
    )
    monkeypatch.setattr(runner, "_reap_after_kill", lambda value: reaped.append(value))

    with pytest.raises(RuntimeError, match="selector setup failed") as raised:
        runner._run_capped(
            ("/unused",),
            timeout_seconds=1,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )
    assert reaped == [proc]
    assert raised.value.__notes__ == [
        "process reap rollback also failed: "
        "ToolRunnerError('process group cleanup could not be proven')"
    ]


def test_capped_executor_closes_both_streams_after_selector_close_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_selector = runner.selectors.DefaultSelector
    real_popen = runner.subprocess.Popen
    cleanup_failure = RuntimeError("selector close failed")
    events: list[str] = []

    class Selector:
        def __init__(self) -> None:
            self._inner = real_selector()

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def close(self) -> None:
            self._inner.close()
            events.append("selector")
            raise cleanup_failure

    class Stream:
        def __init__(self, name: str, inner: object) -> None:
            self._name = name
            self._inner = inner

        def fileno(self) -> int:
            return self._inner.fileno()  # type: ignore[attr-defined,no-any-return]

        def close(self) -> None:
            self._inner.close()  # type: ignore[attr-defined]
            events.append(self._name)

    def popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)
        proc.stdout = Stream("stdout", proc.stdout)
        proc.stderr = Stream("stderr", proc.stderr)
        return proc

    monkeypatch.setattr(runner.selectors, "DefaultSelector", Selector)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)

    with pytest.raises(RuntimeError) as observed:
        runner._run_capped(
            (sys.executable, "-c", "pass"),
            timeout_seconds=2,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )

    assert observed.value is cleanup_failure
    assert events == ["selector", "stdout", "stderr"]


def test_capped_executor_preserves_runtime_error_across_all_cleanup_faults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_selector = runner.selectors.DefaultSelector
    real_popen = runner.subprocess.Popen
    real_reap = runner._reap_after_kill
    runtime_failure = KeyboardInterrupt()
    reap_failure = RuntimeError("reap boom")
    selector_failure = RuntimeError("selector close boom")
    stream_failure = OSError("stdout close boom")
    events: list[str] = []

    class Selector:
        def __init__(self) -> None:
            self._inner = real_selector()

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def select(self, _timeout: float) -> object:
            raise runtime_failure

        def close(self) -> None:
            self._inner.close()
            events.append("selector")
            raise selector_failure

    class Stream:
        def __init__(self, name: str, inner: object) -> None:
            self._name = name
            self._inner = inner

        def fileno(self) -> int:
            return self._inner.fileno()  # type: ignore[attr-defined,no-any-return]

        def close(self) -> None:
            self._inner.close()  # type: ignore[attr-defined]
            events.append(self._name)
            if self._name == "stdout":
                raise stream_failure

    def popen(*args: object, **kwargs: object) -> object:
        proc = real_popen(*args, **kwargs)
        proc.stdout = Stream("stdout", proc.stdout)
        proc.stderr = Stream("stderr", proc.stderr)
        return proc

    def reap_then_fail(proc: subprocess.Popen[bytes]) -> None:
        real_reap(proc)
        raise reap_failure

    monkeypatch.setattr(runner.selectors, "DefaultSelector", Selector)
    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner, "_reap_after_kill", reap_then_fail)

    with pytest.raises(KeyboardInterrupt) as observed:
        runner._run_capped(
            (sys.executable, "-c", "import time; time.sleep(10)"),
            timeout_seconds=2,
            stdout_cap_bytes=1,
            stderr_cap_bytes=1,
        )

    assert observed.value is runtime_failure
    assert observed.value.__notes__ == [
        "process reap rollback also failed: RuntimeError('reap boom')",
        "selector rollback also failed: RuntimeError('selector close boom')",
        "stdout stream rollback also failed: OSError('stdout close boom')",
    ]
    assert events == ["selector", "stdout", "stderr"]


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit immutable-Docker reference-lane check",
)
def test_live_immutable_docker_runner_binds_snapshot_and_e8(
    tmp_path: Path,
) -> None:
    docker = shutil.which("docker")
    gcc = shutil.which("gcc")
    if docker is None or gcc is None:
        pytest.skip("Docker and GCC are required")
    image = LIVE_IMAGE
    inspected = subprocess.run(
        [docker, "image", "inspect", "--format={{.Id}}", image],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if inspected.returncode != 0 or inspected.stdout.strip() != image:
        pytest.skip("immutable verifier image is unavailable")
    source = tmp_path / "runner.c"
    binary = tmp_path / "runner"
    source.write_text(
        "__attribute__((noinline)) int target(int x) { return x + 1; }\n"
        "__attribute__((noinline)) int wrapper(void) { return target(1); }\n"
        "int main(void) { return wrapper() != 2; }\n",
        encoding="ascii",
    )
    compiled = subprocess.run(
        [
            gcc,
            "-std=c11",
            "-O1",
            "-fno-inline",
            "-fno-optimize-sibling-calls",
            "-fcf-protection=full",
            "-mshstk",
            "-no-pie",
            "-Wl,-z,shstk",
            "-Wl,--build-id=none",
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert compiled.returncode == 0, compiled.stderr

    with hold_final_elf_manifest(
        binary,
        contract=RunnerContract(image, TOOLS),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _docker_client=docker,
    ) as held:
        assert held.attest() == held.manifest.elf_sha256
        assert held.direct_call.call_rip + 5 == held.direct_call.return_rip
        assert held.direct_call.target_rip != held.direct_call.wrapper_rip


@pytest.mark.skipif(
    os.environ.get("STRICT_C_LIVE_DOCKER_TESTS") != "1",
    reason="explicit static-sanitizer ranged-disassembly check",
)
def test_live_ranged_runner_handles_static_sanitizer_elf(
    tmp_path: Path,
) -> None:
    """Pin capacity: whole-image objdump exceeds 8 MiB for this ELF."""
    docker = shutil.which("docker")
    gcc = shutil.which("gcc")
    if docker is None or gcc is None:
        pytest.skip("Docker and GCC are required")
    inspected = subprocess.run(
        [docker, "image", "inspect", "--format={{.Id}}", LIVE_IMAGE],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if inspected.returncode != 0 or inspected.stdout.strip() != LIVE_IMAGE:
        pytest.skip("immutable verifier image is unavailable")
    source = tmp_path / "static_runner.c"
    binary = tmp_path / "static_runner"
    source.write_text(
        "__attribute__((noinline)) int target(int x) { "
        "volatile int y = x + 1; return y; }\n"
        "__attribute__((noinline)) int wrapper(void) { return target(1); }\n"
        "int main(void) { return wrapper() != 2; }\n",
        encoding="ascii",
    )
    compiled = subprocess.run(
        [
            gcc,
            "-std=c11",
            "-O1",
            "-fno-inline",
            "-fno-optimize-sibling-calls",
            "-fsanitize=address,undefined",
            "-fno-sanitize-recover=all",
            "-static-libasan",
            "-static-libubsan",
            "-fcf-protection=full",
            "-mshstk",
            "-no-pie",
            "-Wl,-z,shstk",
            "-Wl,--build-id=none",
            str(source),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if compiled.returncode != 0:
        pytest.skip("static sanitizer toolchain is unavailable")

    with hold_final_elf_manifest(
        binary,
        contract=RunnerContract(LIVE_IMAGE, TOOLS, timeout_seconds=15.0),
        direct_call=DirectCallRequirement("main", "wrapper", "target"),
        _docker_client=docker,
    ) as held:
        assert len(held.manifest.instructions) < 1_000
        assert held.direct_call.call_rip + 5 == held.direct_call.return_rip


def decode_request(elf_bytes: bytes, *, elf_type: str = "ET_EXEC"):
    return ImmutableObjectDecodeRequest(
        0,
        "/sbx/app",
        hashlib.sha256(elf_bytes).hexdigest(),
        elf_type,
        (ExactSpan(0x401000, 0x40100B),),
    )


def test_raw_object_exact_span_decoder_binds_private_immutable_tool_run() -> None:
    raw = make_elf()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    executor = FakeExecutor(objdump_text=root_text)

    result = decode_immutable_object_spans(
        raw,
        request=decode_request(raw),
        contract=contract(),
        _executor=executor,
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )

    assert result.request.object_index == 0
    assert result.manifest.elf_sha256 == hashlib.sha256(raw).hexdigest()
    assert result.manifest.spans == (ExactSpan(0x401000, 0x40100B),)
    assert result.immutable_tool_provenance_bound is True
    assert result.selected_spans_complete is True
    assert result.whole_object_complete is False
    assert result.non_authoritative is True
    assert len(executor.commands) == 3
    assert not any("/usr/bin/nm" in command for command in executor.commands[1:])
    ranged = executor.commands[-1]
    assert ranged[-2:] == ("0x401000", "0x40100b")
    assert len(set(executor.mount_digests)) == 1


def test_raw_object_decoder_reuses_bound_readelf_preamble() -> None:
    raw = make_elf()
    request = decode_request(raw)
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    first_executor = FakeExecutor(objdump_text=root_text)
    first = decode_immutable_object_spans(
        raw,
        request=request,
        contract=contract(),
        _executor=first_executor,
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    second_executor = FakeExecutor(objdump_text=root_text)
    second = decode_immutable_object_spans(
        raw,
        request=request,
        contract=contract(),
        preamble=first.preamble,
        _executor=second_executor,
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )

    assert second.preamble is first.preamble
    assert not any(
        "/usr/bin/readelf" in row and "-hW" in row
        for row in second_executor.commands
    )
    assert sum(
        runner._RANGED_OBJDUMP_SCRIPT in row
        for row in second_executor.commands
    ) == 1
    assert second_executor.mount_digests
    assert set(second_executor.mount_digests) == {
        hashlib.sha256(raw).hexdigest()
    }


def test_raw_object_decoder_reuses_one_held_snapshot() -> None:
    raw = make_elf()
    request = decode_request(raw)
    digest = hashlib.sha256(raw).hexdigest()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    try:
        paths: list[str] = []
        preamble = None
        for _ in range(2):
            executor = FakeExecutor(objdump_text=root_text)
            result = decode_immutable_object_spans(
                raw,
                request=request,
                contract=contract(),
                preamble=preamble,
                snapshot=snapshot,
                _executor=executor,
                _cleanup=lambda *_args: None,
                _docker_client="/usr/bin/docker",
            )
            preamble = result.preamble
            mount = next(
                part for command in executor.commands for part in command
                if part.endswith(":/sbx/final.elf:ro")
            )
            paths.append(mount.split(":", 1)[0])
        assert paths[0] == paths[1]
        assert Path(paths[0]).is_file()
    finally:
        snapshot.close()
    assert not Path(paths[0]).exists()


def test_reusable_snapshot_borrow_does_not_materialize_whole_elf(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        monkeypatch.setattr(
            runner,
            "_read_fd",
            lambda *_args: (_ for _ in ()).throw(
                AssertionError("whole-ELF materialization is forbidden")
            ),
        )
        with snapshot.borrow(raw, digest) as (_path, fd, identity):
            assert fd >= 0
            assert identity.size == len(raw)


def test_snapshot_duplicate_retries_and_reattests_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_dup = os.dup
    real_set_inheritable = os.set_inheritable
    real_fstat = os.fstat
    dup_calls = 0
    inheritable_calls = 0
    fstat_calls = 0

    def interrupt_dup_once(fd: int) -> int:
        nonlocal dup_calls
        dup_calls += 1
        if dup_calls == 1:
            raise InterruptedError
        return real_dup(fd)

    def interrupt_inheritable_once(fd: int, inheritable: bool) -> None:
        nonlocal inheritable_calls
        inheritable_calls += 1
        if inheritable_calls == 1:
            raise InterruptedError
        real_set_inheritable(fd, inheritable)

    def interrupt_fstat_once(fd: int) -> os.stat_result:
        nonlocal fstat_calls
        fstat_calls += 1
        if fstat_calls == 1:
            raise InterruptedError
        return real_fstat(fd)

    monkeypatch.setattr(runner.os, "dup", interrupt_dup_once)
    monkeypatch.setattr(runner.os, "set_inheritable", interrupt_inheritable_once)
    monkeypatch.setattr(runner.os, "fstat", interrupt_fstat_once)
    duplicate = -1
    try:
        duplicate = runner._duplicate_snapshot_fd(
            snapshot._fd, snapshot._identity
        )
        assert dup_calls == 2
        assert inheritable_calls == 2
        assert fstat_calls == 2
        assert os.get_inheritable(duplicate) is False
    finally:
        if duplicate >= 0:
            os.close(duplicate)
        snapshot.close()


def test_snapshot_duplicate_persistent_setup_failure_closes_fd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    before = set(os.listdir("/proc/self/fd"))
    calls = 0

    def always_interrupt(_fd: int, _inheritable: bool) -> None:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(runner.os, "set_inheritable", always_interrupt)
    try:
        with pytest.raises(InterruptedError):
            runner._duplicate_snapshot_fd(snapshot._fd, snapshot._identity)
        assert calls == 3
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        snapshot.close()


def test_snapshot_duplicate_identity_mismatch_closes_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    other = tmp_path / "other"
    other.write_bytes(b"different")
    other_fd = os.open(other, os.O_RDONLY)
    other_stat = os.fstat(other_fd)
    before = set(os.listdir("/proc/self/fd"))

    monkeypatch.setattr(runner.os, "fstat", lambda _fd: other_stat)
    try:
        with pytest.raises(ToolRunnerError, match="changed identity"):
            runner._duplicate_snapshot_fd(snapshot._fd, snapshot._identity)
        assert set(os.listdir("/proc/self/fd")) == before
    finally:
        monkeypatch.undo()
        os.close(other_fd)
        snapshot.close()


@pytest.mark.parametrize("fd", [2, True])
def test_snapshot_duplicate_rejects_invalid_fd(fd: int) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    try:
        with pytest.raises(TypeError, match="malformed"):
            runner._duplicate_snapshot_fd(fd, snapshot._identity)
    finally:
        snapshot.close()


def test_reusable_snapshot_borrow_preserves_body_error_after_close_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_dup = runner.os.dup
    real_close = runner.os.close
    duplicate_fd: int | None = None
    close_failed = False
    body_failure = RuntimeError("borrow body boom")
    close_failure = OSError("duplicate close boom")

    def record_dup(fd: int) -> int:
        nonlocal duplicate_fd
        duplicate_fd = real_dup(fd)
        return duplicate_fd

    def close_then_fail_duplicate(fd: int) -> None:
        nonlocal close_failed
        real_close(fd)
        if fd == duplicate_fd and not close_failed:
            close_failed = True
            raise close_failure

    monkeypatch.setattr(runner.os, "dup", record_dup)
    monkeypatch.setattr(runner.os, "close", close_then_fail_duplicate)
    try:
        with pytest.raises(RuntimeError) as observed:
            with snapshot.borrow(raw, digest):
                raise body_failure
        assert observed.value is body_failure
        assert observed.value.__notes__ == [
            "descriptor rollback also failed: OSError('duplicate close boom')"
        ]
    finally:
        monkeypatch.setattr(runner.os, "close", real_close)
        snapshot.close()


def test_reusable_snapshot_context_preserves_body_error_after_cleanup_fault() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    directory = snapshot._directory
    assert directory is not None
    body_failure = RuntimeError("snapshot body boom")
    cleanup_failure = OSError("snapshot cleanup boom")

    class FailOnceCleanup:
        def __init__(self) -> None:
            self.failed = False

        def cleanup(self) -> None:
            directory.cleanup()
            if not self.failed:
                self.failed = True
                raise cleanup_failure

    snapshot._directory = FailOnceCleanup()
    with pytest.raises(RuntimeError) as observed:
        with snapshot:
            raise body_failure
    assert observed.value is body_failure
    assert observed.value.__notes__ == [
        "snapshot context rollback also failed: "
        "OSError('snapshot cleanup boom')"
    ]
    snapshot.close()
    assert snapshot._directory is None


@pytest.mark.parametrize(
    "attest",
    (
        lambda snapshot, raw, digest: runner._read_fd(
            snapshot._fd, len(raw)
        ),
        lambda snapshot, _raw, digest: runner._check_snapshot_digest(
            snapshot._fd, snapshot._path, snapshot._identity, digest
        ),
        lambda snapshot, raw, digest: runner._check_snapshot_matches(
            snapshot._fd, snapshot._path, snapshot._identity, digest, raw
        ),
    ),
)
def test_snapshot_growth_probe_translates_descriptor_error(
    monkeypatch: pytest.MonkeyPatch,
    attest,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_pread = os.pread

    def injected_pread(fd: int, count: int, offset: int) -> bytes:
        if count == 1 and offset == len(raw):
            raise OSError("injected final growth probe failure")
        return real_pread(fd, count, offset)

    monkeypatch.setattr(os, "pread", injected_pread)
    try:
        with pytest.raises(
            ToolRunnerError, match="held ELF descriptor cannot be read"
        ) as observed:
            attest(snapshot, raw, digest)
        assert type(observed.value.__cause__) is OSError
    finally:
        snapshot.close()


def test_snapshot_binding_retries_whole_metadata_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_fstat = os.fstat
    real_stat = os.stat
    fstat_calls = 0
    path_stat_calls = 0

    def count_fstat(fd: int) -> os.stat_result:
        nonlocal fstat_calls
        if fd == snapshot._fd:
            fstat_calls += 1
        return real_fstat(fd)

    def interrupt_path_once(path, *args, **kwargs) -> os.stat_result:
        nonlocal path_stat_calls
        if os.fspath(path) == snapshot._path:
            path_stat_calls += 1
            if path_stat_calls == 1:
                raise InterruptedError
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(runner.os, "fstat", count_fstat)
    monkeypatch.setattr(runner.os, "stat", interrupt_path_once)
    try:
        assert runner._require_regular_binding(
            snapshot._fd,
            snapshot._path,
            expected=snapshot._identity,
            snapshot=True,
        ) == snapshot._identity
        assert fstat_calls == 2
        assert path_stat_calls == 2
    finally:
        snapshot.close()


def test_snapshot_binding_bounds_persistent_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_fstat = os.fstat
    fstat_calls = 0
    path_stat_calls = 0

    def count_fstat(fd: int) -> os.stat_result:
        nonlocal fstat_calls
        if fd == snapshot._fd:
            fstat_calls += 1
        return real_fstat(fd)

    real_stat = os.stat

    def bounded_interrupt_path(path, *args, **kwargs) -> os.stat_result:
        nonlocal path_stat_calls
        if os.fspath(path) == snapshot._path:
            path_stat_calls += 1
            raise InterruptedError
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(runner.os, "fstat", count_fstat)
    monkeypatch.setattr(runner.os, "stat", bounded_interrupt_path)
    try:
        with pytest.raises(ToolRunnerError, match="unavailable"):
            runner._require_regular_binding(snapshot._fd, snapshot._path)
        assert fstat_calls == 3
        assert path_stat_calls == 3
    finally:
        snapshot.close()


@pytest.mark.parametrize(
    "attest",
    (
        lambda snapshot, raw, digest: runner._read_fd(snapshot._fd, len(raw)),
        lambda snapshot, _raw, digest: runner._check_snapshot_digest(
            snapshot._fd, snapshot._path, snapshot._identity, digest
        ),
        lambda snapshot, raw, digest: runner._check_snapshot_matches(
            snapshot._fd, snapshot._path, snapshot._identity, digest, raw
        ),
    ),
)
def test_snapshot_reads_retry_transient_interruption(
    monkeypatch: pytest.MonkeyPatch,
    attest,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    real_pread = os.pread
    calls = 0

    def interrupt_once(fd: int, count: int, offset: int) -> bytes:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise InterruptedError
        return real_pread(fd, count, offset)

    monkeypatch.setattr(runner.os, "pread", interrupt_once)
    try:
        attest(snapshot, raw, digest)
        assert calls >= 3
    finally:
        snapshot.close()


def test_snapshot_read_bounds_persistent_interruption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def always_interrupt(_fd: int, _count: int, _offset: int) -> bytes:
        nonlocal calls
        calls += 1
        raise InterruptedError

    monkeypatch.setattr(runner.os, "pread", always_interrupt)
    with pytest.raises(ToolRunnerError, match="cannot be read"):
        runner._pread_snapshot(9, 1, 0)
    assert calls == 3


def test_raw_object_decoder_rejects_stale_or_closed_snapshot() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    with snapshot.borrow(raw, digest) as (path, _fd, _identity):
        os.chmod(path, 0o755)
    with pytest.raises(ToolRunnerError, match="held ELF|unavailable or stale"):
        decode_immutable_object_spans(
            raw,
            request=decode_request(raw),
            contract=contract(),
            snapshot=snapshot,
            _executor=FakeExecutor(objdump_text=OBJDUMP),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )
    snapshot.close()
    with pytest.raises(ToolRunnerError, match="unavailable or stale"):
        with snapshot.borrow(raw, digest):
            pass


def test_immutable_snapshot_cleanup_failure_remains_retryable() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    directory = snapshot._directory
    assert directory is not None
    path = Path(snapshot._path)

    class FailingCleanup:
        def __init__(self) -> None:
            self.fail = True

        def cleanup(self) -> None:
            if self.fail:
                raise OSError("injected directory cleanup failure")
            directory.cleanup()

    cleanup = FailingCleanup()
    snapshot._directory = cleanup

    with pytest.raises(OSError, match="injected directory cleanup failure"):
        snapshot.close()

    assert snapshot._directory is cleanup
    assert snapshot._fd == -1
    assert path.exists()
    with pytest.raises(ToolRunnerError, match="unavailable or stale"):
        with snapshot.borrow(raw, digest):
            pass

    cleanup.fail = False
    snapshot.close()
    assert snapshot._directory is None
    assert not path.exists()


def test_immutable_snapshot_constructor_cleanup_is_exhaustive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    construction_failure = ToolRunnerError("injected snapshot attestation failure")
    cleanup_failure = OSError("injected held descriptor close failure")
    directory_failure = OSError("injected directory cleanup failure")
    real_temporary_directory = runner.tempfile.TemporaryDirectory
    real_close = runner.os.close
    directories = []
    close_calls = 0

    class CleanupBomb:
        def __init__(self, directory: object) -> None:
            self._directory = directory
            self.name = directory.name  # type: ignore[attr-defined]

        def cleanup(self) -> None:
            self._directory.cleanup()  # type: ignore[attr-defined]
            raise directory_failure

    def tracked_directory(*args, **kwargs):
        directory = real_temporary_directory(*args, **kwargs)
        wrapped = CleanupBomb(directory)
        directories.append(wrapped)
        return wrapped

    def injected_close(fd: int) -> None:
        nonlocal close_calls
        close_calls += 1
        if close_calls == 2:
            real_close(fd)
            raise cleanup_failure
        real_close(fd)

    monkeypatch.setattr(runner.tempfile, "TemporaryDirectory", tracked_directory)
    monkeypatch.setattr(
        runner,
        "_check_snapshot_matches",
        lambda *_args: (_ for _ in ()).throw(construction_failure),
    )
    monkeypatch.setattr(runner.os, "close", injected_close)

    with pytest.raises(ToolRunnerError) as observed:
        ImmutableObjectDecodeSnapshot(raw, digest)

    assert observed.value is construction_failure
    assert observed.value.__notes__ == [
        "descriptor rollback also failed: "
        "OSError('injected held descriptor close failure')",
        "snapshot directory rollback also failed: "
        "OSError('injected directory cleanup failure')",
    ]
    assert len(directories) == 1
    assert not Path(directories[0].name).exists()


class _SessionExecutor:
    def __init__(
        self,
        *,
        create_stdout: bytes | None = None,
        fail_start: bool = False,
        remains: bool = False,
        tool_result: CommandResult | None = None,
    ) -> None:
        self.container_id = b"c" * 64
        self.create_stdout = create_stdout or self.container_id + b"\n"
        self.fail_start = fail_start
        self.remains = remains
        self.tool_result = tool_result
        self.commands: list[tuple[str, ...]] = []

    def __call__(self, command, **_kwargs):
        command = tuple(command)
        self.commands.append(command)
        if "create" in command:
            return CommandResult(0, self.create_stdout, b"")
        if "start" in command:
            return CommandResult(
                1 if self.fail_start else 0,
                b"" if self.fail_start else self.container_id + b"\n",
                b"start failed" if self.fail_start else b"",
            )
        if "exec" in command:
            return self.tool_result or CommandResult(
                0, b"tool output\n", b""
            )
        if "rm" in command:
            return CommandResult(0, self.container_id + b"\n", b"")
        if "ps" in command:
            return CommandResult(
                0,
                self.container_id + b"\n" if self.remains else b"",
                b"",
            )
        raise AssertionError(f"unexpected command: {command!r}")


class _DecodeSessionExecutor(_SessionExecutor):
    def __call__(self, command, **kwargs):
        command = tuple(command)
        if "exec" not in command:
            return super().__call__(command, **kwargs)
        self.commands.append(command)
        if runner._VERSION_SCRIPT in command:
            return CommandResult(0, version_batch(), b"")
        if "/usr/bin/readelf" in command:
            return CommandResult(0, READELF.encode(), b"")
        if "/usr/bin/objdump" in command:
            root_text = OBJDUMP.split(
                "0000000000401020 <target>:", 1
            )[0]
            return CommandResult(0, root_text.encode(), b"")
        raise AssertionError(f"unexpected session tool: {command!r}")


def test_immutable_docker_session_uses_id_for_exec_and_cleanup() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor()
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        session = ImmutableDockerToolSession(
            snapshot,
            raw,
            digest,
            contract(),
            ("/usr/bin/docker",),
            deadline_monotonic=time.monotonic() + 5,
            executor=executor,
        )
        output = session.execute(
            ("/usr/bin/objdump", "--version"),
            deadline_monotonic=time.monotonic() + 5,
            stdout_cap_bytes=1024,
        )
        session.close(deadline_monotonic=time.monotonic() + 5)
        session.close(deadline_monotonic=time.monotonic() + 5)

    assert output == "tool output\n"
    create, start, execute, remove, absence = executor.commands
    container_id = executor.container_id.decode("ascii")
    assert container_id in start
    assert container_id in execute
    assert container_id in remove
    assert f"id={container_id}" in absence
    assert session._name not in execute + remove + absence


def test_immutable_docker_session_cleans_failed_start_by_id() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor(fail_start=True)
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        with pytest.raises(ToolRunnerError, match="GNU tool invocation failed"):
            ImmutableDockerToolSession(
                snapshot,
                raw,
                digest,
                contract(),
                ("/usr/bin/docker",),
                deadline_monotonic=time.monotonic() + 5,
                executor=executor,
            )
    container_id = executor.container_id.decode("ascii")
    assert container_id in executor.commands[-2]
    assert f"id={container_id}" in executor.commands[-1]


def test_immutable_docker_session_cleans_after_startup_deadline_expires(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    now = [0.0]

    class ExpiringExecutor(_SessionExecutor):
        def __call__(self, command, **kwargs):
            result = super().__call__(command, **kwargs)
            if "create" in command:
                now[0] = 10.0
            return result

    executor = ExpiringExecutor()
    monkeypatch.setattr(runner.time, "monotonic", lambda: now[0])
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        with pytest.raises(
            ToolRunnerError, match="session deadline expired"
        ):
            ImmutableDockerToolSession(
                snapshot,
                raw,
                digest,
                contract(),
                ("/usr/bin/docker",),
                deadline_monotonic=5.0,
                executor=executor,
            )

    container_id = executor.container_id.decode("ascii")
    assert tuple("start" in command for command in executor.commands) == (
        False, False, False,
    )
    assert container_id in executor.commands[-2]
    assert f"id={container_id}" in executor.commands[-1]


def test_immutable_docker_session_surfaces_startup_cleanup_failure() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor(fail_start=True, remains=True)
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        with pytest.raises(
            ToolRunnerError, match="startup cleanup failed"
        ):
            ImmutableDockerToolSession(
                snapshot,
                raw,
                digest,
                contract(),
                ("/usr/bin/docker",),
                deadline_monotonic=time.monotonic() + 5,
                executor=executor,
            )


def test_immutable_docker_session_cleans_malformed_create_by_unique_name() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor(create_stdout=b"not-an-id\n")
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        with pytest.raises(ToolRunnerError, match="create ID is malformed"):
            ImmutableDockerToolSession(
                snapshot,
                raw,
                digest,
                contract(),
                ("/usr/bin/docker",),
                deadline_monotonic=time.monotonic() + 5,
                executor=executor,
            )
    remove, absence = executor.commands[-2:]
    target = remove[-1]
    assert target.startswith("cmodels_cfi_session_")
    assert f"name=^/{target}$" in absence


def test_immutable_docker_session_refuses_unremoved_container() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor(remains=True)
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        session = ImmutableDockerToolSession(
            snapshot,
            raw,
            digest,
            contract(),
            ("/usr/bin/docker",),
            deadline_monotonic=time.monotonic() + 5,
            executor=executor,
        )
        with pytest.raises(ToolRunnerError, match="remains after cleanup"):
            session.close(deadline_monotonic=time.monotonic() + 5)


def test_immutable_docker_session_timeout_poisons_then_cleans() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    executor = _SessionExecutor(
        tool_result=CommandResult(None, b"", b"", timed_out=True)
    )
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        session = ImmutableDockerToolSession(
            snapshot,
            raw,
            digest,
            contract(),
            ("/usr/bin/docker",),
            deadline_monotonic=time.monotonic() + 5,
            executor=executor,
        )
        with pytest.raises(ToolRunnerError, match="timed out"):
            session.execute(
                ("/usr/bin/objdump", "--version"),
                deadline_monotonic=time.monotonic() + 5,
                stdout_cap_bytes=1024,
            )
        assert session._state == "poisoned"
        session.close(deadline_monotonic=time.monotonic() + 5)
        assert session._state == "closed"


def test_immutable_docker_session_rejects_snapshot_mutation_during_exec() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()

    class MutatingExecutor(_SessionExecutor):
        snapshot: ImmutableObjectDecodeSnapshot | None = None

        def __call__(self, command, **kwargs):
            result = super().__call__(command, **kwargs)
            if "exec" in command and self.snapshot is not None:
                with self.snapshot.borrow(
                    raw, digest
                ) as (path, _fd, _identity):
                    os.chmod(path, 0o755)
            return result

    executor = MutatingExecutor()
    snapshot = ImmutableObjectDecodeSnapshot(raw, digest)
    executor.snapshot = snapshot
    try:
        session = ImmutableDockerToolSession(
            snapshot,
            raw,
            digest,
            contract(),
            ("/usr/bin/docker",),
            deadline_monotonic=time.monotonic() + 5,
            executor=executor,
        )
        with pytest.raises(ToolRunnerError, match="held ELF"):
            session.execute(
                ("/usr/bin/objdump", "--version"),
                deadline_monotonic=time.monotonic() + 5,
                stdout_cap_bytes=1024,
            )
        assert session._state == "poisoned"
        session.close(deadline_monotonic=time.monotonic() + 5)
    finally:
        snapshot.close()


def test_raw_decoder_routes_all_tools_through_bound_session() -> None:
    raw = make_elf()
    digest = hashlib.sha256(raw).hexdigest()
    request = decode_request(raw)
    executor = _DecodeSessionExecutor()
    with ImmutableObjectDecodeSnapshot(raw, digest) as snapshot:
        session = ImmutableDockerToolSession(
            snapshot,
            raw,
            digest,
            contract(),
            ("/usr/bin/docker",),
            deadline_monotonic=time.monotonic() + 5,
            executor=executor,
        )
        result = decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract(),
            snapshot=snapshot,
            tool_session=session,
            _docker_client="/usr/bin/docker",
        )
        session.close(deadline_monotonic=time.monotonic() + 5)

    assert result.manifest.spans == (ExactSpan(0x401000, 0x40100B),)
    assert sum("exec" in command for command in executor.commands) == 3
    assert not any("run" in command for command in executor.commands)


def test_raw_object_decoder_rejects_stale_or_cross_contract_preamble() -> None:
    raw = make_elf()
    request = decode_request(raw)
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    first = decode_immutable_object_spans(
        raw,
        request=request,
        contract=contract(),
        _executor=FakeExecutor(objdump_text=root_text),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    assert first.preamble is not None

    object.__setattr__(first.preamble, "readelf_text", READELF + "\n")
    executor = FakeExecutor(objdump_text=root_text)
    with pytest.raises(ToolRunnerError, match="preamble is stale"):
        decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract(),
            preamble=first.preamble,
            _executor=executor,
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )
    assert not any(
        "/usr/bin/readelf" in row and "-hW" in row
        for row in executor.commands
    )
    assert not any(
        runner._RANGED_OBJDUMP_SCRIPT in row
        for row in executor.commands
    )

    fresh = decode_immutable_object_spans(
        raw,
        request=request,
        contract=contract(),
        _executor=FakeExecutor(objdump_text=root_text),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    with pytest.raises(ToolRunnerError, match="preamble is stale"):
        decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract(image_sha256="sha256:" + "8" * 64),
            preamble=fresh.preamble,
            _executor=FakeExecutor(objdump_text=root_text),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )


def test_raw_object_decoder_derives_authenticated_basic_block_suffixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw = make_elf()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    source = decode_immutable_object_spans(
        raw,
        request=decode_request(raw),
        contract=contract(),
        _executor=FakeExecutor(objdump_text=root_text),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )

    suffixes = runner.derive_immutable_object_decode_suffixes(source)
    indexed = runner.index_immutable_object_decode_suffixes(source)
    selected = runner.derive_immutable_object_decode_suffix(
        source,
        indexed[1],
    )
    source_validations = 0
    original_canonical_bytes = runner.ImmutableObjectDecodeResult.canonical_bytes

    def counted_canonical_bytes(self, deadline_monotonic=None):
        nonlocal source_validations
        source_validations += 1
        return original_canonical_bytes(self, deadline_monotonic)

    monkeypatch.setattr(
        runner.ImmutableObjectDecodeResult,
        "canonical_bytes",
        counted_canonical_bytes,
    )
    prepared, first = runner.prepare_immutable_object_decode_suffixes(source)
    assert source_validations == 1

    assert tuple(
        (row.request.spans[0].start_virtual_address,
         row.request.spans[0].end_virtual_address)
        for row in suffixes
    ) == (
        (0x401000, 0x401009),
        (0x401001, 0x401009),
        (0x401004, 0x401009),
        (0x401009, 0x40100B),
        (0x40100A, 0x40100B),
    )
    assert all(row.preamble is source.preamble for row in suffixes)
    assert tuple(
        tuple(item.address for item in row.manifest.instructions)
        for row in suffixes
    ) == (
        (0x401000, 0x401001, 0x401004),
        (0x401001, 0x401004),
        (0x401004,),
        (0x401009, 0x40100A),
        (0x40100A,),
    )
    assert all(row.canonical_bytes() for row in suffixes)
    assert indexed == tuple(row.request.spans[0] for row in suffixes)
    assert prepared == indexed
    assert first.canonical_bytes() == suffixes[0].canonical_bytes()
    assert selected.canonical_bytes() == suffixes[1].canonical_bytes()
    with pytest.raises(
        ToolRunnerError,
        match="not an indexed basic block",
    ):
        runner.derive_immutable_object_decode_suffix(
            source,
            ExactSpan(0x401001, 0x40100B),
        )


def test_raw_object_suffix_derivation_rejects_stale_source_and_deadline() -> None:
    raw = make_elf()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    source = decode_immutable_object_spans(
        raw,
        request=decode_request(raw),
        contract=contract(),
        _executor=FakeExecutor(objdump_text=root_text),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    with pytest.raises(ToolRunnerError, match="deadline expired"):
        runner.derive_immutable_object_decode_suffixes(
            source,
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(ToolRunnerError, match="deadline expired"):
        runner.index_immutable_object_decode_suffixes(
            source,
            deadline_monotonic=time.monotonic() - 1,
        )
    with pytest.raises(ToolRunnerError, match="deadline expired"):
        runner.prepare_immutable_object_decode_suffixes(
            source,
            deadline_monotonic=time.monotonic() - 1,
        )

    assert source.preamble is not None
    object.__setattr__(source.preamble, "readelf_text", READELF + "\n")
    with pytest.raises(ToolRunnerError, match="preamble is stale"):
        runner.derive_immutable_object_decode_suffixes(source)
    with pytest.raises(ToolRunnerError, match="preamble is stale"):
        runner.index_immutable_object_decode_suffixes(source)
    with pytest.raises(ToolRunnerError, match="preamble is stale"):
        runner.prepare_immutable_object_decode_suffixes(source)

    source = decode_immutable_object_spans(
        raw,
        request=decode_request(raw),
        contract=contract(),
        _executor=FakeExecutor(objdump_text=root_text),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    object.__setattr__(source, "request_sha256", "0" * 64)
    with pytest.raises(ToolRunnerError, match="provenance or flags are stale"):
        runner.derive_immutable_object_decode_suffixes(source)
    with pytest.raises(ToolRunnerError, match="provenance or flags are stale"):
        runner.derive_immutable_object_decode_suffix(
            source,
            source.request.spans[0],
        )
    with pytest.raises(ToolRunnerError, match="provenance or flags are stale"):
        runner.prepare_immutable_object_decode_suffixes(source)


def test_raw_object_decoder_propagates_trailing_prefix_retry_end() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1002] = b"\x90\x48"
    frozen = bytes(raw)
    request = ImmutableObjectDecodeRequest(
        0,
        "/sbx/app",
        hashlib.sha256(frozen).hexdigest(),
        "ET_EXEC",
        (ExactSpan(0x401000, 0x401002),),
    )

    with pytest.raises(IncompleteExactSpanError) as observed:
        decode_immutable_object_spans(
            frozen,
            request=request,
            contract=contract(),
            _executor=FakeExecutor(
                objdump_text=(
                    "  401000: 90                            nop\n"
                    "  401001: 48                            rex.W\n"
                ),
            ),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )

    assert observed.value.retry_end == 0x401001
    assert observed.value.prefix_result is None


def test_raw_object_decoder_propagates_unsupported_suffix_retry_end() -> None:
    raw = bytearray(make_elf())
    raw[0x1000:0x1003] = b"\x90\x66\xd9"
    frozen = bytes(raw)
    request = ImmutableObjectDecodeRequest(
        0,
        "/sbx/app",
        hashlib.sha256(frozen).hexdigest(),
        "ET_EXEC",
        (ExactSpan(0x401000, 0x401003),),
    )

    with pytest.raises(IncompleteExactSpanError) as observed:
        decode_immutable_object_spans(
            frozen,
            request=request,
            contract=contract(),
            _executor=FakeExecutor(
                objdump_text=(
                    "  401000: 90                            nop\n"
                    "  401001: 66 d9                         fldz\n"
                ),
            ),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )

    assert observed.value.retry_end == 0x401001
    prefix = observed.value.prefix_result
    assert type(prefix) is runner.ImmutableObjectDecodeResult
    assert prefix.request.spans == (ExactSpan(0x401000, 0x401001),)
    assert tuple(row.address for row in prefix.manifest.instructions) == (
        0x401000,
    )
    prefix.canonical_bytes()


def test_raw_object_decoder_propagates_contiguous_prefix_retry_end() -> None:
    raw = make_elf()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    incomplete = root_text.replace(
        "  40100a: c3                            ret\n",
        "",
    )

    with pytest.raises(IncompleteExactSpanError) as observed:
        decode_immutable_object_spans(
            raw,
            request=decode_request(raw),
            contract=contract(),
            _executor=FakeExecutor(objdump_text=incomplete),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )

    assert observed.value.retry_end == 0x40100A


def test_raw_object_decoder_supports_et_dyn_and_rejects_header_disagreement() -> None:
    raw = bytearray(make_elf())
    struct.pack_into("<H", raw, 16, 3)
    dyn_readelf = READELF.replace(
        "Type:                              EXEC (Executable file)",
        "Type:                              DYN (Shared object file)",
    ).replace(
        "Elf file type is EXEC (Executable file)",
        "Elf file type is DYN (Shared object file)",
    )
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0]
    result = decode_immutable_object_spans(
        bytes(raw),
        request=decode_request(bytes(raw), elf_type="ET_DYN"),
        contract=contract(),
        _executor=FakeExecutor(
            readelf_text=dyn_readelf,
            objdump_text=root_text,
        ),
        _cleanup=lambda *_args: None,
        _docker_client="/usr/bin/docker",
    )
    assert result.manifest.elf_type == "ET_DYN"

    with pytest.raises(ToolRunnerError, match="manifest construction"):
        decode_immutable_object_spans(
            bytes(raw),
            request=decode_request(bytes(raw), elf_type="ET_DYN"),
            contract=contract(),
            _executor=FakeExecutor(objdump_text=root_text),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )


def test_raw_object_decoder_rejects_digest_before_invoking_tools() -> None:
    raw = make_elf()
    request = replace(decode_request(raw), elf_sha256="0" * 64)
    executor = FakeExecutor()

    with pytest.raises(ToolRunnerError, match="digest differs"):
        decode_immutable_object_spans(
            raw,
            request=request,
            contract=contract(),
            _executor=executor,
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )
    assert executor.commands == []


def test_raw_object_decoder_rejects_controlled_objdump_byte_forgery() -> None:
    raw = make_elf()
    root_text = OBJDUMP.split("0000000000401020 <target>:", 1)[0].replace(
        "55                            push   rbp",
        "90                            push   rbp",
    )

    with pytest.raises(ToolRunnerError, match="manifest construction"):
        decode_immutable_object_spans(
            raw,
            request=decode_request(raw),
            contract=contract(),
            _executor=FakeExecutor(objdump_text=root_text),
            _cleanup=lambda *_args: None,
            _docker_client="/usr/bin/docker",
        )


@pytest.mark.parametrize(
    "spans",
    [
        (),
        (ExactSpan(0x401010, 0x401020), ExactSpan(0x401000, 0x401010)),
        (ExactSpan(0x401000, 0x401010), ExactSpan(0x401008, 0x401020)),
    ],
)
def test_raw_object_decode_request_rejects_noncanonical_spans(spans) -> None:
    with pytest.raises(ValueError, match="spans"):
        ImmutableObjectDecodeRequest(
            0,
            "/sbx/app",
            "0" * 64,
            "ET_EXEC",
            spans,
        )


def test_verified_container_cleanup_requires_exact_empty_absence_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands: list[tuple[str, ...]] = []
    results = iter((CommandResult(0, b"", b""), CommandResult(0, b"", b"")))

    def execute(command: tuple[str, ...], **_kwargs: object) -> CommandResult:
        commands.append(command)
        return next(results)

    monkeypatch.setattr(runner, "_run_capped", execute)
    name = "cmodels_cfi_index_0123456789abcdef01234567"
    receipt = runner._cleanup_container_verified(("/usr/bin/docker",), name, 2.0)
    assert receipt
    assert runner._is_verified_absence_receipt(
        receipt, ("/usr/bin/docker",), name
    )
    assert commands == [
        ("/usr/bin/docker", "rm", "-f", name),
        (
            "/usr/bin/docker",
            "ps",
            "-aq",
            "--no-trunc",
            "--filter",
            f"name=^/{name}$",
        ),
    ]


@pytest.mark.parametrize(
    "query_result",
    [
        CommandResult(0, b"container-id\n", b""),
        CommandResult(0, b"", b"warning"),
        CommandResult(1, b"", b""),
        CommandResult(None, b"", b"", timed_out=True),
        CommandResult(0, b"", b"", oversized=True),
        CommandResult(0, b"", b"", transport_error=True),
    ],
)
def test_verified_container_cleanup_fails_closed_on_residue_or_query_fault(
    monkeypatch: pytest.MonkeyPatch,
    query_result: CommandResult,
) -> None:
    results = iter((CommandResult(0, b"", b""), query_result))
    monkeypatch.setattr(runner, "_run_capped", lambda *_args, **_kw: next(results))
    assert not runner._cleanup_container_verified(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_versions_0123456789abcdef01234567",
        2.0,
    )


def test_verified_container_cleanup_queries_after_remove_runner_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def execute(*_args: object, **_kwargs: object) -> CommandResult:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ToolRunnerError("remove transport fault")
        return CommandResult(0, b"", b"")

    monkeypatch.setattr(runner, "_run_capped", execute)
    receipt = runner._cleanup_container_verified(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_versions_0123456789abcdef01234567",
        2.0,
    )

    assert receipt is not None
    assert calls == 2


def test_verified_container_cleanup_fails_closed_on_query_runner_fault(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    results: list[CommandResult | BaseException] = [
        CommandResult(0, b"", b""),
        ToolRunnerError("query transport fault"),
    ]

    def execute(*_args: object, **_kwargs: object) -> CommandResult:
        result = results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(runner, "_run_capped", execute)

    assert not runner._cleanup_container_verified(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_versions_0123456789abcdef01234567",
        2.0,
    )
    assert results == []


def test_verified_container_cleanup_preserves_keyboard_interrupt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        runner,
        "_run_capped",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(KeyboardInterrupt()),
    )

    with pytest.raises(KeyboardInterrupt):
        runner._cleanup_container_verified(
            ("/usr/bin/docker",),
            "cmodels_cfi_index_versions_0123456789abcdef01234567",
            2.0,
        )


def test_verified_container_cleanup_rejects_unscoped_name_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def execute(*_args: object, **_kwargs: object) -> CommandResult:
        nonlocal called
        called = True
        return CommandResult(0, b"", b"")

    monkeypatch.setattr(runner, "_run_capped", execute)
    assert not runner._cleanup_container_verified(
        ("/usr/bin/docker",), "unrelated-container", 2.0
    )
    assert called is False


def test_verified_container_cleanup_rejects_huge_timeout_without_execution(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = False

    def execute(*_args: object, **_kwargs: object) -> CommandResult:
        nonlocal called
        called = True
        return CommandResult(0, b"", b"")

    monkeypatch.setattr(runner, "_run_capped", execute)
    assert not runner._cleanup_container_verified(
        ("/usr/bin/docker",),
        "cmodels_cfi_index_versions_0123456789abcdef01234567",
        10**10_000,
    )
    assert called is False


def test_direct_absence_receipt_construction_has_no_provenance() -> None:
    name = "cmodels_cfi_index_0123456789abcdef01234567"
    forged = runner._ContainerAbsenceReceipt(("/usr/bin/docker",), name)
    assert not runner._is_verified_absence_receipt(
        forged, ("/usr/bin/docker",), name
    )


def test_spooled_result_registry_binds_exact_result_identity_and_argv(
    tmp_path: Path,
) -> None:
    stdout_fd, stderr_fd = _private_spool_pair(tmp_path)
    argv = (sys.executable, "-c", "import os; os.write(1,b'ok')")
    try:
        result = runner._run_spooled_capped(
            argv,
            stdout_fd=stdout_fd,
            stderr_fd=stderr_fd,
            deadline_monotonic=time.monotonic() + 2,
            stdout_cap_bytes=1024,
            stderr_cap_bytes=1024,
        )
    finally:
        os.close(stdout_fd)
        os.close(stderr_fd)
    assert runner._is_production_spooled_result(result, argv)
    assert not runner._is_production_spooled_result(result, (*argv, "changed"))
    copied = replace(result)
    assert copied == result
    assert copied is not result
    assert not runner._is_production_spooled_result(copied, argv)
