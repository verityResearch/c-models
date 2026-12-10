"""Read-only release binding; fabricated pins are private test injections only."""

from dataclasses import FrozenInstanceError
import gzip
import hashlib
import inspect
import os
from pathlib import Path
from pathlib import PurePosixPath
import tarfile

import pytest

import swan_runner_archive as archive


def test_inventory_reuse_still_reads_and_hashes_every_snapshot(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    calls = []
    reads = []
    parse, read = archive._parse_snapshot, archive._read_snapshot
    def counted_parse(raw):
        calls.append(len(raw))
        return parse(raw)
    def counted_read(fd):
        reads.append(fd)
        return read(fd)
    monkeypatch.setattr(archive, "_INVENTORY_CACHE", None)
    monkeypatch.setattr(archive, "_parse_snapshot", counted_parse)
    monkeypatch.setattr(archive, "_read_snapshot", counted_read)
    first = archive.read_approved_archive(path)
    assert archive.read_approved_archive(path) is first
    assert len(calls) == 1 and len(reads) == 2
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)
    assert len(calls) == 1 and len(reads) == 3

def test_warm_inventory_does_not_bypass_changed_parser_limits(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    archive.read_approved_archive(path)
    monkeypatch.setattr(archive, "MAX_ENTRIES", 1)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)

def test_failed_parse_does_not_publish_inventory(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(archive, "_INVENTORY_CACHE", None)
    def fail(raw):
        raise archive.ArchiveUnavailable("test refusal")
    monkeypatch.setattr(archive, "_parse_snapshot", fail)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)
    assert archive._INVENTORY_CACHE is None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def header(name, kind=b"0", mode=0o644, size=0, target=""):
    item = tarfile.TarInfo(name)
    item.type = kind
    item.mode = mode
    item.size = size
    item.linkname = target
    return item.tobuf(format=tarfile.GNU_FORMAT)


def member(name, data=b"", *, kind=b"0", mode=0o644, target=""):
    return header(name, kind, mode, len(data), target) + data + bytes(-len(data) % 512)


def ordinary():
    return (member("./", kind=b"5", mode=0o755)
            + member("./bin/", kind=b"5", mode=0o755)
            + member("./bin/systemd.svc.sh.template", b"SvcNameVar SvcDescription\n")
            + member("./bin/Runner.Worker", b"trusted fixture", mode=0o755))


def fixture(tmp_path, monkeypatch, records=None, *, tail=bytes(1024), compressed=None):
    raw = gzip.compress((ordinary() if records is None else records) + tail)
    if compressed is not None:
        raw = compressed
    path = tmp_path / "runner.tar.gz"
    path.write_bytes(raw)
    monkeypatch.setattr(archive, "APPROVED_SHA256", digest(raw))
    return path


def test_fixed_public_pin_matches_staging_script():
    assert archive.APPROVED_VERSION == "2.337.0"
    assert archive.APPROVED_SHA256 == "70920811a4f8ad4328818682bca5c6469c1c942fab52448868071d0063816613"
    script = Path(__file__).parents[1] / "stage_swan_runner.sh"
    assert archive.APPROVED_SHA256 in script.read_text()
    assert list(inspect.signature(archive.read_approved_archive).parameters) == ["path"]


def test_complete_immutable_inventory_and_only_template_body(tmp_path, monkeypatch):
    result = archive.read_approved_archive(fixture(tmp_path, monkeypatch))
    assert result.version == "2.337.0"
    assert result.root_mode == "0755"
    assert result.service_template == b"SvcNameVar SvcDescription\n"
    assert result.regular_bytes == len(result.service_template) + len(b"trusted fixture")
    assert [entry.path for entry in result.entries] == [
        "bin", "bin/Runner.Worker", "bin/systemd.svc.sh.template"]
    worker = result.entries[1]
    assert (worker.kind, worker.mode, worker.size, worker.sha256) == (
        "file", "0755", 15, digest(b"trusted fixture"))
    assert not hasattr(worker, "body")
    with pytest.raises(FrozenInstanceError):
        result.version = "other"
    with pytest.raises(FrozenInstanceError):
        worker.mode = "0777"


def test_wrong_pin_rejected_before_parser(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(archive, "APPROVED_SHA256", "0" * 64)
    monkeypatch.setattr(archive, "_parse_snapshot", lambda _raw: pytest.fail("parsed before pin"))
    with pytest.raises(archive.ArchiveUnavailable, match="pin"):
        archive.read_approved_archive(path)


@pytest.mark.parametrize("mode", [0o644, 0o744, 0o755])
def test_observed_regular_modes(tmp_path, monkeypatch, mode):
    path = fixture(tmp_path, monkeypatch, ordinary() + member("extra", mode=mode))
    assert archive.read_approved_archive(path).entries[-1].mode == f"{mode:04o}"


@pytest.mark.parametrize("mode", [0o777, 0o664, 0o4755, 0o2755, 0o1755, 0o640])
def test_other_regular_modes_rejected(tmp_path, monkeypatch, mode):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member("extra", mode=mode)))


@pytest.mark.parametrize("kind", [b"1", b"3", b"4", b"6", b"7", b"S", b"K", b"x", b"g", b"\0"])
def test_unobserved_header_types_rejected(tmp_path, monkeypatch, kind):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + header("extra", kind)))


@pytest.mark.parametrize("name", ["/absolute", "../escape", "a/../b", "a//b", "a/./b", "././extra", "a\\b", "a\nb", "extra/", "", "a/" * 33 + "b"])
def test_noncanonical_file_names_rejected(tmp_path, monkeypatch, name):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member(name)))


@pytest.mark.parametrize("name", ["bin", "./bin", "bin/", "./bin/"])
def test_duplicate_normalized_paths_rejected(tmp_path, monkeypatch, name):
    with pytest.raises(archive.ArchiveUnavailable, match="duplicate"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member(name, kind=b"5", mode=0o755)))


def test_gnu_long_name_matches_exact_member(tmp_path, monkeypatch):
    name = "./" + "z" * 125
    records = ordinary() + member("././@LongLink", name.encode() + b"\0", kind=b"L") + member(name[:100], b"body")
    result = archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))
    assert result.entries[-1].path == name[2:]
    assert result.entries[-1].sha256 == digest(b"body")


@pytest.mark.parametrize("payload", [b"nonterminated", b"name\0hidden\0", b"\xff\0", b"\0", b"../bad\0"])
def test_bad_long_name_payload_rejected(tmp_path, monkeypatch, payload):
    records = ordinary() + member("././@LongLink", payload, kind=b"L") + member("extra")
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


def test_long_name_size_rejected_before_body_read(tmp_path, monkeypatch):
    records = ordinary() + header("././@LongLink", b"L", size=archive.MAX_EXTENSION_BYTES + 1)
    with pytest.raises(archive.ArchiveUnavailable, match="extension"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


@pytest.mark.parametrize("ending", [b"", member("././@LongLink", b"next\0", kind=b"L")])
def test_dangling_or_consecutive_longname_rejected(tmp_path, monkeypatch, ending):
    records = ordinary() + member("././@LongLink", b"extra\0", kind=b"L") + ending
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


@pytest.mark.parametrize("tail", [b"", bytes(512), bytes(1023), bytes(1024) + b"x", bytes(1024) + bytes(1)])
def test_truncated_or_malformed_terminators_rejected(tmp_path, monkeypatch, tail):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, tail=tail))


def test_zero_block_cannot_precede_another_header(tmp_path, monkeypatch):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + bytes(512) + member("extra")))


def test_nonzero_body_padding_rejected(tmp_path, monkeypatch):
    records = ordinary() + header("extra", size=1) + b"x" + b"!" + bytes(510)
    with pytest.raises(archive.ArchiveUnavailable, match="padding"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


def test_truncated_body_rejected(tmp_path, monkeypatch):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + header("extra", size=4096), tail=b"body"))


@pytest.mark.parametrize("change", ["crc", "truncated", "trailing"])
def test_gzip_integrity_checked_through_eof(tmp_path, monkeypatch, change):
    raw = gzip.compress(ordinary() + bytes(1024))
    if change == "crc":
        raw = raw[:-8] + bytes([raw[-8] ^ 1]) + raw[-7:]
    elif change == "truncated":
        raw = raw[:-1]
    else:
        raw += b"unrecognized gzip tail"
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, compressed=raw))


def test_compressed_bound_before_decompression(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(archive, "MAX_COMPRESSED_BYTES", path.stat().st_size - 1)
    with pytest.raises(archive.ArchiveUnavailable, match="compressed"):
        archive.read_approved_archive(path)


@pytest.mark.parametrize("constant,value", [("MAX_ENTRIES", 2), ("MAX_HEADERS", 2), ("MAX_EXPANDED_BYTES", 600), ("MAX_FILE_BYTES", 10), ("MAX_TOTAL_BYTES", 20), ("MAX_TEMPLATE_BYTES", 10)])
def test_parser_bounds(tmp_path, monkeypatch, constant, value):
    path = fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(archive, constant, value)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)


@pytest.mark.parametrize("alias", ["leaf_symlink", "ancestor_symlink", "hardlink", "directory", "fifo", "relative"])
def test_nonregular_or_aliased_paths_rejected(tmp_path, monkeypatch, alias):
    original = fixture(tmp_path, monkeypatch)
    path = tmp_path / "alias"
    if alias == "leaf_symlink":
        path.symlink_to(original)
    elif alias == "ancestor_symlink":
        path.symlink_to(tmp_path, target_is_directory=True)
        path = path / original.name
    elif alias == "hardlink":
        os.link(original, path)
    elif alias == "directory":
        path.mkdir()
    elif alias == "fifo":
        os.mkfifo(path)
    else:
        path = Path("relative.tar.gz")
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)


def test_mutation_during_snapshot_rejected(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    original = archive._read_snapshot

    def mutate(fd):
        result = original(fd)
        path.write_bytes(b"changed")
        return result

    monkeypatch.setattr(archive, "_read_snapshot", mutate)
    with pytest.raises(archive.ArchiveUnavailable, match="changed"):
        archive.read_approved_archive(path)


def test_parser_uses_immutable_snapshot_and_rechecks_source(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    raw = path.read_bytes()
    original = archive._parse_snapshot
    seen = []

    def mutate(snapshot):
        assert type(snapshot) is bytes
        assert snapshot == raw
        path.write_bytes(b"changed after pin")
        result = original(snapshot)
        seen.append(result.entries[1].sha256)
        return result

    monkeypatch.setattr(archive, "_parse_snapshot", mutate)
    with pytest.raises(archive.ArchiveUnavailable, match="changed"):
        archive.read_approved_archive(path)
    assert seen == [digest(b"trusted fixture")]


def test_missing_root_or_template_rejected(tmp_path, monkeypatch):
    records = member("bin", kind=b"5", mode=0o755) + member("bin/systemd.svc.sh.template")
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, member(".", kind=b"5", mode=0o755)))


def test_explicit_directory_parents_required(tmp_path, monkeypatch):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member("missing/extra")))


def test_file_cannot_be_parent(tmp_path, monkeypatch):
    records = ordinary() + member("file") + member("file/child")
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


def test_header_checksum_rejected(tmp_path, monkeypatch):
    records = bytearray(ordinary())
    records[0] ^= 1
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, bytes(records)))


def test_never_calls_tar_extraction(tmp_path, monkeypatch):
    monkeypatch.setattr(tarfile.TarFile, "extract", lambda *_args, **_kw: pytest.fail("extraction"))
    monkeypatch.setattr(tarfile.TarFile, "extractall", lambda *_args, **_kw: pytest.fail("extraction"))
    archive.read_approved_archive(fixture(tmp_path, monkeypatch))


def test_invalid_deflate_is_normalized_to_unavailable(tmp_path, monkeypatch):
    # Valid gzip framing, invalid DEFLATE block type (reserved BTYPE=3).
    raw = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff\x07" + bytes(8)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, compressed=raw))


def test_double_leading_slash_archive_path_rejected(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(Path("/" + str(path)))


def linked_records(*, change=None, absent=None):
    records = ordinary()
    directories = set()
    targets = {}
    for path, target in archive._LINKS.items():
        destination = os.path.normpath(str(PurePosixPath(path).parent / target))
        targets[path] = destination
        for name in [path, destination]:
            directories.update(str(parent) for parent in PurePosixPath(name).parents
                               if str(parent) not in {".", "bin"})
    for name in sorted(directories):
        records += member(name, kind=b"5", mode=0o755)
    for path, target in archive._LINKS.items():
        if targets[path] != absent:
            records += member(targets[path], b"shipped link target")
        records += member(path, kind=b"2", mode=0o777,
                          target="../unapproved.js" if path == change else target)
    return records


def test_all_six_literal_shipped_links_and_separate_targets(tmp_path, monkeypatch):
    result = archive.read_approved_archive(fixture(tmp_path, monkeypatch, linked_records()))
    links = {entry.path: entry.target for entry in result.entries if entry.kind == "symlink"}
    assert links == archive._LINKS
    for path, target in links.items():
        destination = os.path.normpath(str(PurePosixPath(path).parent / target))
        assert next(entry for entry in result.entries if entry.path == destination).kind == "file"


@pytest.mark.parametrize("path", sorted(archive._LINKS))
def test_each_shipped_link_literal_is_enforced(tmp_path, monkeypatch, path):
    with pytest.raises(archive.ArchiveUnavailable, match="leaf link"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, linked_records(change=path)))


def test_shipped_link_target_must_exist_as_regular_member(tmp_path, monkeypatch):
    path, target = next(iter(archive._LINKS.items()))
    destination = os.path.normpath(str(PurePosixPath(path).parent / target))
    with pytest.raises(archive.ArchiveUnavailable, match="target"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, linked_records(absent=destination)))


@pytest.mark.parametrize("name", ["dir//", "./dir//", "././dir/", "dir//nested/"])
def test_raw_directory_name_not_silently_normalized(tmp_path, monkeypatch, name):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member(name, kind=b"5", mode=0o755)))


def checksum(block):
    value = bytearray(block)
    value[148:156] = b"        "
    value[148:156] = f"{sum(value):06o}\0 ".encode()
    return bytes(value)


@pytest.mark.parametrize("change", ["ustar", "prefix", "base256", "hidden_name", "hidden_target"])
def test_unobserved_raw_header_syntax_rejected(tmp_path, monkeypatch, change):
    block = bytearray(header("extra"))
    if change == "ustar":
        block[257:265] = b"ustar\x0000"
    elif change == "prefix":
        block[345] = ord("x")
    elif change == "base256":
        block[124:136] = b"\x80" + bytes(11)
    elif change == "hidden_name":
        block[6:10] = b"hide"
    else:
        block[158:162] = b"hide"
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + checksum(block)))


@pytest.mark.parametrize("kind,mode,data,target", [
    (b"5", 0o750, b"", ""), (b"5", 0o755, b"x", ""),
    (b"5", 0o755, b"", "target"), (b"0", 0o644, b"", "target"),
    (b"2", 0o755, b"", "../target"), (b"2", 0o777, b"x", "../target")])
def test_bad_type_specific_metadata_rejected(tmp_path, monkeypatch, kind, mode, data, target):
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member("extra", data, kind=kind, mode=mode, target=target)))


@pytest.mark.parametrize("name,mode,target", [("@LongLink", 0o644, ""), ("././@LongLink", 0o755, ""), ("././@LongLink", 0o644, "unexpected")])
def test_invalid_longname_header_metadata_rejected(tmp_path, monkeypatch, name, mode, target):
    records = ordinary() + member(name, b"extra\0", kind=b"L", mode=mode, target=target) + member("extra")
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


def test_longname_raw_header_must_match_prefix(tmp_path, monkeypatch):
    records = ordinary() + member("././@LongLink", b"extra\0", kind=b"L") + member("different")
    with pytest.raises(archive.ArchiveUnavailable, match="mismatch"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, records))


def test_duplicate_root_rejected(tmp_path, monkeypatch):
    with pytest.raises(archive.ArchiveUnavailable, match="duplicate"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + member(".", kind=b"5", mode=0o755)))


def test_very_large_regular_declaration_rejected_before_body(tmp_path, monkeypatch):
    with pytest.raises(archive.ArchiveUnavailable, match="byte bound"):
        archive.read_approved_archive(fixture(tmp_path, monkeypatch, ordinary() + header("huge", size=archive.MAX_FILE_BYTES + 1)))


def test_snapshot_read_itself_enforces_compressed_bound(tmp_path, monkeypatch):
    path = tmp_path / "large"
    path.write_bytes(b"x" * 25)
    monkeypatch.setattr(archive, "MAX_COMPRESSED_BYTES", 24)
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(archive.ArchiveUnavailable, match="compressed"):
            archive._read_snapshot(fd)
    finally:
        os.close(fd)


def test_failed_inspection_closes_archive_descriptor(tmp_path, monkeypatch):
    path = fixture(tmp_path, monkeypatch)
    original = archive._open_archive
    opened = []

    def observe(location):
        fd = original(location)
        opened.append(fd)
        return fd

    monkeypatch.setattr(archive, "_open_archive", observe)
    monkeypatch.setattr(archive, "APPROVED_SHA256", "0" * 64)
    with pytest.raises(archive.ArchiveUnavailable):
        archive.read_approved_archive(path)
    with pytest.raises(OSError):
        os.fstat(opened[0])
