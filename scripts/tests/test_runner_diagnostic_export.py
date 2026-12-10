"""Trusted temporary-file tests; no runner execution or privileged mounts."""

import base64
import hashlib
import os

import pytest

import runner_diagnostic_export as export


@pytest.fixture(autouse=True)
def private_fixture_umask():
    previous = os.umask(0o077)
    try:
        yield
    finally:
        os.umask(previous)


def collect(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = export.collect_diagnostics(fd)
        assert os.fstat(fd).st_ino == path.stat().st_ino
        return result
    finally:
        os.close(fd)


def test_exact_binary_sorted_export(tmp_path):
    for name, data in [('Runner_b.log', b'\x00\xff\n'), ('Runner_a.log', b'hello')]:
        (tmp_path / name).write_bytes(data)
    result = collect(tmp_path)
    assert result['authority'] == 'diagnostic_export_not_startup'
    assert result['total_bytes'] == 8
    assert [row['name'] for row in result['files']] == ['Runner_a.log', 'Runner_b.log']
    for row in result['files']:
        data = (tmp_path / row['name']).read_bytes()
        assert base64.b64decode(row['base64'], validate=True) == data
        assert row['bytes'] == len(data)
        assert row['sha256'] == hashlib.sha256(data).hexdigest()


def test_empty_is_not_startup_success(tmp_path):
    assert collect(tmp_path) == {'authority': 'diagnostic_export_not_startup', 'total_bytes': 0, 'files': []}


@pytest.mark.parametrize('name', ['.hidden', 'other.log', 'Runner_é.log', 'Runner_a\n.log', 'Runner_.log', 'Runner_' + 'a' * 120 + '.log'])
def test_invalid_names(tmp_path, name):
    (tmp_path / name).touch()
    with pytest.raises(export.ExportRejected):
        collect(tmp_path)


@pytest.mark.parametrize('kind', ['symlink', 'hardlink', 'directory', 'fifo', 'writable', 'special'])
def test_unsafe_entries(tmp_path, kind):
    path = tmp_path / 'Runner_a.log'
    if kind == 'symlink':
        path.symlink_to('/dev/null')
    elif kind == 'directory':
        path.mkdir()
    elif kind == 'fifo':
        os.mkfifo(path)
    else:
        path.touch()
        if kind == 'hardlink':
            os.link(path, tmp_path / 'Runner_b.log')
        else:
            path.chmod(0o666 if kind == 'writable' else 0o4600)
    with pytest.raises(export.ExportRejected):
        collect(tmp_path)


@pytest.mark.parametrize('count,size', [(17, 0), (1, 65537), (5, 65536)])
def test_fixed_bounds_reject(tmp_path, count, size):
    for number in range(count):
        (tmp_path / f'Runner_{number}.log').write_bytes(b'x' * size)
    with pytest.raises(export.ExportRejected):
        collect(tmp_path)


@pytest.mark.parametrize('count,size', [(16, 0), (1, 65536), (4, 65536)])
def test_fixed_boundaries_accept(tmp_path, count, size):
    for number in range(count):
        (tmp_path / f'Runner_{number}.log').write_bytes(b'x' * size)
    assert collect(tmp_path)['total_bytes'] == count * size


def test_repeat_collection_preserves_directory_view(tmp_path):
    (tmp_path / 'Runner_a.log').write_bytes(b'x')
    fd = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        assert export.collect_diagnostics(fd) == export.collect_diagnostics(fd)
        assert os.lseek(fd, 0, os.SEEK_CUR) == 0
    finally:
        os.close(fd)


def test_file_mutation_during_read_rejects(tmp_path, monkeypatch):
    path = tmp_path / 'Runner_a.log'
    path.write_bytes(b'first')
    original = os.read
    def mutate(fd, size):
        data = original(fd, size)
        path.write_bytes(b'other')
        return data
    monkeypatch.setattr(export.os, 'read', mutate)
    with pytest.raises(export.ExportRejected, match='during read'):
        collect(tmp_path)


def test_directory_addition_during_read_rejects(tmp_path, monkeypatch):
    (tmp_path / 'Runner_a.log').write_bytes(b'x')
    original = os.read
    def mutate(fd, size):
        (tmp_path / 'Runner_new.log').touch()
        return original(fd, size)
    monkeypatch.setattr(export.os, 'read', mutate)
    with pytest.raises(export.ExportRejected, match='directory changed'):
        collect(tmp_path)


@pytest.mark.parametrize('identity', ['geteuid', 'getegid'])
def test_foreign_owner_rejects(tmp_path, monkeypatch, identity):
    (tmp_path / 'Runner_a.log').write_bytes(b'x')
    current = getattr(os, identity)()
    monkeypatch.setattr(export.os, identity, lambda: current + 1)
    with pytest.raises(export.ExportRejected, match='unsafe'):
        collect(tmp_path)


@pytest.mark.parametrize('fd', [True, -1, None, '3'])
def test_invalid_descriptor(fd):
    with pytest.raises(export.ExportRejected, match='descriptor'):
        export.collect_diagnostics(fd)


def test_replacement_between_stat_and_open_rejects(tmp_path, monkeypatch):
    path = tmp_path / 'Runner_a.log'
    path.write_bytes(b'x')
    original = os.open
    def replace(name, flags, **kwargs):
        if name == 'Runner_a.log':
            replacement = tmp_path / '.replacement'
            replacement.write_bytes(b'x')
            replacement.replace(path)
        return original(name, flags, **kwargs)
    monkeypatch.setattr(export.os, 'open', replace)
    with pytest.raises(export.ExportRejected, match='before open'):
        collect(tmp_path)
