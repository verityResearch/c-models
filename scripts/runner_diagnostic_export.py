"""Read-only bounded export prerequisite, not a runtime or startup validator.

Caller validates a private mount and reaps all writers before collection.
No CLI or runtime integration exists. Metadata checks detect ordinary races;
they do not attest authorship or isolate hostile same-UID peers.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import stat


MAX_FILES = 16
MAX_FILE_BYTES = 64 * 1024
MAX_TOTAL_BYTES = 256 * 1024
_METADATA = ('st_dev', 'st_ino', 'st_mode', 'st_uid', 'st_gid', 'st_nlink',
             'st_size', 'st_mtime_ns', 'st_ctime_ns')


class ExportRejected(ValueError):
    """No complete bounded collection can be returned."""


def _identity(value: os.stat_result) -> tuple[int, ...]:
    return tuple(getattr(value, name) for name in _METADATA)


def _check_file(value: os.stat_result) -> None:
    if (not stat.S_ISREG(value.st_mode) or value.st_nlink != 1
            or value.st_uid != os.geteuid() or value.st_gid != os.getegid()
            or value.st_mode & 0o7022 or not 0 <= value.st_size <= MAX_FILE_BYTES):
        raise ExportRejected('unsafe or oversized diagnostic file')


def collect_diagnostics(directory_fd: int) -> dict:
    """Export checked log bytes without modifying or closing the caller's FD.

    Unix descriptor APIs are required. Limits are fixed, not caller-adjustable.
    Empty output is valid export data, never evidence of Listener success.
    """
    if type(directory_fd) is not int or directory_fd < 0:
        raise ExportRejected('directory descriptor required')
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        view = os.open('.', flags | os.O_DIRECTORY, dir_fd=directory_fd)
        try:
            initial = _identity(os.fstat(view))
            names = []
            with os.scandir(view) as entries:
                for entry in entries:
                    name = entry.name
                    if (len(names) >= MAX_FILES or len(name) > 128
                            or re.fullmatch(r'Runner_[A-Za-z0-9][A-Za-z0-9_.-]*\.log', name) is None):
                        raise ExportRejected('invalid name or too many diagnostic files')
                    names.append(name)
            rows = []
            identities = {}
            total = 0
            for name in sorted(names):
                before = os.stat(name, dir_fd=view, follow_symlinks=False)
                _check_file(before)
                if total + before.st_size > MAX_TOTAL_BYTES:
                    raise ExportRejected('aggregate diagnostic bytes exceeded')
                fd = os.open(name, flags, dir_fd=view)
                try:
                    if _identity(before) != _identity(os.fstat(fd)):
                        raise ExportRejected('diagnostic changed before open')
                    data = bytearray()
                    while len(data) <= before.st_size:
                        chunk = os.read(fd, min(65536, before.st_size + 1 - len(data)))
                        if not chunk:
                            break
                        data.extend(chunk)
                    if len(data) != before.st_size or _identity(before) != _identity(os.fstat(fd)):
                        raise ExportRejected('diagnostic changed during read')
                finally:
                    os.close(fd)
                total += len(data)
                identities[name] = _identity(before)
                rows.append({'name': name, 'bytes': len(data),
                             'sha256': hashlib.sha256(data).hexdigest(),
                             'base64': base64.b64encode(data).decode('ascii')})
            for name, identity in identities.items():
                if identity != _identity(os.stat(name, dir_fd=view, follow_symlinks=False)):
                    raise ExportRejected('diagnostic changed after read')
            if initial != _identity(os.fstat(view)):
                raise ExportRejected('diagnostic directory changed')
            return {'authority': 'diagnostic_export_not_startup', 'total_bytes': total, 'files': rows}
        finally:
            os.close(view)
    except OSError as error:
        raise ExportRejected('diagnostic filesystem operation failed') from error
