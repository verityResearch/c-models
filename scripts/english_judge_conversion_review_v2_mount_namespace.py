"""Linux disposable-worker mount namespace prerequisite, not a snapshot seal."""

import ctypes
from collections.abc import Iterator
from contextlib import contextmanager
import os
import stat
import sys
import tempfile


def _unshare_mounts() -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.unshare
    function.argtypes = [ctypes.c_int]
    function.restype = ctypes.c_int
    if function(0x00020000) != 0:  # CLONE_NEWNS
        raise OSError(ctypes.get_errno(), "mount namespace unshare failed")


def _make_mounts_private() -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.mount
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                         ctypes.c_ulong, ctypes.c_void_p]
    function.restype = ctypes.c_int
    if function(None, b"/", None, 16384 | (1 << 18), None) != 0:  # MS_REC | MS_PRIVATE
        raise OSError(ctypes.get_errno(), "private mount propagation failed")


def enter_private_mount_namespace() -> None:
    """Isolate a single-threaded root worker before changing mount propagation.

    The worker must terminate after use or failure; never call from an agent,
    reusable parent or service manager. No mounts are created or sealed here.
    """
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0):
        raise RuntimeError("mount isolation requires a disposable Linux root worker")
    if len(os.listdir("/proc/self/task")) != 1:
        raise RuntimeError("mount isolation requires a single-threaded worker")
    before = os.stat("/proc/self/ns/mnt")
    _unshare_mounts()
    after = os.stat("/proc/self/ns/mnt")
    if (before.st_dev, before.st_ino) == (after.st_dev, after.st_ino):
        raise RuntimeError("mount namespace identity did not change")
    _make_mounts_private()


def _mount_snapshot_storage(path: str) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.mount
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                         ctypes.c_ulong, ctypes.c_void_p]
    function.restype = ctypes.c_int
    # Executable runtime storage: nosuid/nodev, deliberately not noexec.
    if function(b"tmpfs", os.fsencode(path), b"tmpfs", 2 | 4,
                b"size=384m,nr_inodes=32768,mode=0700") != 0:
        raise OSError(ctypes.get_errno(), "snapshot tmpfs mount failed")


def _unmount_snapshot_storage(path: str) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.umount2
    function.argtypes = [ctypes.c_char_p, ctypes.c_int]
    function.restype = ctypes.c_int
    # No lazy detach: busy storage must be an observed cleanup failure.
    if function(os.fsencode(path), 0) != 0:
        raise OSError(ctypes.get_errno(), "snapshot tmpfs unmount failed")


def _remount_read_only(descriptor: int) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.mount
    function.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p,
                         ctypes.c_ulong, ctypes.c_void_p]
    function.restype = ctypes.c_int
    # Filesystem remount, not bind-remount: retain nosuid/nodev with readonly.
    target = os.fsencode(f"/proc/self/fd/{descriptor}")
    if function(None, target, None, 32 | 1 | 2 | 4, None) != 0:
        raise OSError(ctypes.get_errno(), "snapshot read-only remount failed")


def seal_snapshot_storage(descriptor: int) -> None:
    """Remount the held synthetic tmpfs root readonly and observe identity.

    Caller must own fresh_snapshot_storage in the same disposable worker and
    supply its mount-root descriptor, never a producer-selected descriptor.
    This checks the remount transition, not provenance, submounts or inventory.
    There is deliberately no writable-remount cleanup path; discard storage
    only after descendant termination and postflight. Failure denies release.
    """
    if type(descriptor) is not int or not 3 <= descriptor <= 0x7fffffff:
        raise ValueError("snapshot descriptor must be an exact non-stdio fd")
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0):
        raise RuntimeError("snapshot sealing requires a disposable Linux root worker")
    before = os.fstat(descriptor)
    if not stat.S_ISDIR(before.st_mode) or before.st_uid != 0:
        raise RuntimeError("snapshot root must be a root-owned directory")
    _remount_read_only(descriptor)
    after = os.fstat(descriptor)
    if (before.st_dev, before.st_ino, before.st_mode, before.st_uid) != (
            after.st_dev, after.st_ino, after.st_mode, after.st_uid):
        raise RuntimeError("snapshot root identity changed while sealing")
    if not os.fstatvfs(descriptor).f_flag & os.ST_RDONLY:
        raise RuntimeError("snapshot storage remains writable")


@contextmanager
def fresh_snapshot_storage() -> Iterator[str]:
    """Own bounded writable tmpfs in a new disposable-worker namespace.

    No child may outlive the context. The caller must finish descendant and
    postflight checks before exit, and withhold results until cleanup succeeds.
    This is allocation only: no runtime authentication or read-only seal.
    Never invoke in a reusable parent, agent or service manager.
    """
    enter_private_mount_namespace()
    # Root-owned /run and unpredictable private directory; no caller mount path.
    path = tempfile.mkdtemp(prefix="c-models-snapshot-", dir="/run")
    try:
        _mount_snapshot_storage(path)
    except BaseException:
        os.rmdir(path)
        raise
    try:
        yield path
    finally:
        # If unmount fails, leave the mountpoint alone and propagate failure.
        # Never recursively delete through a mounted or uncertain filesystem.
        _unmount_snapshot_storage(path)
        os.rmdir(path)
