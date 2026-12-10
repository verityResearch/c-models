"""Linux synthetic child-only credential drop, not a complete supervisor.

Call only in a disposable trusted-launcher child with a parent-held snapshot.
Failure can leave partially dropped credentials: the caller must terminate,
never recover or execute the validator. No CLI or production enrollment exists.
"""

from __future__ import annotations

import ctypes
import errno
import os
import stat
import sys
from typing import NoReturn


def exec_synthetic_child_or_exit(root_descriptor: int) -> NoReturn:
    """Prepare and execute only the fixed synthetic bootstrap, or terminate.

    Parent sealing, exact runtime inventory and lifecycle gates remain required.
    No request-selected executable, bootstrap, arguments or environment exist.
    """
    try:
        prepare_synthetic_child_or_exit(root_descriptor)
        os.execve("/runtime/bin/python3",
                  ["/runtime/bin/python3", "-I", "-B", "-S", "/app/synthetic_bootstrap.py"],
                  {"LC_ALL": "C"})
    except BaseException:
        os._exit(70)
    os._exit(70)  # A successful exec never returns.


def enter_synthetic_child_root(descriptor: int) -> None:
    """Enter a held read-only directory in a disposable privileged child.

    This checks selected root properties, not mount-namespace isolation or
    absence of host-side writable aliases. Terminate the child on any failure.
    """
    if type(descriptor) is not int or not 3 <= descriptor <= 0x7fffffff:
        raise ValueError("root must be an exact non-stdio descriptor")
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0):
        raise RuntimeError("root entry requires a disposable Linux root child")
    before = os.fstat(descriptor)
    if not stat.S_ISDIR(before.st_mode) or before.st_uid != 0 \
            or stat.S_IMODE(before.st_mode) != 0o555:
        raise RuntimeError("root descriptor metadata differs")
    if not os.fstatvfs(descriptor).f_flag & os.ST_RDONLY:
        raise RuntimeError("root descriptor is not on a read-only mount")
    os.fchdir(descriptor)
    os.chroot(".")
    os.chdir("/")
    after = os.stat("/", follow_symlinks=False)
    if (after.st_dev, after.st_ino, after.st_mode, after.st_uid) != (
            before.st_dev, before.st_ino, before.st_mode, before.st_uid):
        raise RuntimeError("entered root identity differs from held descriptor")


def prepare_synthetic_child_or_exit(root_descriptor: int) -> None:
    """Prepare a disposable child; partial failure must never resume Python.

    The caller must supply its sealed snapshot descriptor. Successful return
    does not prove namespace isolation or authorize a validator exec.
    Parent-side descendant cleanup and result withholding remain mandatory.
    Never call this function in an agent, service manager or reusable process.
    """
    try:
        enter_synthetic_child_root(root_descriptor)
        drop_synthetic_child_privileges()
        close_synthetic_child_descriptors()
    except BaseException:
        # No traceback, buffered output, atexit handler or exception recovery
        # may execute with credentials left in a partially changed state.
        os._exit(70)


class _Header(ctypes.Structure):
    _fields_ = [("version", ctypes.c_uint32), ("pid", ctypes.c_int)]


class _Data(ctypes.Structure):
    _fields_ = [("effective", ctypes.c_uint32), ("permitted", ctypes.c_uint32),
                ("inheritable", ctypes.c_uint32)]


def close_synthetic_child_descriptors() -> None:
    """Close all but supervisor-owned stdio in a disposable Linux child.

    The caller must terminate on failure and prevent concurrent descriptor
    creation. No RLIMIT-based fallback or retained host-directory handle exists.
    """
    if sys.platform != "linux":
        raise RuntimeError("descriptor closure requires a disposable Linux child")
    library = ctypes.CDLL(None, use_errno=True)
    function = library.close_range
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.c_uint, ctypes.c_uint, ctypes.c_int]
    if function(3, 0xffffffff, 0) != 0:
        raise OSError(ctypes.get_errno(), "child descriptor closure failed")


def _prctl(option: int, arg: int = 0, arg2: int = 0) -> int:
    library = ctypes.CDLL(None, use_errno=True)
    function = library.prctl
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.c_int] + [ctypes.c_ulong] * 4
    value = function(option, arg, arg2, 0, 0)
    if value < 0:
        error = ctypes.get_errno()
        raise OSError(error, "privilege prctl failed")
    return value


def _cap_call(name: str, data: ctypes.Array[_Data]) -> None:
    library = ctypes.CDLL(None, use_errno=True)
    function = getattr(library, name)
    function.restype = ctypes.c_int
    function.argtypes = [ctypes.POINTER(_Header), ctypes.POINTER(_Data)]
    header = _Header(0x20080522, 0)  # Linux capability ABI v3, calling process.
    if function(ctypes.byref(header), data) != 0:
        raise OSError(ctypes.get_errno(), "privilege capability operation failed")


def _clear_capabilities() -> None:
    _cap_call("capset", (_Data * 2)())


def _capability_masks() -> tuple[int, int, int]:
    data = (_Data * 2)()
    _cap_call("capget", data)
    def mask(name: str) -> int:
        return int(getattr(data[0], name)) | (int(getattr(data[1], name)) << 32)
    return mask("effective"), mask("permitted"), mask("inheritable")


def drop_synthetic_child_privileges() -> None:
    """Irreversibly drop a disposable child to fixed fixture UID/GID 65534.

    All operations and postconditions must succeed. This does not close file
    descriptors, seal mounts, establish custody, exec code or release results.
    The fixed fixture identity must never be interpreted as reviewer enrollment.
    """
    if sys.platform != "linux" or os.getresuid() != (0, 0, 0):
        raise RuntimeError("privilege drop requires a disposable Linux root child")
    if _prctl(27) != 0:  # PR_GET_SECUREBITS
        raise RuntimeError("unexpected inherited securebits")
    capabilities = []
    for cap in range(64):
        try:
            value = _prctl(23, cap)  # PR_CAPBSET_READ
        except OSError as exc:
            if exc.errno != errno.EINVAL or cap == 0:
                raise
            break
        if value not in {0, 1}:
            raise RuntimeError("invalid capability observation")
        capabilities.append(cap)
    else:
        raise RuntimeError("kernel capability range exceeds supported ABI")
    _prctl(38, 1)  # PR_SET_NO_NEW_PRIVS
    _prctl(47, 4)  # PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL
    for cap in capabilities:
        _prctl(24, cap)  # PR_CAPBSET_DROP, before losing CAP_SETPCAP.
    os.setgroups([])
    os.setresgid(65534, 65534, 65534)
    os.setresuid(65534, 65534, 65534)
    _clear_capabilities()
    if os.getresuid() != (65534, 65534, 65534) \
            or os.getresgid() != (65534, 65534, 65534) or os.getgroups() \
            or _capability_masks() != (0, 0, 0) or _prctl(39) != 1:
        raise RuntimeError("post-drop identity or capability state differs")
    for cap in capabilities:
        if _prctl(23, cap) != 0 or _prctl(47, 1, cap) != 0:
            raise RuntimeError("post-drop bounding or ambient capability remains")
