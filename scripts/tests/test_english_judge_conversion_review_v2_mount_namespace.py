"""Mount calls must not occur before verified namespace separation."""

from types import SimpleNamespace
import ctypes
import errno
import stat
import pytest

import english_judge_conversion_review_v2_mount_namespace as mount


@pytest.mark.parametrize("fault", [None, "fd", "platform", "uid", "directory", "owner", "remount", "writable", "identity", "before", "after", "vfs"])
def test_held_storage_read_only_transition(monkeypatch, fault):
    calls = []
    monkeypatch.setattr(mount.sys, "platform", "other" if fault == "platform" else "linux")
    monkeypatch.setattr(mount.os, "getresuid", lambda: (1, 1, 1) if fault == "uid" else (0, 0, 0))
    metadata = SimpleNamespace(st_mode=stat.S_IFREG if fault == "directory" else stat.S_IFDIR | 0o700,
                               st_uid=1 if fault == "owner" else 0, st_dev=4, st_ino=5)
    observations = iter([metadata, SimpleNamespace(**{**vars(metadata), "st_ino": 6 if fault == "identity" else 5})])
    def observe(fd):
        if (fault == "before" and not calls) or (fault == "after" and calls):
            raise OSError("injected observation failure")
        return next(observations)
    def observe_vfs(fd):
        if fault == "vfs":
            raise OSError("injected filesystem observation failure")
        return SimpleNamespace(f_flag=0 if fault == "writable" else mount.os.ST_RDONLY)
    monkeypatch.setattr(mount.os, "fstat", observe)
    monkeypatch.setattr(mount.os, "fstatvfs", observe_vfs)
    def remount(fd):
        calls.append(fd)
        if fault == "remount":
            raise OSError("injected remount failure")
    monkeypatch.setattr(mount, "_remount_read_only", remount, raising=False)
    if fault:
        with pytest.raises((RuntimeError, OSError, ValueError)):
            mount.seal_snapshot_storage(True if fault == "fd" else 7)
    else:
        mount.seal_snapshot_storage(7)
    assert calls == ([] if fault in {"fd", "platform", "uid", "directory", "owner", "before"} else [7])


@pytest.mark.parametrize("failure", [False, True])
def test_read_only_remount_fixed_arguments(monkeypatch, failure):
    class Call:
        def __call__(self, *args):
            assert args == (None, b"/proc/self/fd/7", None, 32 | 1 | 2 | 4, None)
            ctypes.set_errno(errno.EBUSY)
            return -1 if failure else 0
    monkeypatch.setattr(mount.ctypes, "CDLL", lambda *a, **kw: SimpleNamespace(mount=Call()))
    if failure:
        with pytest.raises(OSError):
            mount._remount_read_only(7)
    else:
        mount._remount_read_only(7)


@pytest.mark.parametrize("fault", [None, "namespace", "mkdir", "mount", "body", "unmount", "rmdir"])
def test_storage_lifecycle(monkeypatch, fault):
    calls = []
    def step(name, result=None):
        def invoke(*args, **kwargs):
            calls.append(name)
            if fault == name:
                raise OSError(name)
            return result
        return invoke
    monkeypatch.setattr(mount, "enter_private_mount_namespace", step("namespace"))
    monkeypatch.setattr(mount.tempfile, "mkdtemp", step("mkdir", "/run/owned"))
    monkeypatch.setattr(mount, "_mount_snapshot_storage", step("mount"))
    monkeypatch.setattr(mount, "_unmount_snapshot_storage", step("unmount"))
    monkeypatch.setattr(mount.os, "rmdir", step("rmdir"))
    def run():
        with mount.fresh_snapshot_storage() as path:
            assert path == "/run/owned"
            step("body")()
    if fault:
        with pytest.raises(OSError, match=fault):
            run()
    else:
        run()
    expected = ["namespace", "mkdir", "mount", "body", "unmount", "rmdir"]
    if fault in {"namespace", "mkdir", "unmount"}:
        expected = expected[:expected.index(fault) + 1]
    elif fault == "mount":
        expected = ["namespace", "mkdir", "mount", "rmdir"]
    assert calls == expected


@pytest.mark.parametrize("operation", ["mount", "umount2"])
@pytest.mark.parametrize("failure", [False, True])
def test_storage_syscalls(monkeypatch, operation, failure):
    class Call:
        def __call__(self, *args):
            if operation == "mount":
                assert args == (b"tmpfs", b"/run/owned", b"tmpfs", 6,
                                b"size=384m,nr_inodes=32768,mode=0700")
            else:
                assert args == (b"/run/owned", 0)
            ctypes.set_errno(errno.EBUSY)
            return -1 if failure else 0
    monkeypatch.setattr(mount.ctypes, "CDLL", lambda *a, **kw:
                        SimpleNamespace(**{operation: Call()}))
    invoke = mount._mount_snapshot_storage if operation == "mount" else mount._unmount_snapshot_storage
    if failure:
        with pytest.raises(OSError) as caught:
            invoke("/run/owned")
        assert caught.value.errno == errno.EBUSY
    else:
        invoke("/run/owned")


@pytest.mark.parametrize("fault", [None, "platform", "uid", "threads", "unshare", "unchanged", "private", "before", "after"])
def test_namespace_order_and_fail_closed(monkeypatch, fault):
    calls = []
    observations = iter([SimpleNamespace(st_dev=1, st_ino=2),
                         SimpleNamespace(st_dev=1, st_ino=2 if fault == "unchanged" else 3)])
    monkeypatch.setattr(mount.sys, "platform", "other" if fault == "platform" else "linux")
    monkeypatch.setattr(mount.os, "getresuid", lambda: (1, 1, 1) if fault == "uid" else (0, 0, 0))
    monkeypatch.setattr(mount.os, "listdir", lambda path: ["1", "2"] if fault == "threads" else ["1"])
    def observe(path):
        if (fault == "before" and not calls) or (fault == "after" and calls):
            raise OSError("injected namespace observation failure")
        return next(observations)
    monkeypatch.setattr(mount.os, "stat", observe)
    def unshare():
        calls.append("unshare")
        if fault == "unshare":
            raise OSError("injected unshare failure")
    def private():
        calls.append("private")
        if fault == "private":
            raise OSError("injected mount failure")
    monkeypatch.setattr(mount, "_unshare_mounts", unshare)
    monkeypatch.setattr(mount, "_make_mounts_private", private)
    if fault:
        with pytest.raises((RuntimeError, OSError)):
            mount.enter_private_mount_namespace()
        if fault in {"platform", "uid", "threads", "before"}:
            assert calls == []
        elif fault in {"unshare", "unchanged", "after"}:
            assert calls == ["unshare"]
    else:
        mount.enter_private_mount_namespace()
        assert calls == ["unshare", "private"]


@pytest.mark.parametrize("operation", ["unshare", "mount"])
@pytest.mark.parametrize("failure", [False, True])
def test_fixed_libc_arguments_and_errors(monkeypatch, operation, failure):
    seen = []
    class Call:
        def __call__(self, *args):
            seen.append(args)
            if operation == "unshare":
                assert args == (0x00020000,)
            else:
                assert args == (None, b"/", None, 16384 | (1 << 18), None)
            if failure:
                ctypes.set_errno(errno.EPERM)
                return -1
            return 0
    monkeypatch.setattr(mount.ctypes, "CDLL", lambda *args, **kwargs:
                        SimpleNamespace(**{operation: Call()}))
    invoke = mount._unshare_mounts if operation == "unshare" else mount._make_mounts_private
    if failure:
        with pytest.raises(OSError) as error:
            invoke()
        assert error.value.errno == errno.EPERM
    else:
        invoke()
    assert len(seen) == 1
