"""Injected child-only privilege-drop tests; no process credentials change."""

import errno
import ctypes
from types import SimpleNamespace
import subprocess
import sys
import os
import stat
from pathlib import Path
import pytest

import english_judge_conversion_review_v2_privilege_drop as drop


def install_fake(monkeypatch, fail_at=None, drift=None):
    calls = []
    ids = {"uid": (0, 0, 0), "gid": (0, 0, 0), "groups": [42]}
    dropped = set()
    def record(name):
        calls.append(name)
        if name == fail_at:
            raise OSError(errno.EPERM, "injected failure")
    def prctl(option, arg=0, arg2=0):
        record(("prctl", option, arg, arg2))
        if option == 23:
            if arg == 3:
                raise OSError(errno.EINVAL, "last capability")
            return int(arg not in dropped or drift == "bounding")
        if option == 24:
            dropped.add(arg)
        if option == 39:
            return 0 if drift == "nnp" else 1
        if option == 47 and arg == 1:
            return int(drift == "ambient")
        return 0
    def groups(values):
        record("groups")
        ids["groups"] = values
    def uid(*values):
        record("uid")
        ids["uid"] = values
    def gid(*values):
        record("gid")
        ids["gid"] = values
    monkeypatch.setattr(drop.sys, "platform", "linux")
    monkeypatch.setattr(drop, "_prctl", prctl)
    monkeypatch.setattr(drop, "_clear_capabilities", lambda: record("clear"))
    monkeypatch.setattr(drop, "_capability_masks", lambda: (1, 0, 0) if drift == "caps" else (0, 0, 0))
    monkeypatch.setattr(drop.os, "getresuid", lambda: ids["uid"])
    monkeypatch.setattr(drop.os, "getresgid", lambda: ids["gid"])
    monkeypatch.setattr(drop.os, "getgroups", lambda: [42] if drift == "groups" else ids["groups"])
    monkeypatch.setattr(drop.os, "setgroups", groups)
    monkeypatch.setattr(drop.os, "setresuid", uid)
    monkeypatch.setattr(drop.os, "setresgid", gid)
    return calls, ids


def test_order_and_same_process_postconditions(monkeypatch):
    calls, ids = install_fake(monkeypatch)
    assert drop.drop_synthetic_child_privileges() is None
    assert calls.index(("prctl", 38, 1, 0)) < calls.index(("prctl", 24, 0, 0))
    assert calls.index(("prctl", 24, 2, 0)) < calls.index("groups")
    assert calls.index("groups") < calls.index("gid") < calls.index("uid") < calls.index("clear")
    assert ids == {"uid": (65534,) * 3, "gid": (65534,) * 3, "groups": []}


@pytest.mark.parametrize("failure", [("prctl", 38, 1, 0), ("prctl", 47, 4, 0),
    ("prctl", 24, 1, 0), "groups", "gid", "uid", "clear"])
def test_each_drop_failure_stops_immediately(monkeypatch, failure):
    calls, _ = install_fake(monkeypatch, fail_at=failure)
    with pytest.raises(OSError):
        drop.drop_synthetic_child_privileges()
    assert calls[-1] == failure


@pytest.mark.parametrize("drift", ["groups", "caps", "bounding", "ambient", "nnp"])
def test_post_drop_drift_rejects(monkeypatch, drift):
    install_fake(monkeypatch, drift=drift)
    with pytest.raises(RuntimeError):
        drop.drop_synthetic_child_privileges()


@pytest.mark.parametrize("condition", ["platform", "uid", "securebits", "unsupported", "probe_error"])
def test_preconditions_fail_before_credential_mutation(monkeypatch, condition):
    calls, ids = install_fake(monkeypatch)
    if condition == "platform":
        monkeypatch.setattr(drop.sys, "platform", "other")
    elif condition == "uid":
        ids["uid"] = (1000, 1000, 1000)
    else:
        original = drop._prctl
        def changed(option, arg=0, arg2=0):
            if condition == "securebits" and option == 27:
                return 1
            if condition == "unsupported" and option == 23:
                return 1
            if condition == "probe_error" and option == 23:
                raise OSError(errno.EPERM, "probe denied")
            return original(option, arg, arg2)
        monkeypatch.setattr(drop, "_prctl", changed)
    with pytest.raises((RuntimeError, OSError)):
        drop.drop_synthetic_child_privileges()
    assert not any(name in calls for name in ("groups", "gid", "uid", "clear"))


def test_capability_masks_include_upper_word(monkeypatch):
    def fill(name, data):
        assert name == "capget"
        data[1].effective = 1
        data[1].permitted = 2
        data[1].inheritable = 4
    monkeypatch.setattr(drop, "_cap_call", fill)
    assert drop._capability_masks() == (1 << 32, 2 << 32, 4 << 32)


def test_clear_requests_zero_for_both_abi_words(monkeypatch):
    seen = []
    def inspect(name, data):
        seen.append(name)
        assert len(data) == 2
        for item in data:
            assert (item.effective, item.permitted, item.inheritable) == (0, 0, 0)
    monkeypatch.setattr(drop, "_cap_call", inspect)
    drop._clear_capabilities()
    assert seen == ["capset"]


@pytest.mark.parametrize("operation", ["prctl", "capset", "capget"])
@pytest.mark.parametrize("failure", [False, True])
def test_libc_wrappers_and_errno(monkeypatch, operation, failure):
    seen = []
    class Call:
        def __call__(self, *args):
            seen.append(args)
            if operation == "prctl":
                assert args == (38, 1, 0, 0, 0)
            else:
                header = ctypes.cast(args[0], ctypes.POINTER(drop._Header)).contents
                assert header.version == 0x20080522
                assert header.pid == 0
                assert len(args[1]) == 2
            if failure:
                ctypes.set_errno(errno.EPERM)
                return -1
            return 0
    call = Call()
    def library(name, **kwargs):
        assert name is None and kwargs == {"use_errno": True}
        return SimpleNamespace(**{operation: call})
    monkeypatch.setattr(drop.ctypes, "CDLL", library)
    def invoke():
        if operation == "prctl":
            return drop._prctl(38, 1)
        return drop._cap_call(operation, (drop._Data * 2)())
    if failure:
        with pytest.raises(OSError) as error:
            invoke()
        assert error.value.errno == errno.EPERM
    else:
        invoke()
    assert len(seen) == 1


@pytest.mark.parametrize("failure", [False, True])
def test_descriptor_close_uses_full_range_and_propagates_failure(monkeypatch, failure):
    monkeypatch.setattr(drop.sys, "platform", "linux")
    class Call:
        def __call__(self, first, last, flags):
            assert (first, last, flags) == (3, 0xffffffff, 0)
            if failure:
                ctypes.set_errno(errno.ENOSYS)
                return -1
            return 0
    monkeypatch.setattr(drop.ctypes, "CDLL", lambda *args, **kwargs:
                        SimpleNamespace(close_range=Call()))
    if failure:
        with pytest.raises(OSError) as error:
            drop.close_synthetic_child_descriptors()
        assert error.value.errno == errno.ENOSYS
    else:
        drop.close_synthetic_child_descriptors()


@pytest.mark.skipif(sys.platform != "linux", reason="Linux close_range fixture")
def test_disposable_child_closes_descriptors_above_lowered_limit():
    code = '''
import errno, os, resource, sys
from english_judge_conversion_review_v2_privilege_drop import close_synthetic_child_descriptors
directory = int(sys.argv[1])
os.dup2(directory, 200, inheritable=True)
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
close_synthetic_child_descriptors()
for descriptor in (directory, 200):
    try:
        os.fstat(descriptor)
    except OSError as error:
        assert error.errno == errno.EBADF
    else:
        raise AssertionError('directory descriptor survived')
for descriptor in (0, 1, 2):
    os.fstat(descriptor)
print('DESCRIPTORS_CLOSED')
'''
    descriptor = os.open(".", os.O_RDONLY | os.O_DIRECTORY)
    try:
        result = subprocess.run([sys.executable, "-c", code, str(descriptor)],
                                pass_fds=(descriptor,), capture_output=True,
                                text=True, timeout=10)
    finally:
        os.close(descriptor)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "DESCRIPTORS_CLOSED\n"


def test_descriptor_close_rejects_nonlinux_before_libc(monkeypatch):
    monkeypatch.setattr(drop.sys, "platform", "other")
    def forbidden(*args, **kwargs):
        pytest.fail("libc loaded on unsupported platform")
    monkeypatch.setattr(drop.ctypes, "CDLL", forbidden)
    with pytest.raises(RuntimeError):
        drop.close_synthetic_child_descriptors()


def test_missing_close_range_has_no_fallback(monkeypatch):
    monkeypatch.setattr(drop.sys, "platform", "linux")
    monkeypatch.setattr(drop.ctypes, "CDLL", lambda *args, **kwargs: SimpleNamespace())
    with pytest.raises(AttributeError):
        drop.close_synthetic_child_descriptors()


def test_preparation_orders_drop_before_descriptor_close(monkeypatch):
    calls = []
    monkeypatch.setattr(drop, "enter_synthetic_child_root", lambda fd: calls.append(("root", fd)))
    monkeypatch.setattr(drop, "drop_synthetic_child_privileges", lambda: calls.append("drop"))
    monkeypatch.setattr(drop, "close_synthetic_child_descriptors", lambda: calls.append("close"))
    drop.prepare_synthetic_child_or_exit(7)
    assert calls == [("root", 7), "drop", "close"]


@pytest.mark.parametrize("stage", ["root", "drop", "close"])
@pytest.mark.parametrize("exception", ["RuntimeError", "KeyboardInterrupt", "SystemExit"])
def test_disposable_child_failure_cannot_fall_through(stage, exception):
    code = f'''
import atexit
import english_judge_conversion_review_v2_privilege_drop as child
atexit.register(lambda: print('ATEXIT_MUST_NOT_RUN', flush=True))
def fail():
    raise {exception}('synthetic child failure')
def forbidden():
    print('LATER_STEP_MUST_NOT_RUN', flush=True)
child.enter_synthetic_child_root = (lambda fd: fail()) if {stage!r} == 'root' else lambda fd: None
child.drop_synthetic_child_privileges = fail if {stage!r} == 'drop' else forbidden if {stage!r} == 'root' else lambda: None
child.close_synthetic_child_descriptors = fail if {stage!r} == 'close' else forbidden
child.prepare_synthetic_child_or_exit(7)
print('FALLTHROUGH_MUST_NOT_RUN', flush=True)
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=10)
    assert result.returncode == 70, result.stderr
    assert result.stdout == result.stderr == ""


@pytest.mark.parametrize("bad", [None, True, -1, 0, 1, 2, "3"])
def test_root_descriptor_shape_rejects(bad):
    with pytest.raises((ValueError, RuntimeError)):
        drop.enter_synthetic_child_root(bad)


@pytest.mark.parametrize("fault", [None, "owner", "mode", "file", "writable", "identity", "chroot", "fchdir", "chdir"])
def test_held_root_entry_checks_identity_and_order(monkeypatch, fault):
    calls = []
    metadata = SimpleNamespace(st_uid=1 if fault == "owner" else 0,
        st_mode=(stat.S_IFREG if fault == "file" else stat.S_IFDIR) |
                (0o755 if fault == "mode" else 0o555), st_dev=9, st_ino=10)
    monkeypatch.setattr(drop.sys, "platform", "linux")
    monkeypatch.setattr(drop.os, "getresuid", lambda: (0, 0, 0))
    monkeypatch.setattr(drop.os, "fstat", lambda fd: metadata)
    monkeypatch.setattr(drop.os, "fstatvfs", lambda fd: SimpleNamespace(
        f_flag=0 if fault == "writable" else os.ST_RDONLY))
    def fchdir(fd):
        calls.append(("fchdir", fd))
        if fault == "fchdir":
            raise OSError("injected fchdir failure")
    monkeypatch.setattr(drop.os, "fchdir", fchdir)
    def chroot(path):
        calls.append(("chroot", path))
        if fault == "chroot":
            raise OSError("injected chroot failure")
    monkeypatch.setattr(drop.os, "chroot", chroot)
    def chdir(path):
        calls.append(("chdir", path))
        if fault == "chdir":
            raise OSError("injected chdir failure")
    monkeypatch.setattr(drop.os, "chdir", chdir)
    monkeypatch.setattr(drop.os, "stat", lambda path, **kwargs: SimpleNamespace(
        st_uid=metadata.st_uid, st_mode=metadata.st_mode, st_dev=9,
        st_ino=11 if fault == "identity" else 10))
    if fault:
        with pytest.raises((RuntimeError, OSError)):
            drop.enter_synthetic_child_root(7)
        if fault in {"owner", "mode", "file", "writable"}:
            assert calls == []
    else:
        drop.enter_synthetic_child_root(7)
        assert calls == [("fchdir", 7), ("chroot", "."), ("chdir", "/")]


def test_fixed_exec_uses_only_bound_paths_and_fresh_environment(monkeypatch):
    calls = []
    class Terminated(BaseException):
        pass
    monkeypatch.setattr(drop, "prepare_synthetic_child_or_exit", lambda fd: calls.append(("prepare", fd)))
    monkeypatch.setattr(drop.os, "execve", lambda *args: calls.append(("exec", args)))
    def terminate(code):
        calls.append(("exit", code))
        raise Terminated()
    monkeypatch.setattr(drop.os, "_exit", terminate)
    monkeypatch.setenv("LD_PRELOAD", "caller-injection")
    with pytest.raises(Terminated):
        drop.exec_synthetic_child_or_exit(7)
    assert calls == [("prepare", 7), ("exec", (
        "/runtime/bin/python3",
        ["/runtime/bin/python3", "-I", "-B", "-S", "/app/synthetic_bootstrap.py"],
        {"LC_ALL": "C"})), ("exit", 70)]


@pytest.mark.parametrize("stage", ["prepare", "exec"])
def test_exec_failure_terminates_without_fallthrough(stage):
    code = f'''
import english_judge_conversion_review_v2_privilege_drop as child
def fail(*args):
    raise OSError('synthetic failure')
def forbidden(*args):
    print('EXEC_AFTER_FAILED_PREPARE', flush=True)
child.prepare_synthetic_child_or_exit = fail if {stage!r} == 'prepare' else lambda fd: None
child.os.execve = fail if {stage!r} == 'exec' else forbidden
child.exec_synthetic_child_or_exit(7)
print('FALLTHROUGH', flush=True)
'''
    result = subprocess.run([sys.executable, "-c", code], capture_output=True,
                            text=True, timeout=10)
    assert result.returncode == 70, result.stderr
    assert result.stdout == result.stderr == ""


def test_synthetic_bootstrap_emits_only_false_authority_marker():
    bootstrap = Path(__file__).resolve().parents[1] / "audits" / "english_judge_synthetic_bootstrap.py"
    result = subprocess.run([sys.executable, "-I", "-B", "-S", str(bootstrap)],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout == ('{"kind":"synthetic_bootstrap_reached",'
                             '"production_authority":false,"runtime_enrolled":false}\n')
