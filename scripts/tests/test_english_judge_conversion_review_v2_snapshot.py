"""Synthetic snapshot lifecycle order; privileged operations are injected."""

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

import english_judge_conversion_review_v2_snapshot as snapshot


@pytest.mark.parametrize("fault", [None, "copy", "open", "seal", "preflight", "body", "postflight", "close", "dispose", "writable", "held_initial", "held_pre", "held_post", "inventory_pre", "inventory_post", "writable_post"])
def test_snapshot_lifecycle(monkeypatch, fault):
    calls = []
    def step(name):
        calls.append(name)
        if fault == name:
            raise OSError(name)
    @contextmanager
    def storage():
        calls.append("allocate")
        try:
            yield "/run/owned"
        finally:
            step("dispose")
    monkeypatch.setattr(snapshot, "fresh_snapshot_storage", storage)
    def copy(*args, **kwargs):
        step("copy")
        return {".": (1,)}
    monkeypatch.setattr(snapshot, "populate_release_members", copy)
    def opened(*args):
        step("open")
        return 7
    monkeypatch.setattr(snapshot.os, "open", opened)
    monkeypatch.setattr(snapshot.os, "close", lambda fd: step("close"))
    monkeypatch.setattr(snapshot, "seal_snapshot_storage", lambda fd: step("seal"))
    observed = 0
    def identity(value):
        nonlocal observed
        observed += 1
        return (2,) if (fault, observed) in {("held_initial", 1), ("held_pre", 2), ("held_post", 3)} else (1,)
    monkeypatch.setattr(snapshot, "_identity", identity)
    monkeypatch.setattr(snapshot.os, "fstat", lambda fd: object())
    monkeypatch.setattr(snapshot.os, "fstatvfs", lambda fd:
                        SimpleNamespace(f_flag=0 if fault == "writable" or
                                        (fault == "writable_post" and "body" in calls) else snapshot.os.ST_RDONLY))
    checks = iter(["preflight", "postflight"])
    def verify(*args, **kwargs):
        phase = next(checks)
        step(phase)
        return {".": (2,) if (fault, phase) in {("inventory_pre", "preflight"),
                                                ("inventory_post", "postflight")} else (1,)}
    monkeypatch.setattr(snapshot, "_verify_staged_tree", verify)
    def run():
        with snapshot.sealed_synthetic_snapshot("/release", ()) as fd:
            assert fd == 7
            step("body")
    if fault:
        with pytest.raises((OSError, RuntimeError)):
            run()
    else:
        run()
        assert calls == ["allocate", "copy", "open", "seal", "preflight", "body", "postflight", "close", "dispose"]
    assert calls[-1] == "dispose"
    if fault in {"seal", "preflight", "writable", "held_initial", "held_pre", "inventory_pre"}:
        assert "body" not in calls
    if "open" in calls and fault != "open":
        assert "close" in calls
