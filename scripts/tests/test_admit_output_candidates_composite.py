import argparse
import hashlib
import json
import os
import socket
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pytest


SCRIPTS = Path(__file__).resolve().parents[1]
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import admit_output_candidates as admit  # noqa: E402
import strict_c_generation_admission as generation_admission  # noqa: E402
from strict_c_admission_envelope import (  # noqa: E402
    admission_destination_transaction,
    build_admission_envelope,
    encode_admission_envelope,
    parse_admission_envelope,
)


def _candidate(value: int) -> dict:
    return {
        "instruction": f"Return {value}.",
        "reasoning": "Return the requested integer constant.",
        "code": f"int f_{value}(void) {{ return {value}; }}",
        "testbench": (
            "#include <assert.h>\n"
            f"int f_{value}(void);\n"
            f"int main(void) {{ assert(f_{value}() == {value}); return 0; }}\n"
        ),
        "topic": f"composite-{value}",
    }


def _args(
    root: Path,
    out: Path,
    *,
    fresh: bool,
    resume: bool,
    target: int = 2,
    max_new: int = 100,
) -> argparse.Namespace:
    return argparse.Namespace(
        seed=None,
        fresh=fresh,
        resume=resume,
        out=str(out),
        source=None,
        generation_root=[str(root)],
        expected_rows_per_family=1,
        expected_family_rows=None,
        exclude=[],
        target=target,
        require_target=True,
        max_new=max_new,
        container_image="strict-c@sha256:test",
        exec_timeout=5,
        docker_timeout=60,
        exec_cpus="1",
        exec_memory="256m",
        audit_log=None,
        skip_reject_log=[],
        save_every=1,
        workers=1,
        host=False,
    )


def _install_composite_runtime(monkeypatch, rows=None, snapshot_calls=None):
    rows = list(rows or [_candidate(0), _candidate(1)])
    origins = [
        {
            "schema": "strict-c-composite-row-origin-v1",
            "ordinal": index,
            "family_index": index,
            "root_provenance_sha256": hashlib.sha256(
                f"root-{index}".encode()
            ).hexdigest(),
            "shard_index": 1,
            "shard_name": "candidates_0001.jsonl",
            "line_number": 1,
            "row_sha256": hashlib.sha256(
                json.dumps(row, sort_keys=True).encode()
            ).hexdigest(),
        }
        for index, row in enumerate(rows)
    ]
    snapshot = object()
    expected_rows = {
        "schema": "strict-c-composite-expected-rows-v1",
        "rows_by_family": [
            {"family_index": family_index, "rows": 1}
            for family_index in range(len(rows))
        ],
    }
    expected_rows_sha256 = hashlib.sha256(
        admit._canonical_json_bytes(expected_rows)
    ).hexdigest()

    @contextmanager
    def fake_snapshot(_roots, **kwargs):
        if snapshot_calls is not None:
            snapshot_calls.append(kwargs)
        yield snapshot

    monkeypatch.setattr(
        generation_admission,
        "composite_generation_admission_snapshot",
        fake_snapshot,
    )
    monkeypatch.setattr(
        generation_admission,
        "composite_snapshot_provenance",
        lambda current: {
            "schema": generation_admission.COMPOSITE_PROVENANCE_SCHEMA,
            "scheduler": generation_admission.COMPOSITE_SCHEDULER,
            "family_count": len(rows),
            "root_count": len(rows),
            "row_count": len(rows),
            "expected_rows": expected_rows,
            "expected_rows_sha256": expected_rows_sha256,
            "composite_provenance_sha256": "a" * 64,
        }
        if current is snapshot
        else pytest.fail("wrong snapshot"),
    )
    monkeypatch.setattr(
        generation_admission,
        "iter_composite_candidate_rows",
        lambda current: iter(range(len(rows)))
        if current is snapshot
        else pytest.fail("wrong snapshot"),
    )

    def materialize(current, handle):
        assert current is snapshot
        return dict(origins[handle]), dict(rows[handle])

    monkeypatch.setattr(
        generation_admission, "materialize_composite_candidate_row", materialize
    )
    monkeypatch.setattr(
        generation_admission,
        "assert_composite_snapshot_current",
        lambda current, **_kwargs: current is snapshot
        or pytest.fail("wrong snapshot"),
    )
    fake_verifier = argparse.Namespace(
        certification_docker_authority={"context": "test", "endpoint": "test"}
    )
    monkeypatch.setattr(
        admit,
        "_build_composite_verifier",
        lambda _args: (
            fake_verifier,
            {"policy": "bound"},
            "b" * 64,
            admit._verdict_environment_sha256(),
        ),
    )
    monkeypatch.setattr(admit, "_assert_composite_policy_current", lambda *_a, **_k: None)
    monkeypatch.setattr(admit, "_admission_source_sha256", lambda: "c" * 64)
    monkeypatch.setattr(admit, "record_admit_outcome", lambda **_kwargs: None)
    monkeypatch.setattr(admit, "emit_summary_to", lambda _stream: None)
    monkeypatch.setattr(
        admit,
        "stamp_sample_with_difficulty",
        lambda sample: sample.update(
            {
                "difficulty": {
                    "scalar": 0.5,
                    "signals": {},
                    "confidence": 1.0,
                }
            }
        ),
    )
    oracle_calls = []

    def admit_row(_verifier, quad, **_kwargs):
        oracle_calls.append(quad["topic"])
        return {
            "admitted": True,
            "verification": {
                "success": True,
                "failure_kind": None,
                "errors": [],
                "_completion_nonce": f"{len(oracle_calls):032x}",
            },
        }

    monkeypatch.setattr(admit, "admit_c_quad", admit_row)
    return oracle_calls


def _worker_result(task, *, admitted=True, failure_kind="compilation"):
    ordinal = task["source_ordinal"]
    admission = {
        "admitted": admitted,
        "verification": {
            "success": admitted,
            "failure_kind": None if admitted else failure_kind,
            "errors": [] if admitted else [failure_kind],
            "_completion_nonce": f"{ordinal + 1:032x}",
        },
    }
    return admit._self_hashed(
        {
            "schema": admit.COMPOSITE_WORKER_RESULT_SCHEMA,
            "worker_task_sha256": task["worker_task_sha256"],
            "admission": admission,
        },
        "worker_result_sha256",
    )


class _FakeFuture:
    def __init__(self, owner, index):
        self.owner = owner
        self.index = index
        self._done = False
        self._result = None
        self._error = None
        self._cancelled = False

    def result(self):
        self.owner.complete()
        if self._error is not None:
            raise self._error
        return self._result

    def cancel(self):
        if self._done:
            return False
        self._cancelled = True
        self._done = True
        return True

    def cancelled(self):
        return self._cancelled

    def done(self):
        return self._done


class _FakeExecutor:
    def __init__(self, result_factory, *, reverse=True):
        self.result_factory = result_factory
        self.reverse = reverse
        self.entries = []
        self.completion_order = []
        self.shutdown_calls = []
        self._processes = {}

    def submit(self, _fn, task):
        future = _FakeFuture(self, len(self.entries))
        self.entries.append((dict(task), future))
        return future

    def complete(self):
        pending = [entry for entry in self.entries if not entry[1]._done]
        if self.reverse:
            pending.reverse()
        for task, future in pending:
            self.completion_order.append(task["source_ordinal"])
            try:
                future._result = self.result_factory(task)
            except BaseException as exc:
                future._error = exc
            future._done = True

    def shutdown(self, *, wait, cancel_futures):
        self.shutdown_calls.append((wait, cancel_futures))


def test_terminate_composite_executor_kills_stubborn_workers():
    class StubbornProcess:
        def __init__(self):
            self.alive = True
            self.calls = []

        def is_alive(self):
            return self.alive

        def terminate(self):
            self.calls.append("terminate")

        def join(self, timeout):
            self.calls.append(("join", timeout))

        def kill(self):
            self.calls.append("kill")
            self.alive = False

    process = StubbornProcess()
    executor = _FakeExecutor(_worker_result)
    executor._processes = {123: process}

    admit._terminate_composite_executor(executor)

    assert executor.shutdown_calls == [(False, True)]
    assert process.calls[0] == "terminate"
    assert process.calls[1][0] == "join"
    assert 24 <= process.calls[1][1] <= admit.COMPOSITE_TERMINATION_GRACE_SECONDS
    assert process.calls[2:] == ["kill", ("join", 5)]


def test_composite_fresh_partial_resume_matches_exact_cursor(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    oracle_calls = _install_composite_runtime(monkeypatch)

    with admission_destination_transaction(out) as destination:
        first_rc = admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        )
    first = parse_admission_envelope(out.read_bytes())
    assert first_rc == 2
    assert first["admission_manifest"]["checkpoint"]["status"] == "active"
    assert first["admission_manifest"]["checkpoint"]["next_source_ordinal"] == 1
    assert len(first["samples"]) == 1
    assert first["samples"][0]["verification"]["_completion_nonce"] == (
        f"{1:032x}"
    )

    with admission_destination_transaction(out) as destination:
        second_rc = admit._main_composite_locked(
            _args(root, out, fresh=False, resume=True),
            out,
            generation_roots=[root],
            destination=destination,
        )
    second = parse_admission_envelope(out.read_bytes())
    assert second_rc == 0
    assert second["admission_manifest"]["checkpoint"]["status"] == "target_reached"
    assert second["admission_manifest"]["checkpoint"]["next_source_ordinal"] == 2
    assert len(second["samples"]) == 2
    # Resume re-oracled row 0 with nonce 2, then admitted row 1 with nonce 3.
    # Nonce 1 remains persisted proof for row 0; deterministic evidence matches.
    assert second["samples"][0]["verification"]["_completion_nonce"] == (
        f"{1:032x}"
    )
    assert second["samples"][1]["verification"]["_completion_nonce"] == (
        f"{3:032x}"
    )
    assert oracle_calls == ["composite-0", "composite-0", "composite-1"]

    before = out.read_bytes()
    with admission_destination_transaction(out) as destination:
        noop_rc = admit._main_composite_locked(
            _args(root, out, fresh=False, resume=True),
            out,
            generation_roots=[root],
            destination=destination,
        )
    assert noop_rc == 0
    assert out.read_bytes() == before
    assert oracle_calls == [
        "composite-0",
        "composite-0",
        "composite-1",
        "composite-0",
        "composite-1",
    ]


def test_composite_resume_rejects_target_drift_without_mutation(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2
    before = out.read_bytes()

    with admission_destination_transaction(out) as destination:
        with pytest.raises(ValueError, match="run contract differs"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True, target=3),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert out.read_bytes() == before


def test_terminal_resume_rejects_destination_swap_during_reoracle(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 0

    competitor_bytes = encode_admission_envelope(
        build_admission_envelope(
            [{"competitor": True}],
            {"run_contract": {}, "checkpoint": {}},
        )
    )
    competitor = tmp_path / "competitor.json"
    competitor.write_bytes(competitor_bytes)
    real_oracle = admit.admit_c_quad
    resume_calls = 0

    def swap_on_second_reoracle(*args, **kwargs):
        nonlocal resume_calls
        resume_calls += 1
        result = real_oracle(*args, **kwargs)
        if resume_calls == 2:
            os.replace(competitor, out)
        return result

    monkeypatch.setattr(admit, "admit_c_quad", swap_on_second_reoracle)
    with admission_destination_transaction(out) as destination:
        with pytest.raises(RuntimeError, match="admission destination"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert resume_calls == 2
    assert out.read_bytes() == competitor_bytes


def test_composite_resume_restores_premerge_dedupe_keys(monkeypatch, tmp_path):
    base = {
        "instruction": "Return the input.",
        "reasoning": "The identity function returns its integer argument.",
        "code": "int f_0(int x) { return x; }",
        "testbench": (
            "#include <assert.h>\nint f_0(int x);\n"
            "int main(void) {\n    assert(f_0(0) == 0);\n"
            "    return 0;\n}\n"
        ),
        "topic": "multi-test-dedupe",
    }
    rows = [
        {
            **base,
            "tests": [
                {"input": 1, "expected": 1, "polarity": "positive"}
            ],
        },
        {
            **base,
            "tests": [
                {"input": 2, "expected": 2, "polarity": "positive"}
            ],
        },
    ]
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    oracle_calls = _install_composite_runtime(monkeypatch, rows=rows)

    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=False, resume=True),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2

    payload = parse_admission_envelope(out.read_bytes())
    assert len(payload["samples"]) == 1
    assert payload["admission_manifest"]["checkpoint"]["status"] == (
        "source_exhausted_below_target"
    )
    assert oracle_calls == ["multi-test-dedupe", "multi-test-dedupe"]


def test_composite_resume_rejects_changed_oracle_without_mutation(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2
    before = out.read_bytes()

    def reject_persisted(_verifier, _quad, **_kwargs):
        return {
            "admitted": False,
            "verification": {
                "success": False,
                "failure_kind": "compilation",
                "errors": ["current oracle rejected persisted sample"],
            },
        }

    monkeypatch.setattr(admit, "admit_c_quad", reject_persisted)
    with admission_destination_transaction(out) as destination:
        with pytest.raises(ValueError, match="current oracle revalidation"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert out.read_bytes() == before


def test_composite_resume_rejects_resigned_verification_without_mutation(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2

    forged = parse_admission_envelope(out.read_bytes())
    forged["samples"][0]["verification"]["forged_marker"] = True
    resigned = build_admission_envelope(
        forged["samples"], forged["admission_manifest"]
    )
    out.write_bytes(encode_admission_envelope(resigned))
    before = out.read_bytes()

    with admission_destination_transaction(out) as destination:
        with pytest.raises(ValueError, match="current oracle evidence"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert out.read_bytes() == before


def test_composite_resume_rejects_resigned_top_level_evidence_without_mutation(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False, max_new=1),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2

    forged = parse_admission_envelope(out.read_bytes())
    forged["samples"][0]["spec_evidence"] = [{"forged": True}]
    resigned = build_admission_envelope(
        forged["samples"], forged["admission_manifest"]
    )
    out.write_bytes(encode_admission_envelope(resigned))
    before = out.read_bytes()

    with admission_destination_transaction(out) as destination:
        with pytest.raises(ValueError, match="fields must be exactly"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert out.read_bytes() == before


def test_composite_resume_replays_forged_checkpoint_prefix_without_mutation(
    monkeypatch, tmp_path
):
    rows = [_candidate(0), _candidate(1), _candidate(2)]
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    oracle_calls = _install_composite_runtime(monkeypatch, rows=rows)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(
                root,
                out,
                fresh=True,
                resume=False,
                target=3,
                max_new=1,
            ),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2

    forged = parse_admission_envelope(out.read_bytes())
    checkpoint = forged["admission_manifest"]["checkpoint"]
    row1_origin = {
        "schema": "strict-c-composite-row-origin-v1",
        "ordinal": 1,
        "family_index": 1,
        "root_provenance_sha256": hashlib.sha256(b"root-1").hexdigest(),
        "shard_index": 1,
        "shard_name": "candidates_0001.jsonl",
        "line_number": 1,
        "row_sha256": hashlib.sha256(
            json.dumps(rows[1], sort_keys=True).encode()
        ).hexdigest(),
    }
    forged_prefix = admit._extend_source_prefix(
        checkpoint["processed_prefix_sha256"], row1_origin
    )
    forged_counters = json.loads(json.dumps(checkpoint["counters"]))
    forged_counters["processed"] = 2
    forged_counters["checked"] = 2
    forged_counters["rejected"] = {"compilation": 1}
    forged["admission_manifest"]["checkpoint"] = (
        admit._build_composite_checkpoint(
            sequence=checkpoint["sequence"] + 1,
            status="active",
            cursor=2,
            prefix_sha256=forged_prefix,
            counters=forged_counters,
            sample_count=1,
        )
    )
    resigned = build_admission_envelope(
        forged["samples"], forged["admission_manifest"]
    )
    out.write_bytes(encode_admission_envelope(resigned))
    before = out.read_bytes()

    with admission_destination_transaction(out) as destination:
        with pytest.raises(ValueError, match="admits unpersisted source ordinal 1"):
            admit._main_composite_locked(
                _args(root, out, fresh=False, resume=True, target=3),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert oracle_calls == ["composite-0", "composite-0", "composite-1"]
    assert out.read_bytes() == before


def test_composite_fresh_rejects_producer_evidence_without_publication(
    monkeypatch, tmp_path
):
    row = {**_candidate(0), "spec_evidence": [{"forged": True}]}
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    oracle_calls = _install_composite_runtime(monkeypatch, rows=[row])

    with admission_destination_transaction(out) as destination:
        with pytest.raises(RuntimeError, match="producer-controlled"):
            admit._main_composite_locked(
                _args(root, out, fresh=True, resume=False, target=1),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert oracle_calls == []
    assert not out.exists()


def test_composite_difficulty_failure_aborts_without_publication(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)

    def fail_difficulty(_sample):
        raise ValueError("difficulty unavailable")

    monkeypatch.setattr(admit, "stamp_sample_with_difficulty", fail_difficulty)
    with admission_destination_transaction(out) as destination:
        with pytest.raises(RuntimeError, match="failed closed"):
            admit._main_composite_locked(
                _args(root, out, fresh=True, resume=False),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert not out.exists()


def test_composite_rejections_do_not_repeat_admission_checkpoints(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)
    verdicts = iter((True, False))

    def mixed_admission(_verifier, _quad, **_kwargs):
        admitted = next(verdicts)
        return {
            "admitted": admitted,
            "verification": {
                "success": admitted,
                "failure_kind": None if admitted else "compilation",
                "errors": [] if admitted else ["rejected"],
                "_completion_nonce": "1" * 32,
            },
        }

    monkeypatch.setattr(admit, "admit_c_quad", mixed_admission)
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            _args(root, out, fresh=True, resume=False),
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2

    checkpoint = parse_admission_envelope(out.read_bytes())["admission_manifest"][
        "checkpoint"
    ]
    assert checkpoint["sequence"] == 2
    assert checkpoint["status"] == "source_exhausted_below_target"


def test_composite_verdict_environment_drift_aborts_before_publication(
    monkeypatch, tmp_path
):
    root = tmp_path / "generation-root"
    root.mkdir()
    out = tmp_path / "admitted.json"
    _install_composite_runtime(monkeypatch)

    def drifting_admission(_verifier, _quad, **_kwargs):
        monkeypatch.setenv("STRICT_C_F6_EXTERNAL_TRACER", "1")
        return {
            "admitted": True,
            "verification": {
                "success": True,
                "failure_kind": None,
                "errors": [],
            },
        }

    monkeypatch.setattr(admit, "admit_c_quad", drifting_admission)
    with admission_destination_transaction(out) as destination:
        with pytest.raises(RuntimeError, match="verdict environment changed"):
            admit._main_composite_locked(
                _args(root, out, fresh=True, resume=False),
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert not out.exists()


@pytest.mark.parametrize(
    "changes,match",
    [
        ({"host": True}, "forbids --host"),
        ({"skip_reject_log": ["old.jsonl"]}, "forbids --skip-reject-log"),
        ({"require_target": False}, "requires --require-target"),
        (
            {"expected_rows_per_family": None},
            "requires --expected-rows-per-family or --expected-family-rows",
        ),
        ({"seed": "seed.json", "fresh": False, "resume": False}, "does not permit --seed"),
    ],
)
def test_composite_cli_rejects_unbound_modes(tmp_path, changes, match):
    root = tmp_path / "root"
    out = tmp_path / "out.json"
    args = _args(root, out, fresh=True, resume=False)
    for name, value in changes.items():
        setattr(args, name, value)
    with pytest.raises(ValueError, match=match):
        admit._validate_composite_cli_args(args)


@pytest.mark.parametrize(
    "value,expected",
    [
        ("0=1", (0, 1)),
        ("150=400", (150, 400)),
    ],
)
def test_expected_family_row_parser_accepts_strict_ascii_pairs(value, expected):
    assert admit._parse_expected_family_row(value) == expected


@pytest.mark.parametrize(
    "value",
    [
        "",
        "0",
        "=1",
        "0=",
        "-1=1",
        "0=-1",
        "0=0",
        "+0=1",
        "0=+1",
        " 0=1",
        "0=1 ",
        "0=1=2",
        "00=1",
        "0=01",
        "12345678901=1",
        "0=12345678901",
        "０=1",
        "0=１",
        pytest.param("9" * 5_000 + "=1", id="oversized-family-index"),
        None,
        True,
        1,
        b"0=1",
    ],
)
def test_expected_family_row_parser_rejects_malformed_or_non_ascii(value):
    with pytest.raises(argparse.ArgumentTypeError):
        admit._parse_expected_family_row(value)


def test_mapped_composite_cli_returns_canonical_current_family_plan(
    monkeypatch, tmp_path
):
    args = _args(
        tmp_path / "root",
        tmp_path / "out.json",
        fresh=True,
        resume=False,
    )
    args.expected_rows_per_family = None
    args.expected_family_rows = [(2, 3), (0, 2), (1, 1)]
    monkeypatch.setattr(admit, "_current_composite_family_count", lambda: 3)

    assert admit._validate_composite_cli_args(args) == {0: 2, 1: 1, 2: 3}


@pytest.mark.parametrize(
    "entries,match",
    [
        ([], "requires one INDEX=ROWS"),
        ({0: 1}, "requires one INDEX=ROWS"),
        ([(0, 1), (0, 2)], "repeats family index 0"),
        ([(0, 1), (2, 1)], "cover every current family"),
        ([(0, 1), (1, 1), (2, 1)], "cover every current family"),
        ([(True, 1), (1, 1)], "indices must be non-negative integers"),
        ([(0, True), (1, 1)], "values must be positive integers"),
        ([[0, 1], (1, 1)], "must be parsed INDEX=ROWS pairs"),
        ([(0, 1, 2), (1, 1)], "must be parsed INDEX=ROWS pairs"),
        (
            [(0, generation_admission.MAX_COMPOSITE_CANDIDATE_ROWS), (1, 1)],
            "exceeds composite candidate-row cap",
        ),
    ],
)
def test_expected_family_rows_canonicalizer_rejects_direct_call_hazards(
    entries, match
):
    with pytest.raises(ValueError, match=match):
        admit._canonicalize_expected_family_rows(entries, family_count=2)


@pytest.mark.parametrize("family_count", [None, True, 0, -1, 1.0])
def test_expected_family_rows_canonicalizer_rejects_invalid_family_count(
    family_count,
):
    with pytest.raises(ValueError, match="family count"):
        admit._canonicalize_expected_family_rows(
            [(0, 1)], family_count=family_count
        )


def test_composite_cli_rejects_both_completeness_plan_modes(tmp_path):
    args = _args(
        tmp_path / "root",
        tmp_path / "out.json",
        fresh=True,
        resume=False,
    )
    args.expected_family_rows = [(0, 1)]
    with pytest.raises(ValueError, match="mutually exclusive"):
        admit._validate_composite_cli_args(args)


@pytest.mark.parametrize("workers", [None, True, False, 0, -1, 17, 1.0, "2"])
def test_composite_cli_rejects_invalid_worker_count(tmp_path, workers):
    args = _args(
        tmp_path / "root",
        tmp_path / "out.json",
        fresh=True,
        resume=False,
    )
    args.workers = workers
    with pytest.raises(ValueError, match="--workers must be an integer"):
        admit._validate_composite_cli_args(args)


@pytest.mark.parametrize("uniform", [True, False, 0, -1, 1.0, "1"])
def test_composite_cli_rejects_non_positive_or_non_integer_uniform_plan(
    tmp_path, uniform
):
    args = _args(
        tmp_path / "root",
        tmp_path / "out.json",
        fresh=True,
        resume=False,
    )
    args.expected_rows_per_family = uniform
    with pytest.raises(ValueError, match="must be greater than zero"):
        admit._validate_composite_cli_args(args)


def test_composite_main_passes_canonical_mapped_plan_to_snapshot(
    monkeypatch, tmp_path
):
    roots = [tmp_path / "root-0", tmp_path / "root-1"]
    for root in roots:
        root.mkdir()
    out = tmp_path / "out.json"
    snapshot_calls = []
    _install_composite_runtime(monkeypatch, snapshot_calls=snapshot_calls)
    monkeypatch.setattr(admit, "_current_composite_family_count", lambda: 2)
    args = _args(roots[0], out, fresh=True, resume=False)
    args.generation_root = [str(root) for root in roots]
    args.expected_rows_per_family = None
    args.expected_family_rows = [(1, 1), (0, 1)]

    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            args,
            out,
            generation_roots=roots,
            destination=destination,
        ) == 0

    assert snapshot_calls == [{"expected_rows_by_family": {0: 1, 1: 1}}]
    contract = parse_admission_envelope(out.read_bytes())["admission_manifest"][
        "run_contract"
    ]
    assert contract["schema"] == "strict-c-composite-admission-run-v4"
    assert contract["expected_rows"]["rows_by_family"] == [
        {"family_index": 0, "rows": 1},
        {"family_index": 1, "rows": 1},
    ]
    assert contract["admission_scheduler"] == {
        "schema": admit.COMPOSITE_SCHEDULER_SCHEMA,
        "policy": admit.COMPOSITE_SERIAL_SCHEDULER_POLICY,
        "worker_count": 1,
        "ordinal_window": 1,
    }


def test_parallel_reverse_completion_is_byte_stable(monkeypatch, tmp_path):
    rows = [_candidate(index) for index in range(5)]
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"

    def run_once(reverse):
        _install_composite_runtime(monkeypatch, rows=rows)
        executors = []

        def executor_factory(_workers, _config):
            executor = _FakeExecutor(_worker_result, reverse=reverse)
            executors.append(executor)
            return executor

        monkeypatch.setattr(admit, "_create_composite_executor", executor_factory)
        args = _args(root, out, fresh=True, resume=False, target=5)
        args.workers = 3
        with admission_destination_transaction(out) as destination:
            assert admit._main_composite_locked(
                args,
                out,
                generation_roots=[root],
                destination=destination,
            ) == 0
        payload = out.read_bytes()
        completion_order = [
            ordinal
            for executor in executors
            for ordinal in executor.completion_order
        ]
        out.unlink()
        return payload, completion_order

    reverse_bytes, reverse_order = run_once(True)
    forward_bytes, forward_order = run_once(False)
    assert reverse_bytes == forward_bytes
    assert reverse_order == [2, 1, 0, 4, 3]
    assert forward_order == [0, 1, 2, 3, 4]


def test_parallel_preserves_per_admit_checkpoint_cadence(monkeypatch, tmp_path):
    rows = [_candidate(index) for index in range(3)]
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch, rows=rows)
    monkeypatch.setattr(
        admit,
        "_create_composite_executor",
        lambda _workers, _config: _FakeExecutor(_worker_result),
    )
    args = _args(root, out, fresh=True, resume=False, target=3)
    args.workers = 3
    args.save_every = 1

    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            args,
            out,
            generation_roots=[root],
            destination=destination,
        ) == 0

    manifest = parse_admission_envelope(out.read_bytes())["admission_manifest"]
    assert manifest["checkpoint"]["sequence"] == 3
    assert manifest["run_contract"]["admission_scheduler"]["policy"] == (
        admit.COMPOSITE_PARALLEL_SCHEDULER_POLICY
    )


@pytest.mark.parametrize("first_admitted", [True, False])
def test_parallel_dedupe_waits_for_earlier_verdict(
    monkeypatch, tmp_path, first_admitted
):
    row = _candidate(7)
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch, rows=[row, row])
    submitted = []

    def result_factory(task):
        submitted.append(task["source_ordinal"])
        admitted = first_admitted or task["source_ordinal"] == 1
        return _worker_result(task, admitted=admitted)

    monkeypatch.setattr(
        admit,
        "_create_composite_executor",
        lambda _workers, _config: _FakeExecutor(result_factory),
    )
    args = _args(root, out, fresh=True, resume=False, target=2)
    args.workers = 2
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            args,
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2
    payload = parse_admission_envelope(out.read_bytes())
    checkpoint = payload["admission_manifest"]["checkpoint"]
    if first_admitted:
        assert submitted == [0]
        assert checkpoint["counters"]["checked"] == 1
        assert checkpoint["counters"]["skipped_existing"] == 1
    else:
        assert submitted == [0, 1]
        assert checkpoint["counters"]["checked"] == 2
        assert checkpoint["counters"]["skipped_existing"] == 0
    assert checkpoint["next_source_ordinal"] == 2
    assert len(payload["samples"]) == 1


def test_parallel_target_drains_window_without_cursor_overshoot(
    monkeypatch, tmp_path
):
    rows = [_candidate(index) for index in range(4)]
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch, rows=rows)
    submitted = []

    def result_factory(task):
        submitted.append(task["source_ordinal"])
        return _worker_result(task)

    monkeypatch.setattr(
        admit,
        "_create_composite_executor",
        lambda _workers, _config: _FakeExecutor(result_factory),
    )
    args = _args(root, out, fresh=True, resume=False, target=1)
    args.workers = 3
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            args,
            out,
            generation_roots=[root],
            destination=destination,
        ) == 0
    payload = parse_admission_envelope(out.read_bytes())
    checkpoint = payload["admission_manifest"]["checkpoint"]
    assert submitted == [2, 1, 0]
    assert checkpoint["next_source_ordinal"] == 1
    assert checkpoint["counters"]["processed"] == 1
    assert [
        sample["admission_source"]["source_ordinal"]
        for sample in payload["samples"]
    ] == [0]


@pytest.mark.parametrize(
    "result_factory,match",
    [
        (lambda _task: [], "malformed result"),
        (lambda _task: (_ for _ in ()).throw(RuntimeError("worker crash")), "worker crash"),
        (
            lambda _task: (_ for _ in ()).throw(
                RuntimeError("strict-C verdict environment changed in verifier worker")
            ),
            "verdict environment changed",
        ),
    ],
)
def test_parallel_worker_faults_fail_before_cursor_or_publication(
    monkeypatch, tmp_path, result_factory, match
):
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch)
    executor = _FakeExecutor(result_factory)
    monkeypatch.setattr(
        admit,
        "_create_composite_executor",
        lambda _workers, _config: executor,
    )
    args = _args(root, out, fresh=True, resume=False)
    args.workers = 2
    with admission_destination_transaction(out) as destination:
        with pytest.raises(RuntimeError, match=match):
            admit._main_composite_locked(
                args,
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert not out.exists()
    assert executor.shutdown_calls == [(False, True)]


def test_parallel_sigint_force_reaps_pool_before_publication(monkeypatch, tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch)
    executor = _FakeExecutor(
        lambda _task: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    monkeypatch.setattr(
        admit,
        "_create_composite_executor",
        lambda _workers, _config: executor,
    )
    args = _args(root, out, fresh=True, resume=False)
    args.workers = 2
    with admission_destination_transaction(out) as destination:
        with pytest.raises(KeyboardInterrupt):
            admit._main_composite_locked(
                args,
                out,
                generation_roots=[root],
                destination=destination,
            )
    assert not out.exists()
    assert executor.shutdown_calls == [(False, True)]


def test_parallel_partial_resume_replays_ordered_prefix(monkeypatch, tmp_path):
    rows = [_candidate(index) for index in range(3)]
    root = tmp_path / "root"
    root.mkdir()
    out = tmp_path / "out.json"
    _install_composite_runtime(monkeypatch, rows=rows)
    executors = []

    def executor_factory(_workers, _config):
        executor = _FakeExecutor(_worker_result)
        executors.append(executor)
        return executor

    monkeypatch.setattr(admit, "_create_composite_executor", executor_factory)
    first_args = _args(
        root,
        out,
        fresh=True,
        resume=False,
        target=3,
        max_new=1,
    )
    first_args.workers = 2
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            first_args,
            out,
            generation_roots=[root],
            destination=destination,
        ) == 2
    partial = parse_admission_envelope(out.read_bytes())
    assert partial["admission_manifest"]["checkpoint"]["next_source_ordinal"] == 1

    resume_args = _args(root, out, fresh=False, resume=True, target=3)
    resume_args.workers = 2
    with admission_destination_transaction(out) as destination:
        assert admit._main_composite_locked(
            resume_args,
            out,
            generation_roots=[root],
            destination=destination,
        ) == 0
    final = parse_admission_envelope(out.read_bytes())
    checkpoint = final["admission_manifest"]["checkpoint"]
    assert checkpoint["next_source_ordinal"] == 3
    assert checkpoint["counters"]["checked"] == 3
    assert [
        sample["admission_source"]["source_ordinal"]
        for sample in final["samples"]
    ] == [0, 1, 2]
    # Fresh admission, resume replay, resumed admission each own clean pool.
    assert len(executors) == 3
    assert all(executor.shutdown_calls == [(True, True)] for executor in executors)


def test_composite_parser_rejects_mutually_exclusive_plan_flags(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_output_candidates.py",
            "--fresh",
            "--out",
            str(tmp_path / "out.json"),
            "--generation-root",
            str(tmp_path / "root"),
            "--expected-rows-per-family",
            "1",
            "--expected-family-rows",
            "0=1",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        admit.main()
    assert exc_info.value.code == 2


def test_legacy_cli_rejects_mapped_completeness_plan(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_output_candidates.py",
            "--fresh",
            "--out",
            str(tmp_path / "out.json"),
            "--source",
            str(tmp_path / "source.jsonl"),
            "--expected-family-rows",
            "0=1",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        admit.main()
    assert exc_info.value.code == 2


def test_legacy_cli_rejects_parallel_worker_mode(monkeypatch, tmp_path):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "admit_output_candidates.py",
            "--fresh",
            "--out",
            str(tmp_path / "out.json"),
            "--source",
            str(tmp_path / "source.jsonl"),
            "--workers",
            "2",
        ],
    )
    with pytest.raises(SystemExit) as exc_info:
        admit.main()
    assert exc_info.value.code == 2


def test_composite_paths_reject_destination_inside_source_root(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(ValueError, match="must be outside"):
        admit._validate_generation_transaction_paths(
            [root], root / "admitted.json", None
        )


@pytest.mark.parametrize(
    "env_name",
    admit.COMPOSITE_FORBIDDEN_ROLLOUT_ENV_KEYS,
)
def test_composite_cli_rejects_rollout_blocked_optional_gates(
    monkeypatch, tmp_path, env_name
):
    root = tmp_path / "root"
    out = tmp_path / "out.json"
    monkeypatch.setenv(env_name, "1")
    with pytest.raises(ValueError, match="rollout-blocked"):
        admit._validate_composite_cli_args(
            _args(root, out, fresh=True, resume=False)
        )


def test_composite_cli_requires_harness_owned_f6_fifo(monkeypatch, tmp_path):
    monkeypatch.setenv("STRICT_C_F6_FIFO", "0")
    with pytest.raises(ValueError, match="F6_FIFO=true"):
        admit._validate_composite_cli_args(
            _args(
                tmp_path / "root",
                tmp_path / "out.json",
                fresh=True,
                resume=False,
            )
        )


@pytest.mark.parametrize(
    "template",
    [
        ".{root}.publication.json",
        ".{root}.previous",
        ".{root}.stage-fixture",
        ".{root}.retired-fixture",
        ".{root}.rejected-fixture",
    ],
)
@pytest.mark.parametrize("label", ["out", "audit"])
def test_composite_paths_reject_wrapper_control_siblings(
    tmp_path, template, label
):
    root = tmp_path / "root"
    root.mkdir()
    control = tmp_path / template.format(root=root.name)
    out = control if label == "out" else tmp_path / "out.json"
    audit = str(control) if label == "audit" else None
    with pytest.raises(ValueError, match="gen_per_topic control state"):
        admit._validate_generation_transaction_paths([root], out, audit)


@pytest.mark.parametrize(
    "template",
    [
        ".{root}.publication.json",
        ".{root}.previous",
        ".{root}.stage-fixture",
        ".{root}.retired-fixture",
        ".{root}.rejected-fixture",
    ],
)
@pytest.mark.parametrize("label", ["out", "audit"])
def test_composite_paths_reject_descendants_of_wrapper_controls_without_artifacts(
    tmp_path, template, label
):
    root = tmp_path / "root"
    root.mkdir()
    control = tmp_path / template.format(root=root.name)
    descendant = control / "admitted.json"
    out = descendant if label == "out" else tmp_path / "out.json"
    audit = str(descendant) if label == "audit" else None
    with pytest.raises(ValueError, match="gen_per_topic control state"):
        admit._validate_generation_transaction_paths([root], out, audit)
    assert not control.exists()


def test_composite_paths_reject_wrapper_lock_sibling(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    exact, _prefixes = admit._generation_control_sibling_names(root)
    lock_name = next(name for name in exact if name.startswith(".gen-per-topic-"))
    with pytest.raises(ValueError, match="gen_per_topic control state"):
        admit._validate_generation_transaction_paths(
            [root], tmp_path / lock_name, None
        )


def test_composite_run_contract_binds_exact_destination_spelling(tmp_path):
    root = tmp_path / "root"
    upper = tmp_path / "Case.json"
    lower = tmp_path / "case.json"
    args = _args(root, upper, fresh=True, resume=False)
    expected_rows = {
        "schema": "strict-c-composite-expected-rows-v1",
        "rows_by_family": [{"family_index": 0, "rows": 1}],
    }
    common = {
        "args": args,
        "composite_provenance": {
            "scheduler": "round-robin",
            "expected_rows": expected_rows,
            "expected_rows_sha256": hashlib.sha256(
                admit._canonical_json_bytes(expected_rows)
            ).hexdigest(),
            "composite_provenance_sha256": "a" * 64,
        },
        "policy_payload": {"policy": "bound"},
        "policy_sha256": "b" * 64,
        "verdict_environment_sha256": "c" * 64,
    }
    upper_contract = admit._build_composite_run_contract(
        out_path=upper, **common
    )
    lower_contract = admit._build_composite_run_contract(
        out_path=lower, **common
    )
    assert upper_contract["destination_key"] == lower_contract["destination_key"]
    assert upper_contract["schema"] == "strict-c-composite-admission-run-v4"
    assert upper_contract["expected_rows"] == expected_rows
    assert "expected_rows_per_family" not in upper_contract
    assert upper_contract["destination_path"] != lower_contract["destination_path"]
    assert upper_contract["run_contract_sha256"] != lower_contract[
        "run_contract_sha256"
    ]


def test_composite_run_contract_rejects_unbound_expected_row_plan(tmp_path):
    root = tmp_path / "root"
    out = tmp_path / "out.json"
    args = _args(root, out, fresh=True, resume=False)
    expected_rows = {
        "schema": "strict-c-composite-expected-rows-v1",
        "rows_by_family": [{"family_index": 0, "rows": 1}],
    }
    provenance = {
        "scheduler": "round-robin",
        "expected_rows": expected_rows,
        "expected_rows_sha256": "0" * 64,
        "composite_provenance_sha256": "a" * 64,
    }
    with pytest.raises(ValueError, match="expected-row plan digest"):
        admit._build_composite_run_contract(
            args=args,
            out_path=out,
            composite_provenance=provenance,
            policy_payload={"policy": "bound"},
            policy_sha256="b" * 64,
            verdict_environment_sha256="c" * 64,
        )


def test_composite_run_contract_depends_on_authenticated_plan_not_cli_spelling(
    tmp_path,
):
    root = tmp_path / "root"
    out = tmp_path / "out.json"
    uniform_args = _args(root, out, fresh=True, resume=False)
    mapped_args = _args(root, out, fresh=True, resume=False)
    mapped_args.expected_rows_per_family = None
    mapped_args.expected_family_rows = [(0, 1)]
    expected_rows = {
        "schema": "strict-c-composite-expected-rows-v1",
        "rows_by_family": [{"family_index": 0, "rows": 1}],
    }
    provenance = {
        "scheduler": "round-robin",
        "expected_rows": expected_rows,
        "expected_rows_sha256": hashlib.sha256(
            admit._canonical_json_bytes(expected_rows)
        ).hexdigest(),
        "composite_provenance_sha256": "a" * 64,
    }
    common = {
        "out_path": out,
        "composite_provenance": provenance,
        "policy_payload": {"policy": "bound"},
        "policy_sha256": "b" * 64,
        "verdict_environment_sha256": "c" * 64,
    }
    assert admit._build_composite_run_contract(
        args=uniform_args, **common
    ) == admit._build_composite_run_contract(args=mapped_args, **common)


def test_verdict_environment_binds_raw_and_effective_tempdir(monkeypatch, tmp_path):
    before = admit._verdict_environment_sha256()
    descriptor, scratch = tempfile.mkstemp(dir=tempfile.gettempdir())
    os.close(descriptor)
    os.unlink(scratch)
    assert admit._verdict_environment_sha256() == before

    monkeypatch.setenv("TMPDIR", str(tmp_path / "other-temp"))
    assert admit._verdict_environment_sha256() != before

    root = tmp_path / "root"
    root.mkdir()
    monkeypatch.setattr(admit.tempfile, "tempdir", str(root))
    with pytest.raises(ValueError, match="temporary directory.*outside"):
        admit._validate_composite_scratch_path([root], tmp_path / "out.json")

    control = tmp_path / f".{root.name}.previous"
    control.mkdir()
    monkeypatch.setattr(admit.tempfile, "tempdir", str(control))
    with pytest.raises(ValueError, match="gen_per_topic control state"):
        admit._validate_composite_scratch_path([root], tmp_path / "out.json")


def test_local_docker_authority_rejects_remote_endpoint(monkeypatch):
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.setenv("DOCKER_HOST", "tcp://example.invalid:2376")
    monkeypatch.setattr(
        admit,
        "_run_text",
        lambda command: "default"
        if command == ["docker", "context", "show"]
        else pytest.fail(f"unexpected command: {command}"),
    )
    with pytest.raises(RuntimeError, match="local Unix Docker endpoint"):
        admit._resolve_local_docker_authority()


def test_local_docker_authority_attests_unix_socket(monkeypatch, tmp_path):
    socket_path = tmp_path / "docker.sock"
    daemon = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    daemon.bind(str(socket_path))
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_TLS_VERIFY", raising=False)
    monkeypatch.delenv("DOCKER_CERT_PATH", raising=False)

    def docker_text(command):
        if command == ["docker", "context", "show"]:
            return "default"
        if command[:4] == ["docker", "context", "inspect", "default"]:
            return f"unix://{socket_path}"
        pytest.fail(f"unexpected command: {command}")

    monkeypatch.setattr(admit, "_run_text", docker_text)
    try:
        authority = admit._resolve_local_docker_authority()
    finally:
        daemon.close()
    assert authority["context"] == "default"
    assert authority["endpoint"] == f"unix://{socket_path}"
    assert authority["socket_path"] == os.path.realpath(socket_path)


def test_bound_authority_reuses_authenticated_custom_default_endpoint(
    monkeypatch, tmp_path
):
    socket_path = tmp_path / "custom-default.sock"
    daemon = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    daemon.bind(str(socket_path))
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_HOST", raising=False)
    monkeypatch.delenv("DOCKER_TLS_VERIFY", raising=False)
    monkeypatch.delenv("DOCKER_CERT_PATH", raising=False)

    def docker_text(command):
        if command == ["docker", "context", "show"]:
            return "default"
        if command[:4] == ["docker", "context", "inspect", "default"]:
            return f"unix://{socket_path}"
        pytest.fail(f"unexpected command: {command}")

    monkeypatch.setattr(admit, "_run_text", docker_text)
    authority = admit._resolve_local_docker_authority()
    monkeypatch.setattr(
        admit,
        "_run_text",
        lambda command: pytest.fail(f"fast-path Docker CLI call: {command}"),
    )
    try:
        admit._assert_bound_local_docker_authority_current(authority)
    finally:
        daemon.close()


def _bound_worker_test_state(monkeypatch, tmp_path):
    docker_config = tmp_path / ".docker"
    docker_config.mkdir()
    config_path = docker_config / "config.json"
    config_path.write_text('{"currentContext":"default"}\n', encoding="utf-8")
    socket_path = tmp_path / "docker.sock"
    daemon = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    daemon.bind(str(socket_path))
    monkeypatch.setenv("DOCKER_CONFIG", str(docker_config))
    monkeypatch.setenv("DOCKER_HOST", f"unix://{socket_path}")
    monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
    monkeypatch.delenv("DOCKER_TLS_VERIFY", raising=False)
    monkeypatch.delenv("DOCKER_CERT_PATH", raising=False)
    monkeypatch.setattr(
        admit,
        "_run_text",
        lambda command: "default"
        if command == ["docker", "context", "show"]
        else pytest.fail(f"unexpected command: {command}"),
    )
    authority = admit._resolve_local_docker_authority()
    environment_sha256 = admit._verdict_environment_sha256()
    monkeypatch.setattr(
        admit,
        "_run_text",
        lambda command: pytest.fail(f"per-row Docker CLI call: {command}"),
    )
    source_sha256 = "c" * 64
    monkeypatch.setattr(admit, "_admission_source_sha256", lambda: source_sha256)
    state = {
        "verifier": object(),
        "verdict_environment_sha256": environment_sha256,
        "admission_source_sha256": source_sha256,
        "docker_authority": authority,
        "docker_socket_fd": admit._pin_bound_local_docker_socket(authority),
        "run_contract_sha256": "d" * 64,
    }
    return state, daemon, socket_path, config_path


def _bound_worker_test_task(state, value=7):
    quad = _candidate(value)
    sample_key = admit.sample_key_from_quad(quad)
    return admit._build_composite_worker_task(
        ordinal=value,
        origin={"row_sha256": "a" * 64},
        quad=quad,
        source_key=sample_key,
        canonical_key=sample_key,
        is_multi_test=False,
        run_contract_sha256=state["run_contract_sha256"],
    )


@pytest.mark.skipif(
    not hasattr(os, "O_PATH"), reason="strict-C worker pin requires Linux O_PATH"
)
def test_worker_task_fast_attestation_keeps_exact_result_and_checks_twice(
    monkeypatch, tmp_path
):
    state, daemon, _socket_path, _config_path = _bound_worker_test_state(
        monkeypatch, tmp_path
    )
    task = _bound_worker_test_task(state)
    admission = {
        "admitted": True,
        "verification": {
            "success": True,
            "failure_kind": None,
            "errors": [],
            "_completion_nonce": "1" * 32,
        },
    }
    authority_checks = 0
    environment_checks = 0
    assert_authority = admit._assert_bound_local_docker_authority_current
    assert_environment = admit._assert_verdict_environment_current

    def count_authority(expected, *, socket_fd=None):
        nonlocal authority_checks
        authority_checks += 1
        assert socket_fd == state["docker_socket_fd"]
        assert_authority(expected, socket_fd=socket_fd)

    def count_environment(expected):
        nonlocal environment_checks
        environment_checks += 1
        assert_environment(expected)

    monkeypatch.setattr(admit, "_COMPOSITE_WORKER_STATE", state)
    monkeypatch.setattr(
        admit,
        "admit_c_quad",
        lambda verifier, quad, **kwargs: admission
        if verifier is state["verifier"]
        and quad == task["quadruplet"]
        and kwargs == {"require_citation": True}
        else pytest.fail("worker changed verifier invocation"),
    )
    monkeypatch.setattr(
        admit, "_assert_bound_local_docker_authority_current", count_authority
    )
    monkeypatch.setattr(
        admit, "_assert_verdict_environment_current", count_environment
    )
    try:
        result = admit._run_composite_worker_task(task)
    finally:
        os.close(state["docker_socket_fd"])
        daemon.close()
    assert result == admit._self_hashed(
        {
            "schema": admit.COMPOSITE_WORKER_RESULT_SCHEMA,
            "worker_task_sha256": task["worker_task_sha256"],
            "admission": admission,
        },
        "worker_result_sha256",
    )
    assert authority_checks == 2
    assert environment_checks == 2


@pytest.mark.parametrize(
    "drift,match",
    [
        ("config", "verdict environment changed"),
        ("socket", "Docker verdict authority changed"),
    ],
)
@pytest.mark.skipif(
    not hasattr(os, "O_PATH"), reason="strict-C worker pin requires Linux O_PATH"
)
def test_worker_task_fast_attestation_detects_post_verdict_drift(
    monkeypatch, tmp_path, drift, match
):
    state, daemon, socket_path, config_path = _bound_worker_test_state(
        monkeypatch, tmp_path
    )
    task = _bound_worker_test_task(state)
    replacement = None

    def drifting_admission(_verifier, _quad, **_kwargs):
        nonlocal replacement
        if drift == "config":
            config_path.write_text(
                '{"currentContext":"changed"}\n', encoding="utf-8"
            )
        else:
            daemon.close()
            socket_path.unlink()
            replacement = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            replacement.bind(str(socket_path))
        return {"admitted": True, "verification": {"success": True}}

    monkeypatch.setattr(admit, "_COMPOSITE_WORKER_STATE", state)
    monkeypatch.setattr(admit, "admit_c_quad", drifting_admission)
    try:
        with pytest.raises(RuntimeError, match=match):
            admit._run_composite_worker_task(task)
    finally:
        os.close(state["docker_socket_fd"])
        daemon.close()
        if replacement is not None:
            replacement.close()


def test_composite_checkpoint_rewrites_are_bounded_by_target():
    assert admit._effective_composite_save_every(1, 1_000) == 16
    assert admit._effective_composite_save_every(100, 1_000) == 100
    assert admit._effective_composite_save_every(0, 1_000) == 0
