"""Phase 0 and hardened current-verifier baseline tests."""

import argparse
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
import importlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.verification import test_evolution_baseline as baseline  # noqa: E402
from src.verification.engine import blank_noncode as engine_blank_noncode  # noqa: E402
from src.verification.test_evolution_baseline import (  # noqa: E402
    CHECKPOINT_SCHEMA,
    REPORT_SCHEMA,
    _compact_display,
    _non_negative_int,
    _verifier_for,
    curated_phase0_corpus,
    run_baseline,
    run_hardened_baseline,
)


class _FakeVE:
    def __init__(self, container_mode=None, **_kw):
        self.container_mode = container_mode


def _digest(value):
    encoded = json.dumps(
        value, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class _FakeYieldHelpers:
    """Hermetic stand-in for the Docker/provenance and pool helper surface."""

    THREAD_CAPABILITY_ALGORITHM = (
        "line-spliced-blanked-thread-create-token-segmentation-v2"
    )

    def __init__(self):
        self.source_tree_clean = True
        self.source_changes = []
        self.dataset_changes = []
        self.omit_audit_quad = False
        self.audit_quad_override = None
        self.executed = []
        self.tasks = []
        self.writes = []
        self.reservations = []
        self.loaded_schema = None
        self.resume_rows = None
        self.force_thread_capable = None
        self.thread_blanker = None

    _digest_value = staticmethod(_digest)

    @staticmethod
    def _load_harness():
        return {"blank_noncode": engine_blank_noncode}

    def _thread_capable_code(self, code, blanker):
        self.thread_blanker = blanker
        if self.force_thread_capable is not None:
            return bool(self.force_thread_capable)
        logical = re.sub(r"\\\r?\n", "", code)
        visible = blanker(logical)
        return re.search(r"\b(?:pthread_create|thrd_create)\b", visible) is not None

    @staticmethod
    def _select_rows(samples, *, sample_size, sample_seed):
        assert sample_size is None
        rows = []
        for index, sample in enumerate(samples):
            sample_sha256 = _digest(sample)
            rows.append({
                "index": index,
                "key": f"row_{index:08d}_{sample_sha256[:16]}",
                "sample_sha256": sample_sha256,
                "score": _digest([sample_seed, index, sample_sha256]),
                "sample": sample,
            })
        keys = [row["key"] for row in rows]
        return rows, {
            "algorithm": "all-rows-v1",
            "seed": sample_seed,
            "corpus_rows": len(samples),
            "selected_rows": len(samples),
            "selected_indices": list(range(len(samples))),
            "selected_keys_sha256": _digest(keys),
            "full_corpus": True,
        }

    def _runtime_provenance(
        self,
        *,
        dataset,
        expected_dataset_sha256,
        expected_image_id,
        allow_dirty_sources,
    ):
        if not self.source_tree_clean and not allow_dirty_sources:
            raise RuntimeError("measurement source files differ from HEAD")
        dataset_info = None
        if dataset is not None:
            dataset_info = {
                "path": os.path.realpath(os.path.abspath(dataset)),
                "sha256": expected_dataset_sha256 or "dataset-sha",
                "size_bytes": 10,
                "device": 1,
                "inode": 2,
            }
        return {
            "git_head": "a" * 40,
            "source_tree_clean": self.source_tree_clean,
            "source_sha256": {"baseline.py": "source-sha"},
            "dataset": dataset_info,
            "expected_anchors": {
                "dataset_sha256": expected_dataset_sha256,
                "image_id": expected_image_id,
            },
            "verifier": {
                "mode": "container" if dataset else "host",
                "image": {"id": expected_image_id} if dataset else None,
                "gcc_version": "gcc 13",
                "gcc_numeric_version": "13.3.0",
                "gcc_major": 13,
                "calibrated_gcc_major": "13",
                "exec_timeout_seconds": 2,
                "docker_timeout_seconds": 3,
                "exec_cpus": "1",
                "exec_memory": "64m",
            },
            "worker_container_image": expected_image_id or "strict-c:test",
        }

    def _row(self, task):
        quad = baseline._quad(task["sample"])
        code = quad.get("code", "")
        worker_error = None
        if code == "infra":
            admitted = False
            failure_kind = "forced_edge_infrastructure_error"
            valid_shape = True
        elif code == "narrow":
            admitted = False
            failure_kind = "spec_overflow_narrowing_quarantined"
            valid_shape = True
        elif code == "worker":
            admitted = False
            failure_kind = "measurement_worker_error"
            valid_shape = False
            worker_error = "transient worker crash"
        elif code == "malformed":
            admitted = False
            failure_kind = None
            valid_shape = False
        else:
            admitted = True
            failure_kind = None
            valid_shape = True
        result = {
            "admitted": admitted,
            "verification_success": admitted if valid_shape else None,
            "failure_kind": failure_kind,
            "errors": [] if admitted else [failure_kind or "malformed"],
            "valid_shape": valid_shape,
        }
        audit_quad = (
            None
            if admitted or self.omit_audit_quad
            else {
                key: quad.get(key, "")
                for key in ("instruction", "reasoning", "code", "testbench")
            }
        )
        if audit_quad is not None and self.audit_quad_override is not None:
            audit_quad.update(self.audit_quad_override)
        return {
            "index": task["index"],
            "key": task["key"],
            "sample_sha256": task["sample_sha256"],
            "thread_capable": task["thread_capable"],
            "off": result,
            "on": dict(result),
            "evolution": None,
            "new_reject": False,
            "audit_quad": audit_quad,
            "worker_error": worker_error,
            "timing_seconds": {"off": 0.1, "evolution": 0.0, "total": 0.1},
        }

    def _collect_rows(
        self,
        tasks,
        *,
        workers,
        completed,
        progress_every,
        on_result,
        on_result_every,
        progress_label,
    ):
        self.tasks = list(tasks)
        assert workers > 0
        assert progress_every > 0
        assert on_result_every > 0
        assert progress_label == "current-baseline"
        for task in tasks:
            if task["key"] in completed:
                continue
            self.executed.append(task["key"])
            completed[task["key"]] = self._row(task)
        if on_result is not None:
            on_result(completed)
        return [completed[task["key"]] for task in tasks]

    def _load_checkpoint(self, path, run_key, expected_rows, *, schema):
        del path, run_key
        self.loaded_schema = schema
        if self.resume_rows is not None:
            return dict(self.resume_rows)
        rows = {}
        for position, (key, identity) in enumerate(expected_rows.items()):
            valid = position == 0
            result = {
                "admitted": valid,
                "verification_success": True if valid else None,
                "failure_kind": None if valid else "measurement_worker_error",
                "errors": [] if valid else ["transient"],
                "valid_shape": valid,
            }
            rows[key] = {
                "index": identity["index"],
                "key": key,
                "sample_sha256": identity["sample_sha256"],
                "thread_capable": identity["thread_capable"],
                "off": result,
                "on": dict(result),
                "evolution": None,
                "new_reject": False,
                "audit_quad": None,
                "worker_error": None if valid else "transient",
                "timing_seconds": {},
            }
        return rows

    @staticmethod
    def _checkpoint_records(rows, run_key):
        del run_key
        return list(rows)

    def _atomic_write_json(self, path, payload):
        self.writes.append((path, payload))

    def _dataset_snapshot(self, path):
        return {
            "path": path,
            "sha256": "changed" if self.dataset_changes else "dataset-sha",
            "size_bytes": 11 if self.dataset_changes else 10,
            "device": 1,
            "inode": 2,
        }

    def _dataset_snapshot_changes(self, before, after):
        del before, after
        return list(self.dataset_changes)

    def _rehash_sources(self, repo, expected):
        del repo
        observed = dict(expected)
        for item in self.source_changes:
            observed[item] = "changed"
        return observed, list(self.source_changes)

    @staticmethod
    def _repo_root():
        return Path("/repo")

    @staticmethod
    def _validate_destinations(
        *, dataset, output, checkpoint, resume, overwrite_output
    ):
        del dataset, resume, overwrite_output
        return output, checkpoint

    @contextmanager
    def _destination_reservations(self, paths):
        self.reservations.append(tuple(paths))
        yield


def _sample(code):
    return {
        "quadruplet": {
            "instruction": f"Implement {code}.",
            "reasoning": "reason",
            "code": code,
            "testbench": "int main(void){return 0;}",
            "topic": f"topic-{code}",
        }
    }


class TestAuditCorpusHoldout(unittest.TestCase):
    """Exercise real matching against a synthetic catalog, never held cases."""

    def setUp(self):
        scripts_path = str(Path(__file__).resolve().parents[2] / "scripts")
        paths = mock.patch.object(sys, "path", [scripts_path, *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        self.guard = importlib.import_module("strict_c_holdout_guard")
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "corpus.json"
        self.held = _sample("int f_912(int x) { return x + 19; }")
        quad = self.held["quadruplet"]
        skeleton = self.guard.code_skeleton(quad["code"])
        catalog = self.guard.StrictCHoldoutCatalog(
            dataset_sha256="a" * 64,
            certificate_sha256="b" * 64,
            row_count=1,
            exact_case_ids={self.guard.canonical_quadruplet_sha256(
                quad["instruction"], quad["code"], quad["testbench"]
            ): "synthetic-held"},
            skeleton_case_ids={skeleton: "synthetic-held"},
            embedded_prefix_case_ids={},
        )
        loader = mock.patch.object(
            self.guard, "load_canonical_strict_c_holdout_catalog",
            return_value=catalog,
        )
        loader.start()
        self.addCleanup(loader.stop)

    def _write(self, rows, shape="array"):
        if shape == "envelope":
            envelopes = importlib.import_module("strict_c_admission_envelope")
            payload = envelopes.build_admission_envelope(rows, {})
        elif shape == "wrapper":
            payload = {"schema_version": 2, "samples": rows}
        else:
            payload = rows
        self.path.write_text(json.dumps(payload), encoding="utf-8")
        return self.path.read_bytes()

    def test_legacy_shapes_reject_exact_overlap_without_mutation(self):
        for shape in ("array", "wrapper"):
            with self.subTest(shape=shape):
                before = self._write([self.held], shape)
                with self.assertRaisesRegex(
                    self.guard.StrictCHoldoutOverlapError, "exact fingerprint"
                ):
                    baseline._load_samples(str(self.path))
                self.assertEqual(self.path.read_bytes(), before)

    def test_skeleton_and_nested_reference_overlap_are_rejected(self):
        variants = [
            _sample("int f_41(int x) { return x + 87; }"),
            {"quadruplet": {"original_code": self.held["quadruplet"]["code"]}},
        ]
        for row in variants:
            with self.subTest(row=row):
                self._write([row])
                with self.assertRaisesRegex(
                    self.guard.StrictCHoldoutOverlapError, "code skeleton"
                ):
                    baseline._load_samples(str(self.path))

    def test_disjoint_corpus_retains_all_supported_shapes(self):
        rows = [_sample("int identity(int x) { return x; }")]
        for shape in ("array", "wrapper", "envelope"):
            with self.subTest(shape=shape):
                before = self._write(rows, shape)
                self.assertEqual(baseline._load_samples(str(self.path)), rows)
                self.assertEqual(self.path.read_bytes(), before)

    def test_catalog_failure_is_not_an_empty_or_successful_scan(self):
        self._write([_sample("int identity(int x) { return x; }")])
        with mock.patch.object(
            self.guard, "load_canonical_strict_c_holdout_catalog",
            side_effect=self.guard.StrictCHoldoutCatalogError("stale catalog"),
        ), self.assertRaisesRegex(
            self.guard.StrictCHoldoutCatalogError, "stale catalog"
        ):
            baseline._load_samples(str(self.path))

    def test_off_scan_precedes_prefix_selection_and_workers(self):
        before = self._write([_sample("int identity(int x) { return x; }"), self.held])
        helper = _FakeYieldHelpers()
        with mock.patch.object(baseline, "_yield_helpers", return_value=helper):
            with self.assertRaises(self.guard.StrictCHoldoutOverlapError):
                run_hardened_baseline(dataset=str(self.path), limit=1)
        self.assertEqual(helper.executed, [])
        self.assertEqual(helper.writes, [])
        self.assertEqual(self.path.read_bytes(), before)

    def test_paired_harness_uses_same_guard_before_selection(self):
        self._write([_sample("int identity(int x) { return x; }"), self.held])
        yd = baseline._yield_helpers()
        provenance = {"dataset": {"path": str(self.path)}}
        with mock.patch.object(yd, "_runtime_provenance", return_value=provenance):
            with mock.patch.object(yd, "_select_rows") as select:
                with self.assertRaises(self.guard.StrictCHoldoutOverlapError):
                    yd.run_yield_delta(dataset=str(self.path), sample_size=1)
                select.assert_not_called()


class TestTestEvolutionBaseline(unittest.TestCase):
    def test_run_baseline_records_reject_set(self):
        samples = [
            {"id": "good", "quadruplet": {"code": "ok"}},
            {"id": "weak", "quadruplet": {"code": "bad"}},
            {"quadruplet": {"code": "index-id"}},
        ]

        def fake_admit(_verifier, quad):
            if quad["code"] == "bad":
                return {
                    "admitted": False,
                    "failure_kind": "collapse_trap_rejected",
                    "errors": ["constant function"],
                }
            return {"admitted": True}

        report = run_baseline(samples, fake_admit, verifier=object())

        self.assertEqual(report["total"], 3)
        self.assertEqual(report["admitted"], 2)
        self.assertEqual(report["rejected"], 1)
        self.assertEqual(report["reject_ids"], ["weak"])
        self.assertEqual(
            report["rejects"][0],
            {
                "id": "weak",
                "failure_kind": "collapse_trap_rejected",
                "errors": ["constant function"],
            },
        )

    def test_run_baseline_uses_index_when_id_missing(self):
        report = run_baseline(
            [{"quadruplet": {"code": "bad"}}],
            lambda _verifier, _quad: {"admitted": False, "failure_kind": "x"},
            verifier=None,
        )

        self.assertEqual(report["reject_ids"], ["sample_0"])

    def test_run_baseline_preserves_nested_gate_errors(self):
        report = run_baseline(
            [{"id": "bad", "quadruplet": {"code": "bad"}}],
            lambda _verifier, _quad: {
                "admitted": False,
                "verification": {
                    "failure_kind": "testbench_inadequate",
                    "errors": ["known-wrong stub passed"],
                },
            },
            verifier=None,
        )

        self.assertEqual(report["rejects"][0]["failure_kind"], "testbench_inadequate")
        self.assertEqual(report["rejects"][0]["errors"], ["known-wrong stub passed"])

    def test_trusted_curated_corpus_runs_on_host_untrusted_dataset_sandboxed(self):
        # The curated Phase-0 corpus is hand-written trusted fixtures, so it must be
        # runnable WITHOUT Docker (container_mode=False) -- otherwise the "hermetic"
        # baseline can never run in a non-Docker CI lane. A replayed --dataset is
        # untrusted LLM output and MUST stay sandboxed (container_mode=True).
        self.assertIs(_verifier_for(True, _FakeVE).container_mode, False)
        self.assertIs(_verifier_for(False, _FakeVE).container_mode, True)

    def test_curated_phase0_corpus_has_good_and_weak_cases(self):
        corpus = curated_phase0_corpus()
        ids = {sample["id"] for sample in corpus}

        self.assertIn("known_good_add", ids)
        self.assertIn("known_weak_constant", ids)
        self.assertTrue(all("quadruplet" in sample for sample in corpus))


class TestHardenedCurrentBaseline(unittest.TestCase):
    def _run(self, samples, helper=None, **kwargs):
        helper = helper or _FakeYieldHelpers()
        defaults = {
            "dataset": "/tmp/current.json",
            "expected_dataset_sha256": "dataset-sha",
            "expected_image_id": "sha256:image",
        }
        defaults.update(kwargs)
        with (
            mock.patch.object(baseline, "_yield_helpers", return_value=helper),
            mock.patch.object(baseline, "_load_samples", return_value=samples),
        ):
            report = run_hardened_baseline(**defaults)
        return report, helper

    def test_hardened_report_catalogs_f6_and_narrowing_with_audit_quads(self):
        report, helper = self._run([_sample("ok"), _sample("infra"), _sample("narrow")])

        self.assertEqual(report["schema"], REPORT_SCHEMA)
        self.assertEqual(report["status"], "valid")
        self.assertTrue(report["promotable"])
        self.assertEqual(report["summary"]["admitted"], 1)
        self.assertEqual(report["summary"]["rejected"], 2)
        self.assertEqual(
            report["summary"]["failure_kinds"],
            {
                "forced_edge_infrastructure_error": 1,
                "spec_overflow_narrowing_quarantined": 1,
            },
        )
        self.assertEqual(report["summary"]["f6_infrastructure_failure_count"], 1)
        self.assertEqual(report["summary"]["narrowing_quarantine_count"], 1)
        self.assertIsNone(report["rows"][0]["audit_quad"])
        self.assertEqual(report["rows"][1]["audit_quad"]["code"], "infra")
        self.assertEqual(report["rows"][2]["audit_quad"]["code"], "narrow")
        self.assertEqual(report["rows"][1]["sample_id"], "sample_1")
        self.assertEqual(report["rows"][1]["topic"], "topic-infra")
        self.assertTrue(all(task["run_evolution"] is False for task in helper.tasks))
        self.assertTrue(
            all(task["capture_rejected_quad"] is True for task in helper.tasks)
        )
        self.assertTrue(
            all(task["thread_capable"] is False for task in helper.tasks)
        )

    def test_content_change_changes_selected_key_and_run_key(self):
        first, _ = self._run([_sample("alpha")])
        second, _ = self._run([_sample("beta")])

        self.assertNotEqual(first["rows"][0]["key"], second["rows"][0]["key"])
        self.assertNotEqual(first["run_key"], second["run_key"])

    def test_thread_capability_is_bound_to_selection_tasks_and_rows(self):
        pthread = _sample(
            "#include <pthread.h>\n"
            "int f(void){pthread_t t; return pthread_create(&t, 0, 0, 0);}"
        )
        commented = _sample(
            "int f(void){/* pthread_create(&t, 0, 0, 0); */ return 0;}"
        )

        report, helper = self._run([pthread, commented])

        selection = report["configuration"]["selection"]
        self.assertIs(helper.thread_blanker, engine_blank_noncode)
        self.assertEqual(
            [task["thread_capable"] for task in helper.tasks],
            [True, False],
        )
        self.assertEqual(
            [row["thread_capable"] for row in report["rows"]],
            [True, False],
        )
        self.assertEqual(
            selection["thread_capability_algorithm"],
            helper.THREAD_CAPABILITY_ALGORITHM,
        )
        self.assertEqual(selection["thread_capable_rows"], 1)
        self.assertEqual(
            selection["thread_capable_keys_sha256"],
            _digest([report["rows"][0]["key"]]),
        )

    def test_thread_capability_binding_changes_run_key(self):
        sample = _sample("int f(void){return 0;}")
        ordinary = _FakeYieldHelpers()
        forced = _FakeYieldHelpers()
        forced.force_thread_capable = True

        ordinary_report, _ = self._run([sample], helper=ordinary)
        forced_report, _ = self._run([sample], helper=forced)

        self.assertNotEqual(ordinary_report["run_key"], forced_report["run_key"])
        self.assertEqual(
            ordinary_report["configuration"]["selection"][
                "thread_capable_rows"
            ],
            0,
        )
        self.assertEqual(
            forced_report["configuration"]["selection"][
                "thread_capable_rows"
            ],
            1,
        )

    def test_resumed_worker_thread_identity_mismatch_is_invalid(self):
        samples = [_sample(
            "#include <pthread.h>\n"
            "int f(void){pthread_t t; return pthread_create(&t, 0, 0, 0);}"
        )]
        _report, source = self._run(samples)
        task = source.tasks[0]
        malformed = source._row(task)
        malformed["thread_capable"] = False

        resumed = _FakeYieldHelpers()
        resumed.resume_rows = {task["key"]: malformed}
        report, resumed = self._run(
            samples,
            helper=resumed,
            checkpoint="/tmp/baseline.checkpoint.json",
            resume=True,
        )

        self.assertEqual(resumed.executed, [])
        self.assertEqual(report["status"], "invalid")
        self.assertIn(
            "thread capability does not match selection",
            "\n".join(report["summary"]["validity_errors"]),
        )

    def test_baseline_task_round_trips_real_shared_worker_checkpoint(self):
        _report, helper = self._run([_sample("ok")])
        task = helper.tasks[0]
        yd = baseline._yield_helpers()

        class FakeVerifier:
            def __init__(self, **_kwargs):
                pass

        harness = {
            "quad": baseline._quad,
            "VerificationEngine": FakeVerifier,
            "admit": lambda _verifier, _quad: {
                "admitted": True,
                "verification": {"success": True, "errors": []},
            },
            "apply_evolution": lambda *_args: self.fail(
                "baseline task enabled evolution"
            ),
        }
        with mock.patch.object(yd, "_load_harness", return_value=harness):
            row = yd._measure_row_task(task)

        self.assertIsNone(row["worker_error"])
        record = yd._checkpoint_record(row, "bound")
        expected = {
            task["key"]: {
                "index": task["index"],
                "sample_sha256": task["sample_sha256"],
                "thread_capable": False,
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "baseline.json")
            yd._atomic_write_json(path, {
                "schema": CHECKPOINT_SCHEMA,
                "run_key": "bound",
                "rows": [record],
            })
            loaded = yd._load_checkpoint(
                path,
                "bound",
                expected,
                schema=CHECKPOINT_SCHEMA,
            )
        self.assertEqual(list(loaded), [task["key"]])

    def test_limit_is_prefix_bound_and_negative_limit_is_rejected(self):
        report, _ = self._run([_sample("a"), _sample("b"), _sample("c")], limit=2)

        self.assertEqual(report["summary"]["total"], 2)
        self.assertFalse(report["summary"]["full_corpus"])
        self.assertEqual(report["configuration"]["selection"]["selected_indices"], [0, 1])
        with self.assertRaisesRegex(ValueError, "limit must be non-negative"):
            run_hardened_baseline(limit=-1)
        with self.assertRaises(argparse.ArgumentTypeError):
            _non_negative_int("-1")

    def test_worker_and_result_shape_faults_invalidate_measurement(self):
        report, _ = self._run([_sample("worker"), _sample("malformed")])

        self.assertEqual(report["status"], "invalid")
        self.assertFalse(report["promotable"])
        self.assertEqual(report["summary"]["worker_error_count"], 1)
        self.assertEqual(report["summary"]["invalid_shape_count"], 2)
        self.assertTrue(report["summary"]["validity_errors"])

    def test_rejected_row_without_audit_quad_is_invalid(self):
        helper = _FakeYieldHelpers()
        helper.omit_audit_quad = True

        report, _ = self._run([_sample("infra")], helper=helper)

        self.assertEqual(report["status"], "invalid")
        self.assertRegex(
            "\n".join(report["summary"]["validity_errors"]),
            "rejected without a complete audit quad",
        )

    def test_rejected_audit_quad_must_exactly_match_selected_sample(self):
        helper = _FakeYieldHelpers()
        helper.audit_quad_override = {"code": "different-but-complete"}

        report, _ = self._run([_sample("infra")], helper=helper)

        self.assertEqual(report["status"], "invalid")
        self.assertRegex(
            "\n".join(report["summary"]["validity_errors"]),
            "audit quad does not match selected sample",
        )

    def test_source_and_dataset_rehash_changes_fail_closed(self):
        helper = _FakeYieldHelpers()
        helper.source_changes = ["baseline.py"]
        helper.dataset_changes = ["sha256", "size_bytes"]

        report, _ = self._run([_sample("ok")], helper=helper)

        self.assertEqual(report["status"], "invalid")
        errors = "\n".join(report["summary"]["validity_errors"])
        self.assertIn("dataset changed during measurement", errors)
        self.assertIn("measurement sources changed during run", errors)

    def test_retry_worker_errors_authenticates_then_reruns_only_bad_rows(self):
        helper = _FakeYieldHelpers()

        report, helper = self._run(
            [_sample("ok"), _sample("ok")],
            helper=helper,
            checkpoint="/tmp/baseline.checkpoint.json",
            resume=True,
            retry_worker_errors=True,
        )

        self.assertEqual(helper.loaded_schema, CHECKPOINT_SCHEMA)
        self.assertEqual(len(helper.executed), 1)
        self.assertEqual(report["configuration"]["retried_checkpoint_rows"], 1)
        self.assertEqual(report["status"], "valid")
        self.assertEqual(report["summary"]["admitted"], 2)

    def test_retry_worker_errors_requires_resume_and_does_not_change_binding(self):
        with self.assertRaisesRegex(ValueError, "requires --resume"):
            run_hardened_baseline(retry_worker_errors=True)

        ordinary, _ = self._run([_sample("ok"), _sample("ok")])
        retry, _ = self._run(
            [_sample("ok"), _sample("ok")],
            checkpoint="/tmp/baseline.checkpoint.json",
            resume=True,
            retry_worker_errors=True,
        )
        self.assertEqual(ordinary["run_key"], retry["run_key"])

    def test_checkpoint_writes_use_dedicated_schema(self):
        report, helper = self._run(
            [_sample("ok")], checkpoint="/tmp/baseline.checkpoint.json"
        )

        self.assertEqual(report["status"], "valid")
        self.assertGreaterEqual(len(helper.writes), 1)
        self.assertTrue(
            all(payload["schema"] == CHECKPOINT_SCHEMA for _, payload in helper.writes)
        )
        self.assertEqual(helper.writes[-1][1]["status"], "complete")
        self.assertEqual(
            helper.reservations,
            [("/tmp/baseline.checkpoint.json",)],
        )

    def test_dirty_and_unanchored_runs_are_explicit_diagnostics(self):
        dirty = _FakeYieldHelpers()
        dirty.source_tree_clean = False
        report, _ = self._run(
            [_sample("ok")], helper=dirty, allow_dirty_sources=True
        )
        self.assertEqual(
            report["summary"]["evidence_status"],
            "dirty_source_diagnostic_only",
        )
        self.assertFalse(report["promotable"])

        unanchored, _ = self._run(
            [_sample("ok")],
            expected_dataset_sha256=None,
            expected_image_id=None,
        )
        self.assertEqual(
            unanchored["summary"]["evidence_status"],
            "unanchored_dataset_diagnostic_only",
        )

    def test_compact_display_never_contains_full_rows(self):
        report, _ = self._run([_sample("infra")])

        display = _compact_display(report, "/tmp/report.json")

        self.assertNotIn("rows", display)
        self.assertNotIn("reject_ids", display["summary"])
        self.assertNotIn("f6_infrastructure_failure_rows", display["summary"])
        self.assertEqual(display["summary"]["rejected"], 1)

    def test_cli_rejects_negative_limit_before_loading_helpers(self):
        stderr = io.StringIO()
        with (
            mock.patch.object(
                sys,
                "argv",
                ["baseline", "--out", "/tmp/out.json", "--limit", "-1"],
            ),
            mock.patch.object(baseline, "_yield_helpers") as helpers,
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as raised,
        ):
            baseline.main()

        self.assertEqual(raised.exception.code, 2)
        self.assertIn("must be a non-negative integer", stderr.getvalue())
        helpers.assert_not_called()

    def test_cli_writes_full_report_but_prints_compact_display(self):
        helper = _FakeYieldHelpers()
        report, _ = self._run([_sample("ok")])
        stdout = io.StringIO()
        with (
            mock.patch.object(
                sys, "argv", ["baseline", "--out", "/tmp/baseline.json"]
            ),
            mock.patch.object(baseline, "_yield_helpers", return_value=helper),
            mock.patch.object(
                baseline, "run_hardened_baseline", return_value=report
            ),
            redirect_stdout(stdout),
        ):
            baseline.main()

        displayed = json.loads(stdout.getvalue())
        self.assertNotIn("rows", displayed)
        self.assertEqual(helper.writes[-1][0], "/tmp/baseline.json")
        self.assertIn("rows", helper.writes[-1][1])
        self.assertEqual(helper.reservations, [("/tmp/baseline.json", None)])


if __name__ == "__main__":
    unittest.main()
