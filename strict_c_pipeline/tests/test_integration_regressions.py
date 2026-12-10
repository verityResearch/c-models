"""Regression tests for the 2026-06-15 integration-regression audit (3 findings).

Run from inside strict_c_pipeline (like the other suites):
    cd strict_c_pipeline && python -m pytest tests/test_integration_regressions.py -q
"""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from scripts import generate_candidates as gc
from scripts.merge_verified_samples import has_verification_marker


class TestMergeVerificationMarker(unittest.TestCase):
    """Finding 1: success-only worker rows must merge; fail closed otherwise."""

    def test_merge_accepts_success_only_worker_row(self):
        row = {"quadruplet": {"code": "int f(void){return 1;}"},
               "verification": {"success": True}, "attempts": 1}
        self.assertTrue(has_verification_marker(row))

    def test_merge_accepts_verified_true_with_success(self):
        row = {"verified": True, "verification": {"success": True}}
        self.assertTrue(has_verification_marker(row))

    def test_merge_rejects_new_row_without_successful_verification(self):
        self.assertFalse(has_verification_marker({"quadruplet": {}}))
        self.assertFalse(has_verification_marker({"verification": {"success": False}}))
        self.assertFalse(has_verification_marker({"verification": "nope"}))

    def test_merge_rejects_verified_true_without_verification_success(self):
        self.assertFalse(has_verification_marker({"verified": True}))
        self.assertFalse(
            has_verification_marker({"verified": True, "verification": {"success": False}})
        )


class TestPerFileConsistency(unittest.TestCase):
    """Finding 2: markerless non-empty dirs must not fail open."""

    def _write(self, d, index, lines):
        (Path(d) / f"candidates_{index:04d}.jsonl").write_text(
            "".join('{"a":%d}\n' % i for i in range(lines)), encoding="utf-8"
        )

    def test_empty_dir_writes_marker(self):
        with tempfile.TemporaryDirectory() as d:
            gc.enforce_per_file_consistency(d, 5)
            self.assertEqual((Path(d) / ".per_file").read_text().strip(), "5")

    def test_marker_match_ok(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 5)
            (Path(d) / ".per_file").write_text("5")
            (Path(d) / ".attempt_stride").write_text("500")
            gc.enforce_per_file_consistency(d, 5)  # no raise
            self.assertEqual((Path(d) / ".per_file").read_text().strip(), "5")
            self.assertEqual((Path(d) / ".attempt_stride").read_text().strip(), "500")

    def test_marker_mismatch_raises(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 5)
            (Path(d) / ".per_file").write_text("5")
            with self.assertRaises(SystemExit):
                gc.enforce_per_file_consistency(d, 7)

    def test_generate_candidates_rejects_markerless_nonempty_dir(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 2)  # existing file has 2 lines
            with self.assertRaises(SystemExit):
                gc.enforce_per_file_consistency(d, 3)  # requested 3 != inferred 2
            self.assertFalse((Path(d) / ".per_file").exists())  # marker NOT blessed

    def test_markerless_matching_dir_rejects_missing_attempt_stride(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 4)
            self._write(d, 2, 4)
            self._write(d, 3, 2)  # trailing partial -- allowed
            with self.assertRaises(SystemExit):
                gc.enforce_per_file_consistency(d, 4)
            self.assertFalse((Path(d) / ".per_file").exists())
            self.assertFalse((Path(d) / ".attempt_stride").exists())

    def test_markerless_matching_dir_is_blessed_with_attempt_stride(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 4)
            self._write(d, 2, 4)
            self._write(d, 3, 2)  # trailing partial -- allowed
            (Path(d) / ".attempt_stride").write_text("400")
            gc.enforce_per_file_consistency(d, 4)  # inferred 4 == requested
            self.assertEqual((Path(d) / ".per_file").read_text().strip(), "4")
            self.assertEqual((Path(d) / ".attempt_stride").read_text().strip(), "400")

    def test_markerless_inconsistent_counts_raise(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 4)
            self._write(d, 2, 2)  # two short files among 3 -> inconsistent
            self._write(d, 3, 1)
            with self.assertRaises(SystemExit):
                gc.enforce_per_file_consistency(d, 4)

    def test_generate_candidates_rejects_invalid_marker_with_files(self):
        with tempfile.TemporaryDirectory() as d:
            self._write(d, 1, 3)
            (Path(d) / ".per_file").write_text("garbage")
            with self.assertRaises(SystemExit):
                gc.enforce_per_file_consistency(d, 3)


class TestAdmitOutputRootInvocation(unittest.TestCase):
    """Finding 3: the admission script must run from the repo root."""

    def test_admit_output_candidates_help_from_repo_root(self):
        proc = subprocess.run(
            [sys.executable, "scripts/admit_output_candidates.py", "--help"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("usage", (proc.stdout + proc.stderr).lower())


class TestScriptAuditRegressions(unittest.TestCase):
    """Regressions from the scripts/* audit."""

    def test_gen_per_topic_propagates_inner_generator_failure(self):
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/gen_per_topic.py",
                "--start",
                "0",
                "--end",
                "1",
                "--out",
                "/dev/null",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertNotEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertNotIn("SHARD DONE", proc.stdout)

    def test_gen_per_topic_finalizes_finite_family_and_resumes(self):
        """A finite family is a successful terminal partial, not a shard failure."""
        with tempfile.TemporaryDirectory() as d:
            command = [
                sys.executable,
                "scripts/gen_per_topic.py",
                "--start", "0",
                "--end", "2",
                "--out", d,
                "--per-file", "5",
                "--mib-per-topic", "1",
                "--no-auto-complexity",
            ]
            first = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )
            topic_dirs = sorted(Path(d).glob("topic_00[01]_*"))
            shards = [topic_dir / "candidates_0001.jsonl" for topic_dir in topic_dirs]
            markers = [
                Path(str(shard) + gc.STRUCTURAL_SATURATION_MARKER_SUFFIX)
                for shard in shards
            ]
            before = [shard.read_bytes() for shard in shards]
            marker_before = [marker.read_bytes() for marker in markers]
            telemetry = [
                json.loads(marker.read_text(encoding="utf-8"))
                for marker in markers
            ]

            second = subprocess.run(
                command,
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                timeout=120,
            )

            self.assertEqual(first.returncode, 0, msg=first.stdout + first.stderr)
            self.assertEqual(second.returncode, 0, msg=second.stdout + second.stderr)
            self.assertIn("SHARD DONE", first.stdout)
            self.assertIn("structural saturation", first.stdout)
            self.assertIn("existing structural saturation", second.stdout)
            self.assertEqual(len(shards), 2)
            self.assertEqual([shard.read_bytes() for shard in shards], before)
            self.assertEqual(
                [marker.read_bytes() for marker in markers],
                marker_before,
            )
            self.assertTrue(all(
                item["kind"] == "structural_saturation" for item in telemetry
            ))
            self.assertTrue(all(
                item["reason"] == "novelty_window_exhausted"
                for item in telemetry
            ))
            self.assertEqual([item["line_count"] for item in telemetry], [1, 1])
            self.assertEqual([item["complexity"] for item in telemetry], [0, 0])
            self.assertEqual(
                [item["requested_line_count"] for item in telemetry], [5, 5]
            )

    def test_verify_family_accepts_phase2_modules(self):
        proc = subprocess.run(
            [
                sys.executable,
                "scripts/verify_family.py",
                "phase2_kth_smallest",
                "0",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        self.assertIn("SUMMARY phase2_kth_smallest", proc.stdout)

    def test_shell_composition_emitted_harness_discriminates(self):
        """scripts/shell_composition.py: the discrimination pre-filter must sweep the
        SAME idx-bearing seeds the harness emits. Before the fix it swept idx-less
        seeds, so a chain could clear the pre-filter yet collapse to a single expected
        value on the emitted seeds (admit_shell then fail-closed rejects it -- wasted
        generation + a false "the harness discriminates" reasoning string). Same bug
        class the C composition engine fixed in f27b7e9; ~9% of emitted quads were
        affected. Lives here (not scripts/) so a CI lane actually collects it."""
        from scripts.shell_composition import compose_shell

        # Known pre-fix collapse case: idx=87,k=2 emitted expected=[4,4,4,4,4].
        self.assertGreaterEqual(len(set(compose_shell(87, k=2)["expected"])), 2)

        bad = []
        for k in range(1, 15):
            for idx in range(0, 600):
                quad = compose_shell(idx, k=k)
                if len(set(quad["expected"])) < 2:
                    bad.append((idx, k, quad["expected"]))
        self.assertFalse(
            bad, msg=f"{len(bad)} non-discriminating emitted harnesses, e.g. {bad[:5]}"
        )


if __name__ == "__main__":
    unittest.main()
