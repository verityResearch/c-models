"""Behavior-level pin per codex F1 DATA-LOSS catch (T02:50Z).

The cad125f migration of evolve_dataset's existing-output loader caught a
silent overwrite: `except (ValueError, JSONDecodeError): pass` swallowed
schema-rejection / corruption into empty-list, which then atomic-overwrote
the recoverable corpus on the next save. The append-not-overwrite contract
required fail-closed on malformed/unknown-newer input.

This file pins the fix at the BEHAVIOR level (lead's suggestion: "behavior-
level test per migrated reader, not just 'imports load_verified_dataset'").
Mirrors strict_c_pipeline/main.py's load_existing_dataset fail-closed test.
"""
import asyncio
import json
import os
import tempfile
import unittest
from unittest import mock

import evolve_dataset


class _NoOpOrchestrator:
    """No-op orchestrator: never reaches the body once the loader has refused."""
    def __init__(self, generator, verifier, concurrency_limit=5):
        pass

    async def evolve_and_verify(self, quadruplet):
        # If this gets called after a fail-closed condition fires, the test
        # asserts that NEVER happens — so this is dead code in the failing
        # paths. Keeping it for non-failing test isolation.
        return {"quadruplet": {}, "verification": {"success": True, "errors": []}}

    def log_yield(self, results, context=""):
        return None


class TestEvolveFailClosedLoad(unittest.TestCase):
    """evolve_dataset must REFUSE to continue when the existing evolved output
    is non-empty but unparseable or schema-rejected. Silent overwrite would
    destroy the recoverable corpus (codex F1 DATA-LOSS catch T02:50Z)."""

    def _run_evolve(self):
        with mock.patch.object(evolve_dataset, "TeacherModel", return_value=object()), \
             mock.patch.object(evolve_dataset, "VerificationEngine", return_value=object()), \
             mock.patch.object(evolve_dataset, "PipelineOrchestrator", _NoOpOrchestrator):
            asyncio.run(evolve_dataset.main())

    def _stage_base(self, base_path):
        """Stage a minimal valid base dataset so evolve gets past the input load."""
        os.makedirs(os.path.dirname(base_path), exist_ok=True)
        with open(base_path, "w") as f:
            json.dump([{"quadruplet": {"topic": "t", "code": "int f(void){return 0;}"}}], f)

    def test_existing_unknown_newer_schema_refuses_and_preserves(self):
        """A v99 wrapper in the existing evolved file must REFUSE the run
        (not silently empty + overwrite) AND raise SystemExit (sp F1 T01:45Z:
        nonzero exit so CI/cron $?-checks see the REFUSAL signal). Catches
        codex F1 DATA-LOSS + sp F1 silent-success-on-refusal empirically."""
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                base_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                self._stage_base(base_path)
                # Pre-seed the evolved output with an unknown-newer (v99) wrapper —
                # a "valid JSON" payload SSOT will LOUD-REJECT.
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                future_payload = {"schema_version": 99, "samples": [
                    {"quadruplet": {"topic": "preexisting", "code": "int g(void){return 1;}"}}
                ]}
                with open(output_path, "w") as f:
                    json.dump(future_payload, f)
                # Capture file mtime + content for post-run integrity check
                orig_content = open(output_path).read()

                # Per sp F1 T01:45Z: the refusal branch now sys.exit(1) so a CI/cron
                # operator running under `$?`-success-check sees REFUSAL as failure,
                # not silent-success-with-corpus-preserved.
                with self.assertRaises(SystemExit) as cm:
                    self._run_evolve()
                self.assertEqual(cm.exception.code, 1,
                                 "sp F1: refusal branch must sys.exit(1) for CI/cron "
                                 "$?-checks to detect failure, not silent return")

                # The fail-closed branch sys.exits; the existing file must
                # be UNTOUCHED so it can be inspected/repaired.
                self.assertEqual(open(output_path).read(), orig_content,
                                 "F1 DATA-LOSS: evolve_dataset silently overwrote "
                                 "the existing unknown-newer-schema corpus instead "
                                 "of failing closed.")
            finally:
                os.chdir(prev_cwd)

    def test_existing_corrupt_nonempty_refuses_and_preserves(self):
        """A non-empty file that isn't valid JSON must REFUSE — same fail-closed
        shape as the unknown-newer case + sys.exit(1) per sp F1. Catches
        corruption-induced data loss + silent-success-on-refusal."""
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                base_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                self._stage_base(base_path)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                # Truncated/garbled JSON — fails json.load
                with open(output_path, "w") as f:
                    f.write('[{"quadruplet": {"code":')
                orig_content = open(output_path).read()

                with self.assertRaises(SystemExit) as cm:
                    self._run_evolve()
                self.assertEqual(cm.exception.code, 1)

                self.assertEqual(open(output_path).read(), orig_content,
                                 "F1 DATA-LOSS: evolve_dataset silently overwrote "
                                 "the corrupt evolution corpus instead of failing closed.")
            finally:
                os.chdir(prev_cwd)

    def test_existing_bool_schema_version_refuses_and_preserves(self):
        """A bool schema_version is the SSOT-tightened rejection class — must
        also fail closed (sys.exit(1) per sp F1) since the SSOT raises ValueError
        on it (bool subclasses int but is now explicitly rejected)."""
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                base_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                self._stage_base(base_path)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "w") as f:
                    json.dump({"schema_version": True, "samples": []}, f)
                orig_content = open(output_path).read()

                with self.assertRaises(SystemExit) as cm:
                    self._run_evolve()
                self.assertEqual(cm.exception.code, 1)

                self.assertEqual(open(output_path).read(), orig_content,
                                 "F1 DATA-LOSS: evolve_dataset silently overwrote "
                                 "the bool-schema-version corpus instead of failing closed.")
            finally:
                os.chdir(prev_cwd)

    def test_existing_missing_or_empty_still_fresh_start(self):
        """Behavior-preservation pin: missing-file + empty-file MUST continue
        to be treated as fresh-start ([]) — the fail-closed fix is for malformed/
        rejected, NOT for missing/empty (those are legitimate fresh starts).
        Mirrors the strict_c main.py fail-closed pattern."""
        prev_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                base_path = "strict_c_pipeline/data/verified/dataset.json"
                output_path = "strict_c_pipeline/data/verified/evolved_dataset.json"
                self._stage_base(base_path)
                # Case 1: output file doesn't exist
                self._run_evolve()
                # After fresh-start, the evolved file should now exist (from the SSOT writer)
                self.assertTrue(os.path.exists(output_path),
                                "fresh-start should produce an evolved output file")
                # Case 2: existing file is empty / whitespace
                os.remove(output_path)
                os.makedirs(os.path.dirname(output_path), exist_ok=True)
                with open(output_path, "w") as f:
                    f.write("  \n\t  ")
                self._run_evolve()
                self.assertTrue(os.path.exists(output_path))
            finally:
                os.chdir(prev_cwd)


if __name__ == "__main__":
    unittest.main()
