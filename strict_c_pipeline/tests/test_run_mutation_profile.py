"""Phase 3 (checkpoint_error_mutation_20260702): wire the committed error profile
into run_mutation.py behind an opt-in env, without touching the two-sided proof.
"""

import json
import os
import sys
import tempfile
import subprocess
import unittest
from unittest import mock

import run_mutation


_ENV = "STRICT_C_MUTATION_ERROR_PROFILE"
_SEED_ENV = "STRICT_C_MUTATION_SEED"


def _write_profile(path, histogram):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"schema_version": 1, "histogram": histogram, "provenance": {}}, fh)


class _CapturingEngine:
    """Stand-in MutationEngine that records its ctor kwargs and injects no bug (so the
    verify/persist path is never entered -- these tests assert only the wiring)."""
    last_kwargs = None

    def __init__(self, error_profile=None, seed=None):
        _CapturingEngine.last_kwargs = {"error_profile": error_profile, "seed": seed}

    def generate_buggy_pair(self, quad):
        return {"is_buggy": False}


def _run_main_with(env, base_data=None):
    _CapturingEngine.last_kwargs = None
    base = base_data if base_data is not None else [{"quadruplet": {"code": "int f(void){return 0;}"}}]
    with mock.patch.dict(os.environ, env, clear=False), \
         mock.patch.object(run_mutation, "MutationEngine", _CapturingEngine), \
         mock.patch.object(run_mutation, "VerificationEngine", return_value=object()), \
         mock.patch.object(run_mutation, "os") as os_mod, \
         mock.patch.object(run_mutation, "load_verified_dataset", return_value=base), \
         mock.patch.object(run_mutation, "write_verified_dataset_atomic") as writer:
        # keep the real os.getenv/os.path but force INPUT to "exist"
        os_mod.path.exists.return_value = True
        os_mod.getenv.side_effect = lambda k, d=None: env.get(k, os.environ.get(k, d))
        run_mutation.main()
    return writer


class TestRunMutationProfileWiring(unittest.TestCase):
    def test_default_no_env_constructs_uniform_engine(self):
        # Clear the opt-in env if present, then run.
        env = {k: v for k, v in os.environ.items() if k not in (_ENV, _SEED_ENV)}
        with mock.patch.dict(os.environ, env, clear=True):
            _run_main_with({})
        self.assertEqual(
            _CapturingEngine.last_kwargs,
            {"error_profile": None, "seed": None},
            "no opt-in env -> today's uniform MutationEngine() exactly",
        )

    def test_env_profile_threads_histogram_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ckpt.json")
            _write_profile(path, {"sanitizer": 7, "wrong_output": 2})
            _run_main_with({_ENV: path, _SEED_ENV: "13"})
        self.assertEqual(_CapturingEngine.last_kwargs["error_profile"],
                         {"sanitizer": 7, "wrong_output": 2})
        self.assertEqual(_CapturingEngine.last_kwargs["seed"], 13)

    def test_env_set_but_missing_file_fails_closed(self):
        with self.assertRaises(SystemExit):
            _run_main_with({_ENV: "/nonexistent/profile.json"})

    def test_env_set_but_empty_histogram_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "empty.json")
            _write_profile(path, {})
            with self.assertRaises(SystemExit):
                _run_main_with({_ENV: path})

    def test_profile_loader_rejects_duplicate_authority_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "duplicate.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    '{"schema_version":999,"schema_version":1,'
                    '"histogram":{"sanitizer":7},"provenance":{}}')

            with self.assertRaisesRegex(SystemExit, "duplicate JSON key"):
                run_mutation._load_error_profile(path)

    def test_profile_loader_rejects_nonfinite_unknown_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nonfinite.json")
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(
                    '{"schema_version":1,"histogram":{"sanitizer":7},'
                    '"provenance":{},"ignored":1e999}')

            with self.assertRaisesRegex(SystemExit, "non-finite JSON number"):
                run_mutation._load_error_profile(path)

    def test_missing_base_dataset_exits_nonzero(self):
        with mock.patch.object(run_mutation.os.path, "exists", return_value=False), \
             mock.patch.object(run_mutation, "write_verified_dataset_atomic") as writer:
            with self.assertRaises(SystemExit):
                run_mutation.main()
        writer.assert_not_called()


class TestStrictSnapshotJson(unittest.TestCase):
    def test_snapshot_rejects_ambiguous_authority_json(self):
        cases = (
            ('{"status":"incomplete","status":"complete"}',
             "duplicate JSON key"),
            ('{"status":"complete","ignored":1e999}',
             "non-finite JSON number"),
            ('{"status":"complete","ignored":NaN}',
             "non-finite JSON number"),
        )
        with tempfile.TemporaryDirectory() as tmp:
            for index, (raw, message) in enumerate(cases):
                path = os.path.join(tmp, f"ambiguous-{index}.json")
                with open(path, "w", encoding="utf-8") as fh:
                    fh.write(raw)
                with self.subTest(raw=raw), self.assertRaisesRegex(
                        ValueError, message):
                    run_mutation._read_json_snapshot(
                        path, label="authority snapshot")


class _ArmEngine:
    def __init__(self, suffix, category="wrong_output"):
        self.suffix = suffix
        self.category = category

    def generate_buggy_pair(self, quad):
        return {
            **quad,
            "code": quad["code"] + self.suffix,
            "original_code": quad["code"],
            "is_buggy": True,
            "mutation_operator": f"op_{self.suffix}",
            "mutation_category": self.category,
        }


class _PairVerifier:
    def __init__(self, reject_suffixes=("/*u*/", "/*w*/")):
        self.reject_suffixes = tuple(reject_suffixes)

    def verify_c_code(self, code, testbench):
        del testbench
        if code.endswith(self.reject_suffixes):
            return {
                "success": False,
                "failure_kind": "testbench_rejection",
                "execution_attempted": True,
                "layers": {"execution": False},
                "errors": ["assertion failed"],
            }
        return {
            "success": True,
            "failure_kind": None,
            "execution_attempted": True,
            "layers": {"execution": True},
            "errors": [],
        }


def _source(index):
    return {
        "quadruplet": {
            "topic": f"topic-{index}",
            "instruction": f"implement f_{index}",
            "reasoning": "reason",
            "code": f"int f_{index}(void){{return {index};}}",
            "testbench": f"int f_{index}(void); int main(void){{return f_{index}() == {index} ? 0 : 1;}}",
        },
        "verification": {"success": True},
    }


class TestPairedMutationBuilder(unittest.TestCase):
    def test_default_arms_share_selection_algorithm(self):
        created = []

        class _CapturingArmEngine(_ArmEngine):
            def __init__(self, error_profile=None, seed=None):
                created.append({"error_profile": error_profile, "seed": seed})
                super().__init__("/*u*/" if len(created) == 1 else "/*w*/")

        with mock.patch.object(run_mutation, "MutationEngine", _CapturingArmEngine):
            run_mutation.build_paired_mutation_records(
                [_source(0)],
                _PairVerifier(),
                error_profile={"sanitizer": 7, "wrong_output": 9},
                seed=13,
                target_size=1,
            )

        self.assertEqual(created, [
            {"error_profile": {}, "seed": 13},
            {"error_profile": {"sanitizer": 7, "wrong_output": 9},
             "seed": 13},
        ])

    def test_exact_size_shared_sources_and_replay(self):
        kwargs = dict(
            base_data=[_source(i) for i in range(5)],
            verifier=_PairVerifier(),
            error_profile={"sanitizer": 9, "wrong_output": 7},
            seed=13,
            target_size=3,
            uniform_engine=_ArmEngine("/*u*/"),
            weighted_engine=_ArmEngine("/*w*/"),
        )
        random_state = __import__("random").getstate()
        first = run_mutation.build_paired_mutation_records(**kwargs)
        __import__("random").seed(999999)
        second = run_mutation.build_paired_mutation_records(**kwargs)
        __import__("random").setstate(random_state)

        self.assertEqual(first, second)
        self.assertEqual(len(first["uniform"]), 3)
        self.assertEqual(len(first["weighted"]), 3)
        uniform_sources = [
            row["mutation_provenance"]["source_sha256"]
            for row in first["uniform"]
        ]
        weighted_sources = [
            row["mutation_provenance"]["source_sha256"]
            for row in first["weighted"]
        ]
        self.assertEqual(uniform_sources, weighted_sources)
        self.assertEqual(len(set(uniform_sources)), 3)
        self.assertEqual(first["summary"]["different_mutations"], 3)

    def test_one_arm_failure_drops_source_from_both(self):
        result = run_mutation.build_paired_mutation_records(
            [_source(i) for i in range(3)],
            _PairVerifier(reject_suffixes=("/*u*/",)),
            error_profile={"wrong_output": 9},
            seed=0,
            target_size=1,
            uniform_engine=_ArmEngine("/*u*/"),
            weighted_engine=_ArmEngine("/*w*/"),
        )
        self.assertEqual(result["uniform"], [])
        self.assertEqual(result["weighted"], [])
        self.assertEqual(result["summary"]["accepted_pairs"], 0)

    def test_cached_original_proof_cannot_be_reused_for_different_source(self):
        class _DriftedEngine(_ArmEngine):
            def generate_buggy_pair(self, quad):
                result = super().generate_buggy_pair(quad)
                result["original_code"] = "different original"
                return result

        result = run_mutation.build_paired_mutation_records(
            [_source(0)],
            _PairVerifier(),
            error_profile={"wrong_output": 9},
            seed=0,
            target_size=1,
            uniform_engine=_DriftedEngine("/*u*/"),
            weighted_engine=_ArmEngine("/*w*/"),
        )
        self.assertEqual(result["summary"]["accepted_pairs"], 0)

    def test_seed_range_matches_ab_consumer(self):
        for seed in (-1, 2**64):
            with self.subTest(seed=seed), self.assertRaisesRegex(
                    ValueError, r"\[0, 2\*\*64-1\]"):
                run_mutation.build_paired_mutation_records(
                    [_source(0)], _PairVerifier(),
                    error_profile={"wrong_output": 9},
                    seed=seed, target_size=1)

    def test_profile_must_bind_exact_source_dataset(self):
        run_mutation.require_profile_dataset_binding(
            {"provenance": {"dataset_sha256": "a" * 64}}, "a" * 64)
        with self.assertRaisesRegex(ValueError, "does not match"):
            run_mutation.require_profile_dataset_binding(
                {"provenance": {"dataset_sha256": "a" * 64}}, "b" * 64)

    def test_exhaustion_can_be_required_to_fail_before_publish(self):
        with self.assertRaisesRegex(RuntimeError, "only 0 paired mutations"):
            run_mutation.require_paired_target(
                run_mutation.build_paired_mutation_records(
                    [_source(0)],
                    _PairVerifier(reject_suffixes=()),
                    error_profile={"wrong_output": 9},
                    seed=0,
                    target_size=1,
                    uniform_engine=_ArmEngine("/*u*/"),
                    weighted_engine=_ArmEngine("/*w*/"),
                ),
                target_size=1,
            )

    def test_identical_arms_fail_before_publish(self):
        result = run_mutation.build_paired_mutation_records(
            [_source(0)],
            _PairVerifier(),
            error_profile={"wrong_output": 9},
            seed=0,
            target_size=1,
            uniform_engine=_ArmEngine("/*u*/"),
            weighted_engine=_ArmEngine("/*u*/"),
        )
        with self.assertRaisesRegex(RuntimeError, "no treatment intervention"):
            run_mutation.require_paired_target(result, target_size=1)

    def test_treatment_must_move_toward_harvested_profile(self):
        helpful = run_mutation.build_paired_mutation_records(
            [_source(i) for i in range(2)], _PairVerifier(),
            error_profile={"sanitizer": 9, "wrong_output": 7},
            seed=0, target_size=2,
            uniform_engine=_ArmEngine("/*u*/", "wrong_output"),
            weighted_engine=_ArmEngine("/*w*/", "sanitizer"),
        )
        run_mutation.require_paired_target(
            helpful, target_size=2, min_profile_distance_improvement=0.05)

        harmful = run_mutation.build_paired_mutation_records(
            [_source(i) for i in range(2)], _PairVerifier(),
            error_profile={"sanitizer": 9, "wrong_output": 7},
            seed=0, target_size=2,
            uniform_engine=_ArmEngine("/*u*/", "sanitizer"),
            weighted_engine=_ArmEngine("/*w*/", "wrong_output"),
        )
        with self.assertRaisesRegex(RuntimeError, "did not move toward"):
            run_mutation.require_paired_target(
                harmful, target_size=2,
                min_profile_distance_improvement=0.05)

    def test_profile_rejects_nonfinite_negative_and_unknown_counts(self):
        for histogram in (
            {"sanitizer": float("nan")},
            {"wrong_output": -1},
            {"mystery": 2},
        ):
            with self.subTest(histogram=histogram), self.assertRaises(ValueError):
                run_mutation.validate_error_profile_document({
                    "schema_version": 2,
                    "provenance": {"checkpoint_sha256": "a" * 64},
                    "histogram": histogram,
                })

    def test_paired_publication_is_no_clobber_and_manifest_binds_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            uniform = os.path.join(tmp, "uniform.json")
            weighted = os.path.join(tmp, "weighted.json")
            manifest = os.path.join(tmp, "manifest.json")
            result = {
                "uniform": [{"verification": {"success": True}}],
                "weighted": [{"verification": {"success": True}}],
                "summary": {
                    "source_sha256": ["a" * 64],
                    "accepted_pairs": 1,
                    "different_mutations": 1,
                },
            }
            doc = run_mutation.publish_paired_mutation_artifacts(
                result,
                uniform_output=uniform,
                weighted_output=weighted,
                manifest_output=manifest,
                provenance={"input_sha256": "b" * 64,
                            "profile_sha256": "c" * 64,
                            "seed": 1, "target_size": 1},
            )
            self.assertTrue(os.path.exists(uniform))
            self.assertTrue(os.path.exists(weighted))
            self.assertEqual(doc["uniform_sha256"], run_mutation._sha256_file(uniform))
            self.assertEqual(doc["weighted_sha256"], run_mutation._sha256_file(weighted))
            original = open(uniform, "rb").read()
            with self.assertRaises(FileExistsError):
                run_mutation.publish_paired_mutation_artifacts(
                    result,
                    uniform_output=uniform,
                    weighted_output=os.path.join(tmp, "other.json"),
                    manifest_output=os.path.join(tmp, "other-manifest.json"),
                    provenance={"input_sha256": "b" * 64,
                                "profile_sha256": "c" * 64,
                                "seed": 1, "target_size": 1},
                )
            self.assertEqual(open(uniform, "rb").read(), original)

    def test_manifest_missing_retry_recovers_exact_transaction_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            uniform = os.path.join(tmp, "uniform.json")
            weighted = os.path.join(tmp, "weighted.json")
            manifest = os.path.join(tmp, "manifest.json")
            result = {
                "uniform": [{"verification": {"success": True}}],
                "weighted": [{"verification": {"success": True}}],
                "summary": {
                    "source_sha256": ["a" * 64],
                    "source_oracle_sha256": ["b" * 64],
                    "accepted_pairs": 1,
                    "different_mutations": 1,
                    "different_categories": 1,
                    "category_intervention_rate": 1.0,
                    "arm_category_histograms": {
                        "uniform": {"wrong_output": 1},
                        "weighted": {"sanitizer": 1},
                    },
                },
            }
            kwargs = dict(
                result=result,
                uniform_output=uniform,
                weighted_output=weighted,
                manifest_output=manifest,
                provenance={"input_sha256": "c" * 64,
                            "profile_sha256": "d" * 64,
                            "seed": 1, "target_size": 1},
            )
            first = run_mutation.publish_paired_mutation_artifacts(**kwargs)
            uniform_before = open(uniform, "rb").read()
            weighted_before = open(weighted, "rb").read()
            os.unlink(manifest)

            recovered = run_mutation.publish_paired_mutation_artifacts(**kwargs)

            self.assertEqual(recovered, first)
            self.assertEqual(open(uniform, "rb").read(), uniform_before)
            self.assertEqual(open(weighted, "rb").read(), weighted_before)
            self.assertTrue(os.path.exists(manifest))

    def test_help_is_non_mutating(self):
        run = subprocess.run(
            [sys.executable, run_mutation.__file__, "--help"],
            cwd=tempfile.gettempdir(),
            capture_output=True,
            text=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertIn("usage:", run.stdout.lower())

    def test_empty_base_dataset_exits_nonzero(self):
        with mock.patch.object(run_mutation.os.path, "exists", side_effect=lambda path: path == run_mutation.INPUT), \
             mock.patch.object(run_mutation, "load_verified_dataset", return_value=[]), \
             mock.patch.object(run_mutation, "write_verified_dataset_atomic") as writer:
            with self.assertRaises(SystemExit):
                run_mutation.main()
        writer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
