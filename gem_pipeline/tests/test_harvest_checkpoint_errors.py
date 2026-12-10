"""Checkpoint-error harvesting contracts without a GPU or Docker."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import harvest_checkpoint_errors as h


def _fail(kind, *errors):
    return {"success": False, "failure_kind": kind, "errors": list(errors)}


def _dataset(path: Path, count: int = 4) -> list[dict]:
    rows = []
    for index in range(count):
        rows.append({
            "quadruplet": {
                "instruction": f"Implement int f_{index}(void).",
                "reasoning": "The bounded function returns its fixed expected value.",
                "code": f"int f_{index}(void){{return {index};}}",
                "testbench": (
                    "#include <assert.h>\n"
                    f"int f_{index}(void);\n"
                    f"int main(void){{assert(f_{index}()=={index});return 0;}}"
                ),
            },
            "verified": True,
            "verification": {"success": True},
        })
    path.write_text(json.dumps(rows), encoding="utf-8")
    return rows


class TestClassifyStudentFailure(unittest.TestCase):
    def test_buckets_real_student_failures_and_excludes_inconclusive(self):
        self.assertEqual(h.classify_student_failure(_fail("compilation", "e")),
                         "compile_error")
        self.assertEqual(h.classify_student_failure(_fail("static_analysis", "e")),
                         "compile_error")
        self.assertEqual(h.classify_student_failure(
            _fail("testbench_rejection", "x.c:4:9: runtime error: overflow")),
            "sanitizer")
        self.assertEqual(h.classify_student_failure(
            _fail("testbench_rejection", "assertion failed")), "wrong_output")
        for kind in ("infrastructure_error", "infrastructure_timeout",
                     "testbench_incomplete", "testbench_inadequate",
                     "no_generation", "contract_violation"):
            self.assertIsNone(h.classify_student_failure(_fail(kind, "x")))


class TestVerifiedCases(unittest.TestCase):
    def test_snapshot_dataset_must_regenerate_checkpoint_bound_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "verified.json"
            rows = _dataset(dataset)
            canonical = b'{"instruction":"bound","response":"row"}\n'

            def converter(source, output, require_verification=True):
                self.assertTrue(require_verification)
                self.assertEqual(json.loads(Path(source).read_text()), rows)
                Path(output).write_bytes(canonical)

            cases, provenance = h.load_verified_harvest_cases(
                str(dataset),
                expected_jsonl_sha256=hashlib.sha256(canonical).hexdigest(),
                converter=converter,
            )

            self.assertEqual([case.row_index for case in cases], list(range(4)))
            self.assertTrue(all(case.instruction and case.testbench for case in cases))
            self.assertEqual(provenance["dataset_sha256"],
                             hashlib.sha256(dataset.read_bytes()).hexdigest())
            self.assertEqual(provenance["jsonl_sha256"],
                             hashlib.sha256(canonical).hexdigest())

    def test_dataset_binding_and_verified_bench_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            dataset = Path(tmp) / "verified.json"
            rows = _dataset(dataset, 2)

            def converter(_source, output, require_verification=True):
                Path(output).write_bytes(b"different")

            with self.assertRaisesRegex(ValueError, "JSONL SHA-256 mismatch"):
                h.load_verified_harvest_cases(
                    str(dataset), expected_jsonl_sha256="0" * 64,
                    converter=converter)

            rows[0]["verification"]["success"] = False
            dataset.write_text(json.dumps(rows), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not verified"):
                h.load_verified_harvest_cases(
                    str(dataset),
                    expected_jsonl_sha256=hashlib.sha256(b"different").hexdigest(),
                    converter=converter)

    def test_seeded_subset_is_stable_and_digest_binds_hidden_benches(self):
        cases = [h.HarvestCase(i, f"instruction {i}", f"bench {i}")
                 for i in range(20)]
        first = h.select_harvest_cases(cases, sample_count=7, seed=123)
        again = h.select_harvest_cases(cases, sample_count=7, seed=123)
        other = h.select_harvest_cases(cases, sample_count=7, seed=124)
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)
        self.assertEqual(h.selected_case_digest(first),
                         h.selected_case_digest(again))
        changed = list(first)
        changed[0] = h.HarvestCase(
            changed[0].row_index, changed[0].instruction, "different bench")
        self.assertNotEqual(h.selected_case_digest(first),
                            h.selected_case_digest(changed))


class TestHarvest(unittest.TestCase):
    def test_hidden_bench_is_used_and_no_generation_never_reaches_gcc(self):
        cases = [h.HarvestCase(7, "exact instruction", "trusted bench")]
        verified = []

        def rollout_group(case):
            self.assertEqual(case.instruction, "exact instruction")
            return [
                {"code": "", "reasoning_closed": False},
                {"code": "bad", "reasoning_closed": True},
                {"code": "good", "reasoning_closed": True},
            ]

        def verify(candidate, case):
            verified.append((candidate["code"], case.testbench))
            if candidate["code"] == "good":
                return {"success": True}
            return _fail("testbench_rejection", "assertion failed")

        histogram, stats, digest = h.harvest(cases, rollout_group, verify)
        self.assertEqual(verified, [("bad", "trusted bench"),
                                    ("good", "trusted bench")])
        self.assertEqual(histogram, {"wrong_output": 1})
        self.assertEqual(stats["raw_failure_kinds"],
                         {"no_generation": 1, "testbench_rejection": 1})
        self.assertEqual(stats["excluded"], 1)
        self.assertEqual(stats["passed"], 1)
        self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_rollout_group_uses_exact_instruction_once_for_whole_group(self):
        case = h.HarvestCase(3, "Implement int exact(void).", "hidden")
        args = SimpleNamespace(
            group_size=3, max_new_tokens=12, seq_len=64,
            temperature=0.7, top_k=8, _reasoning_format="think-v1")
        tokenizer = SimpleNamespace(has_native_think_tokens=True)
        candidates = [{"code": "c", "reasoning_closed": True}] * 3

        with mock.patch(
                "run_grpo_reinforcement.build_rollout_batch",
                return_value=(None, None, candidates)) as build:
            result = h._rollout_group("model", tokenizer, case, args, "cpu")

        self.assertEqual(result, candidates)
        self.assertEqual(build.call_count, 1)
        prompt = build.call_args.args[2]
        self.assertEqual(prompt, "Implement int exact(void).\n<think>\n")
        self.assertNotIn("hidden", prompt)
        self.assertEqual(build.call_args.kwargs["group_size"], 3)


class TestProvenanceAndOutput(unittest.TestCase):
    def test_profile_write_is_no_clobber_and_rejects_input_alias(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "checkpoint.pt"
            source.write_bytes(b"weights")
            out = Path(tmp) / "profile.json"
            h.write_error_profile(str(out), {"compile_error": 1}, {"seed": 0})
            before = out.read_bytes()
            with self.assertRaises(FileExistsError):
                h.write_error_profile(
                    str(out), {"compile_error": 2}, {"seed": 1})
            self.assertEqual(out.read_bytes(), before)
            with self.assertRaisesRegex(ValueError, "aliases protected input"):
                h.write_error_profile(
                    str(source), {"compile_error": 1}, {}, overwrite=True,
                    protected_paths=[str(source)])
            h.write_error_profile(
                str(out), {"compile_error": 2}, {"seed": 1}, overwrite=True)
            self.assertEqual(json.loads(out.read_text())["histogram"],
                             {"compile_error": 2})

    def test_seed_rollout_rng_covers_torch_and_cuda(self):
        fake_cuda = SimpleNamespace(is_available=lambda: True,
                                    manual_seed_all=mock.Mock())
        fake_torch = SimpleNamespace(
            manual_seed=mock.Mock(), cuda=fake_cuda,
            use_deterministic_algorithms=mock.Mock(),
            backends=SimpleNamespace(cudnn=SimpleNamespace(benchmark=True)))
        with mock.patch.dict(sys.modules, {"torch": fake_torch}):
            h._seed_rollout_rng(99)
        fake_torch.manual_seed.assert_called_once_with(99)
        fake_cuda.manual_seed_all.assert_called_once_with(99)
        fake_torch.use_deterministic_algorithms.assert_called_once_with(True)
        self.assertFalse(fake_torch.backends.cudnn.benchmark)


class TestRuntimeBoundary(unittest.TestCase):
    def test_main_mandates_hidden_link_and_writes_exact_provenance(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "model.pt"
            tokenizer = root / "tokenizer.json"
            dataset = root / "dataset.json"
            manifest = root / "tokenizer.json.manifest.json"
            output = root / "profile.json"
            for path in (checkpoint, tokenizer, dataset, manifest):
                path.write_bytes(path.name.encode())

            calls = []

            class FakeVerifier:
                container_image = "sha256:verified-image"
                exec_timeout = 5
                docker_timeout = 60
                exec_cpus = "1"
                exec_memory = "512m"

                def __init__(self, **kwargs):
                    self.kwargs = kwargs

                def verify_c_code(self, code, testbench, link=False):
                    calls.append((code, testbench, link, self.kwargs))
                    return _fail("testbench_rejection", "assertion failed")

            def load_model(args):
                args.seq_len = 1152
                args._reasoning_format = "think-v1"
                args._loaded_architecture = {
                    "d_model": 256, "num_heads": 8, "n_layers": 2,
                    "n_kv_heads": 8, "seq_len": 1152,
                    "rope_theta": 10000.0, "d_ff": 1024,
                    "use_mla": False, "use_moe": False,
                    "num_experts": 0, "moe_top_k": 2,
                    "moe_aux_coef": 0.01,
                }
                args._loaded_run_config = {
                    "jsonl_sha256": "c" * 64,
                    "tokenizer_manifest_sha256": "d" * 64,
                }
                args._loaded_checkpoint_sha256 = "a" * 64
                args._loaded_training_state_sha256 = "f" * 64
                args._loaded_tokenizer_sha256 = "b" * 64
                return "model", SimpleNamespace(vocab_size=4096), "cpu"

            case = h.HarvestCase(11, "exact instruction", "hidden trusted bench")
            dataset_provenance = {
                "dataset": str(dataset),
                "dataset_sha256": "e" * 64,
                "dataset_rows": 1,
                "jsonl_sha256": "c" * 64,
            }
            candidates = [
                {"code": "bad one", "reasoning_closed": True},
                {"code": "bad two", "reasoning_closed": True},
            ]
            with mock.patch.object(
                    h, "_load_strict_c_runtime",
                    return_value=(FakeVerifier, "converter")), \
                 mock.patch.object(h, "_load_student_model", side_effect=load_model), \
                 mock.patch.object(
                    h, "load_verified_harvest_cases",
                    return_value=([case], dataset_provenance)) as load_cases, \
                 mock.patch.object(
                    h, "_verify_tokenizer_manifest",
                    return_value=(str(manifest), "d" * 64)), \
                 mock.patch.object(h, "_seed_rollout_rng") as seed_rng, \
                 mock.patch.object(h, "require_clean_source_revision",
                                   return_value="0" * 40), \
                 mock.patch.object(h, "recheck_source_revision"), \
                 mock.patch.object(h, "_rollout_group", return_value=candidates), \
                 mock.patch.object(h, "_resolve_verifier_toolchain",
                                   return_value={
                                       "container_image_reference":
                                           "sha256:verified-image",
                                       "container_image": "sha256:" + "9" * 64,
                                       "gcc_version": "gcc 13.3.0",
                                   }), \
                 mock.patch.object(h, "_runtime_identity",
                                   return_value={
                                       "device": "cpu",
                                       "deterministic_algorithms": True,
                                       "python": "3.12",
                                       "torch": "2.12",
                                   }):
                written = h.main([
                    "--checkpoint", str(checkpoint),
                    "--tokenizer", str(tokenizer),
                    "--dataset-json", str(dataset),
                    "--out", str(output),
                    "--sample-count", "1",
                    "--group-size", "2",
                    "--seed", "17",
                ])

            self.assertEqual(written, str(output))
            self.assertEqual(
                [(code, bench, link) for code, bench, link, _ in calls],
                [("bad one", "hidden trusted bench", True),
                 ("bad two", "hidden trusted bench", True)])
            self.assertTrue(all(kwargs == {
                "container_mode": True,
                "require_distinct_outputs": True,
                "container_image": "sha256:" + "9" * 64,
            } for *_rest, kwargs in calls))
            seed_rng.assert_called_once_with(17)
            self.assertEqual(
                load_cases.call_args.kwargs["expected_jsonl_sha256"], "c" * 64)
            doc = json.loads(output.read_text())
            provenance = doc["provenance"]
            for key in (
                "checkpoint_sha256", "tokenizer_sha256",
                "tokenizer_manifest_sha256", "dataset_sha256",
                "jsonl_sha256", "selected_case_sha256", "result_sha256",
                "sampling", "verifier", "stats",
            ):
                self.assertIn(key, provenance)
            self.assertEqual(provenance["sampling"]["seed"], 17)
            self.assertEqual(provenance["stats"]["raw_failure_kinds"],
                             {"testbench_rejection": 2})
            self.assertTrue(provenance["verifier"]["link"])

    def test_strict_runtime_uses_shared_src_root_activation(self):
        engine_module = ModuleType("src.verification.engine")
        engine_module.VerificationEngine = object
        mutation_module = ModuleType("src.generation.mutation")
        mutation_module.OPERATOR_CATEGORY = {
            "a": "sanitizer", "b": "wrong_output"}
        converter_module = ModuleType("src.generation.converter")
        converter_module.convert_to_jsonl = object()
        modules = {
            "src": ModuleType("src"),
            "src.verification": ModuleType("src.verification"),
            "src.verification.engine": engine_module,
            "src.generation": ModuleType("src.generation"),
            "src.generation.mutation": mutation_module,
            "src.generation.converter": converter_module,
        }
        with mock.patch.dict(sys.modules, modules), \
             mock.patch("src_root_loader.activate_src_root") as activate:
            engine, converter = h._load_strict_c_runtime()
        activate.assert_called_once_with("strict_c_pipeline")
        self.assertIs(engine, object)
        self.assertIs(converter, converter_module.convert_to_jsonl)

    def test_numeric_cli_contract(self):
        base = dict(sample_count=1, group_size=2, max_new_tokens=1,
                    seq_len=None, temperature=0.8, top_k=1, seed=0)
        h._validate_cli_args(argparse.Namespace(**base))
        for field, value in (
            ("sample_count", -1), ("group_size", 1),
            ("max_new_tokens", 0), ("seq_len", 0),
            ("temperature", float("nan")), ("temperature", 0.0),
            ("top_k", 0), ("seed", -1), ("seed", 2**64),
        ):
            values = dict(base)
            values[field] = value
            with self.subTest(field=field, value=value), \
                 self.assertRaises(ValueError):
                h._validate_cli_args(argparse.Namespace(**values))


class TestCrossImportHazard(unittest.TestCase):
    def test_heavy_deps_are_not_bound_at_module_scope(self):
        self.assertFalse(hasattr(h, "torch"))
        self.assertFalse(hasattr(h, "VerificationEngine"))


if __name__ == "__main__":
    unittest.main()
